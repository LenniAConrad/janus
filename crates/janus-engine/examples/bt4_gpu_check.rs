//! Cross-checks a real BT4 `OpenCL` device against the safe scalar reference.
//!
//! The CPU network is dropped before the GPU network is loaded, keeping host
//! memory bounded to approximately one model copy. GPU loading independently
//! admits all internal outputs on zero and start-position inputs; this harness
//! then compares compressed policy and WDL output on materially different
//! positions and an asymmetric eight-position history.

use janus_core::Position;
use janus_engine::{
    Bt4Backend, Bt4Network, Bt4Prediction, BT4_INPUT_CHANNELS, BT4_TOKENS,
    MAX_BT4_INFERENCE_THREADS,
};
use std::env;
use std::process::ExitCode;

/// Used for bounding absolute cross-device policy differences; shared with
/// backend admission.
const POLICY_ABSOLUTE_TOLERANCE: f32 = 2.0e-2;
/// Used for scaling the policy tolerance with output magnitude; shared with
/// backend admission.
const POLICY_RELATIVE_TOLERANCE: f32 = 5.0e-3;
/// Used for bounding absolute cross-device WDL differences; shared with
/// backend admission.
const WDL_ABSOLUTE_TOLERANCE: f32 = 2.0e-3;

/// Used for building one temporal-history probe from distinct game states.
///
/// Holds eight FEN strings ordered oldest to newest, walking from the
/// start position through the opening moves of a Ruy Lopez so every
/// history slot carries a materially different board.
const RUY_LOPEZ_HISTORY: [&str; 8] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    "r1bqkbnr/1ppp1ppp/p1n5/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 1 4",
];

/// Reusable input whose semantics are exercised on both implementations.
///
/// Each variant selects one of the three public BT4 entry points that
/// return a full [`Bt4Prediction`], so the same probe value can be fed
/// first to the scalar reference network and then to the device network
/// under test.
enum Probe {
    /// Used for feeding a synthetic channel-major input as consumed by Java
    /// parity fixtures.
    Encoded(Vec<f32>),
    /// Used for exercising FEN-only encoding with bounded predecessor
    /// reconstruction.
    Position(Box<Position>),
    /// Used for exercising an explicit oldest-to-newest temporal history.
    History(Vec<Position>),
}

/// Used for running the cross-device corpus and printing one
/// machine-readable summary.
///
/// Parses `MODEL BACKEND [DEVICE]` from the command line (device defaults
/// to 0) and rejects an explicit CPU backend, since the CPU network is the
/// reference. All probes are first evaluated on the scalar reference
/// network at [`MAX_BT4_INFERENCE_THREADS`], which is then dropped before
/// the device network is loaded and admitted with the same thread count.
/// A device network that resolves to —
/// or falls back to — the CPU backend, before or during the corpus, is
/// treated as failure. Every probe's device prediction is compared against
/// its baseline via [`compare_prediction`], and the final line reports the
/// requested and active backend, device index and name, probe count, and
/// the maximum absolute policy and WDL differences observed.
///
/// # Returns
///
/// `Ok(())` after every probe stays within tolerance and the summary line
/// has been printed.
///
/// # Errors
///
/// Returns an error when arguments are missing, unparsable, too numerous,
/// or select the CPU backend, when a FEN or model fails to load, when a
/// prediction fails, when the device network resolves or falls back to
/// CPU, or when any output is non-finite or out of tolerance.
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = env::args().skip(1);
    let model = arguments
        .next()
        .ok_or("usage: bt4_gpu_check MODEL BACKEND [DEVICE]")?;
    let backend = arguments
        .next()
        .ok_or("usage: bt4_gpu_check MODEL BACKEND [DEVICE]")?
        .parse::<Bt4Backend>()?;
    let device = arguments
        .next()
        .map_or(Ok(0_usize), |value| value.parse::<usize>())?;
    if arguments.next().is_some() {
        return Err("usage: bt4_gpu_check MODEL BACKEND [DEVICE]".into());
    }
    if backend == Bt4Backend::Cpu {
        return Err("BACKEND must select Auto, Nvidia, AMD, or Intel".into());
    }

    let probes = probes()?;
    let mut reference_network = Bt4Network::load(&model)?;
    reference_network.set_inference_threads(MAX_BT4_INFERENCE_THREADS);
    let mut baseline = Vec::with_capacity(probes.len());
    for probe in &probes {
        baseline.push(predict(&mut reference_network, probe)?);
    }
    drop(reference_network);

    let mut device_network = Bt4Network::load(&model)?;
    device_network.set_inference_threads(MAX_BT4_INFERENCE_THREADS);
    device_network.configure_backend(backend, device)?;
    if device_network.backend_status().active() == Bt4Backend::Cpu {
        return Err(format!(
            "GPU check resolved to CPU: {:?}",
            device_network.backend_status().fallback_reason()
        )
        .into());
    }

    let mut max_policy_difference = 0.0_f32;
    let mut max_wdl_difference = 0.0_f32;
    for (probe_index, (probe, expected)) in probes.iter().zip(&baseline).enumerate() {
        let candidate = predict(&mut device_network, probe)?;
        compare_prediction(
            probe_index,
            expected,
            &candidate,
            &mut max_policy_difference,
            &mut max_wdl_difference,
        )?;
    }
    if device_network.backend_status().active() == Bt4Backend::Cpu {
        return Err(format!(
            "GPU failed during the corpus: {:?}",
            device_network.backend_status().fallback_reason()
        )
        .into());
    }

    println!(
        "requested={} active={} device={} device_name={:?} probes={} max_policy_abs={max_policy_difference:.9} max_wdl_abs={max_wdl_difference:.9}",
        device_network.backend_status().requested(),
        device_network.backend_status().active(),
        device_network.backend_status().device_index(),
        device_network.backend_status().device_name(),
        probes.len(),
    );
    Ok(())
}

/// Used for creating the synthetic, positional, and temporal parity inputs.
///
/// Builds four probes: an all-zero encoded tensor of
/// `BT4_INPUT_CHANNELS * BT4_TOKENS` elements, the kiwipete middlegame and
/// a locked pawn endgame as FEN-only positions, and the full
/// [`RUY_LOPEZ_HISTORY`] as an explicit temporal history.
///
/// # Returns
///
/// The probe corpus in evaluation order.
///
/// # Errors
///
/// Returns an error when any of the fixed FEN strings fails to parse,
/// which indicates a corrupted harness rather than a model problem.
fn probes() -> Result<Vec<Probe>, Box<dyn std::error::Error>> {
    let history = RUY_LOPEZ_HISTORY
        .iter()
        .map(|fen| Position::from_fen(fen))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(vec![
        Probe::Encoded(vec![0.0; BT4_INPUT_CHANNELS * BT4_TOKENS]),
        Probe::Position(Box::new(Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
        )?)),
        Probe::Position(Box::new(Position::from_fen(
            "8/2p5/3p4/1P1Pp2k/4Pp2/5P1P/2P3K1/8 b - - 37 61",
        )?)),
        Probe::History(history),
    ])
}

/// Used for evaluating one probe through the matching public BT4 API.
///
/// Dispatches [`Probe::Encoded`] to [`Bt4Network::predict_encoded`],
/// [`Probe::Position`] to [`Bt4Network::predict_position`], and
/// [`Probe::History`] to [`Bt4Network::predict_history`].
///
/// # Arguments
///
/// * `network` - network evaluating the probe
/// * `probe` - input selecting the prediction entry point
///
/// # Returns
///
/// The network's prediction for the probe.
///
/// # Errors
///
/// Returns an error when the underlying prediction call fails.
fn predict(
    network: &mut Bt4Network,
    probe: &Probe,
) -> Result<Bt4Prediction, Box<dyn std::error::Error>> {
    Ok(match probe {
        Probe::Encoded(encoded) => network.predict_encoded(encoded)?,
        Probe::Position(position) => network.predict_position(position)?,
        Probe::History(history) => network.predict_history(history)?,
    })
}

/// Used for enforcing the declared tolerance on every compressed policy and
/// WDL output.
///
/// Each policy entry must be finite and differ from its baseline by no
/// more than `POLICY_ABSOLUTE_TOLERANCE` plus `POLICY_RELATIVE_TOLERANCE`
/// times the baseline magnitude; each WDL entry must be finite and within
/// `WDL_ABSOLUTE_TOLERANCE`. The running maxima are updated for every
/// compared output, including passing ones, so the caller can report the
/// worst observed differences.
///
/// # Arguments
///
/// * `probe_index` - corpus position used in error messages
/// * `baseline` - scalar reference prediction
/// * `candidate` - device prediction under test
/// * `max_policy_difference` - running maximum absolute policy difference
/// * `max_wdl_difference` - running maximum absolute WDL difference
///
/// # Returns
///
/// `Ok(())` when every output is finite and within tolerance.
///
/// # Errors
///
/// Returns an error when the candidate policy has a different length or
/// when any policy or WDL output is non-finite or out of tolerance.
fn compare_prediction(
    probe_index: usize,
    baseline: &Bt4Prediction,
    candidate: &Bt4Prediction,
    max_policy_difference: &mut f32,
    max_wdl_difference: &mut f32,
) -> Result<(), Box<dyn std::error::Error>> {
    if baseline.policy.len() != candidate.policy.len() {
        return Err(format!("probe {probe_index} returned a wrong-sized policy").into());
    }
    for (policy_index, (&expected, &actual)) in
        baseline.policy.iter().zip(&candidate.policy).enumerate()
    {
        let difference = (expected - actual).abs();
        *max_policy_difference = max_policy_difference.max(difference);
        let tolerance = POLICY_ABSOLUTE_TOLERANCE + POLICY_RELATIVE_TOLERANCE * expected.abs();
        if !actual.is_finite() || difference > tolerance {
            return Err(format!(
                "probe {probe_index} policy {policy_index} differs by {difference}; tolerance {tolerance}"
            )
            .into());
        }
    }
    for (wdl_index, (&expected, &actual)) in baseline.wdl.iter().zip(&candidate.wdl).enumerate() {
        let difference = (expected - actual).abs();
        *max_wdl_difference = max_wdl_difference.max(difference);
        if !actual.is_finite() || difference > WDL_ABSOLUTE_TOLERANCE {
            return Err(format!(
                "probe {probe_index} WDL {wdl_index} differs by {difference}; tolerance {WDL_ABSOLUTE_TOLERANCE}"
            )
            .into());
        }
    }
    Ok(())
}

/// Used for converting validation failures into a nonzero process status.
///
/// Delegates to [`run`] and reports any failure on standard error with a
/// `bt4_gpu_check:` prefix.
///
/// # Returns
///
/// [`ExitCode::SUCCESS`] when the corpus passes and [`ExitCode::FAILURE`]
/// when any check reports an error.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bt4_gpu_check: {error}");
            ExitCode::FAILURE
        }
    }
}
