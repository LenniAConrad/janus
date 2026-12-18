//! Loads the pinned BT4 model and times deterministic all-zero encoded input.
//!
//! The benchmark accepts a model path plus optional thread count,
//! repetition count, backend, and device index on the command line. It
//! loads the network on the requested backend, performs one untimed
//! warm-up prediction, times repeated `predict_encoded` calls on an
//! all-zero input tensor, and prints a single machine-readable summary
//! line covering load time, backend status, mean latency, and selected
//! network outputs.

use janus_engine::{Bt4Backend, Bt4Network};
use std::env;
use std::process::ExitCode;
use std::time::Instant;

/// Used for running the benchmark and printing a machine-readable one-line
/// summary.
///
/// Parses `MODEL [THREADS] [REPETITIONS] [BACKEND] [DEVICE]` from the
/// command line, defaulting to 4 threads, 2 repetitions, the CPU backend,
/// and device 0. The network is loaded through
/// [`Bt4Network::load`], configured with the requested inference thread count
/// before backend admission, warmed up once without timing, and then timed
/// over `REPETITIONS.max(1)` predictions of an all-zero encoded input
/// sized `input_channels * tokens`. The summary line reports load seconds,
/// requested and active backend, device index and name, fallback reason,
/// thread count, repetition count, mean milliseconds per prediction, the
/// value head, the WDL triple, the policy length, and three fixed policy
/// probes at indices 0, 100, and 1857.
///
/// # Returns
///
/// `Ok(())` after the summary line has been printed.
///
/// # Errors
///
/// Returns an error when arguments are missing, unparsable, or too
/// numerous, when the repetition count does not fit into a `u32`, or when
/// model loading or prediction fails.
///
/// # Panics
///
/// The final `expect` cannot fire in practice because at least one
/// repetition always runs, leaving a prediction in place.
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = env::args().skip(1);
    let path = arguments
        .next()
        .ok_or("usage: bt4_bench MODEL [THREADS] [REPETITIONS] [BACKEND] [DEVICE]")?;
    let threads = arguments
        .next()
        .map_or(Ok(4_usize), |value| value.parse::<usize>())?;
    let repetitions = arguments
        .next()
        .map_or(Ok(2_usize), |value| value.parse::<usize>())?;
    let backend = arguments
        .next()
        .map_or(Ok(Bt4Backend::Cpu), |value| value.parse())?;
    let device = arguments
        .next()
        .map_or(Ok(0_usize), |value| value.parse::<usize>())?;
    if arguments.next().is_some() {
        return Err("usage: bt4_bench MODEL [THREADS] [REPETITIONS] [BACKEND] [DEVICE]".into());
    }
    let samples = repetitions.max(1);
    let samples_u32 = u32::try_from(samples).map_err(|_| "repetition count exceeds u32")?;
    let load_start = Instant::now();
    let mut network = Bt4Network::load(&path)?;
    network.set_inference_threads(threads);
    network.configure_backend(backend, device)?;
    let load_seconds = load_start.elapsed().as_secs_f64();
    let encoded = vec![0.0_f32; network.info().input_channels * network.info().tokens];
    let _warmup = network.predict_encoded(&encoded)?;
    let mut elapsed = 0.0_f64;
    let mut prediction = None;
    for _ in 0..samples {
        let start = Instant::now();
        prediction = Some(network.predict_encoded(&encoded)?);
        elapsed += start.elapsed().as_secs_f64();
    }
    let prediction = prediction.expect("at least one repetition runs");
    println!(
        "load_s={load_seconds:.6} requested={} active={} device={} device_name={:?} fallback={:?} threads={} repetitions={} mean_ms={:.3} value={:.9} wdl={:.9},{:.9},{:.9} policy={} p0={:.9} p100={:.9} p1857={:.9}",
        network.backend_status().requested(),
        network.backend_status().active(),
        network.backend_status().device_index(),
        network.backend_status().device_name(),
        network.backend_status().fallback_reason(),
        network.inference_threads(),
        samples,
        elapsed * 1_000.0 / f64::from(samples_u32),
        prediction.value,
        prediction.wdl[0],
        prediction.wdl[1],
        prediction.wdl[2],
        prediction.policy.len(),
        prediction.policy[0],
        prediction.policy[100],
        prediction.policy[1_857],
    );
    Ok(())
}

/// Used for converting benchmark errors into a nonzero process status.
///
/// Delegates to [`run`] and reports any failure on standard error with a
/// `bt4_bench:` prefix.
///
/// # Returns
///
/// [`ExitCode::SUCCESS`] when the benchmark completes and
/// [`ExitCode::FAILURE`] when it reports an error.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bt4_bench: {error}");
            ExitCode::FAILURE
        }
    }
}
