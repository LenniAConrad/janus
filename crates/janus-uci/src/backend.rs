//! Evaluator installation and neural-backend reporting.
//!
//! What happens to the worker pools and the cached evaluator after a model
//! loads or a backend option changes: installing the evaluator into every
//! search worker, applying a BT4 backend or device selection and reporting
//! the backend actually in use, and the `info string` notes that state how
//! many inference threads a configuration really gets. These functions mutate
//! the coordinator's `EngineState` and write only to its sink.

#[cfg(any(feature = "cnn", feature = "bt4"))]
use super::lock::lock_unpoisoned;
use super::{EngineState, JanusEvaluator};
#[cfg(feature = "mcts")]
use super::{EvaluatorKind, SearchMode};
#[cfg(any(feature = "bt4", feature = "cnn"))]
use janus_core::Position;
#[cfg(feature = "bt4")]
use janus_engine::{Bt4Backend, Bt4BackendStatus};
use std::borrow::Cow;
use std::io::{self, Write};

/// Used for retrieving the stable spelling of one BT4 backend in UCI
/// diagnostics.
///
/// # Arguments
///
/// * `backend` - backend to name
///
/// # Returns
///
/// Static spelling such as `"Nvidia"`.
#[cfg(feature = "bt4")]
pub(super) const fn bt4_backend_name(backend: Bt4Backend) -> &'static str {
    match backend {
        Bt4Backend::Auto => "Auto",
        Bt4Backend::Cpu => "CPU",
        Bt4Backend::Nvidia => "Nvidia",
        Bt4Backend::Amd => "AMD",
        Bt4Backend::Intel => "Intel",
    }
}

/// Apply a BT4 backend/device pair to the resident network between searches.
///
/// An identical request leaves both the helper and the search state alone.
/// A failed explicit GPU request retains the previous selection. If helpers
/// could change active predictions, reinstall the same evaluator handle to
/// invalidate search state. CPU-to-CPU changes only refresh the selection and
/// its diagnostic.
///
/// # Arguments
///
/// * `state` - engine state holding the BT4 selection and cached model
/// * `backend` - requested execution backend
/// * `device` - requested zero-based device ordinal
/// * `option_name` - option spelling used in failure diagnostics
/// * `option_value` - raw value used in failure diagnostics
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "bt4")]
pub(super) fn apply_bt4_selection<W: Write>(
    state: &mut EngineState,
    backend: Bt4Backend,
    device: usize,
    option_name: &str,
    option_value: &str,
    output: &mut W,
) -> io::Result<()> {
    if backend == state.bt4_backend && device == state.bt4_device {
        return Ok(());
    }
    if let Some(evaluator @ JanusEvaluator::Bt4(network)) = &state.loaded_evaluator {
        let mut network = lock_unpoisoned(network);
        let previous_backend = network.backend_status().active();
        network.set_inference_threads(state.search_threads);
        if let Err(error) = network.configure_backend(backend, device) {
            return writeln!(
                output,
                "info string failed to set {option_name} to {option_value}: {}; previous BT4 selection retained",
                sanitize_uci_text(&error.to_string())
            );
        }
        let cpu_only = previous_backend == Bt4Backend::Cpu
            && network.backend_status().active() == Bt4Backend::Cpu;
        drop(network);

        state.bt4_backend = backend;
        state.bt4_device = device;
        if matches!(&state.active_evaluator, JanusEvaluator::Bt4(_)) {
            if cpu_only {
                return report_installed_bt4_backend(state, output);
            }
            return install_evaluator(state, evaluator.clone(), output);
        }
        return note_bt4_backend_status(evaluator, output);
    }

    state.bt4_backend = backend;
    state.bt4_device = device;
    writeln!(
        output,
        "info string BT4 backend configured requested {} device {device}; applies on next BT4 load",
        bt4_backend_name(backend)
    )
}

/// Installs the active evaluator, marks the alpha-beta pool for deferred
/// replacement and rebuilds MCTS when compiled in.
///
/// BT4 switches an incompatible search mode to MCTS when that feature
/// is compiled in. Without MCTS, installation reports the restriction and a
/// later `go` refuses the combination. Restrictions name the installed family;
/// backend status and threading notes are reported through `output`.
///
/// # Arguments
///
/// * `state` - engine state receiving the evaluator
/// * `evaluator` - evaluator to install
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn install_evaluator<W: Write>(
    state: &mut EngineState,
    evaluator: JanusEvaluator,
    output: &mut W,
) -> io::Result<()> {
    #[cfg(any(feature = "cnn", feature = "bt4"))]
    configure_inference_threads(&evaluator, state.search_threads);
    let kind = evaluator.kind();
    if !kind.supports_search(state.search_mode) {
        #[cfg(feature = "mcts")]
        {
            state.search_mode = SearchMode::Mcts;
            writeln!(
                output,
                "info string {} evaluation requires MCTS; Search set to MCTS",
                kind.uci_name()
            )?;
        }
        #[cfg(not(feature = "mcts"))]
        writeln!(
            output,
            "info string {} evaluation requires MCTS, which was not compiled into this build",
            kind.uci_name()
        )?;
    }
    state.active_evaluator = evaluator;
    state.alpha_beta_dirty = true;
    #[cfg(feature = "mcts")]
    state.rebuild_mcts();
    #[cfg(feature = "bt4")]
    report_installed_bt4_backend(state, output)?;
    #[cfg(feature = "mcts")]
    note_configured_threading(state, output)?;
    Ok(())
}

/// Used for reporting a freshly installed BT4 backend and recording its
/// observable state.
///
/// # Arguments
///
/// * `state` - engine state whose reported status is refreshed
/// * `output` - sink receiving the diagnostic lines
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "bt4")]
pub(super) fn report_installed_bt4_backend<W: Write>(
    state: &mut EngineState,
    output: &mut W,
) -> io::Result<()> {
    let status = bt4_backend_status(&state.active_evaluator);
    if let Some(status) = &status {
        write_bt4_backend_status(status, output)?;
    }
    state.reported_bt4_status = status;
    Ok(())
}

/// Used for reporting the selected BT4 execution backend when a BT4
/// evaluator is present.
///
/// # Arguments
///
/// * `evaluator` - evaluator possibly carrying a BT4 network
/// * `output` - sink receiving the diagnostic lines
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "bt4")]
pub(super) fn note_bt4_backend_status<W: Write>(
    evaluator: &JanusEvaluator,
    output: &mut W,
) -> io::Result<()> {
    if let Some(status) = bt4_backend_status(evaluator) {
        write_bt4_backend_status(&status, output)?;
    }
    Ok(())
}

/// Used for taking an owned snapshot without retaining the BT4 network lock
/// during I/O.
///
/// # Arguments
///
/// * `evaluator` - evaluator possibly carrying a BT4 network
///
/// # Returns
///
/// Cloned backend status, or [`None`] for non-BT4 evaluators.
#[cfg(feature = "bt4")]
pub(super) fn bt4_backend_status(evaluator: &JanusEvaluator) -> Option<Bt4BackendStatus> {
    let JanusEvaluator::Bt4(network) = evaluator else {
        return None;
    };
    Some(lock_unpoisoned(network).backend_status().clone())
}

/// Used for emitting a runtime GPU-to-CPU transition exactly once after
/// search reclamation.
///
/// The current snapshot is compared to the last reported status; only a
/// change is written and recorded.
///
/// # Arguments
///
/// * `state` - engine state carrying the last reported status
/// * `output` - sink receiving the diagnostic lines
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "mcts")]
#[cfg(feature = "bt4")]
pub(super) fn report_bt4_backend_change<W: Write>(
    state: &mut EngineState,
    output: &mut W,
) -> io::Result<()> {
    let current = bt4_backend_status(&state.active_evaluator);
    if current != state.reported_bt4_status {
        if let Some(status) = &current {
            write_bt4_backend_status(status, output)?;
        }
        state.reported_bt4_status = current;
    }
    Ok(())
}

/// Emits one diagnostic for all neutral BT4 predictions in the finished search.
///
/// Propagates a write failure to the UCI coordinator.
#[cfg(feature = "mcts")]
#[cfg(feature = "bt4")]
pub(super) fn report_bt4_prediction_failures<W: Write>(
    evaluator: &JanusEvaluator,
    output: &mut W,
) -> io::Result<()> {
    if let JanusEvaluator::Bt4(network) = evaluator {
        if let Some((count, first)) = lock_unpoisoned(network).prediction_failure_summary() {
            writeln!(
                output,
                "info string BT4 inference failures {count}, first: {first}"
            )?;
        }
    }
    Ok(())
}

/// Used for writing stable single-line UCI diagnostics for a resolved BT4
/// backend.
///
/// A fallback reason, when present, is sanitized and written on its own
/// line.
///
/// # Arguments
///
/// * `status` - resolved backend status snapshot
/// * `output` - sink receiving the diagnostic lines
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "bt4")]
pub(super) fn write_bt4_backend_status<W: Write>(
    status: &Bt4BackendStatus,
    output: &mut W,
) -> io::Result<()> {
    let device_name = status
        .device_name()
        .map_or_else(|| Cow::Borrowed("<none>"), sanitize_uci_text);
    writeln!(
        output,
        "info string BT4 backend requested {} active {} device {} name {device_name}",
        bt4_backend_name(status.requested()),
        bt4_backend_name(status.active()),
        status.device_index()
    )?;
    if let Some(reason) = status.fallback_reason() {
        writeln!(
            output,
            "info string BT4 backend fallback {}",
            sanitize_uci_text(reason)
        )?;
    }
    Ok(())
}

/// Used for making external diagnostics safe to embed in one UCI or stderr
/// line.
///
/// Every control character is replaced with a space so untrusted text
/// cannot break a single `info string` or stderr diagnostic line, or execute
/// terminal control sequences.
///
/// # Arguments
///
/// * `text` - external diagnostic text
///
/// # Returns
///
/// Borrow the input when it contains no controls; otherwise return an owned
/// copy with one space per control character. Raw paths and requests must
/// retain their original text; only diagnostics use this conversion.
pub(super) fn sanitize_uci_text(text: &str) -> Cow<'_, str> {
    if text.chars().any(char::is_control) {
        Cow::Owned(text.replace(char::is_control, " "))
    } else {
        Cow::Borrowed(text)
    }
}

/// Used for applying UCI `Threads` to a neural evaluator's bounded internal
/// team.
///
/// Only CNN and BT4 own inference teams; other backends ignore the call.
///
/// # Arguments
///
/// * `evaluator` - evaluator receiving the thread count
/// * `threads` - configured UCI `Threads` value
#[cfg(any(feature = "cnn", feature = "bt4"))]
pub(super) fn configure_inference_threads(evaluator: &JanusEvaluator, threads: usize) {
    match evaluator {
        #[cfg(feature = "cnn")]
        JanusEvaluator::Cnn(network) => lock_unpoisoned(network).set_inference_threads(threads),
        #[cfg(feature = "bt4")]
        JanusEvaluator::Bt4(network) => lock_unpoisoned(network).set_inference_threads(threads),
        JanusEvaluator::Classical
        | JanusEvaluator::CompactNnue(_)
        | JanusEvaluator::Sf19Nnue(_)
        | JanusEvaluator::SmallNnue(_)
        | JanusEvaluator::UpstreamNnue(_) => {}
    }
}

/// Used for supplying temporal neural evaluators with UCI positions ending
/// at the root.
///
/// Only CNN and BT4 consume history; other backends ignore the call.
///
/// # Arguments
///
/// * `evaluator` - evaluator receiving the history
/// * `positions` - real game positions ending at the search root
#[cfg(feature = "mcts")]
#[cfg(any(feature = "cnn", feature = "bt4"))]
pub(super) fn configure_mcts_root_history(evaluator: &JanusEvaluator, positions: &[Position]) {
    match evaluator {
        #[cfg(feature = "cnn")]
        JanusEvaluator::Cnn(network) => lock_unpoisoned(network).set_root_history(positions),
        #[cfg(feature = "bt4")]
        JanusEvaluator::Bt4(network) => lock_unpoisoned(network).set_root_history(positions),
        JanusEvaluator::Classical
        | JanusEvaluator::CompactNnue(_)
        | JanusEvaluator::Sf19Nnue(_)
        | JanusEvaluator::SmallNnue(_)
        | JanusEvaluator::UpstreamNnue(_) => {}
    }
}

/// Used for explaining whether `Threads` accelerates neural inference
/// inside serial MCTS.
///
/// BT4 running on a GPU backend receives the dedicated `OpenCL` note; CPU
/// neural backends report their inference thread count; classical and NNUE
/// backends receive the generic single-threaded MCTS note.
///
/// # Arguments
///
/// * `evaluator` - active evaluator to describe
/// * `output` - sink receiving the diagnostic line
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "mcts")]
pub(super) fn note_mcts_threading<W: Write>(
    evaluator: &JanusEvaluator,
    output: &mut W,
) -> io::Result<()> {
    let inference = match evaluator {
        #[cfg(feature = "cnn")]
        JanusEvaluator::Cnn(network) => Some((
            EvaluatorKind::Cnn,
            lock_unpoisoned(network).inference_threads(),
        )),
        #[cfg(feature = "bt4")]
        JanusEvaluator::Bt4(network) => {
            let network = lock_unpoisoned(network);
            let threads = network.inference_threads();
            let active = network.backend_status().active();
            if active != Bt4Backend::Cpu {
                return write_bt4_gpu_threading_note(active, threads, output);
            }
            Some((EvaluatorKind::Bt4, threads))
        }
        JanusEvaluator::Classical
        | JanusEvaluator::CompactNnue(_)
        | JanusEvaluator::Sf19Nnue(_)
        | JanusEvaluator::SmallNnue(_)
        | JanusEvaluator::UpstreamNnue(_) => None,
    };
    write_mcts_threading_note(inference, output)
}

/// Used for explaining that the `OpenCL` runtime owns GPU parallelism and
/// CPU fallback uses the configured Rust worker count.
///
/// # Arguments
///
/// * `backend` - active GPU backend named in the note
/// * `fallback_threads` - configured CPU fallback thread count
/// * `output` - sink receiving the diagnostic line
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "mcts")]
#[cfg(feature = "bt4")]
pub(super) fn write_bt4_gpu_threading_note<W: Write>(
    backend: Bt4Backend,
    fallback_threads: usize,
    output: &mut W,
) -> io::Result<()> {
    writeln!(
        output,
        "info string MCTS tree search is single-threaded; {backend} OpenCL inference is device-managed; Threads {fallback_threads} configures CPU fallback"
    )
}

/// Used for writing the stable UCI diagnostic for one MCTS/evaluator
/// combination.
///
/// # Arguments
///
/// * `inference` - evaluator family and inference thread count, when the
///   active evaluator owns an internal team
/// * `output` - sink receiving the diagnostic line
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "mcts")]
pub(super) fn write_mcts_threading_note<W: Write>(
    inference: Option<(EvaluatorKind, usize)>,
    output: &mut W,
) -> io::Result<()> {
    if let Some((kind, inference_threads)) = inference {
        writeln!(
            output,
            "info string MCTS tree search is single-threaded; {} uses {inference_threads} inference threads",
            kind.uci_name()
        )
    } else {
        writeln!(
            output,
            "info string Threads applies to AlphaBeta; MCTS is single-threaded"
        )
    }
}

/// Used for reporting the selected search mode's effective use of
/// `Threads`.
///
/// Nothing is written for a single-thread configuration.
///
/// # Arguments
///
/// * `state` - engine state carrying the thread count and search mode
/// * `output` - sink receiving the diagnostic line
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
#[cfg(feature = "mcts")]
pub(super) fn note_configured_threading<W: Write>(
    state: &EngineState,
    output: &mut W,
) -> io::Result<()> {
    if state.search_threads > 1 && state.search_mode == SearchMode::Mcts {
        note_mcts_threading(&state.active_evaluator, output)?;
    }
    Ok(())
}
