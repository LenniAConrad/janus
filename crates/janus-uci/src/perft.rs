//! Developer perft jobs.
//!
//! The `go perft` command's background job: its owned state, the
//! checked-count worker, panic recovery, and the `divide`, detailed and
//! Stockfish-style result lines. The coordinator owns the sink; the worker
//! only returns a `FinishedPerft`.

use super::protocol::{PerftFormat, PerftOptions};
use super::workers::spawn_named_worker;
use super::CoordinatorEvent;
use janus_core::{
    checked_divide, detailed_divide, detailed_perft, PerftDivideResult, PerftError,
    PerftNodeResult, PerftStats, Position,
};
use std::io::{self, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::SyncSender as Sender;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Complete output payload returned by one developer perft job.
///
/// The variant mirrors the [`PerftFormat`] requested when the job started.
pub(super) enum FinishedPerft {
    /// Used for carrying one detailed aggregate.
    Detail(PerftStats),
    /// Used for carrying detailed counters split by legal root move.
    Divide(PerftDivideResult),
    /// Used for carrying node-only counts split by legal root move.
    Stockfish(PerftNodeResult),
}

/// Coordinator-owned metadata for one background developer perft job.
///
/// Created by [`start_perft`] and consumed by [`finish_perft`] or
/// [`finish_panicked_perft`] when the matching completion event arrives.
pub(super) struct ActivePerft {
    /// Used for discarding stale job events; monotonic and nonzero.
    pub(super) id: u64,
    /// Used for formatting FEN, status, and move-text output; immutable
    /// root.
    pub(super) root: Position,
    /// Used for reporting the requested enumeration depth.
    pub(super) depth: u32,
    /// Used for checking the requested output family at completion.
    pub(super) format: PerftFormat,
    /// Used for deciding whether castling rows use Chess960 rook-source
    /// notation.
    pub(super) uci_chess960: bool,
    /// Used for cancelling the worker; token shared with it.
    pub(super) stop: Arc<AtomicBool>,
    /// Used for reclaiming the worker on every terminal path.
    pub(super) handle: JoinHandle<()>,
}

/// Used for starting one checked CPU-only perft job without transferring
/// engine state.
///
/// The worker clones the root, runs the requested enumeration behind a
/// panic boundary, and reports completion or panic through the coordinator
/// channel together with the wall time measured inside the worker.
///
/// # Arguments
///
/// * `root` - position to enumerate
/// * `options` - requested depth and output format
/// * `uci_chess960` - whether move text uses Chess960 rook-source notation
/// * `sender` - coordinator channel receiving the completion event
/// * `job_id` - identifier echoed by every event of this job
///
/// # Returns
///
/// Coordinator-side metadata for the running job.
///
/// # Errors
///
/// Returns the operating-system spawn error without starting enumeration.
pub(super) fn start_perft(
    root: &Position,
    options: PerftOptions,
    uci_chess960: bool,
    sender: Sender<CoordinatorEvent>,
    job_id: u64,
) -> io::Result<ActivePerft> {
    let root = root.clone();
    let mut worker_root = root.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let format = options.format;
    let handle = spawn_named_worker("janus-perft", move || {
        let started = Instant::now();
        let outcome = catch_unwind(AssertUnwindSafe(|| match format {
            PerftFormat::Detail => detailed_perft(&mut worker_root, options.depth, &worker_stop)
                .map(FinishedPerft::Detail),
            PerftFormat::Divide => detailed_divide(&mut worker_root, options.depth, &worker_stop)
                .map(FinishedPerft::Divide),
            PerftFormat::Stockfish => checked_divide(&mut worker_root, options.depth, &worker_stop)
                .map(FinishedPerft::Stockfish),
        }));
        let finished_at = Instant::now();
        match outcome {
            Ok(result) => {
                let _ = sender.send(CoordinatorEvent::PerftFinished {
                    job_id,
                    result,
                    elapsed: finished_at.duration_since(started),
                    finished_at,
                });
            }
            Err(_) => {
                let _ = sender.send(CoordinatorEvent::PerftPanicked { job_id });
            }
        }
    })?;
    Ok(ActivePerft {
        id: job_id,
        root,
        depth: options.depth,
        format: options.format,
        uci_chess960,
        stop,
        handle,
    })
}

/// Used for reclaiming a completed perft job and emitting only complete or
/// explicit terminal output.
///
/// Cancellation and counter overflow produce a diagnostic instead of
/// counters so no partial totals are ever reported.
///
/// # Arguments
///
/// * `active` - metadata of the finished job
/// * `result` - complete payload or controlled failure
/// * `elapsed` - wall time measured inside the worker
/// * `output` - sink receiving the report
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn finish_perft<W: Write>(
    active: ActivePerft,
    result: Result<FinishedPerft, PerftError>,
    elapsed: Duration,
    output: &mut W,
) -> io::Result<()> {
    let _ = active.handle.join();
    match result {
        Ok(FinishedPerft::Detail(stats)) => {
            debug_assert_eq!(active.format, PerftFormat::Detail);
            write_perft_detail(output, &active.root, active.depth, stats, elapsed)
        }
        Ok(FinishedPerft::Divide(result)) => {
            debug_assert_eq!(active.format, PerftFormat::Divide);
            write_perft_divide(
                output,
                &active.root,
                active.depth,
                active.uci_chess960,
                &result,
                elapsed,
            )
        }
        Ok(FinishedPerft::Stockfish(result)) => {
            debug_assert_eq!(active.format, PerftFormat::Stockfish);
            write_stockfish_perft(output, &active.root, active.uci_chess960, &result)
        }
        Err(PerftError::Cancelled) => {
            writeln!(output, "info string perft cancelled; no complete totals")
        }
        Err(PerftError::CounterOverflow) => {
            writeln!(
                output,
                "info string perft failed: counter overflow; no complete totals"
            )
        }
    }
}

/// Used for reclaiming a panicked perft worker while emitting no misleading
/// counters or move.
///
/// # Arguments
///
/// * `active` - metadata of the panicked job
/// * `output` - sink receiving the diagnostic
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn finish_panicked_perft<W: Write>(
    active: ActivePerft,
    output: &mut W,
) -> io::Result<()> {
    let _ = active.handle.join();
    writeln!(
        output,
        "info string perft worker panicked; no complete totals"
    )
}

/// Root state reported before a detailed positive-depth enumeration.
///
/// Classified by [`perft_root_status`] and written as one lowercase token
/// in the detailed perft header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PerftRootStatus {
    /// Used for indicating the side to move is neither checked nor
    /// terminal.
    Normal,
    /// Used for indicating the side to move is checked and has a legal
    /// evasion.
    Check,
    /// Used for indicating the side to move is checked with no legal move.
    Checkmate,
    /// Used for indicating the side to move is not checked and has no legal
    /// move.
    Stalemate,
}

impl PerftRootStatus {
    /// Used for retrieving the stable lowercase protocol spelling.
    ///
    /// # Returns
    ///
    /// Static token such as `"checkmate"`.
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Check => "check",
            Self::Checkmate => "checkmate",
            Self::Stalemate => "stalemate",
        }
    }
}

/// Used for classifying check and terminal state without duplicating core
/// legality.
///
/// # Arguments
///
/// * `root` - position to classify
///
/// # Returns
///
/// Root status derived from check state and legal-move availability.
pub(super) fn perft_root_status(root: &Position) -> PerftRootStatus {
    let checked = root.in_check(root.side_to_move());
    let terminal = !root.has_legal_move();
    match (checked, terminal) {
        (true, true) => PerftRootStatus::Checkmate,
        (true, false) => PerftRootStatus::Check,
        (false, true) => PerftRootStatus::Stalemate,
        (false, false) => PerftRootStatus::Normal,
    }
}

/// Used for writing one detailed aggregate with deterministic fields before
/// timing fields.
///
/// # Arguments
///
/// * `output` - sink receiving the report
/// * `root` - enumerated root position
/// * `depth` - requested enumeration depth
/// * `stats` - complete aggregate counters
/// * `elapsed` - wall time measured inside the worker
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_perft_detail<W: Write>(
    output: &mut W,
    root: &Position,
    depth: u32,
    stats: PerftStats,
    elapsed: Duration,
) -> io::Result<()> {
    writeln!(output, "info string perft fen {}", root.to_fen())?;
    writeln!(
        output,
        "info string perft root {}",
        perft_root_status(root).as_str()
    )?;
    writeln!(output, "info string perft depth {depth}")?;
    writeln!(output, "info string perft nodes {}", stats.nodes)?;
    writeln!(output, "info string perft captures {}", stats.captures)?;
    writeln!(output, "info string perft en_passant {}", stats.en_passant)?;
    writeln!(output, "info string perft castles {}", stats.castles)?;
    writeln!(output, "info string perft promotions {}", stats.promotions)?;
    writeln!(output, "info string perft checks {}", stats.checks)?;
    writeln!(output, "info string perft checkmates {}", stats.checkmates)?;
    writeln!(output, "info string perft time_ms {}", elapsed.as_millis())?;
    writeln!(
        output,
        "info string perft nps {}",
        perft_nps(stats.nodes, elapsed)
    )?;
    writeln!(output, "info string perft complete")
}

/// Used for writing detailed divide rows in the actual configured wire-text
/// order.
///
/// Rows are sorted by their formatted move text, followed by the aggregate
/// total and one summary line.
///
/// # Arguments
///
/// * `output` - sink receiving the report
/// * `root` - enumerated root position
/// * `depth` - requested enumeration depth
/// * `uci_chess960` - whether move text uses Chess960 rook-source notation
/// * `result` - per-root-move counters and total
/// * `elapsed` - wall time measured inside the worker
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_perft_divide<W: Write>(
    output: &mut W,
    root: &Position,
    depth: u32,
    uci_chess960: bool,
    result: &PerftDivideResult,
    elapsed: Duration,
) -> io::Result<()> {
    let mut rows: Vec<(String, PerftStats)> = result
        .entries
        .iter()
        .map(|entry| {
            (
                root.uci_move_string(entry.root_move, uci_chess960),
                entry.stats,
            )
        })
        .collect();
    rows.sort_by(|left, right| left.0.cmp(&right.0));
    for (mv, stats) in &rows {
        writeln!(
            output,
            "info string perft divide {mv} nodes {} captures {} en_passant {} castles {} promotions {} checks {} checkmates {}",
            stats.nodes,
            stats.captures,
            stats.en_passant,
            stats.castles,
            stats.promotions,
            stats.checks,
            stats.checkmates
        )?;
    }
    let total = result.total;
    writeln!(
        output,
        "info string perft total nodes {} captures {} en_passant {} castles {} promotions {} checks {} checkmates {}",
        total.nodes,
        total.captures,
        total.en_passant,
        total.castles,
        total.promotions,
        total.checks,
        total.checkmates
    )?;
    writeln!(
        output,
        "info string perft summary depth {depth} moves {} nodes {} time_ms {} nps {}",
        rows.len(),
        total.nodes,
        elapsed.as_millis(),
        perft_nps(total.nodes, elapsed)
    )?;
    writeln!(output, "info string perft complete")
}

/// Used for writing node-only rows and the exact Stockfish-compatible final
/// total shape.
///
/// Rows are sorted by their formatted move text and written without the
/// `info string` prefix.
///
/// # Arguments
///
/// * `output` - sink receiving the report
/// * `root` - enumerated root position
/// * `uci_chess960` - whether move text uses Chess960 rook-source notation
/// * `result` - per-root-move node counts and total
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_stockfish_perft<W: Write>(
    output: &mut W,
    root: &Position,
    uci_chess960: bool,
    result: &PerftNodeResult,
) -> io::Result<()> {
    let mut rows: Vec<(String, u64)> = result
        .entries
        .iter()
        .map(|entry| {
            (
                root.uci_move_string(entry.root_move, uci_chess960),
                entry.nodes,
            )
        })
        .collect();
    rows.sort_by(|left, right| left.0.cmp(&right.0));
    for (mv, nodes) in rows {
        writeln!(output, "{mv}: {nodes}")?;
    }
    writeln!(output, "Nodes searched: {}", result.total_nodes)
}

/// Used for converting monotonic elapsed time and complete nodes into a
/// saturated rate.
///
/// The elapsed time is clamped to at least one nanosecond, and rates wider
/// than `u64` saturate at [`u64::MAX`].
///
/// # Arguments
///
/// * `nodes` - complete node total
/// * `elapsed` - wall time of the enumeration
///
/// # Returns
///
/// Nodes per second.
pub(super) fn perft_nps(nodes: u64, elapsed: Duration) -> u64 {
    let nanos = elapsed.as_nanos().max(1);
    let nps = u128::from(nodes).saturating_mul(1_000_000_000) / nanos;
    u64::try_from(nps).unwrap_or(u64::MAX)
}
