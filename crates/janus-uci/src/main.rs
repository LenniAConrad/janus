#![warn(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// A binary crate exports nothing, so a `pub` item below the crate root is
// `pub(crate)` written long; the lint keeps the modules from drifting back to it.
#![deny(unreachable_pub)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
// Pass single-use input iterators directly instead of staging a collection.
#![warn(clippy::needless_collect)]
// Borrow inputs until a job or queued command actually needs to own them.
#![warn(clippy::needless_pass_by_value, clippy::redundant_clone)]

//! Universal Chess Interface process boundary for Janus.
//!
//! A coordinator thread remains responsive to protocol commands while one
//! owned search or developer-perft job runs in the background. Only the coordinator writes to
//! standard output, preserving line ordering and one final `bestmove` per
//! accepted search during normal operation. The binary exposes dependency-free
//! alpha-beta and MCTS search, bounded helper threads, `MultiPV`, evaluator
//! selection, clock management, checked perft diagnostics, and Chess960 wire
//! formatting.
//!
//! # Protocol flow
//!
//! Three kinds of thread meet in one bounded channel of `CoordinatorEvent`s.
//! The `janus-uci-input` thread reads lines with a length cap, parses each into
//! a `Command` and sends it; a line that does not parse is reported as an event
//! rather than dropped, so a malformed `go` still gets its `bestmove`. The
//! coordinator loop in `coordinator` is the sole consumer and the sole writer of
//! standard output: it applies idle commands (`position`, `setoption`,
//! `ucinewgame`, `eval`, `bench`) in arrival order, and starts at most one
//! background search, perft or benchmark. Its
//! workers report progress back through the same channel, tagged with the job's
//! id so a stale event from a finished job is ignored. Bounded non-ponder
//! searches, perft and benchmarks finish before queued commands run. `stop`, `quit`, `ponderhit` and
//! `isready` act immediately during these jobs. Every other command
//! waits in order. Readiness acknowledges receipt without applying pending
//! changes. Infinite and ponder searches retain command-triggered cancellation,
//! immediate `uci`/`debug`/unknown responses and ordered readiness barriers.
//! Their `ponderhit` follows the latest queued job, or the active search when
//! no job is queued.
//! The reader reserves bytes for commands that can be deferred. Controls use
//! no credit. A command waiting for space holds up later lines on the same input.
//! Fatal input/output errors cancel and join the worker.
//! `quit` discards the queue, stops the running job and exits once that job has
//! reported. Clean EOF drains finite work and releases searches that still
//! need a controller. Each admitted search returns one `bestmove`.
//!
//! # Module map
//!
//! This file declares the UCI modules and keeps the process entry, build
//! identity, and legacy export anchors. Modules own the protocol work:
//!
//! * `cli`: process arguments, version and help output, and one-shot commands.
//! * `input`: bounded line reading, timestamps and deferred-command credit.
//! * `workers`: parked search threads and alpha-beta pool construction and preparation.
//! * `coordinator`: the loop that handles every event in arrival order over
//!   the one active job and the pending queue.
//! * `state`: the events every thread sends the coordinator and the
//!   `EngineState` it owns.
//! * `commands`: idle commands and position replay.
//! * `pending`: byte-bounded deferred commands and ordered control markers.
//! * `options`: `setoption` parsing, range checks and refusals.
//! * `evaluator`: `JanusEvaluator`, the `Eval` request types and the loader.
//! * `backend`: evaluator installation, BT4 backend reporting, thread notes.
//! * `search`, `parallel`, `limits`: starting and finishing a search, the
//!   Lazy-SMP pool, and `go` limit and clock resolution.
//! * `perft`, `memory`, `report`: developer perft jobs, host memory and hash
//!   admission, and protocol output including the board display.
//! * `protocol`, `bench`: the bounded command grammar and the `bench` workload.
//!
//! # Evaluator selection
//!
//! Two options interact and their contract is load-bearing:
//!
//! * `Eval` chooses which evaluator plays: `Auto` (the default: the loaded
//!   file's family, or Classical without a file), `Classical` (hand-crafted
//!   evaluation), `CompactNNUE`, `UpstreamNNUE`, `SF19NNUE`, `SMALLNNUE`,
//!   `CNN`, or `BT4`.
//! * `Eval File` loads a network from disk; an empty value or the
//!   case-insensitive `<empty>` placeholder clears the cached network.
//!
//! A successful `Eval File` load preserves explicit `Eval=Classical`, caching
//! the network for a later family selection. Otherwise it installs the loaded
//! family. A prior explicit neural selection remains the requested family:
//! if the new model does not satisfy it, `go`, `eval` and `bench` refuse the
//! mismatch until the caller selects that family or loads a compatible model.
//! With default or explicit `Eval=Auto`, the loaded family becomes active
//! immediately, including when Auto follows an explicit Classical selection.
//! A failed load leaves the cached model in place but refuses `go`, `eval`
//! and `bench` until a later load succeeds, except while `Eval=Classical` is
//! the explicit request: Classical plays in either option order, and a later
//! Auto or neural `Eval` brings the refusal back rather than playing the older model.
//! A `setoption name Eval File` line the reader refuses, for its length or for
//! a path that is not UTF-8, counts as a failed load.
//! Clearing `Eval File` also clears its load refusal and activates Classical,
//! dropping the old network from the searchers. Already-Classical searchers
//! keep their state. Explicit neural selections remain unsatisfied until a
//! compatible network is loaded.
//! `isready` acknowledges command handling; it does not certify a successful
//! load or clear any outstanding configuration refusal.
//!
//! This ordering independence matters because match harnesses send both options
//! at engine start and do not guarantee an order; a harness that set
//! `Eval=Classical` must never end up playing a network it also loaded.
//! `eval_file_does_not_override_an_explicit_classical_selection` pins both
//! directions.
//!
//! # Stability
//!
//! This crate is workspace-internal: the workspace manifest sets
//! `publish = false`, and as a binary it exports no Rust API, so nothing in it
//! carries a semantic-versioning guarantee. The supported contract is the UCI
//! and command-line interface of the `janus` binary, documented in
//! `docs/COMMANDS.md`.

/// Evaluator installation into the worker pools, BT4 backend reporting and the
/// threading notes that follow a configuration change.
mod backend;

/// Fixed-corpus benchmark and deterministic fingerprint implementation.
mod bench;

/// Process arguments, command-line modes and version reporting.
mod cli;

/// Idle commands and position replay between searches.
mod commands;

/// The coordinator loop: one event handler per command and job event over the
/// single active job and the pending queue.
mod coordinator;

/// Host CPU detection for tier recommendations.
#[cfg(target_arch = "x86_64")]
mod cpu_tier;

/// The evaluator families behind the `Eval` option and the loader that
/// recognises a model file's family.
mod evaluator;

/// Reading and forwarding bounded UCI records on the reader thread.
mod input;

/// Search limits resolved from `go` options, the clock and the ponder state.
mod limits;

/// Poison recovery for shared policy networks in unwinding builds.
#[cfg(any(feature = "cnn", feature = "bt4"))]
mod lock;

/// Host memory budget and the translation of a `Hash` request into table
/// entries the machine can actually admit.
mod memory;

/// The advertised option table and `setoption` handling: option parsing, range
/// checks and the engine changes that follow.
mod options;

/// The Lazy-SMP alpha-beta pool: parked helper dispatch and collection, result
/// aggregation and progress relay.
mod parallel;

/// Deferred commands, their byte charges and ordered control markers.
mod pending;

/// Developer perft jobs: the background worker for `go perft` and the lines it
/// reports.
mod perft;

/// Bounded parser for commands received from a UCI controller.
///
/// Supplies the `Command` grammar together with the `go`, `perft`, and
/// `position` option types, plus the bounded line reader used by the
/// dedicated input thread.
mod protocol;

/// Search progress and result output: the `info` and `bestmove` lines of both
/// search modes.
mod report;

/// Search jobs: starting one in the background and finishing it, for both
/// search modes.
mod search;

/// Coordinator events and the engine state the coordinator owns.
mod state;

/// Fallible thread and alpha-beta pool construction.
mod workers;

/// Win-rate calibration of reported `cp` and `wdl` values per evaluator.
mod win_rate;

use evaluator::{EvaluatorKind, EvaluatorSelection, JanusEvaluator};
use janus_core::Position;
use janus_engine::{AlphaBeta, Classical};
use parallel::HelperSpawnFailure;
use state::{CoordinatorEvent, EngineState, SearchMode};
use std::time::Duration;

/// Build identity reported by `janus --version`, independent of the UCI name.
const ENGINE_VERSION: &str = env!("JANUS_ENGINE_VERSION");

/// The source revision reported for reproducing or diagnosing a build.
const SOURCE_COMMIT: &str = env!("JANUS_BUILD_COMMIT");

/// Used for the `UCI_EngineAbout` text a GUI may show in its engine
/// dialog. Build identity remains available through `janus --version`.
const ENGINE_ABOUT: &str =
    "Janus, a UCI chess engine by Lennart A. Conrad: https://github.com/LenniAConrad/janus";

/// Used for bounding the number of independent alpha-beta workers exposed
/// through UCI.
///
/// The `Threads` spin option advertises this value as its maximum, and
/// [`workers::alpha_beta_workers`] clamps every requested pool size to it.
const MAX_SEARCH_THREADS: usize = 1_024;
/// Used for bounding the number of ranked principal variations reported by
/// alpha-beta.
///
/// The `MultiPV` spin option advertises this value as its maximum. It is
/// above the most legal moves any position has (218), so an analysis GUI that
/// asks for every line is never refused; the search reports one line per
/// legal root move and stops there.
const MAX_MULTI_PV: usize = 256;
/// Used for bounding parsed input and progress events waiting for the UCI
/// coordinator.
///
/// Backpressure at this boundary prevents a fast stdin producer from turning
/// lines bounded at 128 KiB ([`protocol::MAX_LINE_BYTES`]) into unbounded
/// process memory while a search worker is completing a non-interruptible
/// evaluation.
const COORDINATOR_QUEUE_CAPACITY: usize = 128;
/// Used for sizing the aggregate transposition-table budget in mebibytes
/// before any `Hash` option arrives.
///
/// Advertised as the `Hash` spin default and applied by
/// [`EngineState::new`].
const DEFAULT_HASH_MB: usize = 32;
/// Used for bounding the accepted aggregate transposition-table budget in
/// mebibytes.
///
/// The `Hash` spin option advertises this value as its maximum, and
/// [`workers::alpha_beta_workers`] clamps the configured budget to it.
const MAX_HASH_MB: usize = 1_048_576;
/// Used for reserving safety time subtracted from clock-derived move
/// budgets before any `Move Overhead` option arrives.
///
/// Advertised as the `Move Overhead` spin default.
const DEFAULT_MOVE_OVERHEAD_MS: u64 = 10;
/// Used for bounding the accepted `Move Overhead` setting in milliseconds.
///
/// The `Move Overhead` spin option advertises this value as its maximum.
const MAX_MOVE_OVERHEAD_MS: u64 = 5_000;
/// Used for bounding the intended silence between complete MCTS progress
/// snapshots in milliseconds.
///
/// Unbounded and ponder MCTS jobs pass this interval to the progress-aware
/// search so periodic `info` lines keep flowing.
#[cfg(feature = "mcts")]
const MCTS_INFO_INTERVAL_MS: u64 = 250;
/// Used for bounding the GPU ordinal accepted through the UCI `BT4 Device`
/// selector.
///
/// The `BT4 Device` spin option advertises this value as its maximum.
#[cfg(feature = "bt4")]
const MAX_BT4_DEVICE_INDEX: usize = 15;
/// Used for defaulting the minimum remaining depth at which boundary
/// tablebase positions are probed.
///
/// The `SyzygyProbeDepth` spin option advertises this value as its default.
const DEFAULT_SYZYGY_PROBE_DEPTH: u8 = 4;
/// Used for bounding the accepted `SyzygyProbeDepth` setting.
///
/// The `SyzygyProbeDepth` spin option advertises this value as its maximum.
const MAX_SYZYGY_PROBE_DEPTH: u8 = 100;
/// Used for defaulting and bounding the probed piece count.
///
/// Syzygy tables exist up to seven men, so the `SyzygyProbeLimit` spin
/// option advertises this value as both its default and maximum.
const MAX_SYZYGY_PROBE_LIMIT: u8 = 7;

/// Used for evaluating a position with the released classical evaluator.
///
/// # Arguments
///
/// * `position` - position to evaluate
///
/// # Returns
///
/// Calibrated side-to-move classical score.
fn classical_evaluate_position(position: &Position) -> i32 {
    Classical::evaluate_position(position)
}

/// Used for taking the per-move overhead out of a **soft** target without
/// letting it consume the target.
///
/// The overhead is an absolute latency allowance, so the **hard** deadline pays
/// it in full — that is what keeps the engine from flagging, and this function
/// is deliberately not applied there. The soft target is only the point at
/// which a new iteration is no longer started, and overshooting it is caught by
/// the hard deadline, so paying the whole overhead there as well charges the
/// same latency twice.
///
/// Cap the deduction at a quarter of the soft target so overhead cannot
/// consume a short budget.
///
/// # Arguments
///
/// * `soft` - soft target before the overhead is taken out
/// * `overhead` - configured `Move Overhead`
///
/// # Returns
///
/// The soft target the search should be given.
fn soft_target_after_overhead(soft: Duration, overhead: Duration) -> Duration {
    let overhead = overhead.min(soft / 4);
    soft.saturating_sub(overhead)
}

/// Integration tests for the UCI shell.
///
/// Covers handshake and option handling, the search lifecycle across
/// alpha-beta and MCTS, ponder and stop semantics, and the bounded developer
/// perft extension.
/// Dispatches the process mode and propagates its status to the caller.
fn main() {
    std::process::exit(cli::entry());
}

#[cfg(test)]
mod tests;
