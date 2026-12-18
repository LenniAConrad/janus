//! Coordinator events and the engine state the coordinator owns.
//!
//! `CoordinatorEvent` is the one message type every thread sends the
//! coordinator; `EngineState` is everything a command can change or a job
//! borrows: the position and its history, the configured options, the worker
//! pools and the cached evaluator. A background job takes the pieces it needs
//! out of the state when it starts and hands them back through its finished
//! event, so the coordinator is the only owner at any moment. The coordinator
//! loop itself lives in `coordinator.rs`.

use super::evaluator::{EvaluatorKind, EvaluatorSelection, JanusEvaluator};
use super::limits::PonderState;
use super::memory::{available_memory_bytes, hash_memory_cap_mb, write_alpha_beta_admission};
use super::parallel::HelperThreads;
use super::perft::{ActivePerft, FinishedPerft};
use super::protocol::Command;
use super::win_rate::ScoreScale;
use super::workers::{alpha_beta_workers, clear_alpha_beta_workers, ParkedWorker, WorkerTask};
use super::{
    HelperSpawnFailure, DEFAULT_HASH_MB, DEFAULT_MOVE_OVERHEAD_MS, DEFAULT_SYZYGY_PROBE_DEPTH,
    MAX_SEARCH_THREADS, MAX_SYZYGY_PROBE_LIMIT,
};
use janus_core::{PerftError, Position};
use janus_engine::syzygy::{SyzygyConfig, Tablebases, DEFAULT_CACHE_MIB};
use janus_engine::{AlphaBeta, SearchError, SearchInfo, SearchResult};
#[cfg(feature = "bt4")]
use janus_engine::{Bt4Backend, Bt4BackendStatus};
#[cfg(feature = "mcts")]
use janus_engine::{Mcts, MctsResult, DEFAULT_MCTS_TREE_NODE_LIMIT};
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
#[cfg(test)]
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[cfg(janus_uci_tuning)]
#[rustfmt::skip]
#[path = "tuning/state.rs"]
mod tuning;

/// Search algorithm selected for the next UCI `go` command.
///
/// Stored in [`EngineState::search_mode`] and changed through the `Search`
/// combo option; [`ActiveSearch::mode`] records the algorithm actually
/// running.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SearchMode {
    /// Used for selecting iterative-deepening negamax alpha-beta search.
    AlphaBeta,
    /// Used for selecting single-thread PUCT Monte Carlo tree search.
    #[cfg(feature = "mcts")]
    Mcts,
}

/// Messages serialized through the coordinator's multi-producer channel.
///
/// The input thread, search workers, and perft workers all send these events
/// into one [`mpsc`](std::sync::mpsc) channel; the coordinator loop in
/// [`run_coordinator`](super::coordinator::run_coordinator) is the only
/// consumer.
pub(super) enum CoordinatorEvent {
    /// Completion, cancellation or recovered panic of an interactive benchmark.
    BenchFinished {
        /// Identifier of the worker whose owned resources can be reclaimed.
        job_id: u64,
        /// Complete fixed-corpus report; interrupted workloads contain no signature.
        result: io::Result<Vec<u8>>,
        /// Worker completion time before channel delivery or protocol output.
        finished_at: Instant,
    },
    /// Used for delivering a successfully parsed command from the input
    /// thread.
    Command(Command),
    /// A parsed or recovered command whose notices travel with it.
    DecoratedCommand {
        /// Command to dispatch through the normal admission path.
        command: Command,
        /// Reasons to print before the command's own output.
        diagnostics: super::input::InputDiagnostics,
        /// Read instant for a decorated `ponderhit`.
        received_at: Instant,
    },
    /// A notice for an input line that has no ordered command.
    InputDiagnostics(super::input::InputDiagnostics),
    /// Reports a recoverable parse error that has no ordered reply or state change.
    ParseError(String),
    /// Used for delivering a `ponderhit` with the instant the input thread
    /// read it, so the clock it activates runs from there rather than from
    /// when the coordinator got to it (`JAN-REVIEW-TM03-PONDERHIT`).
    PonderHit {
        /// Used for the instant the line was read.
        received_at: Instant,
    },
    /// Used for signalling end of input with an optional fatal reader error.
    InputClosed(Option<io::Error>),
    /// Used for delivering one completed alpha-beta principal-variation
    /// line.
    AlphaBetaInfo {
        /// Used for matching the line to the search that produced it.
        search_id: u64,
        /// Used for reporting the one-based rank of this line in its
        /// completed `MultiPV` batch.
        multipv: usize,
        /// Used for carrying completed-depth search statistics and the
        /// principal variation.
        info: SearchInfo,
    },
    /// Used for delivering one in-iteration progress report of the main
    /// alpha-beta worker (`JAN-UCI-011`).
    ///
    /// Kept apart from [`Self::AlphaBetaInfo`] so a progress report is never
    /// formatted as a search result, never takes a `MultiPV` rank and never
    /// takes part in the duplicate-batch suppression of the iteration lines.
    AlphaBetaProgress {
        /// Used for matching the report to the search that produced it.
        search_id: u64,
        /// Used for carrying the work counters and the root move under
        /// search; its score and principal variation are the previous
        /// completed iteration's and are not rendered.
        info: SearchInfo,
    },
    /// Used for delivering a complete intermediate MCTS progress snapshot.
    #[cfg(feature = "mcts")]
    MctsInfo {
        /// Used for matching the snapshot to the search that produced it.
        search_id: u64,
        /// Used for carrying an internally consistent MCTS tree summary.
        result: MctsResult,
        /// Used for reporting wall-clock time elapsed since the job began.
        elapsed: Duration,
    },
    /// Used for returning a background search job and its owned searcher on
    /// success.
    SearchFinished {
        /// Used for matching the completion to the identifier assigned when
        /// the job started.
        search_id: u64,
        /// Used for carrying the algorithm-specific result and reusable
        /// engine state.
        search: FinishedSearch,
        /// Worker completion time before channel delivery or protocol output.
        finished_at: Instant,
    },
    /// Used for reporting a panic caught at the background worker boundary.
    SearchPanicked {
        /// Used for matching the panic to the identifier assigned when the
        /// job started.
        search_id: u64,
        /// Used for naming the algorithm whose state must be rebuilt after
        /// the panic.
        mode: SearchMode,
    },
    /// Used for returning one background perft job on success.
    PerftFinished {
        /// Used for matching the completion to the identifier assigned when
        /// the job started.
        job_id: u64,
        /// Used for carrying complete counters or a controlled
        /// cancellation/overflow result.
        result: Result<FinishedPerft, PerftError>,
        /// Used for reporting monotonic wall time observed entirely inside
        /// the worker.
        elapsed: Duration,
        /// Worker completion time before channel delivery or protocol output.
        finished_at: Instant,
    },
    /// Used for reporting a panic caught at the background perft worker
    /// boundary.
    PerftPanicked {
        /// Used for matching the panic to the identifier assigned when the
        /// job started.
        job_id: u64,
    },
}

/// Algorithm-specific state returned by a completed background job.
///
/// Ownership of the searcher travels with the result so the coordinator can
/// restore it into [`EngineState`] before emitting `bestmove`.
pub(super) enum FinishedSearch {
    /// Used for returning the reusable alpha-beta worker pool and ranked
    /// search result.
    AlphaBeta {
        /// Used for restoring Lazy-SMP workers retaining local heuristics
        /// and one shared table.
        workers: Vec<AlphaBeta<JanusEvaluator>>,
        /// The reusable helper threads, all idle once this event is sent.
        helpers: HelperThreads,
        /// Used for carrying ranked lines or a validated search-start
        /// failure.
        result: Result<Vec<SearchResult>, SearchError>,
        /// Used for reporting the first helper that the operating system
        /// refused to start, if any.
        helper_spawn_failure: Option<HelperSpawnFailure>,
        /// Used for reporting helpers that started but could not admit their
        /// per-search workspace.
        helper_workspace_refusals: usize,
    },
    /// Used for returning the reusable MCTS searcher and its final tree
    /// summary.
    #[cfg(feature = "mcts")]
    Mcts {
        /// Used for restoring the searcher retaining the selected evaluator
        /// and configuration.
        searcher: Mcts<JanusEvaluator>,
        /// Used for carrying the final complete search snapshot.
        result: MctsResult,
        /// Used for reporting the search duration captured by the worker before completion
        /// delivery; excludes time waiting for a deferred bestmove release.
        elapsed: Duration,
    },
}

/// The single background owner admitted by the responsive coordinator.
///
/// At most one job runs at a time; every other state-changing command
/// received meanwhile waits for completion; infinite and ponder jobs request stop.
pub(super) enum ActiveJob {
    /// Fixed-corpus benchmark with isolated workers and cooperative cancellation.
    Bench(Box<super::bench::ActiveBench>),
    /// Used for tracking a normal alpha-beta or MCTS search.
    Search(Box<ActiveSearch>),
    /// Used for tracking a checked CPU-only developer perft enumeration.
    Perft(Box<ActivePerft>),
}

impl ActiveJob {
    /// Ordinary queued commands wait for a benchmark, perft or non-ponder bounded search.
    pub(super) fn finishes_by_itself(&self) -> bool {
        !matches!(self, Self::Search(search) if search.defer_until_stop)
    }

    /// A mate target alone may never be proved. Without a reader to send stop,
    /// release it as well as searches that explicitly wait for a controller.
    pub(super) fn needs_stop_at_eof(&self) -> bool {
        matches!(self, Self::Search(search) if search.defer_until_stop || search.mate_only)
    }

    /// Used for retrieving the identifier shared with completion events.
    ///
    /// # Returns
    ///
    /// Monotonic nonzero job identifier.
    pub(super) fn id(&self) -> u64 {
        match self {
            Self::Search(search) => search.id,
            Self::Perft(perft) => perft.id,
            Self::Bench(bench) => bench.id,
        }
    }

    /// Used for requesting bounded cancellation and authorizing any deferred
    /// search result.
    ///
    /// A search additionally records that release was requested so a
    /// naturally completed infinite result may be emitted; perft only raises
    /// its stop token.
    pub(super) fn request_stop(&mut self) {
        match self {
            Self::Search(search) => {
                search.release_requested = true;
                search.stop.store(true, Ordering::Relaxed);
            }
            Self::Perft(perft) => perft.stop.store(true, Ordering::Relaxed),
            Self::Bench(bench) => bench.stop.store(true, Ordering::Relaxed),
        }
    }

    /// Used for taking the search named by a completion or release, preserving
    /// any other job in `slot`.
    ///
    /// # Arguments
    ///
    /// * `slot` - the single background-job slot
    /// * `search_id` - identifier authorized to reclaim the search
    ///
    /// # Returns
    ///
    /// The matching search, or [`None`] with `slot` untouched when it was
    /// empty, held perft or belonged to a different identifier.
    pub(super) fn take_search(
        slot: &mut Option<Self>,
        search_id: u64,
    ) -> Option<Box<ActiveSearch>> {
        match slot.take() {
            Some(Self::Search(search)) if search.id == search_id => Some(search),
            other => {
                *slot = other;
                None
            }
        }
    }

    /// Used for taking the perft job named by a completion, preserving any
    /// other job in `slot`.
    ///
    /// # Arguments
    ///
    /// * `slot` - the single background-job slot
    /// * `job_id` - identifier authorized to reclaim the perft job
    ///
    /// # Returns
    ///
    /// The matching perft job, or [`None`] with `slot` untouched when it was
    /// empty, held a search or belonged to a different identifier.
    pub(super) fn take_perft(slot: &mut Option<Self>, job_id: u64) -> Option<Box<ActivePerft>> {
        match slot.take() {
            Some(Self::Perft(perft)) if perft.id == job_id => Some(perft),
            other => {
                *slot = other;
                None
            }
        }
    }

    /// Used for retrieving mutable search metadata when this job is not
    /// perft.
    ///
    /// # Returns
    ///
    /// Mutable [`ActiveSearch`] reference, or [`None`] for a perft job.
    pub(super) fn search_mut(&mut self) -> Option<&mut ActiveSearch> {
        match self {
            Self::Search(search) => Some(search),
            Self::Perft(_) | Self::Bench(_) => None,
        }
    }

    /// Used for retrieving shared search metadata when this job is not
    /// perft.
    ///
    /// # Returns
    ///
    /// Shared [`ActiveSearch`] reference, or [`None`] for a perft job.
    pub(super) fn search_ref(&self) -> Option<&ActiveSearch> {
        match self {
            Self::Search(search) => Some(search),
            Self::Perft(_) | Self::Bench(_) => None,
        }
    }
}

/// Coordinator-owned metadata for the single active search job.
///
/// Its booleans represent independent output capabilities and lifecycle facts,
/// rather than mutually exclusive states that would form one useful enum.
// show_wdl and uci_chess960 are independent per-job output facts, not states of one
// lifecycle, so an enum would not model them.
#[allow(clippy::struct_excessive_bools)]
pub(super) struct ActiveSearch {
    /// Used for discarding stale job events; monotonic and nonzero.
    pub(super) id: u64,
    /// Used for recording the algorithm executing in the job.
    pub(super) mode: SearchMode,
    /// Used for formatting PV and best-move output; immutable root.
    pub(super) root: Position,
    /// Used for cancelling the job; token shared with every worker.
    pub(super) stop: Arc<AtomicBool>,
    /// A simulated one-shot worker used by coordinator teardown tests.
    #[cfg(test)]
    pub(super) test_handle: Option<JoinHandle<()>>,
    /// Used for deciding whether UCI info lines include approximate WDL
    /// values.
    pub(super) show_wdl: bool,
    /// Used for converting alpha-beta scores into `cp` and `wdl` output;
    /// fixed by the evaluator the job started with.
    pub(super) score_scale: ScoreScale,
    /// Used for deciding how many ranked lines an MCTS snapshot reports.
    ///
    /// Present only with the `mcts` feature: alpha-beta takes its line count
    /// when the job starts, so only the MCTS snapshot path reads it here, and a
    /// build without MCTS would carry a field nothing reads.
    #[cfg(feature = "mcts")]
    pub(super) multi_pv: usize,
    /// Used for deciding whether castling moves use Chess960 rook-source
    /// notation.
    pub(super) uci_chess960: bool,
    /// Used for holding back a naturally completed result until an explicit
    /// stop.
    pub(super) defer_until_stop: bool,
    /// A positive mate target with no independent resource limit.
    pub(super) mate_only: bool,
    /// Used for recording that a command authorized release of a deferred
    /// result.
    pub(super) release_requested: bool,
    /// Used for retaining the live ponder transition until the first
    /// matching `ponderhit`.
    pub(super) ponder: Option<PonderState>,
    /// Used for retaining a naturally completed infinite or ponder result
    /// until release.
    pub(super) completion: Option<FinishedSearch>,
}

/// Independent refusals for search-algorithm, evaluator and model requests.
///
/// Numeric resource options reject invalid values transactionally and keep
/// their previous settings; those diagnostics never enter this refusal state.
///
/// Correcting an option clears only its own entry. A failed `Eval File` stays
/// recorded until a later load succeeds or the file is cleared, but is not
/// enforced while `Eval=Classical` is the explicit request: a successful load would not
/// displace Classical either, so the outcome must not depend on whether the
/// file option arrived before or after `Eval`. Selecting a neural family
/// enforces it again, so no selection can accept an older cached model in
/// place of the file that failed.
#[derive(Default)]
pub(super) struct OptionFailures {
    /// Used for retaining a search algorithm request that is unknown or unavailable in
    /// this build, or whose `setoption` line the reader refused.
    pub(super) search: Option<String>,
    /// Used for retaining an evaluator selection that could not be parsed, or
    /// whose `setoption` line the reader refused.
    pub(super) eval: Option<String>,
    /// Used for retaining a network file request that could not be loaded, or
    /// whose `setoption` line the reader refused.
    pub(super) eval_file: Option<String>,
}

impl OptionFailures {
    /// Used for returning one outstanding refusal in stable option order.
    ///
    /// The remaining refusals survive reporting and correction of this one.
    ///
    /// # Arguments
    ///
    /// * `classical_requested` - whether `Eval=Classical` is the explicit
    ///   request, which leaves a failed `Eval File` recorded but unenforced
    ///
    /// # Returns
    ///
    /// The first enforced refusal, or `None` when every request is satisfied.
    pub(super) fn first(&self, classical_requested: bool) -> Option<&str> {
        [
            self.search.as_deref(),
            self.eval.as_deref(),
            self.enforced_eval_file(classical_requested),
        ]
        .into_iter()
        .flatten()
        .next()
    }

    /// Used for returning the failed `Eval File` refusal when it applies.
    ///
    /// # Arguments
    ///
    /// * `classical_requested` - whether `Eval=Classical` is the explicit request
    ///
    /// # Returns
    ///
    /// The recorded refusal, or `None` when none is recorded or explicit
    /// Classical makes the file irrelevant to what plays.
    pub(super) fn enforced_eval_file(&self, classical_requested: bool) -> Option<&str> {
        if classical_requested {
            None
        } else {
            self.eval_file.as_deref()
        }
    }
}

/// Mutable engine configuration and reusable search state while idle.
///
/// The boolean fields are independent UCI check options and protocol flags,
/// not competing lifecycle states.
// Each bool is an independent UCI check option or protocol flag, as the item doc says,
// so one enum over their combinations would not describe the configuration.
#[allow(clippy::struct_excessive_bools)]
pub(super) struct EngineState {
    /// Whether this session has sent its first UCI identity and startup advisory.
    pub(super) uci_identified: bool,
    /// Used for rooting the next search; established by the latest valid
    /// `position` command.
    pub(super) position: Position,
    /// Used for repetition detection; keys preceding the current position.
    pub(super) previous_keys: Vec<u64>,
    /// Used for retaining the newest real game positions ending at the root, bounded by
    /// the shared CNN/BT4 temporal input window. Repetition uses all `previous_keys`.
    pub(super) position_history: Vec<Position>,
    /// Used for constructing newly rebuilt searchers.
    pub(super) active_evaluator: JanusEvaluator,
    /// Used for caching the last successfully loaded neural evaluator, if
    /// any.
    pub(super) loaded_evaluator: Option<JanusEvaluator>,
    /// Used for holding the current valid `Eval` selection, initially Auto and never absent.
    ///
    /// An explicit Classical selection prevents later successful file loads
    /// from activating the network. Neural selections remain admission
    /// requirements even if a later file load installs a different family.
    /// Auto follows the cached family, or Classical without a cached model.
    pub(super) requested_evaluator: EvaluatorSelection,
    /// Used for retaining failed option requests independently until corrected or replaced.
    ///
    /// Two cases reach here that the kind comparison cannot see: an `Eval`
    /// value that does not name any evaluator, which leaves
    /// `requested_evaluator` holding whatever it held before, and an
    /// `Eval File` that failed to load when no `Eval` was named at all. Both
    /// leave the engine playing Classical while the operator believes
    /// otherwise.
    pub(super) option_failures: OptionFailures,
    /// Used for retaining a refused `position`, cleared by an accepted position or `ucinewgame`.
    ///
    /// Kept apart from `option_failures` because the two are cleared by
    /// different things. An accepted `position` must not clear a failed
    /// evaluator or search-algorithm request; correcting an option must not
    /// authorize play from a position whose replay was rejected.
    pub(super) rejected_position: Option<String>,
    /// Used for transactional reloads; source path of the cached evaluator.
    pub(super) loaded_evaluator_path: Option<String>,
    /// Runtime path from the build, consumed on demand or superseded by an
    /// explicit Eval File request.
    pub(super) pending_default_eval_file: Option<String>,
    /// Used for selecting the BT4 execution backend on the next model load
    /// or reload.
    #[cfg(feature = "bt4")]
    pub(super) bt4_backend: Bt4Backend,
    /// Used for selecting the zero-based vendor device ordinal of BT4 GPU
    /// backends.
    #[cfg(feature = "bt4")]
    pub(super) bt4_device: usize,
    /// Used for de-duplicating diagnostics; last active BT4 backend state
    /// emitted through the UCI stream.
    #[cfg(feature = "bt4")]
    pub(super) reported_bt4_status: Option<Bt4BackendStatus>,
    /// Used for alpha-beta search; workers with a local table at one thread
    /// or one shared table.
    pub(super) alpha_beta: Vec<AlphaBeta<JanusEvaluator>>,
    /// Idle helper mailboxes, lent to the leader until the job completes.
    pub(super) helper_threads: HelperThreads,
    /// The parked leader shared by the alpha-beta and MCTS job paths.
    pub(super) search_thread: Option<ParkedWorker<WorkerTask, ()>>,
    /// Whether the next idle readiness barrier or search must build the pool
    /// from the requested configuration. An empty, admitted pool instead means
    /// allocation failed and must not be retried by every readiness request.
    pub(super) alpha_beta_dirty: bool,
    /// Used for MCTS search; absent only while owned by a background job.
    #[cfg(feature = "mcts")]
    pub(super) mcts: Option<Mcts<JanusEvaluator>>,
    /// Used for capping arena nodes allocated by one MCTS invocation.
    #[cfg(feature = "mcts")]
    pub(super) mcts_tree_nodes: usize,
    /// Used for selecting the algorithm of the next search.
    pub(super) search_mode: SearchMode,
    /// Used for recording the requested alpha-beta worker count before
    /// evaluator-specific caps.
    pub(super) search_threads: usize,
    /// Used for sizing the aggregate transposition-table budget in
    /// mebibytes.
    pub(super) hash_mb: usize,
    /// Used for reporting why the last pool rebuild started below the
    /// requested table: the available memory in mebibytes when three quarters
    /// of it could not hold that table, and `None` when it could or when the
    /// system does not report available memory.
    pub(super) hash_memory_cap_mb: Option<usize>,
    /// Used for recording the requested number of ranked alpha-beta lines.
    pub(super) multi_pv: usize,
    /// Used for deciding whether score output includes approximate WDL
    /// triplets.
    pub(super) show_wdl: bool,
    /// Used for deciding whether UCI castling notation follows the Chess960
    /// convention.
    pub(super) uci_chess960: bool,
    /// Used for recording GUI-advertised intent to use pondering;
    /// `go ponder` remains authoritative.
    pub(super) ponder_enabled: bool,
    /// Used for reserving milliseconds from clock-derived hard and soft
    /// budgets.
    pub(super) move_overhead_ms: u64,
    /// Settings re-applied when the alpha-beta worker pool is rebuilt.
    #[cfg(janus_uci_tuning)]
    pub(super) tuning: tuning::SearchTuning,
    /// Used as the fallback divisor when `go` carries no `movestogo`, or
    /// `movestogo 0`.
    ///
    /// Applies to both ordinary and ponder alpha-beta clock allocation.
    /// MCTS retains [`janus_engine::CLOCK_MOVES_TO_GO`] as its fallback in
    /// both paths.
    pub(super) clock_moves_to_go: u32,
    /// Used for deciding whether optional protocol diagnostics are enabled.
    pub(super) debug: bool,
    /// Used for sharing the scanned Syzygy registry with alpha-beta
    /// workers; `None` while `SyzygyPath` is unset.
    pub(super) syzygy: Option<Arc<Tablebases>>,
    /// Aggregate Syzygy cache budget, including when no path is installed.
    pub(super) syzygy_cache_mib: usize,
    /// Used for gating boundary-cardinality probes by remaining depth.
    pub(super) syzygy_probe_depth: u8,
    /// Used for capping the probed piece count.
    pub(super) syzygy_probe_limit: u8,
    /// Used for honoring the fifty-move rule in tablebase score mapping.
    pub(super) syzygy_rule50: bool,
}

impl EngineState {
    /// Used for constructing the default classical, single-thread engine
    /// state.
    ///
    /// The initial configuration mirrors the advertised UCI option defaults:
    /// Auto evaluation (Classical until a file is loaded), alpha-beta search,
    /// one thread, and the default hash and overhead budgets. The alpha-beta
    /// pool remains unallocated until readiness or an accepted alpha-beta `go`.
    ///
    /// # Returns
    ///
    /// Fresh engine state rooted at the standard start position.
    pub(super) fn new() -> Self {
        let position = Position::start();
        Self {
            uci_identified: false,
            position: position.clone(),
            previous_keys: Vec::new(),
            position_history: vec![position],
            active_evaluator: JanusEvaluator::Classical,
            loaded_evaluator: None,
            requested_evaluator: EvaluatorSelection::Auto,
            option_failures: OptionFailures::default(),
            rejected_position: None,
            loaded_evaluator_path: None,
            pending_default_eval_file: None,
            #[cfg(feature = "bt4")]
            bt4_backend: Bt4Backend::Cpu,
            #[cfg(feature = "bt4")]
            bt4_device: 0,
            #[cfg(feature = "bt4")]
            reported_bt4_status: None,
            alpha_beta: Vec::new(),
            helper_threads: HelperThreads::default(),
            search_thread: None,
            alpha_beta_dirty: true,
            #[cfg(feature = "mcts")]
            mcts: Some(Mcts::new(JanusEvaluator::Classical)),
            #[cfg(feature = "mcts")]
            mcts_tree_nodes: DEFAULT_MCTS_TREE_NODE_LIMIT,
            search_mode: SearchMode::AlphaBeta,
            search_threads: 1,
            hash_mb: DEFAULT_HASH_MB,
            hash_memory_cap_mb: None,
            multi_pv: 1,
            show_wdl: true,
            uci_chess960: false,
            ponder_enabled: false,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            clock_moves_to_go: janus_engine::CLOCK_MOVES_TO_GO,
            #[cfg(janus_uci_tuning)]
            tuning: tuning::SearchTuning::default(),
            debug: false,
            syzygy: None,
            syzygy_cache_mib: DEFAULT_CACHE_MIB,
            syzygy_probe_depth: DEFAULT_SYZYGY_PROBE_DEPTH,
            syzygy_probe_limit: MAX_SYZYGY_PROBE_LIMIT,
            syzygy_rule50: true,
        }
    }

    /// Used for deciding whether a failed `Eval File` affects what plays.
    ///
    /// An explicit `Eval=Classical` keeps Classical active whatever a file
    /// load does, so the file's outcome cannot change the search.
    ///
    /// # Returns
    ///
    /// `true` when the last valid `Eval` selection is exactly Classical.
    pub(super) fn classical_requested(&self) -> bool {
        self.requested_evaluator == EvaluatorSelection::Exact(EvaluatorKind::Classical)
    }

    /// Used for selecting the effective alpha-beta worker and cache policy.
    ///
    /// CNN and BT4 cap the pool at one worker; other evaluators use
    /// the configured count within the supported worker limits.
    pub(super) fn alpha_beta_threads(&self) -> usize {
        if self
            .active_evaluator
            .kind()
            .supports_search(SearchMode::AlphaBeta)
        {
            self.search_threads.clamp(1, MAX_SEARCH_THREADS)
        } else {
            1
        }
    }

    /// Builds a pending configuration once, before a background job starts.
    /// Repeated barriers retain the admitted table, including failed admission.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the allocation diagnostic cannot be written.
    pub(super) fn ensure_alpha_beta<W: Write>(&mut self, output: &mut W) -> io::Result<()> {
        if self.alpha_beta_dirty {
            self.rebuild_alpha_beta(output)?;
        }
        Ok(())
    }

    /// Used for recreating the alpha-beta pool and reporting any reduced or
    /// failed admission.
    ///
    /// Releases the previous pool before sampling available memory, then restores
    /// the current evaluator, effective thread count and search options. The
    /// admission report uses the memory cap sampled for this allocation attempt.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if reporting fails; the rebuilt pool and its
    /// recorded memory cap remain installed.
    pub(super) fn rebuild_alpha_beta<W: Write>(&mut self, output: &mut W) -> io::Result<()> {
        let threads = self.alpha_beta_threads();
        // Release the old pool *before* building the new one. The assignment
        // assignment alone would keep both tables alive during allocation.
        self.alpha_beta = Vec::new();
        // Read after the release, so the old table counts as available.
        let available_memory = available_memory_bytes();
        self.alpha_beta = alpha_beta_workers(
            &self.active_evaluator,
            threads,
            self.hash_mb,
            available_memory,
        );
        self.helper_threads.truncate(self.alpha_beta.len());
        self.hash_memory_cap_mb = hash_memory_cap_mb(threads, self.hash_mb, available_memory);
        self.alpha_beta_dirty = false;
        #[cfg(janus_uci_tuning)]
        self.apply_tuning_to_workers();
        self.install_syzygy_on_cleared_workers();
        write_alpha_beta_admission(
            &self.alpha_beta,
            self.hash_mb,
            self.hash_memory_cap_mb,
            output,
        )
    }

    /// Clears the idle pool using the current effective thread budget. A pending
    /// configuration may have a different budget from the still-installed pool.
    pub(super) fn clear_alpha_beta(&mut self) {
        let threads = self.alpha_beta_threads();
        clear_alpha_beta_workers(&mut self.alpha_beta, threads);
    }

    /// Used for pushing the current Syzygy configuration onto every
    /// alpha-beta worker.
    ///
    /// Runs only between searches (the coordinator defers `setoption`
    /// while a job is active), so probers are never replaced mid-search.
    /// Clears the shared table once and every worker's private search state
    /// before replacing probers: cached scores can depend on the old tables
    /// or rule policy. Each worker retains its evaluator and other settings.
    pub(super) fn apply_syzygy_to_workers(&mut self) {
        self.clear_alpha_beta();
        self.install_syzygy_on_cleared_workers();
    }

    /// Used for installing probers into freshly built or explicitly reset workers.
    ///
    /// Every table and worker-local search state must already be cleared.
    /// Rebuilds use this path to avoid sweeping newly allocated tables again.
    pub(super) fn install_syzygy_on_cleared_workers(&mut self) {
        let config = self.syzygy.as_ref().map(|tables| SyzygyConfig {
            tables: Arc::clone(tables),
            probe_limit: self.syzygy_probe_limit,
            probe_depth: self.syzygy_probe_depth,
            rule50: self.syzygy_rule50,
        });
        for worker in &mut self.alpha_beta {
            worker.set_syzygy_after_clear(config.as_ref());
        }
    }

    /// Used for recreating MCTS around the active evaluator.
    ///
    /// Any previously owned searcher is replaced.
    #[cfg(feature = "mcts")]
    pub(super) fn rebuild_mcts(&mut self) {
        self.mcts = Some(Mcts::new(self.active_evaluator.clone()));
    }
}
