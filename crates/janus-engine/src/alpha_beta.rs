//! Deterministic iterative-deepening alpha-beta search.
//!
//! The module hosts the reusable [`AlphaBeta`] searcher, its per-search
//! `SearchContext`, and the pruning, ordering, quiescence, and
//! static-exchange helpers shared by the main worker, Lazy-SMP helpers, and
//! `MultiPV` batches. The local single-worker path is deterministic for
//! identical evaluator, root/history, configuration, retained search state,
//! and depth or node limits without asynchronous cancellation. Wall-clock
//! limits and shared-table publication depend on scheduling, so Lazy-SMP
//! searches do not promise identical nodes, scores, or principal variations.

use self::clock_poll::ClockPoll;
use crate::classical::Classical;
use crate::evaluator::{EvaluationCachePolicy, SearchEvaluator};
use crate::limits::SearchLimits;
use crate::score::{
    clamp_static_score, score_from_tt, score_to_tt, terminal_score, INFINITY, MATE_SCORE,
    MATE_THRESHOLD, TB_WIN_SCORE, TB_WIN_THRESHOLD,
};
use crate::search_math::{
    late_move_prune_threshold, lmr_reduction, null_move_reduction, stability_budget_millis,
};
use crate::syzygy::{Prober, SyzygyConfig};
use crate::tt::{Bound, SharedTranspositionTable, TranspositionTable, TtHit, TtPayload};
use janus_core::{Color, Move, Piece, PieceKind, Position, Square, NO_MOVE};
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

mod clock_poll;
mod exchange;
#[cfg(any(test, feature = "mcts"))]
pub(crate) use exchange::captured_piece;
#[cfg(feature = "mcts")]
pub(crate) use exchange::static_exchange_eval;

mod history;
mod negamax;
mod params;
mod quiescence;
mod root;
mod root_compat;
pub use root::{PreparedSyzygyRoot, SearchRequest};
#[cfg(janus_search_stats)]
#[rustfmt::skip]
pub mod search_stats;
mod static_eval;
mod storage;
#[cfg(test)]
use exchange::{is_losing_capture, quiet_exchange_eval};
use exchange::{material_value, CheckSquares, LesserThreats, QuietThreats};
#[cfg(test)]
use history::{CAPTURE_HISTORY_BUCKETS, CONTINUATION_BUCKETS};
use history::{CONTINUATION_BAD, CONTINUATION_GOOD, NO_CONTINUATION};
pub use params::DEFAULT_ROOT_FAIL_HIGH_REDUCTION;
use params::{SearchParams, ASPIRATION_WINDOW};
#[cfg(test)]
use static_eval::correction_bonus;
use static_eval::{CorrectionEntry, CORRECTION_ENTRIES, CORRECTION_TABLES};
pub use storage::eval_cache_size_for_threads;
#[cfg(test)]
use storage::try_empty_rows;
use storage::{
    bounded_eval_cache_size, try_filled_vec, EvaluationCache, OrderingHistory, TableStorage,
    EVAL_CACHE_ENTRIES_LARGE,
};

/// Used for selecting the first iterative-deepening depth that narrows the
/// initial alpha-beta window.
const ASPIRATION_START_DEPTH: u8 = 4;
/// Used for bounding the stack depth and principal-variation length of every
/// search path.
const MAX_SEARCH_PLY: usize = 128;
/// A WDL verdict covers this many extra plies for TT replacement and reuse.
const TABLEBASE_DEPTH_BONUS: i32 = 6;
/// Used for spacing, in nodes, progress-report polls and helper node-tally
/// publications, and for capping the batch between two hard-clock reads,
/// which `clock_poll::ClockPoll` otherwise sizes from measured time.
const STOP_CHECK_INTERVAL: u64 = 1_024;
/// Used for counting the opening nodes during which the hard time limit is
/// checked on every node.
const STOP_CHECK_EVERY_NODE_UNTIL: u64 = 512;
/// Used for capping the soft clock target, in milliseconds, when the root has
/// exactly one legal reply.
///
/// This caps the soft target for a forced reply. The hard deadline and
/// fixed-node and fixed-depth budgets keep their original limits.
const SINGLE_REPLY_SOFT_CAP_MILLIS: u64 = 50;
/// Used for sizing a standalone searcher's default transposition table in
/// entries.
const DEFAULT_TT_ENTRIES: usize = 1 << 20;

/// Used as the halfmove clock below which the rule-50 transposition key
/// ignores the clock entirely (queue mechanism 5).
const TT_CLOCK_FREE_BELOW: u16 = 16;

/// Used as the width, in plies, of each halfmove-clock bucket from
/// [`TT_CLOCK_FREE_BELOW`] upward; the key changes once per bucket.
const TT_CLOCK_BUCKET_PLIES: u16 = 8;

/// Used as the halfmove clock from which a bucketed entry yields no score.
///
/// It sits on a bucket edge, so no reader below it shares a key with an entry
/// stored at or above it, and readers at or above it reuse no score at all: a
/// value computed next to a fifty-move draw never reaches an earlier clock.
const TT_SCORE_REUSE_MAX_HALFMOVE: u16 = 88;

/// Used for the fifty-move horizon in plies.
const FIFTY_MOVE_PLIES: i32 = 100;

// Retuning either bucket constant must not move the guard off a bucket edge;
// that misalignment is exactly how scores stored at 90-95 reached 88-89.
const _: () = assert!(
    TT_SCORE_REUSE_MAX_HALFMOVE > TT_CLOCK_FREE_BELOW
        && (TT_SCORE_REUSE_MAX_HALFMOVE - TT_CLOCK_FREE_BELOW) % TT_CLOCK_BUCKET_PLIES == 0
);

/// Used for keying the transposition table by a halfmove-clock bucket
/// instead of the exact clocks, for evaluators that promise equal scores
/// under [`Position::key`].
///
/// The fullmove number is dropped and clocks below [`TT_CLOCK_FREE_BELOW`]
/// share one key, so transpositions reached at nearby clocks share entries.
/// Stockfish 19 (`adjust_key50`) and Reckless bucket the same way; the
/// constants here are Janus's own.
///
/// # Arguments
///
/// * `repetition_key` - the position's repetition key
/// * `halfmove_clock` - the position's halfmove clock
///
/// # Returns
///
/// The repetition key, mixed with the clock bucket from
/// [`TT_CLOCK_FREE_BELOW`] upward.
fn bucketed_transposition_key(repetition_key: u64, halfmove_clock: u16) -> u64 {
    if halfmove_clock < TT_CLOCK_FREE_BELOW {
        return repetition_key;
    }
    let bucket = u64::from((halfmove_clock - TT_CLOCK_FREE_BELOW) / TT_CLOCK_BUCKET_PLIES + 1);
    repetition_key ^ bucket.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// Used for deciding whether a score stored under the bucketed key may be
/// reused at the reader's halfmove clock.
///
/// Three rules keep a stored value from claiming more than the reader's clock
/// allows: no reuse at or above [`TT_SCORE_REUSE_MAX_HALFMOVE`]; a mate or
/// tablebase value whose node-relative distance exceeds the reader's remaining
/// fifty-move budget is withheld, as Stockfish's `value_from_tt` does; and a
/// tablebase verdict at distance zero, which only a clock-zero probe writes and
/// which carries no DTZ, is reused only at clock zero. Ordinary values within a
/// bucket may still differ by up to [`TT_CLOCK_BUCKET_PLIES`] minus one plies
/// of clock; that approximation is the mechanism, as in Stockfish.
///
/// # Arguments
///
/// * `stored` - the entry's score, node-relative (before [`score_from_tt`])
/// * `reader_halfmove` - the probing position's halfmove clock
///
/// # Returns
///
/// `true` when the score may be used; the move hint is usable either way.
fn bucketed_score_reusable(stored: i32, reader_halfmove: u16) -> bool {
    if reader_halfmove >= TT_SCORE_REUSE_MAX_HALFMOVE {
        return false;
    }
    let magnitude = stored.saturating_abs();
    if magnitude < TB_WIN_THRESHOLD {
        return true;
    }
    let (distance, tablebase) = if magnitude >= MATE_THRESHOLD {
        (MATE_SCORE - magnitude, false)
    } else {
        (TB_WIN_SCORE - magnitude, true)
    };
    if tablebase && distance <= 0 && reader_halfmove != 0 {
        return false;
    }
    distance <= FIFTY_MOVE_PLIES - i32::from(reader_halfmove)
}
/// Used for marking a ply at which no static evaluation was available.
const NO_STATIC_SCORE: i32 = i32::MIN;
/// Used for sizing the root re-search after one or more aspiration fail highs.
///
/// # Arguments
///
/// * `depth` - the iteration's nominal depth in plies
/// * `failed_high` - consecutive fail highs already recorded at this depth
/// * `reduction` - plies to subtract per fail high
///
/// # Returns
///
/// The depth to re-search at: never below one ply, and never above `depth`.
fn root_research_depth(depth: i32, failed_high: i32, reduction: i32) -> i32 {
    if reduction <= 0 || failed_high <= 0 {
        return depth;
    }
    depth
        .saturating_sub(failed_high.saturating_mul(reduction))
        .max(1)
}

/// Doubles the aspiration half-width without exceeding the full score range.
fn aspiration_grow(window: i32) -> i32 {
    window.saturating_mul(2).min(INFINITY)
}

/// Failure returned before alpha-beta tree work begins.
///
/// Input errors are detected during validation. Resource exhaustion is
/// reported while admitting freshly zeroed per-search workspace, before any
/// node is visited.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SearchError {
    /// Used for indicating that the requested depth or time limits violate
    /// [`SearchLimits`] invariants.
    InvalidLimits,
    /// Used for indicating that a restricted search was requested without any
    /// root moves.
    EmptyRootMoves,
    /// Used for indicating that a restricted root move is not legal in the
    /// searched position.
    IllegalRootMove(Move),
    /// Used for indicating that `MultiPV` was requested with a zero line
    /// count.
    InvalidMultiPv,
    /// Used for indicating that freshly zeroed per-search workspace could not
    /// be allocated.
    ResourceExhausted,
}

impl fmt::Display for SearchError {
    /// Used for writing a concise diagnostic suitable for protocol and test
    /// output.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination for the rendered diagnostic text
    ///
    /// # Returns
    ///
    /// Propagated success or failure of the underlying formatter writes.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits => formatter.write_str("invalid search limits"),
            Self::EmptyRootMoves => formatter.write_str("root move whitelist is empty"),
            Self::IllegalRootMove(mv) => write!(formatter, "illegal root move: {mv}"),
            Self::InvalidMultiPv => formatter.write_str("MultiPV line count must be positive"),
            Self::ResourceExhausted => {
                formatter.write_str("alpha-beta search workspace allocation failed")
            }
        }
    }
}

impl Error for SearchError {}

/// Root move a search is working on, as carried by a progress report.
///
/// Identifies one move among those the root search actually examines in the
/// iteration under way, in the order it examines them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CurrentRootMove {
    /// Used for naming the root move whose subtree was being searched when the
    /// report was produced.
    pub mv: Move,
    /// Used for reporting the one-based position of [`Self::mv`] in the
    /// iteration's search order.
    ///
    /// Counts only root moves that were actually searched: moves the search
    /// skipped or pruned are not numbered. A `MultiPV` rank counts the lines
    /// ranked above it first, so the value never exceeds the number of
    /// candidate root moves.
    pub number: u16,
}

/// Report delivered to a search observer: a fully completed
/// iterative-deepening pass, or, when [`SearchLimits::progress_interval`] opts
/// in, a progress snapshot of an iteration still running.
///
/// A completed-iteration report is delivered for every finished depth and has
/// [`Self::current_move`] `None`, so callers can stream protocol-style output
/// while the search runs. A progress report has `current_move` set; it must
/// never be rendered as a new evaluation, because its `score` and
/// `principal_variation` are only the last completed iteration's and its
/// `depth` names the iteration in progress.
#[derive(Debug, Eq, PartialEq)]
pub struct SearchInfo {
    /// Used for reporting the completed depth in plies, or, for a progress
    /// report, the depth of the iteration still running.
    pub depth: u8,
    /// Used for reporting the greatest ply entered during this search.
    pub selective_depth: u16,
    /// Used for reporting the root-side score in the evaluator's unit, or in
    /// the mate or tablebase encoding.
    pub score: i32,
    /// Used for reporting the number of nodes visited so far.
    pub nodes: u64,
    /// Used for reporting the wall-clock time elapsed so far.
    pub elapsed: Duration,
    /// Used for reporting current-generation transposition-table occupancy in
    /// per mille.
    pub hashfull_per_mille: u16,
    /// Used for reporting successful tablebase accesses so far; zero
    /// whenever no tablebases are configured.
    pub tb_hits: u64,
    /// Used for reporting the current principal variation; for a progress
    /// report, the last completed iteration's line.
    pub principal_variation: Vec<Move>,
    /// Used for marking a progress report and naming the root move it was
    /// produced under.
    ///
    /// `None` on every completed-iteration report. `Some` only on progress
    /// reports, which carry the previous completed iteration's `score` and
    /// `principal_variation` unchanged: a consumer that prints them as a new
    /// result misreports the search.
    pub current_move: Option<CurrentRootMove>,
}

/// Copy report metadata while retaining a destination's variation allocation.
///
/// Observers may reuse snapshots across iterations; cloning into an existing
/// report reuses its PV capacity without sharing moves with the source.
impl Clone for SearchInfo {
    /// Used for creating an independent report, including an owned copy of its variation.
    fn clone(&self) -> Self {
        Self {
            principal_variation: self.principal_variation.clone(),
            ..*self
        }
    }

    /// Used for replacing every field while reusing the destination's variation capacity.
    fn clone_from(&mut self, source: &Self) {
        self.principal_variation
            .clone_from(&source.principal_variation);
        *self = Self {
            principal_variation: std::mem::take(&mut self.principal_variation),
            ..*source
        };
    }
}

/// Final result of an alpha-beta search.
///
/// Move, score, depth and principal variation normally come from the last
/// completed iteration. If a later `MultiPV` rank is interrupted, the ranks
/// already completed at the new depth come first, followed by distinct moves
/// from the previous batch at their original depths.
/// When the first rank is interrupted and another move was already proven
/// better than the previous best at that same depth, the search can report
/// that move, score and variation while keeping the last completed depth.
/// Node and time totals include the incomplete work. An initial fallback has
/// score and depth zero. That score is a placeholder for an unsearched move.
/// Terminal roots and the single-line mate-in-one precheck can return without
/// an iteration callback.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SearchResult {
    /// Used for returning the best legal root move, or `None` for a terminal
    /// position.
    pub best_move: Option<Move>,
    /// Used for returning the root-side score in the evaluator's unit, or in
    /// the mate or tablebase encoding.
    pub score: i32,
    /// Used for returning the line's completed depth.
    pub depth: u8,
    /// Used for returning the greatest ply entered during the search.
    pub selective_depth: u16,
    /// Used for returning the total visited nodes, including incomplete final
    /// work.
    pub nodes: u64,
    /// Used for returning the wall-clock time since the search's origin: the
    /// `go` line when the caller set [`SearchLimits::origin`], otherwise the
    /// search's own start.
    pub elapsed: Duration,
    /// Used for returning current-generation transposition-table occupancy in
    /// per mille.
    pub hashfull_per_mille: u16,
    /// Used for reporting whether a node, time, or external-stop budget ended
    /// the search.
    pub stopped: bool,
    /// Used for returning the total successful tablebase accesses; zero
    /// whenever no tablebases are configured.
    pub tb_hits: u64,
    /// Used for returning the line matching the reported best move, including
    /// an accepted partial-root improvement or the initial legal fallback.
    /// A root already drawn by repetition or the fifty-move rule is searched
    /// like any other, so its line is not cut short by adjudication.
    pub principal_variation: Vec<Move>,
}

/// Reusable iterative-deepening alpha-beta searcher.
///
/// # Ownership and lifetime
///
/// One instance owns its evaluator, its transposition table (or a handle to a
/// table shared with helper threads, see [`Self::with_shared_tt`]), its
/// evaluation cache and its correction-history tables. Their scores survive
/// from one [`Self::search`] to the next only when the evaluator declares
/// [`EvaluationCachePolicy::PersistentPosition`]. Other policies clear learned
/// score state at each root; the coordinator clears a shared table once before
/// starting the pool. Move-ordering histories and killers are rebuilt for
/// every search. Call [`Self::clear`] between unrelated games and coordinate
/// equivalent clearing for every worker that shares the table. Clearing search
/// state retains evaluator-owned state and configuration.
///
/// # Results
///
/// A search returns a [`SearchResult`]: the best move, its score from the
/// side to move in the evaluator's unit (see the crate documentation on score
/// units), the completed depth, the nodes spent and the principal variation.
/// With a local table, a node or depth limit, and identical initial retained
/// state, the move, score, node count, and PV are reproducible. Elapsed time is
/// measured independently and is not part of that reproducibility guarantee.
///
/// # Type parameters
///
/// `E` is the evaluator, [`Classical`] by default.
pub struct AlphaBeta<E = Classical> {
    /// Used for evaluating quiet leaves and informing pruning decisions.
    evaluator: E,
    /// Used for storing the persistent transposition table reused between
    /// searches.
    table: TableStorage,
    /// Used for caching static scores within the evaluator's declared key
    /// domain and lifetime; nonpersistent evaluators clear occupancy before
    /// each root.
    ///
    /// Only evaluators promising persistent repetition-key scores retain
    /// entries across roots. Correction-history adjustments are applied to
    /// cached raw scores by the caller, rather than stored here.
    ///
    /// Allocated lazily on the first search, as the correction history is,
    /// because the infallible constructors cannot report an allocation
    /// failure.
    eval_cache: Option<EvaluationCache>,
    /// Bucket count requested on this worker's next memory admission.
    eval_cache_size: usize,
    /// Used for tagging table entries with a wrapping age advanced once per
    /// search.
    generation: u16,
    /// Used for optional Syzygy probing; `None` leaves search behavior
    /// byte-identical to a tablebase-free build.
    syzygy: Option<Prober>,
    /// Runtime settings copied into each new search context.
    params: SearchParams,
    /// Used for retaining structural correction tables across searches.
    ///
    /// Empty until search memory is admitted.
    correction_history: Vec<CorrectionEntry>,
    /// Move-ordering storage admitted on the first tree search and reset at
    /// each new context. Never shared with another worker.
    ordering_history: OrderingHistory,
}

/// Restore the same allocation to every helper even if a reset unwinds.
struct RejoinTable<'a, E> {
    /// The leader keeps its original handle throughout the reset.
    table: &'a mut Arc<SharedTranspositionTable>,
    /// Helpers that temporarily released their handles.
    helpers: &'a mut [AlphaBeta<E>],
}

impl<E> Drop for RejoinTable<'_, E> {
    fn drop(&mut self) {
        for worker in &mut *self.helpers {
            worker.table = TableStorage::Shared(Arc::clone(self.table));
        }
    }
}

impl AlphaBeta<Classical> {
    /// Used for creating the standard dependency-free classical searcher.
    ///
    /// # Returns
    ///
    /// A searcher over the [`Classical`] evaluator with the default
    /// transposition-table capacity.
    #[must_use]
    pub fn classical() -> Self {
        Self::new(Classical)
    }
}

impl Default for AlphaBeta<Classical> {
    /// Used for creating the default classical alpha-beta searcher.
    ///
    /// # Returns
    ///
    /// The same searcher as [`AlphaBeta::classical`].
    fn default() -> Self {
        Self::classical()
    }
}

impl<E: SearchEvaluator> AlphaBeta<E> {
    /// Used for creating a searcher with the default transposition-table
    /// capacity.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - position evaluator driving leaf scores and priors
    ///
    /// # Returns
    ///
    /// A searcher with `DEFAULT_TT_ENTRIES` local table entries.
    #[must_use]
    pub fn new(evaluator: E) -> Self {
        Self::with_tt_entries(evaluator, DEFAULT_TT_ENTRIES)
    }

    /// Used for creating a searcher with a power-of-two number of TT entries.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - position evaluator driving leaf scores and priors
    /// * `entries` - number of local transposition-table entries
    ///
    /// # Returns
    ///
    /// A searcher owning a freshly allocated local table.
    #[must_use]
    pub fn with_tt_entries(evaluator: E, entries: usize) -> Self {
        Self::with_table(evaluator, TranspositionTable::new(entries))
    }

    /// Used for creating a searcher around a caller-allocated local table.
    ///
    /// Callers that must tolerate an allocation failure allocate through
    /// [`TranspositionTable::try_new`] and hand the result here, rather than
    /// letting [`Self::with_tt_entries`] allocate infallibly.
    /// Existing entries are retained. Their scores must belong to the same
    /// evaluator, model, search configuration, and key domain as this searcher;
    /// the table contains no tags identifying those dependencies. Supply an
    /// empty table when changing that domain.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - position evaluator driving leaf scores and priors
    /// * `table` - already-allocated local transposition table
    ///
    /// # Returns
    ///
    /// A searcher owning the supplied table.
    #[must_use]
    pub fn with_table(evaluator: E, table: TranspositionTable) -> Self {
        Self::from_storage(evaluator, TableStorage::Local(table))
    }

    /// Used for creating a searcher backed by a caller-owned shared
    /// transposition table.
    ///
    /// Every helper in one Lazy-SMP pool should receive a clone of the same
    /// [`Arc`]. Before starting the workers, the coordinator must call
    /// [`Self::advance_shared_generation`] exactly once on one pool member.
    /// Workers must agree on evaluator/model, score units, cache policy,
    /// search configuration, and tablebase configuration. These identities are
    /// not part of the table key. Each worker still owns its own evaluator,
    /// static-score cache, correction history, and per-search workspace.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - position evaluator driving leaf scores and priors
    /// * `table` - shared allocation cloned into every pool member
    ///
    /// # Returns
    ///
    /// A searcher publishing and probing through the shared table.
    #[must_use]
    pub fn with_shared_tt(evaluator: E, table: Arc<SharedTranspositionTable>) -> Self {
        Self::from_storage(evaluator, TableStorage::Shared(table))
    }
}

impl<E: SearchEvaluator> AlphaBeta<E> {
    /// Used for initializing worker-local state around owned local or shared table storage.
    ///
    /// Retains table contents without advancing the shared generation. Every
    /// ordinary constructor starts with the released settings, no tablebase
    /// prober and unallocated evaluation and correction caches; search admission
    /// or explicit preparation allocates those caches later.
    fn from_storage(evaluator: E, table: TableStorage) -> Self {
        Self {
            evaluator,
            table,
            generation: 0,
            syzygy: None,
            params: SearchParams::default(),
            correction_history: Vec::new(),
            ordering_history: OrderingHistory::default(),
            eval_cache: None,
            eval_cache_size: EVAL_CACHE_ENTRIES_LARGE,
        }
    }

    /// Sets the bucket count for this worker's next cache admission.
    ///
    /// Rounds up to a power of two with a minimum of 65,536 buckets. An
    /// overflowing request saturates at the largest representable power of
    /// two so later fallible admission can report resource exhaustion.
    /// Resident storage stays attached until a replacement is admitted.
    pub fn set_eval_cache_size(&mut self, entries: usize) {
        self.eval_cache_size = bounded_eval_cache_size(entries);
    }

    /// Used for allocating or resizing the persistent evaluation cache.
    ///
    /// Storage survives between searches and is rebuilt only when its size
    /// changes. Search admission clears occupied entries unless the evaluator
    /// explicitly promises stable repetition-key scores across roots.
    ///
    /// # Returns
    ///
    /// Success once the cache matches the configured size.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::ResourceExhausted`] when the allocation fails.
    fn ensure_eval_cache(&mut self) -> Result<(), SearchError> {
        let wanted = self.eval_cache_size;
        if self.eval_cache.as_ref().map(EvaluationCache::len) != Some(wanted) {
            self.eval_cache = Some(EvaluationCache::try_new(wanted)?);
        }
        Ok(())
    }

    /// Used for discarding the persistent evaluation cache.
    ///
    /// Drops storage as well as occupancy. Later search admission allocates
    /// the configured bounded capacity again before evaluating any node.
    pub fn clear_eval_cache(&mut self) {
        self.eval_cache = None;
    }

    /// Used for making this searcher's persistent memory resident before a
    /// timed search needs it.
    ///
    /// Search admission allocates and fills missing evaluation and correction
    /// tables. From a new process, this historically touched about 13 MiB of
    /// fresh pages inside the clock: `go wtime 100` reached depth 1
    /// (JAN-UCI-017). The UCI layer prepares memory when answering `isready`
    /// and after `ucinewgame`, outside any clock. Game resets retain storage;
    /// explicit [`Self::clear_eval_cache`] or a changed size needs admission
    /// again.
    ///
    /// Allocation only: memory that already has the configured size is left
    /// as it is, so learned correction residuals and cached scores survive,
    /// and a later search admits exactly what it would have admitted without
    /// this call.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::ResourceExhausted`] when an allocation is
    /// refused; the next search then reports its own refusal on admission.
    pub fn prepare_search_memory(&mut self) -> Result<(), SearchError> {
        let correction_entries = 2 * CORRECTION_TABLES * CORRECTION_ENTRIES;
        if self.correction_history.len() != correction_entries {
            self.correction_history =
                try_filled_vec(correction_entries, CorrectionEntry::default())?;
        }
        self.ensure_eval_cache()
    }

    /// Used for reporting the size of the resident evaluation cache.
    ///
    /// # Returns
    ///
    /// The cache's bucket count, or `None` while no search or
    /// [`Self::prepare_search_memory`] has admitted one since construction or
    /// the last [`Self::clear_eval_cache`].
    #[must_use]
    pub fn eval_cache_entries(&self) -> Option<usize> {
        self.eval_cache.as_ref().map(EvaluationCache::len)
    }

    /// Used for installing or removing the optional Syzygy tablebases.
    ///
    /// Each worker builds its own [`Prober`] around the shared registry so
    /// block caching stays worker-local and deterministic. Passing `None`
    /// disables probing and restores tablebase-free behavior exactly. Prior
    /// transposition scores and worker-local search caches are cleared because
    /// they may depend on the old tablebase verdicts. The evaluator and other
    /// search configuration are retained. Only call this between searches.
    ///
    /// # Arguments
    ///
    /// * `config` - shared registry and clamped UCI option values, or
    ///   `None` to disable probing
    pub fn set_syzygy(&mut self, config: Option<&SyzygyConfig>) {
        self.clear();
        self.set_syzygy_after_clear(config);
    }

    /// Used for installing tablebases after a coordinator has reset its pool.
    ///
    /// The caller must first clear every local table, the shared table once,
    /// and every worker's local search state, while all workers are idle.
    /// This avoids repeatedly clearing the same shared allocation. It changes
    /// only the prober; the evaluator and other configuration are retained.
    /// Standalone callers should use [`Self::set_syzygy`] instead.
    ///
    /// # Arguments
    ///
    /// * `config` - the same tablebase configuration for every pool member,
    ///   or `None` to disable probing
    pub fn set_syzygy_after_clear(&mut self, config: Option<&SyzygyConfig>) {
        self.syzygy = config.map(Prober::new);
    }

    /// Used for advancing a shared table's generation before one parallel
    /// search.
    ///
    /// Returns `None` for the exact local one-thread implementation. Every
    /// worker sharing the allocation observes the returned generation when its
    /// search begins. When this searcher's evaluator makes no cross-root
    /// stability promise, the shared entries are invalidated here first, once
    /// for the pool and before any worker starts, because the workers of one
    /// search must not clear a table the others are already publishing to.
    ///
    /// # Returns
    ///
    /// The newly advanced shared generation, or `None` for local storage.
    #[must_use]
    pub fn advance_shared_generation(&self) -> Option<u16> {
        if self.evaluator.evaluation_cache_policy() != EvaluationCachePolicy::PersistentPosition {
            self.table.clear_if_shared();
        }
        self.table.advance_shared_generation()
    }

    /// Used for sampling occupancy for this searcher's current generation.
    ///
    /// # Returns
    ///
    /// Sampled transposition-table occupancy in per mille.
    #[must_use]
    pub fn current_hashfull_per_mille(&self) -> u16 {
        self.table.hashfull_per_mille(self.generation)
    }

    /// Used for counting the transposition-table buckets visible to this
    /// worker.
    ///
    /// # Returns
    ///
    /// The bucket count of the local or shared table.
    #[must_use]
    pub fn transposition_entries(&self) -> usize {
        self.table.len()
    }

    /// Used for testing whether this worker uses an atomic shared table
    /// allocation.
    ///
    /// # Returns
    ///
    /// `true` when the searcher probes a shared Lazy-SMP table.
    #[must_use]
    pub fn uses_shared_transposition_table(&self) -> bool {
        self.table.is_shared()
    }

    /// Used for clearing all position-dependent search state.
    ///
    /// The transposition table is emptied and the generation counter returns
    /// to zero. Worker-local correction history and static-score occupancy
    /// reset while their allocations, evaluator-owned state and configuration
    /// are retained.
    /// All workers sharing this table must be idle, and their private state
    /// must also be cleared with [`Self::clear_worker_state`].
    pub fn clear(&mut self) {
        self.clear_with_workers(usize::MAX);
    }

    /// Clears search state as in [`Self::clear`], with at most `workers` CPUs
    /// sweeping the transposition table. Zero or one uses the calling thread.
    pub fn clear_with_workers(&mut self, workers: usize) {
        self.table.clear_with_workers(workers);
        self.clear_worker_state();
    }

    /// Reset an idle pool, clearing a common table only once. If another
    /// owner can access it, retain the usual per-bucket locking. Pools with
    /// independent tables clear each worker normally.
    ///
    /// # Arguments
    ///
    /// * `pool` - idle searchers whose tables and private state must reset
    /// * `budget` - maximum number of threads for table maintenance
    pub fn clear_pool(pool: &mut [Self], budget: usize) {
        let Some((leader, helpers)) = pool.split_first_mut() else {
            return;
        };
        if let TableStorage::Shared(table) = &mut leader.table {
            if helpers.iter().all(|worker| {
                matches!(&worker.table, TableStorage::Shared(other) if Arc::ptr_eq(table, other))
            }) {
                Self::clear_common_table(table, helpers, budget);
                for worker in pool {
                    worker.clear_worker_state();
                }
                return;
            }
        }
        for worker in pool {
            worker.clear_with_workers(budget);
        }
    }

    /// Temporarily release the helpers' handles so `Arc::get_mut` can prove
    /// exclusivity. Even an external weak handle forces the locked path.
    fn clear_common_table(
        table: &mut Arc<SharedTranspositionTable>,
        helpers: &mut [Self],
        budget: usize,
    ) {
        // Counts are only an early exit. Only get_mut can authorize a sweep
        // without locks, including when a weak reference can be upgraded.
        if Arc::strong_count(table) != helpers.len() + 1 {
            table.clear_with_workers(budget);
            return;
        }
        // Keep the searchers valid without allocating another full table.
        // All helpers share one tiny placeholder for the duration of the reset.
        let Some(placeholder) = SharedTranspositionTable::try_new(1) else {
            table.clear_with_workers(budget);
            return;
        };
        let placeholder = Arc::new(placeholder);
        let pool = RejoinTable { table, helpers };
        for worker in &mut *pool.helpers {
            worker.table = TableStorage::Shared(Arc::clone(&placeholder));
        }
        if let Some(owned) = Arc::get_mut(pool.table) {
            owned.clear_exclusive(budget);
        } else {
            pool.table.clear_with_workers(budget);
        }
    }

    /// Used for clearing this worker's private search state without clearing
    /// its transposition table.
    ///
    /// A shared-table pool calls [`Self::clear`] on its first worker, then
    /// this method on every helper so the physical table is cleared once.
    /// Resets the local generation, learned correction history and all static
    /// score occupancy, including scores allowed to persist across roots.
    /// Cache storage stays resident for the next search; unoccupied keys and
    /// scores cannot be read. Use [`Self::clear_eval_cache`] to release it.
    /// Evaluator-owned state and configuration are retained.
    pub fn clear_worker_state(&mut self) {
        self.generation = 0;
        // Learned residuals and their static scores share one invalidation
        // boundary, whether a new game or a search-scoped evaluator requires it.
        self.correction_history.fill(CorrectionEntry::default());
        if let Some(cache) = self.eval_cache.as_mut() {
            cache.clear();
        }
    }

    /// Used for selecting the table generation of a newly started search.
    ///
    /// Local storage preserves the historical wrapping counter exactly. Shared
    /// storage consumes the coordinator-assigned generation without advancing
    /// it independently in each helper. Evaluators without a cross-root
    /// stability promise first invalidate static, TT and correction scores;
    /// merely advancing the TT replacement generation does not invalidate hits.
    fn begin_search_generation(&mut self) {
        // Preserve the local successor before invalidation resets private state.
        let local_next = self.generation.wrapping_add(1);
        if self.evaluator.evaluation_cache_policy() != EvaluationCachePolicy::PersistentPosition {
            // A shared table is invalidated once for the whole pool by
            // `advance_shared_generation`. Clearing it here, per worker, would
            // erase entries the pool's other workers had already published for
            // this search and reset the generation they were assigned.
            if !self.table.is_shared() {
                self.table.clear();
            }
            self.clear_worker_state();
        }
        self.generation = self.table.shared_generation().unwrap_or(local_next);
    }
}

/// Used for naming the borrowed callback a search context delivers report
/// batches to: complete iteration batches, and one-element progress batches.
type BatchObserver<'a> = &'a mut dyn FnMut(&[SearchInfo]);

/// Bookkeeping that turns the periodic node poll into rate-limited progress
/// reports (`JAN-UCI-011`).
///
/// Exists only on the main worker's context and only when
/// [`SearchLimits::progress_interval`] is set, so a search that did not opt in
/// carries no state here and the node poll reduces to one `Option` check. It
/// only reads search state and calls the observer: it never feeds back into the
/// tree, so node counts, best moves and scores do not depend on it.
struct ProgressState {
    /// Used for the minimum time between two reports of either kind.
    interval: Duration,
    /// Used for the offset from the search start of the last report of either
    /// kind, initially zero; the next progress report is due `interval` after
    /// it.
    last_report: Duration,
    /// Used for naming the depth of the iteration currently running.
    iteration_depth: u8,
    /// Used for the first line of the last completed iteration, whose score and
    /// principal variation a progress report repeats.
    ///
    /// `None` until depth one completes, and while it is `None` nothing is
    /// reported.
    completed: Option<SearchInfo>,
    /// Used for the root move being searched, `None` until the current root
    /// attempt has started its first move.
    current: Option<CurrentRootMove>,
    /// Used for the number of `MultiPV` lines already ranked above the line
    /// being searched, added to every reported move number.
    rank_offset: u16,
}

impl ProgressState {
    /// Used for starting the bookkeeping of a search that opted in.
    ///
    /// # Arguments
    ///
    /// * `interval` - minimum time between reports
    ///
    /// # Returns
    ///
    /// State with nothing completed and no root move under way.
    fn new(interval: Duration) -> Self {
        Self {
            interval,
            last_report: Duration::ZERO,
            iteration_depth: 0,
            completed: None,
            current: None,
            rank_offset: 0,
        }
    }
}

/// Mutable state shared by every node and `MultiPV` line in one search.
///
/// The context borrows the reusable searcher's evaluator and transposition
/// storage and adds per-search ordering, history, and path-tracking state
/// sized by [`MAX_SEARCH_PLY`].
// Search lifecycle flags and evaluator capabilities are independent.
#[allow(clippy::struct_excessive_bools)]
struct SearchContext<'a, E> {
    /// Used for evaluating positions; borrowed from the reusable searcher.
    evaluator: &'a mut E,
    /// Used for probing and storing bounds; borrowed from the reusable
    /// searcher.
    table: &'a mut TableStorage,
    /// Used for tagging table stores with the current search's generation.
    generation: u16,
    /// Used for holding the chronological repetition keys preceding the
    /// searched root.
    game_history: &'a [u64],
    /// Used for holding the depth, node, and time budgets governing this
    /// search.
    limits: SearchLimits,
    /// Used for polling the caller-owned cancellation flag at safe search
    /// boundaries.
    stop: &'a AtomicBool,
    /// Used for anchoring all elapsed-time decisions to one monotonic start
    /// instant.
    started: Instant,
    /// Used for counting the alpha-beta and quiescence nodes entered so far.
    nodes: u64,
    /// Used for tracking the greatest ply entered during the current search.
    selective_depth: u16,
    /// Used for recording whether a resource limit or external cancellation
    /// interrupted work.
    stopped: bool,
    /// Used for naming the one root depth whose hard clock is waived, or zero.
    ///
    /// An expired clock is exactly the situation in which a move still has to
    /// be played, so the root guarantees one completed iteration rather than
    /// returning `legal_moves[0]` in generation order. Holds that iteration's
    /// depth while it runs and zero otherwise. Depth one also waives external
    /// cancellation so an immediate stop still has a searched move. The node
    /// budget is always enforced: fixed-node measurements must remain exact.
    /// Helpers that start deeper than one do not waive cancellation.
    guaranteed_depth: u8,
    /// Used for scheduling hard-clock reads past the opening every-node
    /// window by the measured time per batch of nodes.
    clock_poll: ClockPoll,
    /// Used for bounding the earliest ply at which null-move pruning is
    /// allowed during verification.
    ///
    /// Zero means that no verification search is active. A positive boundary
    /// suppresses recursive null pruning near the verification root while
    /// permitting it again in sufficiently deep descendants.
    null_move_pruning_min_ply: usize,
    /// Used for tracking the latest active null-move ply; zero permits the real
    /// pre-root history.
    repetition_null_boundary: usize,
    /// Used for counting the null-move verification searches started by this
    /// search context.
    #[cfg(test)]
    null_move_verifications: u64,
    /// Used for counting the singular verification searches started by this
    /// search context.
    #[cfg(test)]
    singular_verifications: u64,
    /// Used for counting the ordinary losing captures skipped by main-search
    /// selectivity.
    #[cfg(test)]
    losing_capture_prunes: u64,
    /// Used for counting quiet moves that met every shallow futility condition
    /// and were searched anyway because they check directly.
    ///
    /// Incremented only after the move has passed every quiet pruner, so it
    /// counts behaviour rather than the predicate: without the exemption it
    /// stays zero.
    #[cfg(test)]
    quiet_check_futility_exemptions: u64,
    /// Used for counting `ProbCut` verification searches started by this search
    /// context.
    #[cfg(test)]
    probcut_searches: u64,
    /// Used for counting nodes pruned by a confirmed `ProbCut` cutoff.
    #[cfg(test)]
    probcut_cutoffs: u64,
    /// Used for counting TT refutations that penalized a first quiet
    /// predecessor.
    #[cfg(test)]
    tt_predecessor_penalties: u64,
    /// Used for probing Syzygy tables inside the tree; borrowed from the
    /// reusable searcher, `None` when tablebases are disabled.
    syzygy: Option<&'a mut Prober>,
    /// Used for gating interior probes by piece count after root
    /// adjustment; zero disables interior probing entirely.
    tb_cardinality: usize,
    /// Used for caching static evaluator results by exact key; borrowed from
    /// the reusable searcher so it survives between moves.
    eval_cache: &'a mut EvaluationCache,
    /// Used for recording whether evaluator lifecycle hooks are active for
    /// this root.
    incremental_evaluator: bool,
    /// Allows both static score caching and clock-bucketed TT keys.
    cache_position_scores: bool,
    /// Used for storing butterfly history indexed by source and destination
    /// squares.
    history: &'a mut [i32],
    /// Used for storing capture ordering history indexed by colored mover,
    /// target, and victim kind.
    capture_history: &'a mut [i16],
    /// Used for storing the one-ply piece-square continuation-history table.
    continuation_one: &'a mut storage::ContinuationTable,
    /// Used for storing the two-ply piece-square continuation-history table.
    continuation_two: &'a mut storage::ContinuationTable,
    /// Legal-move generation rows shared by negamax, quiescence and `ProbCut`.
    move_scratch: &'a mut [Vec<Move>],
    /// Ordered moves and their exchange results survive descendant searches.
    order_scratch: &'a mut [Vec<history::OrderedMove>],
    /// Alternate rows for singular searches re-entering an occupied ply.
    verification_scratch: &'a mut [Vec<history::OrderedMove>],
    /// Piece-square targets of quiet moves tried at each ply.
    quiet_scratch: &'a mut [Vec<u16>],
    /// Used for the per-ply tried-capture bookkeeping buffer.
    capture_scratch: &'a mut [Vec<usize>],
    /// Four-ply piece-square continuation history used by quiet ordering.
    continuation_four: &'a mut storage::ContinuationTable,
    /// Runtime settings shared with the searcher that owns this context.
    params: SearchParams,
    /// Residual cells laid out by side to move, structural table and key.
    correction_history: &'a mut [CorrectionEntry],
    /// Two quiet cutoff moves at each search ply.
    killers: [[u16; 2]; MAX_SEARCH_PLY],
    /// Used for holding the transposition move excluded by an active
    /// singular verification at each ply, or [`NO_MOVE`].
    ///
    /// The state is one slot per ply rather than a scalar because the
    /// verification search recurses at the same ply while every outer ply
    /// keeps its own independent exclusion.
    excluded_moves: [u16; MAX_SEARCH_PLY],
    /// Used for storing the repetition keys along the current search path.
    path_keys: [u64; MAX_SEARCH_PLY],
    /// Used for storing the piece-square continuation context at each search
    /// ply.
    path_context: [u16; MAX_SEARCH_PLY],
    /// Used for recording whether the main-search move entering each ply was
    /// its parent's first searched quiet.
    first_quiet_predecessor: [bool; MAX_SEARCH_PLY],
    /// Used for storing the static evaluation at each ply, or
    /// [`NO_STATIC_SCORE`].
    static_evals: [i32; MAX_SEARCH_PLY],
    /// Used for recording, at each ply, how many plies that node's late-move
    /// reduction took off the child it is searching right now; zero whenever
    /// the child is searched unreduced. Read by the child as its prior
    /// reduction.
    child_reductions: [i32; MAX_SEARCH_PLY],
    /// Used for remembering, at each ply, whether the node is or has been a
    /// principal-variation node, so a singular verification of the same node
    /// keeps the node's own flag instead of inheriting the probed entry's flag.
    tt_pvs: [bool; MAX_SEARCH_PLY],
    /// Used for assembling an independent principal-variation suffix at each
    /// ply.
    pv: &'a mut [Vec<Move>],
    /// Used for holding the optional legal root subset applied by searchmoves
    /// and `MultiPV` exclusion.
    root_moves: Option<Box<[Move]>>,
    /// Used for recording that the root has exactly one legal reply.
    ///
    /// A forced reply caps the soft clock target at
    /// [`SINGLE_REPLY_SOFT_CAP_MILLIS`]; hard deadlines and fixed-node or
    /// fixed-depth budgets are unaffected.
    single_reply_root: bool,
    /// Used for remembering the last root move whose full-window search raised
    /// alpha inside the iteration currently under way, with the score it
    /// proved.
    ///
    /// Read only by the iterative-deepening drivers after `negamax` has
    /// returned `None`. It is cleared by [`Self::clear_root_pv`] so it always
    /// belongs to the aspiration attempt in progress.
    partial_root: Option<(Move, i32)>,
    /// Used for naming the move the previous completed iteration selected.
    ///
    /// Set by the iterative-deepening drivers before each iteration, and used
    /// only to recognise that move when it is searched at the root so that an
    /// accepted partial improvement can be compared against it *at the same
    /// depth*.
    root_previous_best: Option<Move>,
    /// Used for holding the score the previous iteration's best move earned in
    /// the iteration currently under way.
    ///
    /// This is the only baseline against which a partial improvement is
    /// meaningful: the previous iteration's own score belongs to a shallower
    /// search and root alpha opens a window below it, so neither is a
    /// comparison. Cleared by [`Self::clear_root_pv`] with the rest of the
    /// attempt's state.
    root_previous_best_score: Option<i32>,
    /// Used for delivering every iteration report, and every progress report,
    /// to the caller's observer; `None` for contexts built without one.
    ///
    /// Always carries a batch: one element for a single-line search, one per
    /// rank for `MultiPV`, and exactly one element for a progress report.
    observer: Option<BatchObserver<'a>>,
    /// Used for the progress-report bookkeeping; `None` unless the main worker
    /// opted in through [`SearchLimits::progress_interval`].
    progress: Option<ProgressState>,
}

impl<'a, E: SearchEvaluator> SearchContext<'a, E> {
    /// Used for initializing empty node-local state around borrowed engine
    /// resources.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - evaluator borrowed from the reusable searcher
    /// * `table` - transposition storage borrowed from the searcher
    /// * `generation` - table generation assigned to this search
    /// * `game_history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    /// * `stop` - caller-owned cancellation flag
    /// * `started` - monotonic instant the budgets run from:
    ///   [`SearchLimits::started_at`]
    /// * `syzygy` - optional worker-local tablebase prober
    /// * `tb_cardinality` - piece-count gate for interior probes, already
    ///   adjusted by any root-ranking outcome; zero disables probing
    /// * `params` - root timing, retries and quiescence table settings
    /// * `correction_history` - structural correction tables borrowed from the
    ///   searcher so they survive between moves
    /// * `ordering_history` - worker-owned move-ordering tables cleared for this root
    ///
    /// # Returns
    ///
    /// A context with cleared history, killer, path, and PV state.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::ResourceExhausted`] when any heap-owned
    /// per-search table cannot be admitted.
    // Each argument is borrowed search state or a per-search limit stored into its own
    // field; the root search and the probcut tests pass them straight through.
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        evaluator: &'a mut E,
        table: &'a mut TableStorage,
        generation: u16,
        game_history: &'a [u64],
        limits: SearchLimits,
        stop: &'a AtomicBool,
        started: Instant,
        syzygy: Option<&'a mut Prober>,
        tb_cardinality: usize,
        params: SearchParams,
        correction_history: &'a mut [CorrectionEntry],
        eval_cache: &'a mut EvaluationCache,
        ordering_history: &'a mut OrderingHistory,
    ) -> Result<Self, SearchError> {
        ordering_history.prepare()?;
        let incremental_evaluator = evaluator.uses_incremental_search_state();
        let cache_position_scores =
            evaluator.evaluation_cache_policy() != EvaluationCachePolicy::Disabled;
        let clock_poll = ClockPoll::new(limits.has_hard_clock());
        Ok(Self {
            evaluator,
            table,
            generation,
            game_history,
            limits,
            stop,
            started,
            nodes: 0,
            selective_depth: 0,
            stopped: false,
            guaranteed_depth: 0,
            clock_poll,
            null_move_pruning_min_ply: 0,
            repetition_null_boundary: 0,
            #[cfg(test)]
            null_move_verifications: 0,
            #[cfg(test)]
            singular_verifications: 0,
            #[cfg(test)]
            losing_capture_prunes: 0,
            #[cfg(test)]
            quiet_check_futility_exemptions: 0,
            #[cfg(test)]
            probcut_searches: 0,
            #[cfg(test)]
            probcut_cutoffs: 0,
            #[cfg(test)]
            tt_predecessor_penalties: 0,
            syzygy,
            tb_cardinality,
            eval_cache,
            incremental_evaluator,
            cache_position_scores,
            history: &mut ordering_history.butterfly,
            capture_history: &mut ordering_history.captures,
            move_scratch: &mut ordering_history.moves,
            order_scratch: &mut ordering_history.ordered,
            verification_scratch: &mut ordering_history.verification,
            quiet_scratch: &mut ordering_history.quiets,
            capture_scratch: &mut ordering_history.tried_captures,
            continuation_one: &mut ordering_history.one,
            continuation_two: &mut ordering_history.two,
            continuation_four: &mut ordering_history.four,
            params,
            correction_history,
            killers: [[NO_MOVE; 2]; MAX_SEARCH_PLY],
            excluded_moves: [NO_MOVE; MAX_SEARCH_PLY],
            path_keys: [0; MAX_SEARCH_PLY],
            path_context: [NO_CONTINUATION; MAX_SEARCH_PLY],
            first_quiet_predecessor: [false; MAX_SEARCH_PLY],
            static_evals: [NO_STATIC_SCORE; MAX_SEARCH_PLY],
            child_reductions: [0; MAX_SEARCH_PLY],
            tt_pvs: [false; MAX_SEARCH_PLY],
            pv: &mut ordering_history.pv,
            root_moves: None,
            single_reply_root: false,
            partial_root: None,
            root_previous_best: None,
            root_previous_best_score: None,
            observer: None,
            progress: None,
        })
    }

    /// Used for connecting the caller's observer, and for enabling progress
    /// reports when this context belongs to the reporting worker and its limits
    /// opted in.
    ///
    /// Every completed-iteration report must then go through
    /// [`Self::report_iteration`], so the progress rate rule sees it.
    ///
    /// # Arguments
    ///
    /// * `observer` - receiver of iteration batches and progress reports
    /// * `reporting_worker` - `true` for the main worker; helpers never emit
    ///   progress reports
    fn attach_observer(&mut self, observer: BatchObserver<'a>, reporting_worker: bool) {
        self.observer = Some(observer);
        self.progress = self
            .limits
            .progress_interval
            .filter(|_| reporting_worker)
            .map(ProgressState::new);
    }

    /// Used for delivering one completed iteration to the observer.
    ///
    /// When progress is enabled this also records the first line as the
    /// baseline later progress reports repeat and restarts the progress
    /// interval from the line's own elapsed time.
    ///
    /// # Arguments
    ///
    /// * `infos` - one line per ranked `MultiPV` line, best first; never empty
    fn report_iteration(&mut self, infos: &[SearchInfo]) {
        if let (Some(progress), Some(first)) = (self.progress.as_mut(), infos.first()) {
            progress.last_report = first.elapsed;
            progress.completed = Some(first.clone());
        }
        if let Some(observer) = self.observer.as_mut() {
            observer(infos);
        }
    }

    /// Used for telling the progress bookkeeping which iteration is starting.
    ///
    /// # Arguments
    ///
    /// * `depth` - depth of the iteration about to be searched
    fn begin_progress_iteration(&mut self, depth: u8) {
        if let Some(progress) = self.progress.as_mut() {
            progress.iteration_depth = depth;
            progress.current = None;
        }
    }

    /// Used for telling the progress bookkeeping which `MultiPV` line is about
    /// to be searched.
    ///
    /// # Arguments
    ///
    /// * `rank` - zero-based rank, which is also the number of lines already
    ///   chosen above it
    fn set_progress_rank(&mut self, rank: usize) {
        if let Some(progress) = self.progress.as_mut() {
            progress.rank_offset = u16::try_from(rank).unwrap_or(u16::MAX);
        }
    }

    /// Used for recording the root move whose subtree is about to be searched.
    ///
    /// Called from the root move loop only, after pruning has accepted the move
    /// and before its child search, so the number counts searched moves alone.
    ///
    /// # Arguments
    ///
    /// * `mv` - root move about to be searched
    /// * `searched` - root moves already searched in this root attempt
    fn note_root_move(&mut self, mv: Move, searched: u16) {
        if let Some(progress) = self.progress.as_mut() {
            progress.current = Some(CurrentRootMove {
                mv,
                number: searched
                    .saturating_add(1)
                    .saturating_add(progress.rank_offset),
            });
        }
    }

    /// Used for delivering a progress report when one is due.
    ///
    /// Called only on the periodic node boundary of [`Self::enter_node`], so
    /// the clock is read at most once per [`STOP_CHECK_INTERVAL`] nodes and
    /// only once a completed iteration and a current root move exist. A report
    /// is due when `interval` has passed since the search start or the last
    /// report of either kind. It repeats the last completed iteration's score
    /// and line, and reads the search's counters without altering them.
    fn poll_progress(&mut self) {
        let Some(progress) = self.progress.as_ref() else {
            return;
        };
        let (Some(completed), Some(current)) = (progress.completed.as_ref(), progress.current)
        else {
            return;
        };
        let elapsed = self.started.elapsed();
        if elapsed < progress.last_report.saturating_add(progress.interval) {
            return;
        }
        let info = SearchInfo {
            depth: progress.iteration_depth,
            selective_depth: self.selective_depth,
            score: completed.score,
            nodes: self.nodes,
            elapsed,
            hashfull_per_mille: self.table.hashfull_per_mille(self.generation),
            tb_hits: self.tb_hits(),
            principal_variation: completed.principal_variation.clone(),
            current_move: Some(current),
        };
        if let Some(progress) = self.progress.as_mut() {
            progress.last_report = elapsed;
        }
        if let Some(observer) = self.observer.as_mut() {
            observer(std::slice::from_ref(&info));
        }
    }

    /// Used for constructing an admitted context in tests that exercise tree
    /// semantics rather than allocation failure.
    ///
    /// Arguments and initialized state are identical to [`Self::try_new`].
    ///
    /// # Panics
    ///
    /// Panics if the test process cannot admit the ordinary search workspace.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    // Test fixtures pass try_new's arguments unchanged, so the fixture searcher
    // takes the released construction path; only the leaked cache and default
    // runtime settings are supplied locally.
    #[allow(clippy::too_many_arguments)]
    fn new(
        evaluator: &'a mut E,
        table: &'a mut TableStorage,
        generation: u16,
        game_history: &'a [u64],
        limits: SearchLimits,
        stop: &'a AtomicBool,
        started: Instant,
        syzygy: Option<&'a mut Prober>,
        tb_cardinality: usize,
        correction_history: &'a mut [CorrectionEntry],
        ordering_history: &'a mut OrderingHistory,
    ) -> Self {
        // Test-only: the released path borrows the searcher's persistent
        // cache, but these fixtures have no searcher to borrow from. A small
        // leaked allocation satisfies the borrow for the process lifetime
        // without giving the hot path a branch it would otherwise need.
        let eval_cache = Box::leak(Box::new(
            EvaluationCache::try_new(1 << 8).expect("test evaluation cache allocates"),
        ));
        Self::try_new(
            evaluator,
            table,
            generation,
            game_history,
            limits,
            stop,
            started,
            syzygy,
            tb_cardinality,
            SearchParams::default(),
            correction_history,
            eval_cache,
            ordering_history,
        )
        .expect("test search workspace allocation succeeds")
    }

    /// Used for discarding the previous root PV before a new aspiration
    /// attempt.
    ///
    /// The partial-root record is discarded with it: a score proven under one
    /// aspiration window says nothing under the next, so each attempt starts
    /// with no claim.
    fn clear_root_pv(&mut self) {
        self.pv[0].clear();
        self.partial_root = None;
        self.root_previous_best_score = None;
        if let Some(progress) = self.progress.as_mut() {
            progress.current = None;
        }
    }

    /// Used for reading the root improvement proven inside an aborted
    /// iteration.
    ///
    /// The pair is meaningful only after `negamax` returned `None` for the
    /// root: at that instant the recorded move is the last one to raise root
    /// alpha, and because a root alpha raise that reached beta would have cut
    /// the move loop instead of aborting, the recorded score is an exact
    /// value inside the aspiration window rather than a bound.
    ///
    /// # Returns
    ///
    /// The proven root move and its score, or `None` when no root move raised
    /// alpha in the attempt or the flavour is off.
    fn partial_root_improvement(&self) -> Option<(Move, i32)> {
        self.partial_root
    }

    /// Used for reading what the previous iteration's move earned in the
    /// aborted iteration.
    ///
    /// # Returns
    ///
    /// The score, or `None` when the budget expired before that move's root
    /// search finished.
    fn root_previous_best_score(&self) -> Option<i32> {
        self.root_previous_best_score
    }

    /// Used for cloning the principal variation assembled at the root.
    ///
    /// # Returns
    ///
    /// The root principal variation as an owned move list.
    fn root_pv(&self) -> Vec<Move> {
        self.pv[0].clone()
    }

    /// Used for reporting the root principal variation, continued through
    /// the transposition table where the collected line stops early.
    ///
    /// The collected line ends wherever a PV node returned on a table cutoff.
    /// With `Threads>1` the helpers fill the shared table deeply enough that
    /// this happens as early as ply one, leaving a one-move line at depth 18
    /// (JAN-UCI-009). The continuation follows each reached position's stored
    /// move while that move is legal there. It asks the shared table's line
    /// section first, which keeps exact principal-variation results out of
    /// the search's reach (`JAN-UCI-035`) together with the moves each
    /// result's line went on with; those are played on, each while it is
    /// legal, so one surviving entry carries a whole tail where a helper has
    /// since reused the tail's own buckets (`JAN-UCI-035B`). Where the line
    /// section holds no legal move, the main section's move is taken. A local
    /// table has no line section, so the one-thread line is unchanged. The
    /// continuation stops at a position drawn by the fifty-move rule or
    /// insufficient material, at a position the line already passed through,
    /// at a position the game before the root already holds twice, and once
    /// the line holds `depth` moves. The two repetition stops are the
    /// search's own rule in [`Self::is_search_draw`]: one recurrence on the
    /// path, or a third occurrence counting the game.
    ///
    /// The table is only read, so the search, its node count and its move
    /// choice do not change, and the collected prefix, including the reported
    /// move, is returned unaltered. With `Threads=1` the continuation is as
    /// deterministic as the table it reads.
    ///
    /// # Arguments
    ///
    /// * `root` - position the line starts from
    /// * `depth` - iteration depth, which bounds the continued line's length
    ///
    /// # Returns
    ///
    /// The collected line followed by its table continuation.
    fn reported_root_pv(&self, root: &Position, depth: u8) -> Vec<Move> {
        let mut line = self.root_pv();
        let limit = usize::from(depth).min(MAX_SEARCH_PLY);
        if line.is_empty() || line.len() >= limit {
            return line;
        }
        let mut position = root.clone();
        let mut keys = Vec::with_capacity(limit + 1);
        keys.push(position.key());
        for &mv in &line {
            if position.make_move(mv).is_err() {
                return line;
            }
            keys.push(position.key());
        }
        // The rest of the line entry the walk last took a move from, last
        // move first, so the next one is popped.
        let mut pending: Vec<Move> = Vec::new();
        while line.len() < limit {
            let key = position.key();
            if position.halfmove_clock() >= 100
                || position.is_insufficient_material()
                || keys[..keys.len() - 1].contains(&key)
                || self
                    .game_history
                    .iter()
                    .filter(|&&seen| seen == key)
                    .count()
                    >= 2
            {
                break;
            }
            let legal_moves = position.legal_moves();
            let is_legal = |mv: &Move| legal_moves.contains(mv);
            let mv = if let Some(mv) = pending.pop().filter(is_legal) {
                mv
            } else {
                let table_key = self.transposition_key(&position, key);
                let found = self
                    .table
                    .probe_line(table_key)
                    .and_then(|found| {
                        let mv = found.hit.payload.best_move().filter(is_legal)?;
                        Some((mv, found.continuation))
                    })
                    .or_else(|| {
                        let mv = self
                            .table
                            .probe(table_key)?
                            .payload
                            .best_move()
                            .filter(is_legal)?;
                        Some((mv, Vec::new()))
                    });
                let Some((mv, continuation)) = found else {
                    break;
                };
                pending = continuation;
                pending.reverse();
                mv
            };
            if position.make_move(mv).is_err() {
                break;
            }
            line.push(mv);
            keys.push(position.key());
        }
        line
    }

    /// Used for searching the root of one iteration inside an aspiration
    /// window that widens until the score falls inside it.
    ///
    /// From `ASPIRATION_START_DEPTH` on, once an iteration has completed, the
    /// window opens [`ASPIRATION_WINDOW`] either side of
    /// `center`; before that it is fully open. A fail low or fail high grows
    /// the window with [`aspiration_grow`], moves the failed bound to the
    /// returned score and searches again, so the loop ends only with a score
    /// inside the window, a bound that is already fully open, or a stopped
    /// search. Shared by the single-line and `MultiPV` drivers so the retry
    /// arithmetic cannot drift between them.
    ///
    /// # Arguments
    ///
    /// * `position` - root position of the search
    /// * `depth` - depth of the iteration being searched
    /// * `completed_depth` - depth of the last finished iteration, zero before
    ///   the first
    /// * `center` - score the window is centred on: the previous iteration's
    ///   score for the line being searched
    ///
    /// # Returns
    ///
    /// The root score once it needs no further widening, or `None` when the
    /// search was stopped before the root finished.
    fn search_root_aspirated(
        &mut self,
        position: &Position,
        depth: u8,
        completed_depth: u8,
        center: i32,
    ) -> Option<i32> {
        let mut window = ASPIRATION_WINDOW;
        let (mut alpha, mut beta) = if depth >= ASPIRATION_START_DEPTH && completed_depth > 0 {
            (
                center.saturating_sub(window).max(-INFINITY),
                center.saturating_add(window).min(INFINITY),
            )
        } else {
            (-INFINITY, INFINITY)
        };
        let mut failed_high = 0i32;
        loop {
            self.clear_root_pv();
            let mut working = position.clone();
            let score = self.negamax(
                &mut working,
                root_research_depth(
                    i32::from(depth),
                    failed_high,
                    self.params.root_fail_high_reduction,
                ),
                (alpha, beta),
                0,
                true,
                false,
            )?;

            if score <= alpha && alpha > -INFINITY {
                failed_high = 0;
                window = aspiration_grow(window);
                alpha = score.saturating_sub(window).max(-INFINITY);
                beta = center.saturating_add(window).min(INFINITY);
                continue;
            }
            if score >= beta && beta < INFINITY {
                failed_high = failed_high.saturating_add(1);
                window = aspiration_grow(window);
                alpha = center.saturating_sub(window).max(-INFINITY);
                beta = score.saturating_add(window).min(INFINITY);
                continue;
            }
            return Some(score);
        }
    }

    /// Used for checking cancellation and resource budgets between completed
    /// depths.
    ///
    /// Soft time limits are scaled through [`stability_budget_millis`] with
    /// the count of consecutive stable iterations before comparison.
    ///
    /// An expired clock alone does not prevent the first iteration: the
    /// search attempts one completed root pass before honoring time expiry.
    /// External cancellation also permits the first attempt; only depth one
    /// waives it inside the tree. An exhausted nonzero node budget always takes
    /// precedence and may leave only the legal fallback. A zero node limit
    /// means unlimited nodes, not an already exhausted budget. Helpers may
    /// skip depths according to their schedules, so their first attempted pass
    /// need not be depth one.
    ///
    /// # Arguments
    ///
    /// * `completed_depth` - depth of the last iteration that finished, zero
    ///   before the first one
    /// * `stable_iterations` - consecutive iterations with an unchanged best
    ///   move
    /// * `dropped` - score drop feeding the soft-budget scaler
    ///
    /// # Returns
    ///
    /// `true` when the search must stop before starting another iteration.
    fn should_stop_before_iteration(
        &mut self,
        completed_depth: u8,
        stable_iterations: u8,
        dropped: i32,
    ) -> bool {
        // Complete a searched move before honoring cancellation, but never
        // exceed an explicit node budget, even during the first iteration.
        if (completed_depth > 0 && self.stop.load(Ordering::Relaxed))
            || (self.limits.max_nodes > 0 && self.nodes >= self.limits.max_nodes)
        {
            self.stopped = true;
            return true;
        }
        let expired = self.limits.hard_expired(self.started.elapsed())
            || match self.limits.soft_time {
                Some(soft) => {
                    self.started.elapsed()
                        >= self.scaled_soft_budget(soft, stable_iterations, dropped)
                }
                None => false,
            }
            || match self.limits.live_soft_state() {
                Some((soft, elapsed)) => {
                    elapsed >= self.scaled_soft_budget(soft, stable_iterations, dropped)
                }
                None => false,
            };
        if !expired {
            return false;
        }
        if completed_depth == 0 {
            // An expired clock is exactly when a move still has to be played,
            // so run depth one anyway. `stopped` stays clear, so the flag goes
            // on meaning "this search was cut short".
            return false;
        }
        self.stopped = true;
        true
    }

    /// Used for scaling a nominal soft budget before an elapsed-time
    /// comparison.
    ///
    /// A single-reply root first caps the nominal target at
    /// [`SINGLE_REPLY_SOFT_CAP_MILLIS`]; the capped target is then scaled
    /// through [`stability_budget_millis`]. The math is pure, so fixed-node
    /// and fixed-depth searches, which carry no soft budget, never reach it.
    ///
    /// # Arguments
    ///
    /// * `soft` - nominal soft budget published by the limits
    /// * `stable_iterations` - completed iterations with an unchanged best
    ///   move
    ///
    /// # Returns
    ///
    /// The scaled soft budget to compare against elapsed time.
    fn scaled_soft_budget(&self, soft: Duration, stable_iterations: u8, dropped: i32) -> Duration {
        let mut soft_millis = duration_millis(soft);
        if self.single_reply_root {
            soft_millis = soft_millis.min(SINGLE_REPLY_SOFT_CAP_MILLIS);
        }
        let stable = stability_budget_millis(soft_millis, stable_iterations);
        #[cfg(janus_research_tools)]
        let stable = crate::search_math::falling_eval_budget_millis(
            stable,
            dropped,
            self.params.falling_eval_percent,
        );
        #[cfg(not(janus_research_tools))]
        let _ = dropped;
        Duration::from_millis(stable)
    }

    /// Used for accounting one node and enforcing hard limits at bounded
    /// intervals.
    ///
    /// The node budget is checked on every entry. Cancellation is waived only
    /// during depth one, so immediate stop can return a searched move. The hard
    /// clock is consulted only once the first root iteration has completed —
    /// the check is guarded by `guaranteed_depth == 0`. Thereafter the clock
    /// is consulted for each of the first [`STOP_CHECK_EVERY_NODE_UNTIL`]
    /// nodes and then whenever
    /// [`ClockPoll`] schedules a read, at most [`STOP_CHECK_INTERVAL`] nodes
    /// apart and about a millisecond apart in time.
    ///
    /// When the main worker opted into progress reports, every
    /// [`STOP_CHECK_INTERVAL`]th node offers one through
    /// [`Self::poll_progress`], which reads only search state. On the same
    /// nodes a helper whose limits carry a node tally adds the
    /// [`STOP_CHECK_INTERVAL`] nodes just completed to it, so the tally stays
    /// a lower bound of this search's count.
    ///
    /// # Arguments
    ///
    /// * `ply` - distance from the root, used to track selective depth
    ///
    /// # Returns
    ///
    /// `true` when the search may continue at this node.
    fn enter_node(&mut self, ply: usize) -> bool {
        if self.guaranteed_depth != 1 && self.stop.load(Ordering::Relaxed) {
            self.stopped = true;
            return false;
        }
        if self.limits.max_nodes > 0 && self.nodes >= self.limits.max_nodes {
            self.stopped = true;
            return false;
        }
        self.nodes = self.nodes.saturating_add(1);
        self.selective_depth = self.selective_depth.max(ply_u16(ply));

        // The clock, and only the clock, is waived while the first root
        // iteration runs. Without that waiver an already-expired clock aborts
        // depth one part-way and the root returns `legal_moves[0]` in
        // generation order -- `a2a3` from the start position, where Stockfish
        // 19 under the identical command returns `e2e4`. The waiver is
        // bounded by the first root iteration. Cancellation is waived only
        // at depth one; the exact node budget above is never waived.
        if self.guaranteed_depth == 0
            && (self.nodes <= STOP_CHECK_EVERY_NODE_UNTIL || self.clock_poll.due(self.nodes))
            && self.hard_clock_expired()
        {
            self.stopped = true;
            return false;
        }
        // Progress reports and helper node tallies keep a fixed node boundary
        // of their own, independent of the clock schedule above. A search
        // that opted into neither pays two `Option` tests on these nodes.
        if self.nodes % STOP_CHECK_INTERVAL == 0 {
            if self.progress.is_some() {
                self.poll_progress();
            }
            self.limits.publish_nodes(STOP_CHECK_INTERVAL);
        }
        true
    }

    /// Used for reading the hard clock at a node [`Self::enter_node`] chose.
    ///
    /// A read past the every-node window is a scheduled one: its time is
    /// handed to [`ClockPoll::record`], which places the next. A search
    /// without a hard clock reads nothing.
    ///
    /// # Returns
    ///
    /// `true` when a hard deadline has passed.
    fn hard_clock_expired(&mut self) -> bool {
        if !self.limits.has_hard_clock() {
            return false;
        }
        let elapsed = self.started.elapsed();
        if self.nodes > STOP_CHECK_EVERY_NODE_UNTIL {
            self.clock_poll.record(self.nodes, elapsed);
        }
        self.limits.hard_expired(elapsed)
    }

    /// Used for reading the tablebase hit counter of this search.
    ///
    /// # Returns
    ///
    /// Successful table accesses since the worker reset the counter; zero
    /// when no tablebases are configured.
    fn tb_hits(&self) -> u64 {
        self.syzygy.as_ref().map_or(0, |prober| prober.hits())
    }

    /// Used for choosing the TT domain without changing core repetition rules.
    ///
    /// Evaluators that promise equal scores under [`Position::key`] use the
    /// clock-bucketed key; any other evaluator keeps the complete clock key,
    /// because it may inspect fields that key omits.
    ///
    /// # Arguments
    ///
    /// * `position` - node position
    /// * `repetition_key` - the node's repetition key
    ///
    /// # Returns
    ///
    /// The key this search stores and probes the node under.
    fn transposition_key(&self, position: &Position, repetition_key: u64) -> u64 {
        if self.cache_position_scores {
            return bucketed_transposition_key(repetition_key, position.halfmove_clock());
        }
        position.tt_key_with_history_from_repetition_key(repetition_key)
    }

    /// Used for decoding a TT score, withholding one the reader's clock cannot use.
    ///
    /// Move hints remain available even when this returns no reusable score.
    ///
    /// # Arguments
    ///
    /// * `position` - probing position
    /// * `stored` - the entry's node-relative score
    /// * `ply` - root-relative ply of the probing position
    ///
    /// # Returns
    ///
    /// The root-relative score, or `None` when the bucketed domain's rules
    /// withhold it.
    fn transposition_score(&self, position: &Position, stored: i32, ply: usize) -> Option<i32> {
        if self.cache_position_scores && !bucketed_score_reusable(stored, position.halfmove_clock())
        {
            return None;
        }
        Some(score_from_tt(stored, ply_u16(ply)))
    }

    /// Used for probing the Syzygy tables at an interior node.
    ///
    /// The probe runs only when every gate holds: probing enabled, the
    /// piece count within the (root-adjusted) cardinality with sufficient
    /// remaining depth at the boundary, a zeroed halfmove clock, and no
    /// castling rights. A successful verdict maps to a score and bound
    /// honoring the `Syzygy50MoveRule` option. Tablebase scores live below
    /// the mate band so search can still establish a shorter forced mate.
    ///
    /// # Arguments
    ///
    /// * `position` - node position; mutated and restored during probing
    /// * `depth` - remaining full-width depth in plies
    /// * `ply` - distance from the search root (positive here)
    ///
    /// # Returns
    ///
    /// The WDL bound and root-relative score, or `None` if unavailable.
    fn tablebase_bound(
        &mut self,
        position: &mut Position,
        depth: i32,
        ply: usize,
    ) -> Option<(Bound, i32)> {
        if self.tb_cardinality == 0 {
            return None;
        }
        let piece_count = usize::from(Square::count_in(position.occupancy()));
        let probe_depth = self
            .syzygy
            .as_ref()
            .map_or(0, |prober| prober.probe_depth());
        // The depth gate applies at every supported piece count, not only at
        // the largest one. Restricting it to `piece_count == tb_cardinality`
        // made `SyzygyProbeDepth` unable to reduce probing cost at all: three-
        // and four-man positions were probed at every depth regardless of the
        // option, and PERF-219 measured raising it from 1 to 8 changing node
        // throughput by nothing.
        if piece_count > self.tb_cardinality
            || depth < probe_depth
            || position.halfmove_clock() != 0
            || position.castling_rights().bits() != 0
        {
            return None;
        }
        let prober = self.syzygy.as_mut()?;
        let rule50 = prober.rule50();
        let wdl = prober.probe_wdl(position)?;

        // With the fifty-move rule active, cursed wins and blessed losses
        // count as draws with a slight nudge toward the real outcome.
        let draw_band = i32::from(rule50);
        let verdict = wdl.value();
        Some(if verdict < -draw_band {
            (Bound::Upper, -TB_WIN_SCORE + ply_i32(ply))
        } else if verdict > draw_band {
            (Bound::Lower, TB_WIN_SCORE - ply_i32(ply))
        } else {
            (Bound::Exact, 2 * verdict * draw_band)
        })
    }

    /// The WDL table proves an outcome for the position without naming a move.
    fn store_tablebase_bound(
        &mut self,
        tt_key: u64,
        depth: i32,
        ply: usize,
        bound: Bound,
        score: i32,
    ) {
        // Record the verdict at a strengthened depth so shallower probes
        // reuse it instead of touching the tables again.
        let stored_depth = depth_u16(depth + TABLEBASE_DEPTH_BONUS);
        self.table.store(
            tt_key,
            TtPayload::new(
                stored_depth,
                score_to_tt(score, ply_u16(ply)),
                bound,
                NO_MOVE,
            )
            .with_pv(self.tt_pvs[ply]),
            self.generation,
        );
    }

    /// Resolve a node at the stack limit without entering another ply.
    /// The caller counted this node but has not yet cleared its old line.
    fn ply_limit_score(&mut self, position: &Position, ply: usize, null_node: bool) -> i32 {
        self.pv[ply].clear();
        let mut checks = position.check_info();
        if !checks.has_legal_move() {
            return terminal_score(checks.in_check(), ply_u16(ply));
        }
        if !null_node && self.is_search_draw(position, ply, position.key()) {
            return 0;
        }
        self.static_score(position, ply)
    }

    /// Used for detecting rule draws, true game-history threefolds, and
    /// search cycles.
    ///
    /// Historical positions require two matching prior occurrences because the
    /// current node is the third. A matching position already on the current
    /// search path is deliberately treated as a draw on its first recurrence;
    /// this standard engine cycle rule prevents reversible loops from consuming
    /// the remaining search. Both scans step by two for side-to-move parity and
    /// stop at the current position's reversible halfmove boundary. Descendants
    /// of a search-only null move cannot consult positions before that null;
    /// the caller restores the previous boundary when leaving its subtree.
    ///
    /// # Arguments
    ///
    /// * `position` - position tested for draw adjudication
    /// * `ply` - distance from the search root
    /// * `key` - repetition key of `position`
    ///
    /// # Returns
    ///
    /// `true` when the node adjudicates as a draw.
    fn is_search_draw(&self, position: &Position, ply: usize, key: u64) -> bool {
        if position.halfmove_clock() >= 100 || position.is_insufficient_material() {
            return true;
        }
        let preceding = self.game_history.len().saturating_add(ply);
        let mut reversible = usize::from(position.halfmove_clock()).min(preceding);
        if self.repetition_null_boundary != 0 {
            reversible = reversible.min(ply.saturating_sub(self.repetition_null_boundary));
        }
        if reversible < 2 {
            return false;
        }

        let mut historical_occurrences = 0_u8;
        for distance in (2..=reversible).step_by(2) {
            if distance <= ply {
                if self.path_keys[ply - distance] == key {
                    return true;
                }
                continue;
            }
            let history_index = preceding - distance;
            if self.game_history[history_index] == key {
                historical_occurrences += 1;
                if historical_occurrences >= 2 {
                    return true;
                }
            }
        }
        false
    }

    /// Used for replacing this ply's PV with `mv` followed by the child's unchanged suffix.
    ///
    /// Disjoint row borrows copy the child directly into the parent's retained
    /// storage, without a temporary vector. The search's stack guard guarantees
    /// that both `ply` and `ply + 1` have PV rows.
    ///
    /// # Arguments
    ///
    /// * `ply` - ply whose principal-variation suffix is replaced
    /// * `mv` - move that raised alpha at this ply
    fn update_pv(&mut self, ply: usize, mv: Move) {
        let (parents, children) = self.pv.split_at_mut(ply + 1);
        let parent = &mut parents[ply];
        parent.clear();
        parent.push(mv);
        parent.extend_from_slice(&children[0]);
    }
}

/// Used for converting a duration to milliseconds, saturating values wider
/// than `u64`.
///
/// # Arguments
///
/// * `duration` - duration to convert
///
/// # Returns
///
/// The duration in whole milliseconds, capped at [`u64::MAX`].
fn duration_millis(duration: Duration) -> u64 {
    let millis = duration.as_millis();
    u64::try_from(millis).unwrap_or(u64::MAX)
}

/// Used for converting a bounded search ply to the mate-score
/// representation.
///
/// # Arguments
///
/// * `ply` - search ply, bounded below [`MAX_SEARCH_PLY`]
///
/// # Returns
///
/// The ply as a `u16`, saturating at `u16::MAX`, which bounded search plies
/// never reach.
fn ply_u16(ply: usize) -> u16 {
    u16::try_from(ply).unwrap_or(u16::MAX)
}

/// Used for storing a search depth in the `u16` depth field of a table
/// payload.
///
/// # Arguments
///
/// * `depth` - remaining depth, possibly negative or above `u16::MAX`
///
/// # Returns
///
/// `depth` clamped to `0..=u16::MAX`.
fn depth_u16(depth: i32) -> u16 {
    u16::try_from(depth.clamp(0, i32::from(u16::MAX))).unwrap_or(u16::MAX)
}

/// Used for converting a bounded search ply to signed score arithmetic.
///
/// # Arguments
///
/// * `ply` - search ply, bounded below [`MAX_SEARCH_PLY`]
///
/// # Returns
///
/// The ply as an `i32`, saturating at `i32::MAX`, which bounded search plies
/// never reach.
fn ply_i32(ply: usize) -> i32 {
    i32::try_from(ply).unwrap_or(i32::MAX)
}

/// Used for finding the first canonical legal move that immediately
/// checkmates.
///
/// # Arguments
///
/// * `position` - position whose moves are probed
/// * `legal_moves` - canonical legal moves to test in order
///
/// # Returns
///
/// The first mating move, or `None` when no move mates in one.
///
/// # Panics
///
/// Panics when a listed move cannot be applied to `position`.
fn find_mate_in_one(position: &Position, legal_moves: &[Move]) -> Option<Move> {
    let mut child = position.clone();
    for mv in legal_moves {
        #[allow(clippy::expect_used)] // Invariant: Root legal move is applicable to its position.
        let undo = child
            .make_move(*mv)
            .expect("root legal move is applicable to its position");
        let checkmate = child.in_check(child.side_to_move()) && !child.has_legal_move();
        child.unmake_move(*mv, undo);
        if checkmate {
            return Some(*mv);
        }
    }
    None
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
