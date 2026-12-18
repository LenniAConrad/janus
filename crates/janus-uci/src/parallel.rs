//! Lazy-SMP alpha-beta helpers, aggregate telemetry and progress reporting.
//!
//! Parked helper threads receive one owned searcher per job. The leader
//! collects the searchers in worker order before returning the pool to UCI.
//! The workers share one table and publish nodes to one search-local tally.

use super::report::duration_millis;
use super::workers::ParkedWorker;
use super::{CoordinatorEvent, JanusEvaluator};
use janus_core::{Move, Position};
use janus_engine::{
    AlphaBeta, PreparedSyzygyRoot, SearchError, SearchInfo, SearchLimits, SearchRequest,
    SearchResult,
};
use std::io;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender as Sender;
use std::sync::Arc;
use std::time::Duration;

/// Used for the minimum time between `info` lines while one long iteration is
/// still running (`JAN-UCI-011`).
///
/// The main worker reports the root move it is searching whenever this much
/// time has passed since its previous report of either kind, so an iteration
/// that finishes inside it stays silent and a GUI sees output at least about
/// once a second during a deep iteration. Only the main worker is enabled; the
/// helpers are never asked to report.
pub(super) const PROGRESS_INTERVAL: Duration = Duration::from_secs(1);

/// Used for partitioning an exact node budget across workers using
/// remainder distribution.
///
/// Workers with an index below the remainder receive one extra node so the
/// per-worker budgets sum exactly to the requested total. Limits without a
/// node budget, or single-worker pools, pass through unchanged.
///
/// # Arguments
///
/// * `limits` - limits carrying the aggregate node budget
/// * `worker` - zero-based worker index
/// * `workers` - total worker count
///
/// # Returns
///
/// Limits with this worker's share of the node budget.
///
pub(super) fn per_worker_limits(
    mut limits: SearchLimits,
    worker: usize,
    workers: usize,
) -> SearchLimits {
    if limits.max_nodes > 0 && workers > 1 {
        // `usize` is at most 64 bits on every supported target, so the
        // saturating fallback is never taken.
        let worker = u64::try_from(worker).unwrap_or(u64::MAX);
        let workers = u64::try_from(workers).unwrap_or(u64::MAX);
        let base = limits.max_nodes / workers;
        let remainder = limits.max_nodes % workers;
        limits.max_nodes = base + u64::from(worker < remainder);
    }
    limits
}

/// First OS refusal encountered while growing the helper pool.
///
/// The value travels with the completed search so only the UCI coordinator
/// writes its diagnostic to the long-lived stdout lock.
pub(super) struct HelperSpawnFailure {
    /// The zero-based index of the refused helper.
    pub(super) helper_index: usize,
    /// Number of helpers admitted before the refusal.
    pub(super) admitted_helpers: usize,
    /// Operating-system admission diagnostic.
    pub(super) error: io::Error,
}

/// Search result and count of helpers that could not admit their workspace.
pub(super) struct ParallelSearchOutcome<T> {
    /// Authoritative search result or search-start failure.
    pub(super) result: Result<T, SearchError>,
    /// Count of helpers whose workspace was refused.
    pub(super) helper_workspace_refusals: usize,
}

/// Minimum share required before admitting another node-limited worker.
///
/// The main worker alone supplies the verdict. One node per worker can
/// starve it even at the starting position, whose first classical iteration
/// takes about 26 nodes. This floor reserves room for shallow work without
/// assuming every root can complete an iteration in that share.
const MIN_NODES_PER_WORKER: u64 = 32;

/// Caps participation in a node-limited search while always retaining the leader.
pub(super) fn active_worker_count(configured: usize, limits: &SearchLimits) -> usize {
    if limits.max_nodes == 0 {
        configured
    } else {
        let affordable = (limits.max_nodes / MIN_NODES_PER_WORKER).max(1);
        configured.min(usize::try_from(affordable).unwrap_or(usize::MAX))
    }
}

/// Helper mailboxes in worker-index order. Idle threads hold no searcher.
#[derive(Default)]
pub(super) struct HelperThreads(Vec<ParkedWorker<HelperTask, HelperReply>>);

impl HelperThreads {
    /// Grows the pool to serve the active worker count, including the leader.
    ///
    /// An OS refusal leaves the admitted prefix available to this search.
    /// Previously admitted threads are kept for later searches with larger
    /// node budgets. Only a configuration shrink reduces their count.
    pub(super) fn admit(&mut self, worker_count: usize) -> Option<HelperSpawnFailure> {
        let desired = worker_count.saturating_sub(1);
        while self.0.len() < desired {
            match ParkedWorker::spawn("janus-alpha-beta-helper", run_helper) {
                Ok(thread) => self.0.push(thread),
                Err(error) => {
                    let index = self.0.len();
                    return Some(HelperSpawnFailure {
                        helper_index: index,
                        admitted_helpers: index,
                        error,
                    });
                }
            }
        }
        None
    }

    /// Joins surplus idle helpers after the configured worker count decreases.
    pub(super) fn truncate(&mut self, worker_count: usize) {
        self.0.truncate(worker_count.saturating_sub(1));
    }
}

/// Inputs shared by the helpers for one search. Copies of the root and
/// filters give their jobs ownership independent of the leader's stack.
struct HelperContext {
    root: Position,
    history: Vec<u64>,
    root_moves: Option<Vec<Move>>,
    syzygy_root: Option<PreparedSyzygyRoot>,
    multi_pv: usize,
    stop: AtomicBool,
}

/// One worker takes its searcher and limits through the mailbox.
struct HelperTask {
    worker: AlphaBeta<JanusEvaluator>,
    index: usize,
    limits: SearchLimits,
    context: Arc<HelperContext>,
}

type HelperResult = Result<(u64, u64), SearchError>;
type HelperReply = std::thread::Result<(AlphaBeta<JanusEvaluator>, HelperResult)>;

/// Searches without an observer and returns ownership and the counters.
fn run_helper(task: HelperTask) -> HelperReply {
    let HelperTask {
        mut worker,
        index,
        limits,
        context,
    } = task;
    catch_unwind(AssertUnwindSafe(move || {
        let result = worker
            .search_request_with_syzygy_root(
                SearchRequest {
                    history: &context.history,
                    root_moves: context.root_moves.as_deref(),
                    multi_pv: context.multi_pv,
                    worker_index: index,
                    ..SearchRequest::new(&context.root, limits, &context.stop)
                },
                context.syzygy_root.as_ref(),
                |_| {},
            )
            .map(|lines| search_batch_telemetry(&lines));
        (worker, result)
    }))
}

/// Aggregate telemetry and first fatal error, in worker order.
#[derive(Default)]
pub(super) struct HelperSearchSummary {
    pub(super) fatal_error: Option<SearchError>,
    pub(super) nodes: u64,
    pub(super) tb_hits: u64,
    pub(super) workspace_refusals: usize,
}

impl HelperSearchSummary {
    /// Counts a workspace refusal separately from fatal search errors.
    pub(super) fn record(&mut self, result: HelperResult) {
        match result {
            Ok((nodes, tb_hits)) => {
                self.nodes = self.nodes.saturating_add(nodes);
                self.tb_hits = self.tb_hits.saturating_add(tb_hits);
            }
            Err(SearchError::ResourceExhausted) => {
                self.workspace_refusals = self.workspace_refusals.saturating_add(1);
            }
            Err(error) => {
                self.fatal_error.get_or_insert(error);
            }
        }
    }
}

/// Helper-only cancellation raised when the authoritative main search ends.
///
/// Helpers exist to fill the shared table for the main worker, and the main
/// worker's result is the answer, so once it returns nothing a helper does can
/// change the move. Without this release a helper that is mid-iteration when
/// the main worker stops at its soft budget runs on to its own hard deadline,
/// and joining it delays `bestmove`.
/// Raising the token from `Drop` releases helpers on a normal return and on an
/// unwinding main search alike, so a main-worker panic cannot leave the scope
/// waiting on helpers with an unbounded budget.
pub(super) struct HelperRelease<'token> {
    /// Used for signalling every helper of one search to stop; never the
    /// coordinator's token, whose `stop` semantics belong to the protocol.
    pub(super) token: &'token AtomicBool,
}

impl Drop for HelperRelease<'_> {
    /// Used for stopping every helper of the search this guard belongs to.
    fn drop(&mut self) {
        self.token.store(true, Ordering::Relaxed);
    }
}

/// Runs one leader search with a prefix of the parked helpers.
///
/// The budget is split over the same active count even if OS admission left
/// fewer helpers. Inactive searchers stay in the vector. Active searchers
/// return in order, before the inactive suffix. On unwind the guard stops
/// the helpers before the job drops the pool and joins its threads.
fn run_with_helpers<T>(
    workers: &mut Vec<AlphaBeta<JanusEvaluator>>,
    threads: &HelperThreads,
    worker_count: usize,
    request: &SearchRequest<'_>,
    search_main: impl FnOnce(
        &mut AlphaBeta<JanusEvaluator>,
        &AtomicU64,
        Option<&PreparedSyzygyRoot>,
    ) -> Result<T, SearchError>,
) -> (Result<T, SearchError>, HelperSearchSummary) {
    let helpers = &threads.0[..threads.0.len().min(worker_count - 1)];
    let mut summary = HelperSearchSummary::default();
    if helpers.is_empty() {
        return (
            search_main(&mut workers[0], &AtomicU64::new(0), None),
            summary,
        );
    }

    let syzygy_root = match workers[0].prepare_syzygy_root(request) {
        Ok(root) => root,
        Err(error) => return (Err(error), summary),
    };
    let context = Arc::new(HelperContext {
        root: request.position.clone(),
        history: request.history.to_vec(),
        root_moves: request.root_moves.map(<[Move]>::to_vec),
        multi_pv: request.multi_pv,
        syzygy_root,
        stop: AtomicBool::new(false),
    });
    let helper_nodes = Arc::new(AtomicU64::new(0));
    let release = HelperRelease {
        token: &context.stop,
    };
    for (index, (thread, worker)) in helpers
        .iter()
        .zip(workers.drain(1..=helpers.len()))
        .enumerate()
    {
        let limits = per_worker_limits(request.limits.clone(), index + 1, worker_count)
            .with_node_tally(Arc::clone(&helper_nodes));
        let sent = thread.submit(HelperTask {
            worker,
            index: index + 1,
            limits,
            context: Arc::clone(&context),
        });
        assert!(sent.is_ok(), "parked search helper exited before dispatch");
    }
    let result = search_main(&mut workers[0], &helper_nodes, context.syzygy_root.as_ref());
    drop(release);

    // Drain every reply, even when a helper panics, before propagating the
    // first panic to the leader's recovery path.
    let mut first_panic = None;
    for thread in helpers {
        match thread.wait() {
            Ok(Ok((worker, result))) => {
                workers.push(worker);
                summary.record(result);
            }
            Ok(Err(payload)) => {
                first_panic.get_or_insert(payload);
            }
            Err(error) => panic!("parked search helper exited before replying: {error}"),
        }
    }
    if let Some(payload) = first_panic {
        resume_unwind(payload);
    }
    workers[1..].rotate_right(helpers.len());
    (result, summary)
}

/// Begins a shared-table generation exactly once before dispatching helpers.
fn begin_generation(workers: &[AlphaBeta<JanusEvaluator>]) -> bool {
    workers.first().is_some_and(|main| {
        !main.uses_shared_transposition_table() || main.advance_shared_generation().is_some()
    })
}

/// Used for running one authoritative main search plus shared-table
/// diversified helpers.
///
/// Helpers exchange bounds and ordering moves through one atomic table, but
/// never replace the main worker's move, score, depth, or PV. They poll a
/// search-local token rather than the coordinator's: the main worker polls the
/// coordinator, and its return raises the helpers' token through
/// [`HelperRelease`], so a coordinator `stop` reaches helpers through the main
/// worker and a main worker that finishes on its own budget never waits for
/// them. The final report's nodes are the exact sum over every successfully
/// completed worker; each earlier report adds the helpers' published node
/// tally, a lower bound of their visited nodes, to the main worker's own count,
/// so reported nodes never decrease and the rate a GUI derives from them counts
/// the whole pool (`JAN-UCI-06`). A helper-only workspace refusal is counted in
/// the outcome and leaves the main result valid. With one worker this returns
/// the exact local reference search unchanged, borrowing its snapshots directly
/// without copying variations or reading the unused helper tally.
///
/// # Arguments
///
/// * `workers` - pool whose first worker is the authoritative main
/// * `helpers` - admitted, parked helper threads
/// * `request` - root, limits, history, and root restrictions
/// * `observer` - callback receiving completed-depth lines and, from the main
///   worker, the in-iteration progress reports of [`PROGRESS_INTERVAL`]
///
/// # Returns
///
/// Main worker's result with aggregate telemetry and workspace refusals.
///
/// # Errors
///
/// The outcome contains [`SearchError::InvalidLimits`] when no worker is
/// active, a main-worker error, or the first non-resource helper error.
///
/// # Panics
///
/// Re-raises any helper thread panic.
pub(super) fn search_alpha_beta_parallel<F>(
    workers: &mut Vec<AlphaBeta<JanusEvaluator>>,
    helpers: &HelperThreads,
    request: &SearchRequest<'_>,
    mut observer: F,
) -> ParallelSearchOutcome<SearchResult>
where
    F: FnMut(&SearchInfo),
{
    if !begin_generation(workers) {
        return ParallelSearchOutcome {
            result: Err(SearchError::InvalidLimits),
            helper_workspace_refusals: 0,
        };
    }
    let limits = &request.limits;
    let worker_count = active_worker_count(workers.len(), limits);
    let started = limits.started_at();
    // Only the main worker's limits opt in; the helpers are cloned from the
    // aggregate limits and run through entry points that never report.
    let main_limits = per_worker_limits(limits.clone(), 0, worker_count)
        .with_progress_interval(PROGRESS_INTERVAL);
    let (main_result, helper_summary) = run_with_helpers(
        workers,
        helpers,
        worker_count,
        request,
        |main, helper_nodes, syzygy_root| {
            main.search_request_with_syzygy_root(
                SearchRequest {
                    limits: main_limits,
                    ..*request
                },
                syzygy_root,
                |batch| {
                    let info = &batch[0];
                    if worker_count == 1 {
                        observer(info);
                    } else {
                        let published = helper_nodes.load(Ordering::Relaxed);
                        let mut report = info.clone();
                        report.nodes = report.nodes.saturating_add(published);
                        observer(&report);
                    }
                },
            )
            .map(|mut lines| lines.remove(0))
        },
    );

    let result = match (main_result, helper_summary.fatal_error) {
        (Err(error), _) | (_, Some(error)) => Err(error),
        (Ok(main_result), None) if worker_count == 1 => Ok(main_result),
        (Ok(main_result), None) => {
            let mut selected = main_result;
            selected.nodes = selected.nodes.saturating_add(helper_summary.nodes);
            selected.tb_hits = selected.tb_hits.saturating_add(helper_summary.tb_hits);
            selected.elapsed = started.elapsed();
            selected.hashfull_per_mille = workers[0].current_hashfull_per_mille();
            if !is_unsearched_fallback(&selected) {
                observer(&search_info_from_result(&selected));
            }
            Ok(selected)
        }
    };
    ParallelSearchOutcome {
        result,
        helper_workspace_refusals: helper_summary.workspace_refusals,
    }
}

/// Used for running authoritative ranked `MultiPV` batches with
/// shared-table helpers.
///
/// The main worker's complete batch remains authoritative. Helpers diversify
/// the table contents only; their node counts are included in telemetry, as a
/// published lower bound in every report before the final batch and exactly
/// in it, the same rule as [`search_alpha_beta_parallel`]. As there, helpers
/// poll a search-local token that the main worker's return raises through
/// [`HelperRelease`]. A single active worker forwards borrowed batches directly;
/// multiworker reports borrow adjusted copies from one search-local buffer.
/// Its capacity is reused across progress, completed-depth and final batches;
/// intermediate copies also reuse each retained rank's PV allocation. Each
/// callback receives only the current batch in its original rank order.
///
/// # Arguments
///
/// * `workers` - pool whose first worker is the authoritative main
/// * `helpers` - admitted, parked helper threads
/// * `request` - root, limits, history, and root restrictions
/// * `observer` - callback receiving complete ranked batches and, from the main
///   worker, one-element progress batches every [`PROGRESS_INTERVAL`]
///
/// # Returns
///
/// Main worker's ranked batch with aggregate telemetry and workspace refusals.
///
/// # Errors
///
/// The outcome contains [`SearchError::InvalidLimits`] when no worker is
/// active, a main-worker error, or the first non-resource helper error.
///
/// # Panics
///
/// Re-raises any helper thread panic.
pub(super) fn search_alpha_beta_parallel_multi<F>(
    workers: &mut Vec<AlphaBeta<JanusEvaluator>>,
    helpers: &HelperThreads,
    request: &SearchRequest<'_>,
    mut observer: F,
) -> ParallelSearchOutcome<Vec<SearchResult>>
where
    F: FnMut(&[SearchInfo]),
{
    if !begin_generation(workers) {
        return ParallelSearchOutcome {
            result: Err(SearchError::InvalidLimits),
            helper_workspace_refusals: 0,
        };
    }
    let limits = &request.limits;
    let worker_count = active_worker_count(workers.len(), limits);
    let started = limits.started_at();
    // Only the main worker's limits opt in; the helpers are cloned from the
    // aggregate limits and run through entry points that never report.
    let main_limits = per_worker_limits(limits.clone(), 0, worker_count)
        .with_progress_interval(PROGRESS_INTERVAL);
    let mut reports = Vec::new();

    let (main_result, helper_summary) = run_with_helpers(
        workers,
        helpers,
        worker_count,
        request,
        |main, helper_nodes, syzygy_root| {
            main.search_request_with_syzygy_root(
                SearchRequest {
                    limits: main_limits,
                    ..*request
                },
                syzygy_root,
                |infos| {
                    if worker_count == 1 {
                        observer(infos);
                        return;
                    }
                    // One read per batch: every rank reports the same counter.
                    let published = helper_nodes.load(Ordering::Relaxed);
                    infos.clone_into(&mut reports);
                    for info in &mut reports {
                        info.nodes = info.nodes.saturating_add(published);
                    }
                    observer(&reports);
                },
            )
        },
    );

    let result = match (main_result, helper_summary.fatal_error) {
        (Err(error), _) | (_, Some(error)) => Err(error),
        (Ok(main_result), None) if worker_count == 1 => Ok(main_result),
        (Ok(main_result), None) => {
            let (nodes, tb_hits) = search_batch_telemetry(&main_result);
            let aggregate_nodes = nodes.saturating_add(helper_summary.nodes);
            let aggregate_tb_hits = tb_hits.saturating_add(helper_summary.tb_hits);
            let main_stopped = main_result.first().is_some_and(|line| line.stopped);
            let mut selected = main_result;
            let elapsed = started.elapsed();
            let hashfull = workers[0].current_hashfull_per_mille();
            for line in &mut selected {
                line.nodes = aggregate_nodes;
                line.tb_hits = aggregate_tb_hits;
                line.elapsed = elapsed;
                line.stopped = main_stopped;
                line.hashfull_per_mille = hashfull;
            }
            reports.clear();
            reports.extend(
                reported_final_lines(&selected)
                    .iter()
                    .map(search_info_from_result),
            );
            if !reports.is_empty() {
                observer(&reports);
            }
            Ok(selected)
        }
    };
    ParallelSearchOutcome {
        result,
        helper_workspace_refusals: helper_summary.workspace_refusals,
    }
}

/// Used for reading a complete `MultiPV` batch's shared telemetry once, from
/// its first rank. Summing ranks would count the same search repeatedly.
///
/// # Arguments
///
/// * `lines` - ranked batch whose lines carry the same search-wide counters
///
/// # Returns
///
/// `(nodes, tablebase hits)`, or `(0, 0)` for an empty batch.
fn search_batch_telemetry(lines: &[SearchResult]) -> (u64, u64) {
    lines
        .first()
        .map_or((0, 0), |line| (line.nodes, line.tb_hits))
}

/// Used for converting a final alpha-beta result into a protocol progress
/// snapshot.
///
/// # Arguments
///
/// * `result` - final ranked search result
///
/// # Returns
///
/// Snapshot carrying the result's depth, score, telemetry, and PV.
pub(super) fn search_info_from_result(result: &SearchResult) -> SearchInfo {
    SearchInfo {
        depth: result.depth,
        selective_depth: result.selective_depth,
        score: result.score,
        nodes: result.nodes,
        elapsed: result.elapsed,
        hashfull_per_mille: result.hashfull_per_mille,
        tb_hits: result.tb_hits,
        principal_variation: result.principal_variation.clone(),
        current_move: None,
    }
}

/// Used for comparing all snapshot fields except elapsed time without cloning
/// variations.
///
/// The cached timestamp is temporarily aligned with the borrowed report, then
/// restored even when another field differs. Callers decide separately whether
/// millisecond changes matter; the cache retains its wire-normalized time.
fn same_search_info_except_elapsed(info: &SearchInfo, cached: &mut SearchInfo) -> bool {
    let elapsed = std::mem::replace(&mut cached.elapsed, info.elapsed);
    let same = *info == *cached;
    cached.elapsed = elapsed;
    same
}

/// Used for sending a complete `MultiPV` batch as ordered one-based
/// coordinator events, suppressing only an identical preceding wire batch.
///
/// Millisecond-normalized snapshots match every field rendered by
/// [`write_search_info`](super::report::write_search_info). A changed line sends the entire batch, preserving
/// ranked final telemetry and PVs. State belongs to one search and is reset
/// before its first callback, including ponder and stopped searches.
/// Comparison borrows snapshots before copying a changed batch into the cache,
/// retaining the cache's capacity and each retained rank's PV allocation;
/// duplicate batches do not clone variations.
///
/// A progress report (`current_move` set, `JAN-UCI-011`) is not an iteration
/// batch: it is forwarded as a [`CoordinatorEvent::AlphaBetaProgress`] and
/// returns before `last_infos` is read or written, so it can neither suppress
/// nor force a later iteration line, and the final batch compares against the
/// last completed iteration as if the report had never happened.
///
/// # Arguments
///
/// * `sender` - coordinator channel receiving the events
/// * `search_id` - identifier echoed by every event
/// * `infos` - ranked snapshots in `MultiPV` order
/// * `last_infos` - previous wire-equivalent batch for this search only
pub(super) fn send_alpha_beta_infos(
    sender: &Sender<CoordinatorEvent>,
    search_id: u64,
    infos: &[SearchInfo],
    last_infos: &mut Vec<SearchInfo>,
) {
    if let [info] = infos {
        if info.current_move.is_some() {
            let _ = sender.send(CoordinatorEvent::AlphaBetaProgress {
                search_id,
                info: info.clone(),
            });
            return;
        }
    }
    if infos.len() == last_infos.len()
        && infos.iter().zip(last_infos.iter_mut()).all(|(info, last)| {
            duration_millis(info.elapsed) == duration_millis(last.elapsed)
                && same_search_info_except_elapsed(info, last)
        })
    {
        return;
    }
    infos.clone_into(last_infos);
    for info in last_infos {
        info.elapsed = Duration::from_millis(duration_millis(info.elapsed));
    }
    for (index, info) in infos.iter().enumerate() {
        let _ = sender.send(CoordinatorEvent::AlphaBetaInfo {
            search_id,
            multipv: index + 1,
            info: info.clone(),
        });
    }
}

/// Used for emitting authoritative final info lines before the matching
/// best-move event.
///
/// The final batch is skipped when it differs from the last batch sent only
/// in elapsed time. A search that ran to its `go depth` or node budget ends
/// on the iteration it just reported, so re-sending it repeats every line
/// with a later `time` and `nps` whenever the millisecond has ticked
/// (JAN-UCI-FINAL-TIMING). Any other change, such as the nodes of an
/// interrupted iteration, helper totals, or an accepted partial-root move,
/// still sends the whole batch.
/// Comparison borrows the results and cached snapshots, ignoring elapsed time
/// without changing either. Suppressed batches allocate no snapshots or PVs;
/// changed batches replace the cache directly, reusing its allocation. Each
/// event owns one cache clone with the original elapsed time; only afterward
/// is the cached time rounded to the wire's millisecond precision.
///
/// An interrupted first batch can contain depth-zero fallback moves after
/// the searched ranks. Only searched ranks and terminal verdicts are sent
/// (JAN-UCI-007). The caller labels an unsearched best move in an `info string`.
///
/// # Arguments
///
/// * `sender` - coordinator channel receiving the events
/// * `search_id` - identifier echoed by every event
/// * `lines` - final ranked search results
/// * `last_infos` - previous wire-equivalent batch for this search only
pub(super) fn send_final_alpha_beta_infos(
    sender: &Sender<CoordinatorEvent>,
    search_id: u64,
    lines: &[SearchResult],
    last_infos: &mut Vec<SearchInfo>,
) {
    let lines = reported_final_lines(lines);
    if lines.is_empty() {
        return;
    }
    let only_time_moved = lines.len() == last_infos.len()
        && lines.iter().zip(last_infos.iter()).all(|(line, last)| {
            let SearchInfo {
                depth,
                selective_depth,
                score,
                nodes,
                elapsed: _,
                hashfull_per_mille,
                tb_hits,
                principal_variation,
                current_move,
            } = last;
            line.depth == *depth
                && line.selective_depth == *selective_depth
                && line.score == *score
                && line.nodes == *nodes
                && line.hashfull_per_mille == *hashfull_per_mille
                && line.tb_hits == *tb_hits
                && line.principal_variation == *principal_variation
                && current_move.is_none()
        });
    if only_time_moved {
        return;
    }
    last_infos.clear();
    last_infos.extend(lines.iter().map(search_info_from_result));
    for (index, info) in last_infos.iter_mut().enumerate() {
        let _ = sender.send(CoordinatorEvent::AlphaBetaInfo {
            search_id,
            multipv: index + 1,
            info: info.clone(),
        });
        info.elapsed = Duration::from_millis(duration_millis(info.elapsed));
    }
}

/// Returns the reportable prefix of a final batch, before any unsearched
/// fallback ranks used to fill the requested line count.
fn reported_final_lines(lines: &[SearchResult]) -> &[SearchResult] {
    let count = lines
        .iter()
        .position(is_unsearched_fallback)
        .unwrap_or(lines.len());
    &lines[..count]
}

/// Used for recognising a final result that no completed rank produced.
///
/// A search stopped before depth 1 finished, by `stop`, `quit`, the end of
/// input or an exhausted node budget, still answers with a legal move, because a
/// GUI reads `bestmove 0000` as a forfeit. That move was never searched: its
/// depth is zero and its score a placeholder. An interrupted rank can adopt
/// a partial root move only after a completed iteration. A position without
/// legal moves reports depth zero with no move and a mate or stalemate verdict.
///
/// # Arguments
///
/// * `result` - final search result to classify
///
/// # Returns
///
/// `true` when `result` carries a move without a completed depth.
pub(super) fn is_unsearched_fallback(result: &SearchResult) -> bool {
    result.depth == 0 && result.best_move.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Even a panicking first helper must leave the later helper collected
    /// before recovery can discard the pool.
    #[test]
    fn helper_panic_releases_and_collects_the_rest_of_the_pool() {
        let collected = Arc::new(AtomicBool::new(false));
        let helper_collected = Arc::clone(&collected);
        let mut workers =
            crate::workers::alpha_beta_workers(&JanusEvaluator::Classical, 3, 1, None);
        let threads = HelperThreads(vec![
            ParkedWorker::spawn("janus-test-panic", |_: HelperTask| {
                catch_unwind(|| panic!("injected helper panic"))
            })
            .unwrap(),
            ParkedWorker::spawn("janus-test-collect", move |task: HelperTask| {
                // The first helper's panic must not leave this worker's
                // unbounded search running after the leader returns.
                while !task.context.stop.load(Ordering::Relaxed) {
                    std::thread::yield_now();
                }
                helper_collected.store(true, Ordering::Relaxed);
                Ok((task.worker, Ok((0, 0))))
            })
            .unwrap(),
        ]);
        let root = Position::start();
        let stop = AtomicBool::new(false);
        let request = SearchRequest::new(&root, SearchLimits::depth(1), &stop);
        let result = catch_unwind(AssertUnwindSafe(|| {
            run_with_helpers(&mut workers, &threads, 3, &request, |_, _, _| Ok(()))
        }));
        assert!(result.is_err(), "the helper panic reaches the leader");
        assert!(
            collected.load(Ordering::Relaxed),
            "every helper has replied"
        );
        assert!(
            !stop.load(Ordering::Relaxed),
            "the UCI stop token is separate"
        );
    }
}
