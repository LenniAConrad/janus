//! Search jobs: starting one in the background and finishing it.
//!
//! `go` becomes a background job here. `start_search` resolves
//! the limits, lends the searchers to the parked leader and returns the
//! coordinator's job metadata. `finish_search`
//! restores them, reports the pool admission and writes the final
//! `info`/`bestmove` lines, and `finish_panicked_search` does the same for a
//! worker that panicked so every accepted `go` still gets its `bestmove`.
//! Both search modes (alpha-beta and MCTS) are driven from here.

#[cfg(any(feature = "bt4", feature = "cnn"))]
use super::backend::configure_mcts_root_history;
use super::backend::sanitize_uci_text;
#[cfg(feature = "bt4")]
use super::backend::{report_bt4_backend_change, report_bt4_prediction_failures};
#[cfg(feature = "mcts")]
use super::limits::mcts_limits;
use super::limits::{
    alpha_beta_limits, is_bounded_only_by_mate, is_unbounded_uci_search, ponder_state,
};
use super::lock::lock_unpoisoned;
use super::parallel::{
    active_worker_count, is_unsearched_fallback, search_alpha_beta_parallel,
    search_alpha_beta_parallel_multi, send_alpha_beta_infos, send_final_alpha_beta_infos,
    HelperThreads, ParallelSearchOutcome,
};
use super::protocol::GoOptions;
use super::report::write_bestmove;
use super::state::{ActiveSearch, CoordinatorEvent, EngineState, FinishedSearch, SearchMode};
use super::win_rate::ScoreScale;
use super::workers::{ParkedWorker, WorkerTask};
use super::JanusEvaluator;
#[cfg(feature = "mcts")]
use super::MCTS_INFO_INTERVAL_MS;
use janus_core::{Move, Position};
use janus_engine::{AlphaBeta, SearchClock, SearchRequest, SearchResult};
#[cfg(feature = "mcts")]
use janus_engine::{Mcts, MctsLimits, MctsResult};
use std::io::{self, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::SyncSender as Sender;
use std::sync::{Arc, Mutex};
#[cfg(feature = "mcts")]
use std::time::Duration;
use std::time::Instant;

/// Warms the idle search threads outside the next search's clock.
///
/// Readiness still acknowledges the barrier if the OS refuses a thread.
/// A later search retries admission and reports any refusal for that job.
pub(super) fn prepare_search_threads(state: &mut EngineState) {
    if admit_search_thread(state).is_ok() && state.search_mode == SearchMode::AlphaBeta {
        state.helper_threads.admit(state.alpha_beta.len());
    }
}

/// Starts the shared leader on first use, before taking any search state.
fn admit_search_thread(state: &mut EngineState) -> io::Result<()> {
    if state.search_thread.is_none() {
        state.search_thread = Some(ParkedWorker::spawn("janus-search", |task: WorkerTask| {
            task();
        })?);
    }
    Ok(())
}

/// Publishes a search job to the leader. A disconnected mailbox is discarded
/// so the next accepted command can start a replacement.
fn submit_search(state: &mut EngineState, task: WorkerTask) -> io::Result<()> {
    if state
        .search_thread
        .as_ref()
        .is_some_and(|thread| thread.submit(task).is_ok())
    {
        return Ok(());
    }
    state.search_thread = None;
    Err(io::Error::other("the search thread exited before dispatch"))
}

/// Used for moving the selected searcher into a background job and
/// returning its metadata.
///
/// Infinite jobs may continue searching indefinitely, but a naturally
/// completed proof is retained until `stop` so UCI never emits an early move.
/// Parsed command text is borrowed only during admission; the worker owns
/// resolved limits and validated moves, without retaining raw tokens.
/// Its repetition history retains only the root's reversible suffix: a pawn
/// move or capture prevents earlier positions from recurring. Short histories
/// supplied after a FEN are retained in full when the clock exceeds their length.
///
/// # Arguments
///
/// * `state` - engine state lending its searcher to the job
/// * `options` - parsed `go` fields
/// * `root_moves` - optional validated `searchmoves` restriction
/// * `sender` - coordinator channel receiving job events
/// * `search_id` - identifier echoed by every event of this job
///
/// # Returns
///
/// Coordinator-side metadata for the running search.
///
/// # Errors
///
/// Returns the operating-system spawn error after restoring the alpha-beta
/// worker pool or MCTS searcher to `state` exactly, or an error when an MCTS
/// job starts while the idle state does not own its searcher.
pub(super) fn start_search(
    state: &mut EngineState,
    options: &GoOptions,
    root_moves: Option<Vec<Move>>,
    sender: Sender<CoordinatorEvent>,
    search_id: u64,
) -> io::Result<ActiveSearch> {
    let mode = state.search_mode;
    let defer_until_stop = is_unbounded_uci_search(options) || options.ponder;
    let root = state.position.clone();
    let ponder = options.ponder.then(|| {
        ponder_state(
            options,
            &root,
            state.move_overhead_ms,
            state.clock_moves_to_go,
            mode,
        )
    });
    let live_clock = ponder
        .as_ref()
        .and_then(|ponder| ponder.deadline.as_ref())
        .map(|deadline| Arc::clone(&deadline.clock));
    let stop = Arc::new(AtomicBool::new(false));
    let history_start = state
        .previous_keys
        .len()
        .saturating_sub(usize::from(root.halfmove_clock()));
    let job = SearchJob {
        root: root.clone(),
        history: state.previous_keys[history_start..].to_vec(),
        stop: Arc::clone(&stop),
        sender,
        search_id,
    };

    #[cfg(feature = "mcts")]
    if mode == SearchMode::Mcts {
        #[cfg(any(feature = "bt4", feature = "cnn"))]
        configure_mcts_root_history(&state.active_evaluator, &state.position_history);
    }

    admit_search_thread(state)?;
    match mode {
        SearchMode::AlphaBeta => {
            submit_alpha_beta_job(state, options, job, root_moves, live_clock)?;
        }
        #[cfg(feature = "mcts")]
        SearchMode::Mcts => submit_mcts_job(state, options, job, root_moves, live_clock)?,
    }

    Ok(ActiveSearch {
        id: search_id,
        mode,
        root,
        stop,
        #[cfg(test)]
        test_handle: None,
        show_wdl: state.show_wdl,
        score_scale: ScoreScale::for_evaluator(state.active_evaluator.kind()),
        #[cfg(feature = "mcts")]
        multi_pv: state.multi_pv,
        uci_chess960: state.uci_chess960,
        defer_until_stop,
        mate_only: is_bounded_only_by_mate(options),
        release_requested: false,
        ponder,
        completion: None,
    })
}

/// Inputs both search modes hand to the parked leader.
///
/// Owned copies, because the worker outlives the coordinator's borrow of the
/// engine state. What differs per mode (the `searchmoves` restriction and the
/// ponder clock) travels beside it.
struct SearchJob {
    /// Used for naming the root position the search starts from.
    root: Position,
    /// Used for carrying the dense oldest-to-newest reversible suffix preceding, and
    /// excluding, the root. The coordinator retains the complete game history in its state.
    history: Vec<u64>,
    /// Used for sharing a cancellation token with the coordinator's [`ActiveSearch`].
    stop: Arc<AtomicBool>,
    /// Used for delivering every event of this job to the coordinator channel.
    sender: Sender<CoordinatorEvent>,
    /// Used for the identifier echoed by every event of this job.
    search_id: u64,
}

/// Used for running one search job's body on its worker thread and reporting
/// how it ended.
///
/// Takes the pool out of `resources` (a pool the coordinator already reclaimed
/// is reported as a failed search), runs both `search` and result construction
/// under `catch_unwind`, and sends [`CoordinatorEvent::SearchFinished`] with the
/// pool handed back, or [`CoordinatorEvent::SearchPanicked`] if either step
/// unwinds. The pool is lost on a panic: the coordinator rebuilds it.
///
/// # Arguments
///
/// * `resources` - pool lent to the job, shared with the spawner so it can be
///   reclaimed when the worker never starts
/// * `sender` - coordinator channel receiving the one terminal event
/// * `search_id` - identifier echoed by that event
/// * `mode` - search mode named by a failure event
/// * `search` - the search itself, borrowing the pool and returning its outcome
/// * `finish` - builds the terminal result from the pool and the outcome
pub(super) fn run_search_job<R, O>(
    resources: &Mutex<Option<R>>,
    sender: &Sender<CoordinatorEvent>,
    search_id: u64,
    mode: SearchMode,
    search: impl FnOnce(&mut R) -> O,
    finish: impl FnOnce(R, O) -> FinishedSearch,
) {
    let Some(mut pool) = lock_unpoisoned(resources).take() else {
        // The spawner never runs a task whose pool was reclaimed; report the
        // impossible case as a failed search.
        let _ = sender.send(CoordinatorEvent::SearchPanicked { search_id, mode });
        return;
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let outcome = search(&mut pool);
        finish(pool, outcome)
    }));
    let event = match outcome {
        Ok(search) => CoordinatorEvent::SearchFinished {
            search_id,
            search,
            finished_at: Instant::now(),
        },
        Err(_) => CoordinatorEvent::SearchPanicked { search_id, mode },
    };
    let _ = sender.send(event);
}

/// Lends the alpha-beta searchers and helper threads to the leader.
///
/// # Arguments
///
/// * `state` - engine state lending its worker pool and `MultiPV` setting
/// * `options` - parsed `go` fields
/// * `job` - inputs shared by both search modes
/// * `root_moves` - optional validated `searchmoves` restriction
/// * `live_clock` - shared clock awaiting `ponderhit` activation, if any
///
/// # Errors
///
/// Returns a dispatch error after restoring the worker pool to `state` exactly.
fn submit_alpha_beta_job(
    state: &mut EngineState,
    options: &GoOptions,
    job: SearchJob,
    root_moves: Option<Vec<Move>>,
    live_clock: Option<Arc<SearchClock>>,
) -> io::Result<()> {
    let mut limits = alpha_beta_limits(
        options,
        &job.root,
        state.move_overhead_ms,
        state.clock_moves_to_go,
    );
    if let Some(clock) = live_clock {
        limits = limits.with_live_clock(clock);
    }
    if let Some(received) = options.received_at {
        limits = limits.with_origin(received);
    }
    let multi_pv = if job.root.has_legal_move() {
        state.multi_pv
    } else {
        1
    };
    let resources = Arc::new(Mutex::new(Some((
        std::mem::take(&mut state.alpha_beta),
        std::mem::take(&mut state.helper_threads),
    ))));
    let worker_resources = Arc::clone(&resources);
    let task = Box::new(move || {
        run_search_job(
            &worker_resources,
            &job.sender,
            job.search_id,
            SearchMode::AlphaBeta,
            |(workers, helpers)| {
                // A GUI may skip readiness. Admit any missing helpers here
                // so the coordinator can process stop and quit during setup.
                let count = active_worker_count(workers.len(), &limits);
                let refusal = helpers.admit(count);
                let request = SearchRequest {
                    history: &job.history,
                    root_moves: root_moves.as_deref(),
                    multi_pv,
                    ..SearchRequest::new(&job.root, limits, &job.stop)
                };
                (
                    run_alpha_beta_job(workers, helpers, &job, &request),
                    refusal,
                )
            },
            |(workers, helpers), (outcome, helper_spawn_failure)| FinishedSearch::AlphaBeta {
                workers,
                helpers,
                result: outcome.result,
                helper_spawn_failure,
                helper_workspace_refusals: outcome.helper_workspace_refusals,
            },
        );
    });
    submit_search(state, task).map_err(|error| {
        if let Some((workers, helpers)) = lock_unpoisoned(&resources).take() {
            state.alpha_beta = workers;
            state.helper_threads = helpers;
        }
        error
    })
}

/// Used for running the alpha-beta pool on a job's inputs and streaming its
/// `info` lines to the coordinator.
///
/// One principal variation goes through the single-line search and is wrapped
/// as a one-element batch, so both paths report through the same sink.
///
/// # Arguments
///
/// * `workers` - worker pool borrowed from the engine state
/// * `helpers` - admitted helper threads
/// * `job` - event channel and identifier of the search
/// * `request` - root, limits, history and root restrictions
///
/// # Returns
///
/// The ranked lines with the pool's admission metadata.
fn run_alpha_beta_job(
    workers: &mut Vec<AlphaBeta<JanusEvaluator>>,
    helpers: &HelperThreads,
    job: &SearchJob,
    request: &SearchRequest<'_>,
) -> ParallelSearchOutcome<Vec<SearchResult>> {
    let mut last_infos = Vec::new();
    let outcome = if request.multi_pv == 1 {
        let outcome = search_alpha_beta_parallel(workers, helpers, request, |info| {
            send_alpha_beta_infos(
                &job.sender,
                job.search_id,
                std::slice::from_ref(info),
                &mut last_infos,
            );
        });
        ParallelSearchOutcome {
            result: outcome.result.map(|result| vec![result]),
            helper_workspace_refusals: outcome.helper_workspace_refusals,
        }
    } else {
        search_alpha_beta_parallel_multi(workers, helpers, request, |infos| {
            send_alpha_beta_infos(&job.sender, job.search_id, infos, &mut last_infos);
        })
    };
    if let Ok(lines) = &outcome.result {
        send_final_alpha_beta_infos(&job.sender, job.search_id, lines, &mut last_infos);
    }
    outcome
}

/// Lends the MCTS searcher to the parked leader.
///
/// Limits are resolved while the command is borrowed, as for alpha-beta.
/// The worker retains no raw command strings; its progress policy and owned
/// limits preserve finite, infinite and ponder behavior.
///
/// # Arguments
///
/// * `state` - engine state lending its searcher and clock settings
/// * `options` - parsed `go` fields
/// * `job` - inputs shared by both search modes
/// * `root_moves` - optional validated `searchmoves` restriction
/// * `live_clock` - shared clock awaiting `ponderhit` activation, if any
///
/// # Errors
///
/// Returns an error when the idle state does not own its searcher, or the
/// dispatch error after restoring the searcher to `state`
/// exactly.
#[cfg(feature = "mcts")]
fn submit_mcts_job(
    state: &mut EngineState,
    options: &GoOptions,
    job: SearchJob,
    root_moves: Option<Vec<Move>>,
    live_clock: Option<Arc<SearchClock>>,
) -> io::Result<()> {
    let mut limits = mcts_limits(options, &job.root, state.move_overhead_ms)
        .with_tree_node_limit(state.mcts_tree_nodes);
    if let Some(root_moves) = root_moves {
        limits = limits.with_root_moves(root_moves);
    }
    if let Some(clock) = live_clock {
        limits = limits.with_live_clock(clock);
    }
    let report_progress = is_unbounded_uci_search(options) || options.ponder;
    let searcher = state
        .mcts
        .take()
        .ok_or_else(|| io::Error::other("the idle UCI state lost its MCTS searcher"))?;
    let resources = Arc::new(Mutex::new(Some(searcher)));
    let worker_resources = Arc::clone(&resources);
    let task = Box::new(move || {
        run_search_job(
            &worker_resources,
            &job.sender,
            job.search_id,
            SearchMode::Mcts,
            |searcher| run_mcts_job(searcher, &job, limits, report_progress),
            |searcher, (result, elapsed)| FinishedSearch::Mcts {
                searcher,
                result,
                elapsed,
            },
        );
    });
    submit_search(state, task).map_err(|error| {
        state.mcts = lock_unpoisoned(&resources).take();
        error
    })
}

/// Used for running MCTS with resolved limits and periodic reports, returning
/// the owned final snapshot and its elapsed time.
///
/// Unbounded and ponder jobs report progress roughly every
/// [`MCTS_INFO_INTERVAL_MS`] milliseconds. The coordinator reports the final
/// snapshot from the completion event before releasing or deferring bestmove,
/// so the worker does not clone its final tree summary.
///
/// # Arguments
///
/// * `searcher` - MCTS searcher borrowed from the engine state
/// * `job` - root, history, stop flag and event channel of the search
/// * `limits` - admitted budgets, root restriction and optional live clock
/// * `report_progress` - whether an infinite or ponder job needs periodic snapshots
///
/// # Returns
///
/// Final complete search snapshot and elapsed search time, excluding
/// coordinator-channel delivery and any deferred bestmove wait.
#[cfg(feature = "mcts")]
fn run_mcts_job(
    searcher: &mut Mcts<JanusEvaluator>,
    job: &SearchJob,
    limits: MctsLimits,
    report_progress: bool,
) -> (MctsResult, Duration) {
    let started = Instant::now();
    let send_snapshot = |result: &MctsResult| {
        let _ = job.sender.send(CoordinatorEvent::MctsInfo {
            search_id: job.search_id,
            result: result.clone(),
            elapsed: started.elapsed(),
        });
    };
    let result = if report_progress {
        searcher.search_with_progress(
            &job.root,
            &job.history,
            limits,
            &job.stop,
            Duration::from_millis(MCTS_INFO_INTERVAL_MS),
            send_snapshot,
        )
    } else {
        searcher.search_with_history_limits_and_stop(&job.root, &job.history, limits, &job.stop)
    };
    (result, started.elapsed())
}

/// Used for reclaiming a completed job, restoring its searcher, and
/// emitting one best move.
///
/// Alpha-beta failures produce a diagnostic and a null move; MCTS
/// completion additionally reports any runtime BT4 backend change.
/// External helper-spawn errors remain within a single diagnostic record.
///
/// # Arguments
///
/// * `state` - engine state receiving the returned searcher
/// * `active` - metadata of the finished job
/// * `search` - algorithm-specific result and searcher
/// * `output` - sink receiving `bestmove` and diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn finish_search<W: Write>(
    state: &mut EngineState,
    mut active: ActiveSearch,
    search: FinishedSearch,
    output: &mut W,
) -> io::Result<()> {
    wait_for_search(state, &mut active);
    match search {
        FinishedSearch::AlphaBeta {
            workers,
            helpers,
            result,
            helper_spawn_failure,
            helper_workspace_refusals,
        } => {
            debug_assert_eq!(active.mode, SearchMode::AlphaBeta);
            state.alpha_beta = workers;
            state.helper_threads = helpers;
            if let Some(tables) = &state.syzygy {
                for warning in tables.take_load_warnings() {
                    writeln!(output, "info string Syzygy {}", sanitize_uci_text(&warning))?;
                }
            }
            if let Some(failure) = helper_spawn_failure {
                let error = failure.error.to_string();
                writeln!(
                    output,
                    "info string helper {} could not start ({}); continuing with {} helpers",
                    failure.helper_index + 1,
                    sanitize_uci_text(&error),
                    failure.admitted_helpers
                )?;
            }
            if helper_workspace_refusals > 0 {
                writeln!(
                    output,
                    "info string {helper_workspace_refusals} alpha-beta helpers could not admit search workspace; continuing with the authoritative main result"
                )?;
            }
            match result {
                Ok(lines) => {
                    if let Some(result) = lines.first() {
                        if is_unsearched_fallback(result) {
                            writeln!(
                                output,
                                "info string search stopped before depth 1 completed; the move is unsearched"
                            )?;
                        }
                        write_bestmove(
                            output,
                            result.best_move,
                            &result.principal_variation,
                            &active.root,
                            active.uci_chess960,
                        )?;
                    } else {
                        writeln!(output, "bestmove 0000")?;
                    }
                }
                Err(error) => {
                    writeln!(output, "info string search failed: {error}")?;
                    writeln!(output, "bestmove 0000")?;
                }
            }
        }
        #[cfg(feature = "mcts")]
        FinishedSearch::Mcts {
            searcher, result, ..
        } => {
            debug_assert_eq!(active.mode, SearchMode::Mcts);
            state.mcts = Some(searcher);
            #[cfg(feature = "bt4")]
            report_bt4_backend_change(state, output)?;
            #[cfg(feature = "bt4")]
            report_bt4_prediction_failures(&state.active_evaluator, output)?;
            if result.simulations == 0 && result.best_move.is_some() && result.outcome.is_none() {
                writeln!(output, "info string MCTS stopped before a simulation completed; the move is unsearched")?;
            }
            if result.tree_capacity_exhausted {
                writeln!(
                    output,
                    "info string MCTS tree capacity limited growth ({} edges stored, edge ceiling {})",
                    result.tree_edges, result.tree_edge_limit
                )?;
            }
            write_bestmove(
                output,
                result.best_move,
                &result.principal_variation,
                &active.root,
                active.uci_chess960,
            )?;
        }
    }
    Ok(())
}

/// Used for rebuilding algorithm state after a caught panic and emitting a
/// null best move.
///
/// # Arguments
///
/// * `state` - engine state whose searcher is rebuilt
/// * `active` - metadata of the panicked job
/// * `mode` - algorithm whose state must be rebuilt
/// * `output` - sink receiving the diagnostic and `bestmove 0000`
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn finish_panicked_search<W: Write>(
    state: &mut EngineState,
    mut active: ActiveSearch,
    mode: SearchMode,
    output: &mut W,
) -> io::Result<()> {
    wait_for_search(state, &mut active);
    debug_assert_eq!(active.mode, mode);
    match mode {
        SearchMode::AlphaBeta => state.rebuild_alpha_beta(output)?,
        #[cfg(feature = "mcts")]
        SearchMode::Mcts => state.rebuild_mcts(),
    }
    writeln!(output, "info string search worker panicked")?;
    writeln!(output, "bestmove 0000")
}

/// Takes the acknowledgement sent after the terminal UCI event, before
/// another job can use the mailbox.
fn wait_for_search(state: &EngineState, active: &mut ActiveSearch) {
    #[cfg(test)]
    if let Some(handle) = active.test_handle.take() {
        let _ = handle.join();
        return;
    }
    #[cfg(not(test))]
    let _ = active;
    if let Some(thread) = &state.search_thread {
        let _ = thread.wait();
    }
}
