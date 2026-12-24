//! The coordinator loop.
//!
//! One thread owns the [`EngineState`], the single background job and the
//! queue of commands waiting behind it. The input reader and every job send
//! [`CoordinatorEvent`]s over one bounded channel, and `Coordinator` handles
//! them strictly in arrival order, writing every response to one sink and
//! flushing it after each event.
//!
//! Finite jobs complete before queued commands run. Clean EOF drains the queue,
//! releasing searches that still need a controller. Explicit `quit` discards the
//! queue and stops any active job. Both paths write its result before exiting.
//! Reader credits bound deferred storage without delaying job events. A fatal
//! read or output failure cancels and joins the active job before returning the
//! original error. Disconnecting the receiver before the join releases workers
//! blocked sending into the bounded event channel.

use super::backend::sanitize_uci_text;
use super::commands::handle_idle_command;
use super::input::{deferred_bytes, read_commands, InputDiagnostics, ReaderCredits};
use super::pending::{Pending, MAX_PENDING_BYTES};
use super::perft::{finish_panicked_perft, finish_perft, FinishedPerft};
use super::protocol::Command;
#[cfg(feature = "mcts")]
use super::report::write_mcts_info;
use super::report::{write_progress_info, write_search_info};
use super::search::{finish_panicked_search, finish_search};
use super::state::{
    ActiveJob, ActiveSearch, CoordinatorEvent, EngineState, FinishedSearch, SearchMode,
};
use super::workers::spawn_named_worker;
#[cfg(test)]
use super::workers::{with_worker_spawner, WorkerSpawner};
use super::COORDINATOR_QUEUE_CAPACITY;
use janus_core::PerftError;
#[cfg(feature = "mcts")]
use janus_engine::MctsResult;
use janus_engine::SearchInfo;
use std::io::{self, BufRead, Write};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::{Duration, Instant};

/// Used for what handling one event leaves to the loop that read it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Flow {
    /// Used when the loop flushes its output and reads the next event.
    Continue,
    /// Used when `quit` or end of input has no job left to wait for: the loop
    /// flushes the final output and exits.
    Exit,
}

/// Used for everything one coordinator loop mutates, so each event kind is a
/// method on it rather than an arm sharing a dozen locals.
struct Coordinator<W: Write> {
    /// Used for the options, position, tables and worker pools every job
    /// borrows from while it runs and gives back when it finishes.
    state: EngineState,
    /// The one background search, perft or benchmark, if any.
    active: Option<ActiveJob>,
    /// Used for commands that arrived behind the active job, oldest first and
    /// bounded by [`MAX_PENDING_BYTES`].
    pending: Pending,
    /// Used for the identifier of the next job; strictly increasing, so a late
    /// event from a finished job never matches the one that replaced it.
    next_search_id: u64,
    /// Last natural finite completion. A stamped line can still be waiting
    /// for channel space or byte credit when the coordinator receives that completion.
    clock_floor: Option<Instant>,
    /// Input has ended. Drain admitted finite jobs and exit once the queue is empty.
    input_closed: bool,
    /// Used for the channel handed to every job the coordinator starts.
    sender: SyncSender<CoordinatorEvent>,
    /// Used for the sink receiving every response line.
    output: W,
    /// Returns credit only when bytes are free. The total in outstanding
    /// refunds cannot exceed the reader's initial budget.
    return_credit: Option<mpsc::Sender<usize>>,
}

/// Exercises normal EOF handling with a deterministic input-thread spawn refusal.
#[cfg(test)]
pub(super) fn run_with_input_spawner<R, W>(
    input: R,
    output: W,
    input_spawner: WorkerSpawner,
) -> io::Result<()>
where
    R: BufRead + Send + 'static,
    W: Write,
{
    with_worker_spawner(input_spawner, || run_coordinator(input, output))
}

/// Reports an unwinding reader while the coordinator still owns a sender.
struct ReportReaderPanic<'a>(&'a SyncSender<CoordinatorEvent>);

impl Drop for ReportReaderPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let error = io::Error::other("input reader ended unexpectedly");
            let _ = self.0.send(CoordinatorEvent::InputClosed(Some(error)));
        }
    }
}

/// Runs a UCI session, draining finite work on clean end of input.
///
/// `output` is flushed after every event, the one that ends the session
/// included, so the caller never holds unflushed answers.
///
/// # Arguments
///
/// * `input` - buffered command source handed to the reader thread
/// * `output` - sink receiving every UCI response line
///
/// # Returns
///
/// `Ok(())` after `quit`, or after clean end of input once queued commands have finished.
///
/// # Errors
///
/// Returns an [`io::Error`] for input-thread refusal, output failures, a
/// pending-queue overflow, a closed coordinator channel, or a fatal input read
/// error, including an unwinding input reader.
pub(super) fn run_coordinator<R, W>(input: R, output: W) -> io::Result<()>
where
    R: BufRead + Send + 'static,
    W: Write,
{
    run_with_default_eval_file(input, output, super::options::DEFAULT_EVAL_FILE)
}

/// Start with a specific model so protocol fixtures can also request an
/// unconfigured session when the executable has a built-in default.
pub(super) fn run_with_default_eval_file<R, W>(
    input: R,
    output: W,
    default_eval_file: &str,
) -> io::Result<()>
where
    R: BufRead + Send + 'static,
    W: Write,
{
    let (sender, receiver) = coordinator_channel();
    let input_sender = sender.clone();
    let (refunds, returned) = mpsc::channel();
    let _input_handle = spawn_named_worker("janus-uci-input", move || {
        let _report_panic = ReportReaderPanic(&input_sender);
        read_commands(
            input,
            &input_sender,
            Some(ReaderCredits::new(MAX_PENDING_BYTES, returned)),
        );
    })?;

    let mut coordinator = Coordinator::new(sender, output);
    if !default_eval_file.is_empty() {
        coordinator.state.pending_default_eval_file = Some(default_eval_file.to_owned());
    }
    coordinator.return_credit = Some(refunds);
    coordinator.run(receiver)
}

/// Used for constructing the one bounded event channel shared by input and
/// background jobs.
///
/// # Returns
///
/// Synchronous sender and matching receiver with exactly
/// [`COORDINATOR_QUEUE_CAPACITY`] waiting slots.
pub(super) fn coordinator_channel() -> (SyncSender<CoordinatorEvent>, Receiver<CoordinatorEvent>) {
    mpsc::sync_channel(COORDINATOR_QUEUE_CAPACITY)
}

/// Used for releasing an already completed result after an authorizing command.
///
/// Stop, shutdown, and a bounded ponderhit authorize release. An unbounded
/// ponderhit leaves the completion retained. The job stays in its slot until
/// release is authorized and its completion is available; both are then
/// consumed together by [`finish_search`].
///
/// # Arguments
///
/// * `active` - slot owning the single background job
/// * `state` - engine state receiving the reclaimed searcher
/// * `output` - sink receiving final info and `bestmove` lines
///
/// # Returns
///
/// `true` when an active search was consumed and finalized.
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn release_deferred_completion<W: Write>(
    active: &mut Option<ActiveJob>,
    state: &mut EngineState,
    output: &mut W,
) -> io::Result<bool> {
    let Some((search_id, completion)) = active
        .as_mut()
        .and_then(ActiveJob::search_mut)
        .filter(|search| search.release_requested)
        .and_then(|search| Some((search.id, search.completion.take()?)))
    else {
        return Ok(false);
    };
    let Some(active_search) = ActiveJob::take_search(active, search_id) else {
        return Ok(false);
    };
    finish_search(state, &active_search, completion, output)?;
    Ok(true)
}

/// Used for applying the first `ponderhit` to an active ponder search in
/// place.
///
/// The returned tuple reports whether the command matched and whether the
/// shared clock unexpectedly rejected its one-shot publication. A failed
/// publication cancels the job so a clock-only ponder cannot run forever.
///
/// # Arguments
///
/// * `search` - active search possibly holding a ponder transition
/// * `received_at` - when the `ponderhit` line was read; the clock's budgets
///   run from this instant
///
/// # Returns
///
/// `(recognized, activation_failed)` pair as described above.
pub(super) fn transition_ponderhit(
    search: &mut ActiveSearch,
    received_at: Instant,
) -> (bool, bool) {
    let Some(ponder) = search.ponder.take() else {
        return (false, false);
    };
    let activation_failed = ponder.deadline.is_some_and(|deadline| {
        !deadline
            .clock
            .activate_from(received_at, deadline.soft_time, deadline.hard_time)
    });
    if ponder.bounded_after_hit || activation_failed {
        search.release_requested = true;
    }
    if activation_failed {
        search.stop.store(true, Ordering::Relaxed);
    }
    (true, activation_failed)
}

/// Used for finding the active search an alpha-beta or MCTS progress event
/// belongs to.
///
/// # Arguments
///
/// * `active` - the single background job, if any
/// * `search_id` - identifier the event carries
///
/// # Returns
///
/// The active search when the active job is a search with that identifier;
/// [`None`] for a stale event, a perft job or an idle engine.
fn running_search(active: Option<&ActiveJob>, search_id: u64) -> Option<&ActiveSearch> {
    active
        .filter(|job| job.id() == search_id)
        .and_then(ActiveJob::search_ref)
}

impl<W: Write> Coordinator<W> {
    /// Used for dispatching events, flushing the final answer and reclaiming
    /// the active job even when an event's output fails.
    ///
    /// Cancellation precedes channel disconnection; disconnection precedes
    /// joining, because a worker may be blocked sending its final event.
    ///
    /// # Arguments
    ///
    /// * `receiver` - bounded event queue shared by the input and job workers
    ///
    /// # Errors
    ///
    /// Returns the original input, output, queue-capacity or channel error.
    fn run(mut self, receiver: Receiver<CoordinatorEvent>) -> io::Result<()> {
        let outcome = (|| {
            loop {
                let event = receiver.recv().map_err(|_| {
                    io::Error::new(io::ErrorKind::BrokenPipe, "UCI coordinator channel closed")
                })?;
                // The input reservation follows the command into the queue. A
                // completion may also free several older reservations at once.
                let charged = self.pending.bytes() + deferred_bytes(&event);
                let flow = self.handle(event)?;
                let released = charged - self.pending.bytes();
                if released != 0 {
                    if let Some(refunds) = &self.return_credit {
                        let _ = refunds.send(released);
                    }
                }
                // The exiting event can write the bestmove quit waited for;
                // propagate a final flush failure rather than discard it on drop.
                self.output.flush()?;
                if flow == Flow::Exit {
                    break;
                }
            }
            Ok(())
        })();
        if let Some(job) = self.active.as_mut() {
            job.request_stop();
        }
        drop(receiver);
        self.return_credit.take();
        if let Some(job) = self.active.take() {
            let handle = match job {
                ActiveJob::Search(_) => None,
                ActiveJob::Perft(perft) => Some(perft.handle),
                ActiveJob::Bench(bench) => Some(bench.handle),
            };
            if let Some(handle) = handle {
                let _ = handle.join();
            }
        }
        self.state.search_thread.take();
        outcome
    }

    /// Creates an idle coordinator; table admission waits for readiness or search
    /// so startup options can select the final configuration before allocation.
    ///
    /// # Arguments
    ///
    /// * `sender` - coordinator channel handed to every job started later
    /// * `output` - sink receiving every response line
    ///
    /// # Returns
    ///
    /// A coordinator with default engine state, no job and an empty queue.
    ///
    /// Table admission diagnostics are written by the readiness or search command.
    fn new(sender: SyncSender<CoordinatorEvent>, output: W) -> Self {
        let state = EngineState::new();
        Self {
            state,
            active: None,
            pending: Pending::default(),
            next_search_id: 1,
            clock_floor: None,
            input_closed: false,
            sender,
            output,
            return_credit: None,
        }
    }

    /// Used for handling one event: the whole behaviour of the loop.
    ///
    /// # Arguments
    ///
    /// * `event` - next event from the input reader or a background job
    ///
    /// # Returns
    ///
    /// Whether the loop continues.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] on output failure or an internal capacity violation.
    /// Production reader admission prevents that capacity violation.
    fn handle(&mut self, event: CoordinatorEvent) -> io::Result<Flow> {
        match event {
            CoordinatorEvent::Command(command) => {
                return self.handle_command(command, InputDiagnostics::default(), None);
            }
            CoordinatorEvent::DecoratedCommand {
                command,
                diagnostics,
                received_at,
            } => return self.handle_command(command, diagnostics, Some(received_at)),
            CoordinatorEvent::InputDiagnostics(diagnostics) => {
                diagnostics.write_to(&mut self.output)?;
            }
            CoordinatorEvent::PonderHit { received_at } => self.ponder_hit(received_at)?,
            CoordinatorEvent::ParseError(message) => {
                let message = sanitize_uci_text(&message);
                writeln!(self.output, "info string invalid command: {message}")?;
            }
            CoordinatorEvent::InputClosed(Some(error)) => return Err(error),
            CoordinatorEvent::InputClosed(None) => return self.drain_input(),
            CoordinatorEvent::AlphaBetaInfo {
                search_id,
                multipv,
                info,
            } => self.alpha_beta_info(search_id, multipv, &info)?,
            CoordinatorEvent::AlphaBetaProgress { search_id, info } => {
                self.alpha_beta_progress(search_id, &info)?;
            }
            #[cfg(feature = "mcts")]
            CoordinatorEvent::MctsInfo {
                search_id,
                result,
                elapsed,
            } => self.mcts_info(search_id, &result, elapsed)?,
            CoordinatorEvent::SearchFinished {
                search_id,
                search,
                finished_at,
            } => {
                return self.search_finished(search_id, search, finished_at);
            }
            CoordinatorEvent::SearchPanicked { search_id, mode } => {
                return self.search_panicked(search_id, mode);
            }
            CoordinatorEvent::PerftFinished {
                job_id,
                result,
                elapsed,
                finished_at,
            } => return self.perft_finished(job_id, result, elapsed, finished_at),
            CoordinatorEvent::PerftPanicked { job_id } => return self.perft_panicked(job_id),
            CoordinatorEvent::BenchFinished {
                job_id,
                result,
                finished_at,
            } => {
                return self.bench_finished(job_id, result, finished_at);
            }
        }
        Ok(Flow::Continue)
    }

    /// Handles immediate commands and forwards ordered commands and notices
    /// through admission. The read instant matters only for a `ponderhit`.
    fn handle_command(
        &mut self,
        command: Command,
        diagnostics: InputDiagnostics,
        received_at: Option<Instant>,
    ) -> io::Result<Flow> {
        let immediate = match command {
            Command::Quit | Command::Stop | Command::IsReady | Command::PonderHit => true,
            // These commands keep their immediate infinite/ponder behavior.
            Command::Uci | Command::Debug(_) | Command::Unknown(_) => !self
                .active
                .as_ref()
                .is_some_and(ActiveJob::finishes_by_itself),
            _ => false,
        };
        if !immediate {
            self.queue_or_run(command, diagnostics)?;
            return Ok(Flow::Continue);
        }

        diagnostics.write_to(&mut self.output)?;
        match command {
            Command::Quit => return self.shut_down(),
            Command::Stop => self.stop()?,
            Command::IsReady => self.is_ready()?,
            Command::PonderHit => self.ponder_hit(received_at.unwrap_or_else(Instant::now))?,
            command => {
                handle_idle_command(
                    command,
                    &mut self.state,
                    &self.sender,
                    &mut self.next_search_id,
                    &mut self.output,
                )?;
            }
        }
        Ok(Flow::Continue)
    }

    /// Used for applying one command while idle, retaining ownership of any
    /// admitted job before a queued ponder transition can fail to write. A
    /// queued ponder activates its live clock only if a hit preceded admission.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when command output or the transition diagnostic
    /// cannot be written. Any started job remains in `self.active` for teardown.
    fn admit_command(
        &mut self,
        mut command: Command,
        diagnostics: InputDiagnostics,
    ) -> io::Result<()> {
        diagnostics.write_to(&mut self.output)?;
        let ponder_hit_at = if let Command::Go(options) = &mut command {
            options.received_at = options.received_at.max(self.clock_floor);
            if let (Some(hit), Some(floor)) = (&mut options.ponder_hit_at, self.clock_floor) {
                *hit = (*hit).max(floor);
            }
            options.ponder_hit_at
        } else {
            None
        };
        self.active = handle_idle_command(
            command,
            &mut self.state,
            &self.sender,
            &mut self.next_search_id,
            &mut self.output,
        )?;
        if let Some((search, instant)) = self
            .active
            .as_mut()
            .and_then(ActiveJob::search_mut)
            .zip(ponder_hit_at)
        {
            if transition_ponderhit(search, instant).1 {
                writeln!(
                    self.output,
                    "info string ponderhit clock activation failed; search stopped safely"
                )?;
            }
        }
        Ok(())
    }

    /// Used for applying queued commands in arrival order until a job starts or
    /// the queue empties, using the same admission path as an immediately
    /// handled command.
    ///
    /// A naturally completed finite job supplies a clock floor for the next
    /// queued search. Time spent dispatching commands after completion still counts.
    /// A queued ponder’s first hit uses the same floor. Readiness barriers directly
    /// after the new job answer without cancelling it: every preceding command
    /// has already been applied. Remaining commands wait for finite jobs;
    /// infinite and ponder jobs retain command-triggered cancellation.
    /// The active slot retains that job
    /// throughout readiness writes so a failed write still reaches cancellation
    /// and joining in [`Self::run`].
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn start_pending(&mut self) -> io::Result<()> {
        // The next command can rebuild the pool or load a network. Deliver
        // the completed job's reply before charging the client for that work.
        // With no queue, the event loop already flushes before waiting.
        if !self.pending.is_empty() {
            self.output.flush()?;
        }
        while self.active.is_none() {
            let Some((command, diagnostics)) = self.pending.pop_decorated() else {
                break;
            };
            self.admit_command(command, diagnostics)?;
        }
        if let Some(job) = self.active.as_mut() {
            while self.pending.front_is_ready() {
                let _ = self.pending.pop_decorated();
                writeln!(self.output, "readyok")?;
            }
            if (!self.pending.is_empty() && !job.finishes_by_itself())
                || (self.input_closed && job.needs_stop_at_eof())
            {
                job.request_stop();
            }
        }
        Ok(())
    }

    /// Used for releasing a completed search that was held back for an
    /// authorizing command and, when one was released, starting the commands
    /// that waited behind it.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn release_and_start_pending(&mut self) -> io::Result<()> {
        if release_deferred_completion(&mut self.active, &mut self.state, &mut self.output)? {
            self.start_pending()?;
        }
        Ok(())
    }

    /// Resumes the queue after a job and exits once closed input has fully drained.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn job_finished(&mut self, clock_floor: Option<Instant>) -> io::Result<Flow> {
        self.clock_floor = self.clock_floor.max(clock_floor);
        self.start_pending()?;
        Ok(self.flow_after_work())
    }

    /// The queue is empty whenever dispatch leaves the coordinator idle.
    fn flow_after_work(&self) -> Flow {
        if self.input_closed && self.active.is_none() {
            Flow::Exit
        } else {
            Flow::Continue
        }
    }

    /// A closed reader can no longer release an unbounded search. Release even a
    /// result already held for stop, then apply queued commands in their usual order.
    fn drain_input(&mut self) -> io::Result<Flow> {
        self.input_closed = true;
        if let Some(job) = self.active.as_mut() {
            if job.needs_stop_at_eof() {
                job.request_stop();
                self.release_and_start_pending()?;
            }
        }
        Ok(self.flow_after_work())
    }

    /// Drops the queue on explicit `quit` and cancels any active job.
    ///
    /// # Returns
    ///
    /// [`Flow::Exit`] when no job was active or its held-back result was just
    /// released; [`Flow::Continue`] while the job still has to answer.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn shut_down(&mut self) -> io::Result<Flow> {
        self.input_closed = true;
        self.pending = Pending::default();
        let Some(job) = &mut self.active else {
            return Ok(Flow::Exit);
        };
        job.request_stop();
        if release_deferred_completion(&mut self.active, &mut self.state, &mut self.output)? {
            return Ok(Flow::Exit);
        }
        Ok(Flow::Continue)
    }

    /// Stops the active job immediately. Retains one stop behind queued searches
    /// that would otherwise wait for a controller to release their bestmove.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] on output failure or an internal capacity violation.
    /// Production reader admission prevents that capacity violation.
    fn stop(&mut self) -> io::Result<()> {
        if let Some(job) = &mut self.active {
            self.pending.mark_stop();
            job.request_stop();
        }
        self.release_and_start_pending()
    }

    /// Used for acknowledging `isready` after preceding state changes have been
    /// applied.
    ///
    /// Idle, the shared handler attempts to prepare every worker's persistent
    /// search memory before `readyok` (JAN-UCI-017). An active job owns its
    /// workers: with nothing queued, readiness answers immediately without
    /// waiting for that job's memory admission or completion. With pending
    /// commands, infinite/ponder readiness queues behind them and requests stop.
    /// Finite jobs answer immediately even with deferred changes. Readiness
    /// does not certify successful allocation or configuration.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] on output failure or an internal capacity violation.
    /// Production reader admission prevents that capacity violation.
    fn is_ready(&mut self) -> io::Result<()> {
        if self
            .active
            .as_ref()
            .is_some_and(|job| self.pending.is_empty() || job.finishes_by_itself())
        {
            writeln!(self.output, "readyok")
        } else if let Some(job) = &mut self.active {
            self.pending.mark_ready()?;
            job.request_stop();
            self.release_and_start_pending()
        } else {
            self.admit_command(Command::IsReady, InputDiagnostics::default())
        }
    }

    /// Used for applying `ponderhit` to the latest queued job, or to the active
    /// search when no job is queued. A queued ponder retains its first hit's
    /// instant until admission; a later non-ponder job, including a refused
    /// `go` awaiting its `bestmove 0000`, shields older ponder searches.
    ///
    /// # Arguments
    ///
    /// * `received_at` - when the reader saw the line; the clock runs from it
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn ponder_hit(&mut self, received_at: Instant) -> io::Result<()> {
        let received_at = self
            .clock_floor
            .map_or(received_at, |floor| received_at.max(floor));
        let queued_job = self.pending.commands_mut().rev().find(|command| {
            matches!(
                command,
                Command::Go(_)
                    | Command::Perft(_)
                    | Command::Bench
                    | Command::RefusedGo(_)
                    | Command::RefusedPerft(_)
            )
        });
        let (recognized, activation_failed) = match queued_job {
            Some(Command::Go(options)) if options.ponder && options.ponder_hit_at.is_none() => {
                options.ponder_hit_at = Some(received_at);
                (true, false)
            }
            Some(_) => (false, false),
            None => self
                .active
                .as_mut()
                .and_then(ActiveJob::search_mut)
                .map_or((false, false), |search| {
                    transition_ponderhit(search, received_at)
                }),
        };
        if activation_failed {
            writeln!(
                self.output,
                "info string ponderhit clock activation failed; search stopped safely"
            )?;
        }
        if self.state.debug {
            writeln!(
                self.output,
                "info string ponderhit {}",
                if recognized {
                    "acknowledged"
                } else {
                    "ignored"
                }
            )?;
        }
        if recognized {
            self.release_and_start_pending()?;
        }
        Ok(())
    }

    /// Used for every command that is neither answered at once nor a
    /// shutdown: run it now when the engine is idle, queue it behind the
    /// active job otherwise. Finite jobs finish first; unbounded and ponder
    /// searches request stop so their state can be reclaimed.
    ///
    /// # Arguments
    ///
    /// * `command` - parsed command, a `go` possibly carrying ignored tokens
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] on output failure or an internal capacity violation.
    /// Production reader admission prevents that capacity violation.
    fn queue_or_run(&mut self, command: Command, diagnostics: InputDiagnostics) -> io::Result<()> {
        if let Some(job) = &mut self.active {
            self.pending.push_decorated(command, diagnostics)?;
            if !job.finishes_by_itself() {
                job.request_stop();
            }
            self.release_and_start_pending()
        } else {
            self.admit_command(command, diagnostics)
        }
    }

    /// Used for one alpha-beta `info` line from the active search.
    ///
    /// # Arguments
    ///
    /// * `search_id` - job the line came from; a stale one is dropped
    /// * `multipv` - line number within a multi-PV search
    /// * `info` - the search's report
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn alpha_beta_info(
        &mut self,
        search_id: u64,
        multipv: usize,
        info: &SearchInfo,
    ) -> io::Result<()> {
        if let Some(search) = running_search(self.active.as_ref(), search_id) {
            write_search_info(
                &mut self.output,
                info,
                multipv,
                &search.root,
                search.uci_chess960,
                search.show_wdl,
                search.score_scale,
            )?;
        }
        Ok(())
    }

    /// Used for one progress line, the root move under search, from the
    /// active alpha-beta search while it has printed nothing for a while.
    ///
    /// # Arguments
    ///
    /// * `search_id` - job the report came from; a stale one is dropped
    /// * `info` - the work counters and the root move in progress
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn alpha_beta_progress(&mut self, search_id: u64, info: &SearchInfo) -> io::Result<()> {
        if let Some(search) = running_search(self.active.as_ref(), search_id) {
            write_progress_info(&mut self.output, info, &search.root, search.uci_chess960)?;
        }
        Ok(())
    }

    /// Used for one MCTS `info` line from the active search.
    ///
    /// # Arguments
    ///
    /// * `search_id` - job the line came from; a stale one is dropped
    /// * `result` - the tree's statistics at this report
    /// * `elapsed` - search time so far
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    #[cfg(feature = "mcts")]
    fn mcts_info(
        &mut self,
        search_id: u64,
        result: &MctsResult,
        elapsed: Duration,
    ) -> io::Result<()> {
        if let Some(search) = running_search(self.active.as_ref(), search_id) {
            write_mcts_info(
                &mut self.output,
                result,
                elapsed,
                &search.root,
                search.uci_chess960,
                search.show_wdl,
                search.multi_pv,
            )?;
        }
        Ok(())
    }

    /// Used for a search that ended normally: hold its answer back when the
    /// search is a ponder or infinite one still waiting for its authorizing
    /// command, otherwise finish it and move on.
    ///
    /// Reports the owned final MCTS snapshot before either transition, so
    /// naturally completed infinite and ponder jobs expose their final info
    /// immediately while retaining their searcher and bestmove until release.
    ///
    /// # Arguments
    ///
    /// * `search_id` - job that finished; a stale one is dropped
    /// * `search` - the finished search's result
    /// * `finished_at` - when the worker produced its terminal event
    ///
    /// # Returns
    ///
    /// [`Flow::Exit`] when `quit` was waiting on this job.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn search_finished(
        &mut self,
        search_id: u64,
        search: FinishedSearch,
        finished_at: Instant,
    ) -> io::Result<Flow> {
        let Some(active_search) = running_search(self.active.as_ref(), search_id) else {
            return Ok(Flow::Continue);
        };
        let defer = active_search.defer_until_stop && !active_search.release_requested;
        #[cfg(feature = "mcts")]
        if let FinishedSearch::Mcts {
            result, elapsed, ..
        } = &search
        {
            self.mcts_info(search_id, result, *elapsed)?;
        }
        if defer {
            if let Some(job) = self.active.as_mut().and_then(ActiveJob::search_mut) {
                job.completion = Some(search);
            }
            return Ok(Flow::Continue);
        }
        let Some(active_search) = ActiveJob::take_search(&mut self.active, search_id) else {
            return Ok(Flow::Continue);
        };
        let clock_floor = (!active_search.defer_until_stop && !active_search.release_requested)
            .then_some(finished_at);
        finish_search(&mut self.state, &active_search, search, &mut self.output)?;
        self.job_finished(clock_floor)
    }

    /// Used for a search worker that panicked: report it and move on.
    ///
    /// # Arguments
    ///
    /// * `search_id` - job that panicked; a stale one is dropped
    /// * `mode` - the search mode the worker was running
    ///
    /// # Returns
    ///
    /// [`Flow::Exit`] when `quit` was waiting on this job.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn search_panicked(&mut self, search_id: u64, mode: SearchMode) -> io::Result<Flow> {
        let Some(active_search) = ActiveJob::take_search(&mut self.active, search_id) else {
            return Ok(Flow::Continue);
        };
        finish_panicked_search(&mut self.state, &active_search, mode, &mut self.output)?;
        self.job_finished(None)
    }

    /// Reclaims the matching benchmark before printing its report or diagnostic.
    /// Stale events leave the active job intact. Interrupted reports never contain
    /// a fingerprint and queued state changes resume only after joining.
    ///
    /// # Arguments
    ///
    /// * `job_id` - identifier echoed by the completing worker
    /// * `result` - complete report or a cancellation, I/O or recovered-panic error
    /// * `finished_at` - clock floor for queued search after a natural completion
    ///
    /// # Errors
    ///
    /// Returns an output error while preserving the normal coordinator teardown.
    fn bench_finished(
        &mut self,
        job_id: u64,
        result: io::Result<Vec<u8>>,
        finished_at: Instant,
    ) -> io::Result<Flow> {
        let job = match self.active.take() {
            Some(ActiveJob::Bench(job)) if job.id == job_id => job,
            other => {
                self.active = other;
                return Ok(Flow::Continue);
            }
        };
        let clock_floor =
            (result.is_ok() && !job.stop.load(Ordering::Relaxed)).then_some(finished_at);
        let _ = job.handle.join();
        match result {
            Ok(report) => self.output.write_all(&report)?,
            Err(error) => writeln!(
                self.output,
                "info string {}",
                sanitize_uci_text(&error.to_string())
            )?,
        }
        self.job_finished(clock_floor)
    }

    /// Used for a perft worker that ended: print its totals and move on.
    ///
    /// # Arguments
    ///
    /// * `job_id` - job that finished; a stale one is dropped
    /// * `result` - the totals or the reason there are none
    /// * `elapsed` - perft time
    /// * `finished_at` - clock floor for queued search after a natural completion
    ///
    /// # Returns
    ///
    /// [`Flow::Exit`] when `quit` was waiting on this job.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn perft_finished(
        &mut self,
        job_id: u64,
        result: Result<FinishedPerft, PerftError>,
        elapsed: Duration,
        finished_at: Instant,
    ) -> io::Result<Flow> {
        let Some(perft) = ActiveJob::take_perft(&mut self.active, job_id) else {
            return Ok(Flow::Continue);
        };
        let clock_floor =
            (result.is_ok() && !perft.stop.load(Ordering::Relaxed)).then_some(finished_at);
        finish_perft(*perft, result, elapsed, &mut self.output)?;
        self.job_finished(clock_floor)
    }

    /// Used for a perft worker that panicked: report it and move on.
    ///
    /// # Arguments
    ///
    /// * `job_id` - job that panicked; a stale one is dropped
    ///
    /// # Returns
    ///
    /// [`Flow::Exit`] when `quit` was waiting on this job.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to the output fails.
    fn perft_panicked(&mut self, job_id: u64) -> io::Result<Flow> {
        let Some(perft) = ActiveJob::take_perft(&mut self.active, job_id) else {
            return Ok(Flow::Continue);
        };
        finish_panicked_perft(*perft, &mut self.output)?;
        self.job_finished(None)
    }
}

/// Unit tests of the coordinator's own dispatch: what it does with an event
/// before, or instead of, the shared command handlers.
#[cfg(test)]
mod tests;
