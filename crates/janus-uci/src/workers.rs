//! Owns UCI thread admission and construction and preparation of alpha-beta pools.
//! The pool retains one table allocation and chooses a cache size per worker.

use super::memory::{
    available_memory_bytes, memory_capped_entries, requested_hash_entries, shrink_entries,
    table_entry_bytes,
};
use super::{JanusEvaluator, MAX_SEARCH_THREADS};
use janus_engine::{
    eval_cache_size_for_threads, AlphaBeta, SharedTranspositionTable, TranspositionTable,
};
use std::io;
use std::sync::mpsc::{self, Receiver, SendError, SyncSender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Owned closure supplied to an injected test spawner.
#[cfg(test)]
pub(super) type WorkerTask = Box<dyn FnOnce() + Send + 'static>;

/// A test-supplied replacement for the spawn call on the current thread.
#[cfg(test)]
pub(super) type WorkerSpawner = fn(&str, WorkerTask) -> io::Result<JoinHandle<()>>;

#[cfg(test)]
thread_local! {
    /// Scoped to the thread that runs the test. Search and input threads never inherit it.
    static TEST_SPAWNER: std::cell::Cell<Option<WorkerSpawner>> = const { std::cell::Cell::new(None) };

    /// Counts TT allocation attempts during the current test.
    pub(super) static HASH_ALLOCATION_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Runs a test operation with a temporary replacement for the OS spawn call.
#[cfg(test)]
pub(super) fn with_worker_spawner<T>(spawner: WorkerSpawner, operation: impl FnOnce() -> T) -> T {
    struct Restore(Option<WorkerSpawner>);

    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_SPAWNER.set(self.0);
        }
    }

    let _restore = Restore(TEST_SPAWNER.replace(Some(spawner)));
    operation()
}

/// Used for starting a named top-level worker without panicking on OS refusal.
///
/// # Arguments
///
/// * `name` - diagnostic thread name visible to host tooling
/// * `task` - owned worker body
///
/// # Returns
///
/// Join handle for a started worker.
///
/// # Errors
///
/// Returns the operating-system spawn error without running `task`.
pub(super) fn spawn_named_worker(
    name: &str,
    task: impl FnOnce() + Send + 'static,
) -> io::Result<JoinHandle<()>> {
    #[cfg(test)]
    if let Some(spawner) = TEST_SPAWNER.get() {
        return spawner(name, Box::new(task));
    }
    worker_thread_builder().name(name.to_owned()).spawn(task)
}

/// Used for the stack each engine worker thread reserves.
///
/// Set explicitly so that neither a platform's default nor a caller's
/// `RUST_MIN_STACK` decides it. The reserve allows for deep extensions,
/// unoptimized builds and larger evaluators.
const WORKER_THREAD_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Used for every engine worker thread: the input reader, perft, the
/// alpha-beta and MCTS searches, and the alpha-beta helpers.
///
/// # Returns
///
/// A builder whose stack is [`WORKER_THREAD_STACK_BYTES`].
pub(super) fn worker_thread_builder() -> thread::Builder {
    thread::Builder::new().stack_size(WORKER_THREAD_STACK_BYTES)
}

/// A reusable thread with a single task slot. The search leader returns the
/// pool in its terminal event, so the next task can queue as soon as the
/// coordinator receives that event, even before the leader parks again.
pub(super) struct TaskThread<T> {
    /// Dropped before joining to wake an idle worker.
    tasks: Option<SyncSender<T>>,
    /// Present until the thread is shut down.
    handle: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> TaskThread<T> {
    /// Spawns a named thread that parks until its next job.
    pub(super) fn spawn(name: &str, mut run: impl FnMut(T) + Send + 'static) -> io::Result<Self> {
        let (tasks, inbox) = mpsc::sync_channel(1);
        let handle = spawn_named_worker(name, move || {
            while let Ok(task) = inbox.recv() {
                run(task);
            }
        })?;
        Ok(Self {
            tasks: Some(tasks),
            handle: Some(handle),
        })
    }

    /// Submits a job, returning ownership if the thread has exited.
    pub(super) fn submit(&self, task: T) -> Result<(), SendError<T>> {
        match &self.tasks {
            Some(tasks) => tasks.send(task),
            None => Err(SendError(task)),
        }
    }
}

impl<T> Drop for TaskThread<T> {
    fn drop(&mut self) {
        self.tasks.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Helpers return searchers to the leader through a dedicated reply slot.
/// The thread joins before the receiver drops, and the slot can hold the
/// one outstanding result during cancellation.
pub(super) struct ParkedWorker<T, R> {
    thread: TaskThread<T>,
    replies: Receiver<R>,
}

impl<T: Send + 'static, R: Send + 'static> ParkedWorker<T, R> {
    /// Spawns a worker whose owner takes each reply before the next submission.
    pub(super) fn spawn(
        name: &str,
        mut run: impl FnMut(T) -> R + Send + 'static,
    ) -> io::Result<Self> {
        let (outbox, replies) = mpsc::sync_channel(1);
        let thread = TaskThread::spawn(name, move |task| {
            let _ = outbox.send(run(task));
        })?;
        Ok(Self { thread, replies })
    }

    /// Submits a job, returning ownership if the helper has exited.
    pub(super) fn submit(&self, task: T) -> Result<(), SendError<T>> {
        self.thread.submit(task)
    }

    /// Waits for the submitted job to finish or the helper to exit.
    pub(super) fn wait(&self) -> Result<R, mpsc::RecvError> {
        self.replies.recv()
    }
}

/// Used for building a bounded worker pool with one coherent aggregate TT
/// allocation.
///
/// The one-thread control retains the non-atomic local table exactly. Two or
/// more workers clone one [`Arc`] around the full configured Hash allocation;
/// only worker-local evaluator and search heuristics remain independent.
///
/// # Arguments
///
/// * `evaluator` - evaluator cloned into every worker
/// * `threads` - requested worker count, clamped to
///   `1..=MAX_SEARCH_THREADS`
/// * `hash_mb` - aggregate table budget in mebibytes, clamped to
///   `1..=MAX_HASH_MB`
/// * `available_bytes` - memory the system can hand out now, from
///   [`available_memory_bytes`]; `None` leaves the request uncapped
///
/// # Returns
///
/// Worker pool sized to the clamped thread count, or empty when the minimum
/// table or worker-vector allocation cannot be admitted.
pub(super) fn alpha_beta_workers(
    evaluator: &JanusEvaluator,
    threads: usize,
    hash_mb: usize,
    available_bytes: Option<u64>,
) -> Vec<AlphaBeta<JanusEvaluator>> {
    alpha_beta_workers_with_allocators(
        evaluator,
        threads,
        hash_mb,
        available_bytes,
        TranspositionTable::try_new_with_workers,
        SharedTranspositionTable::try_new_with_workers,
    )
}

/// Used for building a worker pool capped by the memory available now, for
/// callers such as `bench` that build pools outside [`EngineState`](super::state::EngineState).
///
/// # Arguments
///
/// * `evaluator` - evaluator cloned into every worker
/// * `threads` - requested worker count
/// * `hash_mb` - aggregate table budget in mebibytes
///
/// # Returns
///
/// The pool [`alpha_beta_workers`] builds with a fresh
/// [`available_memory_bytes`] reading.
pub(super) fn capped_alpha_beta_workers(
    evaluator: &JanusEvaluator,
    threads: usize,
    hash_mb: usize,
) -> Vec<AlphaBeta<JanusEvaluator>> {
    alpha_beta_workers(evaluator, threads, hash_mb, available_memory_bytes())
}

/// Used for building a worker pool through injectable fallible table
/// allocators.
///
/// Reserves the bounded worker vector before attempting either table type.
/// Both table allocators use the same shrinking retry sequence, including one
/// fallible minimum-size attempt. Every attempt passes the clamped thread
/// budget to the fallible constructor for prefaulting.
///
/// # Arguments
///
/// * `evaluator` - evaluator cloned into admitted workers
/// * `threads` - requested worker count
/// * `hash_mb` - requested aggregate table budget
/// * `available_bytes` - current memory budget; `None` leaves it uncapped
/// * `local_allocator` - fallible one-thread table constructor
/// * `shared_allocator` - fallible shared-table constructor
///
/// # Returns
///
/// Admitted pool, or an empty pool when even the minimum table or worker-vector
/// allocation fails.
fn alpha_beta_workers_with_allocators<L, S>(
    evaluator: &JanusEvaluator,
    threads: usize,
    hash_mb: usize,
    available_bytes: Option<u64>,
    mut local_allocator: L,
    mut shared_allocator: S,
) -> Vec<AlphaBeta<JanusEvaluator>>
where
    L: FnMut(usize, usize) -> Option<TranspositionTable>,
    S: FnMut(usize, usize) -> Option<SharedTranspositionTable>,
{
    let threads = threads.clamp(1, MAX_SEARCH_THREADS);
    let requested = memory_capped_entries(
        requested_hash_entries(hash_mb),
        table_entry_bytes(threads),
        available_bytes,
    );
    let mut workers = Vec::new();
    if workers.try_reserve_exact(threads).is_err() {
        return workers;
    }
    let mut entries = requested;
    loop {
        #[cfg(test)]
        HASH_ALLOCATION_ATTEMPTS.with(|count| count.set(count.get() + 1));
        if threads == 1 {
            if let Some(table) = local_allocator(entries, threads) {
                workers.push(AlphaBeta::with_table(evaluator.clone(), table));
                break;
            }
        } else if let Some(table) = shared_allocator(entries, threads) {
            let table = Arc::new(table);
            for _ in 0..threads {
                workers.push(AlphaBeta::with_shared_tt(
                    evaluator.clone(),
                    Arc::clone(&table),
                ));
            }
            break;
        }
        match shrink_entries(entries) {
            Some(smaller) => entries = smaller,
            None => return Vec::new(),
        }
    }
    let cache_size = eval_cache_size_for_threads(threads);
    for worker in &mut workers {
        worker.set_eval_cache_size(cache_size);
    }
    workers
}

/// Used for clearing an alpha-beta pool exactly once per physical table
/// allocation.
///
/// A shared table is cleared once while all handles are idle. Every
/// worker also clears its private learned state.
///
/// # Arguments
///
/// * `workers` - idle pool whose tables are cleared
/// * `maintenance_workers` - thread budget from the current configuration
pub(super) fn clear_alpha_beta_workers(
    workers: &mut [AlphaBeta<JanusEvaluator>],
    maintenance_workers: usize,
) {
    AlphaBeta::clear_pool(workers, maintenance_workers);
}

/// Used for attempting to admit an idle pool's persistent search memory before
/// `go`.
///
/// Idle `isready` and `ucinewgame` call this outside the search clock
/// (JAN-UCI-017). Correctly sized storage retains its learned corrections and
/// cached scores. The first allocation refusal ends the pass, retaining any
/// earlier admissions; `readyok` still acknowledges command handling. The next
/// search retries admission and reports any refusal through its own result.
///
/// # Arguments
///
/// * `workers` - idle pool whose evaluation caches and correction tables are
///   admitted
pub(super) fn prepare_alpha_beta_workers(workers: &mut [AlphaBeta<JanusEvaluator>]) {
    for worker in workers {
        if worker.prepare_search_memory().is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests;
