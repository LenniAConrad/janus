//! Integration tests for the UCI shell: handshake and option handling,
//! search lifecycle across `AlphaBeta` and MCTS, ponder and stop semantics,
//! and the bounded developer perft extension.

use crate::commands::replay_position;
use crate::coordinator::run_with_default_eval_file;
use crate::evaluator::JanusEvaluator;
use crate::memory::memory_budget;
use crate::protocol::PositionSpec;
use crate::workers::{alpha_beta_workers, WorkerTask};
use janus_core::Position;
use janus_engine::test_fixtures::fixture_or_skip;
use janus_engine::AlphaBeta;
use std::io::{self, BufReader, Cursor, Read, Write};
use std::path::Path;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Used for listing the algorithms that the compiled binary can actually run in
/// shared transcripts.
const COMPILED_SEARCH_MODES: &[&str] = &[
    "AlphaBeta",
    #[cfg(feature = "mcts")]
    "MCTS",
];

/// Handshake, `go` parsing and refusal semantics of the UCI session.
mod session_protocol;

/// The `d` and `bench` commands and worker stack sizing.
mod bench_display;

/// Chess960 round trips, position replay and root-verdict checks.
mod chess960_position;

/// Recoverable GUI metadata and saturated decimal search limits.
mod tolerant_input;

/// Helper release, spawn refusal and bounded queue admission checks.
mod coordinator_admission;

/// Reader admission and clock accounting during interactive dispatch.
mod rev06_input;

/// Hash admission, cgroup budgets and the memory-capped table rebuild.
mod hash_memory;

/// Research-binary selection, `setoption` refusals and the `Eval` and `Eval File` request matrix.
mod shell_options;

/// Search modes end to end: threads, `searchmoves`, MultiPV, draw rules, MCTS and infinite searches.
mod search_modes;

/// Stop, ponderhit and developer-perft job lifecycle checks.
mod ponder_perft;

/// Limit mapping, the `eval` command, small and SF19 selection, syzygy resets and final-info reports.
mod limits_reports;

/// Combined resource bounds and infinite/ponder release ordering.
mod combined_limits;

/// `ucinewgame` and `Clear Hash` against a fresh session at fixed nodes.
mod new_game;

/// Reported `cp` and `wdl` against each evaluator's fitted win-rate model.
mod win_rate;

/// Used for counting complete `bestmove` replies to check that each search
/// answers once.
///
/// # Arguments
///
/// * `text` - shell output, possibly ending in a partial formatter write
///
/// # Returns
///
/// Number of newline-terminated replies, using the same record boundary as
/// [`complete_best_moves`] so staged waits never accept an unfinished reply.
pub(super) fn count_bestmoves(text: &str) -> usize {
    complete_best_moves(text).count()
}

/// Used for verifying that staged output can stop at any formatter fragment.
/// Only the final newline admits a reply, including after an earlier complete
/// reply or before CRLF.
#[test]
fn bestmove_counts_wait_for_line_terminators() {
    for partial in ["bestmove ", "bestmove e2e4", "bestmove e2e4\r"] {
        assert_eq!(count_bestmoves(partial), 0, "{partial:?}");
        assert_eq!(count_bestmoves(&format!("bestmove d2d4\n{partial}")), 1);
    }
    assert_eq!(count_bestmoves("bestmove d2d4\nbestmove e2e4\r\n"), 2);
}

/// Used for driving the UCI shell with a whole script on standard input and
/// returning everything it wrote, so a test states only the script and what
/// it expects back.
///
/// # Arguments
///
/// * `script` - the complete input, ending in `quit` so the shell returns.
///
/// # Returns
///
/// The shell's standard output as text.
///
/// # Panics
///
/// Panics if the shell reports an I/O error or writes invalid UTF-8.
pub(super) fn run_script(script: impl AsRef<[u8]>) -> String {
    let mut output = Vec::new();
    run_with_default_eval_file(Cursor::new(script.as_ref().to_vec()), &mut output, "").unwrap();
    String::from_utf8(output).unwrap()
}

/// Used for locating the repository network `models/nn-fcf986aea78a.nnue`,
/// the `UpstreamNNUE` default, for the tests that load it through the option
/// surface.
///
/// # Returns
///
/// The network's path, or `None` when it is absent, after the calling test's
/// `fixture skipped:` line has been written.
fn repository_network() -> Option<std::path::PathBuf> {
    fixture_or_skip(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/nn-fcf986aea78a.nnue"),
        "place the network there, for example with \
         `bash scripts/fetch_network.sh nn-fcf986aea78a.nnue models`",
    )
}

/// Used for applying a parsed position command in focused protocol tests.
///
/// Delegates to `replay_position` and keeps only the final position,
/// discarding the repetition keys and intermediate position history.
///
/// # Arguments
///
/// * `spec` - parsed position source and move history to replay
///
/// # Returns
///
/// The position reached after applying every move in `spec`.
///
/// # Errors
///
/// Returns the `replay_position` error string when the source or a move in
/// the history is invalid.
fn apply_position(spec: &PositionSpec) -> Result<Position, String> {
    replay_position(spec, false, &mut Vec::new()).map(|(position, _, _)| position)
}

/// Blocking test reader that serves scripted input in caller-controlled
/// chunks.
///
/// Each chunk sent over the channel becomes available to the shell only when
/// the test decides, which lets tests interleave commands with observed
/// output. Dropping the sender acts as end of input.
struct ChunkReader {
    /// Used for receiving the next scripted input chunk from the test
    /// thread.
    receiver: mpsc::Receiver<Vec<u8>>,
    /// Used for draining the bytes of the most recently received chunk.
    current: Cursor<Vec<u8>>,
}

impl Read for ChunkReader {
    /// Used for serving bytes from the current chunk, blocking on the
    /// channel for the next chunk when the current one is exhausted.
    ///
    /// # Arguments
    ///
    /// * `buffer` - destination buffer for the read bytes
    ///
    /// # Returns
    ///
    /// The number of bytes read, or zero once the sending side has been
    /// dropped (end of input).
    ///
    /// # Errors
    ///
    /// Returns an I/O error from the underlying cursor read.
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        loop {
            let count = self.current.read(buffer)?;
            if count > 0 {
                return Ok(count);
            }
            let Ok(next) = self.receiver.recv() else {
                return Ok(0);
            };
            self.current = Cursor::new(next);
        }
    }
}

/// Thread-safe output sink that lets tests observe and wait for engine
/// output.
///
/// Clones share one byte buffer guarded by a mutex and a condition variable;
/// every write notifies waiters so [`SharedOutput::wait_until`] can block on
/// output predicates without polling.
#[derive(Clone)]
struct SharedOutput(Arc<(Mutex<Vec<u8>>, Condvar)>);

impl SharedOutput {
    /// Used for creating an empty shared output buffer with its condition
    /// variable.
    ///
    /// # Returns
    ///
    /// A new sink whose clones all append to the same buffer.
    fn new() -> Self {
        Self(Arc::new((Mutex::new(Vec::new()), Condvar::new())))
    }

    /// Used for taking a UTF-8 snapshot of everything written so far.
    ///
    /// # Returns
    ///
    /// The accumulated output as an owned string.
    ///
    /// # Panics
    ///
    /// Panics when the mutex is poisoned or the buffer is not valid UTF-8.
    fn text(&self) -> String {
        String::from_utf8(self.0 .0.lock().unwrap().clone()).unwrap()
    }

    /// Used for blocking until the accumulated output satisfies `predicate`
    /// or the timeout elapses.
    ///
    /// Re-checks the predicate after every writer notification, so it
    /// observes output as soon as the shell emits it.
    ///
    /// # Arguments
    ///
    /// * `timeout` - maximum total time to wait for the predicate
    /// * `predicate` - condition evaluated against the full output text
    ///
    /// # Returns
    ///
    /// The first output snapshot that satisfied the predicate.
    ///
    /// # Panics
    ///
    /// Panics when the timeout elapses before the predicate holds, or when
    /// the mutex is poisoned or the buffer is not valid UTF-8.
    fn wait_until(&self, timeout: Duration, predicate: impl Fn(&str) -> bool) -> String {
        let deadline = Instant::now() + timeout;
        let (bytes, changed) = &*self.0;
        let mut bytes = bytes.lock().unwrap();
        loop {
            let text = String::from_utf8(bytes.clone()).unwrap();
            if predicate(&text) {
                return text;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "timed out waiting for output: {text}");
            let (updated_bytes, timeout) = changed.wait_timeout(bytes, remaining).unwrap();
            bytes = updated_bytes;
            assert!(
                !timeout.timed_out(),
                "timed out waiting for output: {}",
                String::from_utf8_lossy(&bytes)
            );
        }
    }
}

impl Write for SharedOutput {
    /// Used for appending engine output to the shared buffer and waking
    /// every blocked [`SharedOutput::wait_until`] caller.
    ///
    /// # Arguments
    ///
    /// * `buffer` - bytes written by the engine shell
    ///
    /// # Returns
    ///
    /// The full length of `buffer`; writes never short-count.
    ///
    /// # Errors
    ///
    /// Never fails.
    ///
    /// # Panics
    ///
    /// Panics when the mutex is poisoned.
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let (bytes, changed) = &*self.0;
        bytes.lock().unwrap().extend_from_slice(buffer);
        changed.notify_all();
        Ok(buffer.len())
    }

    /// Used for satisfying the [`Write`] contract; the shared buffer needs
    /// no flushing.
    ///
    /// # Errors
    ///
    /// Never fails.
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Used for bounding a wait for output a working shell produces within
/// milliseconds: a bounded search's `bestmove`, `readyok`, or the first
/// `info` line.
///
/// It is a hang guard, not a latency requirement, so it is generous. The
/// full gate also runs these tests as unoptimized builds of the exported
/// tree at low priority on a shared host, where the first `go depth 2`
/// with two threads once took 2,025 ms and failed a two-second guard. A
/// wait that must fail fast for a different reason states its own bound.
const EVENT_WAIT: Duration = Duration::from_secs(30);

/// A UCI shell running on a background thread, fed chunk by chunk and
/// observed through a shared output sink.
struct StagedUci {
    /// Used for feeding chunks to the shell's input; dropping the sender closes stdin.
    input: mpsc::Sender<Vec<u8>>,
    /// Used for collecting everything the shell has written so far.
    output: SharedOutput,
    /// Used for carrying the shell's final I/O result once it returns.
    handle: JoinHandle<io::Result<()>>,
}

impl StagedUci {
    /// Used for launching the UCI shell on a background thread with scripted,
    /// chunked input and observable output.
    ///
    /// # Returns
    ///
    /// A running shell with an empty output buffer.
    fn start() -> Self {
        let (input, receiver) = mpsc::channel();
        let output = SharedOutput::new();
        let thread_output = output.clone();
        let handle = thread::spawn(move || {
            run_with_default_eval_file(
                BufReader::new(ChunkReader {
                    receiver,
                    current: Cursor::new(Vec::new()),
                }),
                thread_output,
                "",
            )
        });
        Self {
            input,
            output,
            handle,
        }
    }

    /// Used for feeding the shell one more chunk of input.
    ///
    /// # Arguments
    ///
    /// * `text` - UCI command lines, each ending in a newline.
    ///
    /// # Panics
    ///
    /// Panics when the shell has already stopped reading.
    fn send(&self, text: impl AsRef<[u8]>) {
        self.input.send(text.as_ref().to_vec()).unwrap();
    }

    /// Used for blocking until the output satisfies `predicate`; see
    /// [`SharedOutput::wait_until`].
    ///
    /// # Arguments
    ///
    /// * `timeout` - maximum total time to wait.
    /// * `predicate` - condition evaluated against the full output text.
    ///
    /// # Returns
    ///
    /// The output text at the moment the predicate held.
    fn wait_until(&self, timeout: Duration, predicate: impl Fn(&str) -> bool) -> String {
        self.output.wait_until(timeout, predicate)
    }

    /// Used for ending the session the way a GUI does: `quit`, then waiting
    /// for the shell thread to return.
    ///
    /// # Returns
    ///
    /// Everything the shell wrote.
    ///
    /// # Panics
    ///
    /// Panics when the shell panicked or reported an I/O error.
    fn finish(self) -> String {
        self.send("quit\n");
        self.handle.join().unwrap().unwrap();
        self.output.text()
    }
}

/// Used for deterministically simulating an operating-system thread refusal.
///
/// Dropping the task matches [`thread::Builder::spawn`] on its error path: the
/// body never starts and every value captured by it is released in the caller.
fn refuse_worker(_name: &str, _task: WorkerTask) -> io::Result<JoinHandle<()>> {
    Err(io::Error::new(
        io::ErrorKind::WouldBlock,
        "injected worker refusal",
    ))
}

/// Used for building bench pools without consulting the host's available
/// memory, so the bench assertions cannot depend on the machine's load.
fn uncapped_workers(
    evaluator: &JanusEvaluator,
    threads: usize,
    hash_mb: usize,
) -> Vec<AlphaBeta<JanusEvaluator>> {
    alpha_beta_workers(evaluator, threads, hash_mb, None)
}

/// Used for answering [`memory_budget`]'s reads from a fixed set of files,
/// so a test states the kernel's view of memory instead of depending on the
/// host's.
///
/// # Arguments
///
/// * `files` - `(absolute path, contents)` pairs; any other path is missing
///
/// # Returns
///
/// A reader that returns the named file's contents.
fn fake_files<'a>(files: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |path| {
        files
            .iter()
            .find(|(name, _)| *name == path)
            .map(|(_, text)| (*text).to_owned())
    }
}

/// Used for [`memory_budget`] as a container with its own cgroup namespace
/// sees it: `/proc/meminfo` and the limit files at the cgroup v2 mount root,
/// with no `/proc/self/cgroup` to name a deeper cgroup.
///
/// # Arguments
///
/// * `meminfo` - `/proc/meminfo`, if present
/// * `max`, `current`, `stat` - the root's `memory.max`, `memory.current`
///   and `memory.stat`, each if present
///
/// # Returns
///
/// What [`memory_budget`] answers over those files.
fn root_cgroup_budget(
    meminfo: Option<&str>,
    max: Option<&str>,
    current: Option<&str>,
    stat: Option<&str>,
) -> Option<u64> {
    let files: Vec<(&str, &str)> = [
        ("/proc/meminfo", meminfo),
        ("/sys/fs/cgroup/memory.max", max),
        ("/sys/fs/cgroup/memory.current", current),
        ("/sys/fs/cgroup/memory.stat", stat),
    ]
    .into_iter()
    .filter_map(|(path, text)| Some((path, text?)))
    .collect();
    let read = fake_files(&files);
    memory_budget(&read)
}

/// Used for building a small, zero-valued neural file for option-admission
/// tests only. A one-neuron compact container exercises the loader without
/// repository weights.
fn option_admission_model_bytes() -> Vec<u8> {
    let features = janus_engine::nnue::FEATURE_COUNT;
    let mut bytes = b"NNUE".to_vec();
    for field in [1, i32::try_from(features).unwrap(), 1] {
        bytes.extend_from_slice(&field.to_le_bytes());
    }
    bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    for count in [1, features, 2] {
        bytes.extend_from_slice(&i32::try_from(count).unwrap().to_le_bytes());
        bytes.resize(bytes.len() + count * 4, 0);
    }
    bytes.extend_from_slice(&0.0_f32.to_le_bytes());
    bytes
}

/// Writes and closes a new compact model fixture for option-admission tests.
///
/// # Arguments
///
/// * `path` - the fixture's path, which must not exist
///
/// # Panics
///
/// Panics if the file cannot be created or written.
fn write_option_admission_model(path: &Path) {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    file.write_all(&option_admission_model_bytes()).unwrap();
}

/// Used for verifying that GUI defaults must select the loaded family in either
/// option order, while an explicit Classical selection must keep working in
/// both orders.
fn assert_eval_auto_load_orders(model: &str, family: &str) {
    for selection in ["Auto", "aUtO", "Classical"] {
        for file_first in [false, true] {
            let select = format!("setoption name Eval value {selection}\n");
            let load = format!("setoption name Eval File value {model}\n");
            let options = if file_first {
                format!("{load}{select}")
            } else {
                format!("{select}{load}")
            };
            let script = format!("setoption name Hash value 1\n{options}isready\neval\nquit\n");
            let text = run_script(&script);
            let expected = if selection == "Classical" {
                "Classical"
            } else {
                family
            };
            assert!(
                text.contains(&format!("evaluator {expected}\n")),
                "{options}: {text}"
            );
            assert!(!text.contains("invalid Eval"), "{text}");
            assert!(!text.contains("eval refused:"), "{text}");
            assert!(text.contains("readyok\n"), "{text}");
        }
    }
}

/// Used for running one search on the staged shell and returning its final
/// `info depth` line and its `bestmove` record.
///
/// `quit` is sent only after the complete `bestmove` line has arrived, so the
/// next command never cuts the search short.
///
/// # Arguments
///
/// * `script` - newline-terminated commands ending in exactly one `go`
///
/// # Returns
///
/// The last `info depth` line and the text after `bestmove `, including any
/// `ponder` suffix.
///
/// # Panics
///
/// Panics when no complete `bestmove` arrives within two minutes, when no
/// `info depth` line precedes it, or when the shell fails.
fn final_info_and_bestmove(script: &str) -> (String, String) {
    let staged = StagedUci::start();
    staged.send(script);
    let text = staged.wait_until(Duration::from_secs(120), |text| {
        complete_best_moves(text).count() == 1
    });
    staged.finish();
    let best = complete_best_moves(&text)
        .next()
        .expect("the wait observed a complete bestmove")
        .to_owned();
    let info = text
        .lines()
        .rev()
        .find(|line| line.starts_with("info depth "))
        .unwrap_or_else(|| panic!("no info depth line before bestmove: {text}"))
        .to_owned();
    (info, best)
}

/// Used for asserting that a final `info` line and `bestmove` record come
/// from a real search rather than a root draw verdict.
///
/// # Arguments
///
/// * `context` - label naming the search mode and position in failures
/// * `info` - the search's last `info depth` line
/// * `best` - the text after `bestmove `
/// * `min_nodes` - smallest node count accepted as a real search
///
/// # Panics
///
/// Panics when the node count is missing or below `min_nodes`, when the line
/// carries no `pv`, when the best move is `0000`, or when the `pv` does not
/// start with the best move.
fn assert_root_was_searched(context: &str, info: &str, best: &str, min_nodes: u64) {
    let nodes = info_nodes(info).unwrap_or_else(|| panic!("{context}: no nodes: {info}"));
    assert!(nodes >= min_nodes, "{context}: {nodes} nodes: {info}");
    let pv: Vec<&str> = info
        .split_once(" pv ")
        .map(|(_, moves)| moves.split_whitespace().collect())
        .unwrap_or_default();
    let best_move = best.split_whitespace().next().unwrap_or_default();
    assert_ne!(best_move, "0000", "{context}: {info}");
    assert_eq!(pv.first(), Some(&best_move), "{context}: {info}");
}

/// Used for extracting the node count from an alpha-beta or MCTS UCI info
/// line.
///
/// # Arguments
///
/// * `line` - one line of engine output
///
/// # Returns
///
/// The parsed `nodes` field, or `None` when the line is not an
/// `info depth` line carrying one.
fn info_nodes(line: &str) -> Option<u64> {
    line.strip_prefix("info depth ")?
        .split_once(" nodes ")?
        .1
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Used for iterating only newline-terminated UCI `bestmove` records.
///
/// [`SharedOutput`] deliberately exposes formatter fragments as soon as they
/// are written. Requiring the line terminator prevents staged tests from
/// accepting the `bestmove ` prefix before its move text has arrived.
///
/// # Arguments
///
/// * `text` - accumulated UCI output, possibly ending in a partial line
///
/// # Returns
///
/// Move fields from complete `bestmove` lines in observation order.
fn complete_best_moves(text: &str) -> impl Iterator<Item = &str> {
    text.split_inclusive('\n').filter_map(|line| {
        let line = line.strip_suffix('\n')?;
        let line = line.strip_suffix('\r').unwrap_or(line);
        line.strip_prefix("bestmove ")
    })
}

/// Used for removing the fields of an `info` line that only the clock moves.
///
/// # Arguments
///
/// * `line` - one `info depth` line
///
/// # Returns
///
/// The line without its `time` and `nps` values.
fn without_timing(line: &str) -> String {
    let mut fields = line.split(' ');
    let mut kept = Vec::new();
    while let Some(field) = fields.next() {
        if field == "time" || field == "nps" {
            fields.next();
        } else {
            kept.push(field);
        }
    }
    kept.join(" ")
}

/// Contained protocol diagnostics, terminal WDL and responsive benchmark jobs.
mod audit04;
