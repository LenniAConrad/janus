//! Owns process argument dispatch, standard streams and command-line exit status.
//! Interactive and one-shot UCI commands share the same coordinator and EOF policy.

use super::backend::sanitize_uci_text;
use super::coordinator::run_coordinator;
#[cfg(target_arch = "x86_64")]
use super::cpu_tier::fastest_cpu_tier;
use super::protocol::{self, Command};
use super::workers::{capped_alpha_beta_workers, search_thread_builder};
use super::{bench, limits, JanusEvaluator, DEFAULT_HASH_MB, ENGINE_VERSION, SOURCE_COMMIT};
use janus_engine::UPSTREAM_NNUE_BACKEND;
use std::io::{self, BufRead, BufReader, BufWriter, Write};

/// Used for listing the x86-64 target features that change NNUE or bitboard
/// instruction selection.
///
/// Each entry is a feature name and whether this build enabled it. The list
/// is deliberately short: it holds the features that decide backend dispatch
/// (`avx2`, `avx512f`, `avx512bw`, `avx512vnni`) plus `popcnt`, which
/// `.cargo/config.toml` adds and which an environment `RUSTFLAGS` silently
/// discards. Reporting them makes that discard visible in the binary rather
/// than only in a build log.
#[cfg(target_arch = "x86_64")]
const REPORTED_TARGET_FEATURES: [(&str, bool); 5] = [
    ("popcnt", cfg!(target_feature = "popcnt")),
    ("avx2", cfg!(target_feature = "avx2")),
    ("avx512f", cfg!(target_feature = "avx512f")),
    ("avx512bw", cfg!(target_feature = "avx512bw")),
    ("avx512vnni", cfg!(target_feature = "avx512vnni")),
];

/// Process mode selected before opening the UCI input stream.
///
/// An explicit mode is one argument alone; an empty argument list selects the
/// ordinary UCI coordinator, and any other words form one UCI command.
#[derive(Clone, Debug, Eq, PartialEq)]
enum ProcessRequest {
    /// Used for reading UCI commands from standard input until shutdown.
    Uci,
    /// Used for printing this binary's build identification and exiting.
    Version,
    /// Used for printing supported process arguments and exiting.
    Help,
    /// Used for running the fixed Classical benchmark without reading standard input.
    Bench,
    /// Used for running one UCI command line, the arguments joined by single spaces,
    /// and exiting once it has answered, as Stockfish does with its arguments.
    Command(String),
}

/// Used for stating the process usage shared by help output and invalid-argument
/// diagnostics.
const PROCESS_USAGE: &str = "Usage: janus [--version | --help | bench | <UCI command>]\n\
    With no arguments, read UCI commands from standard input.\n\
    --version  Print engine and build identification.\n\
    -h, --help Print this usage information.\n\
    bench      Run the fixed Classical benchmark and exit.\n\
    Other words form one UCI command, run before exiting: janus go depth 12\n";

/// Used for classifying the process arguments before any UCI input is read.
///
/// Exact operating-system strings select modes, so invalid UTF-8 is never
/// normalized into a supported argument, and a mode refuses any argument after
/// it. Other arguments are joined by single spaces into one UCI command line
/// (`janus go depth 12`, or quoted, `janus "go depth 12"`). An argument that
/// cannot be part of one such line is refused instead: invalid UTF-8, an empty
/// one, one holding a line break, or a first argument that starts with `-`,
/// which is a mistyped option rather than a command.
/// Accepted words are appended to one owned command buffer in arrival order;
/// the buffer stays empty until the first nonempty word has been validated.
///
/// # Arguments
///
/// * `arguments` - process arguments with the program name already skipped
///
/// # Returns
///
/// The selected mode, with [`ProcessRequest::Uci`] for an empty argument list.
///
/// # Errors
///
/// Returns the first unsupported or extra argument, lossily decoded only for
/// the diagnostic.
fn process_request<I>(arguments: I) -> Result<ProcessRequest, String>
where
    I: IntoIterator<Item = std::ffi::OsString>,
{
    let mut arguments = arguments.into_iter();
    let Some(argument) = arguments.next() else {
        return Ok(ProcessRequest::Uci);
    };
    let mode = if argument == *"--version" {
        Some(ProcessRequest::Version)
    } else if argument == *"--help" || argument == *"-h" {
        Some(ProcessRequest::Help)
    } else if argument == *"bench" {
        Some(ProcessRequest::Bench)
    } else {
        None
    };
    if let Some(mode) = mode {
        if let Some(extra) = arguments.next() {
            return Err(extra.to_string_lossy().into_owned());
        }
        return Ok(mode);
    }
    let mut line = String::new();
    for argument in std::iter::once(argument).chain(arguments) {
        let word = argument
            .into_string()
            .map_err(|argument| argument.to_string_lossy().into_owned())?;
        if word.is_empty()
            || word.contains(['\n', '\r'])
            || (line.is_empty() && word.starts_with('-'))
        {
            return Err(word);
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(&word);
    }
    Ok(ProcessRequest::Command(line))
}

/// Used for refusing a command-line UCI command that cannot finish on its own.
///
/// A command given as arguments is the whole session: no `stop` can follow
/// it. So a `go` that waits for one (`go infinite`, `go ponder`, or a `go`
/// with no depth, nodes, movetime or clock) would never return, and a line
/// the parser refuses or does not know would do nothing. Both are refused
/// before the engine starts, rather than hanging or exiting silently. A
/// nonzero `mate` alone is refused too: it ends by itself only once a mate is
/// proven, and the one-shot position, the start position, has none.
///
/// # Arguments
///
/// * `line` - the joined command line from [`process_request`]
///
/// # Returns
///
/// Why the line cannot run as a one-shot command, or `None` when it can.
fn one_shot_refusal(line: &str) -> Option<String> {
    match protocol::parse(line) {
        Err(error) => Some(error.to_string()),
        Ok(None) => Some(String::from("not a UCI command")),
        Ok(Some(Command::Unknown(word))) => Some(format!("unknown command `{word}`")),
        Ok(Some(Command::Go(options)))
            if options.ponder || limits::is_unbounded_uci_search(&options) =>
        {
            Some(String::from(
                "this go ends only on stop; give it a depth, nodes, movetime or clock",
            ))
        }
        Ok(Some(Command::Go(options))) if limits::is_bounded_only_by_mate(&options) => {
            Some(String::from(
                "this go ends only on stop: a mate search runs until it proves the mate, \
                 and the start position has none; give it a depth, nodes, movetime or clock too",
            ))
        }
        Ok(Some(_)) => None,
    }
}

/// Used for reporting the identity a throughput measurement can be attributed to.
///
/// Everything but the last x86-64 line is a compile-time fact about this
/// binary, so the report cannot disagree with the code that runs: the NNUE
/// backend name comes from the same `#[cfg(target_feature)]` dispatch the hot
/// loops call through, and the feature list comes from `cfg!` in this build.
/// It exists because backend selection has no runtime detection and is
/// therefore invisible in a binary that does not say so. The last line,
/// from [`fastest_cpu_tier`], describes the CPU instead.
///
/// # Returns
///
/// A newline-terminated report naming the engine version, the source commit,
/// the NNUE backend, the target architecture, the reported target features
/// and, on x86-64, the fastest release tier this CPU runs and its backend.
fn version_report() -> String {
    #[cfg(target_arch = "x86_64")]
    let features = {
        let enabled: Vec<&str> = REPORTED_TARGET_FEATURES
            .iter()
            .filter(|(_, present)| *present)
            .map(|(name, _)| *name)
            .collect();
        if enabled.is_empty() {
            "none".to_owned()
        } else {
            enabled.join(",")
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let features = "not reported on this architecture".to_owned();

    #[cfg(target_arch = "x86_64")]
    let cpu_tier = format!("Fastest tier for this CPU: {}\n", fastest_cpu_tier());
    #[cfg(not(target_arch = "x86_64"))]
    let cpu_tier = String::new();

    format!(
        "Janus {ENGINE_VERSION}\nSource commit: {SOURCE_COMMIT}\nNNUE backend: {UPSTREAM_NNUE_BACKEND}\nTarget architecture: {}\nTarget features: {features}\n{cpu_tier}",
        std::env::consts::ARCH,
    )
}

/// Used for dispatching process modes before the UCI coordinator starts.
///
/// Exits with status `2` after a diagnostic for unsupported arguments, a
/// command-line UCI command that cannot run on its own, or an input/output
/// failure. Explicit modes and a command-line command complete without
/// reading standard input.
/// Argument and error text is sanitized only for display, preserving one
/// diagnostic line without terminal controls before the trusted usage text.
/// No mode writes through `print!` or `eprint!`: those panic when a stream is
/// closed, and the shipped `panic = "abort"` profile turns that panic into a
/// `SIGABRT` (a GUI that exits first, or `janus --version | true`). Every
/// write goes through [`process_status`] instead.
pub(super) fn entry() -> i32 {
    match process_request(std::env::args_os().skip(1)) {
        Ok(ProcessRequest::Version) => process_status(
            write_process_text(&mut io::stdout().lock(), &version_report()),
            "version output",
            &mut io::stderr().lock(),
        ),
        Ok(ProcessRequest::Help) => process_status(
            write_process_text(&mut io::stdout().lock(), PROCESS_USAGE),
            "help output",
            &mut io::stderr().lock(),
        ),
        Ok(ProcessRequest::Bench) => process_status(
            run_cli_bench(|| {
                write_cli_bench(
                    bench::BENCH_NODES,
                    bench::BENCH_DEPTH,
                    &mut BufWriter::new(io::stdout().lock()),
                )
            }),
            "benchmark output",
            &mut io::stderr().lock(),
        ),
        Ok(ProcessRequest::Command(line)) => match one_shot_refusal(&line) {
            Some(reason) => {
                // As for an unsupported argument, the status still reports
                // the refusal when standard error is closed.
                let _ = write!(
                    io::stderr().lock(),
                    "janus: cannot run `{}` from the command line: {}\n{PROCESS_USAGE}",
                    sanitize_uci_text(&line),
                    sanitize_uci_text(&reason)
                );
                2
            }
            None => process_status(
                run_one_shot(&line, BufWriter::new(io::stdout().lock())),
                "UCI command output",
                &mut io::stderr().lock(),
            ),
        },
        Ok(ProcessRequest::Uci) => process_status(
            run(
                BufReader::new(io::stdin()),
                BufWriter::new(io::stdout().lock()),
            ),
            "UCI input/output",
            &mut io::stderr().lock(),
        ),
        Err(argument) => {
            // A closed standard error cannot be reported anywhere; the exit
            // status still says the arguments were refused.
            let _ = write!(
                io::stderr().lock(),
                "janus: unsupported argument: {}\n{PROCESS_USAGE}",
                sanitize_uci_text(&argument)
            );
            2
        }
    }
}

/// Used for writing a whole process-mode report to standard output.
///
/// # Arguments
///
/// * `output` - destination stream
/// * `text` - complete report, newline-terminated
///
/// # Errors
///
/// Returns the first write or flush error, such as a closed pipe.
fn write_process_text(output: &mut impl Write, text: &str) -> io::Result<()> {
    output.write_all(text.as_bytes())?;
    output.flush()
}

/// Used for turning a process mode's outcome into its exit status.
///
/// A failure is reported as `janus: <failure> failed: <error>` on
/// `diagnostics`. That report is best effort: when standard error is closed
/// as well, the status is the only signal left, and writing it must not
/// panic. External error text is sanitized so it cannot add terminal controls
/// or further diagnostic lines.
///
/// # Arguments
///
/// * `outcome` - result of the mode's input and output
/// * `failure` - trusted context naming the failed operation
/// * `diagnostics` - standard error, or a test sink
///
/// # Returns
///
/// `0` after success, `2` after any input or output failure.
fn process_status(outcome: io::Result<()>, failure: &str, diagnostics: &mut impl Write) -> i32 {
    match outcome {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(
                diagnostics,
                "janus: {failure} failed: {}",
                sanitize_uci_text(&error.to_string())
            );
            2
        }
    }
}

/// Runs both benchmark passes on the standard engine stack and joins the worker.
fn run_cli_bench(workload: impl FnOnce() -> io::Result<()> + Send) -> io::Result<()> {
    std::thread::scope(|scope| {
        search_thread_builder()
            .name("janus-cli-bench".to_owned())
            .spawn_scoped(scope, workload)?
            .join()
            .map_err(|_| io::Error::other("bench worker panicked"))?
    })
}

/// Writes the fixed Classical node and depth passes followed by the process totals.
///
/// The first report is exactly a fresh UCI engine's `bench`: the same corpus,
/// node budget, default hash size and worker constructor. The depth pass
/// searches the same corpus to [`bench::BENCH_DEPTH`]. The final two lines are
/// that pass's node total, which changes whenever the search does and so
/// identifies the build to `OpenBench`, and its search-only throughput.
/// The budgets can be reduced in tests.
/// # Errors
/// Returns any report, totals, or final flush error from `output`.
fn write_cli_bench(nodes: u64, depth: u8, output: &mut impl Write) -> io::Result<()> {
    bench::run_bench(
        &JanusEvaluator::Classical,
        DEFAULT_HASH_MB,
        nodes,
        capped_alpha_beta_workers,
        output,
    )?;
    let report = bench::run_depth_bench(
        &JanusEvaluator::Classical,
        DEFAULT_HASH_MB,
        depth,
        capped_alpha_beta_workers,
        output,
    )?;
    writeln!(output, "Nodes searched: {}", report.total_nodes)?;
    writeln!(output, "Nodes/second: {}", report.nps)?;
    output.flush()
}

/// Used for coordinating input, search events, output ordering, and
/// engine-state ownership.
///
/// The input reader may block independently, while this loop stays responsive
/// to `isready`, `stop`, and `quit`. Finite jobs finish before queued commands
/// run. Clean EOF drains the queue.
///
/// # Arguments
///
/// * `input` - buffered command source handed to the reader thread
/// * `output` - sink receiving every UCI response line
///
/// # Returns
///
/// `Ok(())` after `quit` or clean end of input.
///
/// # Errors
///
/// Returns an [`io::Error`] when writing or flushing `output` fails, when
/// the coordinator channel closes unexpectedly, or when the input reader
/// ended with a fatal error.
pub(super) fn run<R, W>(input: R, output: W) -> io::Result<()>
where
    R: BufRead + Send + 'static,
    W: Write,
{
    run_coordinator(input, output)
}

/// Used for the command-line form, `janus go depth 12`: one UCI command,
/// answered in full, and then the process ends.
///
/// [`one_shot_refusal`] has already refused searches without a finite limit.
/// The coordinator drains the single command and flushes its final answer.
///
/// # Arguments
///
/// * `line` - one UCI command line without its line break
/// * `output` - sink receiving every UCI response line
///
/// # Errors
///
/// Returns an [`io::Error`] when writing or flushing `output` fails, or when
/// the coordinator cannot start its input thread.
fn run_one_shot<W: Write>(line: &str, output: W) -> io::Result<()> {
    run_coordinator(io::Cursor::new(format!("{line}\n")), output)
}

#[cfg(test)]
mod tests;
