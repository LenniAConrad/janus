//! Command-line dispatch, output errors and one-shot completion tests.

use super::*;
use crate::tests::count_bestmoves;

/// Pins the host tier and its backend in the version report.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_fastest_tier_line_names_a_tier_this_build_can_reach() {
    use crate::cpu_tier::{CpuTier, TIER_NAMES};

    let host = fastest_cpu_tier();
    let (built, _, _) = TIER_NAMES
        .into_iter()
        .find(|(_, _, backend)| *backend == Some(UPSTREAM_NNUE_BACKEND))
        .unwrap();
    let expected = match host {
        CpuTier::BelowScalar => "none",
        CpuTier::Scalar => "scalar (NNUE backend: scalar)",
        CpuTier::Avx2 => "avx2 (NNUE backend: avx2)",
        CpuTier::Avx512 => "avx512-novnni (NNUE backend: avx512)",
        CpuTier::Avx512Vnni => "avx512 (NNUE backend: avx512-vnni)",
    };
    assert!(host >= built, "{host}");
    assert!(version_report().ends_with(&format!("Fastest tier for this CPU: {expected}\n")));
}

/// Used for pinning the version's two shapes: a release date in a public
/// snapshot, and in a development build the release it follows, `-dev`, and
/// the Git revision `build.rs` supplies.
#[test]
fn the_version_is_a_release_date_or_a_development_build() {
    let development = ENGINE_VERSION.split_once("-dev+");
    let release = development.map_or(ENGINE_VERSION, |(date, _)| date);
    let date: Vec<&str> = release.split('-').collect();
    assert_eq!(
        date.iter().map(|part| part.len()).collect::<Vec<_>>(),
        [4, 2, 2],
        "{ENGINE_VERSION}"
    );
    assert!(date
        .iter()
        .all(|part| part.bytes().all(|b| b.is_ascii_digit())));
    if let Some((_, revision)) = development {
        assert_eq!(revision, SOURCE_COMMIT, "{ENGINE_VERSION}");
        assert!(
            revision == "unknown"
                || (revision.len() == 12 && revision.bytes().all(|byte| byte.is_ascii_hexdigit())),
            "{revision}"
        );
    } else {
        assert!(
            SOURCE_COMMIT == "unrecorded"
                || (matches!(SOURCE_COMMIT.len(), 40 | 64)
                    && SOURCE_COMMIT
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))),
            "{SOURCE_COMMIT}"
        );
    }
}

/// Used for pinning that the version report names the same backend as the
/// handshake, and that it is self-identifying without further parsing.
#[test]
fn version_report_names_the_engine_and_its_backend() {
    let report = version_report();

    assert!(
        report.starts_with(&format!("Janus {ENGINE_VERSION}\n")),
        "{report}"
    );
    assert!(
        report.contains(&format!("NNUE backend: {UPSTREAM_NNUE_BACKEND}\n")),
        "{report}"
    );
    assert!(report.ends_with('\n'), "{report}");
}

/// Used for pinning the source-commit line: second in the report, one token,
/// and in a development build the same revision the version string carries.
/// The public export's release workflow stamps a full commit id, and any
/// other public build says `unrecorded`.
#[test]
fn version_report_names_the_source_commit_on_its_second_line() {
    let report = version_report();
    assert_eq!(
        report.lines().nth(1),
        Some(format!("Source commit: {SOURCE_COMMIT}").as_str()),
        "{report}"
    );
    assert!(
        SOURCE_COMMIT == "unrecorded"
            || SOURCE_COMMIT == "unknown"
            || (!SOURCE_COMMIT.is_empty() && SOURCE_COMMIT.bytes().all(|b| b.is_ascii_hexdigit())),
        "{SOURCE_COMMIT}"
    );
    if let Some((_, revision)) = ENGINE_VERSION.split_once("-dev+") {
        assert_eq!(SOURCE_COMMIT, revision, "{ENGINE_VERSION}");
    }
}

/// Used for verifying that empty arguments select UCI; supported lone arguments
/// select explicit modes, and every additional argument after a mode is refused
/// before it can start.
#[test]
fn process_arguments_select_only_supported_lone_modes() {
    let osstring = std::ffi::OsString::from;
    let supported = [
        ("--version", ProcessRequest::Version),
        ("--help", ProcessRequest::Help),
        ("-h", ProcessRequest::Help),
        ("bench", ProcessRequest::Bench),
    ];
    assert_eq!(process_request(Vec::new()), Ok(ProcessRequest::Uci));
    for (argument, request) in supported.clone() {
        assert_eq!(process_request(vec![osstring(argument)]), Ok(request));
        for extra in ["--version", "--help", "bench", "extra", "", "depth"] {
            assert_eq!(
                process_request(vec![osstring(argument), osstring(extra)]),
                Err(extra.to_owned())
            );
        }
    }
    for argument in ["-v", "-H", "-help", "--h", "--bench", "-", ""] {
        assert_eq!(
            process_request(vec![osstring(argument)]),
            Err(argument.to_owned())
        );
        for (supported_argument, _) in supported.clone() {
            assert_eq!(
                process_request(vec![osstring(argument), osstring(supported_argument)]),
                Err(argument.to_owned())
            );
        }
    }
    assert_eq!(
        process_request(vec![
            osstring("bench"),
            osstring("extra"),
            osstring("--help")
        ]),
        Err("extra".to_owned())
    );
}

/// Used for verifying that any other words form one UCI command line, joined by
/// single spaces, the way Stockfish reads its arguments (`JAN-UCI-019`); a word
/// that cannot be part of exactly one such line is refused instead.
#[test]
fn other_process_arguments_form_one_uci_command_line() {
    let request = |words: &[&str]| process_request(words.iter().map(std::ffi::OsString::from));
    let command = |line: &str| Ok(ProcessRequest::Command(line.to_owned()));
    assert_eq!(request(&["go", "depth", "12"]), command("go depth 12"));
    assert_eq!(request(&["go depth 12"]), command("go depth 12"));
    assert_eq!(request(&["go", "perft 5"]), command("go perft 5"));
    // Only a mode word alone is a mode, and matching stays exact.
    for word in ["help", "Bench", " bench", "bench ", "uci"] {
        assert_eq!(request(&[word]), command(word));
    }
    // A later word may start with `-`: only a first one is a mistyped option.
    assert_eq!(
        request(&["setoption", "name", "Move Overhead", "value", "-1"]),
        command("setoption name Move Overhead value -1")
    );
    assert_eq!(request(&["go", "--help"]), command("go --help"));
    // An empty word or a line break would make the line other than the words.
    assert_eq!(request(&["go", ""]), Err(String::new()));
    assert_eq!(
        request(&["go depth 1\nquit"]),
        Err("go depth 1\nquit".to_owned())
    );
    assert_eq!(request(&["go", "depth\r", "1"]), Err("depth\r".to_owned()));
}

/// Used for verifying that a command-line command is the whole session, so one
/// that only a `stop` could end, or that the engine would not run, is refused
/// before the engine starts rather than hanging or exiting silently
/// (`JAN-UCI-019`).
#[test]
fn a_one_shot_command_must_end_on_its_own() {
    for line in [
        "go depth 12",
        "go nodes 1000",
        "go nodes 0 depth 1",
        "go movetime 50",
        "go mate 0",
        "go mate 2 depth 9",
        "go mate 2 nodes 1000",
        "go mate 2 movetime 50",
        "go mate 2 wtime 1000",
        "go wtime 1000 btime 1000",
        "go perft 3",
        "uci",
        "isready",
        "position startpos moves e2e4",
        "eval",
        "d",
        "bench",
        "setoption name Threads value 2",
    ] {
        assert_eq!(one_shot_refusal(line), None, "{line}");
    }
    for line in [
        "go",
        "go nodes 0",
        "go nodes 0 mate 2",
        "go infinite",
        "go ponder depth 5",
        "go winc 100 binc 100",
        "go searchmoves e2e4",
        // The start position has no mate, so a mate search alone never ends
        // (JAN-REVIEW-UCI35-1012).
        "go mate 1",
        "go mate 2 winc 100",
    ] {
        let reason = one_shot_refusal(line).unwrap_or_else(|| panic!("{line} was accepted"));
        assert!(reason.contains("ends only on stop"), "{line}: {reason}");
    }
    assert_eq!(
        one_shot_refusal("help").as_deref(),
        Some("unknown command `help`")
    );
    assert!(one_shot_refusal("bench 16").is_some_and(|reason| reason.contains("no arguments")));
    assert!(one_shot_refusal("go depth x").is_some());
}

/// Used for verifying that the command-line form lets the job its command
/// started run to its own limit and answer before the process ends, where the
/// end of standard input would have stopped it; a command that starts no job
/// ends at once.
#[test]
fn a_one_shot_command_answers_in_full_before_exiting() {
    let one_shot = |line: &str| {
        let mut output = Vec::new();
        run_one_shot(line, &mut output).expect("the one-shot session ends cleanly");
        String::from_utf8(output).expect("UTF-8 output")
    };
    let search = one_shot("go depth 6");
    assert!(
        search.lines().any(|line| line.starts_with("info depth 6 ")),
        "{search}"
    );
    assert_eq!(count_bestmoves(&search), 1, "{search}");
    assert!(search
        .lines()
        .last()
        .is_some_and(|line| line.starts_with("bestmove ")));

    let perft = one_shot("go perft 3");
    assert!(perft.contains("info string perft nodes 8902"), "{perft}");

    assert!(one_shot("isready").contains("readyok"));
    let identity = one_shot("uci");
    assert!(identity.lines().last() == Some("uciok"), "{identity}");
}

/// Used for verifying that the command-line form flushes after the job's last
/// line, which the coordinator's own loop leaves unflushed when it exits, so a
/// failing standard output shows in the exit status rather than only on drop.
#[test]
fn a_one_shot_command_flushes_its_final_answer() {
    /// Used for recording how much of the output had been flushed.
    #[derive(Default)]
    struct Sink {
        /// Used for every byte written.
        bytes: Vec<u8>,
        /// Used for the length of `bytes` at the latest flush.
        flushed: usize,
    }
    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            self.flushed = self.bytes.len();
            Ok(())
        }
    }
    let mut sink = Sink::default();
    run_one_shot("go depth 3", &mut sink).expect("the one-shot session ends cleanly");
    let text = String::from_utf8(sink.bytes.clone()).expect("UTF-8 output");
    assert!(text
        .lines()
        .last()
        .is_some_and(|line| line.starts_with("bestmove ")));
    assert_eq!(
        sink.flushed,
        sink.bytes.len(),
        "the bestmove was left unflushed"
    );
}

/// Used for verifying that invalid UTF-8 cannot select a mode, including when
/// appended to a valid name.
#[cfg(unix)]
#[test]
fn process_arguments_reject_non_utf8_without_lossy_matching() {
    use std::os::unix::ffi::OsStringExt;

    for prefix in ["", "--version", "--help", "bench"] {
        let mut bytes = prefix.as_bytes().to_vec();
        bytes.push(0xff);
        let invalid = std::ffi::OsString::from_vec(bytes);
        let diagnostic = invalid.to_string_lossy().into_owned();
        assert_eq!(
            process_request(vec![invalid.clone()]),
            Err(diagnostic.clone())
        );
        for argument in ["--version", "--help", "bench"] {
            assert_eq!(
                process_request(vec![std::ffi::OsString::from(argument), invalid.clone()]),
                Err(diagnostic.clone())
            );
        }
    }
}

/// Used for verifying that a process report that cannot be written ends with
/// status 2 and a diagnostic, and a diagnostic that cannot be written either
/// still ends with status 2 rather than a panic (JAN-UCI-028). A failed final
/// flush is a failure too: a buffered report can fail only there.
#[test]
fn process_output_failures_exit_two_without_panicking() {
    struct ClosedStream;
    impl Write for ClosedStream {
        fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed fixture"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed fixture"))
        }
    }

    let mut diagnostics = Vec::new();
    let outcome = write_process_text(&mut ClosedStream, PROCESS_USAGE);
    assert_eq!(process_status(outcome, "help output", &mut diagnostics), 2);
    assert_eq!(
        String::from_utf8(diagnostics).unwrap(),
        "janus: help output failed: closed fixture\n"
    );

    let buffered = write_process_text(&mut BufWriter::new(ClosedStream), PROCESS_USAGE);
    assert_eq!(buffered.unwrap_err().kind(), io::ErrorKind::BrokenPipe);

    let outcome = write_process_text(&mut ClosedStream, &version_report());
    assert_eq!(
        process_status(outcome, "version output", &mut ClosedStream),
        2
    );

    let mut output = Vec::new();
    let mut diagnostics = Vec::new();
    let outcome = write_process_text(&mut output, &version_report());
    assert_eq!(
        process_status(outcome, "version output", &mut diagnostics),
        0
    );
    assert_eq!(output, version_report().into_bytes());
    assert!(diagnostics.is_empty());
}

/// Used for verifying that process I/O failures remain one diagnostic line even
/// when their external error message contains terminal controls or forged line
/// boundaries.
#[test]
fn process_io_failure_diagnostics_sanitize_external_errors() {
    let mut diagnostics = Vec::new();
    let outcome = Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "read\r\nforged\t\u{1b}[31m\u{85} snowman \u{2603}",
    ));
    assert_eq!(
        process_status(outcome, "UCI input/output", &mut diagnostics),
        2
    );
    assert_eq!(
        String::from_utf8(diagnostics).unwrap(),
        "janus: UCI input/output failed: read  forged  [31m  snowman \u{2603}\n"
    );
}

/// Used for verifying that the command-line `bench` output is a fixed grammar
/// that `OpenBench`, `scripts/bench_signature.py` and
/// `scripts/release_smoke.py` parse: twelve position rows, the signature line,
/// the timing line, the depth row, then exactly
/// `Nodes searched: <depth-row nodes>` and `Nodes/second: <n>` as the last two
/// lines. The budgets are passed in so this runs in a debug build.
#[test]
fn cli_bench_output_follows_the_openbench_grammar() {
    let mut out = Vec::new();
    write_cli_bench(100, 3, &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 12 + 2 + 1 + 2, "{text}");
    assert!(text.ends_with('\n'), "the last line must be terminated");

    let numbers = |line: &str, keys: &[&str]| -> Vec<u64> {
        let words: Vec<&str> = line.split_whitespace().collect();
        keys.iter()
            .map(|key| {
                let at = words.iter().position(|word| word == key).expect(key);
                words[at + 1].parse().expect(key)
            })
            .collect()
    };
    for (index, line) in lines[..12].iter().enumerate() {
        let prefix = format!("info string bench position {index} move ");
        assert!(line.starts_with(&prefix), "{line}");
        let words: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(words.len(), 13, "{line}");
        assert_eq!(words[0..4], ["info", "string", "bench", "position"]);
        // Every field must parse; a root mate-in-one legitimately reports few
        // nodes, so no count is bounded here.
        numbers(line, &["score", "depth", "nodes"]);
    }
    assert!(
        lines[12].starts_with("info string bench signature "),
        "{}",
        lines[12]
    );
    let signature = lines[12].split_whitespace().nth(4).unwrap();
    assert_eq!(signature.len(), 16, "{}", lines[12]);
    assert!(
        signature.bytes().all(|b| b.is_ascii_hexdigit()),
        "{signature}"
    );
    assert_eq!(
        numbers(lines[12], &["corpus", "budget", "positions"]),
        [u64::from(bench::BENCH_CORPUS_VERSION), 100, 12],
        "{}",
        lines[12]
    );
    assert!(lines[12].ends_with("evaluator Classical"), "{}", lines[12]);
    assert!(
        lines[13].starts_with("info string bench timing elapsed_ms "),
        "{}",
        lines[13]
    );
    numbers(lines[13], &["elapsed_ms", "nps"]);

    let depth_nodes = numbers(lines[14], &["depth", "corpus", "positions", "nodes"]);
    assert!(
        lines[14].starts_with("info string bench depth 3 corpus "),
        "{}",
        lines[14]
    );
    assert_eq!(depth_nodes[2], 12, "{}", lines[14]);
    assert!(depth_nodes[3] > 0, "{}", lines[14]);
    assert_eq!(lines[15], format!("Nodes searched: {}", depth_nodes[3]));
    let rate = lines[16].strip_prefix("Nodes/second: ").expect(lines[16]);
    rate.parse::<u128>().expect(rate);
}

/// The CLI benchmark runs on the named engine worker.
#[test]
fn cli_bench_runs_on_an_engine_thread() {
    run_cli_bench(|| {
        assert_eq!(std::thread::current().name(), Some("janus-cli-bench"));
        write_cli_bench(100, 1, &mut io::sink())
    })
    .unwrap();
}

/// Used for verifying that a refused CLI report write must reach the caller as
/// the original I/O error.
#[test]
fn cli_bench_propagates_report_output_errors() {
    struct RefusingWriter;
    impl Write for RefusingWriter {
        fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "CLI bench fixture refusal",
            ))
        }
        fn flush(&mut self) -> io::Result<()> {
            panic!("a refused report must return before final flushing")
        }
    }

    let error = run_cli_bench(|| write_cli_bench(100, 3, &mut RefusingWriter)).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    assert_eq!(error.to_string(), "CLI bench fixture refusal");
}
