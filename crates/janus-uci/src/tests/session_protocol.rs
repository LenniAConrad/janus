//! Handshake, process arguments, `go` parsing and refusal semantics of the UCI session.

use super::{
    complete_best_moves, count_bestmoves, option_admission_model_bytes, repository_network,
    run_script, StagedUci, COMPILED_SEARCH_MODES, EVENT_WAIT,
};
use crate::cli::run;
use crate::commands::handle_idle_command;
use crate::coordinator::{coordinator_channel, transition_ponderhit};
#[cfg(target_arch = "x86_64")]
use crate::cpu_tier::{fastest_cpu_tier, TIER_NAMES};
use crate::evaluator::{EvaluatorKind, JanusEvaluator};
use crate::input::read_commands;
use crate::options::handle_set_option;
use crate::parallel::{search_alpha_beta_parallel, HelperThreads};
use crate::protocol;
use crate::protocol::{Command, GoOptions};
use crate::report::BACKEND_INFO_STRING_PREFIX;
use crate::search::finish_search;
use crate::state::{ActiveJob, CoordinatorEvent, EngineState};
use crate::workers::alpha_beta_workers;
use crate::{DEFAULT_HASH_MB, ENGINE_ABOUT};
use janus_core::{Move, Position};
use janus_engine::{SearchLimits, SearchRequest, UPSTREAM_NNUE_BACKEND};
use std::io::{self, Cursor, Write};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::evaluator::{network_name_digest, report_network_digest};

/// Idle readiness reports the admitted main table size in debug mode,
/// including the effect of thread mode and power-of-two rounding.
#[test]
fn debug_readiness_reports_effective_hash_size() {
    let text = run_script(
        "debug on\nisready\nsetoption name Hash value 4\nisready\n\
         setoption name Hash value 3\nisready\n\
         setoption name Threads value 2\nisready\ndebug off\nisready\nquit\n",
    );
    assert_eq!(
        text,
        "info string debug on\n\
         info string hash requested 32 MiB, main table 16384 KiB\nreadyok\n\
         info string hash requested 4 MiB, main table 2048 KiB\nreadyok\n\
         info string hash requested 3 MiB, main table 1536 KiB\nreadyok\n\
         info string hash requested 3 MiB, main table 2048 KiB\nreadyok\n\
         info string debug off\nreadyok\n"
    );
}

/// Used for verifying that parser errors and skipped tokens retain their
/// refusal/search behavior while controller text cannot supply terminal
/// controls or extra response boundaries.
#[test]
fn command_diagnostics_sanitize_unknown_go_and_parse_errors() {
    let token = "bad\x1b\u{85}readyok\u{85}tail";
    for (command, diagnostic, bestmoves, refused_go) in [
        (token.to_owned(), "unknown command:", 0, false),
        (
            format!("go perft 1 {token}"),
            "unsupported go perft format:",
            0,
            false,
        ),
        (
            format!("go nodes 1 {token}"),
            "ignored unsupported go tokens:",
            1,
            false,
        ),
    ] {
        let text = run_script(format!("{command}\nisready\nquit\n"));
        assert!(text.contains(diagnostic), "{text:?}");
        assert_eq!(text.lines().filter(|line| *line == "readyok").count(), 1);
        assert_eq!(text.contains("bestmove 0000"), refused_go, "{text:?}");
        assert_eq!(text.matches("bestmove ").count(), bestmoves, "{text:?}");
        assert!(
            !text.chars().any(|ch| ch.is_control() && ch != '\n'),
            "{text:?}"
        );
    }
}

/// Used for verifying that invalid moves block scoring on the previous board;
/// their diagnostic stays safe when replayed by later commands, and a valid
/// position clears the block.
#[test]
fn position_diagnostics_sanitize_stored_refusals_and_recover() {
    let staged = StagedUci::start();
    staged.send(
        "position startpos moves bad\x1b\u{85}readyok\u{85}tail\n\
         eval\ngo nodes 1\n",
    );
    staged.wait_until(Duration::from_secs(60), |text| {
        text.contains("bestmove 0000")
    });
    staged.send("position startpos\ngo depth 1 searchmoves e2e4\nisready\n");
    staged.wait_until(Duration::from_secs(60), |text| {
        text.contains("bestmove e2e4")
    });
    let text = staged.finish();
    for diagnostic in ["invalid position:", "eval refused:"] {
        assert!(text.contains(diagnostic), "{text:?}");
    }
    assert_eq!(text.matches("bestmove 0000").count(), 1, "{text:?}");
    assert_eq!(text.matches("bestmove ").count(), 2, "{text:?}");
    assert_eq!(text.lines().filter(|line| *line == "readyok").count(), 1);
    assert!(
        !text.chars().any(|ch| ch.is_control() && ch != '\n'),
        "{text:?}"
    );
}

/// Used for verifying that an all-invalid root list still refuses, while a
/// mixed list searches its legal move. Both diagnostics sanitize only the
/// displayed rejected tokens.
#[test]
fn searchmove_diagnostics_sanitize_empty_and_partial_root_lists() {
    let staged = StagedUci::start();
    let token = "bad\x1b\u{85}readyok\u{85}tail";
    staged.send(format!("go depth 1 searchmoves {token}\n"));
    staged.wait_until(Duration::from_secs(60), |text| {
        text.contains("bestmove 0000")
    });
    staged.send(format!("go depth 1 searchmoves {token} e2e4\nisready\n"));
    staged.wait_until(Duration::from_secs(60), |text| {
        text.contains("bestmove e2e4")
    });
    let text = staged.finish();
    assert!(text.contains("invalid searchmoves:"), "{text:?}");
    assert!(text.contains("searchmoves ignores moves"), "{text:?}");
    assert_eq!(text.matches("bestmove 0000").count(), 1, "{text:?}");
    assert_eq!(text.matches("bestmove ").count(), 2, "{text:?}");
    assert_eq!(text.lines().filter(|line| *line == "readyok").count(), 1);
    assert!(
        !text.chars().any(|ch| ch.is_control() && ch != '\n'),
        "{text:?}"
    );
}

/// Used for verifying the case where rejected option values may contain
/// carriage returns, which controllers can interpret as response boundaries.
/// Later scoring refusals must stay inside their diagnostic lines and still
/// answer a refused go with a null move.
#[test]
fn option_diagnostics_sanitize_immediate_and_stored_refusals() {
    for option in ["Search", "Eval"] {
        let text = run_script(format!(
            "setoption name Hash value 1\nsetoption name {option} value bad\rreadyok\rbestmove e2e4\t\x1b\n\
             eval\nbench\ngo nodes 1\nisready\nquit\n"
        ));
        assert!(text.contains(&format!("invalid {option} value:")), "{text}");
        assert!(text.contains("bench refused:"), "{text}");
        if option == "Eval" {
            assert!(text.contains("eval refused:"), "{text}");
        }
        assert!(text.contains("Refusing to search."), "{text}");
        assert_eq!(
            text.split(['\r', '\n'])
                .filter(|line| *line == "readyok")
                .count(),
            1,
            "{text:?}"
        );
        assert_eq!(
            text.lines().filter(|line| *line == "bestmove 0000").count(),
            1,
            "{text}"
        );
        assert!(
            !text.chars().any(|ch| ch.is_control() && ch != '\n'),
            "{text:?}"
        );
    }
}

/// Used for verifying that every option diagnostic family strips output
/// controls while validating the original value: sanitizing first could make an
/// invalid request acceptable.
#[test]
fn option_diagnostics_sanitize_names_and_rejected_values() {
    let mut state = EngineState::new();
    let mut output = Vec::new();
    for (name, value) in [
        ("missing\x1boption", "ignored"),
        #[cfg(feature = "bt4")]
        ("BT4 Backend", "bad\rreadyok\t\x1b"),
        ("Hash", "1\x001"),
        ("UCI_Chess960", "true\x00"),
    ] {
        handle_set_option(&mut state, name, value, &mut output).unwrap();
    }
    assert_eq!(state.hash_mb, DEFAULT_HASH_MB);
    assert!(!state.uci_chess960);
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains("unknown option: missing option"), "{text}");
    #[cfg(feature = "bt4")]
    assert!(text.contains("invalid BT4 Backend value:"), "{text}");
    assert!(text.contains("invalid Hash value:"), "{text}");
    assert!(text.contains("invalid UCI_Chess960 value:"), "{text}");
    assert_eq!(
        text.lines().count(),
        3 + usize::from(cfg!(feature = "bt4")),
        "{text:?}"
    );
    assert!(
        !text.chars().any(|ch| ch.is_control() && ch != '\n'),
        "{text:?}"
    );
}

/// Used for verifying that loader text taken from model data, such as a
/// tensor name, cannot forge UCI readiness or move responses: the load
/// diagnostic passes through `sanitize_uci_text`, which turns every newline and
/// other control into a space.
#[test]
fn model_diagnostics_cannot_emit_tensor_names_as_protocol_lines() {
    let sanitized = crate::backend::sanitize_uci_text("tensor\nreadyok\nbestmove e2e4\n\t\x1b");
    assert_eq!(sanitized, "tensor readyok bestmove e2e4   ");
    assert!(!sanitized.chars().any(char::is_control), "{sanitized:?}");
}

/// Used for verifying that a raw path reaches the filesystem unchanged, but
/// neither a load error nor the stored refusal replayed by eval, bench and go
/// may print its controls.
#[test]
fn model_diagnostics_sanitize_missing_paths_and_later_refusals() {
    let missing = std::env::temp_dir().join(format!(
        "janus-uci-missing-{}-\rreadyok\tmodel.nnue",
        std::process::id()
    ));
    assert!(!missing.exists());
    let text = run_script(format!(
        "setoption name Hash value 1\nsetoption name Eval File value {}\n\
         eval\nbench\ngo nodes 1\nisready\nquit\n",
        missing.display()
    ));
    assert!(text.contains("failed to load Eval File:"), "{text}");
    assert!(
        text.contains("eval refused:") && text.contains("bench refused:"),
        "{text}"
    );
    assert!(text.contains("Refusing to search."), "{text}");
    assert_eq!(
        text.lines().filter(|line| *line == "readyok").count(),
        1,
        "{text}"
    );
    assert_eq!(
        text.lines().filter(|line| *line == "bestmove 0000").count(),
        1,
        "{text}"
    );
    assert!(
        !text.chars().any(|ch| ch.is_control() && ch != '\n'),
        "{text:?}"
    );
}

/// Used for verifying the case where Unix filenames may contain carriage
/// returns and tabs. Both active and cache-only loads must open that exact name
/// while printing a safe path.
#[cfg(unix)]
#[test]
fn model_diagnostics_sanitize_success_without_changing_the_loaded_path() {
    let path = std::env::temp_dir().join(format!(
        "janus-uci-loaded-{}-\rreadyok\tmodel.nnue",
        std::process::id()
    ));
    super::write_option_admission_model(&path);
    let results = ["Auto", "Classical"].map(|selection| {
        run_script(format!(
            "setoption name Eval value {selection}\nsetoption name Eval File value {}\n\
             isready\nquit\n",
            path.display()
        ))
    });
    std::fs::remove_file(&path).unwrap();
    let displayed_path = format!(
        "janus-uci-loaded-{}- readyok model.nnue",
        std::process::id()
    );
    for text in results {
        assert!(text.contains(&displayed_path), "{text}");
        assert!(!text.contains("failed to load"), "{text}");
        assert!(text.contains("info string loaded"), "{text}");
        assert!(
            !text.chars().any(|ch| ch.is_control() && ch != '\n'),
            "{text:?}"
        );
    }
}

/// Used for proving that an `Eval File` naming a FIFO is refused at once
/// (`JAN-FUZZ-08`). Opening a FIFO for reading blocks until a writer appears,
/// which froze the coordinator inside `setoption`, so not even `isready` was
/// answered. The session runs on its own thread under a deadline; if it is
/// still blocked there, the test opens the FIFO for writing to release it,
/// then fails.
#[cfg(unix)]
#[test]
fn an_eval_file_that_is_a_fifo_is_refused_without_blocking() {
    use std::sync::mpsc;

    let directory = std::env::temp_dir().join(format!("janus-uci-fifo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let fifo = directory.join("model.nnue");
    if !janus_engine::test_fixtures::make_fifo_or_skip(&fifo) {
        return;
    }
    let script = format!(
        "setoption name Eval File value {}\nisready\nquit\n",
        fifo.display()
    );
    let (sender, receiver) = mpsc::channel();
    let session = std::thread::spawn(move || sender.send(run_script(script)).unwrap());
    let outcome = receiver.recv_timeout(Duration::from_secs(10));
    if outcome.is_err() {
        drop(std::fs::OpenOptions::new().write(true).open(&fifo));
    }
    session.join().unwrap();
    let text = outcome.expect("the session blocked opening the FIFO");
    assert!(text.contains("failed to load Eval File"), "{text}");
    assert!(text.contains("not a regular file"), "{text}");
    assert!(text.contains("readyok"), "{text}");
    std::fs::remove_dir_all(&directory).unwrap();
}

/// Used for proving that an `Eval File` and a `SyzygyPath` whose path holds
/// spaces, a run of spaces and non-ASCII characters reach the loaders verbatim
/// (`JAN-PLAT-008`). A GUI installed under `C:\Program Files` or a home
/// directory with an umlaut sends exactly such values; the option value is
/// everything after `value`, and a tokenizer that split or trimmed it would
/// report a missing file under a different name, or an option error, instead
/// of the path the user typed.
#[test]
fn option_paths_with_spaces_and_non_ascii_reach_the_loaders_verbatim() {
    let directory = std::env::temp_dir()
        .join(format!("janus-uci-paths-{}", std::process::id()))
        .join("J\u{fc}rgen  M\u{fc}ller's engines");
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let missing = directory.join("net \u{e9}t\u{e9}.nnue");
    let text = run_script(format!(
        "setoption name Eval File value {}\nsetoption name SyzygyPath value {}\nisready\nquit\n",
        missing.display(),
        directory.display()
    ));
    assert!(
        text.contains(&format!("failed to load Eval File: {}", missing.display())),
        "the refusal must name the path as sent: {text}"
    );
    assert!(
        !text.contains("unknown option") && !text.contains("failed to set SyzygyPath"),
        "an existing directory with spaces is a valid SyzygyPath: {text}"
    );
    assert!(text.lines().any(|line| line == "readyok"), "{text}");
    std::fs::remove_dir_all(directory.parent().unwrap()).unwrap();
}

/// Used for verifying that a legal game far longer than any GUI sends fits one
/// `position` line, and the engine plays from its end
/// (`JAN-REVIEW-UCI-LONG-GAME`): 5,000 plies of knight moves, 25 KB, then
/// `go depth 1` gets a real move. The const assertion beside
/// `protocol::MAX_LINE_BYTES` covers the longest legal game in bytes.
#[test]
fn a_five_thousand_ply_game_is_accepted_and_searched() {
    let shuffle = "g1f3 g8f6 f3g1 f6g8 ".repeat(1250);
    assert_eq!(shuffle.split_whitespace().count(), 5000);
    let text = run_script(format!(
        "position startpos moves {}\ngo depth 1\nisready\nquit\n",
        shuffle.trim_end()
    ));
    assert!(!text.contains("invalid command"), "{text}");
    let best = text
        .lines()
        .find(|line| line.starts_with("bestmove "))
        .unwrap_or_else(|| panic!("no bestmove: {text}"));
    // The shuffle ends where it began, so the move must be legal at the start.
    let start = Position::start();
    let played = start.parse_uci_move(best.split_whitespace().nth(1).unwrap());
    assert!(
        played.is_ok_and(|mv| start.legal_moves().contains(&mv)),
        "{text}"
    );
    assert!(text.contains("readyok"), "{text}");
}

/// Used for proving that a line the reader refuses costs that line, not the
/// session (`JAN-UCI-05`): a Windows GUI can send a path in its ANSI code page,
/// and a junk or runaway line must not end the engine either. Each refusal is
/// reported, a refused `position` still blocks the search that follows it,
/// and a refused `go` is still answered.
#[test]
fn a_refused_line_is_reported_and_the_session_continues() {
    let mut script = b"setoption name SyzygyPath value C:\\J\xfcrgen\n".to_vec();
    script.extend_from_slice("x".repeat(20 * 1024).as_bytes());
    script.push(b'\n');
    script.extend_from_slice(b"position startpos moves ");
    script.extend_from_slice(&b"g1f3 g8f6 f3g1 f6g8 ".repeat(protocol::MAX_LINE_BYTES / 20 + 1));
    script.extend_from_slice(b"\ngo depth 1\ngo depth 1 \xff\nisready\nquit\n");
    let text = run_script(&script);
    let lines: Vec<&str> = text.lines().collect();
    assert!(
        lines.contains(&"info string invalid command: UCI input line is not UTF-8"),
        "{text}"
    );
    // The 20 KiB line fits the budget and is an unknown command, not a
    // refusal; only the runaway position is refused for its length.
    let too_long = "info string invalid command: UCI input line exceeds 131072 bytes";
    assert_eq!(
        lines.iter().filter(|line| **line == too_long).count(),
        1,
        "{text}"
    );
    // The refused position blocks the first search; the refused go is answered.
    assert_eq!(
        lines
            .iter()
            .filter(|line| **line == "bestmove 0000")
            .count(),
        2,
        "{text}"
    );
    assert_eq!(lines.last(), Some(&"readyok"), "{text}");
}

/// Used for verifying that unknown leading tokens must not hide a refused
/// search's required answer, whether parsing or the bounded byte reader refuses
/// the command.
#[test]
fn prefixed_refused_go_commands_still_answer_once() {
    for (refused, diagnostic) in [
        (
            b"noise\tgo depth invalid".to_vec(),
            "invalid go depth value",
        ),
        (b"noise go depth 1\xff".to_vec(), "not UTF-8"),
        (
            format!("noise go depth 1 {}", "x".repeat(protocol::MAX_LINE_BYTES)).into_bytes(),
            "exceeds 131072 bytes",
        ),
    ] {
        let mut script = b"position startpos\n".to_vec();
        script.extend_from_slice(&refused);
        script.extend_from_slice(b"\nisready\nquit\n");
        let text = run_script(script);
        assert!(text.contains(diagnostic), "{text}");
        assert_eq!(text.matches("bestmove 0000\n").count(), 1, "{text}");
        assert_eq!(text.matches("bestmove ").count(), 1, "{text}");
        assert!(!text.contains("info depth "), "{text}");
        assert_eq!(
            text.lines().filter(|line| *line == "readyok").count(),
            1,
            "{text}"
        );
    }
}

/// Used for verifying that a refused `go` arriving while a job still runs is
/// answered after that job instead of dropped. After `go infinite` and `stop`,
/// the running search's `bestmove` answers the first `go`, so a malformed `go`
/// sent before it reported owes its own `bestmove 0000`, which follows in
/// order without any further command.
#[test]
fn a_refused_go_behind_a_running_job_is_answered_after_it() {
    let staged = StagedUci::start();
    staged.send("go infinite\nstop\ngo depth abc\n");
    let text = staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 2);
    let answers: Vec<&str> = complete_best_moves(&text).collect();
    assert_ne!(answers[0], "0000", "{text}");
    assert_eq!(answers[1], "0000", "{text}");
    assert!(text.contains("invalid go depth value"), "{text}");
    let text = staged.finish();
    assert_eq!(count_bestmoves(&text), 2, "{text}");
}

/// Used for verifying that a command word inside a malformed earlier command is
/// not another search or position update, even when unknown tokens precede that
/// earlier command.
#[test]
fn prefixed_refusals_keep_the_first_recognized_command() {
    for refused in ["noise debug go", "noise setoption position"] {
        let text = run_script(format!("{refused}\nisready\nquit\n"));
        assert!(text.contains("info string invalid command:"), "{text}");
        assert!(!text.contains("bestmove "), "{text}");
        assert_eq!(
            text.lines().filter(|line| *line == "readyok").count(),
            1,
            "{text}"
        );
    }
}

/// Used for verifying that a refused position after unknown leading tokens
/// blocks the stale board; a later valid position restores ordinary search and
/// readiness handling.
#[test]
fn prefixed_refused_positions_block_stale_search_and_recover() {
    for refused in [
        b"noise\tposition fen".to_vec(),
        b"noise position startpos\xff".to_vec(),
        format!("noise position {}", "x".repeat(protocol::MAX_LINE_BYTES)).into_bytes(),
    ] {
        let staged = StagedUci::start();
        let mut script = b"position fen 7k/8/8/8/8/8/8/R6K w - - 0 1\n".to_vec();
        script.extend_from_slice(&refused);
        script.extend_from_slice(b"\ngo depth 1\nisready\n");
        staged.send(script);
        let text = staged.wait_until(EVENT_WAIT, |text| {
            text.contains("readyok\n") && text.contains("bestmove ")
        });
        assert!(text.contains("info string invalid command:"), "{text}");
        assert_eq!(text.matches("bestmove 0000\n").count(), 1, "{text}");
        assert_eq!(text.matches("bestmove ").count(), 1, "{text}");
        assert!(!text.contains("info depth "), "{text}");

        staged.send("position startpos\ngo depth 1\nisready\n");
        let text = staged.wait_until(EVENT_WAIT, |text| {
            text.matches("bestmove ").count() == 2
                && text.lines().filter(|line| *line == "readyok").count() == 2
        });
        assert_eq!(text.matches("bestmove 0000\n").count(), 1, "{text}");
        assert!(text.contains("info depth 1 "), "{text}");
        staged.finish();
    }
}

/// Used for proving the reader stamps every `go` with the moment it read the
/// line, which the search then measures its clock from (`JAN-TM-03`), while
/// a parsed `go` on its own carries no instant.
#[test]
fn the_reader_stamps_each_go_with_when_it_was_read() {
    let before = Instant::now();
    let (sender, receiver) = coordinator_channel();
    read_commands(
        Cursor::new(b"go depth 1\nisready\nquit\n".to_vec()),
        &sender,
        None,
    );
    let after = Instant::now();
    let CoordinatorEvent::Command(Command::Go(options)) = receiver.recv().unwrap() else {
        panic!("the first event must be the go");
    };
    let stamp = options.received_at.expect("the reader stamps a go");
    assert!(before <= stamp && stamp <= after);
    assert!(matches!(
        receiver.recv().unwrap(),
        CoordinatorEvent::Command(Command::IsReady)
    ));
    let Ok(Some(Command::Go(parsed))) = protocol::parse("go depth 1") else {
        panic!("go depth 1 parses");
    };
    assert_eq!(parsed.received_at, None);
}

/// Used for proving the reader stamps `ponderhit` with when it was read, as it
/// stamps `go`, so the clock `ponderhit` activates runs from there
/// (`JAN-REVIEW-TM03-PONDERHIT`).
#[test]
fn the_reader_stamps_each_ponderhit_with_when_it_was_read() {
    let before = Instant::now();
    let (sender, receiver) = coordinator_channel();
    read_commands(Cursor::new(b"ponderhit\nquit\n".to_vec()), &sender, None);
    let after = Instant::now();
    let CoordinatorEvent::PonderHit { received_at } = receiver.recv().unwrap() else {
        panic!("the reader must deliver a stamped ponderhit");
    };
    assert!(before <= received_at && received_at <= after);
}

/// A coordinator delay spends the budget from the reader's timestamp.
#[test]
fn a_ponderhit_spends_the_clock_from_when_it_was_read() {
    let mut state = EngineState::new();
    let (sender, receiver) = coordinator_channel();
    let mut next_search_id = 1;
    let mut output = Vec::new();
    let mut active = handle_idle_command(
        Command::Go(GoOptions {
            ponder: true,
            depth: Some(1),
            white_time_ms: Some(30_000),
            black_time_ms: Some(30_000),
            ..GoOptions::default()
        }),
        &mut state,
        &sender,
        &mut next_search_id,
        &mut output,
    )
    .unwrap();
    let search = active.as_mut().and_then(ActiveJob::search_mut).unwrap();
    let deadline = search.ponder.as_ref().unwrap().deadline.as_ref().unwrap();
    let clock = std::sync::Arc::clone(&deadline.clock);
    assert_eq!(deadline.soft_time, Some(Duration::from_millis(990)));
    assert_eq!(clock.hard_budget(), None);

    let read = Instant::now();
    assert_eq!(transition_ponderhit(search, read), (true, false));
    assert_eq!(
        clock.hard_budget(),
        Some((read, Duration::from_millis(3_990)))
    );
    let completion = loop {
        match receiver.recv_timeout(EVENT_WAIT).unwrap() {
            CoordinatorEvent::SearchFinished { search, .. } => break search,
            CoordinatorEvent::AlphaBetaInfo { .. } | CoordinatorEvent::AlphaBetaProgress { .. } => {
            }
            _ => panic!("unexpected worker event"),
        }
    };
    let ActiveJob::Search(search) = active.take().unwrap() else {
        panic!("expected alpha-beta worker");
    };
    finish_search(&mut state, &search, completion, &mut output).unwrap();
    assert!(String::from_utf8(output).unwrap().contains("bestmove "));
}

/// Used for JAN-TM-03's acceptance: with 16 threads and 100 ms on each clock,
/// fifty searches each answer within 100 ms less the 10 ms `Move Overhead`,
/// measured from handing `go` to the engine to reading its `bestmove`, because
/// the clock runs from when `go` is read. It bounds wall time, which a loaded
/// host stretches whatever the engine does, so the ordinary run skips it; the
/// slow gate (`JANUS_SLOW_TESTS=1`) runs it in release before a release.
#[test]
#[ignore = "wall-clock bound; run on a quiet host, in release, before releases"]
fn sixteen_threads_answer_go_wtime_100_inside_the_clock() {
    let staged = StagedUci::start();
    staged.send("setoption name Threads value 16\nisready\n");
    staged.wait_until(Duration::from_secs(60), |text| text.contains("readyok"));
    let mut slowest = Duration::ZERO;
    for round in 1..=50 {
        staged.send("position startpos\n");
        let sent = Instant::now();
        staged.send("go wtime 100 btime 100\n");
        staged.wait_until(Duration::from_secs(5), |text| {
            text.matches("bestmove ").count() == round
        });
        slowest = slowest.max(sent.elapsed());
    }
    staged.finish();
    assert!(
        slowest <= Duration::from_millis(90),
        "slowest answer {slowest:?}"
    );
}

/// Used for JAN-TEST-009's acceptance on the search side: eight workers
/// sharing one table search fifty distinct positions, and the best move and
/// every principal variation they report are legal.
///
/// The positions are seeded rather than hand-picked: 4-30 random legal plies
/// from each of six roots (opening, two tactical middlegames, a pawn ending, a
/// king-and-pawn race, a castling-rich position), so castling, en passant and
/// promotion-adjacent shapes arrive in proportion. Every line of every `info`
/// the observer sees is replayed move by move from the root, because a helper
/// publishing a move from a torn table entry would show up as an illegal move
/// somewhere inside a variation, not necessarily at its head. A position with
/// no legal move must answer none.
#[test]
fn eight_workers_report_legal_best_moves_and_variations_on_fifty_positions() {
    const POSITIONS: usize = 50;
    const ROOTS: [&str; 6] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1b2bppp/ppq2n2/2p1p3/2P1P3/1PN1BN2/P3QPPP/2RR2K1 w - - 0 1",
    ];
    let mut state = 0xD1B5_4A32_D192_ED03_u64;
    let mut next = move |bound: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state % u64::try_from(bound).unwrap()).unwrap()
    };
    let mut positions = Vec::new();
    while positions.len() < POSITIONS {
        let mut position = Position::from_fen(ROOTS[positions.len() % ROOTS.len()]).unwrap();
        for _ in 0..4 + next(27) {
            let legal = position.legal_moves();
            if legal.is_empty() {
                break;
            }
            position.make_move(legal[next(legal.len())]).unwrap();
        }
        positions.push(position);
    }
    let mut workers = alpha_beta_workers(&JanusEvaluator::Classical, 8, 16, None);
    assert_eq!(workers.len(), 8, "the pool must not be memory-capped");
    let mut helpers = HelperThreads::default();
    assert!(helpers.admit(workers.len()).is_none());
    let limits = SearchLimits::depth(7);
    let mut variations = 0_usize;
    let mut longest = 0_usize;
    for (index, position) in positions.iter().enumerate() {
        let context = format!("position {index}: {}", position.to_fen());
        let mut reported: Vec<Vec<Move>> = Vec::new();
        let stop = AtomicBool::new(false);
        let request = SearchRequest::new(position, limits.clone(), &stop);
        let outcome = search_alpha_beta_parallel(&mut workers, &helpers, &request, |infos| {
            assert_eq!(infos.len(), 1);
            reported.push(infos[0].principal_variation.clone());
        });
        assert_eq!(outcome.helper_workspace_refusals, 0, "{context}");
        let lines = outcome
            .result
            .unwrap_or_else(|error| panic!("{error:?}: {context}"));
        assert_eq!(lines.len(), 1, "{context}");
        let result = &lines[0];
        let legal = position.legal_moves();
        match result.best_move {
            Some(best) => assert!(legal.contains(&best), "illegal best move: {context}"),
            None => assert!(legal.is_empty(), "no best move: {context}"),
        }
        for variation in &reported {
            let mut replay = position.clone();
            for (ply, &mv) in variation.iter().enumerate() {
                assert!(
                    replay.legal_moves().contains(&mv),
                    "illegal move at ply {ply} of {variation:?}: {context}"
                );
                replay.make_move(mv).unwrap();
            }
            variations += 1;
            longest = longest.max(variation.len());
        }
    }
    assert!(
        variations >= POSITIONS && longest >= 4,
        "the observer must see a variation per position and some of real length; \
         saw {variations}, longest {longest}"
    );
}

/// Used for proving a refused line whose kept prefix names no command is
/// taken for a rejected position: it may have been one, so the search after
/// it must not run on the board it may have replaced (`JAN-UCI-05`).
#[test]
fn a_refused_line_that_names_no_command_blocks_the_next_search() {
    for prefix in [
        vec![b' '; protocol::MAX_LINE_BYTES + 10],
        b"noise\t".repeat(protocol::MAX_LINE_BYTES / 6 + 10),
    ] {
        let staged = StagedUci::start();
        let mut script = b"position fen 7k/8/8/8/8/8/8/R6K w - - 0 1\n".to_vec();
        script.extend_from_slice(&prefix);
        script.extend_from_slice(b"position startpos moves e2e4\ngo depth 1\nisready\n");
        staged.send(script);
        let text = staged.wait_until(EVENT_WAIT, |text| {
            text.contains("readyok\n") && text.contains("bestmove ")
        });
        assert!(
            text.contains("UCI input line exceeds 131072 bytes"),
            "{text}"
        );
        assert_eq!(text.matches("bestmove 0000\n").count(), 1, "{text}");
        assert_eq!(text.matches("bestmove ").count(), 1, "{text}");
        assert!(!text.contains("info depth "), "{text}");

        staged.send("position startpos\nnoise ignored\ngo depth 1\nisready\n");
        let text = staged.wait_until(EVENT_WAIT, |text| {
            text.matches("bestmove ").count() == 2
                && text.lines().filter(|line| *line == "readyok").count() == 2
        });
        assert_eq!(text.matches("bestmove 0000\n").count(), 1, "{text}");
        assert!(text.contains("info depth 1 "), "{text}");
        staged.finish();
    }
}

/// Used for verifying that a word the line budget cuts short names no
/// command: an over-long line whose kept prefix would end in the `go` of
/// `gopher` or the `quit` of `quite` is refused as naming nothing, so it
/// neither answers a `go` nobody sent nor ends the session.
#[test]
fn a_word_cut_by_the_line_budget_names_no_command() {
    let mut script = Vec::new();
    for (word, kept) in [("gopher", 2), ("quite", 4)] {
        script.extend_from_slice(" ".repeat(protocol::MAX_LINE_BYTES + 2 - kept).as_bytes());
        script.extend_from_slice(word.as_bytes());
        script.push(b'\n');
    }
    script.extend_from_slice(b"isready\nquit\n");
    let text = run_script(script);
    assert_eq!(count_bestmoves(&text), 0, "{text}");
    assert_eq!(
        text.lines().filter(|line| *line == "readyok").count(),
        1,
        "{text}"
    );
    assert_eq!(text.matches("exceeds 131072 bytes\n").count(), 2, "{text}");
}

/// Used for verifying that a line refused only for its bytes still runs the
/// argument-free command it names after reporting the refusal: `stop` ends an
/// infinite search, `isready` is answered whether its line is too long or not
/// UTF-8, and `quit` ends the session, so the `isready` after it is never read.
/// Each of these was dropped, leaving the controller waiting on an answer.
#[test]
fn a_refused_line_still_runs_the_argument_free_command_it_names() {
    let staged = StagedUci::start();
    staged.send(b"go infinite\nstop \xff\n");
    staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 1);
    let mut script = b"isready ".to_vec();
    script.extend_from_slice("x".repeat(protocol::MAX_LINE_BYTES).as_bytes());
    script.extend_from_slice(b"\nisready \xff\n");
    staged.send(script);
    staged.wait_until(EVENT_WAIT, |text| {
        text.lines().filter(|line| *line == "readyok").count() == 2
    });
    staged.send(b"quit \xff\nisready\n");
    let StagedUci {
        input,
        output,
        handle,
    } = staged;
    drop(input);
    handle.join().unwrap().unwrap();
    let text = output.text();
    assert_eq!(
        text.lines().filter(|line| *line == "readyok").count(),
        2,
        "{text}"
    );
    assert_eq!(
        text.matches("UCI input line is not UTF-8\n").count(),
        3,
        "{text}"
    );
    assert_eq!(text.matches("exceeds 131072 bytes\n").count(), 1, "{text}");
    assert_eq!(count_bestmoves(&text), 1, "{text}");
    assert!(!text.contains("bestmove 0000"), "{text}");
}

/// Used for verifying that a refused `setoption name Eval File` line counts as
/// a failed load. A Windows GUI can send the network path in its ANSI code
/// page; the dropped line let every later `go` play Classical silently. Now
/// `go`, `eval` and `bench` refuse, whether the line was refused as not UTF-8
/// or as too long, and the refusal is lifted as a failed load's is: explicit
/// `Eval=Classical` leaves it unenforced, `Eval=Auto` enforces it again, and
/// an `Eval File` that loads or is cleared lifts it.
#[test]
fn a_refused_eval_file_line_refuses_to_search_until_the_file_is_set_again() {
    let model = std::env::temp_dir().join(format!(
        "janus-uci-refused-eval-file-{}.nnue",
        std::process::id()
    ));
    std::fs::write(&model, option_admission_model_bytes()).unwrap();
    let mut too_long = b"setoption name EvalFile value ".to_vec();
    too_long.extend_from_slice("x".repeat(protocol::MAX_LINE_BYTES).as_bytes());
    let refused_lines = [
        (
            b"setoption name Eval File value C:\\J\xfcrgen\\n.nnue".to_vec(),
            "UCI input line is not UTF-8",
        ),
        (too_long, "UCI input line exceeds 131072 bytes"),
    ];
    for (refused, reason) in &refused_lines {
        for recovery in [String::new(), format!(" {}", model.display())] {
            // Each step waits for its own bestmove: a queued command stops a
            // running search and quit drops queued ones, so a piped script
            // would not show every answer.
            let mut first = b"setoption name Hash value 1\n".to_vec();
            first.extend_from_slice(refused);
            first.extend_from_slice(b"\ngo depth 1\n");
            let steps = [
                first,
                b"eval\nbench\nsetoption name Eval value Classical\ngo depth 1\n".to_vec(),
                b"setoption name Eval value Auto\ngo depth 1\n".to_vec(),
                format!("setoption name Eval File value{recovery}\ngo depth 1\n").into_bytes(),
            ];
            let staged = StagedUci::start();
            for (index, step) in steps.iter().enumerate() {
                staged.send(step);
                staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == index + 1);
            }
            let text = staged.finish();
            let refusal = format!(
                "setoption name Eval File was refused ({reason}), so the active evaluator \
                 is not the one configured. Refusing to search."
            );
            for prefix in ["info string ", "eval refused: ", "bench refused: "] {
                assert!(text.contains(&format!("{prefix}{refusal}\n")), "{text}");
            }
            let answers: Vec<_> = text
                .lines()
                .filter_map(|line| line.strip_prefix("bestmove "))
                .collect();
            assert_eq!(answers.len(), 4, "{text}");
            assert_eq!(answers[0], "0000", "{text}");
            assert_ne!(answers[1], "0000", "Classical plays: {text}");
            assert_eq!(answers[2], "0000", "Auto enforces it again: {text}");
            assert_ne!(answers[3], "0000", "recovery {recovery:?}: {text}");
            assert!(
                !text.chars().any(|ch| ch.is_control() && ch != '\n'),
                "{text:?}"
            );
        }
    }
    std::fs::remove_file(&model).unwrap();
}

/// Used for verifying that a refused `setoption` line for `Search` or `Eval`
/// refuses to search as an invalid value for that option does, until a valid
/// value replaces it, while a refused line for an option whose failure does
/// not refuse, such as `SyzygyPath`, keeps its previous value as a path that
/// fails to open does and leaves search usable.
#[test]
fn a_refused_search_or_eval_line_refuses_to_search_until_corrected() {
    // Each step waits for its own bestmove: a queued command stops a running
    // search and quit drops queued ones, so a piped script would not show
    // every answer.
    let steps: [&[u8]; 5] = [
        b"setoption name SyzygyPath value C:\\J\xfcrgen\ngo depth 1\n",
        b"setoption name Search value MCTS\xff\ngo depth 1\n",
        b"setoption name Search value AlphaBeta\ngo depth 1\n",
        b"setoption name Eval value Classical\xff\ngo depth 1\neval\n",
        b"setoption name Eval value Classical\ngo depth 1\n",
    ];
    let staged = StagedUci::start();
    for (index, step) in steps.iter().enumerate() {
        staged.send(step);
        staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == index + 1);
    }
    let text = staged.finish();
    let answers: Vec<_> = text
        .lines()
        .filter_map(|line| line.strip_prefix("bestmove "))
        .collect();
    assert_eq!(answers.len(), 5, "{text}");
    assert_ne!(
        answers[0], "0000",
        "a refused SyzygyPath blocks nothing: {text}"
    );
    assert_eq!(answers[1], "0000", "{text}");
    assert_ne!(answers[2], "0000", "{text}");
    assert_eq!(answers[3], "0000", "{text}");
    assert_ne!(answers[4], "0000", "{text}");
    let refused = "was refused (UCI input line is not UTF-8), so";
    let search = format!(
        "info string setoption name Search {refused} this would not be the search requested. \
         Refusing to search.\n"
    );
    let eval = format!(
        "eval refused: setoption name Eval {refused} the active evaluator is whatever was \
         configured before. Refusing to search.\n"
    );
    assert!(text.contains(&search), "{text}");
    assert!(text.contains(&eval), "{text}");
    assert_eq!(
        text.matches("UCI input line is not UTF-8\n").count(),
        3,
        "{text}"
    );
}

/// Used for proving the standard informational options are advertised or
/// accepted without a diagnostic, while a malformed `UCI_AnalyseMode` is still
/// refused by name (`JAN-UCI-020`).
#[test]
fn standard_informational_options_are_accepted_quietly() {
    let text = run_script(
        "uci\n\
         setoption name UCI_AnalyseMode value true\n\
         setoption name UCI_AnalyseMode value false\n\
         setoption name UCI_EngineAbout value anything a GUI echoes\n\
         setoption name UCI_Opponent value GM 2800 computer Stockfish 17\n\
         setoption name UCI_RatingAdv value 120\n\
         setoption name UCI_AnalyseMode value maybe\n\
         isready\nquit\n",
    );
    assert!(text.contains("option name UCI_AnalyseMode type check default false\n"));
    assert!(text.contains(&format!(
        "option name UCI_EngineAbout type string default {ENGINE_ABOUT}\n"
    )));
    let (_, option_responses) = text.split_once("uciok\n").unwrap();
    let diagnostics: Vec<&str> = option_responses
        .lines()
        .filter(|line| line.starts_with("info string "))
        .collect();
    assert_eq!(
        diagnostics,
        ["info string invalid UCI_AnalyseMode value: maybe"],
        "{text}"
    );
    assert!(text.ends_with("readyok\n"), "{text}");
}

/// Used for verifying that a Stockfish network name states the first twelve
/// hexadecimal digits of the file's SHA-256 (`JAN-NET-005`); any other name
/// states nothing.
#[test]
fn network_names_state_their_digest_prefix() {
    assert_eq!(
        network_name_digest("/n/nn-fcf986aea78a.nnue"),
        Some("fcf986aea78a")
    );
    assert_eq!(
        network_name_digest("nn-37f18f62d772-small.nnue"),
        Some("37f18f62d772")
    );
    for name in [
        "model.nnue",
        "/n/nn-abc.nnue",
        "nn-fcf986aea78g.nnue",
        "nn-FCF986AEA78A.nnue",
        "/nn-fcf986aea78a/net.nnue",
    ] {
        assert_eq!(network_name_digest(name), None, "{name}");
    }
}

/// Used for verifying that a network file's SHA-256 is written in full, and a
/// name stating another digest draws the warning (`JAN-NET-005`); a name
/// outside the convention is not compared, and each refused model load
/// produces no digest and keeps its diagnostics on individual lines.
#[test]
fn a_network_digest_is_written_and_a_misnamed_file_is_flagged() {
    let directory = std::env::temp_dir().join(format!("janus-uci-digest-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    // SHA-256 of "abc", whose first twelve digits are ba7816bf8f01.
    let digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let mut lines = Vec::new();
    for name in [
        "nn-ba7816bf8f01.nnue",
        "nn-000000000000.nnue",
        "network.nnue",
    ] {
        let path = directory.join(name);
        let mut output = Vec::new();
        report_network_digest(
            path.to_str().unwrap(),
            Some(janus_engine::sha256::digest(b"abc")),
            &mut output,
        )
        .unwrap();
        lines.push(String::from_utf8(output).unwrap());
    }
    let expected = format!("info string Eval File sha256 {digest}\n");
    assert_eq!(lines[0], expected);
    assert_eq!(
        lines[1],
        format!(
            "{expected}info string warning: Eval File is named for sha256 000000000000, but \
             its sha256 begins ba7816bf8f01: the file is damaged or is not the network its \
             name says\n"
        )
    );
    assert_eq!(lines[2], expected);
    let refused = directory.join("network\u{85}readyok");
    std::fs::create_dir(&refused).unwrap();
    for path in [directory.join("absent.nnue"), refused] {
        let text = run_script(format!(
            "setoption name Eval File value {}\nisready\nquit\n",
            path.display()
        ));
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text:?}");
        assert!(lines[0].starts_with("info string failed to load Eval File: "));
        assert!(!lines[0].chars().any(char::is_control), "{text:?}");
        assert_eq!(lines[1], "readyok");
        assert!(!text.contains("Eval File sha256"), "{text:?}");
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

/// Used for verifying that a Stockfish network loaded through the option
/// surface is reported with its SHA-256 (`JAN-NET-005`), and Classical, which
/// has no file, is not hashed.
#[test]
#[ignore = "requires the repository Stockfish UpstreamNNUE network"]
fn fixture_model_upstream_reports_its_sha256() {
    let mut output = Vec::new();
    report_network_digest("/nonexistent.nnue", None, &mut output).unwrap();
    assert!(output.is_empty());
    let Some(network) = repository_network() else {
        return;
    };
    let text = run_script(format!(
        "setoption name Eval File value {}\nisready\nquit\n",
        network.display()
    ));
    assert!(
        text.contains(
            "info string Eval File sha256 \
             fcf986aea78a22de420ec0f0d1f4cf5b2b8497896aa678ff1e1bee5922fab113\n"
        ),
        "{text}"
    );
    assert!(!text.contains("warning: Eval File"), "{text}");
}

#[test]
#[ignore = "requires the repository Stockfish UpstreamNNUE network"]
fn fixture_model_upstream_digest_describes_the_loaded_network_after_path_replacement() {
    struct ReplaceAfterLoad {
        path: std::path::PathBuf,
        text: Vec<u8>,
        replaced: bool,
    }

    impl Write for ReplaceAfterLoad {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.text.extend_from_slice(bytes);
            if !self.replaced
                && self.text.ends_with(b"\n")
                && self.text.starts_with(b"info string loaded evaluator: ")
            {
                let replacement = self.path.with_extension("replacement");
                std::fs::write(&replacement, b"other file")?;
                std::fs::rename(replacement, &self.path)?;
                self.replaced = true;
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let Some(network) = repository_network() else {
        return;
    };
    let path = std::env::temp_dir().join(format!("janus-digest-{}.nnue", std::process::id()));
    std::fs::copy(network, &path).unwrap();
    let mut output = ReplaceAfterLoad {
        path: path.clone(),
        text: Vec::new(),
        replaced: false,
    };
    let mut state = EngineState::new();
    handle_set_option(&mut state, "Eval File", path.to_str().unwrap(), &mut output).unwrap();
    assert!(output.replaced);
    std::fs::remove_file(path).unwrap();
    let text = String::from_utf8(output.text).unwrap();
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::UpstreamNnue);
    assert!(
        text.contains("info string Eval File sha256 fcf986aea78a22de420ec0f0d1f4cf5b2b8497896aa678ff1e1bee5922fab113\n"),
        "{text}"
    );
}

/// Used for pinning the backend line's position and spelling in the
/// handshake: exactly `id name Janus` must be the first response to `uci`,
/// because harnesses read it as such, and the backend line must carry the
/// prefix `scripts/check.sh` greps for.
#[test]
fn handshake_names_the_nnue_backend_after_the_identity_lines() {
    let text = run_script("uci\nquit\n");
    let lines: Vec<&str> = text.lines().collect();

    assert_eq!(lines[0], "id name Janus", "{lines:?}");
    assert_eq!(lines[1], "id author Lennart A. Conrad");
    assert_eq!(
        lines[2],
        format!("{BACKEND_INFO_STRING_PREFIX}{UPSTREAM_NNUE_BACKEND}")
    );
    assert!(lines.contains(&"uciok"), "{lines:?}");
}

#[test]
fn handshake_advises_a_faster_tier_once_before_the_first_uciok() {
    #[cfg(target_arch = "x86_64")]
    let expected = {
        let (built, _, _) = TIER_NAMES
            .into_iter()
            .find(|(_, _, backend)| *backend == Some(UPSTREAM_NNUE_BACKEND))
            .unwrap();
        let host = fastest_cpu_tier();
        (host > built).then(|| host.to_string())
    };
    #[cfg(not(target_arch = "x86_64"))]
    let expected: Option<String> = None;

    let text = run_script("uci\nucinewgame\nuci\nquit\n");
    let prefix = "info string Faster NNUE build tier available: ";
    let mut handshakes = text.split("uciok\n");
    let first = handshakes.next().unwrap();
    let second = handshakes.next().unwrap();
    assert_eq!(
        first
            .lines()
            .filter_map(|line| line.strip_prefix(prefix))
            .collect::<Vec<_>>(),
        expected.as_deref().into_iter().collect::<Vec<_>>(),
        "{text}"
    );
    assert!(!second.contains(prefix), "{text}");
    assert_eq!(text.lines().filter(|line| *line == "uciok").count(), 2);
}

/// Used for pinning the reported backend to the four names the compile-time
/// dispatch can select, so a typo cannot silently publish an unknown build.
#[test]
fn reported_nnue_backend_is_one_of_the_dispatchable_names() {
    assert!(
        ["scalar", "avx2", "avx512", "avx512-vnni"].contains(&UPSTREAM_NNUE_BACKEND),
        "unexpected backend name {UPSTREAM_NNUE_BACKEND}"
    );
}

/// Used for verifying that a `quit` that stops a search ends the session on the
/// event that writes the search's `bestmove`, and that event is flushed too: a
/// failure to write the last answer reaches the exit status instead of being
/// discarded when the buffered standard output is dropped
/// (JAN-REVIEW-UCI35-1012).
#[test]
fn a_quit_flushes_the_bestmove_it_waited_for() {
    /// Used for recording what was flushed and for failing the flush that
    /// would carry a `bestmove`.
    struct Sink {
        /// Used for every byte written.
        bytes: Vec<u8>,
        /// Used for the length of `bytes` at the latest successful flush.
        flushed: usize,
        /// Used for refusing a flush whose pending bytes hold a `bestmove`.
        refuse_bestmove: bool,
    }
    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            let pending = String::from_utf8_lossy(&self.bytes[self.flushed..]);
            if self.refuse_bestmove && pending.contains("bestmove ") {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed fixture"));
            }
            self.flushed = self.bytes.len();
            Ok(())
        }
    }
    // `go infinite` cannot end before the `quit`, so its `bestmove` is always
    // written by the event that ends the session.
    let script = "go infinite\nquit\n";
    let mut sink = Sink {
        bytes: Vec::new(),
        flushed: 0,
        refuse_bestmove: false,
    };
    run(Cursor::new(script), &mut sink).expect("the session ends cleanly");
    let text = String::from_utf8(sink.bytes.clone()).expect("UTF-8 output");
    assert_eq!(count_bestmoves(&text), 1, "{text}");
    assert_eq!(
        sink.flushed,
        sink.bytes.len(),
        "the bestmove was left unflushed"
    );

    let mut refusing = Sink {
        bytes: Vec::new(),
        flushed: 0,
        refuse_bestmove: true,
    };
    let error = run(Cursor::new(script), &mut refusing)
        .expect_err("a bestmove that cannot be written fails the session");
    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
}

/// Used for verifying that every malformed `go` parameter must be refused by
/// name **and still answered**, leaving the position installed and the shell
/// responsive.
///
/// `TODO.md` listed absurd `go` parameters as an untested robustness hole.
/// Each case below is a distinct way a harness or a GUI can get the syntax
/// wrong: a diagnostic must name the offending field, no search runs, and the
/// shell still answers the next command. Decimal overflow and spent clocks are
/// recoverable and are covered by the tolerant-input tests.
///
/// This test originally required that **no** `bestmove` follow, and that was
/// the wrong half of the contract to enforce. UCI gives an engine no way to
/// decline a `go` other than `bestmove`, so refusing in `info string` alone
/// leaves a GUI waiting on a search that will never report -- the engine is
/// indistinguishable from hung (`FIX-20260914-630`). The refusal is now
/// `bestmove 0000`, which answers the protocol without moving, and "no search
/// ran" is asserted directly instead of by proxy.
#[test]
fn malformed_go_parameters_are_refused_by_name() {
    for (command, expected) in [
        ("go depth -1", "invalid go depth value"),
        ("go nodes 99999999999999999999x", "invalid go nodes value"),
        ("go movetime -1x", "invalid go movetime value"),
        ("go movestogo -1x", "invalid go movestogo value"),
        ("go mate -1", "invalid go mate value"),
        ("go depth abc", "invalid go depth value"),
        // A missing value is a different error from an unparseable one, and
        // both must name the field.
        ("go wtime", "go wtime expects a value"),
        ("go nodes", "go nodes expects a value"),
    ] {
        let script = format!("position startpos\n{command}\nisready\nquit\n");
        let text = run_script(script);

        assert!(
            text.contains(expected),
            "{command:?} did not report {expected:?}; got {text:?}"
        );
        assert!(
            text.contains("bestmove 0000"),
            "{command:?} left the caller with no answer to its go; got {text:?}"
        );
        assert!(
            !text.contains("info depth"),
            "{command:?} started a search it should have refused; got {text:?}"
        );
        assert_eq!(
            text.matches("bestmove").count(),
            1,
            "{command:?} answered its go more than once; got {text:?}"
        );
        assert!(
            text.contains("readyok"),
            "{command:?} left the shell unresponsive; got {text:?}"
        );
    }
}

/// Used for verifying that an unknown `go` token is skipped with a warning and
/// the rest of the line searched, as the UCI specification asks, rather than
/// refusing the whole `go` with `bestmove 0000` (`JAN-UCI-018`).
#[test]
fn unknown_go_tokens_are_ignored_with_a_warning_and_the_search_runs() {
    let staged = StagedUci::start();
    staged.send("position startpos\ngo depth 2 foo 1\n");
    staged.wait_until(Duration::from_secs(60), |text| text.contains("bestmove"));
    let text = staged.finish();
    assert!(
        text.contains("info string ignored unsupported go tokens: foo 1\n"),
        "no warning naming the skipped tokens; got {text:?}"
    );
    assert!(
        text.contains("info depth 2 "),
        "the depth limit was lost; got {text:?}"
    );
    assert!(
        !text.contains("info depth 3 "),
        "the depth limit was lost; got {text:?}"
    );
    assert_eq!(text.matches("bestmove").count(), 1, "{text:?}");
    assert!(
        !text.contains("bestmove 0000"),
        "the go was refused; got {text:?}"
    );
    assert!(!text.contains("invalid command"), "{text:?}");
}

/// Used for verifying that a clock that has run past zero is a number, not a
/// malformed command.
///
/// `wtime`, `btime`, `winc` and `binc` used to be refused when negative, and
/// three of them were pinned that way by the test above. A GUI reports an
/// overrun as a negative value and Cute Chess does exactly that for a side that
/// has just flagged — a real game at 1+0 carried `go wtime 329 btime -3`, with
/// the **opponent** out of time and Janus winning. Refusing it lost the game
/// (`FIX-20260914-647`).
///
/// Clamping here is not the silent clamp the other `go` values refuse. Those
/// refuse an absurd request where guessing would run a search nobody asked for.
/// A spent clock is not absurd and needs no guess: zero is what it means.
#[test]
fn a_negative_clock_is_read_as_a_spent_one() {
    for command in [
        // The shape that lost the game: the opponent has flagged.
        "go wtime 329 btime -3",
        // And the same for our own clock, and for the increments.
        "go wtime -3 btime 329",
        "go wtime -5 btime -5",
        "go btime -1",
        "go winc -1",
        "go wtime 100 btime 100 winc -1 binc -1",
        // Any integer is a clock, beyond `i64` in either direction too.
        "go wtime 1000 btime 18446744073709551615",
        "go wtime 329 btime -99999999999999999999",
    ] {
        let script = format!("position startpos\n{command}\nisready\nquit\n");
        let text = run_script(&script);

        assert!(
            !text.contains("info string invalid command"),
            "{command:?} was refused; got {text:?}"
        );
        let best = text
            .lines()
            .find_map(|line| line.strip_prefix("bestmove "))
            .unwrap_or_else(|| panic!("{command:?} produced no bestmove; got {text:?}"));
        assert_ne!(
            best, "0000",
            "{command:?} answered with the null move; got {text:?}"
        );
        assert!(text.contains("readyok"), "{command:?}; got {text:?}");
    }
}

/// Used for verifying that a clock or increment beyond the `i64` range on the
/// side to move itself is searched under, in either search mode, and answers
/// one legal move rather than a refusal.
///
/// The cases of the test above put such a value on the side that is not to
/// move, where no search reads it. Here `u64::MAX` milliseconds is the mover's
/// own clock or increment, so the soft and hard budgets derived from it are as
/// large as the clock arithmetic allows. `depth 1` bounds the search by itself,
/// so with input still open the `bestmove` must arrive without a `stop` or
/// `quit` to cut an endless think short.
#[test]
fn a_clock_beyond_i64_on_the_side_to_move_still_searches() {
    for mode in COMPILED_SEARCH_MODES {
        for command in [
            "go wtime 18446744073709551615 btime 1 depth 1",
            "go wtime 18446744073709551615 btime 1 movestogo 1 depth 1",
            "go wtime 18446744073709551615 winc 18446744073709551615 depth 1",
            "go wtime 1000 winc 18446744073709551615 depth 1",
        ] {
            let staged = StagedUci::start();
            staged.send(format!(
                "setoption name Search value {mode}\nposition startpos\n{command}\n"
            ));
            staged.wait_until(Duration::from_secs(30), |text| {
                complete_best_moves(text).next().is_some()
            });
            let text = staged.finish();

            assert!(
                !text.contains("info string invalid command"),
                "{mode}: {command:?} was refused; got {text:?}"
            );
            assert_eq!(
                count_bestmoves(&text),
                1,
                "{mode}: {command:?}; got {text:?}"
            );
            let best = complete_best_moves(&text)
                .next()
                .and_then(|reply| reply.split_whitespace().next())
                .unwrap();
            assert_ne!(
                best, "0000",
                "{mode}: {command:?} answered with the null move; got {text:?}"
            );
            let position = Position::start();
            let played = position.parse_uci_move(best).unwrap();
            assert!(
                position.legal_moves().contains(&played),
                "{mode}: {command:?}; got {text:?}"
            );
        }
    }
}

/// Used for verifying that a `go` that names only the opponent's clock answers
/// by itself (`JAN-TM-04`).
///
/// `go wtime 1000` with Black to move counted as a timed search, so the
/// engine waited for the search to end, but the search had no clock of its
/// own and ran to the depth cap: the move came only on `stop`. Input stays
/// open here, so only the search's own limit can produce the `bestmove`. The
/// bound is generous because a loaded host stretches any wall time; without
/// a limit no answer ever comes.
#[test]
fn a_go_naming_only_the_opponents_clock_answers_without_stop() {
    for mode in COMPILED_SEARCH_MODES {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Search value {mode}\nposition startpos moves e2e4\ngo wtime 1000\n"
        ));
        let text = staged.wait_until(Duration::from_secs(20), |text| {
            complete_best_moves(text).next().is_some()
        });
        let best = complete_best_moves(&text).next().unwrap().to_owned();
        let mut position = Position::start();
        let opening = position.parse_uci_move("e2e4").unwrap();
        position.make_move(opening).unwrap();
        let played = position.parse_uci_move(&best).unwrap();
        assert!(position.legal_moves().contains(&played), "{mode}: {text}");
        staged.finish();
    }
}

/// Used for verifying that both search modes name a move to ponder, and only a
/// legal one.
///
/// UCI gives a GUI exactly one way to learn which reply to ponder on: the
/// `ponder` token after `bestmove`. Janus advertised a `Ponder` option,
/// answered `go ponder` and `ponderhit` correctly, and **never named a move**,
/// so no GUI ever pondered against it — Cute Chess with `ponder` set sent 1,313
/// ordinary `go` commands and not one `go ponder` (`FIX-20260914-649`). With
/// the token it sends 307 in four games.
///
/// A terminal root names nothing, and neither does a variation of one move: a
/// mate in one ends the game, so there is no reply to think about.
#[test]
fn both_search_modes_name_a_move_to_ponder() {
    for mode in COMPILED_SEARCH_MODES {
        let script = format!(
            "setoption name Search value {mode}\nposition startpos\ngo nodes 20000\nisready\nquit\n"
        );
        let text = run_script(&script);
        let best = text
            .lines()
            .find(|line| line.starts_with("bestmove "))
            .unwrap_or_else(|| panic!("{mode} produced no bestmove; got {text:?}"));
        let fields: Vec<&str> = best.split_whitespace().collect();
        if fields.len() > 2 {
            assert_eq!(fields[2], "ponder", "{mode}: {best}");
            // The reply must be legal where it would be played, or a GUI that
            // ponders it sends back a position that cannot occur.
            let mut position = Position::start();
            let played = position.parse_uci_move(fields[1]).unwrap();
            position.make_move(played).unwrap();
            let replied = position.parse_uci_move(fields[3]).unwrap();
            assert!(position.legal_moves().contains(&replied), "{mode}: {best}");
        }
    }

    // A checkmated root has no move at all, so it names neither.
    let script = concat!(
        "position fen rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3\n",
        "go depth 4\n",
        "quit\n",
    );
    let text = run_script(script);
    assert!(text.contains("bestmove 0000\n"), "{text}");
    assert!(!text.contains("ponder"), "{text}");
}

/// Used for verifying that a rejected `position` must stop the next search, not
/// leave the previous board in place for it.
///
/// This was a real hole, and it is `FIX-20260913-586`'s shape one layer up: the
/// engine reported `info string invalid position: ...` and then searched **the
/// position it already had**, answering a `go` with a move belonging to a board
/// that is not in front of the operator. In a game that move is illegal and the
/// game is lost; in a match it is a result measured against the wrong position.
/// An `info string` nobody reads is not a failure.
#[test]
fn a_rejected_position_refuses_the_next_search() {
    // A distinctive board whose best move cannot be confused with a start
    // position move, so a stale search is visible in the answer itself.
    let installed = "position fen 7k/8/8/8/8/8/8/R6K w - - 0 1";
    for (rejected, reported) in [
        ("position fen total garbage here", "FEN must have"),
        // A valid FEN followed by anything but `moves` (`JAN-UCI-024`).
        (
            "position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 extra junk",
            "four to six fields",
        ),
        ("position startpos moves e2e9", "invalid square"),
        ("position startpos moves zzzz", "invalid"),
        ("position fen 8/8/8/8/8/8/8/8 w - - 0 1", "king"),
    ] {
        let script = format!(
            "{installed}
{rejected}
go movetime 50
isready
quit
"
        );
        let text = run_script(&script);

        assert!(
            text.contains("info string invalid position") && text.contains(reported),
            "{rejected:?} did not name the fault; got {text:?}"
        );
        assert!(
            text.contains("bestmove 0000"),
            "{rejected:?} did not refuse the search; got {text:?}"
        );
        assert!(
            !text.contains("bestmove a1"),
            "{rejected:?} answered from the position it already had; got {text:?}"
        );
        assert!(
            text.contains("readyok"),
            "{rejected:?} left the shell unresponsive; got {text:?}"
        );
    }
}

/// Used for verifying that a malformed later root list produces one null answer
/// and preserves readiness.
#[test]
fn empty_repeated_searchmoves_refuses_the_search_without_ending_the_session() {
    for request in [
        "go searchmoves e2e4 searchmoves",
        "go searchmoves e2e4 searchmoves depth 1",
        "go searchmoves e2e4 searchmoves searchmoves d2d4 depth 1",
    ] {
        let text = run_script(format!("position startpos\n{request}\nisready\nquit\n"));
        assert!(
            text.contains(
                "info string invalid command: go searchmoves expects at least one move\n"
            ),
            "{request}: {text}"
        );
        assert_eq!(count_bestmoves(&text), 1, "{request}: {text}");
        assert!(text.contains("bestmove 0000\n"), "{request}: {text}");
        assert_eq!(text.matches("readyok\n").count(), 1, "{request}: {text}");
    }
}

/// Used for verifying that unsupported mate targets answer once without
/// poisoning later MCTS or alpha-beta work.
#[cfg(feature = "mcts")]
#[test]
fn mcts_mate_refusals_preserve_readiness_and_later_searches() {
    let staged = StagedUci::start();
    staged.send("setoption name Search value MCTS\nposition startpos\n");
    for (index, request) in ["go mate 0", "go ponder mate 1", "go nodes 8 mate 2"]
        .iter()
        .enumerate()
    {
        staged.send(format!("{request}\nisready\n"));
        let refused = staged.wait_until(EVENT_WAIT, |text| {
            count_bestmoves(text) == index + 1
                && text.lines().filter(|line| *line == "readyok").count() == index + 1
        });
        assert_eq!(
            refused.matches("bestmove 0000\n").count(),
            index + 1,
            "{refused}"
        );
        assert_eq!(
            refused.matches("invalid go mate:").count(),
            index + 1,
            "{refused}"
        );
        assert!(!refused.contains("info depth "), "{refused}");
    }
    for (index, request) in [
        "go nodes 16\n",
        "setoption name Search value AlphaBeta\ngo mate 0 nodes 1\n",
    ]
    .iter()
    .enumerate()
    {
        staged.send(request);
        let recovered = staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == index + 4);
        assert_eq!(
            recovered.matches("bestmove 0000\n").count(),
            3,
            "{recovered}"
        );
    }
    let finished = staged.finish();
    assert_eq!(count_bestmoves(&finished), 5, "{finished}");
}

/// Used for verifying that syntax failures refuse stale-board searches and a
/// later valid position recovers.
#[test]
fn syntax_rejected_position_refuses_search_until_a_valid_update() {
    for rejected in [
        "position startpos garbage",
        "position fen",
        "position startpo",
    ] {
        let staged = StagedUci::start();
        staged.send(format!(
            "position fen 7k/8/8/8/8/8/8/R6K w - - 0 1\n{rejected}\ngo depth 1\nisready\n"
        ));
        let refused = staged.wait_until(EVENT_WAIT, |text| {
            text.contains("readyok\n") && text.contains("bestmove ")
        });
        assert!(
            refused.contains("info string invalid command:"),
            "{refused}"
        );
        assert!(refused.contains("bestmove 0000\n"), "{rejected}: {refused}");
        assert_eq!(refused.matches("bestmove ").count(), 1, "{refused}");
        assert!(!refused.contains("info depth "), "{refused}");

        staged.send("position fen 7k/8/5KQ1/8/8/8/8/8 w - - 0 1\ngo depth 1\nisready\n");
        let recovered = staged.wait_until(EVENT_WAIT, |text| {
            text.matches("bestmove ").count() == 2
                && text.lines().filter(|line| *line == "readyok").count() == 2
        });
        assert_eq!(
            recovered.matches("bestmove 0000\n").count(),
            1,
            "{recovered}"
        );
        assert!(recovered.contains("info depth 1 "), "{recovered}");
        staged.finish();
    }
}

/// Used for verifying that an option refusal must survive a `position`, and a
/// position refusal must survive a `setoption`.
///
/// The two refusal states have separate recovery commands. A valid position
/// must not hide a mistyped evaluator, and valid resource settings must not
/// excuse an illegal replay move.
#[test]
fn a_refusal_is_cleared_only_by_the_kind_of_command_that_caused_it() {
    // An accepted position does not excuse a refused option.
    let script = concat!(
        "setoption name Eval value ClassicalTypo\n",
        "position startpos\n",
        "go depth 4\n",
        "isready\n",
        "quit\n",
    );
    let text = run_script(script);
    assert!(
        text.contains("bestmove 0000") && !text.contains("info depth"),
        "an accepted position cleared an option refusal; got {text:?}"
    );

    // And an accepted option does not excuse a refused position.
    let script = concat!(
        "position startpos moves e2e9\n",
        "setoption name MultiPV value 1\n",
        "go depth 4\n",
        "isready\n",
        "quit\n",
    );
    let text = run_script(script);
    assert!(
        text.contains("bestmove 0000") && !text.contains("info depth"),
        "an accepted option cleared a position refusal; got {text:?}"
    );
}
