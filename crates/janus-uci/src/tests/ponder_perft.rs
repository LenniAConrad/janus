//! Stop, ponderhit and developer-perft job lifecycle checks.

use super::{
    count_bestmoves, info_nodes, run_script, StagedUci, COMPILED_SEARCH_MODES, EVENT_WAIT,
};
use crate::commands::handle_idle_command;
use crate::coordinator::{coordinator_channel, release_deferred_completion, transition_ponderhit};
use crate::protocol::{Command, GoOptions};
use crate::state::{ActiveJob, CoordinatorEvent, EngineState};
use janus_core::{Position, MAX_PERFT_DEPTH};
use std::time::{Duration, Instant};

#[test]
fn skipped_leading_tokens_are_reported() {
    assert_eq!(
        run_script("joho\tmore isready\nquit\n"),
        "info string ignored unknown tokens before isready: joho more\nreadyok\n",
    );
}

#[test]
fn prefixed_quit_does_not_end_the_session() {
    for command in [
        b"help quit".to_vec(),
        b"help quit \xff".to_vec(),
        format!("help quit {}", "x".repeat(crate::protocol::MAX_LINE_BYTES)).into_bytes(),
    ] {
        let mut script = command;
        script.extend_from_slice(b"\nisready\ngo nodes 1\n");
        let text = run_script(script);
        assert!(text.contains("readyok\n"), "{text}");
        assert_eq!(count_bestmoves(&text), 1, "{text}");
        assert!(!text.contains("bestmove 0000"), "{text}");
    }
}

#[test]
fn deferred_input_diagnostics_follow_the_previous_search() {
    let text = run_script(
        b"setoption name Eval value Classical\ngo movetime 100\nnoise go depth 1\nuci \xff\n",
    );
    let bestmove = text.find("bestmove ").unwrap();
    let prefix = text
        .find("info string ignored unknown tokens before go: noise")
        .unwrap();
    let refusal = text
        .find("info string invalid command: UCI input line is not UTF-8")
        .unwrap();
    let reply = text.find("uciok").unwrap();
    assert!(
        bestmove < prefix && prefix < refusal && refusal < reply,
        "{text}"
    );
    assert_eq!(count_bestmoves(&text), 2, "{text}");
}

#[test]
fn malformed_perft_owes_no_bestmove() {
    for (command, diagnostic) in [
        (b"go perft -1".to_vec(), "invalid go perft depth"),
        (
            b"noise go perft 2 stockfish extra".to_vec(),
            "go perft expects <depth> [detail|divide|stockfish]",
        ),
        (b"go perft 1 \xff".to_vec(), "not UTF-8"),
        (
            format!("go perft 1 {}", "x".repeat(crate::protocol::MAX_LINE_BYTES)).into_bytes(),
            "exceeds 131072 bytes",
        ),
    ] {
        let mut script = command;
        script.extend_from_slice(b"\nisready\nquit\n");
        let text = run_script(script);
        assert!(text.contains(diagnostic), "{text}");
        assert!(text.ends_with("readyok\n"), "{text}");
        assert_eq!(count_bestmoves(&text), 0, "{text}");
    }
}

#[test]
fn malformed_perft_reports_after_the_previous_search() {
    let text = run_script("setoption name Eval value Classical\ngo movetime 100\ngo perft -1\n");
    let bestmove = text.find("bestmove ").unwrap();
    let refusal = text
        .find("info string invalid command: invalid go perft depth")
        .unwrap();
    assert!(bestmove < refusal, "{text}");
    assert_eq!(count_bestmoves(&text), 1, "{text}");
}

/// Used for verifying that `register` is a silent no-op (`JAN-UCI-10`).
#[test]
fn register_is_silent() {
    assert_eq!(run_script("register later\nisready\nquit\n"), "readyok\n");
}

/// Used for verifying that `stop` with no search running, and a repeated
/// `stop` after a search has answered, print nothing: a GUI that sends them
/// must never read a stray `bestmove` (`JAN-UCI-026`).
#[test]
fn stop_without_a_running_search_prints_no_bestmove() {
    let staged = StagedUci::start();
    staged.send("stop\nstop\nisready\n");
    let idle = staged.wait_until(Duration::from_secs(5), |text| text.contains("readyok"));
    assert_eq!(count_bestmoves(&idle), 0, "{idle}");

    staged.send("position startpos\ngo depth 2\n");
    staged.wait_until(Duration::from_secs(10), |text| text.contains("bestmove "));
    staged.send("stop\nstop\nisready\n");
    staged.wait_until(Duration::from_secs(5), |text| {
        text.matches("readyok").count() == 2
    });
    let text = staged.finish();
    assert_eq!(count_bestmoves(&text), 1, "{text}");
}

/// Used for verifying that a `stop` queued behind a second `go` terminates
/// that second search as well, producing both bestmoves without
/// deadlocking the shell.
#[test]
fn stop_after_queued_go_reaches_that_search_without_deadlock() {
    let staged = StagedUci::start();
    staged
        .send("position startpos\ngo infinite\nposition startpos moves e2e4\ngo infinite\nstop\n");
    staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 2);
    let text = staged.finish();
    assert_eq!(count_bestmoves(&text), 2, "{text}");
}

/// Used for verifying that a depth-limited ponder search which finishes its
/// work withholds the bestmove until `ponderhit`, that a duplicate
/// `ponderhit` does not release a second bestmove, and that the reply is
/// never the null move.
///
/// The limit is `depth 1` rather than `nodes 1`: one node cannot finish an
/// iteration, so it reports no `info depth` line to wait for (JAN-UCI-007).
#[test]
fn completed_ponder_waits_for_hit_and_releases_exactly_once() {
    let staged = StagedUci::start();
    staged.send("position startpos\ngo ponder depth 1\nisready\n");
    let before_hit = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("readyok\n") && text.lines().any(|line| info_nodes(line).is_some())
    });
    assert!(!before_hit.contains("bestmove "), "{before_hit}");

    staged.send("ponderhit\nponderhit\n");
    staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove "));
    let text = staged.finish();
    assert_eq!(count_bestmoves(&text), 1, "{text}");
    assert!(!text.contains("bestmove 0000"), "{text}");
}

/// Used for verifying that `ponderhit` converts a clocked alpha-beta ponder
/// into a live timed search without discarding completed work: the final
/// node count is at least the count reported while pondering.
#[test]
fn alpha_beta_ponderhit_starts_the_live_clock_without_losing_work() {
    let staged = StagedUci::start();
    staged.send("setoption name Ponder value true\nposition startpos\ngo ponder wtime 1000 btime 1000\nisready\n");
    let before_hit = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("readyok\n") && text.lines().any(|line| info_nodes(line).is_some())
    });
    assert!(!before_hit.contains("bestmove "), "{before_hit}");
    let ponder_nodes = before_hit
        .lines()
        .filter_map(info_nodes)
        .max()
        .expect("ponder reports completed work");

    staged.send("ponderhit\n");
    let after_hit = staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove "));
    let final_nodes = after_hit
        .lines()
        .filter_map(info_nodes)
        .next_back()
        .expect("live search reports final work");
    assert!(final_nodes >= ponder_nodes, "{after_hit}");
    staged.finish();
}

/// Used for verifying that `ponderhit` activates a timed MCTS ponder
/// restricted by `searchmoves`, which then emits search info and the
/// whitelisted bestmove.
#[cfg(feature = "mcts")]
#[test]
fn mcts_ponderhit_activates_between_complete_predictions() {
    let staged = StagedUci::start();
    staged.send("setoption name Search value MCTS\nposition startpos\ngo searchmoves e2e4 ponder movetime 25\nisready\n");
    let before_hit = staged.wait_until(EVENT_WAIT, |text| text.contains("readyok\n"));
    assert!(!before_hit.contains("bestmove "), "{before_hit}");

    staged.send("ponderhit\n");
    let after_hit = staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove e2e4"));
    assert!(after_hit.contains("info depth "), "{after_hit}");
    assert!(after_hit.contains("bestmove e2e4"), "{after_hit}");
    staged.finish();
}

/// Used for verifying that a `go ponder` without limits keeps searching
/// after `ponderhit` — still answering `isready` — and only releases its
/// single bestmove on `stop`.
#[test]
fn unbounded_ponder_still_requires_stop_after_ponderhit() {
    let staged = StagedUci::start();
    staged.send("position startpos\ngo ponder\nisready\n");
    staged.wait_until(EVENT_WAIT, |text| {
        text.contains("readyok\n") && text.contains("info depth ")
    });
    staged.send("ponderhit\nisready\n");
    let after_hit = staged.wait_until(EVENT_WAIT, |text| {
        text.lines().filter(|line| *line == "readyok").count() == 2
    });
    assert!(!after_hit.contains("bestmove "), "{after_hit}");

    staged.send("stop\n");
    staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove "));
    assert_eq!(count_bestmoves(&staged.finish()), 1);
}

/// Used for verifying that a ponder clock too large for the live clock's
/// nanosecond range keeps searching after `ponderhit`, as a very long clock
/// does, until `stop` releases its one move, in every compiled search mode.
/// The budgets of `wtime 1000000000000000` at the default thirty-move horizon,
/// and of `wtime 100000000000000 movestogo 1`, exceed what `u64` nanoseconds
/// hold; the clock refused to activate on them, so the search stopped the
/// moment `ponderhit` arrived and answered at once.
#[test]
fn a_huge_ponder_clock_keeps_searching_after_ponderhit() {
    for mode in COMPILED_SEARCH_MODES {
        for clock in [
            "wtime 1000000000000000 btime 1000000000000000",
            "wtime 100000000000000 btime 100000000000000 movestogo 1",
        ] {
            let label = format!("{mode}, {clock}");
            let staged = StagedUci::start();
            staged.send(format!(
                "setoption name Search value {mode}\nposition startpos\n\
                 go ponder {clock}\nisready\n"
            ));
            staged.wait_until(EVENT_WAIT, |text| text.contains("readyok\n"));
            staged.send("ponderhit\nisready\n");
            let after_hit = staged.wait_until(EVENT_WAIT, |text| {
                text.lines().filter(|line| *line == "readyok").count() == 2
            });
            assert!(
                !after_hit.contains("activation failed"),
                "{label}: {after_hit}"
            );
            assert!(!after_hit.contains("bestmove "), "{label}: {after_hit}");

            staged.send("stop\n");
            staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove "));
            let text = staged.finish();
            assert_eq!(count_bestmoves(&text), 1, "{label}: {text}");
            assert!(!text.contains("bestmove 0000"), "{label}: {text}");
        }
    }
}

/// Used for verifying that an already retained unbounded result still needs
/// stop after ponderhit.
#[test]
fn completed_unbounded_ponder_waits_for_stop_and_releases_once() {
    let mut state = EngineState::new();
    state.position = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1").unwrap();
    let (sender, receiver) = coordinator_channel();
    let mut next_search_id = 1;
    let mut output = Vec::new();
    let mut active = handle_idle_command(
        Command::Go(GoOptions {
            ponder: true,
            ..GoOptions::default()
        }),
        &mut state,
        &sender,
        &mut next_search_id,
        &mut output,
    )
    .unwrap();
    let completion = loop {
        match receiver.recv_timeout(EVENT_WAIT).unwrap() {
            CoordinatorEvent::SearchFinished { search, .. } => break search,
            CoordinatorEvent::AlphaBetaInfo { .. } | CoordinatorEvent::AlphaBetaProgress { .. } => {
            }
            _ => panic!("unexpected worker event"),
        }
    };
    let search = active.as_mut().and_then(ActiveJob::search_mut).unwrap();
    assert!(search.defer_until_stop);
    assert!(!search.release_requested);
    // Deliver completion before ponderhit without depending on thread scheduling.
    search.completion = Some(completion);
    assert_eq!(transition_ponderhit(search, Instant::now()), (true, false));
    assert!(!search.release_requested);
    assert!(!release_deferred_completion(&mut active, &mut state, &mut output).unwrap());
    assert_eq!(
        transition_ponderhit(
            active.as_mut().and_then(ActiveJob::search_mut).unwrap(),
            Instant::now()
        ),
        (false, false)
    );
    assert!(!release_deferred_completion(&mut active, &mut state, &mut output).unwrap());
    assert!(handle_idle_command(
        Command::IsReady,
        &mut state,
        &sender,
        &mut next_search_id,
        &mut output,
    )
    .unwrap()
    .is_none());
    let before_stop = String::from_utf8(output.clone()).unwrap();
    assert!(before_stop.contains("readyok\n"), "{before_stop}");
    assert!(!before_stop.contains("bestmove "), "{before_stop}");
    active.as_mut().unwrap().request_stop();
    assert!(release_deferred_completion(&mut active, &mut state, &mut output).unwrap());
    assert!(active.is_none());
    assert!(!release_deferred_completion(&mut active, &mut state, &mut output).unwrap());
    let text = String::from_utf8(output).unwrap();
    assert_eq!(text.matches("bestmove ").count(), 1, "{text}");
    assert!(!text.contains("bestmove 0000"), "{text}");
}

/// Used for verifying that every ponder shutdown path — `stop` then
/// `quit`, direct `quit`, and bare end of input — emits exactly one final
/// bestmove that is never the null move.
#[test]
fn ponder_shutdown_paths_emit_one_final_move() {
    for commands in [
        "position startpos\ngo ponder\nstop\nquit\n",
        "position startpos\ngo ponder\nquit\n",
        "position startpos\ngo ponder\n",
    ] {
        let text = run_script(commands);
        assert_eq!(count_bestmoves(&text), 1, "{text}");
        assert!(!text.contains("bestmove 0000"), "{text}");
    }
}

/// Used for verifying that `go perft` in detail format reports the FEN,
/// root status, depth, all seven exact counters for the start position at
/// depth 3, timing fields, and a completion line, while never emitting a
/// bestmove.
#[test]
fn perft_detail_reports_exact_counters_without_a_bestmove() {
    let staged = StagedUci::start();
    staged.send("position startpos\ngo perft 3\n");
    let text = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("info string perft complete\n")
    });
    assert!(text.contains(&format!(
        "info string perft fen {}\n",
        janus_core::START_FEN
    )));
    assert!(text.contains("info string perft root normal\n"));
    assert!(text.contains("info string perft depth 3\n"));
    assert!(text.contains("info string perft nodes 8902\n"));
    assert!(text.contains("info string perft captures 34\n"));
    assert!(text.contains("info string perft en_passant 0\n"));
    assert!(text.contains("info string perft castles 0\n"));
    assert!(text.contains("info string perft promotions 0\n"));
    assert!(text.contains("info string perft checks 12\n"));
    assert!(text.contains("info string perft checkmates 0\n"));
    assert!(text.contains("info string perft time_ms "));
    assert!(text.contains("info string perft nps "));
    assert!(!text.contains("bestmove "));
    staged.finish();
}

/// Used for verifying that `go perft` in divide format prints one
/// all-counter row per root move in sorted order, a checked total, and a
/// summary line, while never emitting a bestmove.
#[test]
fn perft_divide_prints_deterministic_rows_and_checked_total() {
    let staged = StagedUci::start();
    staged.send("position startpos\ngo perft 2 divide\n");
    let text = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("info string perft complete\n")
    });
    let rows: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("info string perft divide "))
        .collect();
    assert_eq!(rows.len(), 20, "{text}");
    assert!(rows.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
    assert!(rows.iter().all(|line| {
        line.ends_with(
            "nodes 20 captures 0 en_passant 0 castles 0 promotions 0 checks 0 checkmates 0",
        )
    }));
    assert!(text.contains(
        "info string perft total nodes 400 captures 0 en_passant 0 castles 0 promotions 0 checks 0 checkmates 0\n"
    ));
    assert!(text.contains("info string perft summary depth 2 moves 20 nodes 400 time_ms "));
    assert!(!text.contains("bestmove "));
    staged.finish();
}

/// Used for verifying that the Stockfish perft format emits sorted
/// node-only rows and a `Nodes searched:` total, renders castling in
/// Chess960 king-takes-rook notation when `UCI_Chess960` is enabled, and
/// omits both the `info string perft` shape and any bestmove.
#[test]
fn stockfish_perft_uses_node_only_shape_and_chess960_move_text() {
    let staged = StagedUci::start();
    staged.send("setoption name UCI_Chess960 value true\nposition fen 4k3/8/8/8/8/8/8/R1K4R w HA - 0 1\ngo perft 1 stockfish\n");
    let text = staged.wait_until(EVENT_WAIT, |text| text.contains("Nodes searched: 26\n"));
    let rows: Vec<&str> = text
        .lines()
        .filter(|line| !line.starts_with("Nodes searched:") && line.contains(": "))
        .collect();
    assert_eq!(rows.len(), 26, "{text}");
    assert!(rows.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
    assert!(rows.contains(&"c1a1: 1"), "{text}");
    assert!(rows.contains(&"c1h1: 1"), "{text}");
    assert!(!text.contains("info string perft"), "{text}");
    assert!(!text.contains("bestmove "), "{text}");
    staged.finish();
}

/// Used for verifying that depth-zero, in-check, checkmate, and stalemate
/// roots report the expected root status and node totals under the bounded
/// perft contract, completing without a bestmove.
#[test]
fn perft_depth_zero_and_terminal_roots_follow_the_bounded_contract() {
    for (fen, depth, status, nodes) in [
        (janus_core::START_FEN, 0, "normal", 1),
        ("4r2k/8/8/8/8/8/8/4K3 w - - 0 1", 1, "check", 4),
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", 2, "checkmate", 0),
        ("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", 2, "stalemate", 0),
    ] {
        let staged = StagedUci::start();
        staged.send(format!("position fen {fen}\ngo perft {depth} detail\n"));
        let text = staged.wait_until(EVENT_WAIT, |text| {
            text.contains("info string perft complete\n")
        });
        assert!(
            text.contains(&format!("info string perft root {status}\n")),
            "{text}"
        );
        assert!(
            text.contains(&format!("info string perft nodes {nodes}\n")),
            "{text}"
        );
        assert!(text.contains("info string perft complete\n"), "{text}");
        assert!(!text.contains("bestmove "), "{text}");
        staged.finish();
    }
}

/// Used for refusing stale-board perft results after either syntax or legal
/// replay rejection, and recovering with a valid position independently of
/// evaluator configuration.
#[test]
fn perft_refuses_rejected_positions_and_recovers_without_an_evaluator() {
    for (rejected, format) in [
        ("position fen", "detail"),
        ("position startpos moves e2e5", "divide"),
        ("position fen not-a-fen", "stockfish"),
    ] {
        let staged = StagedUci::start();
        staged.send(format!(
            "position startpos\n{rejected}\ngo perft 1 {format}\n"
        ));
        let text = staged.wait_until(EVENT_WAIT, |text| {
            text.contains("info string perft refused: position was rejected")
                || text.contains("info string perft complete\n")
                || text.contains("Nodes searched:")
        });
        assert!(
            text.contains("info string perft refused: position was rejected"),
            "{text}"
        );
        assert!(!text.contains("info string perft nodes "), "{text}");
        assert!(!text.contains("info string perft total "), "{text}");
        assert!(!text.contains("Nodes searched:"), "{text}");

        staged.send(format!(
            "setoption name Eval value UpstreamNNUE\n\
             position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\n\
             go perft 1 {format}\n"
        ));
        let recovered = staged.wait_until(EVENT_WAIT, |text| {
            text.contains("info string perft complete\n") || text.contains("Nodes searched: 0")
        });
        let expected = match format {
            "detail" => "info string perft nodes 0\n",
            "divide" => "info string perft total nodes 0 ",
            _ => "Nodes searched: 0",
        };
        assert!(recovered.contains(expected), "{recovered}");
        assert!(!recovered.contains("bestmove "), "{recovered}");
        staged.finish();
    }
}

/// Used for verifying that excessive depth and a parallel configuration are
/// refused before a perft worker starts.
#[test]
fn perft_rejects_excess_depth_and_parallel_configuration() {
    let text = run_script(
        format!(
            "go perft {} detail\nsetoption name Threads value 2\ngo perft 1 stockfish\nquit\n",
            MAX_PERFT_DEPTH + 1
        )
        .into_bytes(),
    );
    assert!(text.contains(&format!(
        "info string invalid go perft depth: {} (expected 0..={MAX_PERFT_DEPTH})\n",
        MAX_PERFT_DEPTH + 1
    )));
    assert!(text.contains("info string go perft requires Threads=1 (configured 2)\n"));
    assert!(!text.contains("Nodes searched:"));
    assert!(!text.contains("bestmove "));
}

/// Used for verifying that a long perft keeps `isready` responsive, that
/// `stop` cancels it with a single "no complete totals" diagnostic and no
/// partial counters, and that a subsequent search still returns its
/// bestmove.
#[test]
fn perft_isready_stop_and_subsequent_search_remain_responsive() {
    let staged = StagedUci::start();
    staged.send("position startpos moves e2e4\ngo perft 12 detail\nisready\n");
    let ready = staged.wait_until(EVENT_WAIT, |text| text.contains("readyok\n"));
    assert!(!ready.contains("info string perft complete"), "{ready}");
    staged.send("stop\n");
    let cancelled = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("info string perft cancelled; no complete totals\n")
    });
    assert!(!cancelled.contains("bestmove "), "{cancelled}");
    assert!(
        !cancelled.contains("info string perft nodes "),
        "{cancelled}"
    );

    staged.send("go searchmoves e7e5 nodes 1\n");
    staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove e7e5\n"));
    let final_text = staged.finish();
    assert_eq!(
        final_text
            .lines()
            .filter(|line| *line == "info string perft cancelled; no complete totals")
            .count(),
        1,
        "{final_text}"
    );
    assert_eq!(count_bestmoves(&final_text), 1, "{final_text}");
}

/// Used for verifying that explicit quit cancels a running perft and prints
/// the cancellation diagnostic without complete totals or a bestmove.
#[test]
fn perft_quit_cancels_without_complete_totals_or_bestmove() {
    for format in ["divide", "stockfish"] {
        let text = run_script(format!("position startpos\ngo perft 12 {format}\nquit\n"));
        assert!(
            text.contains("info string perft cancelled; no complete totals\n"),
            "{text}"
        );
        assert!(!text.contains("info string perft complete"), "{text}");
        assert!(!text.contains("Nodes searched:"), "{text}");
        assert!(!text.contains("bestmove "), "{text}");
    }
}
