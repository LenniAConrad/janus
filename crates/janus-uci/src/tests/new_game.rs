//! `ucinewgame` and `Clear Hash` leave nothing of an earlier game behind: a
//! fixed-node search after either one reports exactly what a fresh session
//! reports for the same search (JAN-UCI-025).
//!
//! Both commands invalidate transposition entries, correction history and
//! cached scores while retaining reusable storage. A control search without
//! either command must differ, so the comparison cannot pass merely because
//! the first game left nothing behind.

use super::{
    complete_best_moves, count_bestmoves, repository_network, run_script, without_timing,
    StagedUci, COMPILED_SEARCH_MODES, EVENT_WAIT,
};
use janus_core::Position;
use std::time::Duration;

/// Used for the middlegame both games search: open lines and captures enough that
/// the transposition table and the correction history fill within the budget.
const POSITION: &str =
    "position fen r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 8\n";

/// Used for the fixed-node search both games run, small enough for a debug build.
const SEARCH: &str = "go nodes 20000\n";

/// Used for running searches one after another in one session, each started
/// only after the previous one has answered, so no command cuts a search
/// short.
///
/// # Arguments
///
/// * `setup` - commands sent once before the first search, newline-terminated
/// * `searches` - command blocks, each ending in exactly one `go`
///
/// # Returns
///
/// For each search, its completed-iteration `info` lines without `time` and
/// `nps`, then its `bestmove` line. Progress lines, which only the clock
/// triggers, are left out.
///
/// # Panics
///
/// Panics when a search does not answer within two minutes or the shell
/// fails.
fn search_transcripts(setup: &str, searches: &[String]) -> Vec<String> {
    let staged = StagedUci::start();
    staged.send(setup);
    for (index, block) in searches.iter().enumerate() {
        staged.send(block);
        staged.wait_until(Duration::from_secs(120), |text| {
            complete_best_moves(text).count() == index + 1
        });
    }
    let text = staged.finish();
    let mut transcripts = vec![String::new()];
    for line in text.lines() {
        if line.starts_with("info depth ") && line.contains(" pv ") {
            let current = transcripts.last_mut().expect("one transcript is open");
            current.push_str(&without_timing(line));
            current.push('\n');
        } else if line.starts_with("bestmove ") {
            let current = transcripts.last_mut().expect("one transcript is open");
            current.push_str(line);
            current.push('\n');
            transcripts.push(String::new());
        }
    }
    transcripts.pop();
    assert_eq!(transcripts.len(), searches.len(), "{text}");
    transcripts
}

#[test]
fn unchanged_resource_options_preserve_warm_searches() {
    let search = "position startpos\ngo depth 8\n".to_owned();
    let control = search_transcripts("", &[search.clone(), search.clone(), search.clone()]);
    assert_ne!(control[0], control[1], "fixture must expose a cold table");
    let mut failures = Vec::new();
    for option in [
        "Threads value 1",
        "Hash value 32",
        "Eval value Auto",
        "SyzygyProbeDepth value 4",
        "SyzygyProbeLimit value 7",
        "Syzygy50MoveRule value true",
        "SyzygyPath value <empty>",
        "SyzygyProbeDepth value 5",
        "SyzygyProbeLimit value 6",
        "Syzygy50MoveRule value false",
        "Eval value Classical",
    ] {
        let last = format!("setoption name {option}\nisready\n{search}");
        let actual = search_transcripts("", &[search.clone(), search.clone(), last]);
        if actual[2] != control[2] {
            failures.push(format!(
                "{option}:\nexpected {}\nactual {}",
                control[2], actual[2]
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn unchanged_syzygy_options_preserve_warm_searches_with_a_registry() {
    let directory =
        std::env::temp_dir().join(format!("janus-warm-registry-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let setup = format!("setoption name SyzygyPath value {}\n", directory.display());
    let search = "position startpos\ngo depth 8\n".to_owned();
    let control = search_transcripts(&setup, &[search.clone(), search.clone(), search.clone()]);
    assert_ne!(control[0], control[1]);
    for option in [
        "SyzygyProbeDepth value 4",
        "SyzygyProbeLimit value 7",
        "Syzygy50MoveRule value true",
    ] {
        let last = format!("setoption name {option}\nisready\n{search}");
        let actual = search_transcripts(&setup, &[search.clone(), search.clone(), last]);
        assert_eq!(actual[2], control[2], "{option}");
    }
    std::fs::remove_dir(&directory).unwrap();
}

/// Used for checking one configuration: the second of two identical searches
/// matches a fresh session's after `ucinewgame` and after `Clear Hash`, and
/// differs from it when neither is sent.
///
/// # Arguments
///
/// * `context` - label naming the configuration in failures
/// * `setup` - option commands that select the configuration
///
/// # Panics
///
/// Panics when a reset search differs from the fresh one, or when the
/// control search does not.
fn assert_reset_matches_a_fresh_session(context: &str, setup: &str) {
    let first_game = format!("{POSITION}{SEARCH}");
    let fresh = search_transcripts(setup, std::slice::from_ref(&first_game)).remove(0);
    assert!(
        fresh.lines().count() > 1,
        "{context}: no completed iteration:\n{fresh}"
    );
    for reset in ["ucinewgame\n", "setoption name Clear Hash\n"] {
        let second = format!("{reset}{POSITION}{SEARCH}");
        let after = search_transcripts(setup, &[first_game.clone(), second]).remove(1);
        assert_eq!(
            after, fresh,
            "{context}: search after {reset:?} differs from a fresh session"
        );
    }
    let control = search_transcripts(setup, &[first_game.clone(), first_game]).remove(1);
    assert_ne!(
        control, fresh,
        "{context}: the control search without a reset matched a fresh session, so this \
         test could not see a leftover table"
    );
}

/// Used for pinning JAN-UCI-025 for alpha-beta with the default evaluator.
#[test]
fn ucinewgame_and_clear_hash_restore_a_fresh_alpha_beta_search() {
    assert_reset_matches_a_fresh_session(
        "AlphaBeta",
        "setoption name Search value AlphaBeta\nsetoption name Threads value 1\n",
    );
}

/// Used for pinning JAN-UCI-025 for MCTS with the default evaluator.
///
/// Every MCTS search grows a new tree from the root today, so nothing of the
/// first game reaches the second even without a reset, and there is no
/// control. A tree kept between moves would have to be dropped by both
/// commands, and this test would then fail if it were not.
#[cfg(feature = "mcts")]
#[test]
fn ucinewgame_and_clear_hash_restore_a_fresh_mcts_search() {
    let setup = "setoption name Search value MCTS\nsetoption name Threads value 1\n";
    let first_game = format!("{POSITION}go nodes 400\n");
    let fresh = search_transcripts(setup, std::slice::from_ref(&first_game)).remove(0);
    assert!(fresh.lines().count() > 1, "MCTS: no info line:\n{fresh}");
    for reset in ["ucinewgame\n", "setoption name Clear Hash\n"] {
        let second = format!("{reset}{first_game}");
        let after = search_transcripts(setup, &[first_game.clone(), second]).remove(1);
        assert_eq!(
            after, fresh,
            "MCTS: search after {reset:?} differs from a fresh session"
        );
    }
}

/// Used for pinning JAN-UCI-025 for alpha-beta with the repository network,
/// whose evaluator keeps a score cache across searches.
#[test]
#[ignore = "requires the repository Stockfish UpstreamNNUE network"]
fn fixture_model_upstream_ucinewgame_and_clear_hash_restore_a_fresh_search() {
    let Some(network) = repository_network() else {
        return;
    };
    assert_reset_matches_a_fresh_session(
        "UpstreamNNUE",
        &format!(
            "setoption name Search value AlphaBeta\nsetoption name Threads value 1\n\
             setoption name Eval File value {}\nsetoption name Eval value UpstreamNNUE\n",
            network.display()
        ),
    );
}

/// Used for verifying that a new game installs a known starting board,
/// recovering search, eval and perft after both parser and legal-replay
/// rejection in either position dialect.
#[test]
fn ucinewgame_recovers_after_a_rejected_position() {
    for mode in COMPILED_SEARCH_MODES {
        for chess960 in [false, true] {
            for rejected in ["position fen", "position startpos moves e2e5"] {
                let staged = StagedUci::start();
                staged.send(format!(
                    "setoption name Hash value 1\nsetoption name Eval value Classical\n\
                     setoption name Search value {mode}\n\
                     setoption name UCI_Chess960 value {chess960}\n\
                     position startpos moves e2e4 e7e5\n{rejected}\ngo nodes 32\n"
                ));
                staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 1);
                staged.send("ucinewgame\nd\neval\ngo nodes 32\n");
                staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 2);
                staged.send("go perft 1 detail\n");
                staged.wait_until(EVENT_WAIT, |text| {
                    text.contains("info string perft complete\n")
                        || text.contains("info string perft refused:")
                });
                let text = staged.finish();
                let replies: Vec<_> = complete_best_moves(&text).collect();
                assert_eq!(replies.len(), 2, "{mode}/{chess960}/{rejected}: {text}");
                assert_eq!(replies[0], "0000", "{text}");
                let root = Position::start_in_variant(chess960);
                let best = replies[1].split_whitespace().next().unwrap();
                assert!(root.parse_uci_move(best).is_ok(), "{text}");
                assert!(
                    text.contains(&format!("info string d fen {}\n", root.to_fen())),
                    "{text}"
                );
                assert!(!text.contains("info string eval refused:"), "{text}");
                assert!(text.contains("info string perft nodes 20\n"), "{text}");
                assert!(text.contains("info string perft complete\n"), "{text}");
            }
        }
    }
}

/// Used for verifying that game reset must retain unsatisfied configuration
/// independently of position recovery, so it cannot turn an invalid option into
/// silent fallback play.
#[test]
fn ucinewgame_keeps_unsatisfied_options_after_position_rejection() {
    let text = run_script(
        "setoption name Search value invalid\nposition fen\n\
         ucinewgame\neval\ngo nodes 32\nquit\n",
    );
    assert!(text.contains("bestmove 0000\n"), "{text}");
    assert!(text.contains("Refusing to search"), "{text}");
    assert!(!text.contains("position was rejected"), "{text}");
    assert!(!text.contains("info string eval refused:"), "{text}");
}

/// Changing a storage budget has the same warm-search behavior as keeping it.
#[test]
fn syzygy_cache_resize_preserves_search_state() {
    let directory = std::env::temp_dir();
    let setup = format!("setoption name SyzygyPath value {}\n", directory.display());

    let search = format!("{POSITION}{SEARCH}");
    let resize = format!("setoption name SyzygyCache value 0\n{search}");
    let no_resize = search_transcripts(&setup, &[search.clone(), search.clone()]);
    let resized = search_transcripts(&setup, &[search, resize]);
    assert_eq!(resized, no_resize);
    assert_ne!(resized[0], resized[1], "must retain a warmed search");
}
