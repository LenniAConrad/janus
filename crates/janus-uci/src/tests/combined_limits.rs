//! Combined UCI bounds through parsing, limit mapping and the real coordinator.

use super::{complete_best_moves, count_bestmoves, info_nodes, StagedUci};
#[cfg(feature = "mcts")]
use crate::limits::mcts_limits;
use crate::limits::{alpha_beta_limits, ponder_state};
use crate::protocol;
use crate::protocol::Command;
use crate::state::SearchMode;
use janus_core::Position;
use janus_engine::MAX_DEPTH;
use std::time::Duration;

/// A zero node field leaves the other search limits in control in both modes.
#[test]
fn zero_nodes_leaves_depth_and_stop_in_control() {
    let Some(Command::Go(options)) = protocol::parse("go nodes 0").unwrap() else {
        panic!("expected go");
    };
    assert!(crate::limits::is_unbounded_uci_search(&options));

    for (_, mode) in combined_search_modes() {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Search value {mode}\nsetoption name Eval value Classical\nposition startpos\ngo nodes 0 depth 0\n"
        ));
        staged.wait_until(Duration::from_secs(30), |text| {
            complete_best_moves(text).next().is_some()
        });
        let text = staged.finish();
        assert!(
            text.contains("info string go depth clamped to 1\n"),
            "{text}"
        );
        assert!(
            text.lines().filter_map(info_nodes).any(|nodes| nodes > 0),
            "{text}"
        );
        assert!(!text.contains("unsearched"), "{text}");
        assert_combined_legal_reply(&text);
    }
}

/// Used for verifying that both token orders retain independent node and time
/// bounds. Pondering defers the clock until a hit; infinite pondering never
/// arms that clock.
#[test]
fn combined_limits_retain_nodes_and_movetime_in_either_order() {
    for fields in ["nodes 37 movetime 250", "movetime 250 nodes 37"] {
        for flags in ["", "ponder", "infinite ponder", "ponder infinite"] {
            let Some(Command::Go(options)) =
                protocol::parse(&format!("go {fields} {flags}")).unwrap()
            else {
                panic!("combined go must parse");
            };
            let position = Position::start();
            let alpha_beta =
                alpha_beta_limits(&options, &position, 10, janus_engine::CLOCK_MOVES_TO_GO);
            assert_eq!(alpha_beta.max_nodes, 37);
            assert_eq!(alpha_beta.depth, MAX_DEPTH);
            let immediate = flags.is_empty().then_some(Duration::from_millis(240));
            assert_eq!(alpha_beta.hard_time, immediate);
            #[cfg(feature = "mcts")]
            {
                let mcts = mcts_limits(&options, &position, 10);
                assert_eq!(mcts.max_simulations, 37);
                assert_eq!(mcts.hard_time, immediate);
            }
            for (mode, _) in combined_search_modes() {
                let state = ponder_state(
                    &options,
                    &position,
                    10,
                    janus_engine::CLOCK_MOVES_TO_GO,
                    mode,
                );
                assert_eq!(state.bounded_after_hit, !options.infinite);
                assert_eq!(
                    state.deadline.map(|deadline| deadline.hard_time),
                    (!options.infinite).then_some(Duration::from_millis(240))
                );
            }
        }
    }
}

/// Used for verifying that a tiny node cap completes without stop despite a
/// long movetime. The watchdog bounds a broken test, rather than asserting
/// millisecond speed.
#[test]
fn combined_limits_nodes_finish_before_long_movetime() {
    for (_, mode) in combined_search_modes() {
        for fields in ["nodes 1000 movetime 60000", "movetime 60000 nodes 1000"] {
            let staged = StagedUci::start();
            staged.send(format!(
                "setoption name Search value {mode}\nposition startpos\ngo {fields}\n"
            ));
            staged.wait_until(Duration::from_secs(30), |text| {
                complete_best_moves(text).next().is_some()
            });
            let text = staged.finish();
            assert_eq!(count_bestmoves(&text), 1, "{mode}: {text}");
            assert_eq!(text.lines().filter_map(info_nodes).next_back(), Some(1_000));
            assert_combined_legal_reply(&text);
        }
    }
}

/// Used for verifying that a short movetime completes while the unreachable
/// node cap is still unspent, with no stop sent and no host-dependent
/// elapsed-time assertion.
#[test]
fn combined_limits_movetime_finishes_before_large_node_cap() {
    for (_, mode) in combined_search_modes() {
        for fields in ["nodes 1000000000 movetime 1", "movetime 1 nodes 1000000000"] {
            let staged = StagedUci::start();
            staged.send(format!(
                "setoption name Search value {mode}\nposition startpos\ngo {fields}\n"
            ));
            staged.wait_until(Duration::from_secs(30), |text| {
                complete_best_moves(text).next().is_some()
            });
            let text = staged.finish();
            // AlphaBeta need not complete an iteration before this deadline.
            assert!(
                text.lines()
                    .filter_map(info_nodes)
                    .all(|nodes| nodes < 1_000_000_000),
                "{mode}: {text}"
            );
            assert_eq!(count_bestmoves(&text), 1, "{mode}: {text}");
            assert_combined_legal_reply(&text);
        }
    }
}

/// Used for verifying that infinite dominates the release policy even with
/// explicit resource caps: a completed search survives ponderhit and its
/// duplicate, remains ready, and releases exactly one legal move only after
/// stop, in either flag order.
#[test]
fn combined_limits_infinite_ponder_requires_stop_after_hit() {
    for (_, mode) in combined_search_modes() {
        for flags in ["infinite ponder", "ponder infinite"] {
            let staged = StagedUci::start();
            staged.send(format!(
                "setoption name Search value {mode}\nposition startpos\ngo {flags} nodes 1000 movetime 1\nisready\n"
            ));
            let before = staged.wait_until(Duration::from_secs(30), |text| {
                text.contains("readyok\n")
                    && text.lines().any(|line| info_nodes(line) == Some(1_000))
            });
            assert_eq!(count_bestmoves(&before), 0, "{mode}: {before}");
            staged.send("ponderhit\nponderhit\nisready\n");
            let after = staged.wait_until(Duration::from_secs(30), |text| {
                text.lines().filter(|line| *line == "readyok").count() == 2
            });
            assert_eq!(count_bestmoves(&after), 0, "{mode}: {after}");
            staged.send("stop\nstop\n");
            staged.wait_until(Duration::from_secs(30), |text| {
                complete_best_moves(text).next().is_some()
            });
            let text = staged.finish();
            assert_eq!(count_bestmoves(&text), 1, "{mode}: {text}");
            assert_combined_legal_reply(&text);
        }
    }
}

/// Used for listing the configurations available in both the full and portable
/// feature gates.
fn combined_search_modes() -> Vec<(SearchMode, &'static str)> {
    vec![
        (SearchMode::AlphaBeta, "AlphaBeta"),
        #[cfg(feature = "mcts")]
        (SearchMode::Mcts, "MCTS"),
    ]
}

/// Used for checking the completed reply against the shared core's legal root
/// moves.
fn assert_combined_legal_reply(text: &str) {
    let position = Position::start();
    let best = complete_best_moves(text)
        .next()
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap();
    let played = position.parse_uci_move(best).unwrap();
    assert!(position.legal_moves().contains(&played), "{text}");
    assert!(!text.contains("invalid command"), "{text}");
}
