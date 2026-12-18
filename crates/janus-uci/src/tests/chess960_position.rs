//! Chess960 round trips, position replay and root-verdict checks.

use super::{refuse_worker, run_script, StagedUci, COMPILED_SEARCH_MODES};
use crate::commands::{handle_idle_command_with_spawner, replay_position};
use crate::coordinator::coordinator_channel;
use crate::limits::alpha_beta_limits;
#[cfg(feature = "mcts")]
use crate::limits::mcts_limits;
use crate::protocol;
#[cfg(feature = "mcts")]
use crate::protocol::GoOptions;
use crate::protocol::{Command, PositionSource, PositionSpec};
use crate::state::EngineState;
use janus_core::Position;
use janus_engine::MAX_DEPTH;
use std::time::Duration;

/// Used for verifying that Chess960 positions are accepted in Shredder-FEN and
/// play from there.
///
/// The engine advertises `UCI_Chess960`, so the dialect it accepts is part of
/// what it promises. `janus-core` documents Shredder-FEN rook-file letters, and
/// this pins the whole round trip: the position is accepted, a king-to-rook
/// castling move is legal, and the rights it consumes are dropped.
#[test]
fn chess960_positions_round_trip_through_shredder_fen() {
    let start = "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1";
    let script = format!(
        "setoption name UCI_Chess960 value true\nposition fen {start} moves f1g1\nd\nquit\n"
    );
    let text = run_script(&script);

    assert!(
        text.contains("info string d fen bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRRKN b ge - 1 1"),
        "the king-to-rook castle did not play; got {text:?}"
    );
    // White castled, so only Black's two rights survive.
    assert!(text.contains("info string d castling ge"), "{text}");
}

/// Used for verifying that a Chess960 session reads back the castles it prints
/// (`FIX-20260915-671`).
///
/// With `UCI_Chess960` on, castles are printed king-to-rook. A position the GUI
/// wrote as `startpos` or with `KQkq` letters used to parse as orthodox, which
/// refuses king-to-rook castles, so the session's own castle was rejected and
/// the next search refused -- a lost game for any GUI that sends X-FEN or
/// `startpos`. Every source now parses in the session's dialect, and X-FEN
/// letters name the outermost rooks for a king off the e-file. With the option
/// off, the orthodox dialect is unchanged: `e1h1` is still refused.
#[test]
fn a_chess960_session_accepts_its_own_castles_from_startpos_and_x_fen() {
    for (source, expected_fen) in [
        (
            "startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1h1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b ha - 5 4",
        ),
        (
            "fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 moves e1h1 e8a8",
            "2kr3r/8/8/8/8/8/8/R4RK1 w - - 2 2",
        ),
        (
            "fen 1r4kr/8/8/8/8/8/8/1R4KR w KQkq - 0 1 moves g1b1",
            "1r4kr/8/8/8/8/8/8/2KR3R b hb - 1 1",
        ),
    ] {
        let script =
            format!("setoption name UCI_Chess960 value true\nposition {source}\nd\nquit\n");
        let text = run_script(&script);
        assert!(
            !text.contains("invalid position"),
            "{source:?} was refused: {text:?}"
        );
        assert!(
            text.contains(&format!("info string d fen {expected_fen}")),
            "{source:?} did not reach {expected_fen:?}; got {text:?}"
        );
    }

    let script = "position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1h1\nquit\n";
    let text = run_script(script);
    assert!(
        text.contains("info string invalid position: illegal move in position: e1h1"),
        "the orthodox dialect must still refuse king-to-rook castles; got {text:?}"
    );
}

/// Used for verifying that a Chess960 session installs an X-FEN castling field
/// that mixes a rook-file letter with `KQkq` letters (`JAN-UCI-030`).
///
/// X-FEN names an inner castling rook by its file, so a GUI writing it sends
/// `Gkq` once White's kingside castling rook stands inside a second rook. The
/// field used to be refused as an invalid castling character, which left every
/// later search of that game refused too.
#[test]
fn a_chess960_session_accepts_a_mixed_x_fen_castling_field() {
    let script = concat!(
        "setoption name UCI_Chess960 value true\n",
        "position fen r3k2r/8/8/8/8/8/8/R3K1RR w Gkq - 0 1 moves e1g1 e8a8\n",
        "d\n",
        "quit\n",
    );
    let text = run_script(script);
    assert!(!text.contains("invalid position"), "refused: {text:?}");
    assert!(
        text.contains("info string d fen 2kr3r/8/8/8/8/8/8/R4RKR w - - 2 2"),
        "the mixed field did not replay both castles; got {text:?}"
    );
}

/// Used for verifying that replay retains only the neural input window, without
/// dropping repetition keys or changing the temporal planes produced from a
/// complete game.
#[test]
fn replay_bounds_temporal_positions_and_preserves_repetition_history() {
    #[cfg(any(feature = "bt4", feature = "cnn"))]
    use janus_engine::bt4_encoding::encode_history;
    use janus_engine::POLICY_VALUE_HISTORY as HISTORY;

    let mut position = Position::start();
    let mut positions = vec![position.clone()];
    let mut keys = Vec::new();
    let mut moves = Vec::new();
    for ply in 0..=HISTORY * 4 {
        let spec = PositionSpec {
            source: PositionSource::StartPos,
            moves: moves.clone(),
        };
        let (root, previous_keys, retained) =
            replay_position(&spec, false, &mut Vec::new()).unwrap();
        assert_eq!(root, position, "{ply} plies");
        assert_eq!(previous_keys, keys, "{ply} plies");
        assert_eq!(
            retained,
            positions[positions.len().saturating_sub(HISTORY)..],
            "{ply} plies"
        );
        assert!(retained.capacity() <= HISTORY, "{ply} plies");
        #[cfg(any(feature = "bt4", feature = "cnn"))]
        assert_eq!(
            encode_history(&retained).unwrap(),
            encode_history(&positions).unwrap(),
            "{ply} plies"
        );
        let text = ["g1f3", "g8f6", "f3g1", "f6g8"][ply % 4];
        keys.push(position.key());
        let mv = position.parse_uci_move(text).unwrap();
        position.make_move(mv).unwrap();
        positions.push(position.clone());
        moves.push(text.to_owned());
    }
}

/// Used for verifying that both accepted Chess960 castle spellings replay the
/// same complete history.
#[test]
fn chess960_castle_aliases_preserve_replayed_position_and_history() {
    for (fen, canonical, alias, expected) in [
        (
            "4k3/8/8/8/8/8/8/R1K4R b HA - 7 3",
            "c1h1",
            "c1g1",
            "8/4k3/8/8/8/8/8/R4RK1 b - - 9 4",
        ),
        (
            "4k3/8/8/8/8/8/8/1R4KR b HB - 7 3",
            "g1b1",
            "g1c1",
            "8/4k3/8/8/8/8/8/2KR3R b - - 9 4",
        ),
    ] {
        let replay = |castle: &str| {
            replay_position(
                &PositionSpec {
                    source: PositionSource::Fen(fen.to_owned()),
                    moves: vec!["e8e7".to_owned(), castle.to_owned()],
                },
                true,
                &mut Vec::new(),
            )
            .unwrap()
        };
        let canonical_replay = replay(canonical);
        assert_eq!(replay(alias), canonical_replay, "{alias}");
        assert_eq!(canonical_replay.0.to_fen(), expected, "{canonical}");
        assert_eq!(canonical_replay.1.len(), 2);
        assert_eq!(canonical_replay.2.len(), 3);
    }
}

/// Used for verifying that a promotion suffix on a castle refuses the entire
/// replay, retains all installed history, and blocks searches until a complete
/// valid update arrives.
#[test]
fn promotion_suffixed_chess960_castles_are_transactionally_rejected() {
    let source = "4k3/8/8/8/8/8/8/R1K4R b HA - 7 3";
    for castle in ["c1g1", "c1h1"] {
        for suffix in ['q', 'r', 'b', 'n'] {
            let malformed = format!("{castle}{suffix}");
            let mut state = EngineState::new();
            let (sender, _receiver) = coordinator_channel();
            let mut next_search_id = 1;
            let mut output = Vec::new();
            let mut apply = |line: &str, state: &mut EngineState, output: &mut Vec<u8>| {
                assert!(handle_idle_command_with_spawner(
                    protocol::parse(line).unwrap().unwrap(),
                    state,
                    &sender,
                    &mut next_search_id,
                    output,
                    refuse_worker,
                )
                .unwrap()
                .is_none());
            };
            apply(
                "setoption name UCI_Chess960 value true",
                &mut state,
                &mut output,
            );
            apply("position startpos moves e2e4 e7e5", &mut state, &mut output);
            let installed = state.position.clone();
            let keys = state.previous_keys.clone();
            let history = state.position_history.clone();

            // A legal first ply must not leak out of the failed replay either.
            apply(
                &format!("position fen {source} moves e8e7 {malformed}"),
                &mut state,
                &mut output,
            );
            assert_eq!(state.position, installed, "{malformed}");
            assert_eq!(state.previous_keys, keys, "{malformed}");
            assert_eq!(state.position_history, history, "{malformed}");
            assert!(state.rejected_position.is_some(), "{malformed}");
            let text = String::from_utf8_lossy(&output);
            assert!(
                text.contains(&format!(
                    "info string invalid position: illegal move in position: {malformed}\n"
                )),
                "{text}"
            );

            output.clear();
            apply("go nodes 1", &mut state, &mut output);
            apply("isready", &mut state, &mut output);
            let text = String::from_utf8_lossy(&output);
            assert!(text.contains("Refusing to search"), "{text}");
            assert!(!text.contains("injected worker refusal"), "{text}");
            assert_eq!(text.matches("bestmove 0000\n").count(), 1, "{text}");
            assert!(text.contains("readyok\n"), "{text}");

            output.clear();
            apply(
                &format!("position fen {source} moves e8e7 {castle}"),
                &mut state,
                &mut output,
            );
            assert!(state.rejected_position.is_none(), "{malformed}");
            assert_eq!(state.position.to_fen(), "8/4k3/8/8/8/8/8/R4RK1 b - - 9 4");
            assert_eq!(state.previous_keys.len(), 2);
            assert_eq!(state.position_history.len(), 3);
            assert_eq!(state.position_history.last(), Some(&state.position));
            assert_eq!(
                state.previous_keys,
                state.position_history[..2]
                    .iter()
                    .map(Position::key)
                    .collect::<Vec<_>>()
            );
            apply("go nodes 1", &mut state, &mut output);
            let text = String::from_utf8_lossy(&output);
            assert!(text.contains("injected worker refusal"), "{text}");
            assert!(!text.contains("Refusing to search"), "{text}");
            assert_eq!(text.matches("bestmove 0000\n").count(), 1, "{text}");
        }
    }
}

/// Strict castling errors retain their remedies while UCI repairs the metadata.
#[test]
fn strict_chess960_castling_diagnostics_and_uci_repairs_agree() {
    for (fen, expected, repaired) in [
        (
            "rbbqnknr/pppppppp/8/8/8/8/PPPPPPPP/RBBQNKNR w KQkq - 0 1",
            "Shredder-FEN rook-file letters",
            "rbbqnknr/pppppppp/8/8/8/8/PPPPPPPP/RBBQNKNR w - - 0 1",
        ),
        (
            "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w EGeg - 0 1",
            "kingside rook file comes before the queenside one",
            "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1",
        ),
    ] {
        assert!(
            Position::from_fen(fen)
                .unwrap_err()
                .to_string()
                .contains(expected),
            "{fen}"
        );
        let script = format!("position fen {fen}\nd\nisready\nquit\n");
        let text = run_script(&script);
        assert!(
            text.contains(&format!("info string d fen {repaired}\n")),
            "{fen:?} did not install {repaired:?}; got {text:?}"
        );
        assert!(!text.contains("invalid position"), "{text}");
        assert!(text.contains("info string repaired FEN: "), "{text}");
    }
}

/// Checks the default search mode's UCI scores for checkmate, stalemate and
/// an ordinary position. Terminal verdicts require no search work. The
/// ordinary search needs staged input because scripted EOF can cancel it before
/// the first completed depth (JAN-UCI-007).
#[test]
fn mate_stalemate_and_ordinary_positions_report_distinct_verdicts() {
    // Fool's mate: White to move and already mated. Zero is the distance --
    // there is no move to make -- and the answer is the null move.
    let script = concat!(
        "position fen rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3\n",
        "go depth 4\n",
        "quit\n",
    );
    let text = run_script(script);
    assert!(text.contains("score mate 0"), "checkmate: {text}");
    assert!(text.contains("bestmove 0000"), "checkmate: {text}");

    // Stalemate: also no move, but a draw -- it must not report as a mate.
    let script = concat!(
        "position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\n",
        "go depth 4\n",
        "quit\n",
    );
    let text = run_script(script);
    assert!(text.contains("score cp 0"), "stalemate: {text}");
    assert!(
        !text.contains("score mate"),
        "stalemate reported as mate: {text}"
    );
    assert!(text.contains("bestmove 0000"), "stalemate: {text}");

    // An ordinary position: centipawns, a real move, and no mate claim.
    let staged = StagedUci::start();
    staged.send("position startpos\ngo depth 4\n");
    staged.wait_until(Duration::from_secs(10), |text| {
        text.contains("bestmove ") && text.ends_with('\n')
    });
    let text = staged.finish();
    assert!(text.contains("score cp "), "ordinary: {text}");
    assert!(!text.contains("score mate"), "ordinary: {text}");
    assert!(!text.contains("bestmove 0000"), "ordinary: {text}");
}

/// A terminal root gives both search modes an exact score and WDL, with no
/// search work or move to play.
#[test]
fn both_search_modes_report_exact_terminal_scores_and_wdl() {
    // Fool's mate: White to move and already mated.
    let mated = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3";
    let stalemated = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1";
    for mode in COMPILED_SEARCH_MODES {
        let script = format!(
            "setoption name Search value {mode}\nsetoption name UCI_ShowWDL value true\nposition fen {mated}\ngo nodes 2000\nquit\n"
        );
        let text = run_script(&script);
        assert!(
            text.contains(" score mate 0 wdl 0 0 1000 nodes 0 "),
            "{mode} checkmate: {text}"
        );
        assert!(text.contains("bestmove 0000"), "{mode} checkmate: {text}");

        let script = format!(
            "setoption name Search value {mode}\nsetoption name UCI_ShowWDL value true\nposition fen {stalemated}\ngo nodes 2000\nquit\n"
        );
        let text = run_script(&script);
        assert!(
            text.contains(" score cp 0 wdl 0 1000 0 nodes 0 "),
            "{mode} stalemate: {text}"
        );
        assert!(text.contains("bestmove 0000"), "{mode} stalemate: {text}");
    }
}

/// Used for verifying that a refusal must not outlive the mistake that caused
/// it.
///
/// The complement of the test above, and the reason it matters: one mistyped
/// `position` must not turn the engine into a permanent `bestmove 0000`
/// machine. A position it accepts clears the refusal, and the search that
/// follows is an ordinary one.
#[test]
fn an_accepted_position_clears_a_rejected_one() {
    let script = concat!(
        "position fen 7k/8/8/8/8/8/8/R6K w - - 0 1
",
        "position startpos moves e2e9
",
        "position startpos
",
        "go depth 4
",
        "isready
",
        "quit
",
    );
    let text = run_script(script);

    assert!(
        text.contains("info string invalid position"),
        "the rejected position was not reported; got {text:?}"
    );
    assert!(
        !text.contains("bestmove 0000"),
        "the refusal outlived the position that caused it; got {text:?}"
    );
    // The scripted `quit` may stop the search before depth 1, so a legal
    // reply, not an `info depth` line, is the evidence that it ran.
    assert!(
        text.lines()
            .filter_map(|line| line.strip_prefix("bestmove ")?.split(' ').next())
            .any(|best| Position::start().parse_uci_move(best).is_ok()),
        "the recovered search did not run; got {text:?}"
    );
}

/// Used for verifying that decimal depth requests clamp at both ends, including
/// values above `u64`.
#[test]
fn out_of_range_depth_is_clamped_not_read_as_unbounded() {
    for (depth, effective) in [
        ("0", 1),
        ("200", MAX_DEPTH),
        ("255", MAX_DEPTH),
        ("300", MAX_DEPTH),
        ("9999", MAX_DEPTH),
        ("999999", MAX_DEPTH),
        ("18446744073709551616", MAX_DEPTH),
        ("+300", MAX_DEPTH),
    ] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Eval value Classical\nposition startpos\ngo depth {depth} nodes 1\n"
        ));
        let text = staged.wait_until(Duration::from_secs(5), |text| {
            text.contains("bestmove ") && text.ends_with('\n')
        });
        staged.finish();
        assert!(!text.contains("invalid go depth"), "{depth}: {text}");
        assert!(
            text.contains(&format!("info string go depth clamped to {effective}\n")),
            "{depth}: {text}"
        );
        assert!(!text.contains("bestmove 0000"), "{depth}: {text}");
        assert_eq!(text.matches("bestmove ").count(), 1, "{depth}: {text}");
    }
}

/// Used for verifying that bounded decimal parsing preserves valid small values
/// and rejects bad syntax.
#[test]
fn depth_decimal_parser_saturates_without_accepting_malformed_tokens() {
    for (text, expected) in [
        ("0", 0),
        ("+12", 12),
        ("64", 64),
        ("300", 300),
        ("18446744073709551615", u64::MAX),
        ("18446744073709551616", u64::MAX),
    ] {
        let Some(Command::Go(options)) = protocol::parse(&format!("go depth {text}")).unwrap()
        else {
            panic!("expected go");
        };
        assert_eq!(options.depth, Some(expected));
        assert_eq!(
            alpha_beta_limits(&options, &Position::start(), 0, 30).depth,
            u8::try_from(expected.clamp(1, u64::from(MAX_DEPTH))).unwrap()
        );
    }
    for text in [
        "-1",
        "-0",
        "+",
        "abc",
        "1.5",
        "12x",
        "++2",
        "１２",
        "184467440737095516160x",
    ] {
        assert!(
            protocol::parse(&format!("go depth {text}")).is_err(),
            "{text}"
        );
    }
    assert!(protocol::parse("go depth").is_err());
}

/// MCTS uses the same depth bounds as alpha-beta before converting to simulations.
#[cfg(feature = "mcts")]
#[test]
fn mcts_depth_mapping_clamps_both_ends() {
    for depth in [0, 1, 12, u64::from(MAX_DEPTH), 300, u64::MAX] {
        let options = GoOptions {
            depth: Some(depth),
            ..GoOptions::default()
        };
        let limits = mcts_limits(&options, &Position::start(), 0);
        assert_eq!(
            limits.max_simulations,
            depth.clamp(1, u64::from(MAX_DEPTH)) * 1024
        );
    }
}

/// Used for verifying that a refused `go` must not disturb the installed
/// position.
///
/// The next `go` has to search the position that was set, not a default one,
/// or a harness that mistypes one command silently gets answers for the wrong
/// board from then on.
///
/// The refused `go` now answers `bestmove 0000` rather than nothing
/// (`FIX-20260914-630`), so there are two `bestmove` lines here and the
/// second is the one that searched. Both are checked: the first must be the
/// refusal, or the engine searched a command it reported as invalid.
#[test]
fn a_refused_go_leaves_the_position_installed() {
    let text =
        run_script("position startpos moves e2e4 e7e5 g1f3\ngo depth abc\ngo nodes 200\nquit\n");

    let answers: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("bestmove "))
        .collect();
    assert_eq!(
        answers.len(),
        2,
        "each go must be answered exactly once; got {text:?}"
    );
    assert_eq!(answers[0], "0000", "the refused go searched; got {text:?}");
    let best = answers[1];
    // Black is to move after 1.e4 e5 2.Nf3, so the move must be a black one:
    // its origin square lies on rank 5 or higher in algebraic terms.
    let origin_rank = best.as_bytes()[1];
    assert!(
        (b'5'..=b'8').contains(&origin_rank),
        "bestmove {best:?} is not a move for the side to move in the installed position"
    );
}
