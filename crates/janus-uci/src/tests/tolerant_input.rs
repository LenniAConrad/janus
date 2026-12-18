//! UCI repairs must install the requested board and preserve refusal of bad input.

use super::{count_bestmoves, run_script, StagedUci};
use crate::protocol::{Command, GoOptions};
use std::time::Duration;

use crate::protocol::parse;
use janus_core::START_FEN;

#[test]
fn recoverable_fen_metadata_installs_the_repaired_position() {
    let board = "r3k2r/8/8/8/8/8/8/R3K2R";
    for (source, expected, repairs) in [
        ("w KQkq - 0 0", "w KQkq - 0 1", 1),
        ("w KQkq -", "w KQkq - 0 1", 2),
        ("w KQkq - 7", "w KQkq - 7 1", 1),
        ("w kqKQ - 0 1", "w KQkq - 0 1", 1),
        ("w AHah - 0 1", "w HAha - 0 1", 1),
        ("w KQkq e4 0 1", "w KQkq - 0 1", 1),
        ("w KQkq e6 0 1", "w KQkq - 0 1", 1),
        ("w KQkq - 0 1", "w KQkq - 0 1", 0),
    ] {
        let text = run_script(format!("position fen {board} {source}\nd\nquit\n"));
        assert!(
            text.contains(&format!("info string d fen {board} {expected}\n")),
            "{source}: {text}"
        );
        let notes: Vec<_> = text
            .lines()
            .filter(|line| line.starts_with("info string repaired FEN: "))
            .collect();
        assert_eq!(notes.len(), repairs, "{source}: {text}");
        for note in &notes {
            assert_eq!(
                notes.iter().filter(|other| other == &note).count(),
                1,
                "{text}"
            );
        }
        assert!(!text.contains("invalid position"), "{text}");
    }
    for (fen, expected, repairs) in [
        (
            "4k3/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",
            2,
        ),
        (
            "4k3/8/8/8/8/8/4K3/R6R w KQ - 0 1",
            "4k3/8/8/8/8/8/4K3/R6R w - - 0 1",
            2,
        ),
        (
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            0,
        ),
        (
            "4k3/8/8/3p4/8/8/8/4K3 w - d6 0 1",
            "4k3/8/8/3p4/8/8/8/4K3 w - - 0 1",
            1,
        ),
        (
            "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 1",
            1,
        ),
    ] {
        let text = run_script(format!("position fen {fen}\nd\nquit\n"));
        assert!(
            text.contains(&format!("info string d fen {expected}\n")),
            "{fen}: {text}"
        );
        assert_eq!(
            text.matches("info string repaired FEN: ").count(),
            repairs,
            "{text}"
        );
    }
}

#[test]
fn all_go_numbers_saturate_and_keep_their_field_policy() {
    for (line, expected) in [
        ("go mate 300", GoOptions { mate: Some(u8::MAX), ..GoOptions::default() }),
        ("go movetime -5", GoOptions { move_time_ms: Some(0), ..GoOptions::default() }),
        ("go wtime 1000 btime 1000 movestogo -1", GoOptions { white_time_ms: Some(1000), black_time_ms: Some(1000), ..GoOptions::default() }),
        ("go wtime 99999999999999999999999", GoOptions { white_time_ms: Some(u64::MAX), ..GoOptions::default() }),
        ("go depth +99999999999999999999999 nodes 99999999999999999999999 movestogo 99999999999999999999999", GoOptions { depth: Some(u64::MAX), nodes: Some(u64::MAX), moves_to_go: Some(u32::MAX), ..GoOptions::default() }),
        ("go movetime 99999999999999999999999 btime 99999999999999999999999 winc 99999999999999999999999 binc -99999999999999999999999", GoOptions { move_time_ms: Some(u64::MAX), black_time_ms: Some(u64::MAX), white_increment_ms: Some(u64::MAX), black_increment_ms: Some(0), ..GoOptions::default() }),
        ("go movestogo 0 mate 0 nodes 0 depth 0", GoOptions { mate: Some(0), nodes: Some(0), depth: Some(0), ..GoOptions::default() }),
    ] {
        assert_eq!(parse(line).unwrap(), Some(Command::Go(expected)), "{line}");
    }
    for name in [
        "depth",
        "nodes",
        "movetime",
        "wtime",
        "btime",
        "winc",
        "binc",
        "movestogo",
        "mate",
    ] {
        for value in [
            "+",
            "-",
            "--1",
            "-+1",
            "1.5",
            "１２",
            "99999999999999999999999x",
            "-99999999999999999999999x",
        ] {
            assert!(
                parse(&format!("go {name} {value}")).is_err(),
                "{name} {value}"
            );
        }
        assert!(parse(&format!("go {name}")).is_err(), "{name}");
    }
}

#[test]
fn repaired_inputs_produce_legal_search_answers() {
    for (fen, go) in [
        ("4k3/8/8/8/8/8/8/R3K2R w KQkq - 0 0", "go depth 5"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w kqKQ e4 0", "go depth 5"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w AHah -", "go depth 5"),
        (START_FEN, "go mate 300 depth 5"),
        (START_FEN, "go movetime -5"),
        (START_FEN, "go wtime 1000 btime 1000 movestogo -1 depth 5"),
        (START_FEN, "go wtime 99999999999999999999999 depth 5"),
    ] {
        let staged = StagedUci::start();
        staged.send(format!("position fen {fen}\n{go}\n"));
        staged.wait_until(Duration::from_secs(60), |text| count_bestmoves(text) == 1);
        let text = staged.finish();
        assert!(!text.contains("bestmove 0000"), "{fen}, {go}: {text}");
        assert!(!text.contains("invalid"), "{text}");
        assert_eq!(count_bestmoves(&text), 1, "{text}");
    }
}
