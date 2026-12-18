//! Oracle-backed integration tests for perft counts, move round-trips, and
//! position keys.
//!
//! Golden expectations come from frozen TSV corpora under
//! `oracle/golden/v1` that are compiled into the test binary. Blank lines
//! and lines starting with `#` in the corpora are ignored.

// Each test binary compiles the whole fuzz kit and uses only part of it.
#[allow(dead_code)]
mod common;

use common::LegalWalk;
use janus_core::{detailed_perft, perft, PerftStats, Position};
use std::ops::RangeInclusive;
use std::sync::atomic::AtomicBool;

/// Used for embedding the frozen node-count oracle corpus.
///
/// Each data row carries six tab-separated fields: a position name, its FEN,
/// and the expected node totals for depths one through four.
const ORACLE: &str = include_str!("../../../oracle/golden/v1/perft.tsv");

/// Used for embedding the frozen detailed perft oracle corpus.
///
/// Each data row carries ten tab-separated fields: a position name, its FEN,
/// a depth, and the expected nodes, captures, en-passant captures, castles,
/// promotions, checks, and checkmates at that depth.
const DETAILED_ORACLE: &str = include_str!("../../../oracle/golden/v1/perft-detailed.tsv");

/// Used for embedding the frozen Chess960 node-count corpus.
///
/// Each data row carries seven tab-separated fields: a position name, its FEN,
/// and the expected node totals for depths one through five. Castling rights
/// are Shredder-FEN rook-file letters, which is the dialect `janus-core`
/// documents and accepts.
///
/// The engine advertises `UCI_Chess960` and **nothing here counted a single
/// Chess960 node** until `TEST-20260914-643`. These counts were collected from
/// Stockfish 18 through its own `go perft`, not from Janus, so the corpus is an
/// oracle rather than a record of what this engine already does; all sixty
/// agreed on collection.
const CHESS960_ORACLE: &str = include_str!("../../../oracle/golden/v1/perft-chess960.tsv");

/// Used for embedding the frozen rare-move corpus.
///
/// Same seven-field layout as [`CHESS960_ORACLE`]. These positions were found
/// by random self-play walks and kept for the highest number of en-passant
/// captures, castles, and promotions available at depth three -- **74, 1,273
/// and 12,840** -- because the frozen corpus had none of those in quantity and
/// they are exactly where a move generator goes wrong. Counts come from
/// Stockfish 18, not from Janus (`TEST-20260914-644`).
const RARE_ORACLE: &str = include_str!("../../../oracle/golden/v1/perft-rare.tsv");

/// Used for embedding the frozen random-position corpus.
///
/// Each data row carries five tab-separated fields: a position name, its FEN,
/// and the expected node totals for depths one through three. The positions
/// come from seeded random walks whose every move was taken from Stockfish's
/// own legal-move list, so the sample does not depend on the generator under
/// test, and the counts are Stockfish 18's `go perft`
/// (`scripts/perft_corpus.py`, `JAN-TEST-04`). Unlike the hand-picked corpora
/// above it is the same *shape* of check `scripts/perft_differential.py` makes
/// against a live Stockfish, frozen so that it needs no binary.
const RANDOM_ORACLE: &str = include_str!("../../../oracle/golden/v1/perft-random.tsv");

/// Used for embedding the frozen all-960-starts corpus.
///
/// Each data row carries six tab-separated fields: a position name, its FEN,
/// and the expected node totals for depths one through four. Every Chess960
/// starting position appears once, so no castling geometry is left to a sample
/// of twelve. Counts are Stockfish 18's `go perft` (`JAN-TEST-04`).
const CHESS960_ALL_ORACLE: &str = include_str!("../../../oracle/golden/v1/perft-chess960-all.tsv");

/// Used for reading a corpus's data rows as their tab-separated fields.
///
/// Blank lines and lines starting with `#` are skipped, and every row must
/// carry exactly `fields` fields, so a truncated row fails loudly here instead
/// of as an index panic in a test.
fn rows(corpus: &'static str, fields: usize) -> impl Iterator<Item = Vec<&'static str>> {
    corpus
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(move |line| {
            let columns: Vec<&str> = line.split('\t').collect();
            assert_eq!(columns.len(), fields, "malformed oracle row: {line}");
            columns
        })
}

/// Used for parsing the FEN in the second field of a corpus row.
///
/// # Panics
///
/// Panics, naming the row, when the FEN is rejected.
fn position_of(columns: &[&str]) -> Position {
    Position::from_fen(columns[1]).unwrap_or_else(|error| {
        panic!("{} FEN failed to parse: {error}", columns[0]);
    })
}

/// Used for reading the expected node totals from the fields after the FEN.
fn counts_of(columns: &[&str]) -> Vec<u64> {
    columns[2..]
        .iter()
        .map(|field| field.parse::<u64>().unwrap())
        .collect()
}

/// Used for reading one corpus row into a position and its counts, where the
/// row is a name, a FEN and `depth_columns` node totals.
///
/// The round trip through `to_fen` is asserted here because the castling field
/// is what a second FEN implementation would get wrong, and every corpus that
/// uses this layout carries castling rights that matter.
fn counted_rows(
    corpus: &'static str,
    depth_columns: usize,
) -> impl Iterator<Item = (&'static str, Position, Vec<u64>)> {
    rows(corpus, 2 + depth_columns).map(|columns| {
        let position = position_of(&columns);
        assert_eq!(
            position.to_fen(),
            columns[1],
            "{} did not round trip",
            columns[0]
        );
        (columns[0], position, counts_of(&columns))
    })
}

/// Used for reading one seven-field corpus row into a position and its counts
/// for depths one through five.
fn seven_field_rows(
    corpus: &'static str,
) -> impl Iterator<Item = (&'static str, Position, Vec<u64>)> {
    counted_rows(corpus, 5)
}

/// Used for reading the node-count oracle's six-field rows into a position and
/// its counts for depths one through four.
fn oracle_rows() -> impl Iterator<Item = (&'static str, Position, Vec<u64>)> {
    rows(ORACLE, 6).map(|columns| (columns[0], position_of(&columns), counts_of(&columns)))
}

/// Used for asserting the node count of every row at each depth in a range.
///
/// Row `counts[d - 1]` is the expected total at depth `d`, so a range must lie
/// within the corpus's depth columns.
///
/// # Arguments
///
/// * `rows` - `(name, position, counts)` rows to check
/// * `depths` - the depths to run [`perft`] at
///
/// # Returns
///
/// How many rows were checked, for the callers that pin the corpus's size.
fn check_depths(
    rows: impl Iterator<Item = (&'static str, Position, Vec<u64>)>,
    depths: RangeInclusive<u32>,
) -> usize {
    let mut checked = 0;
    for (name, mut position, counts) in rows {
        for depth in depths.clone() {
            assert_eq!(
                perft(&mut position, depth),
                counts[depth as usize - 1],
                "{name} depth {depth}"
            );
        }
        checked += 1;
    }
    checked
}

/// Used for verifying the rare-move corpus through depth three.
///
/// En passant, castling and promotion are the three move types with their own
/// rules, and the three a generator most often gets wrong -- an en-passant
/// capture that exposes the king along the fifth rank is the classic case, and
/// it needs the capture to be *made* before the legality test can see it.
#[test]
fn rare_move_positions_match_the_frozen_corpus_through_depth_three() {
    let checked = check_depths(seven_field_rows(RARE_ORACLE), 1..=3);
    assert_eq!(checked, 9, "the rare-move corpus lost rows");
}

/// Used for verifying the rare-move corpus at depths four and five.
///
/// Ignored by default with the other deep counts; `scripts/check.sh` runs them
/// under `JANUS_SLOW_TESTS=1`.
#[test]
#[ignore = "about 700 million leaves; run before releases"]
fn rare_move_positions_match_the_frozen_corpus_at_depth_four_and_five() {
    check_depths(seven_field_rows(RARE_ORACLE), 4..=5);
}

/// Used for reading one Chess960 corpus row into a position and its counts.
fn chess960_rows() -> impl Iterator<Item = (&'static str, Position, Vec<u64>)> {
    seven_field_rows(CHESS960_ORACLE)
}

/// Used for verifying that detailed counters match the frozen CRTK corpus.
///
/// Parses every [`DETAILED_ORACLE`] row, runs [`detailed_perft`] at the
/// row's depth, and asserts both the exact counter set and that the
/// traversed position is restored afterwards.
#[test]
fn detailed_counters_match_the_frozen_crtk_corpus() {
    let stop = AtomicBool::new(false);
    for fields in rows(DETAILED_ORACLE, 10) {
        let mut position = position_of(&fields);
        let original = position.clone();
        let depth = fields[2].parse::<u32>().unwrap();
        let expected = PerftStats {
            nodes: fields[3].parse().unwrap(),
            captures: fields[4].parse().unwrap(),
            en_passant: fields[5].parse().unwrap(),
            castles: fields[6].parse().unwrap(),
            promotions: fields[7].parse().unwrap(),
            checks: fields[8].parse().unwrap(),
            checkmates: fields[9].parse().unwrap(),
        };
        assert_eq!(
            detailed_perft(&mut position, depth, &stop),
            Ok(expected),
            "{} depth {depth}",
            fields[0]
        );
        assert_eq!(position, original, "{} depth {depth}", fields[0]);
    }
}

/// Used for verifying Chess960 move generation through depth three.
///
/// Castling is the whole of what Chess960 changes, and it is the part a
/// generator gets wrong: the king and the rook can start adjacent, can share
/// their destination squares, and the king can castle without moving. Twelve
/// back ranks cover those geometries, including two where the king starts on
/// the b-file and the queenside rook has nowhere to go.
#[test]
fn chess960_positions_match_the_frozen_corpus_through_depth_three() {
    let checked = check_depths(chess960_rows(), 1..=3);
    assert_eq!(checked, 12, "the Chess960 corpus lost rows");
}

/// Used for verifying Chess960 move generation at depths four and five.
///
/// Depth five is where castling actually happens in quantity: from a starting
/// array the rooks and king need a move or two to clear, so the shallower
/// depths mostly count pawn and knight moves.
///
/// Ignored by default like the other deep counts; `scripts/check.sh` runs them
/// under `JANUS_SLOW_TESTS=1`.
#[test]
#[ignore = "about 57 million leaves; run before releases"]
fn chess960_positions_match_the_frozen_corpus_at_depth_four_and_five() {
    check_depths(chess960_rows(), 4..=5);
}

/// Used for verifying move generation on positions nobody picked.
///
/// The hand-picked corpora reach the shapes their authors thought of. These two
/// hundred do not: each is where a seeded random walk over Stockfish's own
/// legal moves ended, up to forty plies from a castling-rich, en-passant or
/// promotion-heavy seed, so a legal move the generator never produces changes a
/// count here without anyone having predicted the position. The corpus is
/// frozen, so this needs no Stockfish binary (`JAN-TEST-04`).
#[test]
fn random_positions_match_the_frozen_corpus_through_depth_three() {
    let corpus: Vec<_> = counted_rows(RANDOM_ORACLE, 3).collect();
    let distinct: std::collections::HashSet<_> = corpus
        .iter()
        .map(|(_, position, _)| position.to_fen())
        .collect();
    assert_eq!(corpus.len(), 200, "the random corpus lost rows");
    assert_eq!(distinct.len(), 200, "the random corpus repeats a position");
    let checked = check_depths(corpus.into_iter(), 1..=3);
    assert_eq!(checked, 200);
}

/// Used for verifying every Chess960 starting position through depth three.
///
/// There are exactly 960 of them, so unlike [`CHESS960_ORACLE`]'s twelve this
/// leaves no king-and-rook geometry unchecked: rooks adjacent to the king,
/// castling destinations that coincide with a start square, and kings on the
/// b- and g-files whose rook has nowhere to go.
#[test]
fn every_chess960_start_matches_the_frozen_corpus_through_depth_three() {
    let corpus: Vec<_> = counted_rows(CHESS960_ALL_ORACLE, 4).collect();
    let distinct: std::collections::HashSet<_> = corpus
        .iter()
        .map(|(_, position, _)| position.to_fen())
        .collect();
    assert_eq!(
        corpus.len(),
        960,
        "the corpus must hold every Chess960 start"
    );
    assert_eq!(
        distinct.len(),
        960,
        "the corpus repeats a starting position"
    );
    let checked = check_depths(corpus.into_iter(), 1..=3);
    assert_eq!(checked, 960);
}

/// Used for verifying every Chess960 starting position at depth four.
///
/// About 190 million leaves, which is under a minute in release and far longer
/// unoptimized; `scripts/check.sh` runs it under `JANUS_SLOW_TESTS=1`.
#[test]
#[ignore = "about 190 million leaves; run before releases"]
fn every_chess960_start_matches_the_frozen_corpus_at_depth_four() {
    let checked = check_depths(counted_rows(CHESS960_ALL_ORACLE, 4), 4..=4);
    assert_eq!(checked, 960);
}

/// Used for verifying that every oracle position matches its frozen node
/// counts through depth three.
///
/// Runs [`perft`] at depths one, two, and three for each [`ORACLE`] row and
/// compares against the corresponding expected columns.
#[test]
fn all_cpw_positions_match_through_depth_three() {
    check_depths(oracle_rows(), 1..=3);
}

/// Used for verifying that every oracle position matches its frozen node
/// count at depth four.
///
/// Ignored by default because it takes about a minute in an unoptimized
/// build; it is run before releases.
#[test]
#[ignore = "about a minute in an unoptimized build; run before releases"]
fn all_cpw_positions_match_at_depth_four() {
    check_depths(oracle_rows(), 4..=4);
}

/// Used for verifying the canonical six positions at the depths that actually
/// exercise move generation.
///
/// The frozen corpus stops at depth four and the starting position has its own
/// depth-five test, which between them reach 4.9 M leaves. That is shallow for
/// a move generator: en passant on a pinned file, castling through an attacked
/// square, and promotion-with-capture only appear in quantity deeper down. The
/// counts below are the published reference values for the six positions every
/// engine is checked against, and they reach **193,690,690** leaves at
/// Kiwipete depth five and **178,633,661** at position three depth seven.
///
/// `TEST-20260914-642` ran these against the release binary through `go perft`
/// and all nine matched; this keeps them.
///
/// Ignored by default: about a minute in release and far longer unoptimized.
/// `scripts/check.sh` runs the ignored perft tests when `JANUS_SLOW_TESTS=1`.
#[test]
#[ignore = "minutes of move generation; run before releases"]
fn the_canonical_positions_match_published_counts_at_depth() {
    for (name, fen, depth, expected) in [
        (
            "startpos",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            6_u32,
            119_060_324_u64,
        ),
        (
            "kiwipete",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            5,
            193_690_690,
        ),
        (
            "position-3",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            7,
            178_633_661,
        ),
        (
            "position-4",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            5,
            15_833_292,
        ),
        (
            "position-5",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            5,
            89_941_194,
        ),
        (
            "position-6",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            5,
            164_075_551,
        ),
    ] {
        let mut position = Position::from_fen(fen)
            .unwrap_or_else(|error| panic!("{name} FEN failed to parse: {error}"));
        let original = position.clone();
        assert_eq!(
            perft(&mut position, depth),
            expected,
            "{name} depth {depth}"
        );
        // A generator that left the board altered would still count correctly
        // on the first call and lie on every later one.
        assert_eq!(position, original, "{name} depth {depth} mutated the board");
    }
}

/// Used for verifying that the starting position counts 4,865,609 legal
/// leaves at depth five.
///
/// Ignored by default as a release-only move-generation gate so the normal
/// test loop stays fast.
#[test]
#[ignore = "release-only move-generation gate; keep the normal test loop fast"]
fn starting_position_matches_depth_five() {
    let mut position = Position::start();
    assert_eq!(perft(&mut position, 5), 4_865_609);
}

/// Used for verifying that Chess960 castles use king-to-rook move encoding
/// and round-trip through make/unmake.
///
/// The position must be detected as Chess960, its FEN must round-trip, both
/// castle moves must render with rook destinations, the standard `c1g1`
/// text must parse to the rook encoding, and playing the queenside castle
/// must be exactly reversible including the repetition key.
#[test]
fn chess960_castles_use_rook_source_encoding_and_round_trip() {
    let fen = "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1";
    let position = Position::from_fen(fen).unwrap();
    assert!(position.is_chess960());
    assert_eq!(position.to_fen(), fen);

    let legal = position.legal_moves();
    let kingside = position.parse_uci_move("c1g1").unwrap();
    let queenside = position.parse_uci_move("c1c1").err();
    assert!(legal.iter().any(|mv| mv.to_string() == "c1h1"));
    assert!(legal.iter().any(|mv| mv.to_string() == "c1a1"));
    assert_eq!(kingside.to_string(), "c1h1");
    // Context-free UCI never allows identical source/destination text. The
    // unambiguous king-to-rook encoding remains available for this stationary
    // king queenside castle.
    assert!(queenside.is_some());

    let mut played = position.clone();
    let key = played.key();
    let castle = "c1a1".parse().unwrap();
    let undo = played.make_move(castle).unwrap();
    assert_eq!(played.to_fen(), "4k3/8/8/8/8/8/8/2KR3R b - - 1 1");
    played.unmake_move(castle, undo);
    assert_eq!(played, position);
    assert_eq!(played.key(), key);
}

/// Used for verifying a Chess960 castle where the king already stands on
/// its final square.
///
/// Only the rook relocates in the resulting FEN, and unmaking the move must
/// restore the original position exactly.
#[test]
fn chess960_castle_handles_king_already_on_final_square() {
    let mut position = Position::from_fen("4k3/8/8/8/8/8/8/6KR w H - 0 1").unwrap();
    let mv = position.parse_uci_move("g1h1").unwrap();
    let original = position.clone();
    let undo = position.make_move(mv).unwrap();
    assert_eq!(position.to_fen(), "4k3/8/8/8/8/8/8/5RK1 b - - 1 1");
    position.unmake_move(mv, undo);
    assert_eq!(position, original);
}

/// Used for verifying that a Chess960 FEN still prints rook-source text when
/// a king-destination castle would name a stationary king or a legal step.
#[test]
fn chess960_by_fen_castle_text_round_trips_without_the_option() {
    for (fen, expected) in [
        ("4k3/8/8/8/8/8/8/6KR w H - 0 1", "g1h1"),
        ("4k3/8/8/8/8/8/8/5K1R w H - 0 1", "f1h1"),
    ] {
        let position = Position::from_fen_in_variant(fen, false).unwrap();
        assert!(position.is_chess960(), "{fen}");
        let castle = position.parse_uci_move(expected).unwrap();
        assert!(position.is_castling_move(castle), "{fen}: {expected}");
        let text = position.uci_move_string(castle, false);
        assert_eq!(text, expected, "{fen}");
        assert_eq!(position.parse_uci_move(&text), Ok(castle), "{fen}: {text}");
    }
}

/// Used for verifying that castling accepts rook-source text and moving-king aliases
/// without silently discarding a promotion suffix. Stationary kings still require
/// rook-source text because a context-free move cannot have identical endpoints.
#[test]
fn chess960_castle_aliases_reject_promotion_suffixes() {
    for (fen, castles) in [
        (
            "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",
            [("c1h1", "c1g1", false), ("c1a1", "c1c1", true)],
        ),
        (
            "4k3/8/8/8/8/8/8/R5KR w HA - 0 1",
            [("g1h1", "g1g1", true), ("g1a1", "g1c1", false)],
        ),
        (
            "r1k4r/8/8/8/8/8/8/4K3 b ha - 0 1",
            [("c8h8", "c8g8", false), ("c8a8", "c8c8", true)],
        ),
        (
            "r5kr/8/8/8/8/8/8/4K3 b ha - 0 1",
            [("g8h8", "g8g8", true), ("g8a8", "g8c8", false)],
        ),
    ] {
        let position = Position::from_fen(fen).unwrap();
        assert!(position.is_chess960(), "{fen}");
        for (canonical, alias, stationary) in castles {
            let castle = position.parse_uci_move(canonical).unwrap();
            assert_eq!(castle.to_string(), canonical, "{fen}");
            if stationary {
                assert!(position.parse_uci_move(alias).is_err(), "{fen}: {alias}");
            } else {
                assert_eq!(position.parse_uci_move(alias).unwrap(), castle, "{fen}");
            }
            for text in [canonical, alias] {
                for suffix in ['q', 'r', 'b', 'n'] {
                    let malformed = format!("{text}{suffix}");
                    assert!(
                        position.parse_uci_move(&malformed).is_err(),
                        "{fen}: accepted {malformed}"
                    );
                }
            }
        }
    }
}

/// Used for verifying that an exact legal king step takes precedence when its target also
/// names a castling destination; neither interpretation permits promotion metadata.
#[test]
fn chess960_castle_alias_preserves_ordinary_king_step() {
    let position = Position::from_fen("4k3/8/8/8/8/8/8/5K1R w H - 0 1").unwrap();
    for text in ["f1g1", "f1h1"] {
        assert_eq!(position.parse_uci_move(text).unwrap().to_string(), text);
        for suffix in ['q', 'r', 'b', 'n'] {
            let malformed = format!("{text}{suffix}");
            assert!(
                position.parse_uci_move(&malformed).is_err(),
                "accepted {malformed}"
            );
        }
    }
}

/// Used for verifying that promotion suffix validation retains every legal pawn-promotion kind
/// for both colors, including positions parsed in explicit Chess960 mode.
#[test]
fn pawn_promotion_suffixes_remain_valid_in_both_variants() {
    for (fen, stem) in [
        ("7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8"),
        ("7k/8/8/8/8/8/p7/7K b - - 0 1", "a2a1"),
    ] {
        for chess960 in [false, true] {
            let position = Position::from_fen_in_variant(fen, chess960).unwrap();
            for suffix in ['q', 'r', 'b', 'n'] {
                let text = format!("{stem}{suffix}");
                assert_eq!(
                    position.parse_uci_move(&text).unwrap().to_string(),
                    text,
                    "{fen}: chess960={chess960}"
                );
            }
        }
    }
}

/// Used for verifying that the UCI output format flag switches only castling
/// move targets.
///
/// Orthodox and Chess960 castles must render king-destination text in
/// standard mode and rook-destination text in Chess960 mode, while quiet
/// moves render identically in both modes.
#[test]
fn uci_move_format_switches_only_castling_targets() {
    let orthodox = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let orthodox_castle = orthodox.parse_uci_move("e1g1").unwrap();
    assert_eq!(orthodox.uci_move_string(orthodox_castle, false), "e1g1");
    assert_eq!(orthodox.uci_move_string(orthodox_castle, true), "e1h1");

    let chess960 = Position::from_fen("4k3/8/8/8/8/8/8/R1K4R w HA - 0 1").unwrap();
    let chess960_castle = chess960.parse_uci_move("c1g1").unwrap();
    assert_eq!(chess960_castle.to_string(), "c1h1");
    assert_eq!(chess960.uci_move_string(chess960_castle, false), "c1g1");
    assert_eq!(chess960.uci_move_string(chess960_castle, true), "c1h1");

    let quiet = chess960.parse_uci_move("c1d2").unwrap();
    assert_eq!(chess960.uci_move_string(quiet, false), "c1d2");
    assert_eq!(chess960.uci_move_string(quiet, true), "c1d2");
}

/// Used for verifying that making and unmaking every legal root move
/// restores each oracle position exactly.
///
/// Asserts full position equality plus unchanged repetition and
/// transposition keys after each make/unmake pair.
#[test]
fn all_root_moves_restore_every_cpw_position_exactly() {
    for (name, original, _) in oracle_rows() {
        let original_key = original.key();
        let original_tt_key = original.tt_key();
        for mv in original.legal_moves() {
            let mut position = original.clone();
            let undo = position.make_move(mv).unwrap();
            position.unmake_move(mv, undo);
            assert_eq!(position, original, "{name} failed to restore {mv}");
            assert_eq!(position.key(), original_key, "{name} key after {mv}");
            assert_eq!(
                position.tt_key(),
                original_tt_key,
                "{name} TT key after {mv}"
            );
        }
    }
}

/// Used for verifying that legal filtering preserves pseudo-legal move
/// order.
///
/// For every oracle position, the legal move list must be an in-order
/// subsequence of the pseudo-legal move list.
#[test]
fn legal_filtering_preserves_pseudo_legal_move_order() {
    for (name, position, _) in oracle_rows() {
        let pseudo = position.pseudo_legal_moves();
        let legal = position.legal_moves();
        let mut next = 0;
        for mv in legal {
            let offset = pseudo[next..]
                .iter()
                .position(|candidate| *candidate == mv)
                .unwrap_or_else(|| panic!("{name} lost generated move {mv}"));
            next += offset + 1;
        }
    }
}

/// Used for verifying that the repetition key canonicalizes the en-passant
/// square and ignores both move clocks.
///
/// A pinned, uncapturable en-passant square and different clocks must not
/// change the repetition key, while the transposition key still differs; a
/// genuinely capturable en-passant square must change the repetition key.
#[test]
fn repetition_key_canonicalizes_en_passant_and_ignores_clocks() {
    let pinned_ep = Position::from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 17 42").unwrap();
    let no_ep = Position::from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(pinned_ep.key(), no_ep.key());
    assert_ne!(pinned_ep.tt_key(), no_ep.tt_key());

    let legal_ep = Position::from_fen("k7/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
    let legal_ep_removed = Position::from_fen("k7/8/8/3pP3/8/8/8/4K3 w - - 0 1").unwrap();
    assert_ne!(legal_ep.key(), legal_ep_removed.key());
}

/// Used for verifying that the transposition key extends the repetition key
/// with both move clocks and the canonical en-passant field.
///
/// The expected key mixes the halfmove and fullmove clocks, then the
/// en-passant field, into the repetition key with FNV-style xor-and-multiply
/// steps. Each clock independently changes the TT key while leaving the
/// repetition key unchanged.
#[test]
fn transposition_key_extends_the_repetition_key_with_both_clocks() {
    const FNV_PRIME: u64 = 1_099_511_628_211;

    let position = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 17 42").unwrap();
    let mut expected = position.key();
    expected ^= 0x0011;
    expected = expected.wrapping_mul(FNV_PRIME);
    expected ^= 0x002a;
    expected = expected.wrapping_mul(FNV_PRIME);
    expected ^= 64;
    expected = expected.wrapping_mul(FNV_PRIME);
    assert_eq!(position.tt_key(), expected);

    let halfmove_changed = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 18 42").unwrap();
    let fullmove_changed = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 17 43").unwrap();
    assert_eq!(position.key(), halfmove_changed.key());
    assert_eq!(position.key(), fullmove_changed.key());
    assert_ne!(position.tt_key(), halfmove_changed.tt_key());
    assert_ne!(position.tt_key(), fullmove_changed.tt_key());
}

/// Equivalent input fields produce identical TT identity at the same clocks.
#[test]
fn transposition_key_agrees_for_equivalent_en_passant_inputs() {
    let raw_target = Position::from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
    let no_target = Position::from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(raw_target.key(), no_target.key());
    assert_eq!(raw_target.tt_key(), no_target.tt_key());
}

/// Used for verifying that en-passant captures and promotions make and
/// unmake exactly.
///
/// Each move must produce the expected resulting FEN, and unmaking it must
/// restore the original position.
#[test]
fn en_passant_and_promotion_make_unmake_exactly() {
    let mut ep = Position::from_fen("k7/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
    let ep_original = ep.clone();
    let ep_move = ep.parse_uci_move("e5d6").unwrap();
    let ep_undo = ep.make_move(ep_move).unwrap();
    assert_eq!(ep.to_fen(), "k7/8/3P4/8/8/8/8/4K3 b - - 0 1");
    ep.unmake_move(ep_move, ep_undo);
    assert_eq!(ep, ep_original);

    let mut promotion = Position::from_fen("7k/P7/8/8/8/8/8/7K w - - 0 1").unwrap();
    let promotion_original = promotion.clone();
    let promotion_move = promotion.parse_uci_move("a7a8q").unwrap();
    let promotion_undo = promotion.make_move(promotion_move).unwrap();
    assert_eq!(promotion.to_fen(), "Q6k/8/8/8/8/8/8/7K b - - 0 1");
    promotion.unmake_move(promotion_move, promotion_undo);
    assert_eq!(promotion, promotion_original);
}

/// Used for verifying, over thousands of walked positions, that the
/// incrementally maintained keys equal a fresh parse and that every legal move
/// unmakes exactly.
///
/// Both invariants have an oracle that costs nothing. `key`, `tt_key` and
/// `pawn_key` are built from state carried forward through `make_move`, so
/// re-parsing the position's own FEN recomputes them from scratch and any
/// incremental slip shows as a disagreement. And a move that does not unmake
/// exactly corrupts the search's board without corrupting perft, which counts
/// forward only -- `TEST-20260914-644` compared 672 positions against another
/// engine and could not have seen it.
///
/// Every legal move at every visited position is made and unmade, not just the
/// one the walk follows, so the rare ones are covered wherever they appear
/// rather than where a fixture put them.
#[test]
fn walked_positions_keep_their_keys_and_unmake_exactly() {
    // Chess960 starts as well, because castling is where an undo record has
    // the most to restore: two pieces move and either may land on the other's
    // square.
    let starts = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1",
        "nrbbnkqr/pppppppp/8/8/8/8/PPPPPPPP/NRBBNKQR w HBhb - 0 1",
    ];
    let mut positions = 0_u64;
    let mut unmakes = 0_u64;
    let mut chess960_flag_lost = 0_u64;
    for (index, start) in (0_u64..).zip(starts) {
        for game in 0..8_u64 {
            let mut walk = LegalWalk::new(
                Position::from_fen(start).unwrap(),
                0x2545_f491_4f6c_dd1d ^ ((index << 8) | game),
            );
            for _ply in 0..80 {
                let position = walk.position();
                let fen = position.to_fen();
                let fresh = Position::from_fen(&fen)
                    .unwrap_or_else(|error| panic!("{fen} failed to re-parse: {error}"));
                if position.is_chess960() == fresh.is_chess960() {
                    assert_eq!(position.key(), fresh.key(), "repetition key at {fen}");
                    assert_eq!(
                        position.tt_key(),
                        fresh.tt_key(),
                        "transposition key at {fen}"
                    );
                    assert_eq!(position.pawn_key(), fresh.pawn_key(), "pawn key at {fen}");
                } else {
                    // A Chess960 game that has lost every castling right
                    // writes `-`, and the flag is only set by parsing
                    // rook-file letters, so a fresh parse cannot know. The
                    // flag is hashed into the key, so the two legitimately
                    // differ -- but only here, which is what this branch
                    // pins. Within one game the flag never changes, so no
                    // search sees it.
                    assert!(
                        position.is_chess960() && !fresh.is_chess960(),
                        "only a walked Chess960 position may lose the flag: {fen}"
                    );
                    assert_eq!(
                        position.castling_rights().bits(),
                        0,
                        "the flag may only be lost with the last right: {fen}"
                    );
                    chess960_flag_lost += 1;
                }

                let mut probe = position.clone();
                for mv in position.legal_moves() {
                    let undo = probe.make_move(mv).unwrap();
                    probe.unmake_move(mv, undo);
                    assert_eq!(&probe, position, "{mv} did not unmake at {fen}");
                    unmakes += 1;
                }
                if walk.step().is_none() {
                    break;
                }
                positions += 1;
            }
        }
    }
    // A walk that ended immediately would satisfy every assertion above.
    assert!(positions > 1_000, "the walk was too short: {positions}");
    assert!(unmakes > 30_000, "too few moves exercised: {unmakes}");
    // And the Chess960 branch must actually have been taken, or its assertions
    // prove nothing.
    assert!(
        chess960_flag_lost > 0,
        "no walked Chess960 position lost its castling rights"
    );
}

/// Used for verifying that a null move is exactly reversible.
///
/// Making the null move must flip the side to move, clear the en-passant
/// square, keep the halfmove clock, and change the repetition key; unmaking
/// it must restore the position and both keys.
#[test]
fn null_move_is_exactly_reversible() {
    let mut position = Position::from_fen("k7/8/8/3pP3/8/8/8/4K3 w - d6 17 42").unwrap();
    let original = position.clone();
    let original_key = position.key();
    let original_tt_key = position.tt_key();
    let undo = position.make_null().unwrap();
    assert_eq!(position.side_to_move(), janus_core::Color::Black);
    assert_eq!(position.en_passant_square(), None);
    assert_eq!(position.halfmove_clock(), 17);
    assert_ne!(position.key(), original_key);
    position.unmake_null(undo);
    assert_eq!(position, original);
    assert_eq!(position.key(), original_key);
    assert_eq!(position.tt_key(), original_tt_key);
}
