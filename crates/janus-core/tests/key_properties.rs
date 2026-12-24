//! The repetition key's two properties, over random play.
//!
//! `perft_oracle.rs` pins keys for a frozen corpus and checks that make/unmake
//! restores one. Neither is the property a transposition table and a threefold
//! claim actually rest on:
//!
//! * **two move orders that reach the same position must agree** — otherwise a
//!   transposition is missed, and a repetition is not seen;
//! * **two different positions must not share a key** — otherwise the table
//!   answers with another position's score, and a threefold is claimed that
//!   never happened.
//!
//! Both are checked here against a canonical form derived from the position
//! itself rather than from a stored number, so the test needs no oracle. The
//! canonical form is exactly what [`janus_core::Position::key`] documents it
//! covers: placement, side to move, castling rights, the variant, and the
//! en-passant square **only when it enables a legal capture**. Clocks are
//! excluded from both, so a position revisited with a different halfmove count
//! is the same position here, which is what repetition means.

// Each test binary compiles the whole fuzz kit and uses only part of it.
#[allow(dead_code)]
mod common;

use common::{random_start, LegalWalk, SplitMix64};
use janus_core::{PieceKind, Position, Square};
use std::collections::HashMap;

/// Used for rendering the repetition-relevant state as text, for comparing two positions.
///
/// # Arguments
///
/// * `position` - position to describe
/// * `variant` - whether the walk is playing Chess960, which the key includes
///
/// # Returns
///
/// Placement, side to move, castling rights, the variant, and the en-passant
/// square only when some legal move captures onto it.
fn canonical(position: &Position, variant: bool) -> String {
    let fen = position.to_fen();
    let fields: Vec<&str> = fen.split_whitespace().collect();
    let target = fields[3];
    let capturable = target != "-"
        && position.legal_moves().iter().any(|mv| {
            mv.to().to_string() == target
                && position.piece_at(mv.to()).is_none()
                && position
                    .piece_at(mv.from())
                    .is_some_and(|piece| piece.kind == PieceKind::Pawn)
        });
    format!(
        "{} {} {} {} {}",
        fields[0],
        fields[1],
        fields[2],
        if capturable { target } else { "-" },
        u8::from(variant),
    )
}

/// Used for taking one random walk, recording every position it visits.
fn walk(
    seed: u64,
    plies: usize,
    variant: bool,
    start: &Position,
    by_state: &mut HashMap<String, u64>,
    by_key: &mut HashMap<u64, String>,
    counters: &mut [usize; 3],
) {
    let mut walk = LegalWalk::new(start.clone(), seed);
    for _ in 0..plies {
        let position = walk.position();
        let state = canonical(position, variant);
        let key = position.key();
        if state.split_whitespace().nth(3) != Some("-") {
            counters[1] += 1;
        }
        if state.split_whitespace().nth(2) != Some("-") {
            counters[2] += 1;
        }
        counters[0] += 1;

        if let Some(previous) = by_state.insert(state.clone(), key) {
            assert_eq!(
                previous, key,
                "the same position produced two keys: {state}"
            );
        }
        if let Some(previous) = by_key.insert(key, state.clone()) {
            assert_eq!(
                previous, state,
                "two positions share key {key:#018x}: {previous} against {state}"
            );
        }

        if walk.step().is_none() {
            break;
        }
    }
}

/// Used for rebuilding one position with a different en-passant field.
///
/// # Arguments
///
/// * `position` - position to copy
/// * `variant` - Chess960 dialect to parse in
/// * `target` - en-passant field text, `"-"` to clear it
///
/// # Returns
///
/// The same position with that en-passant field.
fn with_en_passant(position: &Position, variant: bool, target: &str) -> Position {
    let fen = position.to_fen();
    let mut fields: Vec<String> = fen.split_whitespace().map(ToOwned::to_owned).collect();
    target.clone_into(&mut fields[3]);
    Position::from_fen_in_variant(&fields.join(" "), variant)
        .expect("changing only the en-passant field keeps the position legal")
}

#[test]
fn a_fen_round_trip_ignores_rooks_whose_castling_rights_were_lost() {
    let mut position = Position::start();
    for text in [
        "g1f3", "g8f6", "h1g1", "h8g8", "g1h1", "g8h8", "b1c3", "b8c6", "a1b1", "a8b8", "b1a1",
        "b8a8",
    ] {
        let mv = position.parse_uci_move(text).unwrap();
        position.make_move(mv).unwrap();
    }
    let fen = "r1bqkb1r/pppppppp/2n2n2/8/8/2N2N2/PPPPPPPP/R1BQKB1R w - - 12 7";
    let parsed = Position::from_fen(fen).unwrap();
    assert_eq!(position.to_fen(), fen);
    assert_eq!(position.key(), parsed.key());
    assert_eq!(position.tt_key(), parsed.tt_key());
    assert_eq!(position.pawn_key(), parsed.pawn_key());
    assert_eq!(position, parsed);
}

#[test]
fn position_equality_distinguishes_active_castling_rooks_in_chess960() {
    let outer = Position::from_fen_in_variant("4k3/8/8/8/8/8/8/4K1RR w H - 0 1", true).unwrap();
    let inner = Position::from_fen_in_variant("4k3/8/8/8/8/8/8/4K1RR w G - 0 1", true).unwrap();
    assert_eq!(outer.castling_rights(), inner.castling_rights());
    assert_ne!(outer, inner);
}

#[test]
fn position_equality_distinguishes_clocks_and_variant() {
    let fen = "4k3/8/8/4p3/8/8/8/4K3 w - - 0 2";
    let original = Position::from_fen(fen).unwrap();
    let chess960 = Position::from_fen_in_variant(fen, true).unwrap();
    assert_ne!(original, chess960);

    for fen in [
        "4k3/8/8/4p3/8/8/8/4K3 w - - 1 2",
        "4k3/8/8/4p3/8/8/8/4K3 w - - 0 3",
    ] {
        let changed = Position::from_fen(fen).unwrap();
        assert_eq!(original.key(), changed.key());
        assert_ne!(original, changed);
    }
}

/// A played double push records an adjacent pawn even when pinned.
/// The legal right depends on whether *any* candidate can capture.
#[test]
fn double_push_history_and_capture_right_are_distinct() {
    for (fen, push, hint, legal) in [
        (janus_core::START_FEN, "e2e4", None, false),
        (
            "8/8/8/8/k3p2Q/8/3P4/3K4 w - - 0 1",
            "d2d4",
            Some("d3"),
            false,
        ),
        (
            "2k5/8/8/8/2p1p3/8/3P4/2R1K3 w - - 0 1",
            "d2d4",
            Some("d3"),
            true,
        ),
        (
            "2r1k3/3p4/8/2P1P3/8/8/8/2K5 b - - 0 1",
            "d7d5",
            Some("d6"),
            true,
        ),
    ] {
        let mut position = Position::from_fen(fen).unwrap();
        let mv = position.parse_uci_move(push).unwrap();
        let undo = position.make_move(mv).unwrap();
        let target = hint.map(|s| s.parse::<Square>().unwrap());
        assert_eq!(position.double_push_history_square(), target, "{fen}");
        assert_eq!(
            position.en_passant_square(),
            target.filter(|_| legal),
            "{fen}"
        );
        assert_eq!(
            position.tt_key_with_history_from_repetition_key(position.key()) != position.tt_key(),
            target.is_some() && !legal,
            "{fen}"
        );
        position.unmake_move(mv, undo);
        assert_eq!(position.to_fen(), fen);
        assert_eq!(position.double_push_history_square(), None);
    }
}

/// Moving a knight onto the en-passant target is a quiet move. A rook
/// or king can also decline the capture while giving up castling rights.
#[test]
fn quiet_piece_moves_expire_and_restore_en_passant() {
    let fen = "r3k2r/8/8/8/2pP1n2/8/8/4K3 b kq d3 0 7";
    let original = Position::from_fen(fen).unwrap();
    let mut position = original.clone();
    for (uci, child) in [
        ("f4d3", "r3k2r/8/8/8/2pP4/3n4/8/4K3 w kq - 1 8"),
        ("a8a7", "4k2r/r7/8/8/2pP1n2/8/8/4K3 w k - 1 8"),
        ("h8h7", "r3k3/7r/8/8/2pP1n2/8/8/4K3 w q - 1 8"),
        ("e8f8", "r4k1r/8/8/8/2pP1n2/8/8/4K3 w - - 1 8"),
    ] {
        let mv = position.parse_uci_move(uci).unwrap();
        let undo = position.make_move(mv).unwrap();
        let expected = Position::from_fen(child).unwrap();
        assert_eq!(position.to_fen(), child);
        assert_eq!(position.double_push_history_square(), None);
        assert_eq!(position.structure_keys(), expected.structure_keys());
        assert_eq!(position.tt_key(), expected.tt_key());
        position.unmake_move(mv, undo);
        assert_eq!(position.to_fen(), fen);
        assert_eq!(
            position.double_push_history_square(),
            original.double_push_history_square()
        );
        assert_eq!(position.structure_keys(), original.structure_keys());
        assert_eq!(position.tt_key(), original.tt_key());
    }
}

#[test]
fn en_passant_field_is_canonical_on_every_construction_path() {
    for (before, push, supplied, canonical, captures) in [
        (
            janus_core::START_FEN,
            "e2e4",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            &[][..],
        ),
        (
            "8/8/8/8/k3p2Q/8/3P4/3K4 w - - 0 1",
            "d2d4",
            "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
            "8/8/8/8/k2Pp2Q/8/8/3K4 b - - 0 1",
            &[],
        ),
        (
            "k7/3p4/8/4P3/8/8/8/4K3 b - - 0 1",
            "d7d5",
            "k7/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
            "k7/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
            &["e5d6"],
        ),
        (
            "2k5/8/8/8/2p1p3/8/3P4/2R1K3 w - - 0 1",
            "d2d4",
            "2k5/8/8/8/2pPp3/8/8/2R1K3 b - d3 0 1",
            "2k5/8/8/8/2pPp3/8/8/2R1K3 b - d3 0 1",
            &["e4d3"],
        ),
    ] {
        let target = supplied.split_whitespace().nth(3).unwrap();
        let expected_target = (!captures.is_empty()).then(|| target.parse::<Square>().unwrap());
        let expected = Position::from_fen(canonical).unwrap();
        let strict = Position::from_fen(supplied).unwrap();
        let (tolerant, repairs) = Position::from_fen_tolerant_in_variant(supplied, false).unwrap();
        let mut made = Position::from_fen(before).unwrap();
        let mv = made.parse_uci_move(push).unwrap();
        made.make_move(mv).unwrap();

        for (path, position) in [("strict", strict), ("tolerant", tolerant), ("move", made)] {
            assert_eq!(
                position.en_passant_square(),
                expected_target,
                "{path}: {supplied}"
            );
            assert_eq!(position.to_fen(), canonical, "{path}: {supplied}");
            assert_eq!(position.key(), expected.key(), "{path}: {supplied}");
            assert_eq!(position.tt_key(), expected.tt_key(), "{path}: {supplied}");
            assert_eq!(position, expected, "{path}: {supplied}");
            let actual_captures: Vec<_> = position
                .legal_moves()
                .into_iter()
                .filter(|&mv| mv.to().to_string() == target && position.is_capture(mv))
                .map(|mv| mv.to_string())
                .collect();
            assert_eq!(actual_captures, captures, "{path}: {supplied}");
        }

        if captures.is_empty() {
            assert_eq!(
                repairs,
                [format!("uncapturable en-passant square {target}; cleared")]
            );
        } else {
            assert!(repairs.is_empty(), "{supplied}: {repairs:?}");
            let cleared = with_en_passant(&expected, false, "-");
            assert_ne!(expected, cleared, "{supplied}");
            assert_ne!(expected.key(), cleared.key(), "{supplied}");
            assert_ne!(expected.tt_key(), cleared.tt_key(), "{supplied}");
        }
    }
}

/// Used for verifying that a position survives its own FEN, over random play.
///
/// `perft_oracle.rs` round-trips the **corpus** FENs and three hand-written
/// Chess960 castling cases. Arbitrary positions are not covered, and the
/// printer and the parser are the two halves of one agreement: `FIX-20260915-671`
/// was a dialect disagreement between them that a corpus did not reach.
///
/// The check is `from_fen(to_fen(p)) == p` **and** that the two agree on the
/// repetition key, which catches a field that prints but does not parse back.
#[test]
fn every_position_survives_its_own_fen() {
    let mut checked = 0_usize;
    let mut castling_seen = 0_usize;
    for (variant, start) in [
        (false, Position::start()),
        (
            true,
            Position::from_fen_in_variant(
                "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1",
                true,
            )
            .expect("the Chess960 seed is legal"),
        ),
    ] {
        for seed in 0..80_u64 {
            let mut walk = LegalWalk::new(
                start.clone(),
                0x4645_4e20_726f_756e ^ seed ^ (u64::from(variant) << 32),
            );
            for _ in 0..50 {
                let position = walk.position();
                let printed = position.to_fen();
                let parsed = Position::from_fen_in_variant(&printed, variant)
                    .unwrap_or_else(|error| panic!("{printed} did not parse back: {error}"));
                assert_eq!(parsed.to_fen(), printed, "the FEN of {printed} is unstable");
                assert_eq!(
                    position, &parsed,
                    "{printed} parsed back to a different position"
                );
                assert_eq!(
                    parsed.key(),
                    position.key(),
                    "{printed} parsed back to a different key"
                );
                assert_eq!(
                    parsed.legal_moves().len(),
                    position.legal_moves().len(),
                    "{printed} parsed back with a different move count"
                );
                checked += 1;
                if printed.split_whitespace().nth(2) != Some("-") {
                    castling_seen += 1;
                }
                if walk.step().is_none() {
                    break;
                }
            }
        }
    }
    assert!(
        checked > 5_000,
        "only {checked} positions were round-tripped"
    );
    assert!(
        castling_seen > 1_000,
        "only {castling_seen} positions still had castling rights"
    );
}

/// Compare replay with strict FEN canonicalization after each random double
/// push. Supply the skipped square explicitly so the parser also sees targets
/// for which the move path removed the field.
#[test]
fn an_en_passant_square_reaches_the_key_only_when_it_can_be_captured() {
    let (mut phantom, mut real) = (0, 0);
    for seed in 0..400_u64 {
        let mut walk = LegalWalk::new(Position::start(), 0x456e_5061_7373_616e ^ seed);
        for _ in 0..40 {
            let Some(chosen) = walk.step() else {
                break;
            };
            let position = walk.position();
            // The piece now on the destination is the one that moved: a
            // double push neither promotes nor castles.
            let mover = position.piece_at(chosen.to()).map(|piece| piece.kind);
            let double_push = mover == Some(PieceKind::Pawn)
                && chosen.from().rank().abs_diff(chosen.to().rank()) == 2;
            if !double_push {
                continue;
            }
            // The square the pawn skipped, which is the en-passant target
            // whether or not anything can capture onto it.
            let skipped = Square::new((chosen.from().index() + chosen.to().index()) / 2)
                .expect("the midpoint of a double push is a square");
            let written = with_en_passant(position, false, &skipped.to_string());
            let cleared = with_en_passant(position, false, "-");
            let printed = written.to_fen();
            let capturable = canonical(&written, false).split_whitespace().nth(3) != Some("-");
            assert_eq!(
                &written, position,
                "the double push disagrees with FEN: {printed}"
            );
            if capturable {
                real += 1;
                assert_eq!(written.en_passant_square(), Some(skipped), "{printed}");
                assert_ne!(
                    written.key(),
                    cleared.key(),
                    "a capturable en-passant square did not reach the key: {printed}"
                );
            } else {
                phantom += 1;
                assert_eq!(written.en_passant_square(), None, "{printed}");
                assert_eq!(
                    written.key(),
                    cleared.key(),
                    "an uncapturable en-passant square reached the key: {printed}"
                );
            }
        }
    }
    assert!(phantom > 200, "only {phantom} phantom en-passant squares");
    assert!(real > 5, "only {real} capturable en-passant squares");
}

/// Used for verifying that the repetition key identifies exactly the state it
/// documents, over thousands of positions from random play.
#[test]
fn the_repetition_key_agrees_with_the_state_it_claims_to_cover() {
    let mut by_state: HashMap<String, u64> = HashMap::new();
    let mut by_key: HashMap<u64, String> = HashMap::new();
    // positions, en-passant-active positions, positions with castling rights
    let mut counters = [0_usize; 3];

    let orthodox = Position::start();
    for seed in 0..120_u64 {
        walk(
            0x5265_7065_7469_7469 ^ seed,
            60,
            false,
            &orthodox,
            &mut by_state,
            &mut by_key,
            &mut counters,
        );
    }
    // A Chess960 start, because the key hashes the variant and the rook
    // identity of active rights, which orthodox play never varies.
    let castled = Position::from_fen_in_variant(
        "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1",
        true,
    )
    .expect("the Chess960 seed is legal");
    for seed in 0..40_u64 {
        walk(
            0x3936_3020_7374_6172 ^ seed,
            60,
            true,
            &castled,
            &mut by_state,
            &mut by_key,
            &mut counters,
        );
    }

    // The walk has to have covered the cases the key treats specially, or the
    // properties above are vacuous where it matters most.
    assert!(
        counters[0] > 5_000,
        "only {} positions were visited",
        counters[0]
    );
    assert!(
        counters[1] > 50,
        "only {} positions had a capturable en-passant square",
        counters[1]
    );
    assert!(
        counters[2] > 1_000,
        "only {} positions had castling rights",
        counters[2]
    );
    assert!(
        by_state.len() > 4_000,
        "only {} distinct positions were seen",
        by_state.len()
    );
}

/// Used for verifying every incrementally maintained key against a fresh parse,
/// and make/unmake against the original, over ten thousand random games.
///
/// `perft_oracle.rs` does this for twenty-four games, which is enough to show
/// the property holds and too few to reach the rare combinations an incremental
/// update gets wrong: a castle that captures nothing next to a promotion that
/// captures a rook with rights, an en-passant capture along the fifth rank, a
/// Chess960 king and rook swapping squares. Each position of each game is
/// printed and parsed back in the walk's own dialect; the repetition key, the
/// transposition key and the pawn key must all equal the incrementally
/// maintained ones, and one random legal move must unmake exactly. Games start
/// from an orthodox array, one of the twelve named Chess960 starts or any of
/// the 960, a third of them in the Chess960 dialect, and the seed is fixed so a
/// failure reproduces.
#[test]
#[ignore = "10,000 random games; run in release by the slow gate"]
fn ten_thousand_random_games_keep_every_incremental_key_and_unmake_exactly() {
    const GAMES: u64 = 10_000;
    const PLIES: usize = 60;
    let mut rng = SplitMix64::new(0x4b65_7973_3130_6b21);
    let (mut positions, mut castling, mut en_passant, mut promotions) =
        (0_u64, 0_u64, 0_u64, 0_u64);
    for game in 0..GAMES {
        let chess960 = game % 3 == 0;
        let start = random_start(&mut rng, chess960);
        let mut walk = LegalWalk::new(start, rng.next_u64());
        for _ in 0..PLIES {
            let position = walk.position();
            let fen = position.to_fen();
            let fresh = Position::from_fen_in_variant(&fen, chess960)
                .unwrap_or_else(|error| panic!("{fen} failed to re-parse: {error}"));
            assert_eq!(position.key(), fresh.key(), "repetition key at {fen}");
            assert_eq!(
                position.tt_key(),
                fresh.tt_key(),
                "transposition key at {fen}"
            );
            assert_eq!(position.pawn_key(), fresh.pawn_key(), "pawn key at {fen}");
            positions += 1;
            if fen.split_whitespace().nth(2) != Some("-") {
                castling += 1;
            }
            if fen.split_whitespace().nth(3) != Some("-") {
                en_passant += 1;
            }

            let legal = position.legal_moves();
            if let Some(&probe_move) = legal.get(rng.below(legal.len().max(1))) {
                if probe_move.promotion().is_some() {
                    promotions += 1;
                }
                let mut probe = position.clone();
                let undo = probe
                    .make_move(probe_move)
                    .expect("a legal move must apply");
                probe.unmake_move(probe_move, undo);
                assert_eq!(&probe, position, "{probe_move} did not unmake at {fen}");
                assert_eq!(
                    probe.key(),
                    position.key(),
                    "unmake changed the key at {fen}"
                );
            }
            if walk.step().is_none() {
                break;
            }
        }
    }
    // A run that ended at once would satisfy every assertion above, and so
    // would one that never reached the cases the update paths special-case.
    assert!(
        positions > 200_000,
        "only {positions} positions were checked"
    );
    assert!(
        castling > 50_000,
        "only {castling} positions had castling rights"
    );
    assert!(
        en_passant > 500,
        "only {en_passant} positions had an en-passant square"
    );
    assert!(promotions > 100, "only {promotions} probed moves promoted");
}
