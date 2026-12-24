//! Tests for the four-bit castling-permission mask.

use super::*;

/// Used for pinning the four permission constants to distinct low bits in
/// FEN order (`K`, `Q`, `k`, `q`).
#[test]
fn permission_constants_are_distinct_low_bits() {
    let rights = CastlingRight::ALL;
    assert_eq!(rights.map(CastlingRight::bit), [1, 2, 4, 8]);
}

/// Used for proving `insert`, `contains`, and `bits` over every subset of
/// the four permissions.
///
/// Each of the sixteen masks is built bit by bit from the default, then every
/// single right is queried, so `contains` cannot confuse two sides.
#[test]
fn insert_and_contains_agree_over_every_subset() {
    let rights = CastlingRight::ALL;
    assert_eq!(CastlingRights::default().bits(), 0);
    for subset in 0..16_u8 {
        let mut mask = CastlingRights::default();
        for (bit, right) in rights.into_iter().enumerate() {
            if subset >> bit & 1 == 1 {
                mask.insert(right);
            }
        }
        assert_eq!(mask.bits(), subset);
        for (bit, right) in rights.into_iter().enumerate() {
            assert_eq!(mask.contains(right), subset >> bit & 1 == 1);
        }
        // Inserting a right already present changes nothing.
        let mut again = mask;
        for right in rights.into_iter().filter(|&right| mask.contains(right)) {
            again.insert(right);
        }
        assert_eq!(again, mask);
        assert_eq!(mask.any_for(Color::White), subset & 0b0011 != 0);
        assert_eq!(mask.any_for(Color::Black), subset & 0b1100 != 0);
    }
}

/// Used for pinning `for_side` to the four permission constants and
/// `castle_king_target` to the FIDE g- and c-file squares.
///
/// Both are public so the rules code and the BT4 encoder share one mapping
/// instead of restating it.
#[test]
fn side_maps_to_its_permission_and_king_target() {
    let cases = [
        (Color::White, true, CastlingRight::WhiteKingside, Square::G1),
        (
            Color::White,
            false,
            CastlingRight::WhiteQueenside,
            Square::C1,
        ),
        (Color::Black, true, CastlingRight::BlackKingside, Square::G8),
        (
            Color::Black,
            false,
            CastlingRight::BlackQueenside,
            Square::C8,
        ),
    ];
    for (color, kingside, right, king_to) in cases {
        assert_eq!(CastlingRight::for_side(color, kingside), right);
        assert_eq!(right.color(), color);
        assert_eq!(right.is_kingside(), kingside);
        assert_eq!(Position::castle_king_target(color, kingside), king_to);
    }
}

#[test]
fn typed_rights_and_king_squares_survive_chess960_swap_and_undo() {
    let fen = "4k3/8/8/8/8/8/8/5KR1 w G - 0 1";
    let mut position = Position::from_fen(fen).unwrap();
    let original = position.clone();
    let king: Square = position.king_square(Color::White);
    let right = CastlingRight::for_side(Color::White, true);
    let key = position.key();
    assert_eq!(king, Square::F1);
    assert_eq!(position.castling_rook_square(right), Some(Square::G1));

    let castle = position.parse_uci_move("f1g1").unwrap();
    let undo = position.make_move(castle).unwrap();
    assert!(undo.was_castle());
    assert_eq!(position.king_square(Color::White), Square::G1);
    assert_eq!(position.castling_rook_square(right), None);
    position.unmake_move(castle, undo);

    assert_eq!(position, original);
    assert_eq!(position.key(), key);
}

#[test]
fn chess960_castles_match_rebuilt_positions_for_every_start_file_pair() {
    // Keep an enemy pawn rank in place so every rook file is possible.
    // Include both stationary pieces, crossed paths and the exact swap.
    for black in [false, true] {
        for king in 1_u8..=6 {
            for rook in (0_u8..8).filter(|&file| file != king) {
                let mut rank = String::new();
                let mut empty = 0_u8;
                for file in 0..8 {
                    if file != king && file != rook {
                        empty += 1;
                        continue;
                    }
                    if empty != 0 {
                        rank.push(char::from(b'0' + empty));
                        empty = 0;
                    }
                    rank.push(if file == king { 'K' } else { 'R' });
                }
                if empty != 0 {
                    rank.push(char::from(b'0' + empty));
                }
                let after = if rook > king { "5RK1" } else { "2KR4" };
                let (fen, expected, row) = if black {
                    let right = char::from(b'a' + rook);
                    (
                        format!(
                            "{}/8/8/8/8/8/PPPPPPPP/4K3 b {right} - 9 18",
                            rank.to_ascii_lowercase()
                        ),
                        format!(
                            "{}/8/8/8/8/8/PPPPPPPP/4K3 w - - 10 19",
                            after.to_ascii_lowercase()
                        ),
                        0,
                    )
                } else {
                    let right = char::from(b'A' + rook);
                    (
                        format!("4k3/pppppppp/8/8/8/8/8/{rank} w {right} - 9 18"),
                        format!("4k3/pppppppp/8/8/8/8/8/{after} b - - 10 18"),
                        7,
                    )
                };
                let mut position = Position::from_fen_in_variant(&fen, true).unwrap();
                let expected = Position::from_fen_in_variant(&expected, true).unwrap();
                let mv = Move::new(
                    Square::from_file_row(king, row).unwrap(),
                    Square::from_file_row(rook, row).unwrap(),
                    None,
                );
                assert!(position.is_legal(mv), "{fen}");
                assert_castle_round_trip(&mut position, mv, &expected);
            }
        }
    }
}

fn assert_castle_round_trip(position: &mut Position, mv: Move, expected: &Position) {
    assert!(!position.in_check_cached());
    let original = position.clone();
    let undo = position.make_move(mv).unwrap();
    assert!(undo.was_castle());
    assert_eq!(undo.captured(), None);
    assert_eq!(&*position, expected);
    assert_eq!(position.structure_keys(), expected.structure_keys());
    assert_eq!(position.key(), expected.key());
    assert_eq!(position.tt_key(), expected.tt_key());
    assert_eq!(position.double_push_history, None);
    assert_eq!(
        position.in_check_cached(),
        expected.in_check(expected.side_to_move())
    );
    position.unmake_move(mv, undo);
    assert_eq!(*position, original);
    assert_eq!(position.structure_keys(), original.structure_keys());
    assert_eq!(position.key(), original.key());
    assert_eq!(position.checkers, original.checkers);
    assert_eq!(position.double_push_history, original.double_push_history);
}

#[test]
fn orthodox_castles_clear_ep_and_preserve_opposing_rights_and_clock_limits() {
    for (before, text, after) in [
        (
            "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 42",
            "e1g1",
            "r3k2r/8/8/3pP3/8/8/8/R4RK1 b kq - 1 42",
        ),
        (
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 65535 65535",
            "e8c8",
            "2kr3r/8/8/8/8/8/8/R3K2R w KQ - 65535 65535",
        ),
    ] {
        let mut position = Position::from_fen(before).unwrap();
        let expected = Position::from_fen(after).unwrap();
        let mv = position.parse_uci_move(text).unwrap();
        assert_castle_round_trip(&mut position, mv, &expected);
    }
}

#[test]
fn blocked_castle_leaves_both_destination_conflicts_unchanged() {
    for rank in ["4K1NR", "4KB1R"] {
        let fen = format!("4k3/8/8/8/8/8/8/{rank} w K - 8 22");
        let mut position = Position::from_fen(&fen).unwrap();
        assert!(!position.in_check_cached());
        let original = position.clone();
        let castle = Move::new(Square::E1, Square::G1, None);
        assert!(position.make_move(castle).is_err());
        assert_eq!(position, original);
        assert_eq!(position.checkers, original.checkers);
        assert_eq!(position.structure_keys(), original.structure_keys());
        assert_eq!(position.key(), original.key());
    }
}

#[test]
fn castling_validator_rejects_inconsistent_rook_metadata() {
    let mut position = Position::start();
    let kingside = CastlingRight::WhiteKingside.slot();

    // FEN parsing pairs each active right with a rook square on its own side.
    position.castling_rooks[kingside] = None;
    assert_eq!(
        position.validate_castling().unwrap_err().message(),
        "castling right has no rook square",
    );

    position.castling_rooks[kingside] = Some(Square::A1);
    assert_eq!(
        position.validate_castling().unwrap_err().message(),
        "castling rook is on the wrong side of its king",
    );
}

/// The home squares provide a reference independent of the piece-based
/// update. Include two rooks on one wing, a capture by a promoting pawn,
/// a rook capturing the opposite rook and a Chess960 king/rook swap.
#[test]
fn moves_revoke_exactly_the_rights_bound_to_the_changed_squares() {
    for fen in [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "r3k2r/1P4P1/8/8/8/8/1p4p1/R3K2R w KQkq - 0 1",
        "r3k2r/1P4P1/8/8/8/8/1p4p1/R3K2R b KQkq - 0 1",
        "4k3/8/8/8/8/8/8/4KR1R w F - 0 1",
        "4k3/8/8/8/8/8/8/4KR1R w H - 0 1",
        "4k3/8/8/8/8/8/8/5KR1 w G - 0 1",
    ] {
        let root = Position::from_fen(fen).unwrap();
        let mut child = root.clone();
        for mv in root.legal_moves() {
            let changed = [mv.from(), mv.to()];
            let undo = child.make_move(mv).unwrap();
            for right in CastlingRight::ALL {
                let expected = root.castling_rook_square(right).filter(|rook| {
                    !changed.contains(rook) && !changed.contains(&root.king_square(right.color()))
                });
                assert_eq!(child.castling_rook_square(right), expected, "{fen} {mv}");
            }
            child.unmake_move(mv, undo);
            assert_eq!(child, root);
        }
    }
}
