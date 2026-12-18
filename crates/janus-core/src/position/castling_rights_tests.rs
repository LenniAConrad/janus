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
