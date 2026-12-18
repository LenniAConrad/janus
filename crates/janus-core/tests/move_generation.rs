//! Differential coverage for move order and the single-move legality query.

use janus_core::{Move, Position};

// All 64 by 64 square pairs with each of the five promotion codes.
const ENCODINGS: u16 = 0x5000;

const CASES: [(&str, bool); 12] = [
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        false,
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        false,
    ),
    ("r1r1k3/1P6/8/8/8/8/1p6/R1R1K3 w - - 0 1", false),
    ("r1r1k3/1P6/8/8/8/8/1p6/R1R1K3 b - - 0 1", false),
    ("k7/8/8/r4pPK/8/8/8/8 w - f6 0 1", false),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", false),
    ("4r1k1/8/8/8/1b6/8/8/4K3 w - - 0 1", false),
    ("4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1", false),
    ("1k6/8/8/8/8/8/8/5KR1 w G - 0 1", true),
    ("1k6/8/8/8/8/8/8/6KR w H - 0 1", true),
    ("1k6/8/8/8/8/8/8/2RK4 w C - 0 1", true),
    ("7k/8/8/8/8/8/8/rRK5 w B - 0 1", true),
];

/// Deterministic walks extend the fixtures to reachable positions in both
/// variants. Order-sensitive selection also detects changes along the walks.
fn walk(mut check: impl FnMut(&Position, &[Move])) {
    for (i, (fen, chess960)) in CASES.into_iter().enumerate() {
        let mut position = Position::from_fen_in_variant(fen, chess960)
            .unwrap_or_else(|error| panic!("fixture {fen}: {error}"));
        for ply in 0..24 {
            let moves = position.legal_moves();
            check(&position, &moves);
            if moves.is_empty() {
                break;
            }
            let index = (ply * 43 + i * 17) % moves.len();
            position.make_move(moves[index]).expect("legal walk move");
        }
    }
}

#[test]
fn move_order_matches_the_parent() {
    // Mix each list boundary before its encoded moves. The value freezes the
    // sequences emitted by 07d0488a, including castling and promotion order.
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    walk(|_, legal| {
        for value in
            std::iter::once(legal.len() as u64).chain(legal.iter().map(|mv| u64::from(mv.raw())))
        {
            hash = (hash ^ value).wrapping_mul(0x100_0000_01b3);
        }
    });
    assert_eq!(hash, 0xfb31_6b4d_ba69_6af9);
}

#[test]
fn single_move_and_reusable_lists_agree_with_full_generation() {
    let mut moves = Vec::with_capacity(256);
    let capacity = moves.capacity();
    let mut present = vec![false; usize::from(ENCODINGS)];
    walk(|position, legal| {
        position.legal_moves_into(&mut moves);
        assert_eq!(moves, legal);
        let expected_tactical: Vec<_> = legal
            .iter()
            .copied()
            .filter(|mv| position.is_capture(*mv) || mv.promotion().is_some())
            .collect();
        let expected_quiet: Vec<_> = legal
            .iter()
            .copied()
            .filter(|mv| !position.is_capture(*mv) && mv.promotion().is_none())
            .collect();
        position.legal_tactical_moves_into(&mut moves);
        assert_eq!(moves, expected_tactical);
        assert_eq!(position.legal_tactical_moves(), expected_tactical);
        position.legal_quiet_moves_into(&mut moves);
        assert_eq!(moves, expected_quiet);

        present.fill(false);
        for mv in legal {
            present[usize::from(mv.raw())] = true;
        }
        for (raw, &expected) in (0..ENCODINGS).zip(&present) {
            let mv = Move::from_raw(raw).expect("valid encoded move");
            assert_eq!(position.is_legal(mv), expected, "{position:?}: {mv}");
        }
        assert_eq!(moves.capacity(), capacity);
    });
}
