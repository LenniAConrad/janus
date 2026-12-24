//! Differential coverage for move order and the single-move legality query.

use janus_core::{Move, Position, Square};

// All 64 by 64 square pairs with each of the five promotion codes.
const ENCODINGS: u16 = 0x5000;

/// File and rank distance for the independent three-piece reference.
fn adjacent(a: Square, b: Square) -> bool {
    a.file().abs_diff(b.file()).max(a.rank().abs_diff(b.rank())) == 1
}

/// The defending king has left its old square. Only the attacking king
/// can block the ray, and landing on the slider captures it.
fn attacked(target: Square, king: Square, slider: Square, queen: bool) -> bool {
    if target == king || adjacent(target, king) {
        return true;
    }
    if target == slider {
        return false;
    }
    let dx = i16::from(target.file()) - i16::from(slider.file());
    let dy = i16::from(target.row()) - i16::from(slider.row());
    if dx != 0 && dy != 0 && (!queen || dx.abs() != dy.abs()) {
        return false;
    }
    let step = dx.signum() + 8 * dy.signum();
    let mut at = i16::from(slider.index()) + step;
    while at != i16::from(target.index()) {
        if at == i16::from(king.index()) {
            return false;
        }
        at += step;
    }
    true
}

/// Build a board without assuming anything about Janus's attack tables.
fn ending_fen(from: Square, king: Square, slider: Square, piece: char) -> String {
    let mut board = ['.'; 64];
    let white = piece.is_ascii_lowercase();
    board[usize::from(from.index())] = if white { 'K' } else { 'k' };
    board[usize::from(king.index())] = if white { 'k' } else { 'K' };
    board[usize::from(slider.index())] = piece;
    let mut fen = String::with_capacity(40);
    for rank in board.chunks_exact(8) {
        if !fen.is_empty() {
            fen.push('/');
        }
        let mut empty = 0;
        for &cell in rank {
            if cell == '.' {
                empty += 1;
            } else {
                if empty > 0 {
                    fen.push(char::from(b'0' + empty));
                    empty = 0;
                }
                fen.push(cell);
            }
        }
        if empty > 0 {
            fen.push(char::from(b'0' + empty));
        }
    }
    fen.push_str(if white { " w - - 0 1" } else { " b - - 0 1" });
    fen
}

/// Check the existence query directly. Perft can still agree if a separate
/// mate or stalemate shortcut incorrectly rules out the last legal move.
fn check_ending(
    from: Square,
    king: Square,
    slider: Square,
    piece: char,
    steps: &[Square],
) -> (bool, bool) {
    let fen = ending_fen(from, king, slider, piece);
    let position = Position::from_fen(&fen).unwrap();
    let unsafe_square = |sq| attacked(sq, king, slider, piece.eq_ignore_ascii_case(&'q'));
    let mut expected = 0_u64;
    for &to in steps {
        let legal = !unsafe_square(to);
        assert_eq!(
            position.is_legal(Move::new(from, to, None)),
            legal,
            "{fen} {to}"
        );
        if legal {
            expected |= to.bit();
        }
    }
    let check = unsafe_square(from);
    let mut view = position.check_info();
    assert_eq!(view.in_check(), check, "{fen}");
    assert_eq!(view.has_legal_move(), expected != 0, "{fen}");
    let mut moves = Vec::new();
    view.legal_moves_into(&mut moves);
    let mask = |moves: &[Move]| moves.iter().fold(0, |bits, mv| bits | mv.to().bit());
    assert_eq!(mask(&moves), expected, "{fen}");
    assert_eq!(moves.len(), expected.count_ones() as usize, "{fen}");
    view.legal_tactical_moves_into(&mut moves);
    assert_eq!(mask(&moves), expected & slider.bit(), "{fen}");
    view.legal_quiet_moves_into(&mut moves);
    assert_eq!(mask(&moves), expected & !slider.bit(), "{fen}");
    assert_eq!(view.has_legal_move(), expected != 0, "{fen}");
    (check, expected == 0)
}

/// A captured piece cannot defend itself. A ray through the old king square
/// or a defender beyond the victim can still make the capture illegal.
#[test]
fn king_capture_observes_both_slider_directions() {
    let capture = "d4e4".parse::<Move>().unwrap();
    for victim in ['p', 'n', 'b', 'r', 'q'] {
        for (rank, safe) in [
            (format!("3K{victim}3"), true),
            (format!("3K{victim}2r"), false),
            (format!("q2K{victim}3"), false),
        ] {
            let fen = format!("k7/8/8/8/{rank}/8/8/8 w - - 0 1");
            let position = Position::from_fen(&fen).unwrap();
            assert_eq!(position.is_legal(capture), safe, "{fen}");
            assert_eq!(
                position.legal_tactical_moves().contains(&capture),
                safe,
                "{fen}"
            );
            assert_eq!(position.legal_moves().contains(&capture), safe, "{fen}");
        }
    }
}

/// Both colors, every pair of nonadjacent kings and every remaining slider square.
#[test]
#[ignore = "895,776 three-piece positions in the release slow suite"]
fn lone_king_mobility_matches_independent_rays() {
    let mut total = 0;
    let mut mates = 0;
    let mut stalemates = 0;
    for from in Square::in_bitboard(u64::MAX) {
        let steps: Vec<_> = Square::in_bitboard(u64::MAX)
            .filter(|&to| adjacent(from, to))
            .collect();
        for king in Square::in_bitboard(!from.bit()).filter(|&sq| !adjacent(from, sq)) {
            for slider in Square::in_bitboard(!(from.bit() | king.bit())) {
                for piece in ['q', 'Q', 'r', 'R'] {
                    let (check, terminal) = check_ending(from, king, slider, piece, &steps);
                    total += 1;
                    if terminal {
                        if check {
                            mates += 1;
                        } else {
                            stalemates += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!((total, mates, stalemates), (895_776, 1_160, 1_880));
}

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
