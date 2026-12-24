//! Tests comparing attack queries, move generation, and hashing against the
//! legacy scans and the slow make/unmake legality oracle.

use super::key::PIECE_SQUARE_KEYS;
use super::*;

/// Used for pinning the Zobrist piece-square words themselves.
///
/// `STR-20260817-426` moved this table from a `OnceLock` initialiser to a
/// `const fn`. THE PERFT ORACLES CANNOT CATCH A MISTAKE HERE: perft counts
/// leaf nodes and is entirely invariant to what these words contain, so a
/// reordered or differently seeded table would pass every existing test
/// while changing every transposition key in the engine.
///
/// Both constants were derived independently of this implementation, by
/// re-running the xorshift64 chain in a separate script, so they are an
/// external oracle rather than a snapshot of whatever the code emits.
#[test]
fn piece_square_words_match_the_independent_chain() {
    let mut xor = 0_u64;
    let mut fnv = 0xcbf2_9ce4_8422_2325_u64;
    for piece_row in &PIECE_SQUARE_KEYS {
        for word in piece_row {
            xor ^= *word;
            fnv = (fnv ^ *word).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    assert_eq!(xor, 0x3687_b00c_b22c_105a, "table XOR checksum moved");
    assert_eq!(fnv, 0x56e2_1be3_60eb_5bd3, "table order or contents moved");
}

/// Used for exercising checks, pins, special moves, and both orthodox
/// and Chess960 castling encodings.
///
/// Curated rule positions consumed by the parity and legality tests.
const LEGALITY_FENS: &[&str] = &[
    START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1",
    "k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1",
    "k7/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "7k/8/8/r4pPK/8/8/8/8 w - f6 0 1",
    "1r5k/P7/8/8/8/8/8/4K3 w - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",
    "4k3/8/8/8/8/8/8/6KR w H - 0 1",
];

/// Used for rebuilding the piece-square hash by scanning occupied board squares,
/// without consulting the incrementally maintained key or piece bitboards.
fn derive_piece_key(position: &Position) -> u64 {
    (0..64).fold(0, |key, index| {
        let square = Square::new(index).unwrap();
        position
            .piece_at(square)
            .map_or(key, |piece| key ^ piece_square_key(piece, square))
    })
}

// The pre-AUD-65 search formula, rebuilt from scratch without the transition
// helper or its piece-slot mapping.
fn derive_structure_keys(position: &Position) -> [u64; 3] {
    fn mix(value: u64) -> u64 {
        let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    let board = |color, kind| position.piece_bitboard(Piece::new(color, kind));
    let non_pawn = |color| {
        mix(board(color, PieceKind::Knight))
            ^ mix(board(color, PieceKind::Bishop)).rotate_left(11)
            ^ mix(board(color, PieceKind::Rook)).rotate_left(22)
            ^ mix(board(color, PieceKind::Queen)).rotate_left(33)
            ^ mix(board(color, PieceKind::King)).rotate_left(44)
    };
    [
        mix(board(Color::White, PieceKind::Pawn)).rotate_left(1)
            ^ mix(board(Color::Black, PieceKind::Pawn)),
        non_pawn(Color::White),
        non_pawn(Color::Black),
    ]
}

#[test]
fn incremental_piece_key_matches_board_rebuild_for_special_moves_and_walks() {
    let extra_fens = [
        "4k3/8/8/8/8/8/8/4KR2 w F - 0 1",    // rook stays on f1
        "4k3/8/8/8/8/8/8/5KR1 w G - 0 1",    // king and rook swap
        "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1", // Black en passant
        "4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1",  // Black promotion capture
    ];
    for &fen in LEGALITY_FENS.iter().chain(&extra_fens) {
        let root = Position::from_fen(fen).unwrap();
        assert_eq!(root.piece_key, derive_piece_key(&root), "root {fen}");
        assert_eq!(root.structure_keys(), derive_structure_keys(&root), "{fen}");
        for mv in root.legal_moves() {
            let mut position = root.clone();
            let undo = position.make_move(mv).unwrap();
            assert_eq!(
                position.piece_key,
                derive_piece_key(&position),
                "{fen} {mv}"
            );
            assert_eq!(
                position.structure_keys(),
                derive_structure_keys(&position),
                "{fen} {mv}"
            );
            position.unmake_move(mv, undo);
            assert_eq!(position.piece_key, derive_piece_key(&position));
            assert_eq!(position, root);
        }
        if !root.in_check(root.side_to_move()) {
            let mut position = root.clone();
            let undo = position.make_null().unwrap();
            assert_eq!(position.piece_key, derive_piece_key(&position));
            assert_eq!(position.structure_keys(), root.structure_keys());
            position.unmake_null(undo);
            assert_eq!(position, root);
        }
        for seed in [0x4528_21e6_38d0_1377, 0xbe54_66cf_34e9_0c6c] {
            let mut random = seed;
            let mut position = root.clone();
            let mut undo_stack = Vec::new();
            for _ in 0..64 {
                let legal = position.legal_moves();
                if legal.is_empty() {
                    break;
                }
                let index = usize::try_from(next_random(&mut random)).unwrap() % legal.len();
                let mv = legal[index];
                let undo = position.make_move(mv).unwrap();
                undo_stack.push((mv, undo));
                assert_eq!(
                    position.piece_key,
                    derive_piece_key(&position),
                    "walk {fen}"
                );
                assert_eq!(
                    position.structure_keys(),
                    derive_structure_keys(&position),
                    "walk {fen}"
                );
            }
            while let Some((mv, undo)) = undo_stack.pop() {
                position.unmake_move(mv, undo);
                assert_eq!(
                    position.piece_key,
                    derive_piece_key(&position),
                    "undo {fen}"
                );
                assert_eq!(
                    position.structure_keys(),
                    derive_structure_keys(&position),
                    "undo {fen}"
                );
            }
            assert_eq!(position, root);
        }
    }
}

#[test]
fn convergent_move_orders_have_the_same_rebuilt_piece_key() {
    let mut keys = Vec::new();
    for moves in [
        ["g1f3", "g8f6", "b1c3", "b8c6"],
        ["b1c3", "b8c6", "g1f3", "g8f6"],
    ] {
        let mut position = Position::start();
        for text in moves {
            let mv = position.parse_uci_move(text).unwrap();
            position.make_move(mv).unwrap();
            assert_eq!(position.piece_key, derive_piece_key(&position));
        }
        keys.push((position.piece_key, position.key(), position.tt_key()));
    }
    assert_eq!(keys[0], keys[1]);
}

/// Used for collecting the combined bit mask of several algebraic square
/// names.
///
/// # Arguments
///
/// * `squares` - algebraic coordinates such as `"e4"`
///
/// # Returns
///
/// Bitboard with one bit set per named square.
///
/// # Panics
///
/// Panics when any name fails to parse as a [`Square`].
fn square_bits(squares: &[&str]) -> u64 {
    squares.iter().fold(0_u64, |bits, text| {
        bits | text.parse::<Square>().expect("test square is valid").bit()
    })
}

/// Used for advancing a deterministic dependency-free xorshift
/// generator.
///
/// # Arguments
///
/// * `state` - generator state updated in place
///
/// # Returns
///
/// The next pseudo-random value, equal to the updated state.
fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Used for checking ordered pseudo-tactical and legal output against
/// the slow oracle.
///
/// Compares the translated generators with the legacy emission order,
/// the retain-based legality filter, and the make/unmake-every-move
/// oracle, including the tactical subsequences.
///
/// # Arguments
///
/// * `position` - position whose generators are compared
/// * `context` - label included in assertion messages
///
/// # Panics
///
/// Panics when any generator pair disagrees in content or order.
fn assert_move_generators_match(position: &Position, context: &str) {
    let legacy_pseudo = position.legacy_pseudo_legal_moves();
    assert_eq!(
        position.pseudo_legal_moves(),
        legacy_pseudo,
        "translated pseudo order mismatch at {context}: {}",
        position.to_fen()
    );
    assert_eq!(
        position.pseudo_legal_tactical_moves(),
        position.legacy_pseudo_legal_tactical_moves(),
        "translated tactical pseudo order mismatch at {context}: {}",
        position.to_fen()
    );

    let mut legacy_legal = legacy_pseudo;
    position.retain_legal_moves(&mut legacy_legal);
    assert_eq!(
        position.legal_moves(),
        legacy_legal,
        "translated legal order mismatch at {context}: {}",
        position.to_fen()
    );

    let mut expected_pseudo_tacticals = position.pseudo_legal_moves();
    expected_pseudo_tacticals.retain(|mv| position.is_capture(*mv) || mv.promotion().is_some());
    assert_eq!(
        position.pseudo_legal_tactical_moves(),
        expected_pseudo_tacticals,
        "pseudo-tactical order mismatch at {context}: {}",
        position.to_fen()
    );

    let expected = position.legal_moves_slow();
    let actual = position.legal_moves();
    assert_eq!(
        actual,
        expected,
        "legal order mismatch at {context}: {}",
        position.to_fen()
    );
    let mut expected_tacticals = expected;
    expected_tacticals.retain(|mv| position.is_capture(*mv) || mv.promotion().is_some());
    assert_eq!(
        position.legal_tactical_moves(),
        expected_tacticals,
        "legal-tactical order mismatch at {context}: {}",
        position.to_fen()
    );
}

/// Used for verifying that sliding attack masks stop at, and include,
/// the first blocker and that empty squares attack nothing.
#[test]
fn geometric_slider_attacks_include_the_first_blocker() {
    let position = Position::from_fen("4k3/8/8/3p4/3R1P2/8/8/4K3 w - - 0 1").unwrap();
    let rook = "d4".parse().unwrap();
    let expected = square_bits(&["d5", "d3", "d2", "d1", "c4", "b4", "a4", "e4", "f4"]);
    assert_eq!(position.attacks_from(rook), expected);
    assert_eq!(position.attacks_from("a8".parse().unwrap()), 0);
}

/// Used for verifying that pawn attack masks never wrap across the
/// a- and h-file board edges.
#[test]
fn geometric_pawn_attacks_do_not_wrap_board_edges() {
    let position = Position::from_fen("4k3/7p/8/8/8/8/P7/4K3 w - - 0 1").unwrap();
    assert_eq!(
        position.attacks_from("a2".parse().unwrap()),
        square_bits(&["b3"])
    );
    assert_eq!(
        position.attacks_from("h7".parse().unwrap()),
        square_bits(&["g6"])
    );
}

/// Used for verifying that aggregated per-piece attack masks agree with
/// every square-attack query on both colors.
#[test]
fn aggregate_geometric_masks_match_square_attack_queries() {
    for fen in [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let mut aggregate = [0_u64; 2];
        for index in 0_u8..64 {
            let square = Square::new(index).unwrap();
            if let Some(piece) = position.piece_at(square) {
                aggregate[piece.color.index()] |= position.attacks_from(square);
            }
        }
        for color in [Color::White, Color::Black] {
            for index in 0_u8..64 {
                let square = Square::new(index).unwrap();
                assert_eq!(
                    aggregate[color.index()] & square.bit() != 0,
                    position.is_square_attacked(square, color),
                    "{fen}: {color} attack mismatch on {square}"
                );
            }
        }
    }
}

/// Used for verifying that the translated attack tables match the legacy
/// per-square scans on every curated position.
#[test]
fn translated_attack_tables_match_legacy_scans() {
    for fen in LEGALITY_FENS {
        let position = Position::from_fen(fen).unwrap();
        for index in 0_u8..64 {
            let square = Square::new(index).unwrap();
            if let Some(piece) = position.piece_at(square) {
                assert_eq!(
                    position.attacks_for_piece(square, piece),
                    position.attacks_from(square),
                    "{fen}: supplied-piece attack mismatch on {square}"
                );
            }
            assert_eq!(
                position.attacks_from(square),
                position.legacy_attacks_from(square),
                "{fen}: piece attack mismatch on {square}"
            );
            for color in [Color::White, Color::Black] {
                assert_eq!(
                    position.is_square_attacked(square, color),
                    position.legacy_is_square_attacked(square, color),
                    "{fen}: {color} square attack mismatch on {square}"
                );
            }
        }
    }
}

/// Used for ensuring FEN admission cannot violate the fixed move-scratch
/// material invariant while retaining reachable promoted material.
#[test]
fn fen_material_requires_reachable_armies_and_promotion_budgets() {
    let overflowing = "krQQQQQQ/rrQ4Q/QQ5Q/Q6Q/Q3Q2Q/Q6Q/Q6Q/1QQQQQQK w - - 0 1";
    let error = Position::from_fen(overflowing).unwrap_err();
    assert!(error.to_string().contains("27 white pieces"), "{error}");

    let unexplained_promotion = "7k/8/8/8/8/8/PPPPPPPP/3QKQ2 w - - 0 1";
    let error = Position::from_fen(unexplained_promotion).unwrap_err();
    assert!(
        error.to_string().contains("1 excess white pieces"),
        "{error}"
    );

    let explained_promotion = "7k/8/8/8/8/8/1PPPPPPP/3QKQ2 w - - 0 1";
    assert!(Position::from_fen(explained_promotion).is_ok());
}

/// Used for proving that a FEN en-passant target identifies a reachable
/// double push whose pawn origin is no longer occupied.
#[test]
fn fen_en_passant_requires_vacant_double_push_source() {
    for fen in [
        "k7/4r3/8/3Pp3/8/8/8/7K w - e6 0 1",
        "7k/8/8/8/4P3/8/4R3/K7 b - e3 0 1",
    ] {
        let error = Position::from_fen(fen).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("en-passant pawn source is occupied"),
            "{fen}: {error}"
        );
    }

    for fen in [
        "k7/8/8/3Pp3/8/8/8/7K w - e6 17 1",
        "7k/8/8/8/4P3/8/8/K7 b - e3 17 1",
    ] {
        assert!(Position::from_fen(fen).is_ok(), "{fen}");
    }
}

/// Exercises en-passant king safety against a physical make/unmake and the
/// legacy attack scan, including candidates the canonical parser discards.
#[test]
fn en_passant_occupancy_test_matches_make_unmake() {
    for (fen, capture, was_in_check, legal) in [
        // Taking both rank blockers off the board exposes the black king.
        ("8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1", "e4d3", false, false),
        // The captured pawn is the checker, although its square is not the destination.
        ("k7/8/8/3Pp3/5K2/8/8/8 w - e6 0 1", "d5e6", true, true),
        // The destination interposes on the bishop's checking ray.
        ("k7/3K4/8/3Pp3/8/7b/8/8 w - e6 0 1", "d5e6", true, true),
        // The knight's check survives the capture.
        ("k7/8/8/3Pp3/7n/5K2/8/8 w - e6 0 1", "d5e6", true, false),
        // The c-pawn is pinned, whereas the e-pawn can legally capture.
        ("2k5/8/8/8/2pPp3/8/8/2R1K3 b - d3 0 1", "c4d3", false, false),
        ("2k5/8/8/8/2pPp3/8/8/2R1K3 b - d3 0 1", "e4d3", false, true),
    ] {
        let position = Position::from_fen(fen).unwrap();
        let mv = capture.parse::<Move>().unwrap();
        let mover = position.side_to_move();
        let mut raw = position.clone();
        // Inject just the skipped square, independently of legal admission.
        raw.en_passant = Some(mv.to());
        assert!(raw.legacy_pseudo_legal_moves().contains(&mv), "{fen} {mv}");
        assert_eq!(
            raw.legacy_is_square_attacked(raw.king_square(mover), mover.opposite()),
            was_in_check,
            "{fen} {mv}"
        );
        let original = raw.clone();
        let undo = raw.make_move(mv).unwrap();
        let oracle_legal = !raw.legacy_is_square_attacked(raw.king_square(mover), mover.opposite());
        raw.unmake_move(mv, undo);
        assert_eq!(raw, original, "{fen} {mv}");
        assert_eq!(oracle_legal, legal, "{fen} {mv}");

        assert_eq!(position.is_legal(mv), oracle_legal, "{fen} {mv}");
        assert_eq!(
            position.legal_moves().contains(&mv),
            oracle_legal,
            "{fen} {mv}"
        );
        assert_eq!(
            position.legal_tactical_moves().contains(&mv),
            oracle_legal,
            "{fen} {mv}"
        );
    }
}

/// Used for verifying that the optimized legality filter matches the
/// slow oracle on the curated rule positions.
#[test]
fn optimized_legality_matches_slow_oracle_on_curated_positions() {
    for fen in LEGALITY_FENS {
        let position = Position::from_fen(fen).unwrap();
        assert_move_generators_match(&position, fen);
    }
}

/// Used for verifying that a non-pawn move onto the en-passant target
/// square stays an ordinary legal move.
#[test]
fn non_pawn_move_to_en_passant_target_remains_ordinary() {
    let fen = "k7/8/8/2BpP3/8/8/8/7K w - d6 0 1";
    let position = Position::from_fen(fen).unwrap();
    let legal = position.legal_moves();
    let bishop_move = "c5d6".parse::<Move>().unwrap();
    assert_eq!(position.en_passant_square(), Some(bishop_move.to()));
    assert!(legal.contains(&bishop_move));
    assert!(!position.is_capture(bishop_move));
    assert_eq!(legal, position.legal_moves_slow());
}

/// Used for verifying generator parity, make/unmake restoration, and
/// key stability along seeded random legal walks from the start
/// position.
#[test]
fn optimized_legality_matches_slow_oracle_on_seeded_walks() {
    for (walk_index, seed) in [
        0x243f_6a88_85a3_08d3,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    ]
    .into_iter()
    .enumerate()
    {
        let mut random = seed;
        let mut position = Position::start();
        for ply in 0..512 {
            let context = format!("walk {walk_index}, ply {ply}");
            assert_move_generators_match(&position, &context);
            let legal = position.legal_moves();
            if legal.is_empty() {
                position = Position::start();
                continue;
            }
            let index = usize::try_from(next_random(&mut random)).unwrap() % legal.len();
            let mv = legal[index];
            let before = position.clone();
            let before_key = position.key();
            let before_tt_key = position.tt_key();
            let before_pawn_key = position.pawn_key();
            // The incremental key must also *mean* what it claims. A
            // round trip alone cannot catch a systematically wrong key,
            // because exclusive-or is its own inverse: forgetting the same
            // update on both put and take still restores. Deriving it from
            // the board can.
            assert_eq!(
                position.pawn_key(),
                derive_pawn_key(&position),
                "pawn key diverged from the board at {context}"
            );
            let undo = position.make_move(mv).unwrap();
            if ply % 31 == 0 {
                position.unmake_move(mv, undo);
                assert_eq!(position, before, "restore mismatch at {context}");
                assert_eq!(position.key(), before_key, "key mismatch at {context}");
                assert_eq!(
                    position.pawn_key(),
                    before_pawn_key,
                    "pawn key mismatch at {context}"
                );
                assert_eq!(
                    position.tt_key(),
                    before_tt_key,
                    "TT key mismatch at {context}"
                );
                position.make_move(mv).unwrap();
            }
        }
    }
}

/// Used for recomputing the pawn placement hash from the board.
///
/// The released key is maintained incrementally; this walks the two pawn
/// bitboards instead, so a disagreement means the incremental updates are
/// wrong rather than merely inconsistent.
///
/// # Arguments
///
/// * `position` - position whose pawns are hashed
///
/// # Returns
///
/// The hash implied by the current board.
fn derive_pawn_key(position: &Position) -> u64 {
    let mut key = 0;
    for color in [Color::White, Color::Black] {
        {
            let piece = Piece::new(color, PieceKind::Pawn);
            let mut bits = position.piece_bitboard(piece);
            while bits != 0 {
                let index = u8::try_from(bits.trailing_zeros()).expect("set bit index is below 64");
                bits &= bits - 1;
                let square = Square::new(index).expect("bitboard index is a square");
                key ^= piece_square_key(piece, square);
            }
        }
    }
    key
}

/// Used for verifying generator parity along seeded random legal walks
/// from a Chess960 castling position.
#[test]
fn optimized_legality_matches_slow_oracle_on_chess960_walks() {
    let start = "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1";
    for seed in [0x4528_21e6_38d0_1377, 0xbe54_66cf_34e9_0c6c] {
        let mut random = seed;
        let mut position = Position::from_fen(start).unwrap();
        for ply in 0..256 {
            let context = format!("Chess960 seed {seed:016x}, ply {ply}");
            assert_move_generators_match(&position, &context);
            let legal = position.legal_moves();
            if legal.is_empty() {
                position = Position::from_fen(start).unwrap();
                continue;
            }
            let index = usize::try_from(next_random(&mut random)).unwrap() % legal.len();
            position.make_move(legal[index]).unwrap();
        }
    }
}

/// Used for pinning X-FEN castling letters in the Chess960 dialect: each
/// names the outermost rook on its side of the king, a letter with no
/// rook on that side is refused, and the orthodox dialect is unchanged.
#[test]
fn chess960_dialect_resolves_x_fen_letters_to_the_outermost_rooks() {
    // Two queenside rooks: `Q` is the one on a1, not c1.
    let position =
        Position::from_fen_in_variant("4k3/8/8/8/8/8/8/R1R1K2R w KQ - 0 1", true).unwrap();
    assert!(position.is_chess960());
    assert_eq!(
        position.castling_rook(CastlingRight::WhiteQueenside),
        Some(Square::A1)
    );
    assert_eq!(
        position.castling_rook(CastlingRight::WhiteKingside),
        Some(Square::H1)
    );
    // A king off the e-file, which the orthodox dialect refuses.
    let off_file = "1r4kr/8/8/8/8/8/8/1R4KR w KQkq - 0 1";
    assert!(Position::from_fen(off_file).is_err());
    let position = Position::from_fen_in_variant(off_file, true).unwrap();
    assert_eq!(
        position.castling_rook(CastlingRight::WhiteQueenside),
        Square::from_file_row(1, 7)
    );
    assert_eq!(
        position.castling_rook(CastlingRight::BlackKingside),
        Some(Square::H8)
    );
    // `Q` with nothing on the queenside is refused rather than guessed.
    assert!(Position::from_fen_in_variant("4k3/8/8/8/8/8/8/4K2R w KQ - 0 1", true).is_err());
    // The orthodox dialect is exactly `from_fen`.
    let orthodox = Position::from_fen_in_variant(START_FEN, false).unwrap();
    assert!(!orthodox.is_chess960());
    assert_eq!(orthodox.key(), Position::start().key());
    assert!(Position::start_in_variant(true).is_chess960());
}

/// Used for verifying that an X-FEN castling field mixing `KQkq` letters with
/// rook-file letters is accepted in both dialects (`JAN-UCI-030`).
///
/// X-FEN names an inner castling rook by its file and every other one by
/// `KQkq`, so `Gkq` is the whole field once White's kingside castling rook
/// stands inside a second rook. Each letter must resolve to its rook, the FEN
/// must print back as Shredder-FEN with the same key, the castle must play,
/// and duplicate, misordered or rookless letters must stay refused.
#[test]
fn mixed_x_fen_castling_fields_resolve_letters_and_rook_files() {
    // `G` is the inner kingside rook beside h1; `kq` are Black's outer rooks.
    let fen = "r3k2r/8/8/8/8/8/8/R3K1RR w Gkq - 0 1";
    let position = Position::from_fen(fen).unwrap();
    assert!(position.is_chess960());
    assert_eq!(Position::from_fen_in_variant(fen, true).unwrap(), position);
    assert_eq!(
        position.castling_rook_square(CastlingRight::WhiteKingside),
        Some(Square::G1)
    );
    assert_eq!(
        position.castling_rook_square(CastlingRight::WhiteQueenside),
        None
    );
    assert_eq!(
        position.castling_rook_square(CastlingRight::BlackKingside),
        Some(Square::H8)
    );
    assert_eq!(
        position.castling_rook_square(CastlingRight::BlackQueenside),
        Some(Square::A8)
    );
    let printed = position.to_fen();
    assert_eq!(printed, "r3k2r/8/8/8/8/8/8/R3K1RR w Gha - 0 1");
    assert_eq!(Position::from_fen(&printed).unwrap().key(), position.key());

    let mut castled = position;
    let castle = castled.parse_uci_move("e1g1").unwrap();
    assert!(castled.is_castling_move(castle));
    castled.make_move(castle).unwrap();
    assert_eq!(castled.to_fen(), "r3k2r/8/8/8/8/8/8/R4RKR b ha - 1 1");

    // White's `KQ` resolve to the corner rooks beside Black's inner `c`.
    let position = Position::from_fen("1rr1k3/8/8/8/8/8/8/R3K2R w KQc - 0 1").unwrap();
    assert_eq!(
        position.castling_rook_square(CastlingRight::WhiteKingside),
        Some(Square::H1)
    );
    assert_eq!(
        position.castling_rook_square(CastlingRight::WhiteQueenside),
        Some(Square::A1)
    );
    assert_eq!(
        position.castling_rook_square(CastlingRight::BlackQueenside),
        Some(Square::C8)
    );
    assert_eq!(position.to_fen(), "1rr1k3/8/8/8/8/8/8/R3K2R w HAc - 0 1");

    for refused in [
        // `K` is h1 and `G` names the same kingside again.
        "r3k2r/8/8/8/8/8/8/R3K1RR w KGkq - 0 1",
        // White's entries still come before Black's.
        "r3k2r/8/8/8/8/8/8/R3K1RR w kqG - 0 1",
        // `q` names a side with no black rook on the home rank.
        "4k3/8/8/8/8/8/8/4K1RR w Gq - 0 1",
    ] {
        for chess960 in [false, true] {
            assert!(
                Position::from_fen_in_variant(refused, chess960).is_err(),
                "{refused} (chess960 {chess960}) was accepted"
            );
        }
    }
}

/// Covers every phase of the castle safety check and Chess960 overlaps.
#[test]
fn castle_safety_matches_the_board_oracle() {
    for (fen, castle, legal) in [
        // Check on e1, double check on e1, and attacks on f1 or g1.
        ("k3r3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", false),
        ("k3r3/8/8/8/1b6/8/8/4K2R w K - 0 1", "e1g1", false),
        ("k4r2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", false),
        ("k5r1/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", false),
        // The king crosses its rook on e1, which may itself be attacked.
        ("7k/8/8/8/8/8/8/1K2R3 w E - 0 1", "b1e1", true),
        ("4r2k/8/8/8/8/8/8/1K2R3 w E - 0 1", "b1e1", false),
        // The rook stays on f1, the pieces swap, or the king stays on c1.
        ("7k/8/8/8/8/8/8/1K3R2 w F - 0 1", "b1f1", true),
        ("7k/8/8/8/8/8/8/5KR1 w G - 0 1", "f1g1", true),
        ("7k/8/8/8/8/8/8/1RK5 w B - 0 1", "c1b1", true),
        // The stationary king loses its rook shield in the completed castle.
        ("7k/8/8/8/8/8/8/rRK5 w B - 0 1", "c1b1", false),
        // Black queenside transit on d8.
        ("1r3k2/8/8/8/8/8/8/3R3K b b - 0 1", "f8b8", false),
    ] {
        let position = Position::from_fen(fen).unwrap_or_else(|error| panic!("{fen}: {error}"));
        let castle = castle.parse().unwrap();
        assert!(
            movegen::pseudo_legal_moves(&position).contains(&castle),
            "{fen}"
        );
        assert_eq!(
            position.legal_moves_slow().contains(&castle),
            legal,
            "{fen}"
        );
        assert_eq!(position.legal_moves().contains(&castle), legal, "{fen}");
        assert_eq!(position.is_legal(castle), legal, "{fen}");
    }
}

/// Used for proving the fail-open answer for an empty source square is a
/// loud failure in debug builds, where it can only mean a caller bug.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "empty source square")]
fn castle_transit_check_on_an_empty_source_panics_in_debug_builds() {
    let position = Position::start();
    let from = Square::from_file_row(4, 4).unwrap();
    let to = Square::from_file_row(4, 3).unwrap();
    let _ = position.castle_transit_is_safe(Move::new(from, to, None));
}

/// Test the placement primitive independently of move legality. Each piece
/// kind of each color should match separate removal and placement, including
/// the pawn key and cached king locations, in both directions.
#[test]
fn relocation_matches_remove_and_place_for_each_piece_and_empty_square() {
    let root = Position::start();
    for index in 0..64 {
        let from = Square::new(index).unwrap();
        let Some(piece) = root.piece_at(from) else {
            continue;
        };
        for target in 0..64 {
            let to = Square::new(target).unwrap();
            if root.piece_at(to).is_some() {
                continue;
            }
            let mut reference = root.clone();
            assert_eq!(reference.take(from), Some(piece));
            reference.put(piece, to);

            let mut actual = root.clone();
            actual.relocate(piece, from, to);
            assert_eq!(actual, reference, "{from} to {to}");
            actual.relocate(piece, to, from);
            assert_eq!(actual, root, "{to} back to {from}");
        }
    }
}
