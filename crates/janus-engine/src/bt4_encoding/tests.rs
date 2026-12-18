//! Unit tests for the BT4 input encoding and compressed policy map.
//!
//! Pins the encoder against the Java regression oracles, the castling, en passant and
//! promotion index conventions, and the completeness of the policy map and its gathers.

use super::*;

/// Used for supplying the standard initial position shared with the Java
/// regression suite.
const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Used for reproducing the compact oracle digest generated from Java
/// `float` bits.
///
/// # Arguments
///
/// * `values` - encoded feature values to hash
///
/// # Returns
///
/// FNV-style 64-bit digest over the float bit patterns.
fn digest(values: &[f32]) -> u64 {
    values.iter().fold(0xCBF2_9CE4_8422_2325, |hash, value| {
        (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

/// Used for counting non-zero scalar features without treating signed
/// zero specially.
///
/// # Arguments
///
/// * `values` - encoded feature values to count
///
/// # Returns
///
/// Number of values that compare unequal to `0.0`.
fn nonzero(values: &[f32]) -> usize {
    values.iter().filter(|&&value| value != 0.0).count()
}

/// Checks the Java-derived `CLASSICAL_112` plane digest and population.
///
/// # Arguments
///
/// * `fen` - position to encode
/// * `expected_digest` - Java oracle digest of the encoded planes
/// * `expected_nonzero` - Java oracle count of non-zero features
///
/// # Panics
///
/// Panics when the FEN fails to parse or any oracle value differs.
fn assert_java_encoding(fen: &str, expected_digest: u64, expected_nonzero: usize) {
    let position = Position::from_fen(fen).unwrap();
    let encoded = encode_position(&position);
    assert_eq!(digest(encoded.planes()), expected_digest);
    assert_eq!(nonzero(encoded.planes()), expected_nonzero);
}

/// Used for verifying that classical encodings of several
/// reference positions match the Java oracle digests.
#[test]
fn encodings_match_java_reference_oracles() {
    assert_java_encoding(START_FEN, 0xC3FE_72E3_464E_5325, 576);
    assert_java_encoding(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 17 1",
        0xAC65_76C3_C69E_5325,
        704,
    );
}

/// Used for verifying that short histories pad with the oldest position
/// and match the Java history digests.
#[test]
fn history_padding_and_order_match_java() {
    let history = [
        Position::from_fen(START_FEN).unwrap(),
        Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap(),
        Position::from_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2")
            .unwrap(),
    ];
    let classical = encode_history(&history).unwrap();
    assert_eq!(digest(classical.planes()), 0x2987_B481_F84E_5325);
}

/// Used for verifying that FEN en-passant targets restore the pushed pawn
/// in older slots while the plain APIs keep the repeated encoding.
#[test]
fn lc0_fen_encoding_reconstructs_the_en_passant_predecessor() {
    for fen in [
        "k7/8/8/3Pp3/8/8/8/7K w - e6 0 1",
        "7k/8/8/8/4P3/8/8/K7 b - e3 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let encoded = encode_lc0_fen_position(&position);
        let current_pawn_plane = 6 * TOKENS;
        assert_eq!(
            encoded.planes()[current_pawn_plane + 36].to_bits(),
            1.0_f32.to_bits()
        );
        for slot in 1..HISTORY {
            let predecessor = (slot * PLANES_PER_BOARD + 6) * TOKENS;
            assert_eq!(
                encoded.planes()[predecessor + 36].to_bits(),
                0.0_f32.to_bits()
            );
            assert_eq!(
                encoded.planes()[predecessor + 52].to_bits(),
                1.0_f32.to_bits()
            );
            let predecessor_occupants = (0..12)
                .filter(|piece_plane| {
                    let plane = slot * PLANES_PER_BOARD + piece_plane;
                    encoded.planes()[plane * TOKENS + 52].to_bits() == 1.0_f32.to_bits()
                })
                .count();
            assert_eq!(predecessor_occupants, 1);
        }

        let java_compatible = encode_position(&position);
        let explicit = encode_history(std::slice::from_ref(&position)).unwrap();
        assert_eq!(java_compatible, explicit);
        let repeated_pawn_plane = (PLANES_PER_BOARD + 6) * TOKENS;
        assert_eq!(
            java_compatible.planes()[repeated_pawn_plane + 36].to_bits(),
            1.0_f32.to_bits()
        );
    }
}

/// Checks that the encoded predecessor survives undo of both real and null moves.
#[test]
fn lc0_predecessor_expires_on_real_and_null_moves_and_survives_undo() {
    let mut position = Position::from_fen("8/8/8/8/k3p2Q/8/3P4/3K4 w - - 0 1").unwrap();
    let double_push = position.parse_uci_move("d2d4").unwrap();
    let double_push_undo = position.make_move(double_push).unwrap();
    assert_eq!(position.en_passant_square(), None);
    assert_eq!(
        position.double_push_history_square(),
        Some("d3".parse().unwrap())
    );
    let with_predecessor = encode_lc0_fen_position(&position);
    assert_ne!(with_predecessor, encode_position(&position));

    let reply = position.parse_uci_move("a4a5").unwrap();
    let reply_undo = position.make_move(reply).unwrap();
    assert_eq!(position.double_push_history_square(), None);
    assert_eq!(
        encode_lc0_fen_position(&position),
        encode_position(&position)
    );
    position.unmake_move(reply, reply_undo);
    assert_eq!(encode_lc0_fen_position(&position), with_predecessor);

    let null_undo = position.make_null().unwrap();
    assert_eq!(position.double_push_history_square(), None);
    assert_eq!(
        encode_lc0_fen_position(&position),
        encode_position(&position)
    );
    position.unmake_null(null_undo);
    assert_eq!(encode_lc0_fen_position(&position), with_predecessor);

    position.unmake_move(double_push, double_push_undo);
    assert_eq!(position.double_push_history_square(), None);
}

/// Used for verifying that ordinary opening moves map to the Java
/// internal and compressed policy indices.
#[test]
fn ordinary_policy_indices_match_java_geometry() {
    let start = Position::from_fen(START_FEN).unwrap();
    for (text, internal, compressed) in [("e2e4", 796, 322), ("g1f3", 405, 159)] {
        let mv = text.parse::<Move>().unwrap();
        assert_eq!(internal_policy_index(&start, mv), Some(internal));
        assert_eq!(compressed_by_internal_map()[internal], compressed);
    }
}

/// Used for verifying that knight and non-knight promotions map to the
/// upstream attention-policy indices.
#[test]
fn promotion_indices_match_upstream_attention_policy() {
    let promotion = Position::from_fen("8/P7/8/8/8/8/8/k6K w - - 0 1").unwrap();
    for (text, internal, compressed) in [
        ("a7a8n", 3_128, 1_401),
        ("a7a8q", 4_096, 1_792),
        ("a7a8r", 4_097, 1_793),
        ("a7a8b", 4_098, 1_794),
    ] {
        let mv = promotion.parse_uci_move(text).unwrap();
        assert_eq!(internal_policy_index(&promotion, mv), Some(internal));
        assert_eq!(compressed_by_internal_map()[internal], compressed);
    }
}

/// Used for verifying that orthodox and Chess960 castles map to LC0's
/// king-to-rook policy destinations for both colors.
#[test]
fn castling_policy_uses_lc0_rook_destinations() {
    let white = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    for (text, internal, compressed) in [("e1g1", 263, 103), ("e1c1", 256, 97)] {
        let mv = white.parse_uci_move(text).unwrap();
        assert_eq!(internal_policy_index(&white, mv), Some(internal));
        assert_eq!(compressed_by_internal_map()[internal], compressed);
    }

    let black = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1").unwrap();
    for (text, internal, compressed) in [("e8g8", 263, 103), ("e8c8", 256, 97)] {
        let mv = black.parse_uci_move(text).unwrap();
        assert_eq!(internal_policy_index(&black, mv), Some(internal));
        assert_eq!(compressed_by_internal_map()[internal], compressed);
    }

    let chess960 = Position::from_fen("4k3/8/8/8/8/8/8/R1K4R w HA - 0 1").unwrap();
    for (text, internal, compressed) in [("c1h1", 135, 53), ("c1a1", 128, 47)] {
        let mv = chess960.parse_uci_move(text).unwrap();
        assert_eq!(internal_policy_index(&chess960, mv), Some(internal));
        assert_eq!(compressed_by_internal_map()[internal], compressed);
    }
}

/// Checks promotion indices from the Black perspective.
#[test]
fn black_promotions_match_upstream_policy() {
    let black = Position::from_fen("K6k/8/8/8/8/8/p7/8 b - - 0 1").unwrap();
    for (text, internal, compressed) in [
        ("a2a1n", 3_128, 1_401),
        ("a2a1q", 4_096, 1_792),
        ("a2a1r", 4_097, 1_793),
        ("a2a1b", 4_098, 1_794),
    ] {
        let mv = black.parse_uci_move(text).unwrap();
        assert_eq!(internal_policy_index(&black, mv), Some(internal));
        assert_eq!(compressed_by_internal_map()[internal], compressed);
    }
}

/// Used for verifying that the gather map covers exactly the policy size
/// and the direct gather keeps legal move order and values.
#[test]
fn policy_map_and_gather_are_complete_and_consistent() {
    let mut digest = 0xCBF2_9CE4_8422_2325_u64;
    let mut mapped = 0;
    for &value in compressed_by_internal_map() {
        let java_unsigned = u64::from(u32::from_ne_bytes(i32::from(value).to_ne_bytes()));
        digest = (digest ^ java_unsigned).wrapping_mul(0x0000_0100_0000_01B3);
        if value >= 0 {
            mapped += 1;
        }
    }
    assert_eq!(digest, 0x459E_357C_DA69_D3A4);
    assert_eq!(mapped, POLICY_SIZE);

    let internal: Vec<f32> = (0..INTERNAL_POLICY_SIZE)
        .map(|index| f32::from(u16::try_from(index).unwrap()))
        .collect();
    let position = Position::from_fen(START_FEN).unwrap();
    let legal = position.legal_moves();
    let direct = gather_legal_internal_logits(&position, &legal, &internal).unwrap();
    assert_eq!(direct.len(), legal.len());
    for ((mv, logit), expected) in direct.into_iter().zip(legal) {
        assert_eq!(mv, expected);
        let index = internal_policy_index(&position, expected).unwrap();
        assert_eq!(logit.to_bits(), internal[index].to_bits());
    }
}

/// Verifies the retained encoder and gather reject unusable inputs.
#[test]
fn encoder_and_gather_validation_are_bounded() {
    assert_eq!(encode_history(&[]), Err(Bt4EncodingError::EmptyHistory));
    let position = Position::from_fen(START_FEN).unwrap();
    assert!(matches!(
        encode_position_into(&position, &mut [0.0]),
        Err(Bt4EncodingError::LengthMismatch { .. })
    ));
    assert!(matches!(
        gather_legal_internal_logits(&position, &position.legal_moves(), &[0.0]),
        Err(Bt4EncodingError::LengthMismatch { .. })
    ));
}
