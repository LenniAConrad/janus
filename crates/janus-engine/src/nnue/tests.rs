//! Unit tests covering compact container parsing, feature extraction, and
//! rejection of malformed or foreign model files.

use super::*;
use crate::evaluator::{PolicyValue, SearchEvaluator};
use crate::loader_error::mutation::{sweep, Shape};

/// Used for appending one little-endian signed 32-bit value to a test
/// container buffer.
///
/// # Arguments
///
/// * `bytes` - buffer receiving the serialized value
/// * `value` - field value to serialize
fn push_i32(bytes: &mut Vec<u8>, value: i32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Used for appending one little-endian IEEE-754 scalar to a test
/// container buffer.
///
/// # Arguments
///
/// * `bytes` - buffer receiving the serialized value
/// * `value` - field value to serialize
fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Used for appending a length-prefixed little-endian `f32` tensor to a
/// test container buffer.
///
/// # Arguments
///
/// * `bytes` - buffer receiving the serialized tensor
/// * `values` - tensor elements to serialize
///
/// # Panics
///
/// Panics if the tensor length does not fit an `i32` length prefix.
fn push_f32_vector(bytes: &mut Vec<u8>, values: &[f32]) {
    push_i32(
        bytes,
        i32::try_from(values.len()).expect("test tensor length fits i32"),
    );
    for value in values {
        push_f32(bytes, *value);
    }
}

/// Used for building a minimal valid compact v1 container for the given
/// position.
///
/// The fixture has one hidden neuron, an output scale of `40.0`, and a
/// feature weight of `1.0` for every feature active in either
/// perspective, so the clipped activation saturates and the evaluation
/// equals the output scale.
///
/// # Arguments
///
/// * `position` - position whose active features receive weight `1.0`
///
/// # Returns
///
/// Serialized compact v1 model bytes.
fn one_pawn_fixture(position: &Position) -> Vec<u8> {
    let hidden = 1_usize;
    let mut feature_weights = vec![0.0_f32; FEATURE_COUNT * hidden];
    for perspective in [Color::White, Color::Black] {
        for feature in active_features(position, perspective) {
            feature_weights[feature] = 1.0;
        }
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    push_i32(&mut bytes, VERSION);
    push_i32(&mut bytes, FEATURE_COUNT_I32);
    push_i32(
        &mut bytes,
        i32::try_from(hidden).expect("test hidden size fits i32"),
    );
    push_f32(&mut bytes, 40.0);
    push_f32_vector(&mut bytes, &[0.0]);
    push_f32_vector(&mut bytes, &feature_weights);
    push_f32_vector(&mut bytes, &[1.0, 0.0]);
    push_f32(&mut bytes, 0.0);
    bytes
}

/// Independent two-pass reference for the ordered floating-point calculation.
fn reference_score(model: &CompactNnue, position: &Position) -> f32 {
    let width = model.hidden_size;
    let accumulate = |side| {
        let mut sums = model.feature_bias.clone();
        for feature in active_features(position, side) {
            for (lane, sum) in sums.iter_mut().enumerate() {
                *sum += model.feature_weights[feature * width + lane];
            }
        }
        sums
    };
    let us = accumulate(position.side_to_move());
    let them = accumulate(position.side_to_move().opposite());
    let mut raw = model.output_bias;
    for lane in 0..width {
        raw += model.output_weights[lane] * clipped_relu(us[lane]);
        raw += model.output_weights[width + lane] * clipped_relu(them[lane]);
    }
    raw * model.output_scale
}

#[test]
fn paired_accumulation_preserves_float_bits_across_storage_boundaries() {
    let positions = [
        Position::start(),
        Position::from_fen("2k5/2p2r2/8/1P3n2/6B1/3Q4/1P6/6K1 b - - 0 1").unwrap(),
        Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap(),
    ];
    let mut state = 17_u32;
    let mut weight = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f32::from(state.to_le_bytes()[3]) / 997.0 - 0.125
    };
    for width in [1, 31, 32, 33, 64, 128, 255, 256, 257] {
        let mut model = CompactNnue {
            hidden_size: width,
            feature_bias: (0..width).map(|_| weight()).collect(),
            feature_weights: vec![0.0; FEATURE_COUNT * width],
            output_weights: (0..2 * width).map(|_| weight()).collect(),
            output_bias: 0.003,
            output_scale: 120.0,
        };
        for position in &positions {
            for side in [Color::White, Color::Black] {
                for feature in active_features(position, side) {
                    model.feature_weights[feature * width..(feature + 1) * width]
                        .fill_with(&mut weight);
                }
            }
            assert_eq!(
                model.evaluate_centipawns(position).to_bits(),
                reference_score(&model, position).to_bits(),
                "width {width}, {position:?}"
            );
        }
    }
}

/// Used for verifying that a valid compact fixture parses, reports its
/// shape, and evaluates to the expected scaled score both unrounded and
/// rounded.
#[test]
fn compact_fixture_loads_and_evaluates() {
    let position = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
    let bytes = one_pawn_fixture(&position);
    let mut network = CompactNnue::from_bytes(&bytes).unwrap();
    assert_eq!(network.info().hidden_size, 1);
    assert!((network.evaluate_centipawns(&position) - 40.0).abs() < f32::EPSILON);
    assert_eq!(network.evaluate(&position), 40);
}

#[test]
fn rounding_matches_java_at_float_boundaries() {
    // Recorded with OpenJDK 21.0.11 Math.round(Float.intBitsToFloat(bits)).
    // Include adjacent half ties, integral floats, saturation and non-finites.
    let cases = [
        (0x0000_0000, 0),
        (0x8000_0000, 0),
        (0x0000_0001, 0),
        (0x8000_0001, 0),
        (0x3eff_ffff, 0),
        (0x3f00_0000, 1),
        (0x3f00_0001, 1),
        (0xbeff_ffff, 0),
        (0xbf00_0000, 0),
        (0xbf00_0001, -1),
        (0x3fbf_ffff, 1),
        (0x3fc0_0000, 2),
        (0x3fc0_0001, 2),
        (0xbfbf_ffff, -1),
        (0xbfc0_0000, -1),
        (0xbfc0_0001, -2),
        (0x4aff_ffff, 8_388_608),
        (0x4b00_0000, 8_388_608),
        (0x4b00_0001, 8_388_609),
        (0x4b00_0002, 8_388_610),
        (0x4b00_0003, 8_388_611),
        (0xcaff_ffff, -8_388_607),
        (0xcb00_0000, -8_388_608),
        (0xcb00_0001, -8_388_609),
        (0xcb00_0002, -8_388_610),
        (0xcb00_0003, -8_388_611),
        (0x4b80_0001, 16_777_218),
        (0xcb80_0001, -16_777_218),
        (0x4eff_ffff, 2_147_483_520),
        (0x4f00_0000, i32::MAX),
        (0x4f00_0001, i32::MAX),
        (0xceff_ffff, -2_147_483_520),
        (0xcf00_0000, i32::MIN),
        (0xcf00_0001, i32::MIN),
        (0x7f7f_ffff, i32::MAX),
        (0xff7f_ffff, i32::MIN),
        (0x7f80_0000, i32::MAX),
        (0xff80_0000, i32::MIN),
        (0x7fc0_0000, 0),
        (0xffc0_0000, 0),
    ];
    let mismatches: Vec<_> = cases
        .into_iter()
        .filter_map(|(bits, expected)| {
            let actual = java_round(f32::from_bits(bits));
            (actual != expected).then_some((bits, actual, expected))
        })
        .collect();
    assert!(
        mismatches.is_empty(),
        "Java rounding mismatches: {mismatches:?}"
    );
}

#[test]
fn loaded_compact_models_round_without_changing_raw_scores() {
    let position = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    for (raw, expected) in [
        (f32::from_bits(0x3eff_ffff), 0),
        (0.5, 1),
        (-0.5, 0),
        (8_388_609.0, 8_388_609),
        (-8_388_609.0, -8_388_609),
    ] {
        // Bare kings activate no features: only the serialized output bias
        // contributes. Keep the scale at one to preserve its exact float bits.
        let mut bytes = one_pawn_fixture(&position);
        bytes[16..20].copy_from_slice(&1.0_f32.to_le_bytes());
        let bias_offset = bytes.len() - 4;
        bytes[bias_offset..].copy_from_slice(&raw.to_le_bytes());
        let mut network = CompactNnue::from_bytes(&bytes).unwrap();
        assert_eq!(
            network.evaluate_centipawns(&position).to_bits(),
            raw.to_bits()
        );
        assert_eq!(network.evaluate(&position), expected, "raw score {raw}");
        assert_eq!(
            network.evaluate_at(&position, 0),
            expected,
            "search raw score {raw}"
        );
        assert_eq!(
            network.evaluate_policy_value(&position, &[]),
            PolicyValue::from_centipawns(expected),
            "MCTS raw score {raw}"
        );
    }
}

/// Used for verifying that both perspectives extract 30 features from the
/// initial position and that mirrored pieces encode to matching indices.
#[test]
fn feature_perspectives_match_on_the_initial_position() {
    let position = Position::start();
    let white = active_features(&position, Color::White);
    let black = active_features(&position, Color::Black);
    assert_eq!(white.len(), 30);
    assert_eq!(black.len(), 30);

    let white_a2 = encode_feature(4, 0, 8);
    let black_a7 = encode_feature(4, 0, 8);
    assert!(white.contains(&white_a2));
    assert!(black.contains(&black_a7));
}

/// Used for verifying that mismatched tensor shapes, trailing bytes, and
/// non-finite header scalars are all rejected as invalid format errors.
#[test]
fn malformed_shapes_non_finite_values_and_trailing_bytes_are_rejected() {
    let position = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
    let valid = one_pawn_fixture(&position);

    let mut wrong_shape = valid.clone();
    // First array length follows the 20-byte fixed header.
    wrong_shape[20..24].copy_from_slice(&2_i32.to_le_bytes());
    assert_eq!(
        CompactNnue::from_bytes(&wrong_shape).unwrap_err().kind(),
        NnueErrorKind::InvalidFormat
    );

    let mut trailing = valid.clone();
    trailing.push(0);
    assert_eq!(
        CompactNnue::from_bytes(&trailing).unwrap_err().kind(),
        NnueErrorKind::InvalidFormat
    );

    let mut non_finite = valid;
    // Output scale is the final scalar in the fixed header.
    non_finite[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(
        CompactNnue::from_bytes(&non_finite).unwrap_err().kind(),
        NnueErrorKind::InvalidFormat
    );
}

/// Used for verifying that Stockfish, LC0 CNN, and BT4 signatures are
/// rejected with the dedicated unsupported-format category.
#[test]
fn other_known_model_families_are_explicitly_unsupported() {
    for bytes in [STOCKFISH_VERSION.to_le_bytes(), *b"LC0J", *b"BT4J"] {
        let error = CompactNnue::from_bytes(&bytes).unwrap_err();
        assert_eq!(error.kind(), NnueErrorKind::UnsupportedFormat);
    }
}

/// Used for proving no truncation, trailing byte, flipped byte or overwritten
/// header word of the one-pawn fixture makes the compact NNUE parser panic,
/// exhaust memory or accept a file that stops short or runs long.
#[test]
fn corrupted_compact_models_are_refused_without_panicking() {
    let position = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
    let seed = one_pawn_fixture(&position);
    let report = sweep("NNUE", &seed, true, Shape::FULL, |bytes| {
        CompactNnue::from_bytes(bytes).is_ok()
    });
    assert!(report.cases > 500, "the sweep shrank: {report:?}");
}
