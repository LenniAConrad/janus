//! Exact wide PSQT sums and bounded public scores for full-range coefficients.

use super::*;

/// Used for verifying that rebuilds and cached row replacements retain full-range signed PSQT sums.
#[test]
fn half_ka_psqt_limits_survive_refresh_and_signed_deltas() {
    let mut transformer = synthetic_half_ka_transformer(0x5053_5154);
    for row in transformer.psqt_weights.chunks_exact_mut(LAYER_STACKS) {
        for (bucket, value) in row.iter_mut().enumerate() {
            *value = if bucket % 2 == 0 { i32::MAX } else { i32::MIN };
        }
    }
    let position = Position::start();
    let board = stockfish_board(&position);
    let mut cold = HalfKaSlot::new();
    let mut cached = HalfKaSlot::new();
    let mut cache = HalfKaRefreshCache::new(&transformer.biases);
    for perspective in [WHITE, BLACK] {
        transformer.refresh_half_ka_perspective_from_board(&mut cold, &board, perspective);
        transformer.refresh_half_ka_perspective_cached(
            &mut cached,
            &board,
            perspective,
            &mut cache,
        );
        for bucket in 0..LAYER_STACKS {
            let weight = if bucket % 2 == 0 { i32::MAX } else { i32::MIN };
            assert_eq!(cold.psqt[perspective][bucket], 32 * i64::from(weight));
        }
        assert_eq!(cached.psqt[perspective], cold.psqt[perspective]);
        let color = if perspective == WHITE {
            Color::White
        } else {
            Color::Black
        };
        let king = position.king_square(color);
        let square = "e2".parse::<Square>().unwrap();
        let piece = position.piece_at(square).unwrap();
        for sign in [-1, 1] {
            super::super::half_ka::apply_half_ka_feature(
                &mut cached,
                perspective,
                piece,
                square,
                king,
                sign,
                &transformer,
            );
        }
        assert_eq!(cached.psqt[perspective], cold.psqt[perspective]);
    }
}

/// Used for verifying that an overflowing pair followed by cancellation
/// agrees with single-row deltas.
#[test]
fn threat_psqt_limits_cancel_across_pairs_and_signed_deltas() {
    let weights = vec![0; 3 * TRANSFORMED_DIMENSIONS];
    for coefficients in [
        [i32::MAX, i32::MAX, i32::MIN],
        [i32::MIN, i32::MIN, i32::MAX],
    ] {
        let psqt: Vec<_> = coefficients
            .into_iter()
            .flat_map(|v| [v; LAYER_STACKS])
            .collect();
        let mut accumulation = [0_i16; TRANSFORMED_DIMENSIONS];
        let mut sums = [0; LAYER_STACKS];
        add_i8_features(&mut accumulation, &mut sums, &[0, 1, 2], &weights, &psqt);
        let expected: i64 = coefficients.into_iter().map(i64::from).sum();
        assert!(sums.iter().all(|&value| value == expected));
        for feature in [2, 1, 0] {
            apply_feature_delta(&mut accumulation, &mut sums, feature, -1, &weights, &psqt);
        }
        assert_eq!(sums, [0; LAYER_STACKS]);
    }
}

/// Used for verifying that a fused child update preserves cancellation before the result is stored.
#[test]
fn half_ka_fused_psqt_limits_preserve_cancellation() {
    let removed = [i32::MIN; LAYER_STACKS];
    let added = [i32::MIN; LAYER_STACKS];
    let captured = [i32::MIN; LAYER_STACKS];
    let parent = [i64::from(i32::MAX); LAYER_STACKS];
    let mut child = [0; LAYER_STACKS];
    write_half_ka_psqt_delta(&mut child, &parent, &removed, &added, None);
    assert_eq!(child, parent);
    write_half_ka_psqt_delta(&mut child, &parent, &removed, &added, Some(&captured));
    assert!(child.iter().all(|&v| v == 4_294_967_295));
}

/// Used for verifying that public component sums saturate in either
/// direction and retain cancellation.
#[test]
fn prediction_score_saturates_after_component_addition() {
    for (psqt, positional, expected) in [
        (i32::MAX, 1, i32::MAX),
        (i32::MIN, -1, i32::MIN),
        (i32::MAX, i32::MIN, -1),
    ] {
        let prediction = UpstreamPrediction { psqt, positional };
        assert_eq!(prediction.internal_units(), expected);
        // Check that the legacy score alias still saturates.
        #[allow(deprecated)]
        let legacy = prediction.centipawns();
        assert_eq!(legacy, expected);
    }
}

/// Used for verifying that both color differences cancel exactly before signed halving and scaling.
#[test]
fn psqt_perspective_difference_scales_before_public_saturation() {
    let magnitude = i64::from(i32::MAX);
    let half_ka = [
        [32 * magnitude; LAYER_STACKS],
        [-32 * magnitude; LAYER_STACKS],
    ];
    let threats = [
        [-31 * magnitude; LAYER_STACKS],
        [31 * magnitude; LAYER_STACKS],
    ];
    for (stm, sign) in [(WHITE, 1), (BLACK, -1)] {
        for bucket in 0..LAYER_STACKS {
            let raw = super::super::network::psqt_difference(&half_ka, &threats, stm, bucket);
            assert_eq!(raw, sign * magnitude);
            assert_eq!(
                UpstreamPrediction::from_raw(raw, 0).psqt,
                sign as i32 * (i32::MAX / OUTPUT_SCALE)
            );
        }
    }
    for raw in [i64::from(i32::MIN), i64::from(i32::MAX)] {
        for remainder in [-1, 0, 1] {
            let value = raw * i64::from(OUTPUT_SCALE) + remainder;
            let expected = (value / i64::from(OUTPUT_SCALE))
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            assert_eq!(UpstreamPrediction::from_raw(value, -17).psqt, expected);
            assert_eq!(UpstreamPrediction::from_raw(value, -17).positional, -1);
        }
    }
}
