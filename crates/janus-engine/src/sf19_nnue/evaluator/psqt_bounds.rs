//! Full-range PSQT arithmetic across row updates, rebuilds and public scores.

use super::super::threats::{active_full_threats, sf19_threat_tables};
use super::super::*;
use super::*;

/// Used for building correctly shaped zero transformer/dense tensors with signed-limit PSQT rows.
fn psqt_network() -> Sf19Nnue {
    let mut network = Sf19Nnue {
        description: String::new(),
        network_hash: SF19_NETWORK_HASH,
        ft_biases: vec![0; FT_BIAS_COUNT],
        threat_weights: vec![0; THREAT_WEIGHT_COUNT],
        threat_psqt_weights: vec![0; THREAT_PSQT_COUNT],
        pair_weights: vec![0; PAIR_WEIGHT_COUNT],
        pair_psqt_weights: vec![0; PAIR_PSQT_COUNT],
        half_ka_weights: vec![0; HALF_KA_WEIGHT_COUNT],
        half_ka_psqt_weights: vec![0; HALF_KA_PSQT_COUNT],
        stacks: (0..BUCKET_COUNT)
            .map(|_| Sf19LayerStack {
                fc0_biases: vec![0; FC0_OUTPUTS],
                fc0_weights: vec![0; FC0_WEIGHT_COUNT],
                fc1_biases: vec![0; FC1_OUTPUTS],
                fc1_weights: vec![0; FC1_WEIGHT_COUNT],
                fc2_biases: vec![0; FC2_OUTPUTS],
                fc2_weights: vec![0; FC2_WEIGHT_COUNT],
            })
            .collect(),
    };
    for weights in [
        &mut network.threat_psqt_weights,
        &mut network.pair_psqt_weights,
        &mut network.half_ka_psqt_weights,
    ] {
        for (row, terms) in weights.chunks_exact_mut(BUCKET_COUNT).enumerate() {
            for (bucket, term) in terms.iter_mut().enumerate() {
                let offset = (row % 7) as i32;
                *term = if bucket % 2 == 0 {
                    i32::MAX - offset
                } else {
                    i32::MIN + offset
                };
            }
        }
    }
    network
}

/// Used for verifying that signed-limit rows retain an overflowing prefix and cancel on removal.
#[test]
fn psqt_rows_retain_signed_limits_and_cancellation() {
    for terms in [
        [i32::MAX, i32::MAX, i32::MIN],
        [i32::MIN, i32::MIN, i32::MAX],
    ] {
        let weights: Vec<_> = terms.into_iter().flat_map(|v| [v; BUCKET_COUNT]).collect();
        let mut sums = [0; BUCKET_COUNT];
        for row in 0..3 {
            add_psqt_row(&mut sums, &weights, row);
        }
        let expected: i64 = terms.into_iter().map(i64::from).sum();
        assert!(sums.iter().all(|&v| v == expected));
        for row in (0..3).rev() {
            sub_psqt_row(&mut sums, &weights, row);
        }
        assert_eq!(sums, [0; BUCKET_COUNT]);
    }
}

/// Used for verifying that public score addition saturates only after
/// preserving component cancellation.
#[test]
fn internal_units_saturates_at_the_public_boundary() {
    for (psqt, positional, expected) in [
        (i32::MAX, 1, i32::MAX),
        (i32::MIN, -1, i32::MIN),
        (i32::MAX, i32::MIN, -1),
    ] {
        assert_eq!(
            Sf19Prediction { psqt, positional }.internal_units(),
            expected
        );
    }
}

/// Used for verifying that perspective subtraction, signed truncation and
/// scaling precede saturation.
#[test]
fn psqt_difference_scales_before_public_saturation() {
    let network = psqt_network();
    let mut state = Sf19TransformedState {
        transformed: [0; TRANSFORMED_DIMENSIONS],
        psqt: [i32::MAX.into(); BUCKET_COUNT],
        opponent_psqt: [i32::MIN.into(); BUCKET_COUNT],
        selected_bucket: 0,
    };
    let expected = ((i64::from(i32::MAX) - i64::from(i32::MIN)) / 2) / i64::from(OUTPUT_SCALE);
    assert_eq!(
        i64::from(network.propagate_bucket(&state, 0).psqt),
        expected
    );
    for value in &mut state.psqt {
        *value *= 128;
    }
    for value in &mut state.opponent_psqt {
        *value *= 128;
    }
    assert_eq!(network.propagate_bucket(&state, 0).psqt, i32::MAX);
    std::mem::swap(&mut state.psqt, &mut state.opponent_psqt);
    assert_eq!(network.propagate_bucket(&state, 0).psqt, i32::MIN);
    state.opponent_psqt = state.psqt;
    assert_eq!(network.propagate_bucket(&state, 0).psqt, 0);
    for raw in [-65, -33, -31, -1, 0, 1, 31, 33, 65] {
        state.psqt = [raw.into(); BUCKET_COUNT];
        state.opponent_psqt.fill(0);
        assert_eq!(
            network.propagate_bucket(&state, 0).psqt,
            (raw / 2) / OUTPUT_SCALE
        );
    }
}

/// Used for verifying that dense output remains wide until its own scale
/// division, separate from PSQT.
#[test]
fn dense_signed_limits_reach_the_public_output_without_narrowing_early() {
    let mut network = psqt_network();
    let state = Sf19TransformedState {
        transformed: [0; TRANSFORMED_DIMENSIONS],
        psqt: [0; BUCKET_COUNT],
        opponent_psqt: [0; BUCKET_COUNT],
        selected_bucket: 0,
    };
    for (left, right, final_bias) in [
        (i32::MAX, i32::MIN, i32::MAX),
        (i32::MIN, i32::MAX, i32::MIN),
        (27, 0, 0),
        (-27, 0, 0),
    ] {
        let stack = &mut network.stacks[0];
        stack.fc0_biases[FC0_OUTPUTS - 2] = left;
        stack.fc0_biases[FC0_OUTPUTS - 1] = right;
        stack.fc2_biases[0] = final_bias;
        let forward = i128::from(left) - i128::from(right) + i128::from(final_bias);
        let expected = ((forward * 600 * 16) / (128 * 64 * 2)) / 16;
        let prediction = network.propagate_bucket(&state, 0);
        assert_eq!(i128::from(prediction.positional), expected);
        assert_eq!(prediction.psqt, 0);
    }
}

/// Used for verifying that all three families and lazy move hooks agree with
/// independent wide row sums.
#[test]
fn psqt_limits_survive_full_seeded_and_incremental_rebuilds() {
    let network = Arc::new(psqt_network());

    for position in parity_positions() {
        let board = stockfish_board(&position);
        let mut slot = Sf19HalfKaSlot::new();
        network.refresh_half_ka(&board, &mut slot);
        let full = network.transform(&position);
        let seeded = network.transform_seeded(&position, Some(&slot));
        assert_eq!(full.psqt, seeded.psqt);
        assert_eq!(full.opponent_psqt, seeded.opponent_psqt);
        for perspective in [0, 1] {
            let king = find_king(&board, perspective);
            let half: Vec<_> = board
                .iter()
                .enumerate()
                .filter(|&(_, &p)| p != 0)
                .map(|(s, &p)| half_ka_index(perspective, s, p, king))
                .collect();
            let pairs = active_pawn_pairs(&enumerate_pawn_pairs(&board), perspective, king);
            let threats = active_full_threats(&board, perspective, sf19_threat_tables());
            for bucket in 0..BUCKET_COUNT {
                let mut expected = 0_i64;
                for (rows, weights, actual) in [
                    (
                        &half,
                        &network.half_ka_psqt_weights,
                        slot.psqt[perspective][bucket],
                    ),
                    (
                        &pairs,
                        &network.pair_psqt_weights,
                        slot.pair_psqt[perspective][bucket],
                    ),
                ] {
                    let sum: i64 = rows
                        .iter()
                        .map(|&r| i64::from(weights[r * BUCKET_COUNT + bucket]))
                        .sum();
                    assert_eq!(actual, sum);
                    expected += sum;
                }
                expected += threats
                    .iter()
                    .map(|&r| i64::from(network.threat_psqt_weights[r * BUCKET_COUNT + bucket]))
                    .sum::<i64>();
                let actual = if perspective == position.side_to_move().index() {
                    full.psqt[bucket]
                } else {
                    full.opponent_psqt[bucket]
                };
                assert_eq!(actual, expected);
            }
        }
        assert_child_updates(&network, &position);
    }
}

/// Used for verifying that every legal child covers quiet/capture, king refresh
/// and available special moves.
fn assert_child_updates(network: &Arc<Sf19Nnue>, position: &Position) {
    let mut slot = Sf19HalfKaSlot::new();
    network.refresh_half_ka(&stockfish_board(position), &mut slot);
    let mut evaluator = Sf19NnueEvaluator::new(Arc::clone(network));
    evaluator.begin_search(position, 8).unwrap();
    evaluator.evaluate_at(position, 0);
    for mv in position.legal_moves() {
        let mut child = position.clone();
        let undo = child.make_move(mv).unwrap();
        evaluator.move_played(&child, mv, undo, 1);
        let mut advanced = Sf19HalfKaSlot::new();
        let mut rebuilt = Sf19HalfKaSlot::new();
        let child_board = stockfish_board(&child);
        network.advance_half_ka(&slot, &child_board, &mut advanced);
        network.refresh_half_ka(&child_board, &mut rebuilt);
        assert_eq!(advanced.psqt, rebuilt.psqt, "{mv}");
        assert_eq!(advanced.pair_psqt, rebuilt.pair_psqt, "{mv}");
        assert_eq!(
            evaluator.evaluate_at(&child, 1),
            network.predict(&child).internal_units(),
            "{mv}"
        );
    }
    let mut passed = position.clone();
    if passed.make_null().is_ok() {
        evaluator.null_move_played(1);
        assert_eq!(
            evaluator.evaluate_at(&passed, 1),
            network.predict(&passed).internal_units()
        );
    }
    assert!(evaluator.forward_materializations > 0);
}

/// Used for verifying real-model parity, bounded to the same roots and their legal children.
#[test]
#[ignore = "loads the pinned SF19 model from JANUS_SF19_MODEL; run explicitly"]
fn fixture_model_repository_sf19_psqt_incremental_updates_match_rebuilds() {
    let Some(path) = super::super::tests::sf19_model_or_skip() else {
        return;
    };
    let network = Arc::new(Sf19Nnue::load(path).unwrap());
    for position in parity_positions() {
        assert_child_updates(&network, &position);
    }
}

/// Used for supplying roots that exercise castling, en passant, promotion
/// and pawn/king refresh paths.
fn parity_positions() -> [Position; 4] {
    [
        Position::start(),
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap(),
        Position::from_fen("8/8/8/3pP3/8/8/8/4K2k w - d6 0 2").unwrap(),
        Position::from_fen("8/P6k/8/8/8/8/7K/8 w - - 0 1").unwrap(),
    ]
}
