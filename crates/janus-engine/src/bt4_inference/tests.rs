//! Unit tests for the dense kernels, normalization, policy geometry, GPU
//! admission, and the release-mode full-model parity corpus.

mod miniature;

use super::kernels::{layer_norm_feature_major, softmax_in_place};
use super::weights::{build_policy_gather, Dense};
use super::*;
use crate::bt4_encoding::{compressed_by_internal_map, FROM_TO_POLICY_SIZE};

/// Used for building deterministic nontrivial values without random
/// dependencies.
///
/// # Arguments
///
/// * `length` - number of values generated
/// * `scale` - factor applied to the centered repeating pattern
///
/// # Returns
///
/// Values cycling through a small centered range.
fn patterned(length: usize, scale: f32) -> Vec<f32> {
    (0..length)
        .map(|index| {
            let centered = i16::try_from(index % 29).expect("small remainder fits i16") - 14;
            f32::from(centered) * scale
        })
        .collect()
}

/// Used for verifying that the feature-major dense kernel matches a
/// row-by-row reference computation.
#[test]
fn feature_major_dense_matches_row_reference() {
    let layer = Dense {
        input: 3,
        output: 2,
        weights: vec![0.5, -1.0, 2.0, -0.25, 0.75, 1.5],
        bias: vec![0.125, -0.5],
    };
    let mut input = vec![1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 4.0, 0.25, -0.75];
    let mut output = vec![0.0; 6];
    workers::with_team(1, |team| layer.forward(&mut input, 3, &mut output, team));
    let mut expected = vec![0.0; 6];
    for token in 0..3 {
        for output_feature in 0..2 {
            let mut sum = layer.bias[output_feature];
            for input_feature in 0..3 {
                sum += layer.weights[output_feature * 3 + input_feature]
                    * input[input_feature * 3 + token];
            }
            expected[output_feature * 3 + token] = sum;
        }
    }
    assert_eq!(output, expected);
}

/// Used for verifying that a multi-worker dense pass is bit-identical to
/// the single-worker pass.
#[test]
fn four_worker_dense_is_bit_identical_to_one_worker() {
    let input_dimension = 256;
    let output_dimension = 259;
    let layer = Dense {
        input: input_dimension,
        output: output_dimension,
        weights: patterned(input_dimension * output_dimension, 0.000_5),
        bias: patterned(output_dimension, 0.002),
    };
    let mut input = patterned(input_dimension * TOKENS, 0.001);
    let mut single = vec![0.0; output_dimension * TOKENS];
    let mut parallel = vec![0.0; output_dimension * TOKENS];
    workers::with_team(1, |team| {
        layer.forward(&mut input, TOKENS, &mut single, team);
    });
    workers::with_team(4, |team| {
        layer.forward(&mut input, TOKENS, &mut parallel, team);
    });
    assert_eq!(single, parallel);
}

/// Covers vector-width groups, trailing heads, and a nonzero worker offset.
#[test]
fn smolgen_lanes_match_every_scalar_dot_product() {
    let width = 7;
    let first_head = 3;
    let heads = 11;
    let shared = patterned(ATTENTION_MAP * width, 0.00017);
    let generated = patterned((first_head + heads) * width, -0.0137);
    let mut output = vec![f32::NAN; heads * ATTENTION_MAP];
    super::kernels::project_smolgen_heads(&shared, &generated, &mut output, first_head, width);
    for (head, actual) in output.chunks_exact(ATTENTION_MAP).enumerate() {
        for (cell, value) in actual.iter().enumerate() {
            let mut expected = 0.0_f32;
            for dimension in 0..width {
                expected += generated[(first_head + head) * width + dimension]
                    * shared[cell * width + dimension];
            }
            assert_eq!(
                value.to_bits(),
                expected.to_bits(),
                "head {head} cell {cell}"
            );
        }
    }
}

/// Independent scalar reductions catch changes in rounding order for both
/// heads that use the shared query-key kernel.
#[test]
fn query_key_lane_matches_every_scalar_dot_product() {
    let width = 35;
    let query = patterned(width * TOKENS, 0.017);
    let key = patterned(width * TOKENS, -0.071);
    for from in 0..TOKENS {
        let observed = super::kernels::query_key_row(&query, &key, from);
        for (to, value) in observed.into_iter().enumerate() {
            let mut expected = 0.0_f32;
            for feature in 0..width {
                expected += query[feature * TOKENS + from] * key[feature * TOKENS + to];
            }
            assert_eq!(value.to_bits(), expected.to_bits(), "{from} to {to}");
        }
    }
}

/// Used for verifying that feature-major layer normalization operates
/// independently per token.
#[test]
fn feature_major_layer_norm_is_per_token() {
    let mut values = vec![1.0, 10.0, 3.0, 14.0];
    layer_norm_feature_major(&mut values, 2, 2, &[1.0, 1.0], &[0.0, 0.0], 0.0);
    assert_eq!(values, vec![-1.0, -1.0, 1.0, 1.0]);
}

/// Used for verifying that the generated policy geometry has the
/// declared compressed width, stays inside the internal tensor, and
/// inverts the encoding module's internal-to-compressed map.
#[test]
fn policy_geometry_has_the_declared_compressed_width() {
    let gather = build_policy_gather().expect("geometry is fixed and small");
    assert_eq!(gather.len(), POLICY_SIZE);
    assert_eq!(gather[0], 1);
    assert!(gather.iter().all(|index| *index < INTERNAL_POLICY_SIZE));
    assert_eq!(
        gather
            .iter()
            .filter(|index| **index >= FROM_TO_POLICY_SIZE)
            .count(),
        66
    );
    for (compressed, &internal) in gather.iter().enumerate() {
        assert_eq!(
            compressed_by_internal_map()[internal],
            i16::try_from(compressed).expect("compressed slot fits i16"),
            "gather must invert the encoding map at slot {compressed}"
        );
    }
}

/// Used for proving that both bounded BT4 history owners are admitted
/// before publication and capacity overflow is a typed load failure.
#[test]
fn history_windows_are_fallible_and_preallocated() {
    let history = history_window("test history").expect("fixed history should reserve");
    assert!(history.is_empty());
    assert!(history.capacity() >= HISTORY);

    let error = history_window_with_capacity(usize::MAX, "impossible test history")
        .expect_err("capacity overflow must fail before allocation");
    assert_eq!(error.kind(), Bt4ErrorKind::ResourceLimit);
    assert!(error.to_string().contains("impossible test history"));
}

/// Used for verifying that GPU admission checks every policy logit and
/// WDL probability against the declared tolerances.
#[test]
fn gpu_admission_checks_every_policy_logit_and_wdl_probability() {
    let baseline_policy = vec![2.0; INTERNAL_POLICY_SIZE];
    let mut candidate_policy = vec![
        2.0 + GPU_POLICY_ABSOLUTE_TOLERANCE
            + GPU_POLICY_RELATIVE_TOLERANCE * 2.0;
        INTERNAL_POLICY_SIZE
    ];
    let baseline_wdl = [0.2, 0.5, 0.3];
    let candidate_wdl = [
        0.2 + GPU_WDL_ABSOLUTE_TOLERANCE * 0.9,
        0.5,
        0.3 - GPU_WDL_ABSOLUTE_TOLERANCE * 0.9,
    ];
    validate_gpu_admission(
        &baseline_policy,
        &candidate_policy,
        baseline_wdl,
        candidate_wdl,
    )
    .unwrap();

    candidate_policy[INTERNAL_POLICY_SIZE - 1] += 1.0e-3;
    let error = validate_gpu_admission(
        &baseline_policy,
        &candidate_policy,
        baseline_wdl,
        candidate_wdl,
    )
    .expect_err("one out-of-tolerance tail logit must reject the helper");
    assert_eq!(error.kind(), Bt4ErrorKind::Backend);
    assert!(error.to_string().contains("policy mismatch"));

    candidate_policy.copy_from_slice(&baseline_policy);
    let error = validate_gpu_admission(
        &baseline_policy,
        &candidate_policy,
        baseline_wdl,
        [baseline_wdl[0], baseline_wdl[1] + 0.01, baseline_wdl[2]],
    )
    .expect_err("an out-of-tolerance WDL component must reject the helper");
    assert_eq!(error.kind(), Bt4ErrorKind::Backend);
    assert!(error.to_string().contains("WDL mismatch"));
}

/// Used for verifying that the softmax is normalized and translation
/// invariant.
#[test]
fn softmax_is_normalized_and_translation_invariant() {
    let mut first = [1.0, -2.0, 0.5];
    let mut shifted = [101.0, 98.0, 100.5];
    softmax_in_place(&mut first);
    softmax_in_place(&mut shifted);
    assert_eq!(first.map(f32::to_bits), shifted.map(f32::to_bits));
    assert!((first.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
}

/// Used for verifying that, when finite admitted dense inputs overflow and
/// cancel infinities, neither raw policy logits nor the resulting non-finite
/// WDL escapes as success.
#[test]
fn finite_dense_overflow_is_rejected_before_cpu_prediction_publication() {
    let layer = Dense {
        input: 2,
        output: 3,
        weights: vec![
            f32::MAX,
            f32::MAX,
            -f32::MAX,
            -f32::MAX,
            f32::MAX,
            -f32::MAX,
        ],
        bias: vec![0.0; 3],
    };
    let mut logits = [0.0; 3];
    workers::with_team(1, |team| {
        layer.forward(&mut vec![2.0, 2.0], 1, &mut logits, team);
    });
    assert_eq!(logits[0].to_bits(), f32::INFINITY.to_bits());
    assert_eq!(logits[1].to_bits(), f32::NEG_INFINITY.to_bits());
    assert!(logits[2].is_nan());
    let error = validate_cpu_prediction(&logits, [0.25, 0.5, 0.25]).unwrap_err();
    assert_eq!(error.kind(), Bt4ErrorKind::Format);
    softmax_in_place(&mut logits);
    assert!(logits.iter().any(|value| !value.is_finite()));
    let error = validate_cpu_prediction(&[0.0; 3], logits).unwrap_err();
    assert_eq!(error.kind(), Bt4ErrorKind::Format);
}

/// Used for verifying that WDL lanes and both policy ends are checked,
/// including entries not gathered for the current root; finite predictions
/// retain their exact probability bits.
#[test]
fn cpu_prediction_checks_all_output_families_without_rewriting_finite_values() {
    let mut policy = vec![0.0; INTERNAL_POLICY_SIZE];
    let wdl = [-0.0, 0.25, 0.75];
    assert_eq!(
        validate_cpu_prediction(&policy, wdl)
            .unwrap()
            .map(f32::to_bits),
        wdl.map(f32::to_bits)
    );
    for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for index in [0, INTERNAL_POLICY_SIZE - 1] {
            policy[index] = invalid;
            let error = validate_cpu_prediction(&policy, wdl).unwrap_err();
            assert_eq!(error.kind(), Bt4ErrorKind::Format);
            assert!(error.to_string().contains("non-finite"));
            policy[index] = 0.0;
        }
        for index in 0..WDL_OUTPUTS {
            let mut invalid_wdl = wdl;
            invalid_wdl[index] = invalid;
            let error = validate_cpu_prediction(&policy, invalid_wdl).unwrap_err();
            assert_eq!(error.kind(), Bt4ErrorKind::Format);
        }
    }
}

/// Used for verifying that the logistic centipawn mapping is symmetric
/// and bounded at the extremes.
#[test]
fn logistic_centipawns_are_symmetric_and_bounded() {
    assert_eq!(value_to_centipawns(0.0), 0);
    assert_eq!(value_to_centipawns(0.5), -value_to_centipawns(-0.5));
    assert!(value_to_centipawns(1.0) < 10_000);
    assert!(value_to_centipawns(-1.0) > -10_000);
}

/// Used for verifying that the full pinned model bit-matches the Java
/// oracle corpus and that parallel inference is exact.
///
/// Reports a `fixture skipped:` line and returns when `JANUS_BT4_MODEL`
/// is not set.
#[test]
#[ignore = "loads 706 MiB and runs a representative release-mode parity corpus"]
fn fixture_slow_full_model_matches_java_corpus_and_parallel_is_exact() {
    let Some(path) =
        crate::test_fixtures::env_or_skip("JANUS_BT4_MODEL", "set it to the pinned BT4J v2 model")
    else {
        return;
    };
    let mut network = Bt4Network::load(path).expect("configured BT4 model should load");
    let encoded = vec![0.0; INPUT_CHANNELS * TOKENS];
    let single = network
        .predict_encoded(&encoded)
        .expect("single-worker prediction should succeed");
    network.set_inference_threads(MAX_INFERENCE_THREADS);
    let parallel = network
        .predict_encoded(&encoded)
        .expect("parallel prediction should succeed");
    assert_eq!(single, parallel);
    assert_eq!(
        single.wdl.map(f32::to_bits),
        [1_015_099_385, 1_065_086_390, 957_125_391]
    );
    assert_eq!(single.value.to_bits(), 1_015_027_411);
    assert_eq!(single.policy[0].to_bits(), 1_067_196_419);
    assert_eq!(single.policy[100].to_bits(), 1_062_804_570);
    assert_eq!(single.policy[1_857].to_bits(), 1_043_683_392);

    let start = network
        .predict_position(&Position::start())
        .expect("start-position prediction should succeed");
    assert_eq!(
        start.wdl.map(f32::to_bits),
        [1_044_556_048, 1_059_401_712, 1_042_847_535]
    );
    assert_eq!(start.value.to_bits(), 1_020_301_064);
    assert_eq!(start.policy[293].to_bits(), 1_070_392_255);
    assert_eq!(start.policy[159].to_bits(), 1_070_082_882);
    assert_eq!(start.policy[322].to_bits(), 1_061_077_313);

    let corpus = [
        (
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            [1_043_031_314, 1_059_448_295, 1_044_185_933],
            3_163_353_560,
            322,
            1_080_273_076,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
            [1_028_069_991, 1_049_353_810, 1_059_954_480],
            3_206_622_602,
            328,
            1_078_329_978,
        ),
        (
            "r1bq1rk1/ppp2ppp/2np1n2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 8",
            [1_065_187_133, 1_004_117_840, 995_460_709],
            1_065_132_471,
            67,
            1_073_430_650,
        ),
        (
            "8/2p5/3p4/1P1Pp2k/4Pp2/5P1P/2P3K1/8 b - - 37 61",
            [982_626_832, 985_354_125, 1_065_310_591],
            3_212_775_590,
            888,
            1_063_615_294,
        ),
    ];
    for (fen, expected_wdl, expected_value, policy_index, expected_logit) in corpus {
        let position = Position::from_fen(fen).expect("Java oracle FEN should parse");
        let prediction = network
            .predict_position(&position)
            .expect("corpus prediction should succeed");
        assert_eq!(prediction.wdl.map(f32::to_bits), expected_wdl, "{fen}");
        assert_eq!(prediction.value.to_bits(), expected_value, "{fen}");
        assert_eq!(
            prediction.policy[policy_index].to_bits(),
            expected_logit,
            "{fen}"
        );
    }
}
