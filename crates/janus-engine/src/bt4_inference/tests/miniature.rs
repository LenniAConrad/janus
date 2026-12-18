//! Default-suite forward and loader tests for miniature CRTK BT4J v2 models.
//! The public loader still accepts only the pinned production profile.

use super::*;
use crate::bt4_encoding::encode_history;
use crate::loader_error::mutation::{sweep, Shape};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const MINI: Widths = Widths {
    preproc: 1,
    embedding: 4,
    layers: 1,
    heads: 2,
    ffn: 3,
    smolgen_channels: 1,
    smolgen_hidden: 2,
    smolgen_per_head: 1,
    value: 2,
};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("janus-bt4-mini-{}-{serial}", std::process::id())))
    }

    fn load(&self, bytes: &[u8]) -> Result<Bt4Network, Bt4Error> {
        fs::write(&self.0, bytes).unwrap();
        let model = Bt4Model::open(&self.0)?;
        Bt4Network::from_model(&model, MINI)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct ModelBytes(Vec<u8>);

impl ModelBytes {
    fn word(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn text(&mut self, text: &str) {
        self.word(u32::try_from(text.len()).unwrap());
        self.0.extend_from_slice(text.as_bytes());
    }

    fn array(&mut self, count: u32, leading: &[f32]) {
        self.word(count);
        for &value in leading {
            self.word(value.to_bits());
        }
        self.0
            .resize(self.0.len() + (count as usize - leading.len()) * 4, 0);
    }

    fn dense(&mut self, input: u32, output: u32, weights: &[f32], bias: &[f32]) {
        self.word(input);
        self.word(output);
        self.array(input * output, weights);
        self.array(output, bias);
    }
}

#[derive(Clone, Copy)]
enum MiniaturePolicy<'a> {
    Uniform,
    #[cfg(feature = "mcts")]
    Overflow,
    TokenDependent(&'a [f32]),
}

fn miniature(policy: MiniaturePolicy<'_>) -> Vec<u8> {
    let (add_gate, query, key): (&[f32], f32, f32) = match policy {
        MiniaturePolicy::Uniform => (&[], 2.0, 3.0),
        MiniaturePolicy::TokenDependent(gate) => (gate, 2.0, 3.0),
        #[cfg(feature = "mcts")]
        MiniaturePolicy::Overflow => (&[], f32::MAX, f32::MAX),
    };
    let token_dependent = matches!(policy, MiniaturePolicy::TokenDependent(_));
    let body_gamma: &[f32] = if token_dependent { &[1.0; 4] } else { &[] };
    let mut file = ModelBytes(b"BT4J".to_vec());
    file.word(2);
    for name in ["audit-mini-4x1x2h", "CLASSICAL_112", "PE_DENSE"] {
        file.text(name);
    }
    for word in [112, 64, 4, 1, 2, 1858, 1e-6_f32.to_bits(), 3, 1, 2, 1, 4096] {
        file.word(word);
    }
    for activation in ["MISH", "SWISH", "MISH"] {
        file.text(activation);
    }
    file.0.extend_from_slice(&[1; 4]);

    file.dense(768, 64, &[], &[]);
    file.dense(113, 4, &[], &[]);
    for count in [4, 4, 256] {
        file.array(count, &[]);
    }
    file.array(256, add_gate);
    file.dense(4, 3, &[], &[]);
    file.dense(3, 4, &[], &[]);
    file.array(4, body_gamma);
    file.array(4, &[]);

    file.word(1);
    file.word(2);
    for _ in 0..4 {
        file.dense(4, 4, &[], &[]);
    }
    file.dense(4, 1, &[], &[]);
    file.dense(64, 2, &[], &[]);
    file.array(2, &[]);
    file.array(2, &[]);
    file.dense(2, 2, &[], &[]);
    file.array(2, &[]);
    file.array(2, &[]);
    file.dense(4, 3, &[], &[]);
    file.dense(3, 4, &[], &[]);
    file.array(4, body_gamma);
    file.array(4, &[]);
    file.array(4, body_gamma);
    // The uniform body has zero gamma and supplies feature 0 = 1 at every token.
    let body_beta: &[f32] = if token_dependent { &[] } else { &[1.0] };
    file.array(4, body_beta);
    file.text("MISH");
    file.word((2.0_f64.powf(-0.25) as f32).to_bits());
    file.array(4096, &[]);

    let embedding: &[f32] = if token_dependent { &[1.0, 0.5] } else { &[1.0] };
    file.dense(4, 4, embedding, &[]);
    file.word(0);
    let query_weights: &[f32] = if token_dependent { &[1.0] } else { &[] };
    file.dense(4, 4, query_weights, &[query]);
    file.dense(4, 4, &[1.0], &[key]);
    // The queen projection adds one key, with a half-key shared offset in the
    // token-dependent case.
    let mut promotion_weights = [0.0; 16];
    promotion_weights[0] = 1.0;
    if token_dependent {
        promotion_weights[12] = 0.5;
    }
    file.array(16, &promotion_weights);
    file.text("MISH");
    file.dense(4, 2, &[1.0], &[]);
    file.dense(128, 2, &[1.0], &[]);
    file.dense(2, 3, &[1.0], &[0.0, 0.0, 1.0]);
    file.text("MISH");
    file.0
}

#[test]
fn default_suite_runs_both_heads_of_a_complete_v2_model() {
    let fixture = Fixture::new();
    let mut network = fixture.load(&miniature(MiniaturePolicy::Uniform)).unwrap();
    assert_eq!(
        Bt4Network::load(&fixture.0).unwrap_err().kind(),
        Bt4ErrorKind::UnsupportedShape
    );
    let current = Position::start();
    let prediction = network.predict_position(&current).unwrap();
    // Independent scalar expectations: k = 3 + mish(1), q = 2, scale = 1/2.
    // The WDL logits before softmax are [mish(mish(1)), 0, 1].
    let mish = |x: f64| x * x.exp().ln_1p().tanh();
    let k = (3.0 + mish(1.0)) as f32;
    let wdl = [mish(mish(1.0)).exp(), 1.0, 1.0_f64.exp()];
    let sum: f64 = wdl.iter().sum();
    for (index, &internal) in network.weights.policy_gather.iter().enumerate() {
        let expected =
            if internal >= FROM_TO_POLICY_SIZE && (internal - FROM_TO_POLICY_SIZE) % 3 == 0 {
                2.0 * k
            } else {
                k
            };
        assert!((prediction.policy[index] - expected).abs() < 1.0e-6);
    }
    for (observed, expected) in prediction.wdl.into_iter().zip(wdl) {
        assert!((f64::from(observed) - expected / sum).abs() < 1.0e-7);
    }
    network.set_inference_threads(2);
    assert_eq!(network.predict_position(&current).unwrap(), prediction);
}

#[test]
fn token_dependent_v2_policy_distinguishes_move_direction_and_promotion_files() {
    let mut add_gate = [0.0; 4 * TOKENS];
    for (token, features) in [
        (12, [1.0, 1.0, -1.0, -1.0]), // e2
        (28, [-1.0, -1.0, 1.0, 1.0]), // e4
        (48, [1.0, -1.0, 1.0, -1.0]), // a7
        (55, [-1.0, 1.0, -1.0, 1.0]), // h7
        (56, [1.0, 1.0, -1.0, -1.0]), // a8
        (57, [-1.0, 1.0, -1.0, 1.0]), // b8
        (62, [1.0, -1.0, 1.0, -1.0]), // g8
        (63, [-1.0, -1.0, 1.0, 1.0]), // h8
    ] {
        add_gate[4 * token..4 * token + 4].copy_from_slice(&features);
    }
    let fixture = Fixture::new();
    let mut network = fixture
        .load(&miniature(MiniaturePolicy::TokenDependent(&add_gate)))
        .unwrap();
    let prediction = network.predict_position(&Position::start()).unwrap();

    // Zero sublayers leave the gate on the residual path through three layer
    // norms. Each nonzero gate vector has mean zero and equal lane magnitudes,
    // so its variance is the square of that magnitude after each norm.
    let gain = (0..3).fold(1.0_f64, |gain, _| gain / (gain * gain + 1.0e-6).sqrt());
    let mish = |x: f64| x * x.exp().ln_1p().tanh();
    // The coefficients come from the first feature plus half the second.
    // Fixed compressed slots let the fixture check the public policy order.
    for (mv, slot, from, to, promotion) in [
        ("e2e4", 322, 1.5, -1.5, 0.0),
        ("e4e2", 779, -1.5, 1.5, 0.0),
        ("a7a8q", 1_792, 0.5, 1.5, 1.5),
        ("a7b8q", 1_795, 0.5, -0.5, 1.5),
        ("h7g8q", 1_852, -0.5, 0.5, 1.5),
        ("h7h8q", 1_855, -0.5, -1.5, 1.5),
    ] {
        let query = 2.0 + mish(from * gain);
        let key = 3.0 + mish(to * gain);
        let expected = 0.5 * query * key + promotion * key;
        let actual = f64::from(prediction.policy[slot]);
        assert!(
            (actual - expected).abs() < 2.0e-6,
            "{mv}: {actual} vs {expected}"
        );
    }
}

#[test]
fn executable_v2_fixture_survives_mutation_sweep_without_panicking() {
    let fixture = Fixture::new();
    let mut predictions = 0;
    let mutation_shape = Shape {
        head_bytes: 200,
        head_word_bytes: 132,
        body_samples: 32,
    };
    let report = sweep(
        "executable BT4J v2",
        &miniature(MiniaturePolicy::Uniform),
        true,
        mutation_shape,
        |bytes| {
            let Ok(mut network) = fixture.load(bytes) else {
                return false;
            };
            if let Ok(prediction) = network.predict_position(&Position::start()) {
                predictions += 1;
                assert_eq!(prediction.policy.len(), POLICY_SIZE);
                assert!(prediction
                    .policy
                    .iter()
                    .chain(&prediction.wdl)
                    .all(|f| f.is_finite()));
            }
            true
        },
    );
    assert!(
        report.cases > 500 && report.accepted > 0 && predictions > 1,
        "{report:?}"
    );
}

#[test]
fn active_search_history_matches_fen_and_the_explicit_predecessor() {
    let fixture = Fixture::new();
    let mut network = fixture.load(&miniature(MiniaturePolicy::Uniform)).unwrap();
    let root = Position::from_fen("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 2").unwrap();
    let previous = Position::from_fen("4k3/4p3/8/3P4/8/8/8/4K3 b - - 0 1").unwrap();

    network.predict_position(&root).unwrap();
    let fen_planes = network.workspace.encoded.clone();
    network.set_root_history(std::slice::from_ref(&root));
    network.begin_mcts_path(&root);
    network.evaluate_policy_value(&root, &[]);
    assert_eq!(network.workspace.encoded, fen_planes);

    let mut explicit = vec![previous, root.clone()];
    let mut position = root;
    for ply in ["e1f1", "e8f8", "f1g1", "f8g8", "g1h1", "g8h8", "h1g1"] {
        let mv = position.parse_uci_move(ply).unwrap();
        position.make_move(mv).unwrap();
        network.mcts_path_position(&position);
        network.evaluate_policy_value(&position, &[]);
        explicit.push(position.clone());
        let expected = encode_history(&explicit).unwrap();
        assert_eq!(network.workspace.encoded, expected.planes());
    }
}

#[cfg(feature = "mcts")]
#[test]
fn neutral_substitutions_are_counted_per_search_and_then_reset() {
    use crate::{Mcts, MctsLimits};

    let fixture = Fixture::new();
    let mut search = Mcts::new(fixture.load(&miniature(MiniaturePolicy::Overflow)).unwrap());
    let root = Position::start();
    for budget in [3, 1] {
        assert_eq!(search.search(&root, budget).simulations, budget);
        let (count, error) = search.evaluator().prediction_failure_summary().unwrap();
        assert_eq!(count, budget);
        assert!(error
            .to_string()
            .contains("CPU prediction contains a non-finite value"));
    }
    assert_eq!(
        search
            .search_with_limits(&root, MctsLimits::simulations(0))
            .simulations,
        0
    );
    assert!(search.evaluator().prediction_failure_summary().is_none());
}

/// A stopped MCTS leaf publishes no value and preserves the active helper
/// so the next search receives its own policy and value.
#[cfg(all(feature = "gpu", unix))]
#[test]
fn stopped_gpu_leaf_preserves_backend_and_next_search_prediction() {
    use crate::bt4_gpu::tests::process::interruptible_helper;

    let helper = interruptible_helper(2);
    let fixture = Fixture::new();
    let mut network = fixture.load(&miniature(MiniaturePolicy::Uniform)).unwrap();
    let client = helper.connect().unwrap();
    let status = client.status().clone();
    network.backend_status = status.clone();
    network.gpu = Some(client);

    let root = Position::start();
    let legal_moves = root.legal_moves();
    network.begin_mcts_search();
    network.begin_mcts_path(&root);
    let stop = || helper.first_prediction_received().then_some(Duration::ZERO);
    assert!(network
        .evaluate_mcts_leaf(&root, &legal_moves, &stop)
        .is_none());
    assert!(helper.first_prediction_received());
    assert_eq!(network.backend_status(), &status);
    assert!(network.prediction_failure_summary().is_none());

    helper.release_first_prediction();
    network.begin_mcts_search();
    network.begin_mcts_path(&root);
    let prediction = network
        .evaluate_mcts_leaf(&root, &legal_moves, &|| None)
        .unwrap();
    assert_eq!(prediction.value.to_bits(), (-0.75_f32).to_bits());
    assert_eq!(prediction.draw.to_bits(), 0.25_f32.to_bits());
    assert_eq!(
        prediction.policy_logits,
        legal_moves
            .into_iter()
            .map(|mv| (mv, -3.0))
            .collect::<Vec<_>>()
    );
    assert_eq!(network.backend_status(), &status);
    assert!(network.prediction_failure_summary().is_none());
}

/// The upload preserves every validated tensor with the execution gate layout.
#[cfg(feature = "gpu")]
#[test]
fn upload_preserves_tensor_order_and_transposes_input_gates_once() {
    let fixture = Fixture::new();
    let mut bytes = miniature(MiniaturePolicy::Uniform);
    std::fs::write(&fixture.0, &bytes).unwrap();
    let tensors = Bt4Model::open(&fixture.0).unwrap().tensors().to_vec();
    let mut expected = b"BT4W".to_vec();
    expected.extend_from_slice(&1.0e-6_f32.to_le_bytes());
    expected.extend_from_slice(&(2.0_f64.powf(-0.25) as f32).to_le_bytes());
    for (index, tensor) in tensors.iter().enumerate() {
        let offset = usize::try_from(tensor.byte_offset).unwrap();
        let count = usize::try_from(tensor.elements).unwrap();
        // A distinct, finite value in each position exposes swapped tensors
        // even when their sizes are identical.
        let values: Vec<_> = (0..count)
            .map(|element| 1.0_f32.to_bits() + u32::try_from(index * 100_000 + element).unwrap())
            .collect();
        for (element, value) in values.iter().enumerate() {
            let first = offset + 4 * element;
            bytes[first..first + 4].copy_from_slice(&value.to_le_bytes());
        }
        expected.extend_from_slice(&u32::try_from(count).unwrap().to_le_bytes());
        if matches!(tensor.name.as_str(), "input.mult_gate" | "input.add_gate") {
            for feature in 0..MINI.embedding {
                for token in 0..TOKENS {
                    expected
                        .extend_from_slice(&values[token * MINI.embedding + feature].to_le_bytes());
                }
            }
        } else {
            for value in values {
                expected.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    expected.extend_from_slice(b"WEND");

    let network = fixture.load(&bytes).unwrap();
    std::fs::write(&fixture.0, b"the model path changed after loading").unwrap();
    let mut upload = Vec::new();
    super::super::upload::write_weights(&mut upload, &network.weights).unwrap();
    assert_eq!(upload.len(), expected.len());
    assert_eq!(
        upload
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual != expected),
        None,
        "first byte where the upload differs from the independent manifest order"
    );
}

/// Fill the complete synthetic model with nonuniform finite tensors, and
/// alternate positions and worker counts to expose stale activations.
#[test]
fn patterned_model_matches_across_workers_on_successive_histories() {
    let fixture = Fixture::new();
    let mut bytes = miniature(MiniaturePolicy::Uniform);
    fs::write(&fixture.0, &bytes).unwrap();
    let tensors = Bt4Model::open(&fixture.0).unwrap().tensors().to_vec();
    for (index, tensor) in tensors.iter().enumerate() {
        let offset = usize::try_from(tensor.byte_offset).unwrap();
        let elements = usize::try_from(tensor.elements).unwrap();
        let data = patterned(elements + index, 0.0137);
        for (destination, value) in bytes[offset..offset + 4 * elements]
            .chunks_exact_mut(4)
            .zip(&data[index..])
        {
            destination.copy_from_slice(&value.to_le_bytes());
        }
    }
    let mut model = fixture.load(&bytes).unwrap();
    let start = Position::start();
    let mut played = start.clone();
    played
        .make_move(played.parse_uci_move("e2e4").unwrap())
        .unwrap();
    let mut reply = played.clone();
    reply
        .make_move(reply.parse_uci_move("g8f6").unwrap())
        .unwrap();
    let history = [start, played, reply];
    let reference: Vec<_> = (1..=history.len())
        .map(|length| model.predict_history(&history[..length]).unwrap())
        .collect();
    assert_ne!(reference[0].policy, reference[2].policy);
    for threads in [2, 3, MAX_INFERENCE_THREADS, 1] {
        model.set_inference_threads(threads);
        for (index, expected) in reference.iter().enumerate().rev() {
            let actual = model.predict_history(&history[..=index]).unwrap();
            assert!(actual.policy.into_iter().map(f32::to_bits).eq(expected
                .policy
                .iter()
                .copied()
                .map(f32::to_bits)));
            assert_eq!(actual.wdl.map(f32::to_bits), expected.wdl.map(f32::to_bits));
        }
    }
}
