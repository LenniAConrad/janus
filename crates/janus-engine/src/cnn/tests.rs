//! Unit tests for the classical encoder, policy indexing, model parsing, and
//! scalar inference.
//!
//! Small hand-built `LC0J` byte sequences exercise the parser and both heads;
//! optional repository-model tests run only when the pinned 10x128 network is
//! present on disk.

// Fixture arithmetic casts small known values and indexes parallel arrays, and the
// inference tests compare floats exactly because the scalar path is deterministic.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop
)]

use super::inference::encode_history_into;
use super::layers::try_zeroed_f32;
use super::parse::{MAGIC, VERSION};
use super::*;
use crate::bt4_encoding::PLANES_PER_BOARD;
use crate::loader_error::mutation::{sweep, Shape};
use janus_core::{Color, Piece, PieceKind};

/// Used for verifying that impossible CNN scratch capacity is rejected
/// before zero-initialization reaches an infallible allocation path.
#[test]
fn fallible_workspace_vector_refuses_capacity_overflow() {
    let error = try_zeroed_f32(usize::MAX, "overflow fixture").unwrap_err();
    assert_eq!(error.kind(), CnnErrorKind::ResourceLimit);
    assert!(error.message().contains("overflow fixture"));
}

/// Used for verifying that fallible model admission preserves every
/// required workspace length, zero value, and temporal-history reserve.
#[test]
fn fallible_workspace_admission_preserves_complete_zero_state() {
    let model = CnnModel::from_bytes(&tiny_model_bytes()).unwrap();
    let buffers: [(&str, &[f32], usize); 11] = [
        (
            "encoded",
            &model.workspace.encoded,
            INPUT_CHANNELS * BOARD_SQUARES,
        ),
        ("current", &model.workspace.current, BOARD_SQUARES),
        ("next", &model.workspace.next, BOARD_SQUARES),
        ("temporary", &model.workspace.temporary, BOARD_SQUARES),
        (
            "policy hidden",
            &model.workspace.policy_hidden,
            BOARD_SQUARES,
        ),
        (
            "policy planes",
            &model.workspace.policy_planes,
            RAW_POLICY_SIZE,
        ),
        ("value input", &model.workspace.value_input, BOARD_SQUARES),
        ("value hidden", &model.workspace.value_hidden, 1),
        ("SE pooled", &model.workspace.se_pooled, 1),
        ("SE hidden", &model.workspace.se_hidden, 1),
        ("SE gates", &model.workspace.se_gates, 2),
    ];
    for (label, values, expected_length) in buffers {
        assert_eq!(values.len(), expected_length, "{label}");
        assert!(values.iter().all(|value| value.to_bits() == 0), "{label}");
    }
    assert_eq!(
        model.workspace.value_logits.map(f32::to_bits),
        [0; WDL_OUTPUTS]
    );
    assert!(model.history.root().is_empty());
    assert!(model.history.active().is_empty());
    assert!(model.history.capacity() >= HISTORY);
}

/// Used for verifying that FEN-only encoding without a recorded double push
/// repeats the current placement and swaps perspective for black.
///
/// Checks white-pawn planes for both colors, the equality of the first
/// two history slots, the castling and constant auxiliary planes, the
/// side-to-move plane, and the halfmove-clock plane.
#[test]
fn classical_planes_repeat_current_position_and_swap_perspective() {
    let white = Position::start();
    let encoded = encode_position(&white);
    assert_eq!(encoded.len(), INPUT_CHANNELS * BOARD_SQUARES);
    for square in 8..16 {
        assert_eq!(encoded[square], 1.0, "white pawn plane square {square}");
        assert_eq!(encoded[6 * 64 + square + 40], 1.0);
    }
    assert_eq!(&encoded[0..13 * 64], &encoded[13 * 64..26 * 64]);
    for plane in 104..108 {
        assert!(encoded[plane * 64..plane * 64 + 64]
            .iter()
            .all(|value| *value == 1.0));
    }
    assert!(encoded[108 * 64..109 * 64]
        .iter()
        .all(|value| *value == 0.0));
    assert!(encoded[111 * 64..112 * 64]
        .iter()
        .all(|value| *value == 1.0));

    let black =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 7 1").unwrap();
    let encoded = encode_position(&black);
    for square in 8..16 {
        assert_eq!(encoded[square], 1.0, "black pawn is ours at {square}");
    }
    assert!(encoded[108 * 64..109 * 64]
        .iter()
        .all(|value| *value == 1.0));
    assert!(encoded[109 * 64..110 * 64]
        .iter()
        .all(|value| *value == 7.0));
}

/// Compares all planes bit for bit while reporting the first differing cell.
fn assert_planes_match(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{context}: plane {}, square {}",
            index / BOARD_SQUARES,
            index % BOARD_SQUARES
        );
    }
}

/// Checks standalone CNN input against BT4's FEN encoder for both perspectives,
/// including a double push with no legal en passant capture.
#[test]
fn fen_en_passant_root_matches_bt4_classical112_planes() {
    let mut model = CnnModel::from_bytes(&tiny_model_bytes()).unwrap();
    model.begin_mcts_path(&Position::start());
    for fen in [
        "k7/8/8/3Pp3/8/8/8/7K w - e6 0 2",
        "7k/8/8/8/4P3/8/8/K7 b - e3 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let expected = bt4_encoding::encode_lc0_fen_position(&position);

        assert_planes_match(&encode_position(&position), expected.planes(), "encoder");
        let _ = model.predict(&position);
        assert_planes_match(&model.workspace.encoded, expected.planes(), "prediction");
        let _ = model.evaluate(&position);
        assert_planes_match(&model.workspace.encoded, expected.planes(), "value");
        let _ = model.evaluate_policy_value(&position, &position.legal_moves());
        assert_planes_match(
            &model.workspace.encoded,
            expected.planes(),
            "policy fallback",
        );
    }
}

/// Checks that a root with a recorded double push supplies a predecessor to
/// missing slots as the path grows, matching the explicit real history.
#[test]
fn fen_en_passant_mcts_history_recovers_only_missing_slots() {
    let predecessor = Position::from_fen("k7/4p3/8/3P4/8/8/8/7K b - - 0 1").unwrap();
    let mut root = predecessor.clone();
    root.make_move(root.parse_uci_move("e7e5").unwrap())
        .unwrap();
    let mut leaf = root.clone();
    leaf.make_move(leaf.parse_uci_move("d5e6").unwrap())
        .unwrap();

    let mut model = CnnModel::from_bytes(&tiny_model_bytes()).unwrap();
    model.begin_mcts_path(&root);
    let _ = model.evaluate_policy_value(&root, &root.legal_moves());
    let expected_root = bt4_encoding::encode_lc0_fen_position(&root);
    assert_planes_match(
        &model.workspace.encoded,
        expected_root.planes(),
        "MCTS root",
    );

    model.mcts_path_position(&leaf);
    let _ = model.evaluate_policy_value(&leaf, &leaf.legal_moves());
    let transcript = [predecessor, root, leaf.clone()];
    let expected_leaf = bt4_encoding::encode_history(&transcript).unwrap();
    assert_planes_match(
        &model.workspace.encoded,
        expected_leaf.planes(),
        "MCTS leaf",
    );

    model.set_root_history(&transcript);
    model.begin_mcts_path(&leaf);
    let _ = model.evaluate_policy_value(&leaf, &leaf.legal_moves());
    assert_planes_match(
        &model.workspace.encoded,
        expected_leaf.planes(),
        "MCTS explicit history",
    );
}

/// Used for verifying that history encoding orders slots newest first and
/// pads missing slots with the oldest position.
///
/// Encodes a three-position window, compares each slot's white-pawn plane
/// bits against the expected position, and checks that every repetition
/// plane stays zero.
#[test]
fn classical_history_is_newest_first_with_oldest_padding() {
    let start = Position::start();
    let mut after_e4 = start.clone();
    let e4 = after_e4.parse_uci_move("e2e4").unwrap();
    after_e4.make_move(e4).unwrap();
    let mut after_e5 = after_e4.clone();
    let e5 = after_e5.parse_uci_move("e7e5").unwrap();
    after_e5.make_move(e5).unwrap();
    let history = [start.clone(), after_e4.clone(), after_e5.clone()];
    let mut encoded = vec![0.0; INPUT_CHANNELS * BOARD_SQUARES];
    encode_history_into(&history, &mut encoded);

    let plane_bits = |plane: usize| {
        encoded[plane * BOARD_SQUARES..(plane + 1) * BOARD_SQUARES]
            .iter()
            .enumerate()
            .fold(0_u64, |bits, (square, value)| {
                if *value == 1.0 {
                    bits | (1_u64 << square)
                } else {
                    bits
                }
            })
    };
    let white_pawns = |position: &Position| {
        position
            .piece_bitboard(Piece::new(Color::White, PieceKind::Pawn))
            .swap_bytes()
    };
    assert_eq!(plane_bits(0), white_pawns(&after_e5));
    assert_eq!(plane_bits(PLANES_PER_BOARD), white_pawns(&after_e4));
    assert_eq!(plane_bits(2 * PLANES_PER_BOARD), white_pawns(&start));
    assert_eq!(plane_bits(3 * PLANES_PER_BOARD), white_pawns(&start));
    for slot in 0..HISTORY {
        let repetition = slot * PLANES_PER_BOARD + 12;
        assert!(
            encoded[repetition * BOARD_SQUARES..(repetition + 1) * BOARD_SQUARES]
                .iter()
                .all(|value| *value == 0.0)
        );
    }
}

/// Used for verifying that the MCTS path window retains the newest real
/// positions and resets on a mismatched root.
///
/// Configures a ten-position root history, checks that beginning a path
/// at the matching root copies the retained window and feeds the encoder,
/// that appending a descendant drops the oldest slot at capacity, and
/// that a foreign root restarts the window from that root alone.
#[test]
fn mcts_path_window_retains_newest_real_positions() {
    let mut positions = vec![Position::start()];
    let mut position = Position::start();
    for move_text in [
        "a2a3", "a7a6", "b2b3", "b7b6", "c2c3", "c7c6", "d2d3", "d7d6", "e2e3",
    ] {
        let mv = position.parse_uci_move(move_text).unwrap();
        position.make_move(mv).unwrap();
        positions.push(position.clone());
    }

    let mut model = CnnModel::from_bytes(&tiny_model_bytes()).unwrap();
    model.set_root_history(&positions);
    assert_eq!(
        model.history.root(),
        &positions[positions.len() - HISTORY..]
    );

    let root = positions.last().unwrap();
    model.begin_path(root);
    assert_eq!(model.history.active(), model.history.root());
    let mut expected = vec![0.0; INPUT_CHANNELS * BOARD_SQUARES];
    encode_history_into(model.history.root(), &mut expected);
    let repeated_root = encode_position(root);
    assert_ne!(expected, repeated_root);
    model.evaluate_policy_and_value(root, &root.legal_moves());
    assert_eq!(model.workspace.encoded, expected);

    let mut descendant = root.clone();
    let mv = descendant.legal_moves()[0];
    descendant.make_move(mv).unwrap();
    model.append_path_position(&descendant);
    assert_eq!(model.history.active().len(), HISTORY);
    assert_eq!(
        model.history.active()[0],
        positions[positions.len() - HISTORY + 1]
    );
    assert_eq!(model.history.active().last(), Some(&descendant));

    model.begin_path(&Position::start());
    assert_eq!(model.history.active(), [Position::start()]);
}

/// Both internal castle encodings select the same CRTK policy slot as a move
/// to the participating rook. Rank reflection gives Black the same geometry.
#[test]
fn castling_policy_index_is_dialect_independent() {
    for (side, rank) in [("w", 1), ("b", 8)] {
        let fen = format!("r3k2r/8/8/8/8/8/8/R3K2R {side} KQkq - 0 1");
        let orthodox = Position::from_fen_in_variant(&fen, false).unwrap();
        let chess960 = Position::from_fen_in_variant(&fen, true).unwrap();
        // An ordinary rook move supplies the existing CRTK index for each ray.
        let ray_fen = format!("4r3/7k/8/8/8/8/7K/4R3 {side} - - 0 1");
        let rays = Position::from_fen(&ray_fen).unwrap();
        for (king_file, rook_file) in [('g', 'h'), ('c', 'a')] {
            let king_text = format!("e{rank}{king_file}{rank}");
            let rook_text = format!("e{rank}{rook_file}{rank}");
            let castle = orthodox.parse_uci_move(&king_text).unwrap();
            let castle960 = chess960.parse_uci_move(&rook_text).unwrap();
            assert_ne!(castle.to(), castle960.to());
            let expected = raw_policy_index(&rays, rays.parse_uci_move(&rook_text).unwrap())
                .expect("horizontal rook move has a CRTK policy slot");
            assert_eq!(
                raw_policy_index(&orthodox, castle),
                Some(expected),
                "{king_text}"
            );
            assert_eq!(
                raw_policy_index(&chess960, castle960),
                Some(expected),
                "{rook_text}"
            );
        }
    }
}

/// Used for verifying that classical policy indices match the Java
/// layout.
///
/// Checks a pawn push, a knight development move, a knight
/// underpromotion, and a queen promotion against their known raw indices.
#[test]
fn classical_policy_indices_match_the_java_layout() {
    let start = Position::start();
    assert_eq!(
        raw_policy_index(&start, start.parse_uci_move("e2e4").unwrap()),
        Some(76)
    );
    assert_eq!(
        raw_policy_index(&start, start.parse_uci_move("g1f3").unwrap()),
        Some(4_038)
    );
    let promotion = Position::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(
        raw_policy_index(&promotion, promotion.parse_uci_move("a7a8n").unwrap()),
        Some(4_144)
    );
    assert_eq!(
        raw_policy_index(&promotion, promotion.parse_uci_move("a7a8q").unwrap()),
        Some(48)
    );
}

/// Used for verifying that a tiny SE model runs both heads and clamps the
/// inference-thread setting.
///
/// Confirms the two-or-three-thread fallback to one, the metadata of the
/// hand-built model, the mapped policy size and bias-driven values, the
/// ordered normalized WDL outputs, and the legal-move logit extraction.
#[test]
fn tiny_se_model_runs_policy_and_wdl_heads() {
    let bytes = tiny_model_bytes();
    let mut model = CnnModel::from_bytes(&bytes).unwrap();
    assert_eq!(model.inference_threads(), 1);
    model.set_inference_threads(0);
    assert_eq!(model.inference_threads(), 1);
    model.set_inference_threads(2);
    assert_eq!(model.inference_threads(), 1);
    model.set_inference_threads(MAX_INFERENCE_THREADS + 1);
    assert_eq!(model.inference_threads(), MAX_INFERENCE_THREADS);
    assert_eq!(model.info().input_channels, 112);
    assert_eq!(model.info().trunk_channels, 1);
    assert_eq!(model.info().residual_blocks, 1);
    let prediction = model.predict(&Position::start());
    assert_eq!(prediction.policy.len(), RAW_POLICY_SIZE);
    assert_eq!(prediction.policy[76], 1.0);
    assert!(prediction.wdl[0] > prediction.wdl[1]);
    assert!(prediction.wdl[1] > prediction.wdl[2]);
    assert!((prediction.wdl.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
    assert!(prediction.value > 0.5);

    let legal = Position::start().legal_moves();
    let policy_value = model.evaluate_policy_value(&Position::start(), &legal);
    assert_eq!(policy_value.policy_logits.len(), legal.len());
    assert!(policy_value.value > 0.5);
}

/// Used for verifying that non-finite WDL logits fall back to uniform. Finite
/// admitted tensors can overflow or cancel infinities in any WDL lane. Such
/// logits must use the uniform fallback rather than favouring other lanes.
#[test]
fn non_finite_wdl_logits_fall_back_to_uniform() {
    for pair in [[2.0, 0.0], [-2.0, 0.0], [2.0, -2.0]] {
        for lane in 0..WDL_OUTPUTS {
            let (mut bytes, at) = tiny_model_layout();
            patch_i32(&mut bytes, HEADER_VALUE_HIDDEN, 1, 2);
            let mut heads = Vec::new();
            push_dense(&mut heads, 2, 64, vec![0.0; 128], vec![f32::MAX; 2]);
            let mut weights = vec![0.0; WDL_OUTPUTS * 2];
            weights[lane * 2..lane * 2 + 2].copy_from_slice(&pair);
            push_dense(&mut heads, 3, 2, weights, vec![0.0; WDL_OUTPUTS]);
            splice_section(&mut bytes, at.value_first, at.policy_map, &heads);

            let mut model = CnnModel::from_bytes(&bytes).unwrap();
            let prediction = model.predict(&Position::start());
            assert!(!model.workspace.value_logits[lane].is_finite());
            assert_eq!(
                prediction.wdl,
                [1.0 / 3.0; WDL_OUTPUTS],
                "{pair:?}, lane {lane}"
            );
        }
    }
}

/// Used for verifying that truncated tensors and a wrong magic are
/// rejected with the expected error categories.
#[test]
fn malformed_tensor_length_and_policy_map_are_rejected() {
    let mut truncated = tiny_model_bytes();
    truncated.pop();
    assert_eq!(
        CnnModel::from_bytes(&truncated).unwrap_err().kind(),
        CnnErrorKind::InvalidFormat
    );

    let mut bad_magic = tiny_model_bytes();
    bad_magic[0] = b'X';
    assert_eq!(
        CnnModel::from_bytes(&bad_magic).unwrap_err().kind(),
        CnnErrorKind::UnsupportedFormat
    );
}

/// Used for locating the input-channel field of the `LC0J` header.
const HEADER_INPUT_CHANNELS: usize = 8;
/// Used for locating the trunk-channel field of the `LC0J` header.
const HEADER_TRUNK_CHANNELS: usize = 12;
/// Used for locating the residual-block field of the `LC0J` header.
const HEADER_BLOCKS: usize = 16;
/// Used for locating the policy-channel field of the `LC0J` header.
const HEADER_POLICY_CHANNELS: usize = 20;
/// Used for locating the value-channel field of the `LC0J` header.
const HEADER_VALUE_CHANNELS: usize = 24;
/// Used for locating the value-hidden-width field of the `LC0J` header.
const HEADER_VALUE_HIDDEN: usize = 28;
/// Used for locating the policy-map-length field of the `LC0J` header.
const HEADER_POLICY_MAP_LENGTH: usize = 32;
/// Used for locating the WDL-output field of the `LC0J` header.
const HEADER_WDL_OUTPUTS: usize = 36;

/// Used for overwriting one little-endian `i32` field of a model.
///
/// The old value is asserted first, so an offset that drifted from the layout
/// fails the test instead of silently corrupting a different field.
///
/// # Arguments
///
/// * `bytes` - model bytes patched in place
/// * `offset` - byte offset of the field
/// * `original` - value the fixture must hold there
/// * `value` - replacement value
fn patch_i32(bytes: &mut [u8], offset: usize, original: i32, value: i32) {
    let field = &mut bytes[offset..offset + 4];
    assert_eq!(
        i32::from_le_bytes([field[0], field[1], field[2], field[3]]),
        original,
        "fixture field at byte {offset} moved"
    );
    field.copy_from_slice(&value.to_le_bytes());
}

/// Used for replacing one section of a model with differently shaped bytes.
///
/// # Arguments
///
/// * `bytes` - model bytes spliced in place
/// * `start` - first byte of the replaced section
/// * `end` - one past the last byte of the replaced section
/// * `replacement` - serialized section written instead
fn splice_section(bytes: &mut Vec<u8>, start: usize, end: usize, replacement: &[u8]) {
    bytes.splice(start..end, replacement.iter().copied());
}

/// Used for serializing a convolution section on its own.
///
/// # Arguments
///
/// * `output` - declared output channel count
/// * `input` - declared input channel count
/// * `kernel` - declared square kernel width
///
/// # Returns
///
/// A section with all-zero weights and biases of the declared sizes.
fn conv_section(output: usize, input: usize, kernel: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    push_conv(
        &mut bytes,
        output as i32,
        input as i32,
        kernel as i32,
        vec![0.0; output * input * kernel * kernel],
        vec![0.0; output],
    );
    bytes
}

/// Used for one expected rejection: a case name, the corrupted model, and the
/// kind and exact message the parser must report for it.
type Rejection = (&'static str, Vec<u8>, CnnErrorKind, String);

/// Used for deriving corrupted copies of the tiny model.
struct Corrupter {
    /// Used for the valid model every case starts from.
    model: Vec<u8>,
    /// Used for the section offsets inside [`Corrupter::model`].
    at: TinyLayout,
}

impl Corrupter {
    /// Used for building the corrupter over a fresh tiny model.
    ///
    /// # Returns
    ///
    /// A corrupter holding the valid model and its layout.
    fn new() -> Self {
        let (model, at) = tiny_model_layout();
        Self { model, at }
    }

    /// Used for copying the model with one `i32` field replaced.
    ///
    /// # Arguments
    ///
    /// * `offset` - byte offset of the field
    /// * `original` - value the fixture must hold there
    /// * `value` - replacement value
    ///
    /// # Returns
    ///
    /// The corrupted copy.
    fn patched(&self, offset: usize, original: i32, value: i32) -> Vec<u8> {
        let mut bytes = self.model.clone();
        patch_i32(&mut bytes, offset, original, value);
        bytes
    }

    /// Used for copying the model with one `f32` scalar replaced.
    ///
    /// # Arguments
    ///
    /// * `offset` - byte offset of the scalar
    /// * `value` - replacement value
    ///
    /// # Returns
    ///
    /// The corrupted copy.
    fn with_scalar(&self, offset: usize, value: f32) -> Vec<u8> {
        let mut bytes = self.model.clone();
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        bytes
    }

    /// Used for copying the model with one section replaced.
    ///
    /// # Arguments
    ///
    /// * `start` - first byte of the replaced section
    /// * `end` - one past the last byte of the replaced section
    /// * `replacement` - serialized section written instead
    ///
    /// # Returns
    ///
    /// The corrupted copy.
    fn spliced(&self, start: usize, end: usize, replacement: &[u8]) -> Vec<u8> {
        let mut bytes = self.model.clone();
        splice_section(&mut bytes, start, end, replacement);
        bytes
    }
}

/// Used for checking that each case is rejected with its exact kind and
/// message.
///
/// # Arguments
///
/// * `cases` - the corrupted models and the diagnostics they must earn
fn assert_rejections(cases: Vec<Rejection>) {
    for (name, bytes, kind, message) in cases {
        let error = CnnModel::from_bytes(&bytes).expect_err(name);
        assert_eq!(error.kind(), kind, "{name}: {}", error.message());
        assert_eq!(error.message(), message, "{name}");
    }
}

/// Used for verifying that every violation in the `LC0J` header, from the
/// signature to the WDL width, is rejected with its own kind and diagnostic.
#[test]
fn header_violations_are_rejected_with_their_diagnostic() {
    use CnnErrorKind::{InvalidFormat, ResourceLimit, UnsupportedFormat};

    let c = Corrupter::new();
    let raw = RAW_POLICY_SIZE as i32;
    let mut bad_magic = c.model.clone();
    bad_magic[0] = b'X';
    assert_rejections(vec![
        (
            "wrong magic",
            bad_magic,
            UnsupportedFormat,
            "file is not an LC0J model".into(),
        ),
        (
            "wrong version",
            c.patched(4, 1, 2),
            UnsupportedFormat,
            "unsupported LC0J version 2".into(),
        ),
        (
            "zero input channels",
            c.patched(HEADER_INPUT_CHANNELS, 112, 0),
            InvalidFormat,
            "invalid input channels: 0".into(),
        ),
        (
            "negative input channels",
            c.patched(HEADER_INPUT_CHANNELS, 112, -1),
            InvalidFormat,
            "invalid input channels: -1".into(),
        ),
        (
            "oversized input channels",
            c.patched(HEADER_INPUT_CHANNELS, 112, 4096),
            ResourceLimit,
            "LC0J input channels is 4096; limit is 2048".into(),
        ),
        (
            "unsupported input channels",
            c.patched(HEADER_INPUT_CHANNELS, 112, 113),
            UnsupportedFormat,
            format!("LC0J input has 113 channels; classical encoder requires {INPUT_CHANNELS}"),
        ),
        (
            "too many residual blocks",
            c.patched(HEADER_BLOCKS, 1, 257),
            ResourceLimit,
            "LC0J residual blocks is 257; limit is 256".into(),
        ),
        (
            "short policy map",
            c.patched(HEADER_POLICY_MAP_LENGTH, raw, raw - 1),
            UnsupportedFormat,
            format!("LC0J policy map has {} entries; expected {raw}", raw - 1),
        ),
        (
            "oversized policy map",
            c.patched(HEADER_POLICY_MAP_LENGTH, raw, raw + 1),
            ResourceLimit,
            format!("LC0J policy map length is {}; limit is {raw}", raw + 1),
        ),
        (
            "wrong WDL width",
            c.patched(HEADER_WDL_OUTPUTS, 3, 2),
            UnsupportedFormat,
            "LC0J value head has 2 outputs; expected 3".into(),
        ),
        (
            "oversized WDL width",
            c.patched(HEADER_WDL_OUTPUTS, 3, 4),
            ResourceLimit,
            "LC0J WDL outputs is 4; limit is 3".into(),
        ),
    ]);
}

/// Used for verifying that kernel, tensor-length and scalar violations in the
/// convolution and dense readers are rejected with their own diagnostic.
#[test]
fn tensor_violations_are_rejected_with_their_diagnostic() {
    use CnnErrorKind::{InvalidFormat, ResourceLimit, UnsupportedFormat};

    let c = Corrupter::new();
    let at = &c.at;
    let tensor_limit = MAX_MODEL_BYTES / 4;
    // A convolution section is: output, input, kernel, weight count, weights,
    // bias count, bias; the 1x1x1 ones hold one weight and one bias.
    assert_rejections(vec![
        (
            "input convolution against the declared trunk",
            c.patched(HEADER_TRUNK_CHANNELS, 1, 2),
            InvalidFormat,
            "input convolution shape is 1x112, expected 2x112".into(),
        ),
        (
            "zero kernel",
            c.patched(at.input_conv + 8, 1, 0),
            InvalidFormat,
            "invalid input convolution kernel: 0".into(),
        ),
        (
            "unsupported kernel width",
            c.patched(at.input_conv + 8, 1, 2),
            UnsupportedFormat,
            "input convolution uses unsupported 2x2 kernel".into(),
        ),
        (
            "oversized kernel",
            c.patched(at.input_conv + 8, 1, 4),
            ResourceLimit,
            "LC0J input convolution kernel is 4; limit is 3".into(),
        ),
        (
            "weight count differs from the dimensions",
            c.patched(at.input_conv + 12, 112, 111),
            InvalidFormat,
            "input convolution weights contains 111 floats; expected 112".into(),
        ),
        (
            "negative weight count",
            c.patched(at.input_conv + 12, 112, -5),
            InvalidFormat,
            "invalid input convolution weights length: -5".into(),
        ),
        (
            "weight count above the model limit",
            c.patched(at.input_conv + 12, 112, tensor_limit as i32 + 1),
            ResourceLimit,
            format!(
                "LC0J input convolution weights length is {}; limit is {tensor_limit}",
                tensor_limit + 1
            ),
        ),
        (
            "non-finite weight",
            c.with_scalar(at.input_conv + 16, f32::NAN),
            InvalidFormat,
            "non-finite LC0J value in input convolution weights".into(),
        ),
        (
            "non-finite residual bias",
            c.with_scalar(at.first_conv + 24, f32::INFINITY),
            InvalidFormat,
            "non-finite LC0J value in residual block 0 first convolution bias".into(),
        ),
        (
            "first value dense weight count against its dimensions",
            c.patched(at.value_first + 4, 64, 65),
            InvalidFormat,
            "first value dense weights contains 64 floats; expected 65".into(),
        ),
        (
            "WDL dense weight count against its dimensions",
            c.patched(at.wdl_dense + 4, 1, 2),
            InvalidFormat,
            "WDL dense weights contains 3 floats; expected 6".into(),
        ),
    ]);
}

/// Used for verifying that residual-block shape and squeeze/excitation
/// violations are rejected with their own diagnostic.
#[test]
fn residual_block_violations_are_rejected_with_their_diagnostic() {
    use CnnErrorKind::{InvalidFormat, ResourceLimit};

    let c = Corrupter::new();
    let at = &c.at;
    let mut bad_presence = c.model.clone();
    assert_eq!(bad_presence[at.se], 1);
    bad_presence[at.se] = 2;
    // An SE section is: presence byte, hidden width, channels, then the first
    // and second projections' weight and bias tensors.
    assert_rejections(vec![
        (
            "first residual convolution shape",
            c.spliced(at.first_conv, at.second_conv, &conv_section(2, 1, 1)),
            InvalidFormat,
            "residual first convolution shape is 2x1, expected 1x1".into(),
        ),
        (
            "second residual convolution shape",
            c.spliced(at.second_conv, at.se, &conv_section(1, 2, 1)),
            InvalidFormat,
            "residual second convolution shape is 1x2, expected 1x1".into(),
        ),
        (
            "invalid SE presence byte",
            bad_presence,
            InvalidFormat,
            "residual block 0 has invalid SE presence byte 2".into(),
        ),
        (
            "zero SE hidden width",
            c.patched(at.se + 1, 1, 0),
            InvalidFormat,
            "invalid residual block 0 SE hidden: 0".into(),
        ),
        (
            "oversized SE hidden width",
            c.patched(at.se + 1, 1, 16_385),
            ResourceLimit,
            "LC0J residual block 0 SE hidden is 16385; limit is 16384".into(),
        ),
        (
            "SE channels against the trunk",
            c.patched(at.se + 5, 1, 2),
            InvalidFormat,
            "residual block 0 SE has 2 channels; expected 1".into(),
        ),
        (
            "SE tensor against its hidden width",
            c.patched(at.se + 1, 1, 2),
            InvalidFormat,
            "residual block 0 SE first weights contains 1 floats; expected 2".into(),
        ),
    ]);
}

/// Used for verifying that policy and value head shape violations, a
/// disagreeing policy map, and trailing bytes are rejected with their own
/// diagnostic.
#[test]
fn head_and_policy_map_violations_are_rejected_with_their_diagnostic() {
    use CnnErrorKind::InvalidFormat;

    let c = Corrupter::new();
    let at = &c.at;
    let raw = RAW_POLICY_SIZE as i32;
    let mut wdl_dense = Vec::new();
    push_dense(&mut wdl_dense, 3, 2, vec![0.0; 6], vec![1.0, 0.0, -1.0]);
    let mut trailing = c.model.clone();
    trailing.push(0);
    assert_rejections(vec![
        (
            "policy stem input against the trunk",
            c.spliced(at.policy_stem, at.policy_output, &conv_section(1, 2, 1)),
            InvalidFormat,
            "policy stem input is 2, expected 1".into(),
        ),
        (
            "policy output against the declared policy channels",
            c.patched(HEADER_POLICY_CHANNELS, 73, 72),
            InvalidFormat,
            "policy output shape is 73x1, expected 72x1".into(),
        ),
        (
            "value convolution against the declared value channels",
            c.patched(HEADER_VALUE_CHANNELS, 1, 2),
            InvalidFormat,
            "value convolution shape is 1x1, expected 2x1".into(),
        ),
        (
            "value convolution input against the trunk",
            c.spliced(at.value_conv, at.value_first, &conv_section(1, 2, 1)),
            InvalidFormat,
            "value convolution shape is 1x2, expected 1x1".into(),
        ),
        (
            "first value dense against the declared hidden width",
            c.patched(HEADER_VALUE_HIDDEN, 1, 2),
            InvalidFormat,
            "first value dense shape is 1x64, expected 2x64".into(),
        ),
        (
            "WDL dense input against the hidden width",
            c.spliced(at.wdl_dense, at.policy_map, &wdl_dense),
            InvalidFormat,
            "WDL dense shape is 3x2, expected 3x1".into(),
        ),
        (
            "policy map count against the header",
            c.patched(at.policy_map, raw, raw - 1),
            InvalidFormat,
            format!(
                "policy map payload has {} entries; header declares {raw}",
                raw - 1
            ),
        ),
        (
            "policy map entry above the plane count",
            c.patched(at.policy_map + 4 + 4 * 5, 5, 73 * 64),
            InvalidFormat,
            "policy map entry 5 is 4672; expected -1 or 0..4671".into(),
        ),
        (
            "policy map entry below the unmapped marker",
            c.patched(at.policy_map + 4 + 4 * 5, 5, -2),
            InvalidFormat,
            "policy map entry 5 is -2; expected -1 or 0..4671".into(),
        ),
        (
            "trailing bytes",
            trailing,
            InvalidFormat,
            "unexpected 1 trailing bytes in LC0J model".into(),
        ),
    ]);
}

/// Used for verifying that a truncation at any depth of the container is
/// reported as a truncated read and never as a partial model.
///
/// Every prefix through the header, all tensors and the first policy-map
/// entries is parsed, plus the last bytes of the full model.
#[test]
fn every_truncated_prefix_is_rejected_as_truncated() {
    let (model, at) = tiny_model_layout();
    let dense_prefixes = at.policy_map + 4 * 8;
    let tail_prefixes = model.len() - 8..model.len();
    for length in (0..dense_prefixes).chain(tail_prefixes) {
        let error = CnnModel::from_bytes(&model[..length]).expect_err("truncated model");
        assert_eq!(error.kind(), CnnErrorKind::InvalidFormat, "length {length}");
        assert!(
            error.message().starts_with("truncated LC0J while reading "),
            "length {length}: {}",
            error.message()
        );
    }
    assert!(CnnModel::from_bytes(&model).is_ok());
}

/// Used for verifying the two accepted variations the parser must keep: a
/// residual block without an SE unit, and an unmapped (`-1`) policy entry.
#[test]
fn blocks_without_se_and_unmapped_policy_entries_are_accepted() {
    let (model, at) = tiny_model_layout();
    let with_se = CnnModel::from_bytes(&model).unwrap().info();

    let mut without_se = model.clone();
    splice_section(&mut without_se, at.se, at.policy_stem, &[0]);
    let plain = CnnModel::from_bytes(&without_se).unwrap().info();
    assert_eq!(plain.residual_blocks, 1);
    // One hidden unit over one channel: 1 + 1 first, 2 + 2 second.
    assert_eq!(with_se.parameter_count - plain.parameter_count, 6);

    let mut unmapped = model;
    patch_i32(&mut unmapped, at.policy_map + 4 + 4 * 7, 7, -1);
    assert!(CnnModel::from_bytes(&unmapped).is_ok());
}

/// Used for verifying that the repository `LC0J` model loads with the
/// pinned 10x128 metadata when the file is available.
///
/// Reports a `fixture skipped:` line and returns when neither the
/// environment override nor the known model location provides the file.
#[test]
fn repository_lc0j_model_loads_when_available() {
    let Some(path) = repository_model_path() else {
        return;
    };
    let model = CnnModel::load(path).unwrap();
    assert_eq!(
        model.info(),
        CnnInfo {
            input_channels: 112,
            trunk_channels: 128,
            residual_blocks: 10,
            policy_channels: 80,
            value_channels: 32,
            policy_size: RAW_POLICY_SIZE,
            parameter_count: 3_713_203,
        }
    );
}

/// Used for verifying that the repository model predicts pinned start
/// position outputs, bit-exactly, when the file is available.
///
/// Checks finiteness and normalization of the whole prediction, then
/// compares WDL probabilities and two policy logits against pinned
/// decimal values and exact bit patterns.
#[test]
#[ignore = "large scalar CNN smoke; run explicitly in release mode"]
fn fixture_model_repository_lc0j_model_predicts_when_available() {
    let Some(path) = repository_model_path() else {
        return;
    };
    let mut model = CnnModel::load(path).unwrap();
    let prediction = model.predict(&Position::start());
    assert_eq!(prediction.policy.len(), RAW_POLICY_SIZE);
    assert!(prediction.policy.iter().all(|value| value.is_finite()));
    assert!(prediction.wdl.iter().all(|value| value.is_finite()));
    assert!((prediction.wdl.iter().sum::<f32>() - 1.0).abs() < 1.0e-5);
    assert!((-1.0..=1.0).contains(&prediction.value));
    for (actual, expected) in prediction
        .wdl
        .iter()
        .zip([0.348_570_5, 0.415_480_05, 0.235_949_4])
    {
        assert!((*actual - expected).abs() < 1.0e-5);
    }
    assert!((prediction.policy[76] - (-1.060_429_6)).abs() < 1.0e-5);
    assert!((prediction.policy[4_038] - (-0.670_491_7)).abs() < 1.0e-5);
    assert_eq!(
        prediction.wdl.map(f32::to_bits),
        [0x3e_b2_77_d5, 0x3e_d4_b9_cd, 0x3e_71_9c_b8]
    );
    assert_eq!(prediction.policy[76].to_bits(), 0xbf_87_bc_28);
    assert_eq!(prediction.policy[4_038].to_bits(), 0xbf_2b_a5_58);
}

/// Used for verifying that parallel predictions are bit-exact against the
/// single-threaded path on the repository model, when available.
///
/// Runs five representative FENs through one worker and the maximum team
/// and requires identical predictions.
#[test]
#[ignore = "large scalar CNN exact-parity suite; run explicitly in release mode"]
fn fixture_model_repository_lc0j_parallel_predictions_are_bit_exact_when_available() {
    let Some(path) = repository_model_path() else {
        return;
    };
    let mut model = CnnModel::load(path).unwrap();
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2P1PN2/PPQN1PPP/R1B1KB1R w KQ - 4 8",
        "2r2rk1/1bqnbppp/p2ppn2/1p6/3NP3/P1N1B3/1PQ1BPPP/2RR2K1 w - - 4 17",
        "8/2p5/3p2k1/1p1Pp3/1P2P3/2K5/8/8 w - - 37 40",
    ] {
        let position = Position::from_fen(fen).unwrap();
        model.set_inference_threads(1);
        let single_thread = model.predict(&position);
        model.set_inference_threads(MAX_INFERENCE_THREADS);
        let parallel = model.predict(&position);
        assert_eq!(parallel, single_thread, "parallel mismatch for {fen}");
    }
}

/// Used for locating the pinned repository model file, if present.
///
/// The `JANUS_CNN_MODEL` environment variable takes precedence; otherwise
/// the workspace `models` directory is probed for the known file name.
///
/// # Returns
///
/// The path of an existing model file, or `None` when unavailable, after
/// the calling test's `fixture skipped:` line has been written.
fn repository_model_path() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("JANUS_CNN_MODEL").map(std::path::PathBuf::from) {
        if path.is_file() {
            return Some(path);
        }
    }
    crate::test_fixtures::fixture_or_skip(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../models/leela_112planes-10blocksx128-policyhead80-valuehead32-policy4672-wdl3.bin",
        ),
        "set JANUS_CNN_MODEL to the 10x128 LC0J model or place it there",
    )
}

/// Used for building a minimal valid `LC0J` v1 model with one SE residual
/// block.
///
/// The 112x1 trunk, identity-style policy map, plane-indexed policy
/// biases, and descending WDL biases give deterministic head outputs for
/// the tiny-model tests.
///
/// # Returns
///
/// The complete little-endian byte sequence of the tiny model.
fn tiny_model_bytes() -> Vec<u8> {
    tiny_model_layout().0
}

/// Used for building the tiny model together with the byte offset at which
/// each of its sections starts.
///
/// # Returns
///
/// The complete little-endian byte sequence of the tiny model and the
/// [`TinyLayout`] locating every section in it.
fn tiny_model_layout() -> (Vec<u8>, TinyLayout) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    push_i32(&mut bytes, VERSION);
    for value in [112, 1, 1, 73, 1, 1, RAW_POLICY_SIZE as i32, 3] {
        push_i32(&mut bytes, value);
    }

    let input_conv = bytes.len();
    push_conv(&mut bytes, 1, 112, 1, vec![0.0; 112], vec![0.5]);
    let first_conv = bytes.len();
    push_conv(&mut bytes, 1, 1, 1, vec![0.0], vec![0.0]);
    let second_conv = bytes.len();
    push_conv(&mut bytes, 1, 1, 1, vec![0.0], vec![0.0]);
    let se = bytes.len();
    bytes.push(1);
    push_i32(&mut bytes, 1);
    push_i32(&mut bytes, 1);
    push_floats(&mut bytes, &[0.0]);
    push_floats(&mut bytes, &[0.0]);
    push_floats(&mut bytes, &[0.0, 0.0]);
    push_floats(&mut bytes, &[0.0, 0.0]);

    let policy_stem = bytes.len();
    push_conv(&mut bytes, 1, 1, 1, vec![0.0], vec![1.0]);
    let mut policy_bias = Vec::new();
    for plane in 0..73 {
        policy_bias.push(plane as f32);
    }
    let policy_output = bytes.len();
    push_conv(&mut bytes, 73, 1, 1, vec![0.0; 73], policy_bias);
    let value_conv = bytes.len();
    push_conv(&mut bytes, 1, 1, 1, vec![0.0], vec![1.0]);
    let value_first = bytes.len();
    push_dense(&mut bytes, 1, 64, vec![0.0; 64], vec![0.0]);
    let wdl_dense = bytes.len();
    push_dense(&mut bytes, 3, 1, vec![0.0; 3], vec![1.0, 0.0, -1.0]);
    let policy_map = bytes.len();
    push_i32(&mut bytes, RAW_POLICY_SIZE as i32);
    for index in 0..RAW_POLICY_SIZE {
        push_i32(&mut bytes, index as i32);
    }
    let layout = TinyLayout {
        input_conv,
        first_conv,
        second_conv,
        se,
        policy_stem,
        policy_output,
        value_conv,
        value_first,
        wdl_dense,
        policy_map,
    };
    (bytes, layout)
}

/// Used for locating each section of the tiny model's serialized layout.
///
/// Every field is the byte offset of a section's first byte; a convolution or
/// dense section starts with its dimensions, so a test reaches a dimension
/// field by adding a small constant to the section start.
struct TinyLayout {
    /// Used for locating the input convolution.
    input_conv: usize,
    /// Used for locating the first convolution of the residual block.
    first_conv: usize,
    /// Used for locating the second convolution of the residual block.
    second_conv: usize,
    /// Used for locating the SE presence byte of the residual block.
    se: usize,
    /// Used for locating the policy stem convolution.
    policy_stem: usize,
    /// Used for locating the policy output convolution.
    policy_output: usize,
    /// Used for locating the value convolution.
    value_conv: usize,
    /// Used for locating the first value dense layer.
    value_first: usize,
    /// Used for locating the WDL dense layer.
    wdl_dense: usize,
    /// Used for locating the policy-map entry count.
    policy_map: usize,
}

/// Used for appending one serialized convolution layer to a test model.
///
/// # Arguments
///
/// * `bytes` - destination byte sequence
/// * `output` - declared output channel count
/// * `input` - declared input channel count
/// * `kernel` - declared square kernel width
/// * `weights` - weight tensor written with a length prefix
/// * `bias` - bias tensor written with a length prefix
fn push_conv(
    bytes: &mut Vec<u8>,
    output: i32,
    input: i32,
    kernel: i32,
    weights: Vec<f32>,
    bias: Vec<f32>,
) {
    push_i32(bytes, output);
    push_i32(bytes, input);
    push_i32(bytes, kernel);
    push_floats(bytes, &weights);
    push_floats(bytes, &bias);
}

/// Used for appending one serialized dense layer to a test model.
///
/// # Arguments
///
/// * `bytes` - destination byte sequence
/// * `output` - declared output dimension
/// * `input` - declared input dimension
/// * `weights` - weight tensor written with a length prefix
/// * `bias` - bias tensor written with a length prefix
fn push_dense(bytes: &mut Vec<u8>, output: i32, input: i32, weights: Vec<f32>, bias: Vec<f32>) {
    push_i32(bytes, output);
    push_i32(bytes, input);
    push_floats(bytes, &weights);
    push_floats(bytes, &bias);
}

/// Used for appending one length-prefixed little-endian float tensor.
///
/// # Arguments
///
/// * `bytes` - destination byte sequence
/// * `values` - scalars written after their count
fn push_floats(bytes: &mut Vec<u8>, values: &[f32]) {
    push_i32(bytes, values.len() as i32);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

/// Used for appending one little-endian signed 32-bit value.
///
/// # Arguments
///
/// * `bytes` - destination byte sequence
/// * `value` - integer serialized in little-endian order
fn push_i32(bytes: &mut Vec<u8>, value: i32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Used for proving no truncation, trailing byte, flipped byte or overwritten
/// header word of the tiny model makes the `LC0J` parser panic, exhaust memory
/// or accept a file that stops short or runs long.
#[test]
fn corrupted_tiny_models_are_refused_without_panicking() {
    let seed = tiny_model_bytes();
    let report = sweep("LC0J", &seed, true, Shape::FULL, |bytes| {
        CnnModel::from_bytes(bytes).is_ok()
    });
    assert!(report.cases > 1_000, "the sweep shrank: {report:?}");
}

/// Used for proving no truncation, trailing byte, flipped byte or overwritten
/// header word of the repository's 10x128 `LC0J` model makes the parser panic,
/// exhaust memory or accept a file that stops short or runs long.
#[test]
#[ignore = "parses the 14 MiB repository CNN hundreds of times; run in release mode"]
fn fixture_slow_corrupted_repository_lc0j_model_is_refused_when_available() {
    let Some(path) = repository_model_path() else {
        return;
    };
    let seed = std::fs::read(path).unwrap();
    let report = sweep("LC0J", &seed, true, Shape::LARGE, |bytes| {
        CnnModel::from_bytes(bytes).is_ok()
    });
    assert!(report.cases > 100, "the sweep shrank: {report:?}");
}

/// Checks all board edges, channel and tap rounding order, and untouched tail.
#[test]
fn padded_convolution_matches_per_square_reference() {
    let (mut bytes, at) = tiny_model_layout();
    splice_section(
        &mut bytes,
        at.input_conv,
        at.first_conv,
        &conv_section(1, 112, 3),
    );
    let mut model = CnnModel::from_bytes(&bytes).unwrap();
    let layer = &mut model.weights.input;
    layer.input_channels = 5;
    layer.output_channels = 11;
    layer.weights = (0..11 * 5 * 9)
        .map(|index| (index % 23 - 11) as f32 * 0.037)
        .collect();
    let input: Vec<_> = (0..5 * 64)
        .map(|index| (index % 17 - 8) as f32 * -0.079)
        .collect();
    let mut expected = vec![f32::NEG_INFINITY.to_bits(); 11 * 64 + 1];
    for (index, result) in expected.iter_mut().take(11 * 64).enumerate() {
        let channel = index / 64;
        let row = (index / 8 % 8) as i32;
        let file = (index % 8) as i32;
        let mut sum = 0.0_f32;
        for input_channel in 0..5 {
            for rank_offset in -1..=1 {
                for file_offset in -1..=1 {
                    let source_row = row + rank_offset;
                    let source_file = file + file_offset;
                    if (0..8).contains(&source_row) && (0..8).contains(&source_file) {
                        let square = usize::try_from(source_row * 8 + source_file).unwrap();
                        let tap = usize::try_from((rank_offset + 1) * 3 + file_offset + 1).unwrap();
                        sum += input[input_channel * 64 + square]
                            * layer.weights[(channel * 5 + input_channel) * 9 + tap];
                    }
                }
            }
        }
        *result = sum.to_bits();
    }
    for threads in [1, 2, 4, MAX_INFERENCE_THREADS] {
        let mut output = vec![f32::NEG_INFINITY; expected.len()];
        layer.forward_no_bias(&input, &mut output, threads);
        assert!(
            output
                .into_iter()
                .map(f32::to_bits)
                .eq(expected.iter().copied()),
            "{threads} threads"
        );
    }
}
