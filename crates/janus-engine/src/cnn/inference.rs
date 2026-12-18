//! The position-to-prediction pipeline of the `LC0J` network: input encoding,
//! the trunk and head passes over validated [`Weights`], the element-wise
//! kernels those passes share, and the conversion of raw head outputs into the
//! numbers callers consume.
//!
//! Encoding hands the position to the shared BT4 `Classical112` encoder, so the
//! 112 planes are the same ones that format produces; [`raw_policy_index`] is
//! the matching move numbering (73 planes per origin square, from the side to
//! move's perspective). [`run_trunk`], [`run_policy_head`] and
//! [`run_value_head`] sequence the layers of [`super::layers`] over a
//! [`Workspace`] in serialization order, with the bias, residual and
//! squeeze/excitation steps as the small kernels below them. [`map_policy`],
//! [`softmax_three`] and [`wdl_to_centipawns`] turn head outputs into policy
//! logits, win/draw/loss probabilities and a centipawn score.
//!
//! Invariants: every kernel walks fixed 64-square planes in a fixed order, so
//! results are bit-reproducible whatever the worker team, and a non-finite head
//! output never reaches the caller (a bad softmax falls back to the uniform
//! distribution, a bad policy plane value to zero). Nothing here returns an
//! error: shapes were fixed by the parser and [`Workspace::try_new`], and a
//! violated encoder precondition is a programming error that panics.
//!
//! [`CnnModel`](super::CnnModel) is the only caller of the passes. Only
//! [`encode_position`] and [`raw_policy_index`] are public API; the parent
//! re-exports them.

use super::layers::{SeUnit, Weights, Workspace};
use super::{BOARD_SQUARES, INPUT_CHANNELS, WDL_OUTPUTS};
use crate::bt4_encoding;
use janus_core::{Color, Move, PieceKind, Position};

/// Used for ordering LC0 knight-policy deltas from the side-to-move
/// perspective.
///
/// Each `(file delta, rank delta)` pair occupies one of the eight knight
/// policy planes 56..64, in this exact index order.
const KNIGHT_DELTAS: [(i32, i32); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

/// Used for encoding a position as classical LC0 `[112][64]` channel-major
/// planes.
///
/// Janus, like the Java core, numbers board bits from `A8 = 0`; the model
/// planes number them from `a1 = 0`. With black to move ranks are mirrored and
/// colors swapped. This single-position entry point fills older slots with
/// the double-push predecessor when the position records it, or repeats the
/// current placement otherwise. MCTS uses its bounded real-position transcript.
/// Repetition planes remain zero because LC0 repetition flags are unavailable.
/// The planes are exactly the BT4 `Classical112` encoding, shared through
/// [`crate::bt4_encoding`].
///
/// # Arguments
///
/// * `position` - position encoded from the side-to-move perspective
///
/// # Returns
///
/// A freshly allocated vector of `112 * 64` plane values.
#[must_use]
pub fn encode_position(position: &Position) -> Vec<f32> {
    let mut encoded = vec![0.0; INPUT_CHANNELS * BOARD_SQUARES];
    encode_position_into(position, &mut encoded);
    encoded
}

/// Used for writing the classical encoder into an existing exact-size
/// workspace slice.
///
/// Delegates to [`encode_history_into`] with a single-position window.
///
/// # Arguments
///
/// * `position` - position encoded from the side-to-move perspective
/// * `encoded` - destination slice of exactly `112 * 64` values
pub(super) fn encode_position_into(position: &Position, encoded: &mut [f32]) {
    encode_history_into(std::slice::from_ref(position), encoded);
}

/// Used for writing newest-first placement planes from an oldest-to-newest
/// position window.
///
/// Forwards to the shared BT4 `Classical112` encoder. Missing older slots
/// repeat the double-push predecessor if the oldest position records one,
/// and the oldest supplied placement otherwise. Every placement uses the
/// newest position's side-to-move perspective, and auxiliary planes describe
/// that newest position. LC0 repetition flags are unavailable and stay zero.
///
/// # Arguments
///
/// * `history_oldest_to_newest` - non-empty position window, oldest first
/// * `encoded` - destination slice of exactly `112 * 64` values
///
/// # Panics
///
/// Panics only if the history window is empty or `encoded` has the wrong
/// length, which every caller rules out: the workspace is sized from the
/// parsed 112-channel input.
pub(super) fn encode_history_into(history_oldest_to_newest: &[Position], encoded: &mut [f32]) {
    // Invariant: CNN history is non-empty and the workspace holds exactly 112 * 64 values.
    #[allow(clippy::expect_used)]
    bt4_encoding::encode_fen_history_into(history_oldest_to_newest, encoded)
        .expect("CNN history is non-empty and the workspace holds exactly 112 * 64 values");
}

/// Used for computing the classical 73-plane index for a move, from the
/// side-to-move perspective, or `None` when that move has no representation.
///
/// Ranks are flipped for black so both sides share one orientation. Castles
/// use the participating rook as their destination in both variants.
/// Underpromotions to knight, bishop, or rook occupy planes 64..73; queen
/// promotions fall through to the ordinary slide encoding. Knight jumps use
/// planes 56..64 in `KNIGHT_DELTAS` order, and the remaining queen-style
/// moves use planes 0..56 keyed by direction and distance one through seven.
///
/// # Arguments
///
/// * `position` - position providing the side to move
/// * `mv` - move whose classical index is requested
///
/// # Returns
///
/// The raw policy index in `0..4_672`, or `None` for unrepresentable moves.
#[must_use]
pub fn raw_policy_index(position: &Position, mv: Move) -> Option<usize> {
    let from = mv.from();
    let to = bt4_encoding::policy_destination(position, mv);
    let from_file = i32::from(from.file());
    let to_file = i32::from(to.file());
    let mut from_rank = i32::from(from.rank()) - 1;
    let mut to_rank = i32::from(to.rank()) - 1;
    if position.side_to_move() == Color::Black {
        from_rank = 7 - from_rank;
        to_rank = 7 - to_rank;
    }
    let file_delta = to_file - from_file;
    let rank_delta = to_rank - from_rank;
    let from_square = usize::try_from(from_rank * 8 + from_file).ok()?;

    if let Some(promotion) = mv.promotion() {
        if promotion != PieceKind::Queen {
            let piece_index = match promotion {
                PieceKind::Knight => 0,
                PieceKind::Bishop => 1,
                PieceKind::Rook => 2,
                _ => return None,
            };
            let direction_index = match (file_delta, rank_delta) {
                (0, 1) => 0,
                (-1, 1) => 1,
                (1, 1) => 2,
                _ => return None,
            };
            let plane = 64 + piece_index * 3 + direction_index;
            return Some(plane * BOARD_SQUARES + from_square);
        }
    }

    if let Some(knight) = KNIGHT_DELTAS
        .iter()
        .position(|delta| *delta == (file_delta, rank_delta))
    {
        return Some((56 + knight) * BOARD_SQUARES + from_square);
    }

    let (direction, distance) = if file_delta == 0 && rank_delta != 0 {
        (usize::from(rank_delta < 0), rank_delta.abs())
    } else if rank_delta == 0 && file_delta != 0 {
        (2 + usize::from(file_delta < 0), file_delta.abs())
    } else if file_delta != 0 && file_delta.abs() == rank_delta.abs() {
        let direction = match (file_delta > 0, rank_delta > 0) {
            (true, true) => 4,
            (false, true) => 5,
            (true, false) => 6,
            (false, false) => 7,
        };
        (direction, file_delta.abs())
    } else {
        return None;
    };
    if !(1..=7).contains(&distance) {
        return None;
    }
    let plane = direction * 7 + usize::try_from(distance - 1).ok()?;
    Some(plane * BOARD_SQUARES + from_square)
}

/// Used for executing the input projection and every residual block in
/// serialization order.
///
/// Each block applies its first convolution with bias and `ReLU`, its second
/// convolution, then either the squeeze/excitation combination or the plain
/// residual addition in place, before the current and next trunk buffers swap.
/// Pooling reads the complete second-convolution output before activation
/// overwrites it; the current trunk remains borrowed as the residual.
///
/// # Arguments
///
/// * `weights` - validated network parameters
/// * `workspace` - reusable buffers holding the encoded input and trunk
///   activations
/// * `inference_threads` - bounded worker-team size for each convolution
pub(super) fn run_trunk(weights: &Weights, workspace: &mut Workspace, inference_threads: usize) {
    weights.input.forward_no_bias(
        &workspace.encoded,
        &mut workspace.current,
        inference_threads,
    );
    add_bias_relu(&mut workspace.current, &weights.input.bias);
    for block in &weights.blocks {
        block.first.forward_no_bias(
            &workspace.current,
            &mut workspace.temporary,
            inference_threads,
        );
        add_bias_relu(&mut workspace.temporary, &block.first.bias);
        block
            .second
            .forward_no_bias(&workspace.temporary, &mut workspace.next, inference_threads);
        if let Some(se) = &block.se {
            apply_se(
                se,
                &block.second.bias,
                &workspace.current,
                &mut workspace.next,
                &mut workspace.se_pooled,
                &mut workspace.se_hidden,
                &mut workspace.se_gates,
            );
        } else {
            add_residual_relu(&mut workspace.next, &block.second.bias, &workspace.current);
        }
        std::mem::swap(&mut workspace.current, &mut workspace.next);
    }
}

/// Used for executing the two-convolution policy head into `policy_planes`.
///
/// The policy stem applies bias and `ReLU`; the policy output applies bias
/// without an activation so the planes remain raw logits for the map.
///
/// # Arguments
///
/// * `weights` - validated network parameters
/// * `workspace` - reusable buffers holding the trunk output and policy
///   planes
/// * `inference_threads` - bounded worker-team size for each convolution
pub(super) fn run_policy_head(
    weights: &Weights,
    workspace: &mut Workspace,
    inference_threads: usize,
) {
    weights.policy_stem.forward_no_bias(
        &workspace.current,
        &mut workspace.policy_hidden,
        inference_threads,
    );
    add_bias_relu(&mut workspace.policy_hidden, &weights.policy_stem.bias);
    weights.policy_output.forward_no_bias(
        &workspace.policy_hidden,
        &mut workspace.policy_planes,
        inference_threads,
    );
    add_bias(&mut workspace.policy_planes, &weights.policy_output.bias);
}

/// Used for executing the value head and returning normalized win/draw/loss
/// probabilities.
///
/// The value convolution output is flattened into the first dense layer with
/// `ReLU`, projected onto three logits, and normalized by a stable softmax.
///
/// # Arguments
///
/// * `weights` - validated network parameters
/// * `workspace` - reusable buffers holding the trunk output and value
///   activations
/// * `inference_threads` - bounded worker-team size for the value convolution
///
/// # Returns
///
/// Probabilities ordered win, draw, loss that sum to one.
pub(super) fn run_value_head(
    weights: &Weights,
    workspace: &mut Workspace,
    inference_threads: usize,
) -> [f32; WDL_OUTPUTS] {
    weights.value_conv.forward_no_bias(
        &workspace.current,
        &mut workspace.value_input,
        inference_threads,
    );
    add_bias_relu(&mut workspace.value_input, &weights.value_conv.bias);
    weights
        .value_first
        .forward(&workspace.value_input, &mut workspace.value_hidden, true);
    weights
        .value_output
        .forward(&workspace.value_hidden, &mut workspace.value_logits, false);
    softmax_three(workspace.value_logits)
}

/// Used for adding each channel's bias and applying `ReLU` to its 64-square plane in place.
///
/// The parser admits exactly one bias per channel; the workspace supplies
/// exactly `bias.len() * BOARD_SQUARES` values. Channels and squares retain
/// ascending order. Nonpositive sums and NaN become positive zero.
fn add_bias_relu(values: &mut [f32], bias: &[f32]) {
    debug_assert_eq!(values.len(), bias.len() * BOARD_SQUARES);
    for (channel, &channel_bias) in bias.iter().enumerate() {
        let base = channel * BOARD_SQUARES;
        for value in &mut values[base..base + BOARD_SQUARES] {
            let sum = *value + channel_bias;
            *value = if sum > 0.0 { sum } else { 0.0 };
        }
    }
}

/// Used for adding each channel's bias to its 64-square plane in place without activation.
///
/// The parser admits exactly one bias per channel; the workspace supplies
/// exactly `bias.len() * BOARD_SQUARES` values. Channels and squares retain
/// ascending order, including any non-finite results for later policy mapping.
fn add_bias(values: &mut [f32], bias: &[f32]) {
    debug_assert_eq!(values.len(), bias.len() * BOARD_SQUARES);
    for (channel, &channel_bias) in bias.iter().enumerate() {
        let base = channel * BOARD_SQUARES;
        for value in &mut values[base..base + BOARD_SQUARES] {
            *value += channel_bias;
        }
    }
}

/// Used for activating the second-convolution buffer in place with bias and residual.
///
/// All planes have exactly `bias.len() * BOARD_SQUARES` values. Each cell is
/// read before being overwritten, with the original convolution-plus-bias,
/// then residual addition order. Nonpositive sums and NaN become positive zero.
///
/// # Arguments
///
/// * `conv` - biasless second-convolution output, replaced by activated planes
/// * `bias` - one additive value per channel
/// * `residual` - block input added back per square
fn add_residual_relu(conv: &mut [f32], bias: &[f32], residual: &[f32]) {
    debug_assert_eq!(conv.len(), bias.len() * BOARD_SQUARES);
    debug_assert_eq!(residual.len(), conv.len());
    for (channel, &channel_bias) in bias.iter().enumerate() {
        let base = channel * BOARD_SQUARES;
        for square in 0..BOARD_SQUARES {
            let value = conv[base + square] + channel_bias + residual[base + square];
            conv[base + square] = if value > 0.0 { value } else { 0.0 };
        }
    }
}

/// Used for applying LC0's squeeze/excitation gamma/beta residual formula and
/// the final `ReLU`.
///
/// Channel means of the biased convolution output are squeezed through two
/// dense projections; the first `channels` gate outputs pass through a
/// sigmoid as the multiplicative gamma and the remaining outputs become the
/// additive beta. Each square then computes
/// `relu(gamma * (conv + bias) + residual + beta)`.
/// Pooling completes before any convolution cell is overwritten; activation
/// then reads and writes each cell once, retaining the original arithmetic
/// order. Nonpositive sums and NaN become positive zero.
///
/// # Arguments
///
/// * `se` - squeeze/excitation parameters for the block
/// * `conv_bias` - second-convolution bias, one value per channel
/// * `residual` - block input added back per square
/// * `conv` - biasless second-convolution output, replaced by activated planes
/// * `pooled` - scratch for spatially pooled channel means
/// * `hidden` - scratch for the squeezed hidden representation
/// * `gates` - scratch for the concatenated gamma and beta outputs
pub(super) fn apply_se(
    se: &SeUnit,
    conv_bias: &[f32],
    residual: &[f32],
    conv: &mut [f32],
    pooled: &mut [f32],
    hidden: &mut [f32],
    gates: &mut [f32],
) {
    let channels = se.first.input_dimension;
    debug_assert_eq!(conv.len(), channels * BOARD_SQUARES);
    debug_assert_eq!(residual.len(), conv.len());
    debug_assert_eq!(conv_bias.len(), channels);
    for channel in 0..channels {
        let base = channel * BOARD_SQUARES;
        let mut sum = 0.0_f32;
        for value in &conv[base..base + BOARD_SQUARES] {
            sum += *value;
        }
        pooled[channel] = sum * (1.0 / 64.0) + conv_bias[channel];
    }
    se.first.forward(&pooled[..channels], hidden, true);
    se.second
        .forward(&hidden[..se.first.output_dimension], gates, false);
    for channel in 0..channels {
        let gamma = sigmoid(gates[channel]);
        let beta = gates[channel + channels];
        let base = channel * BOARD_SQUARES;
        for square in 0..BOARD_SQUARES {
            let activated =
                gamma * (conv[base + square] + conv_bias[channel]) + residual[base + square] + beta;
            conv[base + square] = if activated > 0.0 { activated } else { 0.0 };
        }
    }
}

/// Used for computing the logistic gate used by squeeze/excitation.
///
/// # Arguments
///
/// * `value` - raw gate logit
///
/// # Returns
///
/// `1 / (1 + e^-value)` between zero and one; large-magnitude inputs
/// saturate to exactly zero or one in `f32` arithmetic.
fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// Used for computing a stable three-way softmax, falling back to uniform on
/// bad arithmetic.
///
/// Any non-finite logit yields the uniform one-third distribution. Otherwise
/// subtracting the finite maximum gives exponentials in `[0, 1]`, including at
/// least one exact one, so their sum is finite and positive. Negative overflow
/// in a shifted logit safely exponentiates to zero.
///
/// # Arguments
///
/// * `logits` - raw win/draw/loss logits
///
/// # Returns
///
/// Probabilities that sum to one, or the uniform fallback.
fn softmax_three(logits: [f32; WDL_OUTPUTS]) -> [f32; WDL_OUTPUTS] {
    if logits.iter().any(|value| !value.is_finite()) {
        return [1.0 / 3.0; WDL_OUTPUTS];
    }
    let maximum = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let mut result = [0.0_f32; WDL_OUTPUTS];
    let mut sum = 0.0_f32;
    for index in 0..WDL_OUTPUTS {
        let value = (logits[index] - maximum).exp();
        result[index] = value;
        sum += value;
    }
    for value in &mut result {
        *value /= sum;
    }
    result
}

/// Used for expanding model policy planes into the fixed 4,672-entry raw
/// move space.
///
/// Entries the map marks with `-1` stay zero, and non-finite plane values are
/// replaced with zero rather than propagated.
///
/// # Arguments
///
/// * `planes` - raw policy-head output planes
/// * `policy_map` - validated raw-index to plane-offset map
///
/// # Returns
///
/// A vector with one logit per raw policy index.
///
pub(super) fn map_policy(planes: &[f32], policy_map: &[i32]) -> Vec<f32> {
    let mut policy = vec![0.0; policy_map.len()];
    for (output, &mapped) in policy.iter_mut().zip(policy_map) {
        if let Ok(mapped) = usize::try_from(mapped) {
            let value = planes[mapped];
            *output = if value.is_finite() { value } else { 0.0 };
        }
    }
    policy
}

/// Used for converting WDL probabilities to Elo-logit centipawns with bounded
/// endpoints.
///
/// The expected score `(win + draw / 2) / sum` is clamped away from zero and
/// one before the 400-per-decade logistic conversion, so the result stays
/// finite; a degenerate distribution maps to zero.
///
/// # Arguments
///
/// * `wdl` - win/draw/loss probabilities, negatives treated as zero
///
/// # Returns
///
/// The rounded centipawn score from the side-to-move perspective.
// The expected score is clamped to [1e-6, 1 - 1e-6], so the logit stays within about
// +-2400 centipawns and the rounded value fits in i32.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn wdl_to_centipawns(wdl: [f32; WDL_OUTPUTS]) -> i32 {
    let win = f64::from(wdl[0].max(0.0));
    let draw = f64::from(wdl[1].max(0.0));
    let loss = f64::from(wdl[2].max(0.0));
    let sum = win + draw + loss;
    if !sum.is_finite() || sum <= 0.0 {
        return 0;
    }
    let expected = ((win + draw * 0.5) / sum).clamp(1.0e-6, 1.0 - 1.0e-6);
    (400.0 * (expected / (1.0 - expected)).log10()).round() as i32
}
