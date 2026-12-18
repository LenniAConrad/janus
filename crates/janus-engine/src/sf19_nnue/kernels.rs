//! Fixed-point row kernels and dense-layer propagation for the `sf_19`
//! transformer.
//!
//! Owns the integer arithmetic that turns the active rows named by the index
//! programs into an evaluation: the add and subtract row kernels over the
//! 1,024-lane accumulators and eight-lane PSQT rows, the pairwise-clipped
//! collapse of an accumulator into the shared transformed vector, and the
//! per-bucket dense stack of `ClippedReLU`/`SqrClippedReLU` stages (spec
//! section 7). Transform rows accumulate in `i32`; PSQT rows widen their signed
//! `i32` coefficients into `i64` sums. Neither saturates, so row order cannot
//! discard cancellation and subtraction exactly inverts addition. Even all
//! architecture rows' PSQT terms and their perspective difference fit in `i64`.
//! Dense affine sums, skip differences and output scaling also stay in `i64`:
//! admitted `i32` biases plus at most 1,024 signed-byte products of inputs
//! in `0..=127` have magnitude below 2,165,000,000, so even their activation
//! squares fit. The final scaled result stays wide until the caller divides
//! by the output scale. The level shifts are the
//! specification's constants and are private to this module.
//!
//! The full-rebuild transform in the parent module and the evaluator's
//! incremental slots are the only callers; neither owns any of this
//! arithmetic, so a change to a clamp or shift is a change here alone.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::{
    Sf19LayerStack, BUCKET_COUNT, FC0_OUTPUTS, FC0_PADDED_INPUT_DIMENSIONS, FC1_INPUT_DIMENSIONS,
    FC1_OUTPUTS, FC1_PADDED_INPUT_DIMENSIONS, FC2_PADDED_INPUT_DIMENSIONS, L2, L3,
    TRANSFORMED_DIMENSIONS,
};
use crate::upstream_nnue::{OUTPUT_SCALE, WEIGHT_SCALE_BITS};

#[cfg(test)]
mod tests;

/// Used for naming the fixed-point unit constant that only the final
/// output-scaling denominator uses (spec section 2: `HiddenOneVal = 128`, new
/// in `sf_19`).
const HIDDEN_ONE_VAL: i32 = 128;

/// Used for setting the `ac_0`/`ac_sqr_0` shift, one more than [`WEIGHT_SCALE_BITS`]
/// (spec section 7: `ClippedReLU<32, WeightScaleBits + 1 = 7>`; trap 2 in the
/// specification's verification section).
const LEVEL0_CLIP_SHIFT: u32 = WEIGHT_SCALE_BITS + 1;

/// Used for setting the `ac_sqr_0` squared-activation shift,
/// `2 * LEVEL0_CLIP_SHIFT + 7 = 21` (spec section 7).
const LEVEL0_SQUARED_SHIFT: u32 = 2 * LEVEL0_CLIP_SHIFT + 7;

/// Used for setting the `ac_1`/`ac_sqr_1` shift, exactly [`WEIGHT_SCALE_BITS`]
/// (spec section 7: `ClippedReLU<32, WeightScaleBits = 6>`).
const LEVEL1_CLIP_SHIFT: u32 = WEIGHT_SCALE_BITS;

/// Used for setting the `ac_sqr_1` squared-activation shift,
/// `2 * LEVEL1_CLIP_SHIFT + 7 = 19` (spec section 7).
const LEVEL1_SQUARED_SHIFT: u32 = 2 * LEVEL1_CLIP_SHIFT + 7;

/// Used for sizing one perspective's share of the shared transformed feature
/// vector, half of [`TRANSFORMED_DIMENSIONS`] (spec's "what carries over"
/// notes; see [`clipped_product`] for the activation that produces it).
pub(super) const HALF_TRANSFORMED_DIMENSIONS: usize = TRANSFORMED_DIMENSIONS / 2;

/// Used for adding one signed-byte-encoded transform-weight row
/// (`FullThreats` or `PP_3Wide`, both stored as raw `u8` reinterpreted as
/// `i8`) into a 1,024-lane accumulator.
///
/// # Arguments
///
/// * `lanes` - destination accumulator
/// * `weights` - row-major `[rows][1024]` weight table
/// * `row` - active row index
pub(super) fn add_i8_row(lanes: &mut [i32; TRANSFORMED_DIMENSIONS], weights: &[u8], row: usize) {
    let base = row * TRANSFORMED_DIMENSIONS;
    for (lane, &weight) in lanes
        .iter_mut()
        .zip(&weights[base..base + TRANSFORMED_DIMENSIONS])
    {
        *lane += i32::from(weight as i8);
    }
}

/// Used for adding one signed-16 `HalfKAv2_hm` transform-weight row into a
/// 1,024-lane accumulator.
///
/// # Arguments
///
/// * `lanes` - destination accumulator
/// * `weights` - row-major `[22528][1024]` weight table
/// * `row` - active row index
pub(super) fn add_i16_row(lanes: &mut [i32; TRANSFORMED_DIMENSIONS], weights: &[i16], row: usize) {
    let base = row * TRANSFORMED_DIMENSIONS;
    for (lane, &weight) in lanes
        .iter_mut()
        .zip(&weights[base..base + TRANSFORMED_DIMENSIONS])
    {
        *lane += i32::from(weight);
    }
}

/// Used for adding one row's eight material-bucket PSQT terms into a
/// perspective's PSQT lanes.
///
/// # Arguments
///
/// * `psqt` - wide destination lanes; retain exact sums until output scaling
/// * `weights` - row-major `[rows][8]` PSQT table
/// * `row` - active row index
pub(super) fn add_psqt_row(psqt: &mut [i64; BUCKET_COUNT], weights: &[i32], row: usize) {
    let base = row * BUCKET_COUNT;
    for (lane, &weight) in psqt.iter_mut().zip(&weights[base..base + BUCKET_COUNT]) {
        *lane += i64::from(weight);
    }
}

/// Used for subtracting one `i16` weight row from an accumulator.
///
/// The exact inverse of [`add_i16_row`], so applying both to one row
/// leaves every lane as it was.
///
/// # Arguments
///
/// * `lanes` - destination accumulator
/// * `weights` - row-major `i16` weight table
/// * `row` - row index to subtract
pub(super) fn sub_i16_row(lanes: &mut [i32; TRANSFORMED_DIMENSIONS], weights: &[i16], row: usize) {
    let base = row * TRANSFORMED_DIMENSIONS;
    for (lane, &weight) in lanes
        .iter_mut()
        .zip(&weights[base..base + TRANSFORMED_DIMENSIONS])
    {
        *lane -= i32::from(weight);
    }
}

/// Used for subtracting one row's PSQT lanes from an accumulator.
///
/// # Arguments
///
/// * `psqt` - wide destination lanes; subtraction exactly reverses addition
/// * `weights` - row-major PSQT weight table
/// * `row` - row index to subtract
pub(super) fn sub_psqt_row(psqt: &mut [i64; BUCKET_COUNT], weights: &[i32], row: usize) {
    let base = row * BUCKET_COUNT;
    for (lane, &weight) in psqt.iter_mut().zip(&weights[base..base + BUCKET_COUNT]) {
        *lane -= i64::from(weight);
    }
}

/// Used for the feature-transformer's pairwise-clipped activation between
/// corresponding lanes of the two 512-lane halves of one perspective's
/// 1,024-lane accumulator.
///
/// The specification does not restate this formula (it is not mentioned
/// as changed anywhere in section 2's "what changed from `sf_18`" table,
/// and section 2 does name `FtMaxVal = 255` as a `sf_19`-introduced label
/// for a clamp bound that was already numerically present, unnamed, in
/// `CURRENT/BIG`). This implementation reconstructs the formula from the
/// sibling `upstream_nnue` module's own scalar `clipped_product`
/// (`janus-simd`) rather than from the specification text;
/// see this task's report for that inference.
///
/// # Arguments
///
/// * `low` - accumulator lane from the first 512-lane half
/// * `high` - accumulator lane from the second 512-lane half
///
/// # Returns
///
/// `(clamp(low, 0, 255) * clamp(high, 0, 255)) / 512`, always in
/// `0..=127`.
fn clipped_product(low: i32, high: i32) -> i32 {
    let left = low.clamp(0, 255);
    let right = high.clamp(0, 255);
    (left * right) >> 9
}

/// Used for collapsing one perspective's 1,024-lane accumulator into its
/// 512-lane share of the shared transformed feature vector fed to `fc_0`.
///
/// # Arguments
///
/// * `lanes` - one perspective's full accumulator
/// * `output` - the shared 1,024-lane transformed feature vector
/// * `offset` - `0` for the side to move, [`HALF_TRANSFORMED_DIMENSIONS`]
///   for the opponent
pub(super) fn write_transformed_half(
    lanes: &[i32; TRANSFORMED_DIMENSIONS],
    output: &mut [i32; TRANSFORMED_DIMENSIONS],
    offset: usize,
) {
    for index in 0..HALF_TRANSFORMED_DIMENSIONS {
        output[offset + index] =
            clipped_product(lanes[index], lanes[HALF_TRANSFORMED_DIMENSIONS + index]);
    }
}

/// Used for Stockfish's fixed-point `ClippedReLU` (spec section 7): shift
/// down by the activation level's weight-scale shift and clamp to
/// `0..=127`.
///
/// # Arguments
///
/// * `value` - raw affine activation
/// * `shift` - [`LEVEL0_CLIP_SHIFT`] for `ac_0`, [`LEVEL1_CLIP_SHIFT`] for
///   `ac_1` (trap 2 in the specification's verification section: the two
///   levels shift by different amounts)
///
/// # Returns
///
/// The clipped activation.
fn clipped(value: i64, shift: u32) -> i32 {
    (value >> shift).clamp(0, 127) as i32
}

/// Used for Stockfish's fixed-point `SqrClippedReLU` (spec section 7):
/// square in 64-bit arithmetic, shift down by the activation level's
/// combined shift, and cap at 127.
///
/// # Arguments
///
/// * `value` - raw affine activation
/// * `shift` - [`LEVEL0_SQUARED_SHIFT`] for `ac_sqr_0`,
///   [`LEVEL1_SQUARED_SHIFT`] for `ac_sqr_1`
///
/// # Returns
///
/// The squared, clipped activation, always in `0..=127`.
fn squared_clipped(value: i64, shift: u32) -> i32 {
    let squared = value * value;
    (squared >> shift).min(127) as i32
}

/// Used for running one material-bucket stack's dense layers over the
/// shared 1,024-lane transformed feature vector (spec section 7).
///
/// Implements every trap the specification's verification section calls
/// out for the dense pipeline: `ac_sqr_0`/`ac_0` and `ac_sqr_1`/`ac_1`
/// write into one shared 128-lane buffer that `fc_2` reads in full while
/// `fc_1` reads only its first half (trap 1); the two squared stages
/// shift by 21 and 19 because they run at `WeightScaleBits + 1 = 7` and
/// `WeightScaleBits = 6` respectively (trap 2); the second skip term is
/// `fc_2`'s output plus the difference of `fc_0`'s two raw,
/// pre-activation outputs, not any activated value (trap 3); and the
/// final scaling is a truncating `i64` division (trap 5), left
/// undivided by [`OUTPUT_SCALE`] here so the caller can truncate that
/// division separately from the PSQT half.
///
/// # Arguments
///
/// * `stack` - the selected material bucket's dense-layer tensors
/// * `transformed` - shared 1,024-lane features, each in `0..=127`
///
/// # Returns
///
/// The stack's raw `positional` output, in the same pre-`OutputScale`
/// units as `network[bucket].propagate(...)` in spec section 6. Kept wide
/// because it can exceed `i32` before the caller's output-scale division;
/// after that division its magnitude is below 2^28 for all admitted tensors.
pub(super) fn sf19_propagate(
    stack: &Sf19LayerStack,
    transformed: &[i32; TRANSFORMED_DIMENSIONS],
) -> i64 {
    let mut fc0 = [0_i64; FC0_OUTPUTS];
    for (output, fc0_value) in fc0.iter_mut().enumerate() {
        let base = output * FC0_PADDED_INPUT_DIMENSIONS;
        let row = &stack.fc0_weights[base..base + TRANSFORMED_DIMENSIONS];
        let mut sum = i64::from(stack.fc0_biases[output]);
        for (&weight, &input) in row.iter().zip(transformed.iter()) {
            sum += i64::from(weight as i8) * i64::from(input);
        }
        *fc0_value = sum;
    }

    let mut fc1_input = [0_i32; FC1_PADDED_INPUT_DIMENSIONS];
    for index in 0..L2 {
        fc1_input[index] = squared_clipped(fc0[index], LEVEL0_SQUARED_SHIFT);
        fc1_input[L2 + index] = clipped(fc0[index], LEVEL0_CLIP_SHIFT);
    }

    let mut fc1 = [0_i64; FC1_OUTPUTS];
    for (output, fc1_value) in fc1.iter_mut().enumerate() {
        let base = output * FC1_PADDED_INPUT_DIMENSIONS;
        let row = &stack.fc1_weights[base..base + FC1_PADDED_INPUT_DIMENSIONS];
        let mut sum = i64::from(stack.fc1_biases[output]);
        for (&weight, &input) in row.iter().zip(fc1_input.iter()) {
            sum += i64::from(weight as i8) * i64::from(input);
        }
        *fc1_value = sum;
    }

    // Trap 1: fc_2 reads all four 32-lane blocks -- including the two
    // already written for fc_1's input -- from one shared buffer.
    let mut fc2_input = [0_i32; FC2_PADDED_INPUT_DIMENSIONS];
    fc2_input[..FC1_INPUT_DIMENSIONS].copy_from_slice(&fc1_input[..FC1_INPUT_DIMENSIONS]);
    for index in 0..L3 {
        fc2_input[FC1_INPUT_DIMENSIONS + index] = squared_clipped(fc1[index], LEVEL1_SQUARED_SHIFT);
        fc2_input[FC1_INPUT_DIMENSIONS + L3 + index] = clipped(fc1[index], LEVEL1_CLIP_SHIFT);
    }

    let mut fc2_sum = i64::from(stack.fc2_biases[0]);
    for (&weight, &input) in stack.fc2_weights.iter().zip(fc2_input.iter()) {
        fc2_sum += i64::from(weight as i8) * i64::from(input);
    }

    // Trap 3: the second skip term reuses fc_0's two raw, pre-activation
    // outputs, not any activated value.
    let skip = fc0[FC0_OUTPUTS - 2] - fc0[FC0_OUTPUTS - 1];
    let forward = fc2_sum + skip;
    // Trap 5: a truncating i64 division, computed before the caller's
    // separate OutputScale division.
    (forward * i64::from(600 * OUTPUT_SCALE))
        / i64::from(HIDDEN_ONE_VAL * (1_i32 << WEIGHT_SCALE_BITS) * 2)
}
