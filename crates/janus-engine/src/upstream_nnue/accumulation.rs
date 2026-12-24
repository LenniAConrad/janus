//! Row updates for CURRENT/BIG. SF19 shares the eight wide PSQT lanes.
//! The activation kernels are selected at compile time for each weight type.

use super::simd::{self, Backend as _};
use super::{LAYER_STACKS, TRANSFORMED_DIMENSIONS};

/// Used for adding one row's eight material-bucket PSQT terms into a
/// perspective's PSQT lanes.
///
/// # Arguments
///
/// * `psqt` - wide destination lanes; retain exact sums until output scaling
/// * `weights` - row-major `[rows][8]` PSQT table
/// * `row` - active row index
#[inline]
pub(crate) fn add_psqt_row(psqt: &mut [i64; LAYER_STACKS], weights: &[i32], row: usize) {
    let base = row * LAYER_STACKS;
    for (lane, &weight) in psqt.iter_mut().zip(&weights[base..base + LAYER_STACKS]) {
        *lane += i64::from(weight);
    }
}

/// Used for subtracting one row's PSQT lanes from an accumulator.
///
/// # Arguments
///
/// * `psqt` - wide destination lanes; subtraction exactly reverses addition
/// * `weights` - row-major PSQT weight table
/// * `row` - row index to subtract
#[inline]
pub(crate) fn sub_psqt_row(psqt: &mut [i64; LAYER_STACKS], weights: &[i32], row: usize) {
    let base = row * LAYER_STACKS;
    for (lane, &weight) in psqt.iter_mut().zip(&weights[base..base + LAYER_STACKS]) {
        *lane -= i64::from(weight);
    }
}

/// Signed 16-bit `HalfKA` weights and signed bytes stored as raw `u8` use
/// distinct SIMD entry points with the same wrapped accumulator arithmetic.
pub(super) trait RowWeight: Sized {
    /// Add this row to the transform accumulator.
    fn add(accumulation: &mut [i16], row: &[Self]);
    /// Subtract this row from the transform accumulator.
    fn sub(accumulation: &mut [i16], row: &[Self]);
}

impl RowWeight for i16 {
    #[inline]
    fn add(accumulation: &mut [i16], row: &[Self]) {
        simd::Active::acc16_add_i16_row(accumulation, row);
    }

    #[inline]
    fn sub(accumulation: &mut [i16], row: &[Self]) {
        simd::Active::acc16_sub_i16_row(accumulation, row);
    }
}

impl RowWeight for u8 {
    #[inline]
    fn add(accumulation: &mut [i16], row: &[Self]) {
        simd::Active::acc16_add_i8_row(accumulation, row);
    }

    #[inline]
    fn sub(accumulation: &mut [i16], row: &[Self]) {
        simd::Active::acc16_sub_i8_row(accumulation, row);
    }
}

/// Apply a single feature to both sums. The sign is exactly +1 or -1.
/// Rebuilds add only, so the compiler can discard the subtraction branch.
#[inline]
pub(super) fn apply_feature_delta<W: RowWeight>(
    accumulation: &mut [i16],
    psqt_accumulation: &mut [i64; LAYER_STACKS],
    feature: usize,
    sign: i32,
    weights: &[W],
    psqt: &[i32],
) {
    debug_assert!(matches!(sign, -1 | 1));
    let base = feature * TRANSFORMED_DIMENSIONS;
    let row = &weights[base..base + TRANSFORMED_DIMENSIONS];
    if sign > 0 {
        W::add(accumulation, row);
        add_psqt_row(psqt_accumulation, psqt, feature);
    } else {
        W::sub(accumulation, row);
        sub_psqt_row(psqt_accumulation, psqt, feature);
    }
}

/// Apply two threat rows in a single accumulator pass. Widen each PSQT
/// weight before combining them so signed extremes cannot overflow.
#[inline]
pub(super) fn apply_i8_feature_pair(
    accumulation: &mut [i16],
    psqt: &mut [i64; LAYER_STACKS],
    first: usize,
    second: usize,
    sign: i32,
    weights: &[u8],
    psqt_weights: &[i32],
) {
    debug_assert!(matches!(sign, -1 | 1));
    let first_base = first * TRANSFORMED_DIMENSIONS;
    let second_base = second * TRANSFORMED_DIMENSIONS;
    let first_row = &weights[first_base..first_base + TRANSFORMED_DIMENSIONS];
    let second_row = &weights[second_base..second_base + TRANSFORMED_DIMENSIONS];
    if sign > 0 {
        simd::Active::acc16_add_i8_row_pair(accumulation, first_row, second_row);
    } else {
        simd::Active::acc16_sub_i8_row_pair(accumulation, first_row, second_row);
    }

    let first_psqt = first * LAYER_STACKS;
    let second_psqt = second * LAYER_STACKS;
    for ((target, &first_weight), &second_weight) in psqt
        .iter_mut()
        .zip(&psqt_weights[first_psqt..first_psqt + LAYER_STACKS])
        .zip(&psqt_weights[second_psqt..second_psqt + LAYER_STACKS])
    {
        *target += i64::from(sign) * (i64::from(first_weight) + i64::from(second_weight));
    }
}

/// Used for adding active signed-16 `HalfKA` rows and their
/// material-bucket PSQT lanes.
///
/// # Arguments
///
/// * `accumulation` - destination transform accumulator
/// * `psqt_accumulation` - destination material-bucket PSQT lanes
/// * `features` - active `HalfKA` feature indices
/// * `weights` - row-major transform weight table
/// * `psqt` - row-major PSQT weight table
///
/// # Panics
///
/// Panics if a feature indexes a row beyond either weight table; model
/// loading sizes both tables to cover every valid feature.
pub(super) fn add_i16_features(
    accumulation: &mut [i16],
    psqt_accumulation: &mut [i64; LAYER_STACKS],
    features: &[usize],
    weights: &[i16],
    psqt: &[i32],
) {
    for &feature in features {
        apply_feature_delta(accumulation, psqt_accumulation, feature, 1, weights, psqt);
    }
}

/// Used for adding active signed-byte `FullThreats` rows and their PSQT
/// lanes.
///
/// The caller owns both destination buffers and supplies feature indices from
/// the validated `FullThreats` table. Complete feature pairs share one pass so
/// each 1,024-lane destination stays live across two ordered additions; an odd
/// final row uses the same operation alone. Every serialized signed byte is
/// sign-extended to `i16` before the wrapping
/// addition, and model loading guarantees all referenced transform and PSQT
/// rows are whole.
///
/// # Arguments
///
/// * `accumulation` - destination transform accumulator
/// * `psqt_accumulation` - destination material-bucket PSQT lanes
/// * `features` - active `FullThreats` feature indices
/// * `weights` - row-major signed-byte transform weight table
/// * `psqt` - row-major PSQT weight table
///
/// # Panics
///
/// Panics if a feature indexes a row beyond either weight table; model
/// loading sizes both tables to cover every valid feature.
pub(super) fn add_i8_features(
    accumulation: &mut [i16],
    psqt_accumulation: &mut [i64; LAYER_STACKS],
    features: &[usize],
    weights: &[u8],
    psqt: &[i32],
) {
    let mut pairs = features.chunks_exact(2);
    for pair in &mut pairs {
        apply_i8_feature_pair(
            accumulation,
            psqt_accumulation,
            pair[0],
            pair[1],
            1,
            weights,
            psqt,
        );
    }
    for &feature in pairs.remainder() {
        apply_feature_delta(accumulation, psqt_accumulation, feature, 1, weights, psqt);
    }
}
