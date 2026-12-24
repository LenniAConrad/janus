//! Stockfish architecture identifiers computed from the accepted dimensions.

use super::{FULL_THREATS_HASH, HALF_KA_HASH, L2, L3, TRANSFORMED_DIMENSIONS};

/// Used for applying the one-bit rotation from Stockfish feature hash
/// composition.
///
/// # Arguments
///
/// * `value` - hash to rotate
///
/// # Returns
///
/// The value rotated left by one bit.
const fn rotate_left_one(value: u32) -> u32 {
    value.rotate_left(1)
}

/// Used for computing the accepted combined FullThreats/HalfKA
/// transformer hash.
///
/// # Returns
///
/// The rotated `FullThreats` hash xored with the `HalfKA` hash and the
/// doubled transform width.
pub(super) const fn current_big_feature_hash() -> u32 {
    let combined = rotate_left_one(FULL_THREATS_HASH) ^ HALF_KA_HASH;
    combined ^ ((TRANSFORMED_DIMENSIONS as u32) * 2)
}

/// Used for extending a Stockfish architecture hash with one affine
/// layer.
///
/// The formula is the same for `AffineTransform` and
/// `AffineTransformSparseInput`.
///
/// # Arguments
///
/// * `previous` - hash of the preceding layers
/// * `outputs` - output width of the appended affine layer
///
/// # Returns
///
/// The extended hash.
const fn affine_hash(previous: u32, outputs: usize) -> u32 {
    0xcc03_dae4_u32.wrapping_add(outputs as u32) ^ (previous >> 1) ^ (previous << 31)
}

/// Used for extending a Stockfish architecture hash with a clipped-ReLU
/// layer.
///
/// The formula is the same for `ClippedReLU` and `SqrClippedReLU` and ignores
/// the width parameters both carry.
///
/// # Arguments
///
/// * `previous` - hash of the preceding layers
///
/// # Returns
///
/// The extended hash.
const fn clipped_relu_hash(previous: u32) -> u32 {
    0x538d_24c7_u32.wrapping_add(previous)
}

/// Used for chaining the architecture hash of a three-layer dense stack.
///
/// The CURRENT/BIG, `sf_19` and small loaders all hash `fc_0 -> ac_0 -> fc_1
/// -> ac_1 -> fc_2` the same way; the squared-activation stages are skipped,
/// matching Stockfish's own `NetworkArchitecture::get_hash_value`.
///
/// # Arguments
///
/// * `transformed_dimensions` - accumulator width per perspective, before
///   the pairwise product
/// * `fc0_outputs` - FC0's output width, including its forward lane
/// * `fc1_outputs` - FC1's output width
/// * `fc2_outputs` - FC2's output width
///
/// # Returns
///
/// The chained hash.
pub(crate) const fn dense_stack_hash(
    transformed_dimensions: usize,
    fc0_outputs: usize,
    fc1_outputs: usize,
    fc2_outputs: usize,
) -> u32 {
    let mut hash = 0xec42_e90d ^ ((transformed_dimensions as u32) * 2);
    hash = affine_hash(hash, fc0_outputs);
    hash = clipped_relu_hash(hash);
    hash = affine_hash(hash, fc1_outputs);
    hash = clipped_relu_hash(hash);
    affine_hash(hash, fc2_outputs)
}

/// Used for computing the accepted CURRENT/BIG dense-stack architecture
/// hash.
///
/// # Returns
///
/// The chained hash of FC0, two clipped-ReLU stages, FC1, and the scalar
/// output layer.
pub(super) const fn current_big_arch_hash() -> u32 {
    dense_stack_hash(TRANSFORMED_DIMENSIONS, L2 + 1, L3, 1)
}

/// Used for computing the complete accepted network hash from the feature
/// and stack hashes.
///
/// # Returns
///
/// The transformer hash xored with the architecture hash.
pub(super) const fn current_big_network_hash() -> u32 {
    current_big_feature_hash() ^ current_big_arch_hash()
}
