//! The `CURRENT/BIG` network proper: transformer tensors, accumulation kernels
//! and the dense layer stacks.
//!
//! Holds [`FeatureTransformer`] with its serialized weight layout, the
//! add/apply/write kernels that accumulate `HalfKA` and `FullThreats` rows
//! through the compile-time `simd` backend, the [`SparseTransformedFeatures`]
//! the pairwise clipped product emits, and the per-bucket [`Architecture`]
//! stacks built from [`SparseAffineLayer`] and [`AffineLayer`]. The index
//! programs that decide which rows these kernels read live in `half_ka` and
//! `threats`; the incremental search state that drives them stays in the
//! parent module.

use super::half_ka::{
    active_half_ka, half_ka_index, write_half_ka_accumulator_delta, write_half_ka_psqt_delta,
    HalfKaRefreshCache, HalfKaSlot,
};
use super::reader::{
    ceil_to_multiple, checked_product, copy_slice, invalid, reserve_exact, Cursor,
};
use super::simd::{self, Backend as _};
use super::threats::active_threats;
use super::{
    find_king, ThreatTables, UpstreamNnueError, UpstreamNnueErrorKind, FC0_OUTPUT_DIMENSIONS,
    FC1_PADDED_INPUT_DIMENSIONS, FC1_PROPAGATION_DIMENSIONS, HALF_KA_DIMENSIONS,
    HALF_TRANSFORMED_DIMENSIONS, L2, L3, LAYER_STACKS, OUTPUT_SCALE, THREAT_DIMENSIONS,
    TOTAL_INPUT_DIMENSIONS, TRANSFORMED_DIMENSIONS, WEIGHT_SCALE_BITS,
};
use janus_core::Position;

/// Serialized sparse feature transformer shared by all material buckets.
///
/// `HalfKA` weights are signed 16-bit values. `FullThreats` weights are serialized
/// as bytes and reinterpreted as signed 8-bit values during accumulation. Both
/// feature families have a parallel eight-lane PSQT table.
pub(super) struct FeatureTransformer {
    /// Used for the initial value of each 1,024-wide `HalfKA` accumulator.
    pub(super) biases: Vec<i16>,
    /// Used for the row-major `[threat_feature][transformed_dimension]`
    /// signed-byte weights.
    pub(super) threat_weights: Vec<u8>,
    /// Used for the row-major `[half_ka_feature][transformed_dimension]`
    /// signed-16 weights.
    pub(super) psq_weights: Vec<i16>,
    /// Used for the row-major `[threat_feature][material_bucket]` PSQT
    /// terms.
    pub(super) threat_psqt_weights: Vec<i32>,
    /// Used for the row-major `[half_ka_feature][material_bucket]` PSQT
    /// terms.
    pub(super) psqt_weights: Vec<i32>,
}

impl FeatureTransformer {
    /// Used for reading the exact CURRENT/BIG transformer tensor sequence.
    ///
    /// The serialized combined PSQT table stores `FullThreats` rows before
    /// `HalfKA` rows and is split after decoding.
    ///
    /// # Arguments
    ///
    /// * `cursor` - bounded cursor positioned at the transformer tensors
    ///
    /// # Returns
    ///
    /// The fully decoded transformer.
    ///
    /// # Errors
    ///
    /// Returns an error for truncated or malformed tensors, out-of-range
    /// values, dimension overflow, or allocation failure.
    pub(super) fn read(cursor: &mut Cursor<'_>) -> Result<Self, UpstreamNnueError> {
        let biases = cursor.read_leb_i16_array(TRANSFORMED_DIMENSIONS, "transformer biases")?;
        let threat_weight_count = checked_product(
            THREAT_DIMENSIONS,
            TRANSFORMED_DIMENSIONS,
            "threat weight count",
        )?;
        let threat_weights = cursor.read_byte_vector(threat_weight_count, "threat weights")?;
        let psq_weight_count = checked_product(
            HALF_KA_DIMENSIONS,
            TRANSFORMED_DIMENSIONS,
            "HalfKA weight count",
        )?;
        let psq_weights = cursor.read_leb_i16_array(psq_weight_count, "HalfKA weights")?;
        let combined_count =
            checked_product(TOTAL_INPUT_DIMENSIONS, LAYER_STACKS, "combined PSQT count")?;
        let combined = cursor.read_leb_i32_array(combined_count, "combined PSQT weights")?;
        let threat_count = checked_product(THREAT_DIMENSIONS, LAYER_STACKS, "threat PSQT count")?;
        let (threat_psqt_source, psqt_source) = combined.split_at(threat_count);
        let threat_psqt_weights = copy_slice(threat_psqt_source, "threat PSQT weights")?;
        let psqt_weights = copy_slice(psqt_source, "HalfKA PSQT weights")?;
        Ok(Self {
            biases,
            threat_weights,
            psq_weights,
            threat_psqt_weights,
            psqt_weights,
        })
    }

    /// Used for rebuilding one `HalfKA` perspective through the per-search
    /// refresh cache.
    ///
    /// Diffs `board` against the cache entry anchored at the perspective's
    /// king square, applies only the changed feature rows to the cached
    /// sums, then copies the updated entry into `slot`. The accumulators
    /// are plain integer sums of feature rows, so the result is
    /// bit-identical to a from-scratch rebuild regardless of the entry's
    /// prior contents.
    ///
    /// # Arguments
    ///
    /// * `slot` - accumulator slot whose perspective is overwritten
    /// * `board` - Stockfish-coded piece placement
    /// * `perspective` - Stockfish color selector of the rebuilt side
    /// * `cache` - per-search refresh cache updated in place
    ///
    /// # Returns
    ///
    /// The number of feature rows added or subtracted.
    ///
    /// # Panics
    ///
    /// Panics if the board lacks the perspective's king.
    pub(super) fn refresh_half_ka_perspective_cached(
        &self,
        slot: &mut HalfKaSlot,
        board: &[usize; 64],
        perspective: usize,
        cache: &mut HalfKaRefreshCache,
    ) -> usize {
        let king_square = find_king(board, perspective);
        let entry = cache.entry_mut(perspective, king_square);
        let mut changed_rows = 0;
        for (square, &piece) in board.iter().enumerate() {
            let cached = usize::from(entry.board[square]);
            if cached == piece {
                continue;
            }
            if cached != 0 {
                apply_i16_feature_delta(
                    &mut entry.accumulation,
                    &mut entry.psqt,
                    half_ka_index(perspective, square, cached, king_square),
                    -1,
                    &self.psq_weights,
                    &self.psqt_weights,
                );
                changed_rows += 1;
            }
            if piece != 0 {
                apply_i16_feature_delta(
                    &mut entry.accumulation,
                    &mut entry.psqt,
                    half_ka_index(perspective, square, piece, king_square),
                    1,
                    &self.psq_weights,
                    &self.psqt_weights,
                );
                changed_rows += 1;
            }
            entry.board[square] = u8::try_from(piece).unwrap_or(0);
        }
        slot.accumulation[perspective].copy_from_slice(&entry.accumulation);
        slot.psqt[perspective] = entry.psqt;
        changed_rows
    }

    /// Used for rebuilding one `HalfKA` perspective from a caller-owned
    /// Stockfish board.
    ///
    /// Reseeds the accumulation with the transformer biases, zeroes the
    /// PSQT lanes, then adds every active feature row. Production refreshes
    /// go through [`Self::refresh_half_ka_perspective_cached`]; this cold
    /// rebuild is retained as the test oracle the cached path must match
    /// bit-for-bit.
    ///
    /// # Arguments
    ///
    /// * `slot` - accumulator slot to overwrite
    /// * `board` - Stockfish-coded piece placement
    /// * `perspective` - Stockfish color selector of the rebuilt side
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    pub(super) fn refresh_half_ka_perspective_from_board(
        &self,
        slot: &mut HalfKaSlot,
        board: &[usize; 64],
        perspective: usize,
    ) {
        slot.accumulation[perspective].copy_from_slice(&self.biases);
        slot.psqt[perspective].fill(0);
        let active = active_half_ka(board, perspective);
        add_i16_features(
            &mut slot.accumulation[perspective],
            &mut slot.psqt[perspective],
            active.as_slice(),
            &self.psq_weights,
            &self.psqt_weights,
        );
    }

    /// Used for writing one ordinary child perspective from its parent and feature delta.
    ///
    /// All three indices come from [`half_ka_index`] for the same king
    /// perspective. The destination is written once in the exact arithmetic order used by the former copy
    /// followed by separate row updates: subtract the moved piece, add its
    /// placed form, then subtract an optional capture. Model loading
    /// guarantees each selected row is whole.
    pub(super) fn write_half_ka_child_delta(
        &self,
        child: &mut HalfKaSlot,
        parent: &HalfKaSlot,
        perspective: usize,
        removed: usize,
        added: usize,
        captured: Option<usize>,
    ) {
        let removed_base = removed * TRANSFORMED_DIMENSIONS;
        let added_base = added * TRANSFORMED_DIMENSIONS;
        let removed_weights =
            &self.psq_weights[removed_base..removed_base + TRANSFORMED_DIMENSIONS];
        let added_weights = &self.psq_weights[added_base..added_base + TRANSFORMED_DIMENSIONS];
        let captured_weights = captured.map(|feature| {
            let base = feature * TRANSFORMED_DIMENSIONS;
            &self.psq_weights[base..base + TRANSFORMED_DIMENSIONS]
        });
        write_half_ka_accumulator_delta(
            &mut child.accumulation[perspective],
            &parent.accumulation[perspective],
            removed_weights,
            added_weights,
            captured_weights,
        );

        let removed_base = removed * LAYER_STACKS;
        let added_base = added * LAYER_STACKS;
        let removed_weights = &self.psqt_weights[removed_base..removed_base + LAYER_STACKS];
        let added_weights = &self.psqt_weights[added_base..added_base + LAYER_STACKS];
        let captured_weights = captured.map(|feature| {
            let base = feature * LAYER_STACKS;
            &self.psqt_weights[base..base + LAYER_STACKS]
        });
        write_half_ka_psqt_delta(
            &mut child.psqt[perspective],
            &parent.psqt[perspective],
            removed_weights,
            added_weights,
            captured_weights,
        );
    }

    /// Used for rebuilding both perspective accumulators and emitting
    /// side-to-move features.
    ///
    /// # Arguments
    ///
    /// * `position` - position supplying the side to move
    /// * `board` - Stockfish-coded piece placement of `position`
    /// * `bucket` - material bucket selecting the PSQT lane
    /// * `threat_tables` - validated `FullThreats` index tables
    ///
    /// # Returns
    ///
    /// The sparse transformed features and the halved PSQT difference in
    /// internal score units.
    pub(super) fn transform(
        &self,
        position: &Position,
        board: &[usize; 64],
        bucket: usize,
        threat_tables: &ThreatTables,
    ) -> TransformOutput {
        let mut psqt_accumulation = [[0_i64; LAYER_STACKS]; 2];
        let mut threat_psqt_accumulation = [[0_i64; LAYER_STACKS]; 2];
        let mut features = SparseTransformedFeatures::new();
        let stm = position.side_to_move().index();

        for (side, perspective) in [stm, stm ^ 1].into_iter().enumerate() {
            let mut half_ka_accumulation = [0_i16; TRANSFORMED_DIMENSIONS];
            half_ka_accumulation.copy_from_slice(&self.biases);
            let mut threat_accumulation = [0_i16; TRANSFORMED_DIMENSIONS];
            let half_ka = active_half_ka(board, perspective);
            add_i16_features(
                &mut half_ka_accumulation,
                &mut psqt_accumulation[perspective],
                half_ka.as_slice(),
                &self.psq_weights,
                &self.psqt_weights,
            );
            let threats = active_threats(board, perspective, threat_tables);
            add_i8_features(
                &mut threat_accumulation,
                &mut threat_psqt_accumulation[perspective],
                threats.as_slice(),
                &self.threat_weights,
                &self.threat_psqt_weights,
            );

            // Each family wraps independently, as in the incremental slots.
            // Widen before combining so the sum itself does not wrap.
            let combined: [i32; TRANSFORMED_DIMENSIONS] = std::array::from_fn(|lane| {
                i32::from(half_ka_accumulation[lane]) + i32::from(threat_accumulation[lane])
            });
            write_perspective_features(
                &mut features,
                side * HALF_TRANSFORMED_DIMENSIONS,
                &combined,
            );
        }

        let psqt = psqt_difference(&psqt_accumulation, &threat_psqt_accumulation, stm, bucket);
        TransformOutput { features, psqt }
    }
}

/// Used for combining both feature families before halving the side-to-move difference.
///
/// Sums retain full-range `i32` coefficients without intermediate saturation.
/// A board has at most 64 `HalfKA` rows and 512 threat contacts per perspective;
/// their totals and signed deltas fit `i64`. Division truncates toward zero.
/// `stm` must be a valid color index and `bucket` a material-stack index.
pub(super) fn psqt_difference(
    half_ka: &[[i64; LAYER_STACKS]; 2],
    threats: &[[i64; LAYER_STACKS]; 2],
    stm: usize,
    bucket: usize,
) -> i64 {
    let opponent = stm ^ 1;
    (half_ka[stm][bucket] - half_ka[opponent][bucket] + threats[stm][bucket]
        - threats[opponent][bucket])
        / 2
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
fn add_i16_features(
    accumulation: &mut [i16],
    psqt_accumulation: &mut [i64; LAYER_STACKS],
    features: &[usize],
    weights: &[i16],
    psqt: &[i32],
) {
    for &feature in features {
        let base = feature * TRANSFORMED_DIMENSIONS;
        simd::Active::acc16_add_i16_row(
            accumulation,
            &weights[base..base + TRANSFORMED_DIMENSIONS],
        );
        let psqt_base = feature * LAYER_STACKS;
        for (target, &weight) in psqt_accumulation
            .iter_mut()
            .zip(&psqt[psqt_base..psqt_base + LAYER_STACKS])
        {
            *target += i64::from(weight);
        }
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
        let first = pair[0];
        let second = pair[1];
        let first_base = first * TRANSFORMED_DIMENSIONS;
        let second_base = second * TRANSFORMED_DIMENSIONS;
        simd::Active::acc16_add_i8_row_pair(
            accumulation,
            &weights[first_base..first_base + TRANSFORMED_DIMENSIONS],
            &weights[second_base..second_base + TRANSFORMED_DIMENSIONS],
        );
        let first_psqt_base = first * LAYER_STACKS;
        let second_psqt_base = second * LAYER_STACKS;
        for ((target, &first_weight), &second_weight) in psqt_accumulation
            .iter_mut()
            .zip(&psqt[first_psqt_base..first_psqt_base + LAYER_STACKS])
            .zip(&psqt[second_psqt_base..second_psqt_base + LAYER_STACKS])
        {
            *target += i64::from(first_weight);
            *target += i64::from(second_weight);
        }
    }

    for &feature in pairs.remainder() {
        let base = feature * TRANSFORMED_DIMENSIONS;
        simd::Active::acc16_add_i8_row(accumulation, &weights[base..base + TRANSFORMED_DIMENSIONS]);
        let psqt_base = feature * LAYER_STACKS;
        for (target, &weight) in psqt_accumulation
            .iter_mut()
            .zip(&psqt[psqt_base..psqt_base + LAYER_STACKS])
        {
            *target += i64::from(weight);
        }
    }
}

/// Used for applying one signed `HalfKA` row delta and its PSQT lanes.
///
/// `sign` is exactly `-1` or `1`. Separate add and subtract kernel calls
/// keep the arithmetic branch-free per lane while checked slices protect
/// every model-row bound.
fn apply_i16_feature_delta(
    accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
    psqt_accumulation: &mut [i64; LAYER_STACKS],
    feature: usize,
    sign: i32,
    weights: &[i16],
    psqt: &[i32],
) {
    debug_assert!(matches!(sign, -1 | 1));
    let base = feature * TRANSFORMED_DIMENSIONS;
    let row = &weights[base..base + TRANSFORMED_DIMENSIONS];
    if sign > 0 {
        simd::Active::acc16_add_i16_row(accumulation, row);
    } else {
        simd::Active::acc16_sub_i16_row(accumulation, row);
    }

    let psqt_base = feature * LAYER_STACKS;
    if sign > 0 {
        for (target, &weight) in psqt_accumulation
            .iter_mut()
            .zip(&psqt[psqt_base..psqt_base + LAYER_STACKS])
        {
            *target += i64::from(weight);
        }
    } else {
        for (target, &weight) in psqt_accumulation
            .iter_mut()
            .zip(&psqt[psqt_base..psqt_base + LAYER_STACKS])
        {
            *target -= i64::from(weight);
        }
    }
}

/// Used for applying one signed `FullThreats` row delta and its PSQT lanes.
///
/// `sign` is exactly `-1` or `1`. Separate add and subtract kernel calls
/// keep the arithmetic branch-free per lane while checked slices protect
/// every model-row bound.
pub(super) fn apply_i8_feature_delta(
    accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
    psqt_accumulation: &mut [i64; LAYER_STACKS],
    feature: usize,
    sign: i32,
    weights: &[u8],
    psqt: &[i32],
) {
    debug_assert!(matches!(sign, -1 | 1));
    let base = feature * TRANSFORMED_DIMENSIONS;
    let row = &weights[base..base + TRANSFORMED_DIMENSIONS];
    if sign > 0 {
        simd::Active::acc16_add_i8_row(accumulation, row);
    } else {
        simd::Active::acc16_sub_i8_row(accumulation, row);
    }

    let psqt_base = feature * LAYER_STACKS;
    if sign > 0 {
        for (target, &weight) in psqt_accumulation
            .iter_mut()
            .zip(&psqt[psqt_base..psqt_base + LAYER_STACKS])
        {
            *target += i64::from(weight);
        }
    } else {
        for (target, &weight) in psqt_accumulation
            .iter_mut()
            .zip(&psqt[psqt_base..psqt_base + LAYER_STACKS])
        {
            *target -= i64::from(weight);
        }
    }
}

/// Used for applying one pairwise-clipped transformer half and recording
/// nonzero lanes.
///
/// Lanes `i` and `i + HALF_TRANSFORMED_DIMENSIONS` are clamped to
/// `0..=255`, multiplied, and divided by 512; a movemask-style backend
/// scan then collects only the nonzero products in ascending lane order.
///
/// # Arguments
///
/// * `output` - sparse destination appended in dense-lane order
/// * `output_offset` - first transformed lane owned by this perspective
/// * `accumulation` - widened sums of the two independently wrapped families
///
/// # Panics
///
/// Panics if `accumulation` is shorter than the transformed width or if an
/// appended lane violates the sparse vector's ordering invariants.
pub(super) fn write_perspective_features(
    output: &mut SparseTransformedFeatures,
    output_offset: usize,
    accumulation: &[i32],
) {
    debug_assert!(output_offset + HALF_TRANSFORMED_DIMENSIONS <= TRANSFORMED_DIMENSIONS);
    let mut values = [0_i32; HALF_TRANSFORMED_DIMENSIONS];
    simd::Active::clipped_products_into(
        &accumulation[..HALF_TRANSFORMED_DIMENSIONS],
        &accumulation[HALF_TRANSFORMED_DIMENSIONS..TRANSFORMED_DIMENSIONS],
        &mut values,
    );
    let mut nonzero = [0_u16; HALF_TRANSFORMED_DIMENSIONS];
    let count = simd::Active::nonzero_indices_into(&values, &mut nonzero);
    for &lane in &nonzero[..count] {
        let index = usize::from(lane);
        output.push_nonzero(output_offset + index, values[index]);
    }
}

/// Used for applying the same clipped product to separate incremental
/// PSQ/threat sums, of either lane width.
///
/// # Arguments
///
/// * `output` - sparse destination appended in dense-lane order
/// * `output_offset` - first transformed lane owned by this perspective
/// * `psq` - `HalfKA` perspective accumulator
/// * `threats` - `FullThreats` perspective accumulator
///
/// # Panics
///
/// Panics if either accumulator is shorter than the transformed width or
/// if an appended lane violates the sparse vector's ordering invariants.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) fn write_combined_perspective_features<L: Copy + Into<i32>>(
    output: &mut SparseTransformedFeatures,
    output_offset: usize,
    psq: &[L],
    threats: &[L],
) {
    debug_assert!(output_offset + HALF_TRANSFORMED_DIMENSIONS <= TRANSFORMED_DIMENSIONS);
    for index in 0..HALF_TRANSFORMED_DIMENSIONS {
        let left = (psq[index].into() + threats[index].into()).clamp(0, 255);
        let right = (psq[index + HALF_TRANSFORMED_DIMENSIONS].into()
            + threats[index + HALF_TRANSFORMED_DIMENSIONS].into())
        .clamp(0, 255);
        output.push_nonzero(output_offset + index, (left * right) / 512);
    }
}

/// Fixed-capacity sparse view of the transformed 1,024-lane feature vector.
///
/// Indices are appended in increasing dense-lane order. This preserves each
/// FC0 output's scalar addition order while removing zero multiplications and
/// inference-time allocation.
pub(super) struct SparseTransformedFeatures {
    /// Used for the increasing transformed-lane indices; `u16` covers the
    /// fixed width.
    pub(super) indices: [u16; TRANSFORMED_DIMENSIONS],
    /// Used for the values corresponding one-for-one with `indices`.
    pub(super) values: [i32; TRANSFORMED_DIMENSIONS],
    /// Used for counting the initialized entries at the start of both
    /// arrays.
    pub(super) len: usize,
}

impl SparseTransformedFeatures {
    /// Used for creating an empty sparse vector in caller-owned fixed
    /// storage.
    ///
    /// # Returns
    ///
    /// A zero-length vector backed by fixed arrays.
    pub(super) const fn new() -> Self {
        Self {
            indices: [0; TRANSFORMED_DIMENSIONS],
            values: [0; TRANSFORMED_DIMENSIONS],
            len: 0,
        }
    }

    /// Used for recording one nonzero lane in increasing transform order.
    ///
    /// Zero values are skipped so FC0 propagation touches only
    /// contributing lanes.
    ///
    /// # Arguments
    ///
    /// * `index` - dense transformed-lane index
    /// * `value` - clipped product for that lane
    ///
    /// # Panics
    ///
    /// Panics when `index` reaches the transformed width or does not
    /// exceed the previously recorded index.
    pub(super) fn push_nonzero(&mut self, index: usize, value: i32) {
        if value == 0 {
            return;
        }
        assert!(
            index < TRANSFORMED_DIMENSIONS,
            "NNUE transformed feature index exceeds CURRENT/BIG width"
        );
        if self.len != 0 {
            assert!(
                usize::from(self.indices[self.len - 1]) < index,
                "NNUE transformed features must be appended in increasing order"
            );
        }
        self.indices[self.len] = u16::try_from(index).unwrap_or(u16::MAX);
        self.values[self.len] = value;
        self.len += 1;
    }

    /// Used for iterating initialized `(index, value)` pairs in dense-lane
    /// order.
    ///
    /// # Returns
    ///
    /// An iterator over exactly the recorded nonzero lanes.
    pub(super) fn iter(&self) -> impl Iterator<Item = (usize, i32)> + '_ {
        self.indices[..self.len]
            .iter()
            .copied()
            .map(usize::from)
            .zip(self.values[..self.len].iter().copied())
    }
}

/// Output of the sparse transformer before one dense material-bucket network.
///
/// Bundles the sparse feature vector consumed by FC0 with the PSQT half of
/// the evaluation.
pub(super) struct TransformOutput {
    /// Used for the nonzero side-to-move lanes followed by the nonzero
    /// opponent lanes.
    pub(super) features: SparseTransformedFeatures,
    /// Used for the halved difference of the two perspective PSQT lanes in
    /// internal score units.
    pub(super) psqt: i64,
}

/// One of eight CURRENT/BIG dense stacks selected by material count.
///
/// Consists of the sparse first affine layer and the two dense layers that
/// produce the positional score.
pub(super) struct Architecture {
    /// Used for the sparse first affine layer, including the extra
    /// forward-material lane.
    pub(super) fc0: SparseAffineLayer,
    /// Used for the hidden layer consuming squared and ordinary clipped
    /// activations.
    pub(super) fc1: AffineLayer,
    /// Used for the scalar positional output layer.
    pub(super) fc2: AffineLayer,
}

impl Architecture {
    /// Used for reading the fixed `1024 -> 32`, `62 -> 32`, `32 -> 1`
    /// CURRENT/BIG stack.
    ///
    /// # Arguments
    ///
    /// * `cursor` - bounded cursor positioned at the stack tensors
    ///
    /// # Returns
    ///
    /// The decoded stack with FC0 transposed for sparse propagation.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed tensors, an inconsistent FC0 shape,
    /// or allocation failure.
    pub(super) fn read(cursor: &mut Cursor<'_>) -> Result<Self, UpstreamNnueError> {
        let fc0 = AffineLayer::read(cursor, TRANSFORMED_DIMENSIONS, FC0_OUTPUT_DIMENSIONS)?;
        let fc1 = AffineLayer::read(cursor, L2 * 2, L3)?;
        // Propagation runs FC1 over its serialized stride rather than its
        // logical width, so the compile-time scratch width must be the stride
        // the stream actually declared. Reject a model that disagrees instead
        // of silently reading past or short of a row.
        if fc1.padded_input_dimensions != FC1_PADDED_INPUT_DIMENSIONS {
            return Err(UpstreamNnueError::new(
                UpstreamNnueErrorKind::UnsupportedArchitecture,
                format!(
                    "FC1 row stride {} is not the supported {FC1_PADDED_INPUT_DIMENSIONS}",
                    fc1.padded_input_dimensions
                ),
            ));
        }
        Ok(Self {
            fc0: SparseAffineLayer::from_row_major(fc0)?,
            fc1,
            fc2: AffineLayer::read(cursor, L3, 1)?,
        })
    }

    /// Used for propagating transformed features and adding Stockfish's
    /// forward lane.
    ///
    /// # Arguments
    ///
    /// * `transformed` - sparse nonzero transformed features
    ///
    /// # Returns
    ///
    /// The positional score in internal units before output scaling.
    pub(super) fn propagate(&self, transformed: &SparseTransformedFeatures) -> i32 {
        let mut fc0 = [0_i32; FC0_OUTPUT_DIMENSIONS];
        self.fc0.forward_sparse_into(transformed, &mut fc0);
        self.propagate_fc0(&fc0)
    }

    /// Used for propagating a complete FC0 vector through the two dense
    /// output layers.
    ///
    /// The caller owns the scratch and must initialize its biases before
    /// accumulating every active transformed lane. This split lets incremental
    /// evaluation avoid materializing sparse features without changing the
    /// full-rebuild path or the forward-material lane.
    ///
    /// # Arguments
    ///
    /// * `fc0` - complete bias-seeded FC0 output vector
    ///
    /// # Returns
    ///
    /// The positional score in internal units, including the scaled
    /// forward-material lane, saturated only if their combined value cannot
    /// fit in `i32`.
    pub(super) fn propagate_fc0(&self, fc0: &[i32; FC0_OUTPUT_DIMENSIONS]) -> i32 {
        // Scratch is always the serialized stride; how much of it is handed
        // to the kernel is the active backend's business. See
        // FC1_PROPAGATION_DIMENSIONS -- the two widths are bit-identical and
        // only their cost differs.
        let mut fc1_input = [0_i32; FC1_PADDED_INPUT_DIMENSIONS];
        for index in 0..L2 {
            fc1_input[index] = squared_clipped_relu(fc0[index]);
            fc1_input[L2 + index] = clipped_relu(fc0[index]);
        }
        let mut fc1 = [0_i32; L3];
        self.fc1
            .forward_into(&fc1_input[..FC1_PROPAGATION_DIMENSIONS], &mut fc1);
        let mut fc2_input = [0_i32; L3];
        for (target, value) in fc2_input.iter_mut().zip(fc1) {
            *target = clipped_relu(value);
        }
        let output = self.fc2.forward_single(&fc2_input);
        add_forward_material(output, fc0[L2])
    }
}

/// Input-major sparse view of the fixed CURRENT/BIG first affine layer.
///
/// Stockfish serializes affine matrices output-row first. Sparse propagation
/// needs all output weights for one active input contiguously, so loading
/// validates FC0's exact shape and transposes its logical lanes once.
pub(super) struct SparseAffineLayer {
    /// Used for one signed 32-bit bias per FC0 output.
    pub(super) biases: Vec<i32>,
    /// Used for the signed-byte weights in `[input][output]` order.
    pub(super) input_major_weights: Vec<u8>,
    /// Used for the same weights in `[input / 4][output][input % 4]` order.
    ///
    /// Each run of four transformed inputs owns one contiguous
    /// `FC0_OUTPUT_DIMENSIONS * 4`-byte block, the operand layout of
    /// [`simd::Backend::fc0_quads_into`]. Derived from
    /// `input_major_weights` at load time and kept equal to it by every
    /// writer when zeroing an input lane; never serialized.
    pub(super) quad_weights: Vec<u8>,
}

/// Used for locating one FC0 weight in [`SparseAffineLayer::quad_weights`].
///
/// # Arguments
///
/// * `input` - transformed input lane
/// * `output` - FC0 output row
///
/// # Returns
///
/// The byte offset of weight `(output, input)` in the quad-major layout.
pub(super) const fn quad_weight_index(input: usize, output: usize) -> usize {
    (input / 4) * FC0_OUTPUT_DIMENSIONS * 4 + output * 4 + input % 4
}

// The quad kernel's fixed output width is FC0's.
const _: () = assert!(simd::QUAD_OUTPUTS == FC0_OUTPUT_DIMENSIONS);
// Each perspective's half starts on a quad boundary.
const _: () = assert!(HALF_TRANSFORMED_DIMENSIONS % 4 == 0);

impl AffineLayer {}

impl SparseAffineLayer {
    /// Used for validating and transposing the exact `1024 -> 32`
    /// CURRENT/BIG FC0 matrix.
    ///
    /// # Arguments
    ///
    /// * `layer` - row-major layer as decoded from the stream
    ///
    /// # Returns
    ///
    /// The same parameters with weights reordered to `[input][output]`.
    ///
    /// # Errors
    ///
    /// Returns an error when the layer's dimensions, bias count, or weight
    /// count differ from the fixed CURRENT/BIG FC0 shape, or when the
    /// transposed allocation fails.
    pub(super) fn from_row_major(layer: AffineLayer) -> Result<Self, UpstreamNnueError> {
        if layer.input_dimensions != TRANSFORMED_DIMENSIONS
            || layer.padded_input_dimensions != TRANSFORMED_DIMENSIONS
            || layer.output_dimensions != FC0_OUTPUT_DIMENSIONS
            || layer.biases.len() != FC0_OUTPUT_DIMENSIONS
        {
            return Err(invalid(format!(
                "invalid CURRENT/BIG FC0 shape: inputs={}, padded={}, outputs={}, biases={}",
                layer.input_dimensions,
                layer.padded_input_dimensions,
                layer.output_dimensions,
                layer.biases.len()
            )));
        }
        let serialized_count = checked_product(
            layer.output_dimensions,
            layer.padded_input_dimensions,
            "serialized FC0 weight count",
        )?;
        if layer.weights.len() != serialized_count {
            return Err(invalid(format!(
                "invalid CURRENT/BIG FC0 weight count: expected {serialized_count}, found {}",
                layer.weights.len()
            )));
        }

        let transposed_count = checked_product(
            layer.input_dimensions,
            layer.output_dimensions,
            "transposed FC0 weight count",
        )?;
        let mut input_major_weights = Vec::new();
        reserve_exact(
            &mut input_major_weights,
            transposed_count,
            "transposed FC0 weights",
        )?;
        for input in 0..layer.input_dimensions {
            for output in 0..layer.output_dimensions {
                input_major_weights
                    .push(layer.weights[output * layer.padded_input_dimensions + input]);
            }
        }
        debug_assert_eq!(input_major_weights.len(), transposed_count);
        let mut quad_weights = Vec::new();
        reserve_exact(
            &mut quad_weights,
            transposed_count,
            "quad-major FC0 weights",
        )?;
        quad_weights.resize(transposed_count, 0);
        for input in 0..layer.input_dimensions {
            for output in 0..layer.output_dimensions {
                quad_weights[quad_weight_index(input, output)] =
                    input_major_weights[input * FC0_OUTPUT_DIMENSIONS + output];
            }
        }
        Ok(Self {
            biases: layer.biases,
            input_major_weights,
            quad_weights,
        })
    }

    /// Used for initializing caller-owned FC0 scratch before
    /// transformed-lane additions.
    ///
    /// Model loading guarantees one bias per output. Incremental propagation
    /// calls this exactly once per evaluation so the later additions begin from
    /// the same values as the independent sparse path.
    ///
    /// # Arguments
    ///
    /// * `output` - FC0 scratch overwritten with the layer biases
    pub(super) fn initialize_output(&self, output: &mut [i32; FC0_OUTPUT_DIMENSIONS]) {
        output.copy_from_slice(&self.biases);
    }

    /// Used for applying one combined perspective directly to bias-seeded
    /// FC0 scratch.
    ///
    /// `output_offset` assigns this perspective its contiguous 512-lane half of
    /// the transformed input. The clipped products, at most 127 each, are
    /// written as bytes, and the backend's quad kernel propagates every run
    /// of four that is not all zero through its contiguous quad-major weight
    /// block (one `vpdpbusd` per run on AVX-512 VNNI). Integer addition
    /// wraps and is associative, so the sums equal the per-lane sparse
    /// path's for every input. Model-shape validation makes every quad block
    /// complete; checked slices retain memory safety if that invariant is
    /// ever violated internally.
    ///
    /// # Arguments
    ///
    /// * `output` - bias-seeded FC0 scratch
    /// * `output_offset` - first transformed lane owned by this perspective
    /// * `psq` - `HalfKA` perspective accumulator
    /// * `threats` - `FullThreats` perspective accumulator
    pub(super) fn accumulate_combined_perspective(
        &self,
        output: &mut [i32; FC0_OUTPUT_DIMENSIONS],
        output_offset: usize,
        psq: &[i16],
        threats: &[i16],
    ) {
        debug_assert_eq!(psq.len(), TRANSFORMED_DIMENSIONS);
        debug_assert_eq!(threats.len(), TRANSFORMED_DIMENSIONS);
        debug_assert!(output_offset + HALF_TRANSFORMED_DIMENSIONS <= TRANSFORMED_DIMENSIONS);
        let mut activations = [0_u8; HALF_TRANSFORMED_DIMENSIONS];
        simd::Active::acc16_combined_clipped_bytes_into(
            &psq[..HALF_TRANSFORMED_DIMENSIONS],
            &threats[..HALF_TRANSFORMED_DIMENSIONS],
            &psq[HALF_TRANSFORMED_DIMENSIONS..TRANSFORMED_DIMENSIONS],
            &threats[HALF_TRANSFORMED_DIMENSIONS..TRANSFORMED_DIMENSIONS],
            &mut activations,
        );
        let base = quad_weight_index(output_offset, 0);
        simd::Active::fc0_quads_into(
            output,
            &activations,
            &self.quad_weights[base..base + HALF_TRANSFORMED_DIMENSIONS * FC0_OUTPUT_DIMENSIONS],
        );
    }

    /// Used for propagating only initialized transformed lanes into fixed
    /// FC0 scratch.
    ///
    /// # Arguments
    ///
    /// * `input` - sparse nonzero transformed features
    /// * `output` - destination reseeded from the layer biases
    pub(super) fn forward_sparse_into(
        &self,
        input: &SparseTransformedFeatures,
        output: &mut [i32],
    ) {
        debug_assert_eq!(output.len(), FC0_OUTPUT_DIMENSIONS);
        output.copy_from_slice(&self.biases);
        for (index, value) in input.iter() {
            let base = index * FC0_OUTPUT_DIMENSIONS;
            simd::Active::madd_i8_row(
                output,
                &self.input_major_weights[base..base + FC0_OUTPUT_DIMENSIONS],
                value,
            );
        }
    }
}

/// Signed-byte affine layer with Stockfish's 32-element input-row padding.
///
/// Serves as the row-major decoded form for FC1, FC2, and the FC0 matrix
/// before its sparse transposition.
pub(crate) struct AffineLayer {
    /// Used for the logical number of input values consumed during
    /// propagation.
    pub(crate) input_dimensions: usize,
    /// Used for the serialized row stride rounded up to a multiple of 32.
    pub(crate) padded_input_dimensions: usize,
    /// Used for the number of output rows and biases.
    pub(crate) output_dimensions: usize,
    /// Used for one signed 32-bit bias per output row.
    pub(crate) biases: Vec<i32>,
    /// Used for the row-major signed-byte weights, retained as bytes for
    /// exact decoding.
    pub(crate) weights: Vec<u8>,
}

impl AffineLayer {
    /// Used for reading biases and a padded row-major weight matrix.
    ///
    /// # Arguments
    ///
    /// * `cursor` - bounded cursor positioned at the layer tensors
    /// * `input_dimensions` - logical input width
    /// * `output_dimensions` - number of output rows
    ///
    /// # Returns
    ///
    /// The decoded layer with its padded serialized stride recorded.
    ///
    /// # Errors
    ///
    /// Returns an error for truncated data, width overflow, or allocation
    /// failure.
    pub(crate) fn read(
        cursor: &mut Cursor<'_>,
        input_dimensions: usize,
        output_dimensions: usize,
    ) -> Result<Self, UpstreamNnueError> {
        let padded_input_dimensions = ceil_to_multiple(input_dimensions, 32)?;
        let mut biases = Vec::new();
        reserve_exact(&mut biases, output_dimensions, "affine biases")?;
        for _ in 0..output_dimensions {
            biases.push(cursor.read_i32("affine bias")?);
        }
        let count = checked_product(
            output_dimensions,
            padded_input_dimensions,
            "affine weight count",
        )?;
        let weights = cursor.read_byte_vector(count, "affine weights")?;
        Ok(Self {
            input_dimensions,
            padded_input_dimensions,
            output_dimensions,
            biases,
            weights,
        })
    }

    /// Used for applying every affine row into caller-owned inference
    /// scratch.
    ///
    /// # Arguments
    ///
    /// * `input` - activations of at least the logical input width and at
    ///   most the serialized row stride, with every lane beyond the logical
    ///   width zero. Both bounds give the same dot product, because a weight
    ///   times a zero lane contributes nothing; the caller picks the width
    ///   its kernel likes.
    /// * `output` - destination receiving one biased dot product per row
    pub(crate) fn forward_into(&self, input: &[i32], output: &mut [i32]) {
        debug_assert!(input.len() >= self.input_dimensions);
        debug_assert!(input.len() <= self.padded_input_dimensions);
        debug_assert!(input[self.input_dimensions..].iter().all(|&lane| lane == 0));
        debug_assert_eq!(output.len(), self.output_dimensions);
        for (row, target) in output.iter_mut().enumerate() {
            let base = row * self.padded_input_dimensions;
            let row_weights = &self.weights[base..base + input.len()];
            *target = self.biases[row].wrapping_add(simd::Active::dot_i8_row(row_weights, input));
        }
    }

    /// Used for specialized scalar-output propagation in the final layer.
    ///
    /// # Arguments
    ///
    /// * `input` - dense activations of the logical input width
    ///
    /// # Returns
    ///
    /// The single biased dot product in internal units.
    fn forward_single(&self, input: &[i32]) -> i32 {
        debug_assert_eq!(self.output_dimensions, 1);
        debug_assert_eq!(input.len(), self.input_dimensions);
        self.biases[0].wrapping_add(simd::Active::dot_i8_row(
            &self.weights[..input.len()],
            input,
        ))
    }
}

/// Used for adding FC0's forward-material lane to the final affine output in internal units.
///
/// The lane represents 1.0 as `127 << WEIGHT_SCALE_BITS`; the output represents
/// it as `600 * OUTPUT_SCALE`. Serialized biases admit every `i32`, so scaling
/// and addition use `i64`, retaining truncation toward zero and cancellation.
/// Only the final combined score saturates when it cannot fit in `i32`.
pub(crate) fn add_forward_material(output: i32, forward: i32) -> i32 {
    let scaled = i64::from(forward) * i64::from(600 * OUTPUT_SCALE)
        / i64::from(127 * (1 << WEIGHT_SCALE_BITS));
    let combined = i64::from(output) + scaled;
    i32::try_from(combined).unwrap_or(if combined < 0 { i32::MIN } else { i32::MAX })
}

/// Used for applying Stockfish's fixed-point clipped `ReLU`.
///
/// # Arguments
///
/// * `value` - raw affine activation
///
/// # Returns
///
/// The activation shifted by [`WEIGHT_SCALE_BITS`] and clamped to
/// `0..=127`.
pub(crate) fn clipped_relu(value: i32) -> i32 {
    (value >> WEIGHT_SCALE_BITS).clamp(0, 127)
}

/// Used for applying the scaled squared clipped activation before the
/// second layer.
///
/// # Arguments
///
/// * `value` - raw affine activation
///
/// # Returns
///
/// A value in `0..=127`, after squaring the signed input in 64-bit arithmetic
/// and shifting by `2 * WEIGHT_SCALE_BITS + 7`. Even [`i32::MIN`]'s square fits
/// the intermediate; CURRENT/BIG and SMALLNNUE share this dense activation.
pub(crate) fn squared_clipped_relu(value: i32) -> i32 {
    let squared = i64::from(value) * i64::from(value);
    i32::try_from((squared >> (2 * WEIGHT_SCALE_BITS + 7)).min(127)).unwrap_or(127)
}

#[cfg(janus_research_tools)]
#[rustfmt::skip]
mod research_io;
