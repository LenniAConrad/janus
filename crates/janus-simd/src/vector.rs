//! Shared chunked kernels over the active instruction set's lane operations.
//!
//! Whole vectors use wrapping lane arithmetic and the sequential equivalent
//! handles every remainder. Wrapping reduction can reassociate additions
//! without changing the result.

// Scalar remainder loops reinterpret signed weight bytes and emit bounded bytes.
#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use super::{clipped_product, Backend, I16_LANES, LANES, QUAD_LANE_BYTES, QUAD_OUTPUTS};

/// Lane operations required to implement the common row-level backend.
/// Implementations supply register primitives. The blanket implementation
/// below gives every such backend the same chunked row kernels.
pub(super) trait VectorBackend {
    /// Backend-native [`LANES`]-wide `i32` vector value.
    type Vector: Copy;

    /// Loads [`LANES`] lanes from a lane-count-sized array.
    fn load_i32(source: &[i32; LANES]) -> Self::Vector;

    /// Stores [`LANES`] lanes into a lane-count-sized array.
    fn store_i32(target: &mut [i32; LANES], value: Self::Vector);

    /// Broadcasts one `i32` into every lane.
    fn splat_i32(value: i32) -> Self::Vector;

    /// Lane-wise wrapping `i32` addition.
    fn add_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector;

    /// Lane-wise wrapping `i32` subtraction for the backend parity test.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    fn sub_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector;

    /// Lane-wise wrapping low-half `i32` multiplication.
    fn mul_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector;

    /// Lane-wise signed `i32` minimum.
    fn min_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector;

    /// Lane-wise signed `i32` maximum.
    fn max_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector;

    /// Lane-wise fused pairwise `i16` multiply-accumulate.
    ///
    /// Each `i32` lane of `a` and `b` is split into its low and high signed
    /// 16-bit halves; the result lane is `accumulation + lo(a) * lo(b) +
    /// hi(a) * hi(b)` with two's-complement wrapping addition (each 16-bit
    /// product is exact in `i32`). This is the semantics of x86's
    /// `vpmaddwd`/`vpdpwssd` families for every input, including the
    /// wrapped double-overflow lane `0x8000_8000 * 0x8000_8000`.
    ///
    /// The clipped-product kernels apply it to operands previously clamped
    /// to `0..=255`, whose high halves are zero, so there the lane equals
    /// the plain wrapping 32-bit product `a * b` while mapping to one
    /// AVX-512 VNNI `vpdpwssd` (or one AVX2 `vpmaddwd` plus an addition)
    /// instead of the slower full 32-bit multiply.
    fn madd_pairs_i16_i32(
        accumulation: Self::Vector,
        a: Self::Vector,
        b: Self::Vector,
    ) -> Self::Vector;

    /// Lane-wise logical right shift by nine bits.
    ///
    /// Nine is the fixed pairwise-product downscale (`/ 512`) of the
    /// CURRENT/BIG transformer; the clipped operands are non-negative, so
    /// the logical shift equals the original arithmetic division there.
    fn shift_right_9_i32(value: Self::Vector) -> Self::Vector;

    /// Sign-extends [`LANES`] serialized signed bytes to `i32` lanes.
    ///
    /// The bytes are `FullThreats`/affine weights kept in their serialized
    /// `u8` storage; each is reinterpreted as `i8` before widening, exactly
    /// like the scalar `i32::from(weight as i8)` in the kernel defaults.
    fn widen_i8_i32(source: [u8; LANES]) -> Self::Vector;

    /// Sign-extends [`LANES`] `i16` values to `i32` lanes.
    fn widen_i16_i32(source: &[i16; LANES]) -> Self::Vector;

    /// Loads [`I16_LANES`] `i16` values as one vector of `i16` lanes.
    fn load_i16(source: &[i16; I16_LANES]) -> Self::Vector;

    /// Stores one vector of `i16` lanes into [`I16_LANES`] values.
    fn store_i16(target: &mut [i16; I16_LANES], value: Self::Vector);

    /// Lane-wise wrapping `i16` addition.
    fn add_i16(a: Self::Vector, b: Self::Vector) -> Self::Vector;

    /// Lane-wise wrapping `i16` subtraction.
    fn sub_i16(a: Self::Vector, b: Self::Vector) -> Self::Vector;

    /// Sign-extends [`I16_LANES`] serialized signed bytes to `i16` lanes.
    ///
    /// The 16-bit counterpart of [`Self::widen_i8_i32`]: each byte is a
    /// `FullThreats` weight reinterpreted as `i8`, exactly like the scalar
    /// `i16::from(weight as i8)` in the 16-bit kernel defaults.
    fn widen_i8_i16(source: &[u8; I16_LANES]) -> Self::Vector;

    /// Bitmask of the nonzero `i32` lanes of one vector.
    ///
    /// Bit `i` of the result is set exactly when lane `i` is nonzero;
    /// every bit at and above [`LANES`] is zero. This is the
    /// movemask-style scan the sparse FC0 lane collection is built on.
    fn nonzero_mask_i32(value: Self::Vector) -> u32;

    /// Truncates every `i32` lane to its low byte, writing the bytes to
    /// `target`.
    ///
    /// Lossless for lanes in `0..=255`; the quad FC0 path applies it only
    /// to clipped products, which are at most 127. The default stores the
    /// lanes and casts each one; a backend may override it with a single
    /// truncating narrow instruction and one store into `target`, which is
    /// why the bytes go to a caller's array rather than a returned one: the
    /// leaf audit admits a store only into an array parameter.
    fn narrow_i32_u8_into(value: Self::Vector, target: &mut [u8; LANES]) {
        let mut lanes = [0_i32; LANES];
        Self::store_i32(&mut lanes, value);
        *target = lanes.map(|lane| lane as u8);
    }

    /// Loads `4 * LANES` bytes as [`LANES`] lanes of four bytes each.
    ///
    /// Lane `i` holds bytes `4i..4i + 4` in little-endian order, which is
    /// the register image a byte-quad dot product consumes.
    fn load_u8_quads(source: &[u8; QUAD_LANE_BYTES]) -> Self::Vector;

    /// Lane-wise unsigned-by-signed byte-quad dot product, accumulated.
    ///
    /// Each lane of `activations` and `weights` holds four bytes (see
    /// [`Self::load_u8_quads`]). The result lane is `accumulation +
    /// sum(u8(activation byte t) * i8(weight byte t))` over `t < 4`, with a
    /// wrapping final addition; each product and the four-product sum are
    /// exact in `i32`. This is AVX-512 VNNI's `vpdpbusd` for every input.
    /// Backends without it use the `vpmaddubsw` + `vpmaddwd` pair, whose
    /// intermediate 16-bit pair sums saturate only when an activation byte
    /// exceeds 127, so every backend agrees exactly on activations in
    /// `0..=127` - the domain the clipped products occupy.
    fn dot_u8_i8_quads(
        accumulation: Self::Vector,
        activations: Self::Vector,
        weights: Self::Vector,
    ) -> Self::Vector;
}

/// Reborrows one `chunks_exact` chunk as a lane-count-sized array.
///
/// # Panics
///
/// Panics if `chunk` is not exactly [`LANES`] long; every caller passes
/// chunks produced by `chunks_exact(LANES)`.
#[allow(clippy::expect_used)] // Invariant: callers pass `chunks_exact` chunks.
fn lane_array<T>(chunk: &[T]) -> &[T; LANES] {
    chunk
        .try_into()
        .expect("chunks_exact yields lane-width chunks")
}

/// Reborrows one `chunks_exact_mut` chunk as a mutable lane-count array.
///
/// # Panics
///
/// Panics if `chunk` is not exactly [`LANES`] long; every caller passes
/// chunks produced by `chunks_exact_mut(LANES)`.
#[allow(clippy::expect_used)] // Invariant: callers pass `chunks_exact_mut` chunks.
fn lane_array_mut<T>(chunk: &mut [T]) -> &mut [T; LANES] {
    chunk
        .try_into()
        .expect("chunks_exact_mut yields lane-width chunks")
}

/// Sums a vector's lanes with wrapping `i32` addition.
fn reduce_add_i32<B: VectorBackend>(value: B::Vector) -> i32 {
    let mut lanes = [0_i32; LANES];
    B::store_i32(&mut lanes, value);
    lanes
        .iter()
        .fold(0_i32, |sum, &lane| sum.wrapping_add(lane))
}

/// Reborrows one `chunks_exact` byte chunk as a quad-load-sized array.
///
/// # Panics
///
/// Panics if `chunk` is not exactly [`QUAD_LANE_BYTES`] long; every
/// caller passes chunks produced by `chunks_exact(QUAD_LANE_BYTES)`.
#[allow(clippy::expect_used)] // Invariant: callers pass `chunks_exact` chunks.
fn quad_array(chunk: &[u8]) -> &[u8; QUAD_LANE_BYTES] {
    chunk
        .try_into()
        .expect("chunks_exact yields quad-load-width chunks")
}

/// Reborrows one `chunks_exact` chunk as an `i16`-lane-count array.
///
/// # Panics
///
/// Panics if `chunk` is not exactly [`I16_LANES`] long; every caller
/// passes chunks produced by `chunks_exact(I16_LANES)`.
#[allow(clippy::expect_used)] // Invariant: callers pass `chunks_exact` chunks.
fn wide_array<T>(chunk: &[T]) -> &[T; I16_LANES] {
    chunk
        .try_into()
        .expect("chunks_exact yields i16-lane-width chunks")
}

/// Reborrows one `chunks_exact_mut` chunk as a mutable `i16`-lane-count
/// array.
///
/// # Panics
///
/// Panics if `chunk` is not exactly [`I16_LANES`] long; every caller
/// passes chunks produced by `chunks_exact_mut(I16_LANES)`.
#[allow(clippy::expect_used)] // Invariant: callers pass `chunks_exact_mut` chunks.
fn wide_array_mut<T>(chunk: &mut [T]) -> &mut [T; I16_LANES] {
    chunk
        .try_into()
        .expect("chunks_exact_mut yields i16-lane-width chunks")
}

impl<B: VectorBackend> Backend for B {
    const PREFERS_PADDED_INPUT: bool = true;

    /// Applies one broadcast activation and handles any partial row elementwise.
    #[inline]
    fn madd_i8_row(accumulation: &mut [i32], row: &[u8], value: i32) {
        debug_assert_eq!(accumulation.len(), row.len());
        let factor = Self::splat_i32(value);
        let mut targets = accumulation.chunks_exact_mut(LANES);
        let mut weights = row.chunks_exact(LANES);
        for (target, weight) in (&mut targets).zip(&mut weights) {
            let target = lane_array_mut(target);
            let sum = Self::add_i32(
                Self::load_i32(target),
                Self::mul_i32(Self::widen_i8_i32(*lane_array(weight)), factor),
            );
            Self::store_i32(target, sum);
        }
        for (target, &weight) in targets.into_remainder().iter_mut().zip(weights.remainder()) {
            *target = target.wrapping_add(i32::from(weight as i8).wrapping_mul(value));
        }
    }

    /// Reduces wrapping lane sums before folding in the partial vector.
    #[inline]
    fn dot_i8_row(row: &[u8], input: &[i32]) -> i32 {
        debug_assert_eq!(row.len(), input.len());
        let mut partial = Self::splat_i32(0);
        let mut weights = row.chunks_exact(LANES);
        let mut values = input.chunks_exact(LANES);
        for (weight, value) in (&mut weights).zip(&mut values) {
            partial = Self::add_i32(
                partial,
                Self::mul_i32(
                    Self::widen_i8_i32(*lane_array(weight)),
                    Self::load_i32(lane_array(value)),
                ),
            );
        }
        let mut sum = reduce_add_i32::<Self>(partial);
        for (&weight, &value) in weights.remainder().iter().zip(values.remainder()) {
            sum = sum.wrapping_add(i32::from(weight as i8).wrapping_mul(value));
        }
        sum
    }

    /// Clamps both vectors before forming and downscaling the products.
    #[inline]
    fn clipped_products_into(low: &[i32], high: &[i32], output: &mut [i32]) {
        debug_assert_eq!(low.len(), high.len());
        debug_assert_eq!(low.len(), output.len());
        let zero = Self::splat_i32(0);
        let ceiling = Self::splat_i32(255);
        let mut targets = output.chunks_exact_mut(LANES);
        let mut lows = low.chunks_exact(LANES);
        let mut highs = high.chunks_exact(LANES);
        for ((target, low_chunk), high_chunk) in (&mut targets).zip(&mut lows).zip(&mut highs) {
            let left = Self::max_i32(
                Self::min_i32(Self::load_i32(lane_array(low_chunk)), ceiling),
                zero,
            );
            let right = Self::max_i32(
                Self::min_i32(Self::load_i32(lane_array(high_chunk)), ceiling),
                zero,
            );
            // Both factors are clamped to `0..=255`, so the pairwise
            // multiply-accumulate on a zero accumulator equals the plain
            // wrapping 32-bit product.
            Self::store_i32(
                lane_array_mut(target),
                Self::shift_right_9_i32(Self::madd_pairs_i16_i32(zero, left, right)),
            );
        }
        for ((target, &low_value), &high_value) in targets
            .into_remainder()
            .iter_mut()
            .zip(lows.remainder())
            .zip(highs.remainder())
        {
            *target = clipped_product(low_value, high_value);
        }
    }

    /// Emits each nonzero lane in ascending order using the backend mask.
    #[inline]
    fn nonzero_indices_into(values: &[i32], indices: &mut [u16]) -> usize {
        // Whole-vector and remainder indices both fit `u16` under this bound.
        assert!(
            values.len() <= usize::from(u16::MAX) + 1,
            "nonzero index scan supports at most 65,536 lanes"
        );
        debug_assert!(indices.len() >= values.len());
        let mut count = 0;
        let mut chunks = values.chunks_exact(LANES);
        for (chunk_index, chunk) in (&mut chunks).enumerate() {
            let base = chunk_index * LANES;
            let mut mask = Self::nonzero_mask_i32(Self::load_i32(lane_array(chunk)));
            while mask != 0 {
                indices[count] = (base + mask.trailing_zeros() as usize) as u16;
                count += 1;
                mask &= mask - 1;
            }
        }
        let base = values.len() - chunks.remainder().len();
        for (offset, &value) in chunks.remainder().iter().enumerate() {
            if value != 0 {
                indices[count] = (base + offset) as u16;
                count += 1;
            }
        }
        count
    }

    /// Sign-extends weights before adding them to each word vector.
    #[inline]
    fn acc16_add_i8_row(accumulation: &mut [i16], row: &[u8]) {
        debug_assert_eq!(accumulation.len(), row.len());
        let mut targets = accumulation.chunks_exact_mut(I16_LANES);
        let mut weights = row.chunks_exact(I16_LANES);
        for (target, weight) in (&mut targets).zip(&mut weights) {
            let target = wide_array_mut(target);
            let sum = Self::add_i16(
                Self::load_i16(target),
                Self::widen_i8_i16(wide_array(weight)),
            );
            Self::store_i16(target, sum);
        }
        for (target, &weight) in targets.into_remainder().iter_mut().zip(weights.remainder()) {
            *target = target.wrapping_add(i16::from(weight as i8));
        }
    }

    /// Applies both additions while each accumulator chunk is live.
    #[inline]
    fn acc16_add_i8_row_pair(accumulation: &mut [i16], first: &[u8], second: &[u8]) {
        debug_assert_eq!(accumulation.len(), first.len());
        debug_assert_eq!(accumulation.len(), second.len());
        let mut targets = accumulation.chunks_exact_mut(I16_LANES);
        let mut first_weights = first.chunks_exact(I16_LANES);
        let mut second_weights = second.chunks_exact(I16_LANES);
        for ((target, first_weight), second_weight) in (&mut targets)
            .zip(&mut first_weights)
            .zip(&mut second_weights)
        {
            let target = wide_array_mut(target);
            let once = Self::add_i16(
                Self::load_i16(target),
                Self::widen_i8_i16(wide_array(first_weight)),
            );
            let twice = Self::add_i16(once, Self::widen_i8_i16(wide_array(second_weight)));
            Self::store_i16(target, twice);
        }
        for ((target, &first_weight), &second_weight) in targets
            .into_remainder()
            .iter_mut()
            .zip(first_weights.remainder())
            .zip(second_weights.remainder())
        {
            *target = target
                .wrapping_add(i16::from(first_weight as i8))
                .wrapping_add(i16::from(second_weight as i8));
        }
    }

    /// Sign-extends weights before subtracting them from each word vector.
    #[inline]
    fn acc16_sub_i8_row(accumulation: &mut [i16], row: &[u8]) {
        debug_assert_eq!(accumulation.len(), row.len());
        let mut targets = accumulation.chunks_exact_mut(I16_LANES);
        let mut weights = row.chunks_exact(I16_LANES);
        for (target, weight) in (&mut targets).zip(&mut weights) {
            let target = wide_array_mut(target);
            let difference = Self::sub_i16(
                Self::load_i16(target),
                Self::widen_i8_i16(wide_array(weight)),
            );
            Self::store_i16(target, difference);
        }
        for (target, &weight) in targets.into_remainder().iter_mut().zip(weights.remainder()) {
            *target = target.wrapping_sub(i16::from(weight as i8));
        }
    }

    /// Applies both subtractions while each accumulator chunk is live.
    #[inline]
    fn acc16_sub_i8_row_pair(accumulation: &mut [i16], first: &[u8], second: &[u8]) {
        debug_assert_eq!(accumulation.len(), first.len());
        debug_assert_eq!(accumulation.len(), second.len());
        let mut targets = accumulation.chunks_exact_mut(I16_LANES);
        let mut first_weights = first.chunks_exact(I16_LANES);
        let mut second_weights = second.chunks_exact(I16_LANES);
        for ((target, first_weight), second_weight) in (&mut targets)
            .zip(&mut first_weights)
            .zip(&mut second_weights)
        {
            let target = wide_array_mut(target);
            let once = Self::sub_i16(
                Self::load_i16(target),
                Self::widen_i8_i16(wide_array(first_weight)),
            );
            let twice = Self::sub_i16(once, Self::widen_i8_i16(wide_array(second_weight)));
            Self::store_i16(target, twice);
        }
        for ((target, &first_weight), &second_weight) in targets
            .into_remainder()
            .iter_mut()
            .zip(first_weights.remainder())
            .zip(second_weights.remainder())
        {
            *target = target
                .wrapping_sub(i16::from(first_weight as i8))
                .wrapping_sub(i16::from(second_weight as i8));
        }
    }

    /// Adds accumulator and weight vectors without widening.
    #[inline]
    fn acc16_add_i16_row(accumulation: &mut [i16], row: &[i16]) {
        debug_assert_eq!(accumulation.len(), row.len());
        let mut targets = accumulation.chunks_exact_mut(I16_LANES);
        let mut weights = row.chunks_exact(I16_LANES);
        for (target, weight) in (&mut targets).zip(&mut weights) {
            let target = wide_array_mut(target);
            let sum = Self::add_i16(Self::load_i16(target), Self::load_i16(wide_array(weight)));
            Self::store_i16(target, sum);
        }
        for (target, &weight) in targets.into_remainder().iter_mut().zip(weights.remainder()) {
            *target = target.wrapping_add(weight);
        }
    }

    /// Subtracts weight vectors from the accumulator without widening.
    #[inline]
    fn acc16_sub_i16_row(accumulation: &mut [i16], row: &[i16]) {
        debug_assert_eq!(accumulation.len(), row.len());
        let mut targets = accumulation.chunks_exact_mut(I16_LANES);
        let mut weights = row.chunks_exact(I16_LANES);
        for (target, weight) in (&mut targets).zip(&mut weights) {
            let target = wide_array_mut(target);
            let difference =
                Self::sub_i16(Self::load_i16(target), Self::load_i16(wide_array(weight)));
            Self::store_i16(target, difference);
        }
        for (target, &weight) in targets.into_remainder().iter_mut().zip(weights.remainder()) {
            *target = target.wrapping_sub(weight);
        }
    }

    /// Applies the move and optional capture to each copied parent vector.
    #[inline]
    fn acc16_write_i16_delta(
        child: &mut [i16],
        parent: &[i16],
        removed: &[i16],
        added: &[i16],
        captured: Option<&[i16]>,
    ) {
        debug_assert_eq!(child.len(), parent.len());
        debug_assert_eq!(child.len(), removed.len());
        debug_assert_eq!(child.len(), added.len());
        debug_assert!(captured.map_or(true, |weights| weights.len() == child.len()));
        let mut targets = child.chunks_exact_mut(I16_LANES);
        let mut sources = parent.chunks_exact(I16_LANES);
        let mut removed_rows = removed.chunks_exact(I16_LANES);
        let mut added_rows = added.chunks_exact(I16_LANES);
        if let Some(captured) = captured {
            let mut captured_rows = captured.chunks_exact(I16_LANES);
            for ((((target, source), removed_row), added_row), captured_row) in (&mut targets)
                .zip(&mut sources)
                .zip(&mut removed_rows)
                .zip(&mut added_rows)
                .zip(&mut captured_rows)
            {
                let value = Self::sub_i16(
                    Self::add_i16(
                        Self::sub_i16(
                            Self::load_i16(wide_array(source)),
                            Self::load_i16(wide_array(removed_row)),
                        ),
                        Self::load_i16(wide_array(added_row)),
                    ),
                    Self::load_i16(wide_array(captured_row)),
                );
                Self::store_i16(wide_array_mut(target), value);
            }
            for ((((target, &source), &removed_weight), &added_weight), &captured_weight) in targets
                .into_remainder()
                .iter_mut()
                .zip(sources.remainder())
                .zip(removed_rows.remainder())
                .zip(added_rows.remainder())
                .zip(captured_rows.remainder())
            {
                *target = source
                    .wrapping_sub(removed_weight)
                    .wrapping_add(added_weight)
                    .wrapping_sub(captured_weight);
            }
        } else {
            for (((target, source), removed_row), added_row) in (&mut targets)
                .zip(&mut sources)
                .zip(&mut removed_rows)
                .zip(&mut added_rows)
            {
                let value = Self::add_i16(
                    Self::sub_i16(
                        Self::load_i16(wide_array(source)),
                        Self::load_i16(wide_array(removed_row)),
                    ),
                    Self::load_i16(wide_array(added_row)),
                );
                Self::store_i16(wide_array_mut(target), value);
            }
            for (((target, &source), &removed_weight), &added_weight) in targets
                .into_remainder()
                .iter_mut()
                .zip(sources.remainder())
                .zip(removed_rows.remainder())
                .zip(added_rows.remainder())
            {
                *target = source
                    .wrapping_sub(removed_weight)
                    .wrapping_add(added_weight);
            }
        }
    }

    /// Widens and combines the source sums before clipping and packing bytes.
    #[inline]
    fn acc16_combined_clipped_bytes_into(
        psq_low: &[i16],
        threat_low: &[i16],
        psq_high: &[i16],
        threat_high: &[i16],
        output: &mut [u8],
    ) {
        debug_assert_eq!(psq_low.len(), threat_low.len());
        debug_assert_eq!(psq_low.len(), psq_high.len());
        debug_assert_eq!(psq_low.len(), threat_high.len());
        debug_assert_eq!(psq_low.len(), output.len());
        let zero = Self::splat_i32(0);
        let ceiling = Self::splat_i32(255);
        let mut targets = output.chunks_exact_mut(LANES);
        let mut psq_lows = psq_low.chunks_exact(LANES);
        let mut threat_lows = threat_low.chunks_exact(LANES);
        let mut psq_highs = psq_high.chunks_exact(LANES);
        let mut threat_highs = threat_high.chunks_exact(LANES);
        for ((((target, psq_low_chunk), threat_low_chunk), psq_high_chunk), threat_high_chunk) in
            (&mut targets)
                .zip(&mut psq_lows)
                .zip(&mut threat_lows)
                .zip(&mut psq_highs)
                .zip(&mut threat_highs)
        {
            let low_sum = Self::add_i32(
                Self::widen_i16_i32(lane_array(psq_low_chunk)),
                Self::widen_i16_i32(lane_array(threat_low_chunk)),
            );
            let high_sum = Self::add_i32(
                Self::widen_i16_i32(lane_array(psq_high_chunk)),
                Self::widen_i16_i32(lane_array(threat_high_chunk)),
            );
            let left = Self::max_i32(Self::min_i32(low_sum, ceiling), zero);
            let right = Self::max_i32(Self::min_i32(high_sum, ceiling), zero);
            // As in the `i32` body: clamped factors make the pairwise
            // multiply-accumulate the plain product, at most 127 once shifted.
            let product = Self::shift_right_9_i32(Self::madd_pairs_i16_i32(zero, left, right));
            Self::narrow_i32_u8_into(product, lane_array_mut(target));
        }
        for (
            (((target, &psq_low_value), &threat_low_value), &psq_high_value),
            &threat_high_value,
        ) in targets
            .into_remainder()
            .iter_mut()
            .zip(psq_lows.remainder())
            .zip(threat_lows.remainder())
            .zip(psq_highs.remainder())
            .zip(threat_highs.remainder())
        {
            *target = clipped_product(
                i32::from(psq_low_value).wrapping_add(i32::from(threat_low_value)),
                i32::from(psq_high_value).wrapping_add(i32::from(threat_high_value)),
            ) as u8;
        }
    }

    /// Small dense layers have few enough quads to broadcast every input
    /// group. This also handles a 32-byte input on a 64-byte backend.
    #[inline]
    fn dense_quads_into<const N: usize>(output: &mut [i32; N], activations: &[u8], weights: &[u8]) {
        assert!(matches!(N, 16 | 32));
        debug_assert_eq!(activations.len() % 4, 0);
        debug_assert_eq!(weights.len(), activations.len() * N);
        debug_assert!(activations.iter().all(|&x| x <= 127));
        // The small network's first layer fits in one AVX-512 register.
        // Break its chain of 32 dependent dot products into four. Biases
        // enter once, and wrapping addition permits regrouping the sums.
        if N == LANES && activations.len() == 128 {
            let mut partial = [Self::splat_i32(0); 4];
            partial[0] = Self::load_i32(lane_array(output));
            for (inputs, rows) in activations
                .chunks_exact(16)
                .zip(weights.chunks_exact(16 * N))
            {
                for ((sum, quad), row) in partial
                    .iter_mut()
                    .zip(inputs.chunks_exact(4))
                    .zip(rows.chunks_exact(QUAD_LANE_BYTES))
                {
                    let packed =
                        Self::splat_i32(i32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
                    *sum =
                        Self::dot_u8_i8_quads(*sum, packed, Self::load_u8_quads(quad_array(row)));
                }
            }
            let [a, b, c, d] = partial;
            let total = Self::add_i32(Self::add_i32(a, b), Self::add_i32(c, d));
            Self::store_i32(lane_array_mut(output), total);
            return;
        }
        let mut sums = [Self::splat_i32(0); QUAD_OUTPUTS / LANES];
        let sums = &mut sums[..N / LANES];
        for (sum, chunk) in sums.iter_mut().zip(output.chunks_exact(LANES)) {
            *sum = Self::load_i32(lane_array(chunk));
        }
        for (quad, block) in activations.chunks_exact(4).zip(weights.chunks_exact(4 * N)) {
            let packed = Self::splat_i32(i32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
            for (sum, row) in sums.iter_mut().zip(block.chunks_exact(QUAD_LANE_BYTES)) {
                *sum = Self::dot_u8_i8_quads(*sum, packed, Self::load_u8_quads(quad_array(row)));
            }
        }
        for (sum, chunk) in sums.iter().zip(output.chunks_exact_mut(LANES)) {
            Self::store_i32(lane_array_mut(chunk), *sum);
        }
    }

    /// Broadcasts only nonzero quads into the wide FC0 sums.
    #[inline]
    fn fc0_quads_into(output: &mut [i32; QUAD_OUTPUTS], activations: &[u8], weights: &[u8]) {
        /// Sum registers covering the FC0 outputs.
        const VECTORS: usize = QUAD_OUTPUTS / LANES;
        /// Weight bytes owned by one activation quad.
        const ROW: usize = QUAD_OUTPUTS * 4;
        debug_assert_eq!(activations.len() % 4, 0);
        debug_assert_eq!(weights.len(), activations.len() * QUAD_OUTPUTS);
        debug_assert!(activations.iter().all(|&activation| activation <= 127));
        let mut sums = [Self::splat_i32(0); VECTORS];
        for (sum, chunk) in sums.iter_mut().zip(output.chunks_exact(LANES)) {
            *sum = Self::load_i32(lane_array(chunk));
        }
        let mut blocks = activations.chunks_exact(QUAD_LANE_BYTES);
        let mut block_rows = weights.chunks_exact(LANES * ROW);
        for (block, rows) in (&mut blocks).zip(&mut block_rows) {
            let mut mask = Self::nonzero_mask_i32(Self::load_u8_quads(quad_array(block)));
            while mask != 0 {
                let quad = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let first = 4 * quad;
                let packed = Self::splat_i32(i32::from_le_bytes([
                    block[first],
                    block[first + 1],
                    block[first + 2],
                    block[first + 3],
                ]));
                let row = &rows[quad * ROW..(quad + 1) * ROW];
                for (sum, weights) in sums.iter_mut().zip(row.chunks_exact(QUAD_LANE_BYTES)) {
                    *sum = Self::dot_u8_i8_quads(
                        *sum,
                        packed,
                        Self::load_u8_quads(quad_array(weights)),
                    );
                }
            }
        }
        for (sum, chunk) in sums.iter().zip(output.chunks_exact_mut(LANES)) {
            Self::store_i32(lane_array_mut(chunk), *sum);
        }
        for (quad, row) in blocks
            .remainder()
            .chunks_exact(4)
            .zip(block_rows.remainder().chunks_exact(ROW))
        {
            for (target, weights) in output.iter_mut().zip(row.chunks_exact(4)) {
                for (&activation, &weight) in quad.iter().zip(weights) {
                    *target = target
                        .wrapping_add(i32::from(activation).wrapping_mul(i32::from(weight as i8)));
                }
            }
        }
    }
}
