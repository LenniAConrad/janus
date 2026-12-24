//! Safe sequential oracle and portable backend for the integer kernels.

// Weight bytes preserve their signed encoding. Product bytes are in 0..=127.
#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use super::{clipped_product, Backend, QUAD_OUTPUTS};

/// Uses the reference flat-loop arithmetic on every platform.
// The portable `Active` alias requires public visibility. SIMD builds keep
// the reference here for parity tests and expose their own `Active` type.
#[cfg_attr(
    all(target_arch = "x86_64", target_feature = "avx2"),
    allow(unreachable_pub)
)]
pub struct Scalar;

impl Backend for Scalar {
    /// Accumulates one signed weight row with wrapping multiplication and addition.
    #[inline]
    fn madd_i8_row(accumulation: &mut [i32], row: &[u8], value: i32) {
        debug_assert_eq!(accumulation.len(), row.len());
        for (target, &weight) in accumulation.iter_mut().zip(row) {
            *target = target.wrapping_add(i32::from(weight as i8).wrapping_mul(value));
        }
    }

    /// Reduces signed weight products in sequential order with wrapping addition.
    #[inline]
    fn dot_i8_row(row: &[u8], input: &[i32]) -> i32 {
        debug_assert_eq!(row.len(), input.len());
        let mut sum = 0_i32;
        for (&weight, &value) in row.iter().zip(input) {
            sum = sum.wrapping_add(i32::from(weight as i8).wrapping_mul(value));
        }
        sum
    }

    /// Writes each clipped pairwise product using the scalar reference arithmetic.
    #[inline]
    fn clipped_products_into(low: &[i32], high: &[i32], output: &mut [i32]) {
        debug_assert_eq!(low.len(), high.len());
        debug_assert_eq!(low.len(), output.len());
        for ((target, &low_value), &high_value) in output.iter_mut().zip(low).zip(high) {
            *target = clipped_product(low_value, high_value);
        }
    }

    /// Scans the whole half in ascending order to build the sparse index prefix.
    #[inline]
    fn nonzero_indices_into(values: &[i32], indices: &mut [u16]) -> usize {
        // Every index is below the length, so the `u16` cast is lossless.
        assert!(
            values.len() <= usize::from(u16::MAX) + 1,
            "nonzero index scan supports at most 65,536 lanes"
        );
        debug_assert!(indices.len() >= values.len());
        let mut count = 0;
        for (index, &value) in values.iter().enumerate() {
            if value != 0 {
                indices[count] = index as u16;
                count += 1;
            }
        }
        count
    }

    /// An all-zero quad contributes nothing to any output.
    #[inline]
    #[allow(clippy::expect_used)] // Invariant: chunks_exact(4) yields only four-byte slices.
    fn dense_quads_into<const N: usize>(output: &mut [i32; N], activations: &[u8], weights: &[u8]) {
        assert!(matches!(N, 16 | 32));
        debug_assert_eq!(activations.len() % 4, 0);
        debug_assert_eq!(weights.len(), activations.len() * N);
        debug_assert!(activations.iter().all(|&activation| activation <= 127));
        for (quad, row) in activations.chunks_exact(4).zip(weights.chunks_exact(N * 4)) {
            let quad = <[u8; 4]>::try_from(quad).expect("exact activation quad");
            if quad == [0; 4] {
                continue;
            }
            let [a0, a1, a2, a3] = quad.map(i32::from);
            for (target, weights) in output.iter_mut().zip(row.chunks_exact(4)) {
                let weights = <[u8; 4]>::try_from(weights).expect("exact weight quad");
                let [w0, w1, w2, w3] = weights.map(|weight| i32::from(weight as i8));
                // Four byte products fit in i32. Only the accumulated sum can wrap.
                *target = target.wrapping_add(a0 * w0 + a1 * w1 + a2 * w2 + a3 * w3);
            }
        }
    }

    #[inline]
    fn fc0_quads_into(output: &mut [i32; QUAD_OUTPUTS], activations: &[u8], weights: &[u8]) {
        Self::dense_quads_into(output, activations, weights);
    }

    /// Adds a signed byte row to the word accumulator with wrapping.
    #[inline]
    fn acc16_add_i8_row(accumulation: &mut [i16], row: &[u8]) {
        debug_assert_eq!(accumulation.len(), row.len());
        for (target, &weight) in accumulation.iter_mut().zip(row) {
            *target = target.wrapping_add(i16::from(weight as i8));
        }
    }

    /// Adds both signed byte rows in a single accumulator traversal.
    #[inline]
    fn acc16_add_i8_row_pair(accumulation: &mut [i16], first: &[u8], second: &[u8]) {
        debug_assert_eq!(accumulation.len(), first.len());
        debug_assert_eq!(accumulation.len(), second.len());
        for ((target, &first_weight), &second_weight) in
            accumulation.iter_mut().zip(first).zip(second)
        {
            *target = target
                .wrapping_add(i16::from(first_weight as i8))
                .wrapping_add(i16::from(second_weight as i8));
        }
    }

    /// Subtracts a signed byte row from the word accumulator with wrapping.
    #[inline]
    fn acc16_sub_i8_row(accumulation: &mut [i16], row: &[u8]) {
        debug_assert_eq!(accumulation.len(), row.len());
        for (target, &weight) in accumulation.iter_mut().zip(row) {
            *target = target.wrapping_sub(i16::from(weight as i8));
        }
    }

    /// Subtracts both signed byte rows in a single accumulator traversal.
    #[inline]
    fn acc16_sub_i8_row_pair(accumulation: &mut [i16], first: &[u8], second: &[u8]) {
        debug_assert_eq!(accumulation.len(), first.len());
        debug_assert_eq!(accumulation.len(), second.len());
        for ((target, &first_weight), &second_weight) in
            accumulation.iter_mut().zip(first).zip(second)
        {
            *target = target
                .wrapping_sub(i16::from(first_weight as i8))
                .wrapping_sub(i16::from(second_weight as i8));
        }
    }

    /// Adds a word row directly to the wrapping accumulator.
    #[inline]
    fn acc16_add_i16_row(accumulation: &mut [i16], row: &[i16]) {
        debug_assert_eq!(accumulation.len(), row.len());
        for (target, &weight) in accumulation.iter_mut().zip(row) {
            *target = target.wrapping_add(weight);
        }
    }

    /// Subtracts a word row directly from the wrapping accumulator.
    #[inline]
    fn acc16_sub_i16_row(accumulation: &mut [i16], row: &[i16]) {
        debug_assert_eq!(accumulation.len(), row.len());
        for (target, &weight) in accumulation.iter_mut().zip(row) {
            *target = target.wrapping_sub(weight);
        }
    }

    /// Writes the child from its parent and the optional capture delta.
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
        if let Some(captured) = captured {
            for ((((target, &source), &removed_weight), &added_weight), &captured_weight) in child
                .iter_mut()
                .zip(parent)
                .zip(removed)
                .zip(added)
                .zip(captured)
            {
                *target = source
                    .wrapping_sub(removed_weight)
                    .wrapping_add(added_weight)
                    .wrapping_sub(captured_weight);
            }
        } else {
            for (((target, &source), &removed_weight), &added_weight) in
                child.iter_mut().zip(parent).zip(removed).zip(added)
            {
                *target = source
                    .wrapping_sub(removed_weight)
                    .wrapping_add(added_weight);
            }
        }
    }

    /// Combines both accumulators before clamping and writing each product byte.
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
        for (
            (((target, &psq_low_value), &threat_low_value), &psq_high_value),
            &threat_high_value,
        ) in output
            .iter_mut()
            .zip(psq_low)
            .zip(threat_low)
            .zip(psq_high)
            .zip(threat_high)
        {
            // Saturation only changes sums outside 0..=255, where the clamp
            // already fixes the result. The largest product is 255² = 65,025.
            let low = psq_low_value.saturating_add(threat_low_value).clamp(0, 255) as u16;
            let high = psq_high_value
                .saturating_add(threat_high_value)
                .clamp(0, 255) as u16;
            *target = ((low * high) >> 9) as u8;
        }
    }
}
