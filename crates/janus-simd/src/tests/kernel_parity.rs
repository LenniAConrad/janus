//! Shared fixtures compare the chunked kernels with sequential scalar arithmetic.

use super::vector_reference::ScalarLanes;
use super::{
    fill_activations, fill_i16, fill_i32, fill_i8_bytes, Backend, Scalar, KERNEL_LENGTHS,
    QUAD_LENGTHS,
};
use crate::{VectorBackend, I16_LANES, LANES, QUAD_LANE_BYTES, QUAD_OUTPUTS};

/// Keep the seeded hardware fixtures in order, then add the neighbors of the
/// first chunk boundary for both lane widths.
fn row_lengths() -> impl Iterator<Item = usize> {
    let boundaries = [
        LANES - 1,
        LANES,
        LANES + 1,
        I16_LANES - 1,
        I16_LANES,
        I16_LANES + 1,
    ];
    KERNEL_LENGTHS.into_iter().chain(
        boundaries
            .into_iter()
            .filter(|length| !KERNEL_LENGTHS.contains(length)),
    )
}

/// Keep the seeded hardware fixtures, adding the quad counts immediately before,
/// at, and after one scan block where needed.
fn fc0_lengths() -> impl Iterator<Item = usize> {
    let boundaries = [QUAD_LANE_BYTES - 4, QUAD_LANE_BYTES, QUAD_LANE_BYTES + 4];
    QUAD_LENGTHS.into_iter().chain(
        boundaries
            .into_iter()
            .filter(|length| !QUAD_LENGTHS.contains(length)),
    )
}

/// `ScalarLanes` receives `Backend` through the same blanket implementation
/// as the intrinsic backends. `Scalar` implements `Backend` separately.
#[test]
fn chunked_kernels_match_scalar_through_the_lane_model() {
    assert_madd_parity::<ScalarLanes>();
    assert_dot_parity::<ScalarLanes>();
    assert_clipped_product_parity::<ScalarLanes>();
    assert_nonzero_index_parity::<ScalarLanes>();
    assert_fc0_quad_parity::<ScalarLanes>();
    assert_acc16_row_parity::<ScalarLanes>();
    assert_acc16_delta_parity::<ScalarLanes>();
    assert_acc16_combined_clipped_bytes_parity::<ScalarLanes>();
}

/// Applies one 16-bit kernel through both backends to copies of
/// `accumulation` and requires identical lanes.
fn assert_acc16_parity(
    name: &str,
    accumulation: &[i16],
    scalar_kernel: impl Fn(&mut [i16]),
    vector_kernel: impl Fn(&mut [i16]),
) {
    let mut scalar_out = accumulation.to_vec();
    scalar_kernel(&mut scalar_out);
    let mut vector_out = accumulation.to_vec();
    vector_kernel(&mut vector_out);
    assert_eq!(
        scalar_out,
        vector_out,
        "{name}, length {}",
        accumulation.len()
    );
}

/// Compares full-range wrapping multiply-adds, including extreme multipliers.
pub(super) fn assert_madd_parity<B: VectorBackend>() {
    let mut state = 0xabcd_ef01_2345_6789_u64;
    for length in row_lengths() {
        let mut row = vec![0_u8; length];
        let mut accumulation = vec![0_i32; length];
        fill_i8_bytes(&mut state, &mut row);
        fill_i32(&mut state, &mut accumulation);
        for value in [i32::MIN, -127, -1, 0, 1, 126, 127, i32::MAX] {
            let mut scalar_out = accumulation.clone();
            Scalar::madd_i8_row(&mut scalar_out, &row, value);
            let mut vector_out = accumulation.clone();
            B::madd_i8_row(&mut vector_out, &row, value);
            assert_eq!(
                scalar_out, vector_out,
                "madd_i8_row, length {length}, value {value}"
            );
        }
    }
}

/// Compares the wrapping vector reduction with sequential dot products.
pub(super) fn assert_dot_parity<B: VectorBackend>() {
    let mut state = 0x0102_0304_0506_0708_u64;
    for length in row_lengths() {
        let mut row = vec![0_u8; length];
        let mut input = vec![0_i32; length];
        fill_i8_bytes(&mut state, &mut row);
        fill_i32(&mut state, &mut input);
        assert_eq!(
            Scalar::dot_i8_row(&row, &input),
            B::dot_i8_row(&row, &input),
            "dot_i8_row, length {length}"
        );
    }
}

/// Compares clipped products for values inside and outside the clamp range.
pub(super) fn assert_clipped_product_parity<B: VectorBackend>() {
    let mut state = 0x8899_aabb_ccdd_eeff_u64;
    for length in row_lengths() {
        let mut low = vec![0_i32; length];
        let mut high = vec![0_i32; length];
        fill_i32(&mut state, &mut low);
        fill_i32(&mut state, &mut high);

        let mut scalar_out = vec![0_i32; length];
        Scalar::clipped_products_into(&low, &high, &mut scalar_out);
        let mut vector_out = vec![0_i32; length];
        B::clipped_products_into(&low, &high, &mut vector_out);
        assert_eq!(scalar_out, vector_out, "clipped_products, length {length}");
    }
}

/// Compares scan counts and index order at empty, full, and mixed densities.
pub(super) fn assert_nonzero_index_parity<B: VectorBackend>() {
    let mut indices_scalar = [0_u16; 512];
    let mut indices_vector = [0_u16; 512];

    let all_zero = [0_i32; 512];
    assert_eq!(
        Scalar::nonzero_indices_into(&all_zero, &mut indices_scalar),
        B::nonzero_indices_into(&all_zero, &mut indices_vector),
        "all-zero count"
    );
    assert_eq!(indices_scalar, indices_vector, "all-zero indices");

    let all_nonzero = [i32::MIN; 512];
    assert_eq!(
        Scalar::nonzero_indices_into(&all_nonzero, &mut indices_scalar),
        B::nonzero_indices_into(&all_nonzero, &mut indices_vector),
        "all-nonzero count"
    );
    assert_eq!(indices_scalar, indices_vector, "all-nonzero indices");

    for lane in [0, 1, LANES - 1, LANES, 2 * LANES + 3, 255, 511] {
        let mut single = [0_i32; 512];
        single[lane] = -1;
        indices_scalar.fill(0);
        indices_vector.fill(0);
        assert_eq!(
            Scalar::nonzero_indices_into(&single, &mut indices_scalar),
            B::nonzero_indices_into(&single, &mut indices_vector),
            "single lane {lane} count"
        );
        assert_eq!(indices_scalar, indices_vector, "single lane {lane} indices");
    }

    let mut state = 0x4528_21e6_38d0_1377_u64;
    for length in row_lengths() {
        let mut values = vec![0_i32; length];
        fill_i32(&mut state, &mut values);
        for value in values.iter_mut().skip(2).step_by(3) {
            *value = 0;
        }
        let mut scalar_out = vec![0_u16; length];
        let mut vector_out = vec![0_u16; length];
        assert_eq!(
            Scalar::nonzero_indices_into(&values, &mut scalar_out),
            B::nonzero_indices_into(&values, &mut vector_out),
            "mixed density count, length {length}"
        );
        assert_eq!(scalar_out, vector_out, "mixed density, length {length}");
    }
}

/// Compares sparse and fully active quads with signed byte weights.
pub(super) fn assert_fc0_quad_parity<B: VectorBackend>() {
    assert_dense_quads::<B, 16>();
    assert_dense_quads::<B, 32>();
    let mut state = 0xbb67_ae85_84ca_a73b_u64;
    for length in fc0_lengths() {
        let mut activations = vec![0_u8; length];
        fill_activations(&mut state, &mut activations);
        let mut weights = vec![0_u8; length * QUAD_OUTPUTS];
        fill_i8_bytes(&mut state, &mut weights);
        let mut seed = [0_i32; QUAD_OUTPUTS];
        fill_i32(&mut state, &mut seed);
        let mut scalar_out = seed;
        Scalar::fc0_quads_into(&mut scalar_out, &activations, &weights);
        let mut vector_out = seed;
        B::fc0_quads_into(&mut vector_out, &activations, &weights);
        assert_eq!(scalar_out, vector_out, "fc0_quads, length {length}");
        let full = vec![127_u8; length];
        let mut scalar_out = seed;
        Scalar::fc0_quads_into(&mut scalar_out, &full, &weights);
        let mut vector_out = seed;
        B::fc0_quads_into(&mut vector_out, &full, &weights);
        assert_eq!(scalar_out, vector_out, "fc0_quads at 127, length {length}");
    }
}

/// Compares the wrapping single-row and paired-row accumulator kernels.
pub(super) fn assert_acc16_row_parity<B: VectorBackend>() {
    let mut state = 0x7a5e_11ce_3b0d_9f21_u64;
    for length in row_lengths() {
        let mut first = vec![0_u8; length];
        let mut second = vec![0_u8; length];
        let mut wide_row = vec![0_i16; length];
        let mut accumulation = vec![0_i16; length];
        fill_i8_bytes(&mut state, &mut first);
        fill_i8_bytes(&mut state, &mut second);
        fill_i16(&mut state, &mut wide_row);
        fill_i16(&mut state, &mut accumulation);
        assert_acc16_parity(
            "acc16_add_i8_row",
            &accumulation,
            |target| Scalar::acc16_add_i8_row(target, &first),
            |target| B::acc16_add_i8_row(target, &first),
        );
        assert_acc16_parity(
            "acc16_sub_i8_row",
            &accumulation,
            |target| Scalar::acc16_sub_i8_row(target, &first),
            |target| B::acc16_sub_i8_row(target, &first),
        );
        assert_acc16_parity(
            "acc16_add_i8_row_pair",
            &accumulation,
            |target| Scalar::acc16_add_i8_row_pair(target, &first, &second),
            |target| B::acc16_add_i8_row_pair(target, &first, &second),
        );
        assert_acc16_parity(
            "acc16_sub_i8_row_pair",
            &accumulation,
            |target| Scalar::acc16_sub_i8_row_pair(target, &first, &second),
            |target| B::acc16_sub_i8_row_pair(target, &first, &second),
        );
        assert_acc16_parity(
            "acc16_add_i16_row",
            &accumulation,
            |target| Scalar::acc16_add_i16_row(target, &wide_row),
            |target| B::acc16_add_i16_row(target, &wide_row),
        );
        assert_acc16_parity(
            "acc16_sub_i16_row",
            &accumulation,
            |target| Scalar::acc16_sub_i16_row(target, &wide_row),
            |target| B::acc16_sub_i16_row(target, &wide_row),
        );
    }
}

/// Compares fused accumulator deltas with and without a capture row.
pub(super) fn assert_acc16_delta_parity<B: VectorBackend>() {
    let mut state = 0x6b8b_4567_327b_23c6_u64;
    for length in row_lengths() {
        let mut parent = vec![0_i16; length];
        let mut removed = vec![0_i16; length];
        let mut added = vec![0_i16; length];
        let mut captured = vec![0_i16; length];
        fill_i16(&mut state, &mut parent);
        fill_i16(&mut state, &mut removed);
        fill_i16(&mut state, &mut added);
        fill_i16(&mut state, &mut captured);
        for capture in [None, Some(captured.as_slice())] {
            let mut scalar_out = vec![0_i16; length];
            Scalar::acc16_write_i16_delta(&mut scalar_out, &parent, &removed, &added, capture);
            let mut vector_out = vec![0_i16; length];
            B::acc16_write_i16_delta(&mut vector_out, &parent, &removed, &added, capture);
            assert_eq!(
                scalar_out,
                vector_out,
                "acc16_write_i16_delta, length {length}, capture {}",
                capture.is_some()
            );
        }
    }
}

/// Compares widening sums, clipped products, and the final packed bytes.
pub(super) fn assert_acc16_combined_clipped_bytes_parity<B: VectorBackend>() {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    for length in row_lengths() {
        let mut halves = [
            vec![0_i16; length],
            vec![0_i16; length],
            vec![0_i16; length],
            vec![0_i16; length],
        ];
        for half in &mut halves {
            fill_i16(&mut state, half);
        }
        let [psq_low, threat_low, psq_high, threat_high] = &halves;
        let mut scalar_out = vec![0_u8; length];
        Scalar::acc16_combined_clipped_bytes_into(
            psq_low,
            threat_low,
            psq_high,
            threat_high,
            &mut scalar_out,
        );
        let mut vector_out = vec![0_u8; length];
        B::acc16_combined_clipped_bytes_into(
            psq_low,
            threat_low,
            psq_high,
            threat_high,
            &mut vector_out,
        );
        assert_eq!(scalar_out, vector_out, "length {length}");
    }
}

/// Keep the last two padding lanes and full-range initial biases in scope.
fn assert_dense_quads<B: VectorBackend, const N: usize>() {
    let mut state = 0x7c9a_b2e3_16d4_8cf1;
    for length in [0, 4, 28, 32, 64, 128] {
        let mut inputs = vec![0; length];
        let mut weights = vec![0; N * length];
        for trial in 0..16 {
            let mut reference = [0; N];
            fill_activations(&mut state, &mut inputs);
            fill_i8_bytes(&mut state, &mut weights);
            fill_i32(&mut state, &mut reference);
            match trial {
                0 => inputs.fill(0),
                1 => {
                    inputs.fill(127);
                    weights.fill(128);
                    reference.fill(i32::MIN);
                }
                2 => {
                    inputs.fill(127);
                    weights.fill(127);
                    reference.fill(i32::MAX);
                }
                _ if length == 32 => inputs[30..].fill(0),
                _ => {}
            }
            let mut actual = reference;
            Scalar::dense_quads_into(&mut reference, &inputs, &weights);
            B::dense_quads_into(&mut actual, &inputs, &weights);
            assert_eq!(actual, reference, "dense {length} x {N}, trial {trial}");
        }
    }
}
