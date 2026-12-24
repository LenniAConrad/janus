//! Exact-output checks for the reference and each compiled vector tier.

// Invariant: fixture generators and reference checks convert only bounded inputs.
#![allow(clippy::unwrap_used)]
// Test inputs deliberately truncate random words to the width under test.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

mod kernel_parity;
mod vector_reference;

/// Number of i32 lanes modeled when the build has no hardware vector backend.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub(super) const MODEL_LANES: usize = 8;

use super::scalar::Scalar;
use super::Backend;
use super::QUAD_OUTPUTS;

/// The reported backend name must agree with the compiled kernel width.
///
/// `ACTIVE_BACKEND_NAME` is what `janus --version` and the UCI identity
/// block publish, and throughput numbers are attributed by it. Its cfg
/// arms are written separately from the `Active` and `LANES` arms, so
/// this ties the published name to the register width the chunked
/// kernels actually use: sixteen lanes for every AVX-512 name, eight for
/// `avx2`, and no vector vocabulary at all for `scalar`.
#[test]
fn active_backend_name_matches_compiled_lane_width() {
    assert_eq!(
        super::Active::PREFERS_PADDED_INPUT,
        super::ACTIVE_BACKEND_NAME != "scalar"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        let expected = match super::LANES {
            16 => "avx512",
            8 => "avx2",
            other => panic!("unexpected vector width {other}"),
        };
        assert!(
            super::ACTIVE_BACKEND_NAME.starts_with(expected),
            "{} does not describe a {}-lane build",
            super::ACTIVE_BACKEND_NAME,
            super::LANES
        );
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    assert_eq!(super::ACTIVE_BACKEND_NAME, "scalar");
}

/// Deterministic 64-bit linear congruential generator for test inputs.
///
/// Knuth's MMIX multiplier keeps the sequence fixed across platforms
/// without any external randomness.
fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

/// Fills a buffer with full-range `u8` weight bytes.
///
/// The first bytes cycle through the signed extremes so saturation
/// boundaries are always covered before the LCG tail.
fn fill_i8_bytes(state: &mut u64, buffer: &mut [u8]) {
    const EDGES: [u8; 6] = [0x80, 0x7f, 0xff, 0x00, 0x01, 0xfe];
    for (index, value) in buffer.iter_mut().enumerate() {
        *value = if index < EDGES.len() {
            EDGES[index]
        } else {
            (lcg(state) >> 32) as u8
        };
    }
}

/// Fills a buffer with full-range `i16` weights including the extremes.
fn fill_i16(state: &mut u64, buffer: &mut [i16]) {
    const EDGES: [i16; 6] = [i16::MIN, i16::MAX, -1, 0, 1, -256];
    for (index, value) in buffer.iter_mut().enumerate() {
        *value = if index < EDGES.len() {
            EDGES[index]
        } else {
            (lcg(state) >> 32) as i16
        };
    }
}

/// Fills a buffer with `i32` values spanning clamp and wrap boundaries.
///
/// The `0x8000_8000` and `0x7fff_7fff` patterns pin the extreme signed
/// 16-bit halves exercised by [`Backend::madd_pairs_i16_i32`],
/// including its wrapped double-overflow lane.
fn fill_i32(state: &mut u64, buffer: &mut [i32]) {
    const EDGES: [i32; 12] = [
        i32::MIN,
        i32::MAX,
        -1,
        0,
        -2_147_450_880, // 0x8000_8000: both halves are i16::MIN.
        2_147_450_879,  // 0x7fff_7fff: both halves are i16::MAX.
        1,
        254,
        255,
        256,
        -255,
        65_536,
    ];
    for (index, value) in buffer.iter_mut().enumerate() {
        *value = if index < EDGES.len() {
            EDGES[index]
        } else {
            (lcg(state) >> 16) as i32
        };
    }
}

/// Empty, short, aligned, and tail-bearing row lengths.
const KERNEL_LENGTHS: [usize; 6] = [0, 5, 8, 32, 62, 1024];

/// Accumulates a signed row in the wide scalar test oracle.
fn add_reference_row(target: &mut [i32], row: &[i16], sign: i32) {
    for (lane, &weight) in target.iter_mut().zip(row) {
        *lane += sign * i32::from(weight);
    }
}

#[test]
fn scalar_backend_reproduces_reference_row_arithmetic() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for length in KERNEL_LENGTHS {
        let mut row = vec![0_u8; length];
        let mut wide_row = vec![0_i16; length];
        let mut accumulation = vec![0_i16; length];
        fill_i8_bytes(&mut state, &mut row);
        fill_i16(&mut state, &mut wide_row);
        fill_i16(&mut state, &mut accumulation);

        let mut expected = widened(&accumulation);
        for (target, &weight) in expected.iter_mut().zip(&row) {
            *target = target.wrapping_add(i32::from(weight as i8));
        }
        let mut actual = accumulation.clone();
        Scalar::acc16_add_i8_row(&mut actual, &row);
        assert_eq!(
            expected
                .into_iter()
                .map(|lane| lane as i16)
                .collect::<Vec<_>>(),
            actual,
            "i8 row addition, length {length}"
        );

        let mut expected = widened(&accumulation);
        for (target, &weight) in expected.iter_mut().zip(&wide_row) {
            *target = target.wrapping_add(i32::from(weight));
        }
        let mut actual = accumulation.clone();
        Scalar::acc16_add_i16_row(&mut actual, &wide_row);
        assert_eq!(
            expected
                .into_iter()
                .map(|lane| lane as i16)
                .collect::<Vec<_>>(),
            actual,
            "i16 row addition, length {length}"
        );
    }
}

/// Fills `activations` with clipped-product-like bytes: about half zero,
/// the rest in `1..=127`, the first quad zero and the second all 127.
fn fill_activations(state: &mut u64, activations: &mut [u8]) {
    for (index, activation) in activations.iter_mut().enumerate() {
        let draw = lcg(state) >> 33;
        *activation = match index {
            0..=3 => 0,
            4..=7 => 127,
            _ if draw % 2 == 0 => 0,
            _ => (draw % 127 + 1) as u8,
        };
    }
}

/// Lengths in activations: empty, one quad, one AVX-512 scan, a scan
/// plus a trailing quad, and one 512-lane perspective half.
const QUAD_LENGTHS: [usize; 5] = [0, 4, 64, 68, 512];

/// Fills a buffer with `i16` values in `-bound..bound`.
fn fill_bounded_i16(state: &mut u64, buffer: &mut [i16], bound: i16) {
    let span = 2 * i64::from(bound);
    for value in buffer.iter_mut() {
        let offset = i64::try_from(lcg(state) >> 33).unwrap() % span;
        *value = i16::try_from(offset - i64::from(bound)).unwrap();
    }
}

/// Widens an `i16` slice to `i32` lane by lane.
fn widened(values: &[i16]) -> Vec<i32> {
    values.iter().map(|&value| i32::from(value)).collect()
}

/// Widens a byte slice to `i32` lane by lane.
fn widened_bytes(values: &[u8]) -> Vec<i32> {
    values.iter().map(|&value| i32::from(value)).collect()
}

/// The 16-bit accumulator kernels equal the `i32` kernels whenever no
/// lane leaves the `i16` range, which is what makes the incremental
/// slots' narrower storage output-identical in practice: the bench and
/// search corpora keep every lane far inside it.
#[test]
fn acc16_kernels_equal_the_i32_kernels_inside_the_i16_range() {
    let mut state = 0x3c6e_f372_fe94_f82b_u64;
    for length in KERNEL_LENGTHS {
        let mut accumulation = vec![0_i16; length];
        let mut first = vec![0_u8; length];
        let mut second = vec![0_u8; length];
        let mut rows = [
            vec![0_i16; length],
            vec![0_i16; length],
            vec![0_i16; length],
        ];
        fill_bounded_i16(&mut state, &mut accumulation, 8_192);
        fill_i8_bytes(&mut state, &mut first);
        fill_i8_bytes(&mut state, &mut second);
        for row in &mut rows {
            fill_bounded_i16(&mut state, row, 4_096);
        }
        let wide = widened(&accumulation);

        let mut narrow = accumulation.clone();
        Scalar::acc16_add_i8_row_pair(&mut narrow, &first, &second);
        let mut reference = wide.clone();
        for ((lane, &first), &second) in reference.iter_mut().zip(&first).zip(&second) {
            *lane += i32::from(first as i8) + i32::from(second as i8);
        }
        assert_eq!(widened(&narrow), reference, "add pair, length {length}");

        let mut narrow = accumulation.clone();
        Scalar::acc16_sub_i8_row(&mut narrow, &first);
        let mut reference = wide.clone();
        for (lane, &weight) in reference.iter_mut().zip(&first) {
            *lane -= i32::from(weight as i8);
        }
        assert_eq!(widened(&narrow), reference, "sub, length {length}");

        let mut narrow = accumulation.clone();
        Scalar::acc16_add_i16_row(&mut narrow, &rows[0]);
        let mut reference = wide.clone();
        add_reference_row(&mut reference, &rows[0], 1);
        assert_eq!(widened(&narrow), reference, "add i16, length {length}");

        let mut narrow = vec![0_i16; length];
        Scalar::acc16_write_i16_delta(
            &mut narrow,
            &accumulation,
            &rows[0],
            &rows[1],
            Some(&rows[2]),
        );
        let mut reference = wide.clone();
        add_reference_row(&mut reference, &rows[0], -1);
        add_reference_row(&mut reference, &rows[1], 1);
        add_reference_row(&mut reference, &rows[2], -1);
        assert_eq!(widened(&narrow), reference, "delta, length {length}");

        let mut narrow_bytes = vec![0_u8; length];
        Scalar::acc16_combined_clipped_bytes_into(
            &accumulation,
            &rows[0],
            &rows[1],
            &rows[2],
            &mut narrow_bytes,
        );
        let mut low = wide.clone();
        add_reference_row(&mut low, &rows[0], 1);
        let mut high = widened(&rows[1]);
        add_reference_row(&mut high, &rows[2], 1);
        let mut products = vec![0_i32; length];
        Scalar::clipped_products_into(&low, &high, &mut products);
        assert_eq!(
            widened_bytes(&narrow_bytes),
            products,
            "combined, length {length}"
        );
    }
}

/// Exercise both saturation directions, the clip boundaries and every
/// possible product, including products that exceed signed 16-bit range.
#[test]
fn combined_bytes_match_wide_sums_at_saturation_and_clip_boundaries() {
    let mut pairs: Vec<_> = (0_i16..=255).map(|v| (v, 0)).collect();
    pairs.extend([
        (i16::MIN, i16::MIN),
        (i16::MAX, i16::MAX),
        (i16::MIN, i16::MAX),
        (i16::MAX, 1),
        (i16::MIN, -1),
        (255, 1),
        (-1, 256),
    ]);
    let (a, b): (Vec<_>, Vec<_>) = pairs.iter().copied().unzip();
    let mut actual = vec![0; pairs.len()];
    for &(x, y) in &pairs {
        let low = (i32::from(x) + i32::from(y)).clamp(0, 255);
        super::Active::acc16_combined_clipped_bytes_into(
            &vec![x; pairs.len()],
            &vec![y; pairs.len()],
            &a,
            &b,
            &mut actual,
        );
        for (&byte, &(u, v)) in actual.iter().zip(&pairs) {
            let high = (i32::from(u) + i32::from(v)).clamp(0, 255);
            assert_eq!(i32::from(byte), low * high / 512, "{x}+{y}, {u}+{v}");
        }
    }
}

#[test]
fn scalar_clipped_bytes_are_the_clipped_products() {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut parts = [
        vec![0_i16; 512],
        vec![0_i16; 512],
        vec![0_i16; 512],
        vec![0_i16; 512],
    ];
    for part in &mut parts {
        fill_i16(&mut state, part);
    }
    let [psq_low, threat_low, psq_high, threat_high] = &parts;
    let low: Vec<i32> = psq_low
        .iter()
        .zip(threat_low)
        .map(|(&a, &b)| i32::from(a) + i32::from(b))
        .collect();
    let high: Vec<i32> = psq_high
        .iter()
        .zip(threat_high)
        .map(|(&a, &b)| i32::from(a) + i32::from(b))
        .collect();
    let mut products = vec![0_i32; 512];
    Scalar::clipped_products_into(&low, &high, &mut products);
    let mut bytes = vec![0_u8; 512];
    Scalar::acc16_combined_clipped_bytes_into(
        psq_low,
        threat_low,
        psq_high,
        threat_high,
        &mut bytes,
    );
    for (index, (&product, &byte)) in products.iter().zip(&bytes).enumerate() {
        assert!(
            (0..=127).contains(&product),
            "lane {index} product {product}"
        );
        assert_eq!(i32::from(byte), product, "lane {index}");
    }
}

#[test]
fn scalar_fc0_quads_match_the_per_lane_sparse_path() {
    let mut state = 0x6a09_e667_f3bc_c908_u64;
    for length in QUAD_LENGTHS {
        let mut activations = vec![0_u8; length];
        fill_activations(&mut state, &mut activations);
        let mut input_major = vec![0_u8; length * QUAD_OUTPUTS];
        fill_i8_bytes(&mut state, &mut input_major);
        let mut quad_major = vec![0_u8; length * QUAD_OUTPUTS];
        for input in 0..length {
            for output in 0..QUAD_OUTPUTS {
                quad_major[(input / 4) * QUAD_OUTPUTS * 4 + output * 4 + input % 4] =
                    input_major[input * QUAD_OUTPUTS + output];
            }
        }
        let mut seed = [0_i32; QUAD_OUTPUTS];
        fill_i32(&mut state, &mut seed);
        let mut expected = seed;
        for (input, &activation) in activations.iter().enumerate() {
            if activation != 0 {
                let base = input * QUAD_OUTPUTS;
                Scalar::madd_i8_row(
                    &mut expected,
                    &input_major[base..base + QUAD_OUTPUTS],
                    i32::from(activation),
                );
            }
        }
        let mut actual = seed;
        Scalar::fc0_quads_into(&mut actual, &activations, &quad_major);
        assert_eq!(expected, actual, "length {length}");
    }
}

#[test]
fn scalar_backend_reproduces_reference_clipped_products() {
    let mut state = 0x0123_4567_89ab_cdef_u64;
    let mut low = vec![0_i32; 512];
    let mut high = vec![0_i32; 512];
    fill_i32(&mut state, &mut low);
    fill_i32(&mut state, &mut high);
    let mut output = vec![0_i32; 512];
    Scalar::clipped_products_into(&low, &high, &mut output);
    for index in 0..512 {
        let left = low[index].clamp(0, 255);
        let right = high[index].clamp(0, 255);
        assert_eq!(output[index], (left * right) / 512, "lane {index}");
    }
}

#[test]
fn scalar_nonzero_index_scan_covers_density_edges() {
    let mut indices = [0_u16; 512];

    let all_zero = [0_i32; 512];
    assert_eq!(Scalar::nonzero_indices_into(&all_zero, &mut indices), 0);

    let all_nonzero = [-7_i32; 512];
    assert_eq!(
        Scalar::nonzero_indices_into(&all_nonzero, &mut indices),
        512
    );
    assert!(indices
        .iter()
        .enumerate()
        .all(|(position, &index)| usize::from(index) == position));

    for lane in [0, 1, 7, 8, 15, 16, 31, 255, 510, 511] {
        let mut single = [0_i32; 512];
        single[lane] = 42;
        assert_eq!(
            Scalar::nonzero_indices_into(&single, &mut indices),
            1,
            "single lane {lane}"
        );
        assert_eq!(usize::from(indices[0]), lane, "single lane {lane}");
    }

    let mut state = 0x243f_6a88_85a3_08d3_u64;
    for length in KERNEL_LENGTHS {
        let mut values = vec![0_i32; length];
        fill_i32(&mut state, &mut values);
        for value in values.iter_mut().skip(1).step_by(3) {
            *value = 0;
        }
        let expected: Vec<u16> = values
            .iter()
            .enumerate()
            .filter(|(_, &value)| value != 0)
            .map(|(index, _)| u16::try_from(index).unwrap())
            .collect();
        let mut actual = vec![0_u16; length];
        let count = Scalar::nonzero_indices_into(&values, &mut actual);
        assert_eq!(
            actual[..count],
            expected[..],
            "mixed density, length {length}"
        );
    }
}

#[test]
fn nonzero_index_scan_accepts_u16_max() {
    let last = usize::from(u16::MAX);
    let mut values = vec![0_i32; last + 1];
    values[0] = 1;
    values[last] = -1;
    let mut indices = vec![0_u16; values.len()];
    for scan in [
        Scalar::nonzero_indices_into,
        crate::Active::nonzero_indices_into,
    ] {
        indices.fill(0);
        assert_eq!(scan(&values, &mut indices), 2);
        assert_eq!(indices[..2], [0, u16::MAX]);
    }
}

#[test]
#[should_panic(expected = "nonzero index scan supports at most 65,536 lanes")]
fn nonzero_index_scan_rejects_more_than_u16_lanes() {
    let mut values = vec![0_i32; usize::from(u16::MAX) + 2];
    let last = values.len() - 1;
    values[last] = -1;
    let mut indices = vec![0_u16; values.len()];
    Scalar::nonzero_indices_into(&values, &mut indices);
}

#[test]
fn scalar_dot_matches_sequential_accumulation() {
    let mut state = 0xfeed_face_cafe_beef_u64;
    for length in KERNEL_LENGTHS {
        let mut row = vec![0_u8; length];
        let mut input = vec![0_i32; length];
        fill_i8_bytes(&mut state, &mut row);
        fill_i32(&mut state, &mut input);
        let mut expected = 0_i32;
        for (&weight, &value) in row.iter().zip(&input) {
            expected = expected.wrapping_add(i32::from(weight as i8).wrapping_mul(value));
        }
        assert_eq!(
            expected,
            Scalar::dot_i8_row(&row, &input),
            "dot product, length {length}"
        );
    }
}

/// Scalar-versus-vector parity over deterministic full-range inputs.
///
/// Compiled only when the build statically enables a vector backend, in
/// which case [`super::Active`] is the production vector backend.
/// The scalar side runs the sequential kernels and the vector
/// side runs the shared chunked kernels, so the comparison covers
/// both implementations end to end.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod vector_parity {
    use super::super::{VectorBackend, I16_LANES, LANES, QUAD_LANE_BYTES};
    use super::vector_reference::ScalarLanes;
    use super::*;
    use crate::Active as Vectorized;

    /// Compares one single-row kernel between both backends.
    fn assert_row_kernel_parity(
        name: &str,
        kernel_scalar: impl Fn(&mut [i16], &[u8]),
        kernel_vector: impl Fn(&mut [i16], &[u8]),
    ) {
        let mut state = 0x5851_f42d_4c95_7f2d_u64;
        for length in KERNEL_LENGTHS {
            let mut row = vec![0_u8; length];
            let mut accumulation = vec![0_i16; length];
            fill_i8_bytes(&mut state, &mut row);
            fill_i16(&mut state, &mut accumulation);
            let mut scalar_out = accumulation.clone();
            kernel_scalar(&mut scalar_out, &row);
            let mut vector_out = accumulation;
            kernel_vector(&mut vector_out, &row);
            assert_eq!(scalar_out, vector_out, "{name}, length {length}");
        }
    }

    #[test]
    fn i8_row_kernels_match_between_backends() {
        assert_row_kernel_parity(
            "add_i8_row",
            Scalar::acc16_add_i8_row,
            Vectorized::acc16_add_i8_row,
        );
        assert_row_kernel_parity(
            "sub_i8_row",
            Scalar::acc16_sub_i8_row,
            Vectorized::acc16_sub_i8_row,
        );
    }

    #[test]
    fn i8_row_pair_kernel_matches_between_backends() {
        let mut state = 0x1357_9bdf_2468_ace0_u64;
        for length in KERNEL_LENGTHS {
            let mut first = vec![0_u8; length];
            let mut second = vec![0_u8; length];
            let mut accumulation = vec![0_i16; length];
            fill_i8_bytes(&mut state, &mut first);
            fill_i8_bytes(&mut state, &mut second);
            fill_i16(&mut state, &mut accumulation);
            let mut scalar_out = accumulation.clone();
            Scalar::acc16_add_i8_row_pair(&mut scalar_out, &first, &second);
            let mut vector_out = accumulation;
            Vectorized::acc16_add_i8_row_pair(&mut vector_out, &first, &second);
            assert_eq!(scalar_out, vector_out, "add_i8_row_pair, length {length}");
        }
    }

    #[test]
    fn i16_row_kernels_match_between_backends() {
        let mut state = 0x0f0f_1e1e_2d2d_3c3c_u64;
        for length in KERNEL_LENGTHS {
            let mut row = vec![0_i16; length];
            let mut accumulation = vec![0_i16; length];
            fill_i16(&mut state, &mut row);
            fill_i16(&mut state, &mut accumulation);
            let mut scalar_out = accumulation.clone();
            Scalar::acc16_add_i16_row(&mut scalar_out, &row);
            let mut vector_out = accumulation.clone();
            Vectorized::acc16_add_i16_row(&mut vector_out, &row);
            assert_eq!(scalar_out, vector_out, "add_i16_row, length {length}");
            let mut scalar_out = accumulation.clone();
            Scalar::acc16_sub_i16_row(&mut scalar_out, &row);
            let mut vector_out = accumulation;
            Vectorized::acc16_sub_i16_row(&mut vector_out, &row);
            assert_eq!(scalar_out, vector_out, "sub_i16_row, length {length}");
        }
    }

    #[test]
    fn madd_kernel_matches_between_backends() {
        kernel_parity::assert_madd_parity::<Vectorized>();
    }

    #[test]
    fn dot_kernel_matches_between_backends() {
        kernel_parity::assert_dot_parity::<Vectorized>();
    }

    #[test]
    fn clipped_product_kernels_match_between_backends() {
        kernel_parity::assert_clipped_product_parity::<Vectorized>();
    }

    #[test]
    fn nonzero_index_kernels_match_between_backends() {
        kernel_parity::assert_nonzero_index_parity::<Vectorized>();
    }

    #[test]
    #[should_panic(expected = "nonzero index scan supports at most 65,536 lanes")]
    fn nonzero_index_scan_rejects_more_than_u16_lanes() {
        let values = vec![0_i32; usize::from(u16::MAX) + 2];
        let mut indices = vec![0_u16; values.len()];
        Vectorized::nonzero_indices_into(&values, &mut indices);
    }

    #[test]
    fn fc0_quad_kernel_matches_between_backends() {
        kernel_parity::assert_fc0_quad_parity::<Vectorized>();
    }

    #[test]
    fn quad_operations_match_between_backends() {
        let mut state = 0x3c6e_f372_fe94_f82b_u64;
        for round in 0..256 {
            let mut activations = [0_u8; QUAD_LANE_BYTES];
            fill_activations(&mut state, &mut activations);
            let mut weights = [0_u8; QUAD_LANE_BYTES];
            fill_i8_bytes(&mut state, &mut weights);
            if round == 0 {
                // Every pair sum at its largest magnitude: 2 * 127 * -128.
                activations = [127; QUAD_LANE_BYTES];
                weights = [0x80; QUAD_LANE_BYTES];
            }
            let mut seed = [0_i32; LANES];
            fill_i32(&mut state, &mut seed);
            assert_eq!(
                ScalarLanes::load_u8_quads(&activations),
                to_lanes::<Vectorized>(Vectorized::load_u8_quads(&activations)),
                "load_u8_quads {activations:?}"
            );
            let scalar = ScalarLanes::dot_u8_i8_quads(
                seed,
                ScalarLanes::load_u8_quads(&activations),
                ScalarLanes::load_u8_quads(&weights),
            );
            let vector = Vectorized::dot_u8_i8_quads(
                Vectorized::load_i32(&seed),
                Vectorized::load_u8_quads(&activations),
                Vectorized::load_u8_quads(&weights),
            );
            assert_eq!(
                scalar,
                to_lanes::<Vectorized>(vector),
                "dot_u8_i8_quads round {round}"
            );
            let mut lanes = [0_i32; LANES];
            for (lane, &byte) in lanes.iter_mut().zip(&weights) {
                *lane = i32::from(byte);
            }
            let mut scalar_bytes = [0_u8; LANES];
            let mut vector_bytes = [0_u8; LANES];
            ScalarLanes::narrow_i32_u8_into(lanes, &mut scalar_bytes);
            Vectorized::narrow_i32_u8_into(Vectorized::load_i32(&lanes), &mut vector_bytes);
            assert_eq!(scalar_bytes, vector_bytes, "narrow_i32_u8_into {lanes:?}");
        }
    }

    /// Stores one backend vector as a plain lane array.
    fn to_lanes<B: VectorBackend>(value: B::Vector) -> [i32; LANES] {
        let mut lanes = [0_i32; LANES];
        B::store_i32(&mut lanes, value);
        lanes
    }

    #[test]
    fn nonzero_mask_operation_matches_between_backends() {
        let mut state = 0x3141_5926_5358_9793_u64;
        for _ in 0..256 {
            let mut lanes = [0_i32; LANES];
            fill_i32(&mut state, &mut lanes);
            for lane in lanes.iter_mut().step_by(2) {
                *lane = 0;
            }
            assert_eq!(
                ScalarLanes::nonzero_mask_i32(ScalarLanes::load_i32(&lanes)),
                Vectorized::nonzero_mask_i32(Vectorized::load_i32(&lanes)),
                "lanes {lanes:?}"
            );
        }
        assert_eq!(
            ScalarLanes::nonzero_mask_i32(ScalarLanes::splat_i32(0)),
            Vectorized::nonzero_mask_i32(Vectorized::splat_i32(0)),
            "zero vector"
        );
        assert_eq!(
            ScalarLanes::nonzero_mask_i32(ScalarLanes::splat_i32(-1)),
            Vectorized::nonzero_mask_i32(Vectorized::splat_i32(-1)),
            "all-ones vector"
        );
    }

    #[test]
    fn backend_operations_match_lane_for_lane() {
        let mut state = 0x00ff_00ff_00ff_00ff_u64;
        for _ in 0..256 {
            let mut a = [0_i32; LANES];
            let mut b = [0_i32; LANES];
            let mut c = [0_i32; LANES];
            let mut bytes = [0_u8; LANES];
            let mut halves = [0_i16; LANES];
            fill_i32(&mut state, &mut a);
            fill_i32(&mut state, &mut b);
            fill_i32(&mut state, &mut c);
            fill_i8_bytes(&mut state, &mut bytes);
            fill_i16(&mut state, &mut halves);

            let pairs: [(&str, [i32; LANES], [i32; LANES]); 9] = [
                ("add", scalar_binary(ScalarLanes::add_i32, a, b), {
                    vector_binary(Vectorized::add_i32, a, b)
                }),
                ("sub", scalar_binary(ScalarLanes::sub_i32, a, b), {
                    vector_binary(Vectorized::sub_i32, a, b)
                }),
                ("mul", scalar_binary(ScalarLanes::mul_i32, a, b), {
                    vector_binary(Vectorized::mul_i32, a, b)
                }),
                ("min", scalar_binary(ScalarLanes::min_i32, a, b), {
                    vector_binary(Vectorized::min_i32, a, b)
                }),
                ("max", scalar_binary(ScalarLanes::max_i32, a, b), {
                    vector_binary(Vectorized::max_i32, a, b)
                }),
                (
                    "madd_pairs",
                    store::<ScalarLanes>(ScalarLanes::madd_pairs_i16_i32(
                        ScalarLanes::load_i32(&c),
                        ScalarLanes::load_i32(&a),
                        ScalarLanes::load_i32(&b),
                    )),
                    store::<Vectorized>(Vectorized::madd_pairs_i16_i32(
                        Vectorized::load_i32(&c),
                        Vectorized::load_i32(&a),
                        Vectorized::load_i32(&b),
                    )),
                ),
                (
                    "shift",
                    store::<ScalarLanes>(ScalarLanes::shift_right_9_i32(ScalarLanes::load_i32(&a))),
                    store::<Vectorized>(Vectorized::shift_right_9_i32(Vectorized::load_i32(&a))),
                ),
                (
                    "widen_i8",
                    store::<ScalarLanes>(ScalarLanes::widen_i8_i32(bytes)),
                    store::<Vectorized>(Vectorized::widen_i8_i32(bytes)),
                ),
                (
                    "widen_i16",
                    store::<ScalarLanes>(ScalarLanes::widen_i16_i32(&halves)),
                    store::<Vectorized>(Vectorized::widen_i16_i32(&halves)),
                ),
            ];
            for (name, scalar_lanes, vector_lanes) in pairs {
                assert_eq!(scalar_lanes, vector_lanes, "operation {name}");
            }
        }
    }

    /// Runs one scalar binary operation through load/store round trips.
    fn scalar_binary(
        operation: impl Fn(
            <ScalarLanes as VectorBackend>::Vector,
            <ScalarLanes as VectorBackend>::Vector,
        ) -> <ScalarLanes as VectorBackend>::Vector,
        a: [i32; LANES],
        b: [i32; LANES],
    ) -> [i32; LANES] {
        store::<ScalarLanes>(operation(
            ScalarLanes::load_i32(&a),
            ScalarLanes::load_i32(&b),
        ))
    }

    /// Runs one vector-backend binary operation through load/store
    /// round trips.
    fn vector_binary(
        operation: impl Fn(
            <Vectorized as VectorBackend>::Vector,
            <Vectorized as VectorBackend>::Vector,
        ) -> <Vectorized as VectorBackend>::Vector,
        a: [i32; LANES],
        b: [i32; LANES],
    ) -> [i32; LANES] {
        store::<Vectorized>(operation(
            Vectorized::load_i32(&a),
            Vectorized::load_i32(&b),
        ))
    }

    /// Stores one backend vector into a plain lane array.
    fn store<B: VectorBackend>(value: B::Vector) -> [i32; LANES] {
        let mut lanes = [0_i32; LANES];
        B::store_i32(&mut lanes, value);
        lanes
    }

    /// Stores one backend vector of `i16` lanes into a plain array.
    fn store_i16_lanes<B: VectorBackend>(value: B::Vector) -> [i16; I16_LANES] {
        let mut lanes = [0_i16; I16_LANES];
        B::store_i16(&mut lanes, value);
        lanes
    }

    #[test]
    fn i16_lane_operations_match_lane_for_lane() {
        let mut state = 0x0123_4567_89ab_cdef_u64;
        for _ in 0..256 {
            let mut a = [0_i16; I16_LANES];
            let mut b = [0_i16; I16_LANES];
            let mut bytes = [0_u8; I16_LANES];
            fill_i16(&mut state, &mut a);
            fill_i16(&mut state, &mut b);
            fill_i8_bytes(&mut state, &mut bytes);
            let cases: [(&str, [i16; I16_LANES], [i16; I16_LANES]); 4] = [
                (
                    "round trip",
                    store_i16_lanes::<ScalarLanes>(ScalarLanes::load_i16(&a)),
                    store_i16_lanes::<Vectorized>(Vectorized::load_i16(&a)),
                ),
                (
                    "add",
                    store_i16_lanes::<ScalarLanes>(ScalarLanes::add_i16(
                        ScalarLanes::load_i16(&a),
                        ScalarLanes::load_i16(&b),
                    )),
                    store_i16_lanes::<Vectorized>(Vectorized::add_i16(
                        Vectorized::load_i16(&a),
                        Vectorized::load_i16(&b),
                    )),
                ),
                (
                    "sub",
                    store_i16_lanes::<ScalarLanes>(ScalarLanes::sub_i16(
                        ScalarLanes::load_i16(&a),
                        ScalarLanes::load_i16(&b),
                    )),
                    store_i16_lanes::<Vectorized>(Vectorized::sub_i16(
                        Vectorized::load_i16(&a),
                        Vectorized::load_i16(&b),
                    )),
                ),
                (
                    "widen_i8",
                    store_i16_lanes::<ScalarLanes>(ScalarLanes::widen_i8_i16(&bytes)),
                    store_i16_lanes::<Vectorized>(Vectorized::widen_i8_i16(&bytes)),
                ),
            ];
            assert_eq!(cases[0].1, a, "scalar round trip");
            for (index, lane) in cases[3].1.iter().enumerate() {
                assert_eq!(
                    *lane,
                    i16::from(bytes[index] as i8),
                    "scalar widen lane {index}"
                );
            }
            for (name, scalar_lanes, vector_lanes) in cases {
                assert_eq!(scalar_lanes, vector_lanes, "i16 operation {name}");
            }
        }
    }

    #[test]
    fn acc16_row_kernels_match_between_backends() {
        kernel_parity::assert_acc16_row_parity::<Vectorized>();
    }

    #[test]
    fn acc16_delta_kernel_matches_between_backends() {
        kernel_parity::assert_acc16_delta_parity::<Vectorized>();
    }

    #[test]
    fn acc16_combined_clipped_bytes_match_between_backends() {
        kernel_parity::assert_acc16_combined_clipped_bytes_parity::<Vectorized>();
    }
}
