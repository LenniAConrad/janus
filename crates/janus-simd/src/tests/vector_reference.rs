//! Plain arrays model the signed lanes independently of hardware intrinsics.

use crate::{VectorBackend, I16_LANES, LANES, QUAD_LANE_BYTES};

/// Splits one modelled `i32` lane into its two `i16` lanes, low half first.
///
/// This is the little-endian register image the hardware `i16` lanes share
/// with the `i32` lanes, so the scalar model of the 16-bit vocabulary can
/// keep using the `[i32; LANES]` vector type.
fn i16_halves(lane: i32) -> [i16; 2] {
    let bytes = lane.to_le_bytes();
    [
        i16::from_le_bytes([bytes[0], bytes[1]]),
        i16::from_le_bytes([bytes[2], bytes[3]]),
    ]
}

/// Joins two `i16` lanes, low half first, into one modelled `i32` lane.
///
/// The inverse of [`i16_halves`].
fn i16_join(halves: [i16; 2]) -> i32 {
    let low = halves[0].to_le_bytes();
    let high = halves[1].to_le_bytes();
    i32::from_le_bytes([low[0], low[1], high[0], high[1]])
}

/// Models the vector register as a plain lane array.
pub(super) struct ScalarLanes;

impl VectorBackend for ScalarLanes {
    /// Plain lane array; copying it is the whole register model.
    type Vector = [i32; LANES];

    /// Copies the source array; the array itself is the vector value.
    fn load_i32(source: &[i32; LANES]) -> Self::Vector {
        *source
    }

    /// Copies the vector value into the destination array.
    fn store_i32(target: &mut [i32; LANES], value: Self::Vector) {
        *target = value;
    }

    /// Repeats one value across all [`LANES`] lanes.
    fn splat_i32(value: i32) -> Self::Vector {
        [value; LANES]
    }

    /// Adds lane-wise with two's-complement wrapping.
    fn add_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        let mut lanes = a;
        for (lane, addend) in lanes.iter_mut().zip(b) {
            *lane = lane.wrapping_add(addend);
        }
        lanes
    }

    /// Subtracts lane-wise with two's-complement wrapping.
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    fn sub_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        let mut lanes = a;
        for (lane, subtrahend) in lanes.iter_mut().zip(b) {
            *lane = lane.wrapping_sub(subtrahend);
        }
        lanes
    }

    /// Multiplies lane-wise keeping the wrapped low 32 bits.
    fn mul_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        let mut lanes = a;
        for (lane, factor) in lanes.iter_mut().zip(b) {
            *lane = lane.wrapping_mul(factor);
        }
        lanes
    }

    /// Takes the signed lane-wise minimum.
    fn min_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        let mut lanes = a;
        for (lane, other) in lanes.iter_mut().zip(b) {
            *lane = (*lane).min(other);
        }
        lanes
    }

    /// Takes the signed lane-wise maximum.
    fn max_i32(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        let mut lanes = a;
        for (lane, other) in lanes.iter_mut().zip(b) {
            *lane = (*lane).max(other);
        }
        lanes
    }

    /// Adds both signed 16-bit half products per lane with wrapping sums.
    ///
    /// Each 16-bit half product is exact in `i32`, and the wrapping
    /// additions model the modular lane arithmetic of the hardware
    /// `vpmaddwd`/`vpdpwssd` forms bit for bit, including the wrapped
    /// double-overflow lane `0x8000_8000 * 0x8000_8000`.
    fn madd_pairs_i16_i32(
        accumulation: Self::Vector,
        a: Self::Vector,
        b: Self::Vector,
    ) -> Self::Vector {
        let mut lanes = accumulation;
        for ((lane, left), right) in lanes.iter_mut().zip(a).zip(b) {
            let low = i32::from(left as i16).wrapping_mul(i32::from(right as i16));
            let high = i32::from((left >> 16) as i16).wrapping_mul(i32::from((right >> 16) as i16));
            *lane = lane.wrapping_add(low).wrapping_add(high);
        }
        lanes
    }

    /// Shifts each lane right by nine bits, shifting in zeros.
    fn shift_right_9_i32(value: Self::Vector) -> Self::Vector {
        let mut lanes = value;
        for lane in &mut lanes {
            *lane = ((*lane as u32) >> 9) as i32;
        }
        lanes
    }

    /// Reinterprets each byte as `i8` and sign-extends it to `i32`.
    fn widen_i8_i32(source: [u8; LANES]) -> Self::Vector {
        let mut lanes = [0_i32; LANES];
        for (lane, byte) in lanes.iter_mut().zip(source) {
            *lane = i32::from(byte as i8);
        }
        lanes
    }

    /// Sign-extends each `i16` lane to `i32`.
    fn widen_i16_i32(source: &[i16; LANES]) -> Self::Vector {
        let mut lanes = [0_i32; LANES];
        for (lane, &half) in lanes.iter_mut().zip(source) {
            *lane = i32::from(half);
        }
        lanes
    }

    /// Packs consecutive `i16` pairs into the modelled `i32` lanes.
    fn load_i16(source: &[i16; I16_LANES]) -> Self::Vector {
        let mut lanes = [0_i32; LANES];
        for (lane, pair) in lanes.iter_mut().zip(source.chunks_exact(2)) {
            *lane = i16_join([pair[0], pair[1]]);
        }
        lanes
    }

    /// Unpacks the modelled `i32` lanes into consecutive `i16` pairs.
    fn store_i16(target: &mut [i16; I16_LANES], value: Self::Vector) {
        for (pair, lane) in target.chunks_exact_mut(2).zip(value) {
            pair.copy_from_slice(&i16_halves(lane));
        }
    }

    /// Adds each `i16` half lane-wise with two's-complement wrapping.
    fn add_i16(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        let mut lanes = a;
        for (lane, addend) in lanes.iter_mut().zip(b) {
            let [low, high] = i16_halves(*lane);
            let [add_low, add_high] = i16_halves(addend);
            *lane = i16_join([low.wrapping_add(add_low), high.wrapping_add(add_high)]);
        }
        lanes
    }

    /// Subtracts each `i16` half lane-wise with two's-complement wrapping.
    fn sub_i16(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        let mut lanes = a;
        for (lane, subtrahend) in lanes.iter_mut().zip(b) {
            let [low, high] = i16_halves(*lane);
            let [sub_low, sub_high] = i16_halves(subtrahend);
            *lane = i16_join([low.wrapping_sub(sub_low), high.wrapping_sub(sub_high)]);
        }
        lanes
    }

    /// Reinterprets each byte as `i8` and sign-extends it to an `i16` lane.
    fn widen_i8_i16(source: &[u8; I16_LANES]) -> Self::Vector {
        let mut lanes = [0_i32; LANES];
        for (lane, pair) in lanes.iter_mut().zip(source.chunks_exact(2)) {
            *lane = i16_join([i16::from(pair[0] as i8), i16::from(pair[1] as i8)]);
        }
        lanes
    }

    /// Sets bit `i` exactly when lane `i` is nonzero; higher bits stay
    /// zero.
    fn nonzero_mask_i32(value: Self::Vector) -> u32 {
        let mut mask = 0_u32;
        for (lane, &element) in value.iter().enumerate() {
            if element != 0 {
                mask |= 1 << lane;
            }
        }
        mask
    }

    /// Assembles each lane from four consecutive bytes, little-endian.
    fn load_u8_quads(source: &[u8; QUAD_LANE_BYTES]) -> Self::Vector {
        let mut lanes = [0_i32; LANES];
        for (lane, bytes) in lanes.iter_mut().zip(source.chunks_exact(4)) {
            *lane = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        lanes
    }

    /// Adds the four exact unsigned-by-signed byte products of each lane,
    /// wrapping only in the final addition.
    fn dot_u8_i8_quads(
        accumulation: Self::Vector,
        activations: Self::Vector,
        weights: Self::Vector,
    ) -> Self::Vector {
        let mut lanes = accumulation;
        for ((lane, activation), weight) in lanes.iter_mut().zip(activations).zip(weights) {
            let sum: i32 = activation
                .to_le_bytes()
                .iter()
                .zip(weight.to_le_bytes())
                .map(|(&a, w)| i32::from(a) * i32::from(w as i8))
                .sum();
            *lane = lane.wrapping_add(sum);
        }
        lanes
    }
}
