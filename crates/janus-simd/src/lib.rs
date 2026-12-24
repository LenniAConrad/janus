#![deny(clippy::unwrap_used, clippy::expect_used)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unreachable_pub)]

//! Compile-time SIMD selection for the upstream-NNUE integer kernels.
//!
//! [`Backend`] specifies the row arithmetic. The safe scalar implementation
//! defines the reference result, and the safe vector implementation shares
//! one set of chunked kernels over the selected instruction set's primitives.
//! Wrapping arithmetic, signed clamps and logical shifts yield identical
//! results on both paths for the documented input shapes. The byte-quad
//! kernel additionally requires activations in `0..=127`.
//!
//! [`Active`] selects AVX-512BW (with VNNI when compiled in), AVX2, or scalar
//! in that order. The executable requires CPU and OS support for its compiled
//! target features. A portable build uses only the scalar backend.
//!
//! Only `avx2.rs` and `avx512.rs` may allow the crate's unsafe-code lint.
//! Each block wraps one intrinsic. Load and store operands come from
//! fixed-size array parameters, and pointers never leave the wrappers.

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
pub(crate) mod avx512;
// The AVX2 backend yields to AVX-512 whenever the wider set is statically
// available, so it compiles only when `avx2` is enabled without the
// `avx512f`/`avx512bw` pair required by the AVX-512 backend.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
pub(crate) mod avx2;
// Under a vector build the scalar backend is not referenced by inference
// code paths, but it must remain compiled as the reference oracle for the
// scalar-vs-vector parity tests, so the dead-code lint is silenced there
// only.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
pub(crate) mod scalar;

/// Backend selected at compile time by the build's target features.
///
/// The AVX-512 backend requires the `avx512f` and `avx512bw` target
/// features on `x86_64` and takes precedence over every narrower backend.
/// There is no runtime detection, so a given binary always evaluates
/// through exactly one backend.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
pub type Active = avx512::Avx512;
/// Backend selected at compile time by the build's target features.
///
/// The AVX2 backend requires the `avx2` target feature on `x86_64` and is
/// selected only when the AVX-512 feature pair is absent; every other build
/// uses the zero-`unsafe` scalar backend. There is no runtime detection, so
/// a given binary always evaluates through exactly one backend.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
pub type Active = avx2::Avx2;
/// Backend selected at compile time by the build's target features.
///
/// This portable alias binds the zero-`unsafe` scalar reference backend
/// whenever the `avx2` target feature is absent.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub type Active = scalar::Scalar;

/// Name of the backend [`Active`] binds in this build.
///
/// The whole point of the constant is that the binary can be asked which
/// arithmetic it will actually run, instead of the question being answered
/// from build flags recorded somewhere else. Because dispatch is a
/// `#[cfg(target_feature)]` alias with no runtime detection, the name is a
/// compile-time fact about the binary and cannot drift from the code the hot
/// loops call. The four values partition every build: `avx512-vnni` and
/// `avx512` differ only in whether the pairwise multiply-accumulate lowers
/// to one `vpdpwssd`, which is a throughput difference and never an output
/// difference; `avx2` is the eight-lane backend; `scalar` is the portable,
/// zero-`unsafe` reference backend that every non-`avx2` build selects,
/// including a default `cargo build --release` on `x86_64`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
pub const ACTIVE_BACKEND_NAME: &str = "avx512-vnni";
/// Name of the backend [`Active`] binds in this build.
///
/// See the `avx512-vnni` arm for the contract. This arm covers an AVX-512
/// build whose baseline lacks VNNI, so the pairwise multiply-accumulate uses
/// the bit-identical `vpmaddwd` form.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    not(target_feature = "avx512vnni")
))]
pub const ACTIVE_BACKEND_NAME: &str = "avx512";
/// Name of the backend [`Active`] binds in this build.
///
/// See the `avx512-vnni` arm for the contract. This arm covers the
/// eight-lane AVX2 backend, selected when `avx2` is enabled without the
/// `avx512f`/`avx512bw` pair.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
pub const ACTIVE_BACKEND_NAME: &str = "avx2";
/// Name of the backend [`Active`] binds in this build.
///
/// See the `avx512-vnni` arm for the contract. This arm covers every build
/// without `avx2`, which is the portable default and runs the zero-`unsafe`
/// scalar reference kernels.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub const ACTIVE_BACKEND_NAME: &str = "scalar";

/// Number of `i32` lanes in one AVX-512 register.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
pub(crate) const LANES: usize = 16;

/// Number of `i32` lanes in one AVX2 register.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
pub(crate) const LANES: usize = 8;

// Portable tests take their register width from the scalar lane model.
#[cfg(all(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
use tests::MODEL_LANES as LANES;

/// Number of `i16` lanes in one backend vector: twice [`LANES`].
///
/// The 16-bit accumulator kernels keep two `i16` lanes where the `i32`
/// vocabulary keeps one, so each accumulator pass moves half the bytes in
/// half the instructions. Lane `2k` is the low half of `i32` lane `k` and
/// lane `2k + 1` its high half, which is the little-endian register image.
#[cfg(any(test, all(target_arch = "x86_64", target_feature = "avx2")))]
pub(crate) const I16_LANES: usize = 2 * LANES;

#[cfg(any(test, all(target_arch = "x86_64", target_feature = "avx2")))]
mod vector;
#[cfg(any(test, all(target_arch = "x86_64", target_feature = "avx2")))]
use vector::VectorBackend;

/// Common row-level arithmetic for upstream-NNUE inference.
///
/// Implementations must agree bit for bit for the documented input shapes
/// and value domains. Callers provide matching slices even in release builds.
pub trait Backend {
    /// Whether a padded dense input can avoid a scalar tail in this kernel.
    const PREFERS_PADDED_INPUT: bool = false;

    /// Adds `weight * value` for one sign-extended `i8` row into an
    /// accumulator.
    ///
    /// This is the FC0 column update; `value` is one clipped transformed
    /// activation applied to a whole transposed weight row.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the row length differs from the
    /// accumulator length; FC0's transposed layout stores one whole
    /// output-width row per transformed lane.
    fn madd_i8_row(accumulation: &mut [i32], row: &[u8], value: i32);

    /// Dot product of one sign-extended `i8` weight row with an `i32`
    /// input.
    ///
    /// Serves the dense FC1/FC2 tail. Wrapping addition is associative and
    /// commutative, so an override may reduce partial sums in any order and
    /// still match this sequential reference bit for bit.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the row length differs from the input
    /// length; callers slice the padded serialized row to the chosen
    /// propagation width and zero any input lanes beyond the logical width.
    fn dot_i8_row(row: &[u8], input: &[i32]) -> i32;

    /// Writes the pairwise-clipped transformer products for one
    /// perspective.
    ///
    /// For every index `output[i] = (clamp(low[i], 0, 255) *
    /// clamp(high[i], 0, 255)) >> 9`, exactly the CURRENT/BIG clipped
    /// pairwise product: both factors are non-negative after clamping, so
    /// the logical shift equals the original `/ 512`.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the slice lengths differ; callers pass
    /// the two fixed 512-lane halves of one perspective accumulator.
    fn clipped_products_into(low: &[i32], high: &[i32], output: &mut [i32]);

    /// Writes the indices of the nonzero `values` lanes in ascending order.
    ///
    /// Returns the number of indices written; only that prefix of
    /// `indices` is initialized. This is the sparse-FC0 lane scan: the
    /// caller propagates exactly the returned lanes through the FC0
    /// columns, skipping the zero clipped products that dominate real
    /// positions, and the ascending order preserves the scalar sparse
    /// path's FC0 addition order bit for bit.
    ///
    /// # Panics
    ///
    /// Panics when `values` has more than 65,536 lanes or `indices` cannot
    /// hold every nonzero index. In debug builds, also panics whenever
    /// `indices` is shorter than `values`. Inference passes one fixed
    /// 512-lane clipped-product half with an equally sized index buffer.
    fn nonzero_indices_into(values: &[i32], indices: &mut [u16]) -> usize;

    /// Adds byte activations times quad-major `i8` weights into the
    /// [`QUAD_OUTPUTS`] FC0 sums.
    ///
    /// `activations` is read in quads of four consecutive bytes; quad `q`
    /// owns the `QUAD_OUTPUTS * 4` weight bytes starting at
    /// `q * QUAD_OUTPUTS * 4`, in `[output][byte]` order. With
    /// `w = weights[q * QUAD_OUTPUTS * 4..]`, quad `q` adds
    /// `activations[4 * q + t] * i8(w[4 * o + t])` over `t < 4` to
    /// `output[o]`. All-zero quads contribute nothing and may be skipped.
    /// Every product is exact and the additions wrap, so the sums equal one
    /// wrapping addition per nonzero activation in any order, which is what
    /// the per-lane sparse path computes.
    ///
    /// Every activation must be at most 127, as every clipped product is:
    /// the non-VNNI vector forms of the byte-quad dot product, which exists
    /// only in AVX2 and wider builds, agree
    /// with this reference only on that domain.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when `activations` is not a whole number of
    /// quads, when `weights` is not `activations.len() * QUAD_OUTPUTS`
    /// bytes, or when an activation exceeds 127.
    fn fc0_quads_into(output: &mut [i32; QUAD_OUTPUTS], activations: &[u8], weights: &[u8]);

    /// Accumulate a dense 16 or 32 output layer into its initial biases.
    ///
    /// Each four adjacent unsigned activations in 0..=127 multiply four
    /// signed bytes per output lane. The weights have the same ordering
    /// as [`Self::fc0_quads_into`], with `N` outputs per input quad. Each
    /// dot product adds to the corresponding output with wrapping arithmetic.
    ///
    /// # Panics
    ///
    /// Panics unless N is 16 or 32. Debug builds also check activation
    /// bounds, complete input quads and the weight count.
    fn dense_quads_into<const N: usize>(output: &mut [i32; N], activations: &[u8], weights: &[u8]);

    /// Adds one sign-extended `i8` weight row into an `i16` accumulator.
    ///
    /// Both full rebuilds and incremental slots use wrapping lanes.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the row length differs from the
    /// accumulator length.
    fn acc16_add_i8_row(accumulation: &mut [i16], row: &[u8]);

    /// Adds two sign-extended `i8` weight rows into an `i16` accumulator.
    ///
    /// Each destination lane stays live across both additions.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when either row length differs from the
    /// accumulator length.
    fn acc16_add_i8_row_pair(accumulation: &mut [i16], first: &[u8], second: &[u8]);

    /// Subtracts one sign-extended `i8` weight row from an `i16`
    /// accumulator.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the row length differs from the
    /// accumulator length.
    fn acc16_sub_i8_row(accumulation: &mut [i16], row: &[u8]);

    /// Subtracts two sign-extended `i8` weight rows from an `i16`
    /// accumulator.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when either row length differs from the
    /// accumulator length.
    fn acc16_sub_i8_row_pair(accumulation: &mut [i16], first: &[u8], second: &[u8]);

    /// Adds one `i16` weight row into an `i16` accumulator.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the row length differs from the
    /// accumulator length.
    fn acc16_add_i16_row(accumulation: &mut [i16], row: &[i16]);

    /// Subtracts one `i16` weight row from an `i16` accumulator.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the row length differs from the
    /// accumulator length.
    fn acc16_sub_i16_row(accumulation: &mut [i16], row: &[i16]);

    /// Writes `child = parent - removed + added [- captured]` element-wise
    /// in `i16` lanes.
    ///
    /// One fused pass over the `i16` weight rows of a `HalfKA` child delta.
    /// The per-element operation order is subtract the moved piece, add its
    /// placed form, then subtract an optional capture. The destination must
    /// not alias the parent, which per-ply slot ownership guarantees.
    ///
    /// # Panics
    ///
    /// Panics in debug builds when any slice length differs from the child
    /// length.
    fn acc16_write_i16_delta(
        child: &mut [i16],
        parent: &[i16],
        removed: &[i16],
        added: &[i16],
        captured: Option<&[i16]>,
    );

    /// Writes the clipped products of two summed `i16` perspective
    /// accumulators as bytes.
    ///
    /// For every index `output[i] = clipped(psq_low[i] + threat_low[i],
    /// psq_high[i] + threat_high[i])`, the [`Backend::clipped_products_into`]
    /// product of the `HalfKA` and `FullThreats` lanes. Clipping must match
    /// addition in `i32`. Signed saturating addition in `i16` also preserves
    /// that result because the clip interval is inside the signed range.
    /// The maximum product after the shift is `255 * 255 >> 9 = 127`, so
    /// narrowing is lossless. The
    /// output is the byte-activation input of [`Backend::fc0_quads_into`].
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the slice lengths differ.
    fn acc16_combined_clipped_bytes_into(
        psq_low: &[i16],
        threat_low: &[i16],
        psq_high: &[i16],
        threat_high: &[i16],
        output: &mut [u8],
    );
}

/// Output width of [`Backend::fc0_quads_into`]: the thirty-two CURRENT/BIG
/// FC0 sums, two AVX-512 or four AVX2 registers.
pub const QUAD_OUTPUTS: usize = 32;

/// Bytes a vector quad load reads: four per `i32` lane.
#[cfg(any(test, all(target_arch = "x86_64", target_feature = "avx2")))]
pub(crate) const QUAD_LANE_BYTES: usize = 4 * LANES;

/// Scalar clipped pairwise product shared by reference kernels and vector remainders.
///
/// Uses the same wrapping multiply and logical shift as the vector lanes so
/// every code path is bit-identical for every input; on the valid clamped
/// domain it equals the original `(left * right) / 512`.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)] // Clipping bounds both casts.
fn clipped_product(low: i32, high: i32) -> i32 {
    let left = low.clamp(0, 255);
    let right = high.clamp(0, 255);
    ((left.wrapping_mul(right) as u32) >> 9) as i32
}

#[cfg(test)]
mod tests;
