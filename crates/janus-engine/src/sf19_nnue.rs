#![allow(
    // Every layer width and dimension product this module hashes, sizes, or
    // propagates is a fixed architecture constant (verified against
    // the Stockfish 19 format specification of `INFRA-20260912-532`) that always fits its
    // destination type. Casts appear in three places: the header-hash
    // arithmetic transcribed from the specification's section 4; Stockfish
    // square/piece bit-packing shared in shape with the sibling
    // `upstream_nnue` module; and the fixed-point inference kernels of
    // section 7, where a serialized weight byte is always reinterpreted as
    // signed (`u8 as i8`), a `ClippedReLU`/`SqrClippedReLU` output is always
    // clamped into `0..=127` before narrowing, and the final output-scale
    // division is always performed in `i64` before narrowing a
    // known-in-range result back to `i32`. The `i32 -> usize` file/rank
    // casts in the `FullThreats`/`PP_3Wide` board-coordinate arithmetic are
    // always preceded by an `on_board`/range check that already excludes
    // the negative values `cast_sign_loss` warns about, exactly as in the
    // sibling `upstream_nnue` module's identical coordinate arithmetic
    // (which carries the same allow for the same reason).
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    // `attacker`/`attacked` and their derived `*_type`/`*_oriented` names
    // are this module's own restatement of `FullThreats`'s own vocabulary
    // (spec section 5b) and the sibling `upstream_nnue` module's identical
    // naming for the identical concept; renaming either away from
    // "attack" would make the code harder to check against the
    // specification, not easier to read.
    clippy::similar_names
)]

//! Loader and integer evaluator for the Stockfish 19 `CURRENT` NNUE
//! evaluation-file format.
//!
//! This module reads and structurally validates one serialized Stockfish
//! 19 network exactly as specified in
//! the format specification of `INFRA-20260912-532` (sections 3, 4, and 7): the
//! version/hash/description header, the combined `FullThreats` +
//! `PP_3Wide` + `HalfKAv2_hm` feature transformer, and the eight
//! material-bucket dense layer stacks. Loading performs no inference and
//! rebuilds no index tables; its only job is to prove that a byte buffer is
//! a well-formed `sf_19` network and hand back its tensors in the exact
//! element type and count the file stores them in.
//!
//! On top of that loader, [`Sf19Nnue::predict`] and
//! [`Sf19Nnue::predict_all_buckets`] implement full-rebuild inference (spec
//! sections 5, 6, and 7): the three sparse index programs
//! (`FullThreats`, `PP_3Wide`, `HalfKAv2_hm`) are evaluated fresh for every
//! call. These position-only entry points remain independent of search state.
//! `HalfKAv2_hm`'s index formula is unchanged from the sibling
//! `upstream_nnue` module's `CURRENT/BIG` architecture, so it is reused
//! directly via `upstream_nnue::half_ka_index`;
//! `FullThreats` and `PP_3Wide` use this module's `sf_19` constants, keeping
//! the two accepted architectures separate (see the type-level
//! documentation on `threats::Sf19ThreatTables` and `threats::enumerate_pawn_pairs`
//! for how each is derived from the specification).
//!
//! [`Sf19NnueEvaluator`] shares the immutable model through
//! [`Arc`](std::sync::Arc) and owns worker-local per-ply board snapshots,
//! `HalfKA` sums, and separate `PP_3Wide` sums. Move hooks record placement and invalidate a slot; evaluation lazily
//! materializes it by advancing from an accurate ancestor or rebuilding from
//! the board. `HalfKA` uses changed-square deltas with a refresh for a moved
//! perspective king. Pawn-pair sums are reused unless pawn placement or that
//! perspective's pair orientation changes. `FullThreats` is rebuilt on every
//! evaluation. Cloning the wrapper shares tensors and discards search state.
//!
//! Every fixed-width field, LEB128 block, and hash check reuses the bounded
//! `Cursor` primitives already audited for the sibling
//! [`upstream_nnue`](crate::upstream_nnue) module rather than re-implementing
//! bounds checking or LEB128 decoding a second time in this crate. Allocation is
//! fallible throughout the loader: a hostile or truncated file is rejected
//! with a [`Sf19NnueError`]. Inference consumes a validated
//! [`Position`](janus_core::Position) and uses integer arithmetic. Feature
//! collections and the lazily initialized process-wide threat tables can
//! allocate; the full-rebuild entry points do not promise allocation-free
//! inference. Search-state allocation is separately admitted by
//! [`SearchEvaluator::begin_search`](crate::evaluator::SearchEvaluator::begin_search).

mod evaluator;
mod kernels;
mod threats;

pub use evaluator::Sf19NnueEvaluator;

use evaluator::Sf19HalfKaSlot;
use kernels::{
    add_i16_row, add_i8_row, add_psqt_row, sf19_propagate, write_transformed_half,
    HALF_TRANSFORMED_DIMENSIONS,
};
use threats::{active_full_threats, active_pawn_pairs, enumerate_pawn_pairs, sf19_threat_tables};

use std::fmt;
use std::path::Path;

use janus_core::Position;

use crate::loader_error::{
    check_buffer_len, loader_error, read_model_file, read_model_file_with_digest,
};
use crate::upstream_nnue::{
    bucket, dense_stack_hash, find_king, half_ka_index, reserve_exact, stockfish_board, Cursor,
    UpstreamNnueError, UpstreamNnueErrorKind, HALF_KA_DIMENSIONS, HALF_KA_HASH, LAYER_STACKS,
    MAX_UPSTREAM_MODEL_BYTES, OUTPUT_SCALE,
};

/// Used for matching the little-endian stream version word opening every
/// accepted `sf_19` network (spec section 2/3, field 1; source
/// `nnue_common.h:65`).
///
/// Loading rejects any input whose first four bytes decode to a different
/// value.
pub const SF19_VERSION: u32 = 0x6a44_8afa;

/// Used for identifying the `FullThreats` feature set by its Stockfish type
/// hash (spec section 2).
///
/// Enters [`SF19_FEATURE_HASH`] through [`combine_feature_hashes`].
const FULL_THREATS_HASH: u32 = 0x2e6b_9d04;

/// Used for identifying the `PP_3Wide` feature set by its Stockfish type hash
/// (spec section 2).
///
/// Enters [`SF19_FEATURE_HASH`] through [`combine_feature_hashes`].
const PAIR_HASH: u32 = 0x86f2_b1dd;

/// Used for counting the rows of the sparse `FullThreats` feature space.
///
/// Stated as a literal in the specification (section 5b,
/// `features/full_threats.h:43`); the per-piece `helper_offsets` block
/// layout that sums to this total is reconstructed by
/// [`Sf19ThreatTables`](threats::Sf19ThreatTables) for inference, separately
/// from the loader's fixed tensor sizes.
const THREAT_INPUT_DIMENSIONS: usize = 59_808;

/// Used for counting the distinct pawn identities usable by `PP_3Wide`
/// (spec section 5c): `PawnIds = COLOR_NB * 48`, two colors each covering
/// the forty-eight squares of ranks 2-7 (`SQ_A2..SQ_H7`).
const PAWN_IDS: usize = 2 * 48;

/// Used for counting the rows of the sparse `PP_3Wide` feature space (spec
/// section 5c): every unordered pair of two distinct pawn ids,
/// `PawnIds*(PawnIds-1)/2`.
const PAIR_INPUT_DIMENSIONS: usize = PAWN_IDS * (PAWN_IDS - 1) / 2;

/// Used for sizing the combined sparse input width covered by the serialized
/// PSQT table.
///
/// `FullThreats` rows, then `PP_3Wide` rows (`PP_3Wide::IndexBase =
/// ThreatFeatureSet::Dimensions`, spec section 5c), then `HalfKAv2_hm`
/// rows; matches the admission transcript's `(86896, ...)` tuple (spec
/// section 1).
const TOTAL_INPUT_DIMENSIONS: usize =
    THREAT_INPUT_DIMENSIONS + PAIR_INPUT_DIMENSIONS + HALF_KA_DIMENSIONS;

/// Used for sizing the feature-transform output width shared by both
/// perspectives, `L1` in the identity tuple `(InputDimensions, L1, L2, L3, 1)`
/// (spec section 1).
const TRANSFORMED_DIMENSIONS: usize = 1_024;

/// Used for counting the material-bucket dense stacks, equal to the number of
/// PSQT buckets (spec section 6: `PSQTBuckets == LayerStacks == 8`). This one
/// value both selects which stack runs and which PSQT column is read.
const BUCKET_COUNT: usize = 8;
const _: () = assert!(BUCKET_COUNT == LAYER_STACKS);

/// Used for sizing `fc_0`'s output width, `L2` in the identity tuple.
///
/// Unlike `sf_18`, `sf_19` serializes exactly this many outputs with no extra
/// "skip" channel (spec section 2); the skip term used by inference is
/// instead the difference of the last two of these outputs, which does not
/// affect this loader's byte layout.
const L2: usize = 32;

/// Used for sizing `fc_1`'s output width, `L3` in the identity tuple.
const L3: usize = 32;

/// Used for sizing `fc_0`'s output width under Stockfish's own `FC_0_OUTPUTS`
/// name (spec section 7), equal to [`L2`].
const FC0_OUTPUTS: usize = L2;

/// Used for sizing `fc_1`'s output width under Stockfish's own `FC_1_OUTPUTS`
/// name (spec section 7), equal to [`L3`].
const FC1_OUTPUTS: usize = L3;

/// Used for sizing `fc_2`'s single scalar output width (spec section 7).
const FC2_OUTPUTS: usize = 1;

/// Used for padding every affine input row to a SIMD row-alignment width
/// (`MaxSimdWidth`, spec section 7).
const MAX_SIMD_WIDTH: usize = 32;

/// Used for sizing `fc_0`'s serialized row stride:
/// `ceil_to_multiple(TRANSFORMED_DIMENSIONS, MaxSimdWidth)` (spec section 7).
/// Already a multiple of the SIMD width, so this equals
/// [`TRANSFORMED_DIMENSIONS`] with no real padding.
const FC0_PADDED_INPUT_DIMENSIONS: usize =
    TRANSFORMED_DIMENSIONS.div_ceil(MAX_SIMD_WIDTH) * MAX_SIMD_WIDTH;

/// Used for sizing `fc_1`'s logical input width:
/// `concat[ac_sqr_0(L2), ac_0(L2)]` (spec section 7).
const FC1_INPUT_DIMENSIONS: usize = L2 * 2;

/// Used for sizing `fc_1`'s serialized row stride, already aligned to
/// [`MAX_SIMD_WIDTH`].
const FC1_PADDED_INPUT_DIMENSIONS: usize =
    FC1_INPUT_DIMENSIONS.div_ceil(MAX_SIMD_WIDTH) * MAX_SIMD_WIDTH;

/// Used for sizing `fc_2`'s logical input width:
/// `concat[ac_sqr_0, ac_0, ac_sqr_1, ac_1]`, each [`L2`] wide (spec section 7).
const FC2_INPUT_DIMENSIONS: usize = FC1_INPUT_DIMENSIONS * 2;

/// Used for sizing `fc_2`'s serialized row stride, already aligned to
/// [`MAX_SIMD_WIDTH`].
const FC2_PADDED_INPUT_DIMENSIONS: usize =
    FC2_INPUT_DIMENSIONS.div_ceil(MAX_SIMD_WIDTH) * MAX_SIMD_WIDTH;

/// Used for counting the elements of format-table field 6, `biases` (spec
/// section 3).
const FT_BIAS_COUNT: usize = TRANSFORMED_DIMENSIONS;

/// Used for counting the elements of format-table field 7, `threatWeightData`.
const THREAT_WEIGHT_COUNT: usize = THREAT_INPUT_DIMENSIONS * TRANSFORMED_DIMENSIONS;

/// Used for counting the elements of format-table field 8, `threatPsqtData`.
const THREAT_PSQT_COUNT: usize = THREAT_INPUT_DIMENSIONS * BUCKET_COUNT;

/// Used for counting the elements of format-table field 9, `pawnPairWeightData`.
const PAIR_WEIGHT_COUNT: usize = PAIR_INPUT_DIMENSIONS * TRANSFORMED_DIMENSIONS;

/// Used for counting the elements of format-table field 10, `pawnPairPsqtData`.
const PAIR_PSQT_COUNT: usize = PAIR_INPUT_DIMENSIONS * BUCKET_COUNT;

/// Used for counting the elements of format-table field 11, `weights` (the
/// `HalfKAv2_hm` transform weights).
const HALF_KA_WEIGHT_COUNT: usize = TRANSFORMED_DIMENSIONS * HALF_KA_DIMENSIONS;

/// Used for counting the elements of format-table field 12, `psqtWeights` (the
/// `HalfKAv2_hm` PSQT terms).
const HALF_KA_PSQT_COUNT: usize = BUCKET_COUNT * HALF_KA_DIMENSIONS;

/// Used for counting the elements of format-table field 13c, one stack's
/// `fc_0.weights`.
const FC0_WEIGHT_COUNT: usize = FC0_OUTPUTS * FC0_PADDED_INPUT_DIMENSIONS;

/// Used for counting the elements of format-table field 13f, one stack's
/// `fc_1.weights`.
const FC1_WEIGHT_COUNT: usize = FC1_OUTPUTS * FC1_PADDED_INPUT_DIMENSIONS;

/// Used for counting the elements of format-table field 13i, one stack's
/// `fc_2.weights`.
const FC2_WEIGHT_COUNT: usize = FC2_OUTPUTS * FC2_PADDED_INPUT_DIMENSIONS;

/// Used for combining `sf_19`'s three feature-set hashes into the
/// feature-transformer header hash, mirroring Stockfish's
/// `combine_hash(list)` reduction (spec section 4): every list element
/// rotates the accumulator left by one bit before it is XOR-ed in.
///
/// # Arguments
///
/// * `threat_hash` - `FullThreats::HashValue`
/// * `pair_hash` - `PP_3Wide::HashValue`
/// * `half_ka_hash` - `HalfKAv2_hm::HashValue`
///
/// # Returns
///
/// The three-way combined hash, before the output-width XOR that
/// `sf19_feature_hash()` applies afterward.
const fn combine_feature_hashes(threat_hash: u32, pair_hash: u32, half_ka_hash: u32) -> u32 {
    let hash = 0_u32.rotate_left(1) ^ threat_hash;
    let hash = hash.rotate_left(1) ^ pair_hash;
    hash.rotate_left(1) ^ half_ka_hash
}

/// Used for computing the accepted `sf_19` feature-transformer header hash.
///
/// # Returns
///
/// `combine_hash([FullThreats, PP_3Wide, HalfKAv2_hm])` XOR
/// `TRANSFORMED_DIMENSIONS * 2`, exactly as spec section 4 derives it.
const fn sf19_feature_hash() -> u32 {
    combine_feature_hashes(FULL_THREATS_HASH, PAIR_HASH, HALF_KA_HASH)
        ^ ((TRANSFORMED_DIMENSIONS as u32) * 2)
}

/// Used for computing the accepted `sf_19` per-stack architecture hash.
///
/// Chains `fc_0 -> ac_0 -> fc_1 -> ac_1 -> fc_2` exactly as spec section 4
/// describes; the squared-activation stages are skipped, matching a
/// deliberate omission in Stockfish's own `NetworkArchitecture::get_hash_value`.
///
/// # Returns
///
/// The chained hash, identical for every one of the eight stacks.
const fn sf19_arch_hash() -> u32 {
    dense_stack_hash(
        TRANSFORMED_DIMENSIONS,
        FC0_OUTPUTS,
        FC1_OUTPUTS,
        FC2_OUTPUTS,
    )
}

/// Used for computing the complete accepted `sf_19` network hash.
///
/// # Returns
///
/// The feature-transformer hash XOR the per-stack architecture hash,
/// matching spec section 4's `Network::hash` derivation.
const fn sf19_network_hash() -> u32 {
    sf19_feature_hash() ^ sf19_arch_hash()
}

/// Used for checking the expected feature-transformer header hash (spec
/// section 3, field 5; section 4 derivation). Numerically `0xcb685313`.
///
/// Computed by `sf19_feature_hash()` rather than hardcoded; a test asserts
/// the two agree with this literal.
pub const SF19_FEATURE_HASH: u32 = sf19_feature_hash();

/// Used for checking the expected per-stack architecture header hash (spec
/// section 3, field 13a; section 4 derivation). Numerically `0x63337116`,
/// identical for every one of the eight stacks.
///
/// Computed by `sf19_arch_hash()` rather than hardcoded; a test asserts
/// the two agree with this literal.
pub const SF19_LAYER_STACK_HASH: u32 = sf19_arch_hash();

/// Used for checking the expected outer network hash (spec section 3, field
/// 2; section 4 derivation). Numerically `0xa85b2205`.
///
/// Computed by `sf19_network_hash()` rather than hardcoded; a test asserts
/// the two agree with this literal.
pub const SF19_NETWORK_HASH: u32 = sf19_network_hash();

/// Stable failure category for `sf_19` model loading.
///
/// Callers can match on this instead of parsing diagnostic text; mirrors
/// [`UpstreamNnueErrorKind`]'s shape so both loaders present the same
/// vocabulary to callers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sf19NnueErrorKind {
    /// Used for indicating a filesystem or stream failure.
    Io,
    /// Used for indicating truncated, inconsistent, or otherwise malformed
    /// serialization, including a wrong version word, a wrong
    /// feature-transformer or per-stack hash, or trailing bytes.
    InvalidFormat,
    /// Used for indicating a well-formed header for a network architecture
    /// other than the one accepted `sf_19` `CURRENT` architecture.
    UnsupportedArchitecture,
    /// Used for indicating a file or requested allocation that exceeds a
    /// fixed bound.
    ResourceLimit,
}

loader_error! {
    /// Error returned by [`Sf19Nnue`] loading.
    ///
    /// Pairs a machine-stable [`Sf19NnueErrorKind`] with human-readable
    /// diagnostic text naming the rejected field or operation.
    pub struct Sf19NnueError { kind: Sf19NnueErrorKind, io: "Stockfish 19 NNUE I/O failed" }
}

impl From<UpstreamNnueError> for Sf19NnueError {
    /// Used for adopting a failure raised by the reused `Cursor` and
    /// allocation-reservation helpers, which are shared with the sibling
    /// `upstream_nnue` loader and so report through its own error type.
    ///
    /// # Arguments
    ///
    /// * `error` - failure raised by a reused parsing primitive
    ///
    /// # Returns
    ///
    /// A [`Sf19NnueError`] preserving the original category and message.
    fn from(error: UpstreamNnueError) -> Self {
        let kind = match error.kind() {
            UpstreamNnueErrorKind::Io => Sf19NnueErrorKind::Io,
            UpstreamNnueErrorKind::InvalidFormat => Sf19NnueErrorKind::InvalidFormat,
            UpstreamNnueErrorKind::UnsupportedArchitecture => {
                Sf19NnueErrorKind::UnsupportedArchitecture
            }
            UpstreamNnueErrorKind::ResourceLimit => Sf19NnueErrorKind::ResourceLimit,
        };
        Self::new(kind, error.message().to_owned())
    }
}

/// Used for constructing a consistent malformed-stream error.
///
/// # Arguments
///
/// * `message` - static diagnostic or owned generated detail; never borrows input
///
/// # Returns
///
/// A [`Sf19NnueErrorKind::InvalidFormat`] error.
fn invalid(message: impl Into<std::borrow::Cow<'static, str>>) -> Sf19NnueError {
    Sf19NnueError::invalid_format(message)
}

/// Metadata for a loaded `sf_19` `CURRENT` model.
///
/// Captures the fixed architecture dimensions together with the hash and
/// description read from the serialized header, so a caller can print an
/// identity summary without reaching into the loader's private tensors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Sf19NnueInfo {
    /// Used for reporting the sparse `FullThreats` input width.
    pub threat_input_dimensions: usize,
    /// Used for reporting the sparse `PP_3Wide` input width.
    pub pair_input_dimensions: usize,
    /// Used for reporting the sparse `HalfKAv2_hm` input width.
    pub half_ka_input_dimensions: usize,
    /// Used for reporting the combined sparse input width covered by the
    /// serialized PSQT table; the sum of the three dimensions above.
    pub total_input_dimensions: usize,
    /// Used for reporting the feature-transform output width (`L1`).
    pub transformed_dimensions: usize,
    /// Used for reporting the first dense hidden width (`L2`).
    pub l2: usize,
    /// Used for reporting the second dense hidden width (`L3`).
    pub l3: usize,
    /// Used for reporting the material-bucket and PSQT bucket count.
    pub bucket_count: usize,
    /// Used for reporting the network hash stored in the file header.
    pub network_hash: u32,
    /// Used for reporting the UTF-8 model description.
    pub description: String,
}

/// One material-bucket dense stack of the `sf_19` network: `fc_0`'s sparse
/// affine layer, `fc_1`'s affine layer, and `fc_2`'s scalar affine output
/// layer.
///
/// Holds every stack tensor exactly as serialized (format-table fields
/// 13b-13i); loading performs no layout transposition, so weights stay in
/// the file's row-major, SIMD-padded order. [`sf19_propagate`] walks these
/// tensors directly in that order rather than transposing them the way the
/// sibling module's `SparseAffineLayer` does for its hot search path,
/// since this module's inference is a full, non-incremental rebuild (see
/// the module documentation).
struct Sf19LayerStack {
    /// Used for the thirty-two `fc_0` output biases (field 13b).
    fc0_biases: Vec<i32>,
    /// Used for the row-major `[32][1024]` signed-byte `fc_0` weights
    /// (field 13c).
    fc0_weights: Vec<u8>,
    /// Used for the thirty-two `fc_1` output biases (field 13e).
    fc1_biases: Vec<i32>,
    /// Used for the row-major `[32][64]` signed-byte `fc_1` weights
    /// (field 13f).
    fc1_weights: Vec<u8>,
    /// Used for the single `fc_2` output bias (field 13h).
    fc2_biases: Vec<i32>,
    /// Used for the row-major `[1][128]` signed-byte `fc_2` weights
    /// (field 13i).
    fc2_weights: Vec<u8>,
}

impl Sf19LayerStack {
    /// Used for reading one material-bucket stack's six tensors in
    /// serialized order, immediately after that stack's header hash has
    /// already been validated by the caller.
    ///
    /// # Arguments
    ///
    /// * `cursor` - bounded cursor positioned at the stack's `fc_0` biases
    ///
    /// # Returns
    ///
    /// The stack's tensors, unchanged from their serialized form.
    ///
    /// # Errors
    ///
    /// Returns an error for truncated data or allocation failure.
    fn read(cursor: &mut Cursor<'_>) -> Result<Self, UpstreamNnueError> {
        let fc0_biases = read_raw_i32_array(cursor, FC0_OUTPUTS, "fc_0 biases")?;
        let fc0_weights = cursor.read_byte_vector(FC0_WEIGHT_COUNT, "fc_0 weights")?;
        let fc1_biases = read_raw_i32_array(cursor, FC1_OUTPUTS, "fc_1 biases")?;
        let fc1_weights = cursor.read_byte_vector(FC1_WEIGHT_COUNT, "fc_1 weights")?;
        let fc2_biases = read_raw_i32_array(cursor, FC2_OUTPUTS, "fc_2 biases")?;
        let fc2_weights = cursor.read_byte_vector(FC2_WEIGHT_COUNT, "fc_2 weights")?;
        Ok(Self {
            fc0_biases,
            fc0_weights,
            fc1_biases,
            fc1_weights,
            fc2_biases,
            fc2_weights,
        })
    }
}

/// Used for decoding an exact-size little-endian `i32` array with no
/// LEB128 compression, matching a raw table field whose element type is
/// signed 32-bit (the per-layer biases, format-table fields 13b/13e/13h).
///
/// Reused [`Cursor::read_slice`](crate::upstream_nnue) and
/// [`reserve_exact`](crate::upstream_nnue) do the bounds checking and
/// fallible allocation; this function only assembles the four-byte
/// little-endian chunks the sibling module's `read_u32` already decodes
/// one field at a time.
///
/// # Arguments
///
/// * `cursor` - bounded cursor positioned at the array
/// * `count` - number of elements to decode
/// * `label` - diagnostic name of the tensor being read
///
/// # Returns
///
/// The decoded values in file order.
///
/// # Errors
///
/// Returns an error for truncation or allocation failure.
fn read_raw_i32_array(
    cursor: &mut Cursor<'_>,
    count: usize,
    label: &str,
) -> Result<Vec<i32>, UpstreamNnueError> {
    let bytes = cursor.read_slice(count * 4, label)?;
    let mut output = Vec::new();
    reserve_exact(&mut output, count, label)?;
    for chunk in bytes.chunks_exact(4) {
        output.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(output)
}

/// Safe loader and full-rebuild evaluator for Stockfish 19 `CURRENT` NNUE
/// evaluation files.
///
/// Owns every validated tensor of one loaded model in the exact element
/// type and count the file stores them in, and evaluates them through
/// [`predict`](Self::predict) and
/// [`predict_all_buckets`](Self::predict_all_buckets).
pub struct Sf19Nnue {
    /// Used for the UTF-8 description block copied from the header
    /// (format-table field 4).
    description: String,
    /// Used for the network hash read from the header (format-table field
    /// 2), already validated to equal [`SF19_NETWORK_HASH`].
    network_hash: u32,
    /// Used for the 1,024 signed-16 feature-transformer biases (field 6).
    ft_biases: Vec<i16>,
    /// Used for the row-major `[59808][1024]` signed-byte `FullThreats`
    /// transform weights (field 7).
    threat_weights: Vec<u8>,
    /// Used for the row-major `[59808][8]` `FullThreats` PSQT terms
    /// (field 8).
    threat_psqt_weights: Vec<i32>,
    /// Used for the row-major `[4560][1024]` signed-byte `PP_3Wide`
    /// transform weights (field 9).
    pair_weights: Vec<u8>,
    /// Used for the row-major `[4560][8]` `PP_3Wide` PSQT terms (field
    /// 10).
    pair_psqt_weights: Vec<i32>,
    /// Used for the `HalfKAv2_hm` transform weights, `1024 x 22528`
    /// signed-16 values (field 11).
    half_ka_weights: Vec<i16>,
    /// Used for the `HalfKAv2_hm` PSQT terms, `8 x 22528` values (field
    /// 12).
    half_ka_psqt_weights: Vec<i32>,
    /// Used for the eight material-bucket dense stacks in serialization
    /// order (format-table fields 13a-13i, repeated).
    stacks: Vec<Sf19LayerStack>,
}

impl fmt::Debug for Sf19Nnue {
    /// Used for a compact, tensor-free debug rendering.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter
    ///
    /// # Errors
    ///
    /// Propagates any failure reported by the formatter.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Sf19Nnue")
            .field("description", &self.description)
            .field("network_hash", &format_args!("0x{:08x}", self.network_hash))
            .finish_non_exhaustive()
    }
}

impl Sf19Nnue {
    /// Used for loading a bounded `sf_19` model from disk.
    ///
    /// The declared file length is checked before reading, and the read
    /// itself is capped so a file growing mid-read cannot exceed the
    /// loader limit.
    ///
    /// # Arguments
    ///
    /// * `path` - filesystem location of the serialized model
    ///
    /// # Returns
    ///
    /// The fully validated model.
    ///
    /// # Errors
    ///
    /// Returns an error for I/O failures, oversized files, or malformed
    /// data.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Sf19NnueError> {
        let bytes = read_model_file(path.as_ref(), MAX_UPSTREAM_MODEL_BYTES, "Stockfish 19 NNUE")?;
        Self::from_bytes(&bytes)
    }

    /// Loads and identifies the bounded bytes read from an open regular file.
    ///
    /// The caller supplies the file positioned at byte zero. The returned
    /// SHA-256 describes the exact byte image validated by the model parser.
    ///
    /// # Errors
    ///
    /// Returns a loader error for I/O, size or allocation failure, or an
    /// unsupported or invalid serialized model.
    pub fn load_with_digest(file: std::fs::File) -> Result<(Self, [u8; 32]), Sf19NnueError> {
        let (bytes, digest) =
            read_model_file_with_digest(file, MAX_UPSTREAM_MODEL_BYTES, "Stockfish 19 NNUE")?;
        Ok((Self::from_bytes(&bytes)?, digest))
    }

    /// Used for parsing a complete `sf_19` model, requiring exact EOF.
    ///
    /// Validates the version, network hash, description, feature
    /// transformer hash, and all eight layer-stack hashes before the model
    /// becomes usable, then requires the stream to end exactly on the last
    /// stack's final byte.
    ///
    /// # Arguments
    ///
    /// * `bytes` - complete serialized model
    ///
    /// # Returns
    ///
    /// The fully validated model.
    ///
    /// # Errors
    ///
    /// Returns an error for oversized input, a wrong version word, a wrong
    /// network/feature/per-stack hash, truncated fields, allocation
    /// failure, or trailing bytes after the last stack.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Sf19NnueError> {
        check_buffer_len(bytes.len(), MAX_UPSTREAM_MODEL_BYTES, "Stockfish 19 NNUE")?;
        let mut cursor = Cursor::new(bytes);
        let version = cursor.read_u32("version")?;
        if version != SF19_VERSION {
            return Err(invalid(format!(
                "unsupported Stockfish 19 NNUE version 0x{version:08x}; expected 0x{SF19_VERSION:08x}"
            )));
        }
        let network_hash = cursor.read_u32("network hash")?;
        if network_hash != SF19_NETWORK_HASH {
            return Err(Sf19NnueError::new(
                Sf19NnueErrorKind::UnsupportedArchitecture,
                format!(
                    "unsupported Stockfish 19 NNUE network hash 0x{network_hash:08x}; expected 0x{SF19_NETWORK_HASH:08x}"
                ),
            ));
        }
        let description_len = cursor.read_length("description length", 1 << 20)?;
        let description_bytes = cursor.read_slice(description_len, "description")?;
        let description_text = std::str::from_utf8(description_bytes)
            .map_err(|_| invalid("Stockfish 19 NNUE description is not valid UTF-8"))?;
        let mut description = String::new();
        description
            .try_reserve_exact(description_text.len())
            .map_err(|_| {
                Sf19NnueError::resource_limit("could not reserve Stockfish 19 NNUE description")
            })?;
        description.push_str(description_text);

        let feature_hash = cursor.read_u32("feature-transformer hash")?;
        if feature_hash != SF19_FEATURE_HASH {
            return Err(invalid(format!(
                "Stockfish 19 NNUE feature-transformer hash mismatch: 0x{feature_hash:08x}; expected 0x{SF19_FEATURE_HASH:08x}"
            )));
        }

        let ft_biases = cursor.read_leb_i16_array(FT_BIAS_COUNT, "feature-transformer biases")?;
        let threat_weights = cursor.read_byte_vector(THREAT_WEIGHT_COUNT, "threat weights")?;
        let threat_psqt_weights =
            cursor.read_leb_i32_array(THREAT_PSQT_COUNT, "threat PSQT weights")?;
        let pair_weights = cursor.read_byte_vector(PAIR_WEIGHT_COUNT, "pawn-pair weights")?;
        let pair_psqt_weights =
            cursor.read_leb_i32_array(PAIR_PSQT_COUNT, "pawn-pair PSQT weights")?;
        let half_ka_weights = cursor.read_leb_i16_array(HALF_KA_WEIGHT_COUNT, "HalfKA weights")?;
        let half_ka_psqt_weights =
            cursor.read_leb_i32_array(HALF_KA_PSQT_COUNT, "HalfKA PSQT weights")?;

        let mut stacks = Vec::new();
        reserve_exact(&mut stacks, BUCKET_COUNT, "layer stacks")?;
        for index in 0..BUCKET_COUNT {
            let hash = cursor.read_u32("layer-stack hash")?;
            if hash != SF19_LAYER_STACK_HASH {
                return Err(invalid(format!(
                    "Stockfish 19 NNUE layer-stack hash mismatch at stack {index}: 0x{hash:08x}; expected 0x{SF19_LAYER_STACK_HASH:08x}"
                )));
            }
            stacks.push(Sf19LayerStack::read(&mut cursor)?);
        }

        if !cursor.is_at_end() {
            return Err(invalid(format!(
                "unexpected {} trailing bytes in Stockfish 19 NNUE file",
                cursor.remaining()
            )));
        }

        Ok(Self {
            description,
            network_hash,
            ft_biases,
            threat_weights,
            threat_psqt_weights,
            pair_weights,
            pair_psqt_weights,
            half_ka_weights,
            half_ka_psqt_weights,
            stacks,
        })
    }

    /// Used for testing whether a byte prefix is a Stockfish 19 NNUE
    /// version header.
    ///
    /// # Arguments
    ///
    /// * `bytes` - candidate stream prefix
    ///
    /// # Returns
    ///
    /// `true` when the first four bytes decode to [`SF19_VERSION`].
    #[must_use]
    pub fn has_sf19_header(bytes: &[u8]) -> bool {
        bytes
            .get(..4)
            .and_then(|prefix| prefix.try_into().ok())
            .map(u32::from_le_bytes)
            == Some(SF19_VERSION)
    }

    /// Used for retrieving immutable model metadata.
    ///
    /// # Returns
    ///
    /// A fresh [`Sf19NnueInfo`] combining the fixed `sf_19` architecture
    /// dimensions with the loaded hash and description.
    #[must_use]
    pub fn info(&self) -> Sf19NnueInfo {
        Sf19NnueInfo {
            threat_input_dimensions: THREAT_INPUT_DIMENSIONS,
            pair_input_dimensions: PAIR_INPUT_DIMENSIONS,
            half_ka_input_dimensions: HALF_KA_DIMENSIONS,
            total_input_dimensions: TOTAL_INPUT_DIMENSIONS,
            transformed_dimensions: TRANSFORMED_DIMENSIONS,
            l2: L2,
            l3: L3,
            bucket_count: BUCKET_COUNT,
            network_hash: self.network_hash,
            description: self.description.clone(),
        }
    }
}

/// One material bucket's decomposed raw network output, side-to-move
/// relative, in Stockfish's internal score units (spec section 6's
/// `(psqt, positional)` return pair) -- not centipawns and not the final
/// evaluation, which additionally applies material scaling, optimism, and
/// a fifty-move damper outside the NNUE file entirely (spec section 6's
/// closing note). Modeled on the sibling `upstream_nnue` module's
/// `UpstreamPrediction`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Sf19Prediction {
    /// Used for holding the PSQT half, independently truncated by the output
    /// scale, then saturated to `i32`. Excess magnitude is unavailable for later
    /// cancellation.
    pub psqt: i32,
    /// Used for the dense-network half, already divided by the fixed
    /// output-scale divisor and truncated.
    pub positional: i32,
}

impl Sf19Prediction {
    /// Used for computing the complete side-to-move raw network output.
    ///
    /// Both halves are summed only after each was independently truncated
    /// by the fixed output-scale divisor (spec section 6's `return (psqt / OutputScale,
    /// positional / OutputScale)`, and the specification's verification
    /// section on why summing before dividing would be wrong). Their sum
    /// saturates at the public `i32` boundary without further rounding;
    /// excess magnitude from an already saturated component is unavailable.
    ///
    /// # Returns
    ///
    /// The sum of the PSQT and positional contributions, in internal
    /// score units, saturated to `i32`.
    #[must_use]
    pub const fn internal_units(self) -> i32 {
        self.psqt.saturating_add(self.positional)
    }
}

/// All eight material-bucket predictions for one position, together with
/// which bucket the layer-stack selection rule chose (spec section 6:
/// `bucket = (pos.count<ALL_PIECES>() - 1) / 4`, the same value selecting
/// both the dense stack and the PSQT column).
///
/// Buckets other than [`selected_bucket`](Self::selected_bucket) are not
/// what [`Sf19Nnue::predict`] returns, but they still exercise their own
/// stack's tensors end to end; comparing all eight against the reference
/// engine on a single position is the only check that covers every layer
/// stack (spec's parity-oracle note: "worth about ±1.4 internal units on
/// the other seven").
#[derive(Clone, Copy, Debug)]
pub struct Sf19BucketPredictions {
    /// Used for every bucket's `(psqt, positional)` halves, indexed by
    /// bucket number `0..8`.
    pub buckets: [Sf19Prediction; BUCKET_COUNT],
    /// Used for the bucket the layer-stack selection rule chose for this
    /// position's piece count.
    pub selected_bucket: usize,
}

impl Sf19Nnue {
    /// Used for evaluating every material bucket's raw network output for
    /// one position by a full, non-incremental rebuild of both
    /// perspectives' feature-transformer accumulators (spec sections 5,
    /// 6, and 7): every active `FullThreats`, `PP_3Wide`, and
    /// `HalfKAv2_hm` row is recomputed from the position and summed into
    /// one 1,024-lane accumulator per perspective ("what to build" item
    /// 2), which is then run through all eight dense layer stacks.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Every bucket's `(psqt, positional)` halves, in internal score
    /// units, together with the bucket the layer-stack selection rule
    /// chooses for this position's piece count.
    #[must_use]
    pub fn predict_all_buckets(&self, position: &Position) -> Sf19BucketPredictions {
        let state = self.transform(position);
        let mut buckets = [Sf19Prediction {
            psqt: 0,
            positional: 0,
        }; BUCKET_COUNT];
        for (bucket, prediction) in buckets.iter_mut().enumerate() {
            *prediction = self.propagate_bucket(&state, bucket);
        }

        Sf19BucketPredictions {
            buckets,
            selected_bucket: state.selected_bucket,
        }
    }

    /// Used for rebuilding both perspectives' feature-transformer state for
    /// one position (spec sections 5 and 6).
    ///
    /// Every active `FullThreats`, `PP_3Wide`, and `HalfKAv2_hm` row is
    /// recomputed from the position and summed into one 1,024-lane
    /// accumulator per perspective ("what to build" item 2), which the
    /// pairwise-clipped activation then collapses into the shared
    /// transformed vector every layer stack reads.
    ///
    /// This is the whole of the per-position work, and it does not depend
    /// on which bucket is wanted, which is why the bucket loop lives
    /// outside it.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The transformed vector, both perspectives' PSQT lanes in
    /// side-to-move order, and the bucket the layer-stack selection rule
    /// chooses for this position's piece count.
    fn transform(&self, position: &Position) -> Sf19TransformedState {
        self.transform_seeded(position, None)
    }

    /// Used for rebuilding the transformer with optional `HalfKA` and pawn-pair sums.
    ///
    /// `HalfKA` is the transformer's largest consumer of memory traffic -
    /// its rows are 2,048 bytes against the other two families' 1,024, and
    /// every piece contributes one per perspective, which the row census
    /// measures at 46-50 % of the bytes a rebuild fetches. It is also the
    /// family a search can maintain incrementally for almost nothing, so
    /// `seed` lets a caller supply it already summed.
    ///
    /// Seeding is exact rather than approximate. Transform lanes use `i32`
    /// sums and PSQT lanes use `i64`, with no clamp or saturation, so a sum's
    /// value does not depend on the order the three families are added in;
    /// a seeded accumulator therefore reaches the same lane values as a
    /// full rebuild. The bias belongs to the seed when one is supplied, so
    /// that it is counted exactly once either way.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `seed` - bias-plus-`HalfKA` and separate pawn-pair state for both
    ///   perspectives, or `None` to rebuild every family from the position
    ///
    /// # Returns
    ///
    /// The transformed vector, both perspectives' PSQT lanes in
    /// side-to-move order, and the selected bucket.
    fn transform_seeded(
        &self,
        position: &Position,
        seed: Option<&Sf19HalfKaSlot>,
    ) -> Sf19TransformedState {
        let board = stockfish_board(position);
        let threat_tables = sf19_threat_tables();
        // A seeded call already holds the pair rows, so it does not need the
        // pairs themselves. `Vec::new` does not touch the heap.
        let pawn_pairs = if seed.is_none() {
            enumerate_pawn_pairs(&board)
        } else {
            Vec::new()
        };

        let mut accumulators = match seed {
            Some(slot) => {
                let mut seeded = [
                    Sf19Accumulator {
                        lanes: slot.lanes[0],
                        psqt: slot.psqt[0],
                    },
                    Sf19Accumulator {
                        lanes: slot.lanes[1],
                        psqt: slot.psqt[1],
                    },
                ];
                // The two maintained families are summed here rather than
                // kept summed, because they go stale on different events.
                for perspective in [0_usize, 1_usize] {
                    let accumulator = &mut seeded[perspective];
                    for (lane, &pair) in accumulator
                        .lanes
                        .iter_mut()
                        .zip(&slot.pair_lanes[perspective])
                    {
                        *lane += pair;
                    }
                    for (lane, &pair) in accumulator
                        .psqt
                        .iter_mut()
                        .zip(&slot.pair_psqt[perspective])
                    {
                        *lane += pair;
                    }
                }
                seeded
            }
            None => [
                Sf19Accumulator::seeded(&self.ft_biases),
                Sf19Accumulator::seeded(&self.ft_biases),
            ],
        };

        for perspective in [0_usize, 1_usize] {
            let king_square = find_king(&board, perspective);
            let accumulator = &mut accumulators[perspective];

            for feature in active_full_threats(&board, perspective, threat_tables) {
                add_i8_row(&mut accumulator.lanes, &self.threat_weights, feature);
                add_psqt_row(&mut accumulator.psqt, &self.threat_psqt_weights, feature);
            }
            if seed.is_none() {
                for row in active_pawn_pairs(&pawn_pairs, perspective, king_square) {
                    add_i8_row(&mut accumulator.lanes, &self.pair_weights, row);
                    add_psqt_row(&mut accumulator.psqt, &self.pair_psqt_weights, row);
                }
                for (square, &piece) in board.iter().enumerate() {
                    if piece == 0 {
                        continue;
                    }
                    let feature = half_ka_index(perspective, square, piece, king_square);
                    add_i16_row(&mut accumulator.lanes, &self.half_ka_weights, feature);
                    add_psqt_row(&mut accumulator.psqt, &self.half_ka_psqt_weights, feature);
                }
            }
        }

        let side_to_move = position.side_to_move().index();
        let opponent = 1 - side_to_move;

        let mut transformed = [0_i32; TRANSFORMED_DIMENSIONS];
        write_transformed_half(&accumulators[side_to_move].lanes, &mut transformed, 0);
        write_transformed_half(
            &accumulators[opponent].lanes,
            &mut transformed,
            HALF_TRANSFORMED_DIMENSIONS,
        );

        let selected_bucket = bucket(position.occupancy().count_ones() as usize);

        Sf19TransformedState {
            transformed,
            psqt: accumulators[side_to_move].psqt,
            opponent_psqt: accumulators[opponent].psqt,
            selected_bucket,
        }
    }

    /// Used for running one material bucket's dense layer stack over
    /// already-transformed state (spec sections 6 and 7).
    ///
    /// # Arguments
    ///
    /// * `state` - transformed state from [`Self::transform`]
    /// * `bucket` - material bucket whose stack to run
    ///
    /// # Returns
    ///
    /// That bucket's `(psqt, positional)` halves, in internal score units,
    /// side-to-move relative.
    ///
    /// # Panics
    ///
    /// Panics if `bucket` is not a valid layer-stack index; both callers
    /// pass an index derived from [`BUCKET_COUNT`].
    fn propagate_bucket(&self, state: &Sf19TransformedState, bucket: usize) -> Sf19Prediction {
        // Spec section 6: one truncating division by 2, then a separate
        // truncating division by OUTPUT_SCALE -- not one combined division.
        let psqt_difference = state.psqt[bucket] - state.opponent_psqt[bucket];
        let psqt = ((psqt_difference / 2) / i64::from(OUTPUT_SCALE))
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        // Dense output fits i32 only after this independent scale division.
        let positional = (sf19_propagate(&self.stacks[bucket], &state.transformed)
            / i64::from(OUTPUT_SCALE)) as i32;
        Sf19Prediction { psqt, positional }
    }

    /// Used for evaluating the selected material bucket's raw network
    /// output for one position (spec section 6).
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The selected bucket's `(psqt, positional)` halves, in internal
    /// score units, side-to-move relative.
    #[must_use]
    pub fn predict(&self, position: &Position) -> Sf19Prediction {
        let state = self.transform(position);
        self.propagate_bucket(&state, state.selected_bucket)
    }
}

/// One position's shared feature-transformer state, before any layer
/// stack has run.
///
/// It exists so that the per-position work - which is all of the
/// transformer and none of the dense tail - is paid once whether the
/// caller wants one bucket or all eight. Every field is a pure function of
/// the position, so two callers asking for different buckets of the same
/// position read identical state.
struct Sf19TransformedState {
    /// Used for holding the shared transformed vector, side-to-move half first.
    transformed: [i32; TRANSFORMED_DIMENSIONS],
    /// Used for holding the exact side-to-move PSQT sums, before halving or
    /// output scaling.
    psqt: [i64; BUCKET_COUNT],
    /// Used for holding the exact opponent PSQT sums, retained through
    /// perspective subtraction.
    opponent_psqt: [i64; BUCKET_COUNT],
    /// Used for recording the bucket the layer-stack selection rule chooses here.
    selected_bucket: usize,
}

/// One perspective's full-rebuild feature-transformer state before the
/// pairwise-clipped activation collapses it (spec section 6/7 and "what
/// to build" item 2): the running sum of the feature-transformer bias and
/// every active `FullThreats`, `PP_3Wide`, and `HalfKAv2_hm` row for one
/// king perspective, together with the eight PSQT-bucket lanes those same
/// rows contribute.
struct Sf19Accumulator {
    /// Used for holding the 1,024-lane transform accumulator.
    lanes: [i32; TRANSFORMED_DIMENSIONS],
    /// Used for holding the exact wide PSQT sums; serialized coefficients
    /// remain signed `i32`.
    psqt: [i64; BUCKET_COUNT],
}

impl Sf19Accumulator {
    /// Used for seeding a fresh accumulator with the feature-transformer
    /// biases and zeroed PSQT lanes, matching Stockfish's own
    /// per-perspective reset before active features are added.
    ///
    /// # Arguments
    ///
    /// * `biases` - the model's 1,024 feature-transformer biases
    ///
    /// # Returns
    ///
    /// The seeded accumulator.
    fn seeded(biases: &[i16]) -> Self {
        let mut lanes = [0_i32; TRANSFORMED_DIMENSIONS];
        for (lane, &bias) in lanes.iter_mut().zip(biases) {
            *lane = i32::from(bias);
        }
        Self {
            lanes,
            psqt: [0; BUCKET_COUNT],
        }
    }
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
