#![allow(
    // Format dimensions and board coordinates are fixed, range-checked values.
    // Explicit casts keep the scalar port legible and match Java's signed-byte
    // interpretation of serialized int8 weights.
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    // PSQ/PSQT and attacker/attacked names are intentional NNUE terminology.
    clippy::similar_names
)]

//! Stockfish `CURRENT/BIG` NNUE loading and integer inference.
//!
//! This is a deliberately narrow compatibility implementation for the
//! `SFNNv13` `CURRENT/BIG` architecture used by `ChessRTK`'s pinned local model.
//! It is dependency-free, rejects every other architecture hash, and
//! performs complete inference without inference-time allocation. FC0 consumes
//! only nonzero transformed features.
//!
//! Alpha-beta workers maintain per-ply `HalfKA` accumulators when a root has at
//! least 12 pieces. Real moves invalidate both feature families. Evaluation
//! replays pending `HalfKA` row deltas and materializes `FullThreats` from
//! contact differences, with cached rebuilds when an ancestor cannot seed them.
//! Null moves alias the parent's placement state. Low-material roots use
//! sparse full rebuilds for the whole search. The hot integer kernels run on
//! the compile-time-dispatched `simd` backends: portable builds use the
//! zero-`unsafe` scalar backend, AVX2 and AVX-512 builds the audited
//! intrinsic wrappers, with the scalar kernels defining their exact arithmetic.
//! These integer-format choices do not
//! describe compact CRTK float NNUE, which remains a separate full-rebuild
//! implementation.
//!
//! The accepted stream is Stockfish's little-endian version/hash/description
//! header followed by one combined `FullThreats + HalfKAv2_hm` feature
//! transformer and eight material-bucket network stacks. Transformer 16- and
//! 32-bit integer arrays use Stockfish's length-delimited signed LEB128
//! blocks; `FullThreats` transform weights and affine weights are signed
//! bytes, the latter stored in padded row-major matrices. Every architecture
//! hash, block boundary, fixed dimension, and final EOF is checked before the
//! model becomes usable.

use janus_simd as simd;

mod accumulation;
mod contacts;
mod evaluator;
mod half_ka;
mod hash;
mod network;
mod reader;
#[cfg(test)]
mod search_counters;
mod search_state;
mod threat_delta;
mod threat_tables;
mod threats;

pub(crate) use accumulation::{add_psqt_row, sub_psqt_row};
#[cfg(any(test, janus_research_tools))]
use contacts::active_threats;
pub use evaluator::UpstreamNnueEvaluator;
#[cfg(any(test, janus_research_tools))]
use half_ka::active_half_ka;
#[cfg(test)]
use half_ka::half_ka_row_support;
pub(crate) use half_ka::{half_ka_feature, half_ka_index};
pub(crate) use hash::dense_stack_hash;
use hash::{current_big_arch_hash, current_big_feature_hash, current_big_network_hash};
pub(crate) use network::{add_forward_material, clipped_relu, squared_clipped_relu, AffineLayer};
use network::{Architecture, FeatureTransformer};
#[cfg(any(test, janus_research_tools))]
use network::{SparseAffineLayer, SparseTransformedFeatures};
use reader::invalid;
pub(crate) use reader::{reserve_exact, Cursor, NetworkFormat};
#[cfg(test)]
use search_state::move_step;
use search_state::{try_initialized_vec, UpstreamNnueSearchState};
pub(crate) use threat_tables::{threat_orientation, ThreatTables};

#[cfg(test)]
use crate::evaluator::SearchEvaluator;
use crate::evaluator::SearchStateError;
use crate::loader_error::{
    check_buffer_len, loader_error, read_model_file, read_model_file_with_digest,
};
#[cfg(test)]
use janus_core::PieceKind;
use janus_core::{Color, Piece, Position, Square};
#[cfg(test)]
use janus_core::{Move, Undo};
use std::fmt;
use std::path::Path;
#[cfg(test)]
use std::sync::Arc;

/// Used for matching the little-endian version field that opens every
/// accepted Stockfish NNUE stream.
///
/// Loading rejects any input whose first four bytes decode to a different
/// value.
pub const UPSTREAM_VERSION: u32 = 0x7af3_2f20;

/// Used for bounding the model bytes this loader will read or parse.
///
/// Files, buffers, and length-delimited blocks beyond this 512 MiB limit
/// are rejected with [`UpstreamNnueErrorKind::ResourceLimit`].
pub const MAX_UPSTREAM_MODEL_BYTES: usize = 512 * 1024 * 1024;

/// Used for naming the NNUE arithmetic backend compiled into this binary.
///
/// One of `scalar`, `avx2`, `avx512`, or `avx512-vnni`. Backend selection is
/// a compile-time `#[cfg(target_feature)]` alias with no runtime detection,
/// so a given binary always evaluates through exactly one backend and this
/// constant names it. Every backend produces bit-identical output, so the
/// name is a throughput property and never a correctness or determinism
/// one; a default `cargo build --release` on `x86_64` reports `scalar`,
/// because `.cargo/config.toml` adds only `+popcnt`.
///
/// Reported by `janus --version` and by an `info string` in the UCI identity
/// block, so a throughput measurement or a frozen bundle can be attributed
/// to the backend it actually ran.
pub const UPSTREAM_NNUE_BACKEND: &str = simd::ACTIVE_BACKEND_NAME;

/// Used for converting raw accumulator outputs to model-native score units
/// with a fixed divisor.
///
/// Both the PSQT and positional halves of a prediction are divided by this
/// value before being reported. This is the network's output scale, not a
/// normalization to one hundred units per pawn or Stockfish postprocessing.
/// The small and `sf_19` loaders share it, since both generations keep it.
pub(crate) const OUTPUT_SCALE: i32 = 16;
/// Used for shifting fixed-point affine activations back into range.
///
/// Clipped activations and the forward-material lane divide by
/// `1 << WEIGHT_SCALE_BITS` to drop the fractional bits. The small and `sf_19`
/// loaders share it, since both generations keep it.
pub(crate) const WEIGHT_SCALE_BITS: u32 = 6;
/// Used for counting the material-bucket dense networks serialized in
/// CURRENT/BIG.
///
/// One of the eight stacks is selected per evaluation by [`bucket`]; the small
/// and `sf_19` generations keep the same eight material buckets.
pub(crate) const LAYER_STACKS: usize = 8;
/// Used for recognizing the marker preceding each length-delimited
/// compressed integer tensor.
///
/// [`Cursor::begin_leb`] requires this exact byte string before every
/// LEB128 block; the small loader and writer use the same marker.
pub(crate) const LEB128_MAGIC: &[u8] = b"COMPRESSED_LEB128";

/// Used for sizing the sparse `HalfKAv2_hm` feature space.
///
/// Thirty-two horizontally mirrored king buckets, each holding eleven
/// 64-square piece planes. The small and `sf_19` loaders share it.
pub(crate) const HALF_KA_DIMENSIONS: usize = 64 * (11 * 64) / 2;
/// Used for validating the Stockfish type hash of the accepted
/// `HalfKAv2_hm` feature set.
///
/// Enters the combined transformer hash via [`current_big_feature_hash`].
pub(crate) const HALF_KA_HASH: u32 = 0x7f23_4cb8;
/// Used for validating the Stockfish type hash of the accepted
/// `FullThreats` feature set.
///
/// Enters the combined transformer hash via [`current_big_feature_hash`].
const FULL_THREATS_HASH: u32 = 0x8f23_4cb8;
/// Used for sizing the sparse `FullThreats` feature space.
///
/// Also serves as the sentinel index marking unsupported attacker/target
/// combinations in [`ThreatTables`].
const THREAT_DIMENSIONS: usize = 60_720;
/// Used for the number of `FullThreats` rows the index program can ever name.
///
/// The other `THREAT_DIMENSIONS - REACHABLE_THREAT_ROWS` rows are allocated by
/// the offset arithmetic and unreachable for **any** input, legal or not: a
/// same-type attacker/victim pair is semi-excluded, so its `from < to`
/// ordering lane stays at the sentinel and every row that lane would address
/// is dead. The test `the_threat_index_program_can_never_name_6628_of_its_rows`
/// checks this against the index tables.
// Rust 1.75 does not count the `const _` assertion below as a use of this constant.
#[allow(dead_code)]
const REACHABLE_THREAT_ROWS: usize = 54_092;

const _: () = assert!(
    REACHABLE_THREAT_ROWS < THREAT_DIMENSIONS,
    "the rows the index program can name are a strict subset of the allocation"
);

/// Used for the number of `HalfKAv2_hm` rows a legal position can ever
/// address.
///
/// The other `HALF_KA_DIMENSIONS - REACHABLE_HALF_KA_ROWS` = 1,538 rows are
/// allocated and loaded but unreachable for *any* legal position -- not
/// because of a gap in an index program the way `FullThreats`'s dead rows
/// are, but because chess itself forbids them: a piece other than the
/// perspective's own king can never occupy the king's own square and the own
/// king can never occupy any other one, the two kings can never stand within
/// one king-move of each other (the side not to move would be in check), and
/// no pawn can ever stand on the back ranks. Janus refuses every one of
/// those at its own boundaries -- `position.rs:729` for a pawn on the back
/// rank, `position.rs:733` for the side not to move being in check, and
/// one-piece-per-square plus "both sides have exactly one king" for the two
/// king guards. The test `the_half_ka_index_program_can_never_address_1538_of_its_rows`
/// checks the reachable row count.
// Rust 1.75 does not count the `const _` assertion below as a use of this constant.
#[allow(dead_code)]
const REACHABLE_HALF_KA_ROWS: usize = 20_990;
const _: () = assert!(
    REACHABLE_HALF_KA_ROWS < HALF_KA_DIMENSIONS,
    "the rows a legal position can address are a strict subset of the allocation"
);

/// Used for sizing the combined side-to-move/opponent feature-transform
/// output.
///
/// Every accumulator row and each FC0 input vector has this fixed width.
const TRANSFORMED_DIMENSIONS: usize = 1_024;
/// Used for sizing the half of the transformed features allocated to each
/// perspective.
///
/// The pairwise-clipped product combines lanes `i` and
/// `i + HALF_TRANSFORMED_DIMENSIONS` of one perspective accumulator.
const HALF_TRANSFORMED_DIMENSIONS: usize = TRANSFORMED_DIMENSIONS / 2;
/// Used for counting the non-forward outputs of the first affine layer.
///
/// Index `L2` of the FC0 output is the separate forward-material lane.
const L2: usize = 31;
/// Used for sizing the second affine layer.
///
/// The hidden layer consumes `L2 * 2` activations and produces this many
/// outputs.
const L3: usize = 32;
/// Used for sizing the sparse first affine layer's output, including its
/// forward lane.
const FC0_OUTPUT_DIMENSIONS: usize = L2 + 1;
/// Used for sizing the scratch the second affine layer is propagated over.
///
/// Stockfish serializes every affine row padded to a multiple of 32, and FC1's
/// logical `L2 * 2` inputs round up to this. Model loading checks the constant
/// against the stride it actually read.
const FC1_PADDED_INPUT_DIMENSIONS: usize = (L2 * 2).div_ceil(32) * 32;

/// Used for sizing the width FC1 is actually propagated over, chosen by the
/// active backend.
///
/// The two widths give bit-identical results: the lanes between `L2 * 2` and
/// the serialized stride are zero, and a weight times zero is zero whatever
/// the model happened to serialize into its padding. Which is faster is a
/// property of the kernel, not of the arithmetic, so it is selected the same
/// way `LANES` is.
///
/// A vector build takes the padded width, because `L2 * 2` is not a multiple
/// of any backend's lane count and the chunked kernel would otherwise finish
/// every one of FC1's thirty-two output rows with a fourteen-element scalar
/// tail.
///
/// A portable build takes the logical width, because the scalar kernel is a
/// flat loop with no tail to remove, so the extra lanes are pure added work.
const FC1_PROPAGATION_DIMENSIONS: usize = if <simd::Active as simd::Backend>::PREFERS_PADDED_INPUT {
    FC1_PADDED_INPUT_DIMENSIONS
} else {
    L2 * 2
};
/// Used for sizing the combined sparse input covered by the serialized
/// PSQT table.
///
/// `FullThreats` rows precede `HalfKA` rows in the combined serialization.
const TOTAL_INPUT_DIMENSIONS: usize = HALF_KA_DIMENSIONS + THREAT_DIMENSIONS;
/// Used for bounding active `HalfKA` features at the maximum occupied
/// squares representable by a chess board.
const MAX_ACTIVE_HALF_KA: usize = 64;
/// Used for gating per-ply `HalfKA` copies on sufficient root material.
const MIN_INCREMENTAL_PIECES: u32 = 12;

/// Used for selecting White in Stockfish piece-code and perspective
/// arithmetic, in both the `CURRENT/BIG` and `sf_19` index programs.
pub(crate) const WHITE: usize = 0;
/// Used for selecting Black in Stockfish piece-code and perspective
/// arithmetic.
pub(crate) const BLACK: usize = 1;
/// Used for encoding the pawn type component of a Stockfish piece code.
pub(crate) const PAWN: usize = 1;
/// Used for encoding the knight type component of a Stockfish piece code.
pub(crate) const KNIGHT: usize = 2;
/// Used for encoding the bishop type component of a Stockfish piece code.
pub(crate) const BISHOP: usize = 3;
/// Used for encoding the rook type component of a Stockfish piece code.
pub(crate) const ROOK: usize = 4;
/// Used for encoding the queen type component of a Stockfish piece code.
pub(crate) const QUEEN: usize = 5;
/// Used for encoding the king type component of a Stockfish piece code.
pub(crate) const KING: usize = 6;

/// Used for iterating every non-empty Stockfish piece code in color/type
/// order.
///
/// Drives the deterministic construction of [`ThreatTables`].
pub(crate) const ALL_PIECES: [usize; 12] = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14];
/// Used for counting the attacked-piece class lanes available to each
/// attacker piece code.
///
/// Indexed by Stockfish piece code; kings and empty codes have no lanes.
const NUM_VALID_TARGETS: [usize; 16] = [0, 6, 10, 8, 8, 10, 0, 0, 0, 6, 10, 8, 8, 10, 0, 0];
/// Used for mapping attacker and attacked piece types to `FullThreats`
/// class offsets.
///
/// Rows are indexed by `attacker_type - 1` and columns by
/// `attacked_type - 1`; `-1` excludes an unsupported combination.
const THREAT_MAP: [[i32; 6]; 6] = [
    [0, 1, -1, 2, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [-1, -1, -1, -1, -1, -1],
];

/// Used for enumerating knight target deltas in the order that reproduces
/// Stockfish pseudo-attack ordering.
///
/// Shared with the `sf_19` loader; no `sf_18`/`sf_19` difference affects it.
pub(crate) const KNIGHT_DELTAS: [(i32, i32); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
/// Used for enumerating all adjacent king target deltas.
pub(crate) const KING_DELTAS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
/// Used for tracing the diagonal ray directions of bishops.
pub(crate) const BISHOP_DIRECTIONS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
/// Used for tracing the orthogonal ray directions of rooks.
pub(crate) const ROOK_DIRECTIONS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
/// Used for tracing queen ray directions, diagonals before orthogonals.
pub(crate) const QUEEN_DIRECTIONS: [(i32, i32); 8] = [
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
];

/// Stable failure category for upstream model loading.
///
/// Callers can match on this instead of parsing diagnostic text; the
/// variants are deliberately coarse and stable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UpstreamNnueErrorKind {
    /// Used for indicating a filesystem or stream failure.
    Io,
    /// Used for indicating truncated, inconsistent, or otherwise malformed
    /// serialization.
    InvalidFormat,
    /// Used for indicating a well-formed Stockfish header for an
    /// architecture not implemented here.
    UnsupportedArchitecture,
    /// Used for indicating a file or requested allocation that exceeds a
    /// fixed bound.
    ResourceLimit,
}

loader_error! {
    /// Error returned by [`UpstreamNnue`] loading.
    ///
    /// Pairs a machine-stable [`UpstreamNnueErrorKind`] with human-readable
    /// diagnostic text naming the rejected field or operation.
    pub struct UpstreamNnueError {
        kind: UpstreamNnueErrorKind,
        io: "Stockfish NNUE I/O failed",
        new: pub(crate)
    }
}

impl UpstreamNnueError {
    /// Transfer the diagnostic and I/O cause to the SF19 reader without
    /// copying an owned message or allocating for a static one.
    pub(crate) fn into_parts(
        self,
    ) -> (
        UpstreamNnueErrorKind,
        std::borrow::Cow<'static, str>,
        Option<std::io::Error>,
    ) {
        (self.kind, self.message, self.source)
    }
}

/// Metadata for a loaded CURRENT/BIG model.
///
/// Captures the fixed architecture dimensions together with the hash and
/// description read from the serialized header.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UpstreamNnueInfo {
    /// Used for reporting the format label; currently always `SFNNv13`.
    pub variant: &'static str,
    /// Used for reporting the network size; currently always `BIG`.
    pub size: &'static str,
    /// Used for reporting the total sparse feature dimensions.
    pub input_features: usize,
    /// Used for reporting the feature-transform output width.
    pub transformed_dimensions: usize,
    /// Used for reporting the first dense hidden width (not including the
    /// forward lane).
    pub l2: usize,
    /// Used for reporting the second dense hidden width.
    pub l3: usize,
    /// Used for reporting the architecture hash stored in the file header.
    pub hash: u32,
    /// Used for reporting the UTF-8 model description.
    pub description: String,
}

/// Decomposed CURRENT/BIG network output, from the side-to-move perspective.
///
/// Both halves have been divided by the private `OUTPUT_SCALE`; components
/// outside `i32` saturate. [`UpstreamPrediction::internal_units`] returns
/// their saturating sum.
/// The values remain model-native units, without pawn normalization or
/// Stockfish's later evaluation postprocessing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UpstreamPrediction {
    /// Used for holding the material/PSQT contribution after the network's
    /// output-scale division.
    pub psqt: i32,
    /// Used for holding the dense-network contribution after the network's
    /// output-scale division.
    pub positional: i32,
}

impl UpstreamPrediction {
    /// Used for converting halved PSQT and dense outputs to the public component widths.
    ///
    /// Each division truncates toward zero. PSQT cancellation takes place in
    /// `i64` before scaling; only an out-of-range returned component saturates.
    fn from_raw(psqt: i64, positional: i32) -> Self {
        Self {
            psqt: i32::try_from(psqt / i64::from(OUTPUT_SCALE)).unwrap_or(if psqt < 0 {
                i32::MIN
            } else {
                i32::MAX
            }),
            positional: positional / OUTPUT_SCALE,
        }
    }

    /// Used for computing the complete side-to-move score.
    ///
    /// # Returns
    ///
    /// The saturating sum of the returned PSQT and positional components in
    /// model-native units. A saturated component cannot recover excess magnitude.
    #[must_use]
    pub const fn internal_units(self) -> i32 {
        self.psqt.saturating_add(self.positional)
    }

    /// Historical alias for [`Self::internal_units`]. No pawn normalization is applied.
    #[deprecated(note = "Use internal_units() for the unnormalized model score")]
    #[must_use]
    pub const fn centipawns(self) -> i32 {
        self.internal_units()
    }
}

/// Validated model tensors for Stockfish CURRENT/BIG integer inference.
///
/// Owns every validated tensor of one loaded model together with the
/// deterministically rebuilt `FullThreats` lookup tables; all inference
/// entry points borrow this state immutably and use the compile-time-selected
/// arithmetic backend. The architecture hash identifies tensor layout, not
/// model content; callers recording a model identity must hash its file bytes.
pub struct UpstreamNnue {
    /// Used for retaining the UTF-8 description copied from the serialized
    /// header.
    description: String,
    /// Used for retaining the validated combined feature-transformer and
    /// architecture hash.
    network_hash: u32,
    /// Used for the sparse HalfKA/FullThreats transform and PSQT
    /// parameters.
    transformer: FeatureTransformer,
    /// Used for the eight dense networks selected by material count.
    stacks: Vec<Architecture>,
    /// Used for the deterministically rebuilt feature-index lookup tables.
    threat_tables: ThreatTables,
}

impl fmt::Debug for UpstreamNnue {
    /// Used for printing metadata without dumping the model's large
    /// parameter tensors.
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
            .debug_struct("UpstreamNnue")
            .field("description", &self.description)
            .field("network_hash", &format_args!("0x{:08x}", self.network_hash))
            .field("variant", &"SFNNv13")
            .field("size", &"BIG")
            .finish_non_exhaustive()
    }
}

impl UpstreamNnue {
    /// Used for loading a bounded CURRENT/BIG model from disk.
    ///
    /// The declared file length is checked before reading, and the read
    /// itself is capped so a file growing mid-read cannot exceed the loader
    /// limit.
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
    /// Returns an error for I/O failures, oversized files, malformed data, or
    /// a Stockfish architecture other than the explicitly supported one.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, UpstreamNnueError> {
        let bytes = read_model_file(path.as_ref(), MAX_UPSTREAM_MODEL_BYTES, "Stockfish NNUE")?;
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
    pub fn load_with_digest(file: std::fs::File) -> Result<(Self, [u8; 32]), UpstreamNnueError> {
        let (bytes, digest) =
            read_model_file_with_digest(file, MAX_UPSTREAM_MODEL_BYTES, "Stockfish NNUE")?;
        Ok((Self::from_bytes(&bytes)?, digest))
    }

    /// Used for parsing a complete CURRENT/BIG model, requiring exact EOF.
    ///
    /// Validates the version, network hash, description, feature-transformer
    /// hash, and all eight layer-stack hashes before the model becomes
    /// usable. These hashes identify the architecture, not the weights. Integer
    /// fields are range-checked individually; the parser does not prove that
    /// arbitrary coefficients keep every later inference sum within `i32`.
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
    /// Returns an error for oversized input, malformed fields, inconsistent
    /// hashes or tensor shapes, allocation failure, or trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, UpstreamNnueError> {
        check_buffer_len(bytes.len(), MAX_UPSTREAM_MODEL_BYTES, "Stockfish NNUE")?;
        let mut cursor = Cursor::new(bytes);
        let network_hash = current_big_network_hash();
        let description =
            cursor.read_preamble(NetworkFormat::CurrentBig, UPSTREAM_VERSION, network_hash)?;

        let feature_hash = cursor.read_u32("feature-transformer hash")?;
        if feature_hash != current_big_feature_hash() {
            return Err(invalid(format!(
                "Stockfish NNUE feature-transformer hash mismatch: 0x{feature_hash:08x}"
            )));
        }
        let transformer = FeatureTransformer::read(&mut cursor)?;

        let mut stacks = Vec::new();
        reserve_exact(&mut stacks, LAYER_STACKS, "layer stacks")?;
        for bucket in 0..LAYER_STACKS {
            let hash = cursor.read_u32("layer-stack hash")?;
            if hash != current_big_arch_hash() {
                return Err(invalid(format!(
                    "Stockfish NNUE layer-stack hash mismatch at bucket {bucket}: 0x{hash:08x}"
                )));
            }
            stacks.push(Architecture::read(&mut cursor)?);
        }
        if !cursor.is_at_end() {
            return Err(invalid(format!(
                "unexpected {} trailing bytes in Stockfish NNUE file",
                cursor.remaining()
            )));
        }

        let threat_tables = ThreatTables::current()?;
        Ok(Self {
            description,
            network_hash,
            transformer,
            stacks,
            threat_tables,
        })
    }

    /// Used for testing whether a byte prefix is a Stockfish NNUE version
    /// header.
    ///
    /// # Arguments
    ///
    /// * `bytes` - candidate stream prefix
    ///
    /// # Returns
    ///
    /// `true` when the first four bytes decode to [`UPSTREAM_VERSION`].
    #[must_use]
    pub fn has_upstream_header(bytes: &[u8]) -> bool {
        bytes.starts_with(&UPSTREAM_VERSION.to_le_bytes())
    }

    /// Used for retrieving immutable model metadata.
    ///
    /// # Returns
    ///
    /// A fresh [`UpstreamNnueInfo`] combining the fixed CURRENT/BIG
    /// dimensions with the loaded hash and description.
    #[must_use]
    pub fn info(&self) -> UpstreamNnueInfo {
        UpstreamNnueInfo {
            variant: "SFNNv13",
            size: "BIG",
            input_features: TOTAL_INPUT_DIMENSIONS,
            transformed_dimensions: TRANSFORMED_DIMENSIONS,
            l2: L2,
            l3: L3,
            hash: self.network_hash,
            description: self.description.clone(),
        }
    }

    /// Used for evaluating a position with a full rebuild and no inference-time allocation.
    ///
    /// Rebuilds both perspectives from scratch, selects the material
    /// bucket, and propagates the sparse transformed features through that
    /// bucket's dense stack.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The decomposed side-to-move prediction in model-native units after each
    /// half's `OUTPUT_SCALE` division.
    ///
    /// # Panics
    ///
    /// Panics if `position` lacks either king. Public position constructors
    /// reject such states. PSQT sums and perspective subtraction use `i64`;
    /// public components saturate after scaling. Each feature family's
    /// transformer sums wrap in `i16`, then widen before being combined.
    #[must_use]
    pub fn predict(&self, position: &Position) -> UpstreamPrediction {
        let board = stockfish_board(position);
        let piece_count = board.pieces().filter(|&piece| piece != 0).count();
        let bucket = bucket(piece_count);
        let transformed = self
            .transformer
            .transform(position, &board, bucket, &self.threat_tables);
        let positional = self.stacks[bucket].propagate(&transformed.features);
        UpstreamPrediction::from_raw(transformed.psqt, positional)
    }

    /// Return the raw network score from the side to move.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The summed PSQT and positional contributions of [`Self::predict`],
    /// without pawn normalization or additional Stockfish postprocessing.
    ///
    /// # Panics
    ///
    /// Has the same position and numeric requirements as [`Self::predict`].
    #[must_use]
    pub fn evaluate_internal_units(&self, position: &Position) -> i32 {
        self.predict(position).internal_units()
    }

    /// Historical alias for [`Self::evaluate_internal_units`]. No pawn normalization is applied.
    ///
    /// # Panics
    ///
    /// Has the same position and numeric requirements as [`Self::predict`].
    #[deprecated(note = "Use evaluate_internal_units() for the unnormalized model score")]
    #[must_use]
    pub fn evaluate_centipawns(&self, position: &Position) -> i32 {
        self.evaluate_internal_units(position)
    }
}

/// Stockfish square order, with one byte per square. Zero is empty.
/// Only widen a code when it becomes an index into a feature table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StockfishBoard {
    /// White pieces use 1..=6 and black pieces use 9..=14.
    codes: [u8; 64],
}

impl StockfishBoard {
    /// A blank board for a new placement or an unused search slot.
    pub(crate) const EMPTY: Self = Self { codes: [0; 64] };

    /// Return the piece code at a Stockfish square.
    #[inline]
    pub(crate) fn piece(&self, square: usize) -> usize {
        usize::from(self.codes[square])
    }

    /// Visit every square in feature order, including empty squares.
    #[inline]
    pub(crate) fn pieces(&self) -> impl Iterator<Item = usize> + '_ {
        self.codes.iter().copied().map(usize::from)
    }
}

/// Convert the occupied squares of a Janus position to Stockfish codes.
pub(crate) fn stockfish_board(position: &Position) -> StockfishBoard {
    let mut board = StockfishBoard::EMPTY;
    for square in Square::in_bitboard(position.occupancy()) {
        board.codes[stockfish_square(square)] =
            position.piece_at(square).map_or(0, stockfish_piece);
    }
    board
}

/// Used for converting a Janus `A8 = 0` square to Stockfish's `A1 = 0`
/// numbering.
///
/// # Arguments
///
/// * `square` - Janus square
///
/// # Returns
///
/// The vertically flipped Stockfish square index.
pub(crate) const fn stockfish_square(square: Square) -> usize {
    (square.index() ^ 0x38) as usize
}

/// Used for converting a Janus piece to Stockfish's color/type code.
///
/// # Arguments
///
/// * `piece` - Janus piece
///
/// # Returns
///
/// The one-based type component, with `8` added for Black pieces.
const fn stockfish_piece(piece: Piece) -> u8 {
    piece.kind as u8
        + 1
        + if matches!(piece.color, Color::Black) {
            8
        } else {
            0
        }
}

/// Fixed-capacity sparse feature list used by hot inference paths.
///
/// The capacity is a board-derived compile-time bound, so collection never
/// allocates.
struct ActiveFeatures<const CAPACITY: usize> {
    /// Used for the preallocated feature slots.
    values: [usize; CAPACITY],
    /// Used for counting the initialized slots at the start of `values`.
    len: usize,
}

impl<const CAPACITY: usize> ActiveFeatures<CAPACITY> {
    /// Used for creating an empty feature list without touching the heap.
    ///
    /// # Returns
    ///
    /// A zero-length list backed by a fixed array.
    const fn new() -> Self {
        Self {
            values: [0; CAPACITY],
            len: 0,
        }
    }

    /// Used for adding one feature within the board-derived capacity
    /// bound.
    ///
    /// # Arguments
    ///
    /// * `feature` - sparse feature index to record
    ///
    /// # Panics
    ///
    /// Panics when the fixed capacity is exhausted.
    fn push(&mut self, feature: usize) {
        assert!(
            self.len < CAPACITY,
            "NNUE active feature count exceeded its board-derived bound"
        );
        self.values[self.len] = feature;
        self.len += 1;
    }

    /// Used for viewing exactly the initialized features in deterministic
    /// scan order.
    ///
    /// # Returns
    ///
    /// The recorded features.
    fn as_slice(&self) -> &[usize] {
        &self.values[..self.len]
    }
}

/// Used for locating a king in a validated Stockfish-coded board.
///
/// # Arguments
///
/// * `board` - Stockfish-coded piece placement
/// * `color` - Stockfish color selector of the requested king
///
/// # Returns
///
/// The Stockfish square holding the king.
///
/// # Panics
///
/// Panics when the board lacks the requested king; callers derive the board
/// from a validated [`Position`].
#[allow(clippy::expect_used)] // Invariant: Janus-core positions contain both kings.
pub(crate) fn find_king(board: &StockfishBoard, color: usize) -> usize {
    let king = make_piece(color, KING);
    board
        .pieces()
        .position(|piece| piece == king)
        .expect("janus-core positions contain both kings")
}

/// Used for combining Stockfish color and type components into one piece
/// code.
///
/// # Arguments
///
/// * `color` - Stockfish color selector
/// * `piece_type` - Stockfish type component
///
/// # Returns
///
/// The combined piece code, with `8` added for Black.
pub(crate) const fn make_piece(color: usize, piece_type: usize) -> usize {
    piece_type + if color == BLACK { 8 } else { 0 }
}

/// Used for extracting the three-bit type component from a Stockfish
/// piece code.
///
/// # Arguments
///
/// * `piece` - Stockfish piece code
///
/// # Returns
///
/// The type component in `PAWN..=KING`, or `0` for empty.
pub(crate) const fn type_of(piece: usize) -> usize {
    piece & 7
}

/// Used for extracting the color selector from a Stockfish piece code.
///
/// # Arguments
///
/// * `piece` - Stockfish piece code
///
/// # Returns
///
/// [`WHITE`] or [`BLACK`].
pub(crate) const fn color_of(piece: usize) -> usize {
    piece >> 3
}

/// Used for retrieving the zero-based file of a Stockfish-numbered
/// square.
///
/// # Arguments
///
/// * `square` - Stockfish square
///
/// # Returns
///
/// The file in `0..8`.
pub(crate) const fn file(square: usize) -> usize {
    square & 7
}

/// Used for retrieving the zero-based rank of a Stockfish-numbered
/// square.
///
/// # Arguments
///
/// * `square` - Stockfish square
///
/// # Returns
///
/// The rank in `0..8`.
pub(crate) const fn rank(square: usize) -> usize {
    square >> 3
}

/// Used for combining a zero-based file and rank into Stockfish square
/// numbering.
///
/// # Arguments
///
/// * `file` - zero-based file
/// * `rank` - zero-based rank
///
/// # Returns
///
/// The Stockfish square index.
pub(crate) const fn square(file: usize, rank: usize) -> usize {
    rank * 8 + file
}

/// Used for testing whether signed file/rank coordinates lie on the
/// chessboard.
///
/// # Arguments
///
/// * `file` - candidate file
/// * `rank` - candidate rank
///
/// # Returns
///
/// `true` when both coordinates are within `0..8`.
pub(crate) const fn on_board(file: i32, rank: i32) -> bool {
    file >= 0 && file < 8 && rank >= 0 && rank < 8
}

/// Visits a bishop, rook, or queen's targets from nearest to farthest on
/// each ray. A visitor returning false ends the current ray.
#[inline]
pub(crate) fn visit_slider_targets(
    piece_type: usize,
    from: usize,
    mut visit: impl FnMut(usize) -> bool,
) {
    let directions: &[(i32, i32)] = match piece_type {
        BISHOP => &BISHOP_DIRECTIONS,
        ROOK => &ROOK_DIRECTIONS,
        _ => &QUEEN_DIRECTIONS,
    };
    for &(file_delta, rank_delta) in directions {
        let mut target_file = file(from) as i32 + file_delta;
        let mut target_rank = rank(from) as i32 + rank_delta;
        while on_board(target_file, target_rank) {
            if !visit(square(target_file as usize, target_rank as usize)) {
                break;
            }
            target_file += file_delta;
            target_rank += rank_delta;
        }
    }
}

/// Used for selecting one of eight four-piece material buckets.
///
/// # Arguments
///
/// * `piece_count` - total occupied squares
///
/// # Returns
///
/// `(piece_count - 1) / 4` capped at the last bucket; zero pieces map to
/// bucket zero. The small and `sf_19` loaders select their stack and PSQT
/// column with this function too.
pub(crate) fn bucket(piece_count: usize) -> usize {
    if piece_count == 0 {
        0
    } else {
        ((piece_count - 1) / 4).min(LAYER_STACKS - 1)
    }
}

/// Hidden offline-training surface over the engine's feature enumeration; see the module docs.
#[doc(hidden)]
#[cfg(janus_research_tools)]
#[rustfmt::skip]
pub mod training;

/// Hidden feature-extraction surface for the offline data generator; see the module docs.
#[doc(hidden)]
#[cfg(janus_research_tools)]
#[rustfmt::skip]
pub mod datagen;

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
