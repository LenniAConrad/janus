//! Stockfish small-network (`HalfKAv2_hm`-only) loader and evaluator.
//!
//! Stockfish 17 and 18 ship two networks and choose between them per
//! position: a large one for ordinary play and a **small** one for positions
//! whose material balance already decides them. The small file in this
//! repository, `models/nn-37f18f62d772-small.nnue`, is **3,519,630 bytes**
//! against the 89,153,567 of the network this engine runs.
//!
//! # Relationship to [`crate::upstream_nnue`]
//!
//! The two formats are the same generation. Stream version, header layout,
//! LEB128 transformer encoding, per-component hash words,
//! `WeightScaleBits = 6`, `OutputScale = 16` and the dense-stack topology are
//! shared. The fixed dimensions, feature families, and transformer scale differ:
//!
//! | | `upstream_nnue` | here |
//! |---|---:|---:|
//! | transformed dimensions (L1) | 1,024 | **128** |
//! | FC0 outputs (L2 + 1) | 32 | **16** |
//! | feature families | `HalfKAv2_hm` + `FullThreats` | **`HalfKAv2_hm` only** |
//! | file-scale clipped product | `clamp(a, 0, 255) * clamp(b, 0, 255) / 512` | `clamp(a, 0, 127) * clamp(b, 0, 127) / 128` |
//! | network hash | `0x0256acdf` | **`0x1c103c92`** |
//!
//! So this is a sibling module rather than a second set of dimensions
//! threaded through the existing one: `TRANSFORMED_DIMENSIONS` has 152 uses
//! there, and making it a runtime value would be a large refactor of the
//! evaluator that plays every game. `Cursor`, `AffineLayer`, `half_ka_index`,
//! `half_ka_feature` and the dense activations are reused rather
//! than reimplemented, as with the shared pieces in [`crate::sf19_nnue`].
//!
//! [`SmallNnue::predict`] computes each score directly. [`SmallNnueEvaluator`]
//! reuses sums from the last board it saw for each king square and perspective.
//! Each worker owns 128 entries totalling 48 KiB when the model fits i16
//! accumulator lanes and i32 PSQT sums. Other models use 84 KiB for
//! i32 lanes and i64 sums. The two paths share clipping,
//! material selection, dense propagation and final rounding. FC0 and FC1
//! use an additional 24 KiB of packed weights per model. Serialization
//! always uses the original row order, including FC1 padding.
//!
//! # Verification
//!
//! Every dimension here was read from the Stockfish 17 source, `src/nnue/` in a
//! pinned checkout, and confirmed against Stockfish itself, which prints the
//! shape when it loads the file:
//! `(22528, 128, 15, 32, 1)`.
//!
//! The exact-output oracle is a patched Stockfish 17 trace that evaluates
//! the small network explicitly and records both score halves for all eight
//! buckets as `RAWSMALL` rows in `small-parity/small-reference.txt`.
//! These are side-to-move PSQT and positional integers after `OutputScale`
//! division, before the reference engine's later evaluation postprocessing.
//! `scripts/check.sh` emits Janus rows with `small_raw_eval` and compares them
//! exactly through `scripts/small_parity_check.py`. That leg skips if the model,
//! FEN corpus, reference, or emitter is absent. Agreement covers the recorded
//! positions and buckets for the fixture model; it does not establish parity
//! with Stockfish's network-selection policy or complete search evaluation.

// Parses untrusted input: failures are `Err`, never a panic. Tests keep their
// unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

mod cache;
pub use cache::SmallNnueEvaluator;

use std::fmt;
use std::path::Path;

use janus_core::{Position, Square};
use janus_simd::{Active, Backend as _};

use crate::loader_error::{check_buffer_len, read_model_file, read_model_file_with_digest};
#[cfg(any(test, janus_research_tools))]
use crate::upstream_nnue::LEB128_MAGIC;
#[cfg(janus_research_tools)]
use crate::upstream_nnue::WEIGHT_SCALE_BITS;
use crate::upstream_nnue::{
    add_forward_material, bucket, clipped_relu, dense_stack_hash, half_ka_feature, reserve_exact,
    squared_clipped_relu, AffineLayer, Cursor, NetworkFormat, UpstreamNnueError,
    HALF_KA_DIMENSIONS, HALF_KA_HASH, LAYER_STACKS, MAX_UPSTREAM_MODEL_BYTES, OUTPUT_SCALE,
    UPSTREAM_VERSION,
};

/// Used for matching the accepted architecture-and-feature hash of the small network.
///
/// Recovered by search in `scripts/identify_nnue_architecture.py` and
/// confirmed by Stockfish 17, which prints `(22528, 128, 15, 32, 1)` when it
/// loads the file.
const NETWORK_HASH: u32 = 0x1c10_3c92;

/// Used for sizing the accumulator width per king perspective
/// (`TransformedFeatureDimensionsSmall`).
const TRANSFORMED_DIMENSIONS: usize = 128;

/// Used for sizing one perspective's share of the transformed vector.
///
/// The pairwise clipped product consumes two accumulator lanes per output, so
/// each perspective contributes half the accumulator width and the two
/// together fill [`TRANSFORMED_DIMENSIONS`].
const HALF_TRANSFORMED_DIMENSIONS: usize = TRANSFORMED_DIMENSIONS / 2;

/// Used for sizing the hidden width of the first dense layer (`L2Small`).
const L2: usize = 15;

/// Used for sizing the hidden width of the second dense layer (`L3Small`).
const L3: usize = 32;

/// FC1 stores two zero-input padding columns beyond the 30 active lanes.
const FC1_STRIDE: usize = (L2 * 2).div_ceil(32) * 32;

/// Used for sizing FC0's output count, which carries one lane beyond `L2`.
const FC0_OUTPUT_DIMENSIONS: usize = L2 + 1;

/// Used for counting the material buckets selecting a PSQT column and a dense stack.
const BUCKET_COUNT: usize = 8;
const _: () = assert!(BUCKET_COUNT == LAYER_STACKS);

/// Used for clipping the pairwise clipped product's operands from above.
///
/// Stockfish clips at `127 * 2` and divides the product by 512, but it also
/// **doubles every transformer weight and bias as it reads them**
/// (`FeatureTransformer::scale_weights`, `w[i] = w[i] * 2`). This loader keeps
/// the file's own values, so its accumulator is exactly half of Stockfish's
/// and the clip and divisor halve and quarter with it:
///
/// `clamp(2a, 0, 254) * clamp(2b, 0, 254) / 512`
///   `= 4 * clamp(a, 0, 127) * clamp(b, 0, 127) / 512`
///   `= clamp(a, 0, 127) * clamp(b, 0, 127) / 128`
///
/// which is identical for every input, not merely close - the doubling is
/// exact and factors straight out. Stockfish's own comment calls this
/// "divide the product by 128", which is the undoubled form.
const TRANSFORM_CLIP: i32 = 127;

/// Used for dividing the pairwise clipped product (`>> 7`); see `TRANSFORM_CLIP`.
const TRANSFORM_SHIFT: u32 = 7;

/// Used for computing the transformer's own hash word.
///
/// # Returns
///
/// The feature-set hash mixed with the transformer's output width.
const fn transformer_hash() -> u32 {
    // 128 doubled is 256; the cast cannot truncate, and the constant
    // assertion below fails first if the dimension ever changes to one that
    // could.
    // the transformed width is 128
    #[allow(clippy::cast_possible_truncation)]
    let width = TRANSFORMED_DIMENSIONS as u32;
    HALF_KA_HASH ^ (width * 2)
}

/// One material bucket's dense stack.
struct SmallLayerStack {
    /// Used for the first affine layer, `128 -> 16`.
    fc0: AffineLayer,
    /// Used for the hidden layer consuming squared and ordinary activations.
    fc1: AffineLayer,
    /// Used for the scalar output layer.
    fc2: AffineLayer,
    /// Derived input-quad-major views. Serialized tensors stay in row order.
    fc0_quads: [u8; TRANSFORMED_DIMENSIONS * FC0_OUTPUT_DIMENSIONS],
    fc1_quads: [u8; FC1_STRIDE * L3],
}

impl SmallLayerStack {
    fn new(fc0: AffineLayer, fc1: AffineLayer, fc2: AffineLayer) -> Self {
        fn pack<const N: usize>(layer: &AffineLayer) -> [u8; N] {
            debug_assert_eq!(layer.weights.len(), N);
            let mut quads = [0; N];
            let stride = layer.padded_input_dimensions;
            for (i, row) in layer.weights.chunks_exact(stride).enumerate() {
                for (j, group) in row.chunks_exact(4).enumerate() {
                    let start = (j * layer.output_dimensions + i) * 4;
                    quads[start..start + 4].copy_from_slice(group);
                }
            }
            quads
        }
        Self {
            fc0_quads: pack(&fc0),
            fc1_quads: pack(&fc1),
            fc0,
            fc1,
            fc2,
        }
    }

    /// Used for reading one stack's three affine layers in stream order.
    ///
    /// # Arguments
    ///
    /// * `cursor` - bounded cursor positioned at the stack's hash word
    ///
    /// # Returns
    ///
    /// The decoded stack.
    ///
    /// # Errors
    ///
    /// Returns an error when the stack's hash word is not the architecture
    /// hash, or when any tensor is malformed or truncated.
    fn read(cursor: &mut Cursor<'_>) -> Result<Self, UpstreamNnueError> {
        let hash = cursor.read_u32("small layer stack hash")?;
        if hash != architecture_hash() {
            return Err(UpstreamNnueError::invalid_format(format!(
                "small layer stack hash 0x{hash:08x}; expected 0x{:08x}",
                architecture_hash()
            )));
        }
        Ok(Self::new(
            AffineLayer::read(cursor, TRANSFORMED_DIMENSIONS, FC0_OUTPUT_DIMENSIONS)?,
            AffineLayer::read(cursor, L2 * 2, L3)?,
            AffineLayer::read(cursor, L3, 1)?,
        ))
    }

    /// Used for propagating one transformed vector through the dense tail.
    ///
    /// Mirrors Stockfish's `NetworkArchitecture::propagate`: FC0, then the
    /// squared and ordinary clipped activations concatenated into one `L2 * 2`
    /// vector, then FC1, its clipped activation, and FC2. The byte activations
    /// remain in 0..=127, including the small transformer's clipped products.
    ///
    /// # Arguments
    ///
    /// * `transformed` - the pairwise-clipped transformed vector
    ///
    /// # Returns
    ///
    /// The positional score before output scaling, saturated only if the final
    /// combined affine output and forward-material lane cannot fit in `i32`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Both sets of activations are clipped to 0..=127.
    fn propagate(&self, transformed: &[u8; TRANSFORMED_DIMENSIONS]) -> i32 {
        let mut fc0 = [0_i32; FC0_OUTPUT_DIMENSIONS];
        fc0.copy_from_slice(&self.fc0.biases);
        Active::dense_quads_into(&mut fc0, transformed, &self.fc0_quads);

        // `ac_sqr_0` occupies the low half and `ac_0` the high half, which is
        // the `memcpy` Stockfish performs between the two activations.
        // The serialized FC1 rows are padded to 32. Two zero lanes
        // let vector backends consume the last row block in full.
        let mut activations = [0_u8; FC1_STRIDE];
        for index in 0..L2 {
            activations[index] = squared_clipped_relu(fc0[index]) as u8;
            activations[L2 + index] = clipped_relu(fc0[index]) as u8;
        }

        let mut fc1 = [0_i32; L3];
        fc1.copy_from_slice(&self.fc1.biases);
        Active::dense_quads_into(&mut fc1, &activations, &self.fc1_quads);
        for lane in &mut fc1 {
            *lane = clipped_relu(*lane);
        }

        add_forward_material(self.fc2.forward_single(&fc1), fc0[L2])
    }
}

/// Used for computing the accepted dense-stack architecture hash.
///
/// # Returns
///
/// The chained hash of FC0, two clipped-ReLU stages, FC1, and the output.
const fn architecture_hash() -> u32 {
    dense_stack_hash(TRANSFORMED_DIMENSIONS, FC0_OUTPUT_DIMENSIONS, L3, 1)
}

/// Used for requiring that the constants reproduce the hash the real file
/// carries, or the file would be refused for a reason that is this module's
/// fault rather than the file's. Checked at compile time so a typo cannot reach
/// a load.
const _: () = assert!(
    transformer_hash() ^ architecture_hash() == NETWORK_HASH,
    "the declared dimensions do not reproduce the small network's hash"
);

/// Used for appending one signed LEB128 value.
///
/// The exact inverse of the reader's decoding: seven payload bits per byte,
/// the high bit set while more follow, and the sequence ends on the byte whose
/// sign bit already carries the value's sign. It emits the canonical encoding;
/// decoding and re-encoding nonminimal input preserves the value but may change
/// the bytes, because the reader does not require a minimal representation.
///
/// # Arguments
///
/// * `out` - destination byte buffer
/// * `value` - value to append
#[cfg(any(test, janus_research_tools))]
pub(crate) fn write_signed_leb128(out: &mut Vec<u8>, value: i32) {
    let mut value = i64::from(value);
    loop {
        // `value & 0x7f` is 0..=127 whatever the sign of `value`, so the
        // conversion is total; `try_from` says that in the type.
        let byte = u8::try_from(value & 0x7f).unwrap_or(0);
        value >>= 7;
        let sign_carried = (byte & 0x40 != 0) == (value == -1);
        if (value == 0 || value == -1) && sign_carried {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Used for appending a tensor's marker, encoded byte count and canonical signed LEB128.
///
/// Values are consumed once in stream order directly into `out`; the reserved
/// four-byte count is filled afterwards, leaving any existing prefix intact.
/// Counts exceeding `u32` retain the serializer's saturating length convention.
#[cfg(any(test, janus_research_tools))]
pub(crate) fn write_leb128_block(out: &mut Vec<u8>, values: impl IntoIterator<Item = i32>) {
    out.extend_from_slice(LEB128_MAGIC);
    let length_offset = out.len();
    out.extend_from_slice(&0_u32.to_le_bytes());
    let payload_offset = out.len();
    for value in values {
        write_signed_leb128(out, value);
    }
    let length = u32::try_from(out.len() - payload_offset).unwrap_or(u32::MAX);
    out[length_offset..payload_offset].copy_from_slice(&length.to_le_bytes());
}

/// Reported metadata of a loaded small network.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmallNnueInfo {
    /// Used for reporting the sparse `HalfKAv2_hm` input count.
    pub half_ka_dimensions: usize,
    /// Used for reporting the accumulator width per king perspective.
    pub transformed_dimensions: usize,
    /// Used for reporting the hidden width of the first dense layer.
    pub l2: usize,
    /// Used for reporting the hidden width of the second dense layer.
    pub l3: usize,
    /// Used for reporting the number of material buckets and dense stacks.
    pub buckets: usize,
    /// Used for reporting the file's own description string.
    pub description: String,
}

/// A loaded Stockfish small network.
///
/// Weights are owned outright; the whole structure is about 6.5 MB, which is
/// the point of the module.
pub struct SmallNnue {
    /// Used for holding the per-perspective accumulator biases.
    ft_biases: Vec<i16>,
    /// Used for holding the row-major `[feature][lane]` transformer weights.
    ft_weights: Vec<i16>,
    /// Used for holding the row-major `[feature][bucket]` signed file weights,
    /// widened when summed.
    ft_psqt: Vec<i32>,
    /// Used for holding one dense stack per material bucket.
    stacks: Vec<SmallLayerStack>,
    /// Used for holding the file's own description string.
    description: String,
}

impl fmt::Debug for SmallNnue {
    /// Used for printing shape rather than several megabytes of weights.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter
    ///
    /// # Errors
    ///
    /// Propagates any failure reported by the formatter.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The three weight vectors are several megabytes and their lengths
        // are implied by the dimensions, so shape stands in for them.
        formatter
            .debug_struct("SmallNnue")
            .field("ft_biases", &self.ft_biases.len())
            .field("ft_weights", &self.ft_weights.len())
            .field("ft_psqt", &self.ft_psqt.len())
            .field("stacks", &self.stacks.len())
            .field("half_ka_dimensions", &HALF_KA_DIMENSIONS)
            .field("transformed_dimensions", &TRANSFORMED_DIMENSIONS)
            .field("l2", &L2)
            .field("l3", &L3)
            .field("buckets", &self.stacks.len())
            .field("description", &self.description)
            .finish()
    }
}

impl SmallNnue {
    /// Used for reporting whether a header opens a small network.
    ///
    /// Both this generation's networks share one stream version, so the
    /// architecture hash is what separates them, and it is the second word.
    ///
    /// # Arguments
    ///
    /// * `bytes` - leading bytes of a candidate file
    ///
    /// # Returns
    ///
    /// `true` when the version and architecture hash both match.
    #[must_use]
    pub fn has_small_header(bytes: &[u8]) -> bool {
        bytes.starts_with(&UPSTREAM_VERSION.to_le_bytes())
            && bytes.get(4..8) == Some(&NETWORK_HASH.to_le_bytes())
    }

    /// Used for loading a small network from a file.
    ///
    /// # Arguments
    ///
    /// * `path` - network file to read
    ///
    /// # Returns
    ///
    /// The validated network.
    ///
    /// # Errors
    ///
    /// Returns an [`crate::upstream_nnue::UpstreamNnueErrorKind::Io`] error when the file cannot be
    /// read, a [`crate::upstream_nnue::UpstreamNnueErrorKind::ResourceLimit`] error when its length
    /// exceeds [`MAX_UPSTREAM_MODEL_BYTES`] (measured before anything is
    /// allocated, as for every other loader), or the error of any failed
    /// structural check.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, UpstreamNnueError> {
        let bytes = read_model_file(
            path.as_ref(),
            MAX_UPSTREAM_MODEL_BYTES,
            "Stockfish small NNUE",
        )?;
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
            read_model_file_with_digest(file, MAX_UPSTREAM_MODEL_BYTES, "Stockfish small NNUE")?;
        Ok((Self::from_bytes(&bytes)?, digest))
    }

    /// Used for decoding an owned network from a size-capped complete byte sequence.
    ///
    /// The stream must end exactly where the tensors do; trailing bytes mean
    /// the declared dimensions are wrong, so a successful load is itself
    /// evidence that they are right. The description must be valid UTF-8 and
    /// is copied once into fallibly reserved storage, preserving its bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - the complete network file
    ///
    /// # Returns
    ///
    /// The validated network.
    ///
    /// # Errors
    ///
    /// Returns a resource-limit error for input larger than
    /// [`MAX_UPSTREAM_MODEL_BYTES`] or a failed description reservation, and an
    /// error for a wrong version or hash, malformed UTF-8, a malformed or
    /// truncated tensor, or any trailing byte.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, UpstreamNnueError> {
        check_buffer_len(
            bytes.len(),
            MAX_UPSTREAM_MODEL_BYTES,
            "Stockfish small NNUE",
        )?;
        let mut cursor = Cursor::new(bytes);
        let description =
            cursor.read_preamble(NetworkFormat::Small, UPSTREAM_VERSION, NETWORK_HASH)?;

        let transformer = cursor.read_u32("small transformer hash")?;
        if transformer != transformer_hash() {
            return Err(UpstreamNnueError::invalid_format(format!(
                "small transformer hash 0x{transformer:08x}; expected 0x{:08x}",
                transformer_hash()
            )));
        }
        let ft_biases = cursor.read_leb_i16_array(TRANSFORMED_DIMENSIONS, "transformer biases")?;
        let ft_weights = cursor.read_leb_i16_array(
            TRANSFORMED_DIMENSIONS * HALF_KA_DIMENSIONS,
            "transformer weights",
        )?;
        let ft_psqt =
            cursor.read_leb_i32_array(BUCKET_COUNT * HALF_KA_DIMENSIONS, "transformer psqt")?;

        let mut stacks = Vec::new();
        reserve_exact(&mut stacks, BUCKET_COUNT, "small network dense stacks")?;
        for _ in 0..BUCKET_COUNT {
            stacks.push(SmallLayerStack::read(&mut cursor)?);
        }

        if !cursor.is_at_end() {
            return Err(UpstreamNnueError::invalid_format(format!(
                "{} trailing bytes after the tensors",
                cursor.remaining()
            )));
        }

        Ok(Self {
            ft_biases,
            ft_weights,
            ft_psqt,
            stacks,
            description,
        })
    }

    /// Used for reporting the loaded network's shape and description.
    ///
    /// # Returns
    ///
    /// The metadata block.
    #[must_use]
    pub fn info(&self) -> SmallNnueInfo {
        SmallNnueInfo {
            half_ka_dimensions: HALF_KA_DIMENSIONS,
            transformed_dimensions: TRANSFORMED_DIMENSIONS,
            l2: L2,
            l3: L3,
            buckets: self.stacks.len(),
            description: self.description.clone(),
        }
    }

    /// Used for reporting all buckets' separately scaled `(psqt, positional)`
    /// halves and the selected bucket index, relative to the side to move.
    ///
    /// PSQT sums and subtraction retain the full signed file-weight range;
    /// only an unrepresentable returned half saturates to `i32`. [`Self::predict`]
    /// instead retains that half's wide value until the final score is summed.
    #[must_use]
    pub fn predict_all_buckets(&self, position: &Position) -> ([(i32, i32); BUCKET_COUNT], usize) {
        let features = Self::position_features(position);
        let (transformed, psqt) =
            self.transform::<BUCKET_COUNT>(features, std::array::from_fn(|i| i));
        let buckets = std::array::from_fn(|index| {
            let material = psqt[index] / 2 / i64::from(OUTPUT_SCALE);
            let positional = self.stacks[index].propagate(&transformed) / OUTPUT_SCALE;
            (
                i32::try_from(material).unwrap_or(if material < 0 { i32::MIN } else { i32::MAX }),
                positional,
            )
        });
        (buckets, bucket(position.occupancy().count_ones() as usize))
    }

    /// Keep the training corpus's Stockfish square order. Flipping the ranks
    /// of the occupancy mask lets us visit only occupied squares in that order.
    fn position_features(position: &Position) -> [impl Iterator<Item = usize> + '_; 2] {
        let us = position.side_to_move();
        [us, us.opposite()].map(|color| {
            let mut occupied = position.occupancy().swap_bytes();
            let king = position.king_square(color);
            std::iter::from_fn(move || {
                if occupied == 0 {
                    return None;
                }
                let index = u8::try_from(occupied.trailing_zeros()).ok()?;
                let square = Square::new(index ^ 0x38)?;
                occupied &= occupied - 1;
                Some(half_ka_feature(
                    color.index(),
                    position.piece_at(square)?,
                    square,
                    king,
                ))
            })
        })
    }

    /// Score only the requested material buckets. Search needs one, while
    /// the parity probe asks for every bucket. At most 64 i16 rows plus
    /// bias fit in i32. PSQT differences of i32 rows require i64.
    fn transform<const N: usize>(
        &self,
        features: [impl Iterator<Item = usize>; 2],
        buckets: [usize; N],
    ) -> ([u8; TRANSFORMED_DIMENSIONS], [i64; N]) {
        let mut transformed = [0; TRANSFORMED_DIMENSIONS];
        let mut psqt = [0_i64; N];
        for (half, side) in features.into_iter().enumerate() {
            let mut lanes = [0_i32; TRANSFORMED_DIMENSIONS];
            for (lane, &bias) in lanes.iter_mut().zip(&self.ft_biases) {
                *lane = i32::from(bias);
            }
            let sign = if half == 0 { 1 } else { -1 };
            for feature in side {
                let base = feature * TRANSFORMED_DIMENSIONS;
                for (lane, &weight) in lanes
                    .iter_mut()
                    .zip(&self.ft_weights[base..base + TRANSFORMED_DIMENSIONS])
                {
                    *lane += i32::from(weight);
                }
                for (sum, bucket) in psqt.iter_mut().zip(buckets) {
                    *sum += sign * i64::from(self.ft_psqt[feature * BUCKET_COUNT + bucket]);
                }
            }
            let offset = HALF_TRANSFORMED_DIMENSIONS * half;
            Self::activate(
                &lanes,
                &mut transformed[offset..offset + HALF_TRANSFORMED_DIMENSIONS],
            );
        }
        (transformed, psqt)
    }

    /// Compute one perspective's clipped pairwise products in file scale.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // 0..=127 squared, then divided by 128.
    fn activate<L: Copy + Into<i32>>(lanes: &[L; TRANSFORMED_DIMENSIONS], output: &mut [u8]) {
        debug_assert_eq!(output.len(), HALF_TRANSFORMED_DIMENSIONS);
        for lane in 0..HALF_TRANSFORMED_DIMENSIONS {
            let low = lanes[lane].into().clamp(0, TRANSFORM_CLIP);
            let high = lanes[lane + HALF_TRANSFORMED_DIMENSIONS]
                .into()
                .clamp(0, TRANSFORM_CLIP);
            output[lane] = ((low * high) >> TRANSFORM_SHIFT) as u8;
        }
    }

    /// Used for listing one position's active `HalfKA` features per
    /// perspective, side-to-move first.
    ///
    /// Shared with the float training model so both paths enumerate features
    /// through the same index function; a trainer that enumerated its own
    /// would be training a different network from the one that plays.
    ///
    /// # Arguments
    ///
    /// * `position` - position to enumerate
    ///
    /// # Returns
    ///
    /// Active feature indices for the side to move and the opponent, and the
    /// selected material bucket.
    #[doc(hidden)]
    #[must_use]
    pub fn active_features(position: &Position) -> ([Vec<usize>; 2], usize) {
        let sides = Self::position_features(position).map(Iterator::collect);
        (sides, bucket(position.occupancy().count_ones() as usize))
    }

    /// Score a stored trainer sample with the same integer arithmetic as play.
    ///
    /// # Panics
    ///
    /// Panics for invalid row indices, more than 64 pieces or an invalid bucket.
    #[cfg(janus_research_tools)]
    #[must_use]
    pub fn predict_features(&self, features: &[impl AsRef<[u16]>; 2], bucket: usize) -> i32 {
        let sides = [features[0].as_ref(), features[1].as_ref()];
        assert!(sides.iter().all(|side| side.len() <= 64));
        self.predict_selected(
            sides.map(|side| side.iter().copied().map(usize::from)),
            bucket,
        )
    }

    /// Used for rebuilding both perspectives and returning the selected
    /// bucket's score in internal units, relative to the side to move.
    ///
    /// PSQT and positional halves truncate separately before addition. PSQT
    /// stays wide through that addition to retain cancellation; only the final
    /// scaled sum saturates if it cannot fit in the returned `i32`.
    #[must_use]
    pub fn predict(&self, position: &Position) -> i32 {
        self.predict_selected(
            Self::position_features(position),
            bucket(position.occupancy().count_ones() as usize),
        )
    }

    fn predict_selected(&self, features: [impl Iterator<Item = usize>; 2], bucket: usize) -> i32 {
        let (transformed, [difference]) = self.transform(features, [bucket]);
        self.finish(&transformed, difference, bucket)
    }

    fn finish(
        &self,
        transformed: &[u8; TRANSFORMED_DIMENSIONS],
        difference: i64,
        bucket: usize,
    ) -> i32 {
        // Stockfish divides each half by `OutputScale` **separately** and
        // returns the pair; summing first and dividing once is a different
        // number under truncation, so the order is load-bearing.
        let material = difference / 2 / i64::from(OUTPUT_SCALE);
        let positional = self.stacks[bucket].propagate(transformed) / OUTPUT_SCALE;
        let combined = material + i64::from(positional);
        i32::try_from(combined).unwrap_or(if combined < 0 { i32::MIN } else { i32::MAX })
    }
}

/// Used for serializing this network back into Stockfish's own format.
///
/// Restores the stream tensor order and writes canonical signed LEB128,
/// including for parameters produced by training. The recorded repository
/// fixture round trip requires byte-identical output. The reader also
/// accepts nonminimal LEB128, so other accepted streams can be rewritten
/// with different bytes while preserving their decoded parameters.
///
/// # Returns
///
/// The complete file bytes.
#[cfg(any(test, janus_research_tools))]
#[doc(hidden)]
#[must_use]
pub fn serialize_network(network: &SmallNnue) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&UPSTREAM_VERSION.to_le_bytes());
    out.extend_from_slice(&NETWORK_HASH.to_le_bytes());
    let description = network.description.as_bytes();
    let length = u32::try_from(description.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(description);

    out.extend_from_slice(&transformer_hash().to_le_bytes());
    write_leb128_block(&mut out, network.ft_biases.iter().map(|&v| i32::from(v)));
    write_leb128_block(&mut out, network.ft_weights.iter().map(|&v| i32::from(v)));
    write_leb128_block(&mut out, network.ft_psqt.iter().copied());

    for stack in &network.stacks {
        out.extend_from_slice(&architecture_hash().to_le_bytes());
        for layer in [&stack.fc0, &stack.fc1, &stack.fc2] {
            for &bias in &layer.biases {
                out.extend_from_slice(&bias.to_le_bytes());
            }
            out.extend_from_slice(&layer.weights);
        }
    }
    out
}

/// Hidden float trainer of the small NNUE; see the module docs.
#[doc(hidden)]
#[cfg(janus_research_tools)]
#[rustfmt::skip]
pub mod training;

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
