//! Dependency-free scalar inference for `ChessRTK`'s `LC0J` residual CNN.
//!
//! This is deliberately a loader for the repository's documented little-
//! endian `LC0J` v1 format, not a loader for arbitrary upstream Leela files.
//! It feeds the classical 112-plane encoder (shared with BT4's `Classical112`
//! format) with bounded real-position history for MCTS, and implements
//! residual and squeeze/excitation blocks, the mapped 73-plane policy, and a
//! WDL value head. Missing older slots use the oldest position's double-push
//! predecessor when recorded, or repeat the oldest placement otherwise.
//! Unavailable LC0 repetition flags remain zero. All tensors are shape checked
//! before allocation or use.
//!
//! The `LC0J` v1 container is little-endian and dimension-first. Every
//! convolution, dense layer, squeeze/excitation unit, and policy map is stored
//! with explicit sizes followed by length-prefixed finite `f32` tensors. The
//! parser validates those declarations against the residual architecture and
//! requires exact EOF before constructing reusable inference buffers.
//!
//! This file holds the public surface: the error and metadata types, the
//! prediction result, the [`CnnModel`] handle and its `MctsEvaluator`
//! implementation. The container grammar and its size limits are in `parse`,
//! the layer parameters, workspace and per-layer arithmetic in `layers`, and
//! the encoding, trunk and head passes and output conversion in `inference`.

mod inference;
mod layers;
mod parse;

pub use inference::{encode_position, raw_policy_index};

use crate::bt4_encoding::{self, HISTORY};
use crate::evaluator::{Evaluator, MctsEvaluator, PolicyValue};
use crate::history_window::HistoryWindow;
use crate::loader_error::{check_buffer_len, loader_error, read_model_file};
use inference::{
    encode_history_into, encode_position_into, map_policy, run_policy_head, run_trunk,
    run_value_head, wdl_to_centipawns,
};
use janus_core::{Move, Position};
use layers::{try_reserved_vec, Weights, Workspace};
use parse::parse_weights;
use std::path::Path;

/// Used for sizing LC0's classical input representation at 112 planes.
///
/// The classical encoder produces eight history slots of thirteen planes each
/// plus eight auxiliary planes, giving `8 * 13 + 8 = 112` channels of 64
/// squares apiece. It is the width of the shared BT4 `Classical112` encoder.
pub const INPUT_CHANNELS: usize = bt4_encoding::INPUT_CHANNELS;
/// Used for sizing the uncompressed 73-plane policy representation.
///
/// Every one of the 64 origin squares owns 73 move planes (56 queen-style
/// slides, 8 knight jumps, and 9 underpromotions), giving 4,672 entries.
pub const RAW_POLICY_SIZE: usize = 73 * 64;
/// Used for bounding the largest `LC0J` file accepted by this scalar backend.
///
/// Both the file loader and the in-memory parser reject inputs above this
/// 256 MiB ceiling before any tensor allocation takes place.
pub const MAX_MODEL_BYTES: usize = 256 * 1024 * 1024;
/// Used for bounding the dependency-free CPU worker team accepted for one
/// CNN inference.
///
/// The pinned 10x128 model scales at four workers; larger scoped teams lose
/// throughput to thread creation and heterogeneous-core imbalance.
pub const MAX_INFERENCE_THREADS: usize = 4;

/// Used for sizing every channel-major board plane at 64 cells.
///
/// All convolution, plane-fill, and bias loops in this module iterate over
/// exactly one 8x8 board of squares per channel.
const BOARD_SQUARES: usize = 64;
/// Used for fixing the number of win/draw/loss value-head logits at three.
///
/// The parser rejects models declaring any other value-head output count.
const WDL_OUTPUTS: usize = 3;

/// Broad failure category for loading or invoking an LC0J model.
///
/// Every [`CnnError`] carries exactly one of these stable categories so
/// callers can branch on the failure class without parsing the diagnostic
/// message.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CnnErrorKind {
    /// Used for indicating a filesystem or stream failure.
    Io,
    /// Used for indicating malformed LC0J data or invalid encoded input.
    InvalidFormat,
    /// Used for indicating a recognized magic/version outside the implemented
    /// LC0J v1 contract.
    UnsupportedFormat,
    /// Used for indicating that a fixed safety limit is exceeded or a
    /// validated model allocation cannot be admitted.
    ResourceLimit,
}

loader_error! {
    /// Error returned by the LC0J loader or encoded-input API.
    ///
    /// Pairs a stable [`CnnErrorKind`] category with a human-readable diagnostic
    /// naming the rejected field or operation.
    pub struct CnnError { kind: CnnErrorKind, io: "LC0J I/O failed" }
}

/// Shape and size metadata for a validated model.
///
/// Produced by the parser after every dimension has been checked against the
/// residual architecture; the copy stored inside [`CnnModel`] is returned by
/// [`CnnModel::info`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CnnInfo {
    /// Used for reporting the input plane count; v1 models usable here always
    /// contain 112.
    pub input_channels: usize,
    /// Used for reporting the width of the residual trunk.
    pub trunk_channels: usize,
    /// Used for reporting the number of residual blocks.
    pub residual_blocks: usize,
    /// Used for reporting the number of output planes before policy-map
    /// compression.
    pub policy_channels: usize,
    /// Used for reporting the number of channels entering the dense value
    /// head.
    pub value_channels: usize,
    /// Used for reporting the number of mapped policy entries; always 4,672
    /// here.
    pub policy_size: usize,
    /// Used for reporting the total number of floating-point parameters.
    pub parameter_count: usize,
}

/// Policy and value prediction from the side-to-move perspective.
///
/// Returned by [`CnnModel::predict`] and [`CnnModel::predict_encoded`] after
/// running the trunk, the mapped policy head, and the WDL value head.
#[derive(Clone, Debug, PartialEq)]
pub struct CnnPrediction {
    /// Used for storing mapped logits indexed by [`raw_policy_index`].
    pub policy: Vec<f32>,
    /// Used for storing probabilities ordered win, draw, loss.
    pub wdl: [f32; WDL_OUTPUTS],
    /// Used for storing the expected result `win - loss`.
    pub value: f32,
}

/// Loaded CPU LC0J policy/value network with reusable inference buffers.
///
/// Convolution arithmetic remains scalar and preserves per-output summation
/// order; an optional bounded worker team computes disjoint output channels.
#[derive(Debug)]
pub struct CnnModel {
    /// Used for storing the immutable network tensors and policy map.
    weights: Weights,
    /// Used for storing model-sized mutable scratch state, requiring
    /// `&mut self` for inference.
    workspace: Workspace,
    /// Used for storing the output-channel workers used inside each
    /// convolution.
    inference_threads: usize,
    /// Used for storing the newest eight real UCI positions ending at the
    /// configured MCTS root and the path extended by one simulation.
    history: HistoryWindow,
}

impl CnnModel {
    /// Used for loading and validating a little-endian `LC0J` v1 model.
    ///
    /// The file size is checked against [`MAX_MODEL_BYTES`] before the bytes
    /// are read, the read is capped at one byte past the limit to detect
    /// growth, and the buffer is then handed to [`CnnModel::from_bytes`].
    ///
    /// # Arguments
    ///
    /// * `path` - filesystem location of the `LC0J` model file
    ///
    /// # Returns
    ///
    /// A fully validated model with freshly allocated inference buffers.
    ///
    /// # Errors
    ///
    /// Returns [`CnnError`] for I/O failures, an unsupported file family or
    /// version, malformed tensors, or a fixed resource-limit violation.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CnnError> {
        let bytes = read_model_file(path.as_ref(), MAX_MODEL_BYTES, "LC0J")?;
        Self::from_bytes(&bytes)
    }

    /// Used for parsing an exact LC0J v1 byte sequence.
    ///
    /// On success the parsed `Weights` are paired with a matching
    /// `Workspace`, one inference thread, and empty root and active MCTS
    /// histories.
    ///
    /// # Arguments
    ///
    /// * `bytes` - complete little-endian `LC0J` v1 container
    ///
    /// # Returns
    ///
    /// A fully validated model with freshly allocated inference buffers.
    ///
    /// # Errors
    ///
    /// Returns [`CnnError`] when the byte sequence is oversized, unsupported,
    /// truncated, non-finite, shape-inconsistent, or has trailing data.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CnnError> {
        check_buffer_len(bytes.len(), MAX_MODEL_BYTES, "LC0J")?;
        let weights = parse_weights(bytes)?;
        let workspace = Workspace::try_new(&weights)?;
        Ok(Self {
            weights,
            workspace,
            inference_threads: 1,
            history: HistoryWindow::from_reserved(
                try_reserved_vec(HISTORY, "root history")?,
                try_reserved_vec(HISTORY, "active history")?,
            ),
        })
    }

    /// Used for retrieving validated model metadata.
    ///
    /// # Returns
    ///
    /// The [`CnnInfo`] shape and parameter-count summary recorded at parse
    /// time.
    #[must_use]
    pub const fn info(&self) -> CnnInfo {
        self.weights.info
    }

    /// Used for selecting the bounded output-channel team used by each
    /// convolution.
    ///
    /// Zero is treated as one and values above [`MAX_INFERENCE_THREADS`] are
    /// capped. Requested teams of two or three use scalar convolution.
    ///
    /// # Arguments
    ///
    /// * `threads` - requested worker-team size
    pub fn set_inference_threads(&mut self, threads: usize) {
        let bounded = threads.clamp(1, MAX_INFERENCE_THREADS);
        self.inference_threads = if bounded < MAX_INFERENCE_THREADS {
            1
        } else {
            MAX_INFERENCE_THREADS
        };
    }

    /// Used for retrieving the configured convolution worker count.
    ///
    /// # Returns
    ///
    /// Either one or [`MAX_INFERENCE_THREADS`], as decided by
    /// [`CnnModel::set_inference_threads`].
    #[must_use]
    pub const fn inference_threads(&self) -> usize {
        self.inference_threads
    }

    /// Used for retaining the newest eight real game positions ending at an
    /// MCTS root.
    ///
    /// Passing an empty slice clears temporal context. A later path whose root
    /// differs from the final retained position falls back to that supplied
    /// root, preventing stale UCI history from crossing games or FEN commands.
    ///
    /// # Arguments
    ///
    /// * `history_oldest_to_newest` - real game positions, oldest first,
    ///   ending at the intended MCTS root
    pub fn set_root_history(&mut self, history_oldest_to_newest: &[Position]) {
        self.history.set_root(history_oldest_to_newest);
    }

    /// Used for encoding and evaluating one position, including the full
    /// mapped policy.
    ///
    /// Both heads use the single-position classical encoding, which fills older
    /// slots with the recorded double-push predecessor when available.
    ///
    /// # Arguments
    ///
    /// * `position` - position evaluated from the side-to-move perspective
    ///
    /// # Returns
    ///
    /// The mapped policy logits, WDL probabilities, and expected value.
    #[must_use]
    pub fn predict(&mut self, position: &Position) -> CnnPrediction {
        encode_position_into(position, &mut self.workspace.encoded);
        self.predict_current_encoded()
    }

    /// Used for evaluating caller-provided channel-major `[112][64]` planes.
    ///
    /// The input is validated for exact length and finiteness before being
    /// copied into the workspace and run through both heads.
    ///
    /// # Arguments
    ///
    /// * `encoded` - channel-major classical input planes
    ///
    /// # Returns
    ///
    /// The mapped policy logits, WDL probabilities, and expected value.
    ///
    /// # Errors
    ///
    /// Returns [`CnnError`] when the input has the wrong length or contains a
    /// non-finite value.
    pub fn predict_encoded(&mut self, encoded: &[f32]) -> Result<CnnPrediction, CnnError> {
        let expected = self.weights.info.input_channels * BOARD_SQUARES;
        if encoded.len() != expected {
            return Err(CnnError::invalid_format(format!(
                "encoded LC0J input contains {} floats; expected {expected}",
                encoded.len()
            )));
        }
        if encoded.iter().any(|value| !value.is_finite()) {
            return Err(CnnError::invalid_format(
                "encoded LC0J input contains a non-finite value",
            ));
        }
        self.workspace.encoded.copy_from_slice(encoded);
        Ok(self.predict_current_encoded())
    }

    /// Used for running both heads for the planes already stored in
    /// `workspace.encoded`.
    ///
    /// Executes the trunk, policy head, and value head in order, expands the
    /// mapped policy, and derives the expected value as `win - loss`.
    ///
    /// # Returns
    ///
    /// The complete prediction for the currently encoded planes.
    fn predict_current_encoded(&mut self) -> CnnPrediction {
        run_trunk(&self.weights, &mut self.workspace, self.inference_threads);
        run_policy_head(&self.weights, &mut self.workspace, self.inference_threads);
        let wdl = run_value_head(&self.weights, &mut self.workspace, self.inference_threads);
        let policy = map_policy(&self.workspace.policy_planes, &self.weights.policy_map);
        CnnPrediction {
            policy,
            wdl,
            value: wdl[0] - wdl[2],
        }
    }

    /// Used for running only the value path for alpha-beta evaluation.
    ///
    /// Encodes through the FEN-only entry point and skips the policy head
    /// entirely.
    ///
    /// # Arguments
    ///
    /// * `position` - position evaluated from the side-to-move perspective
    ///
    /// # Returns
    ///
    /// Normalized win/draw/loss probabilities.
    fn evaluate_value(&mut self, position: &Position) -> [f32; WDL_OUTPUTS] {
        encode_position_into(position, &mut self.workspace.encoded);
        run_trunk(&self.weights, &mut self.workspace, self.inference_threads);
        run_value_head(&self.weights, &mut self.workspace, self.inference_threads)
    }

    /// Used for running both heads and extracting finite logits for
    /// representable legal moves.
    ///
    /// The encoder uses the bounded real-position window when it ends at the
    /// queried position, or a single-position window otherwise. It fills
    /// missing older slots using the oldest position's recorded double-push
    /// predecessor when available. Moves without a classical policy
    /// representation, moves the model's map marks with `-1`, and non-finite
    /// logits are all skipped.
    ///
    /// # Arguments
    ///
    /// * `position` - position evaluated from the side-to-move perspective
    /// * `legal_moves` - legal moves whose logits should be extracted
    ///
    /// # Returns
    ///
    /// A [`PolicyValue`] holding `win - loss`, the draw probability, and the
    /// per-move logits.
    ///
    /// # Panics
    ///
    /// Panics only if a negative policy-map entry survives the preceding
    /// skip, which the explicit `mapped < 0` check prevents.
    fn evaluate_policy_and_value(
        &mut self,
        position: &Position,
        legal_moves: &[Move],
    ) -> PolicyValue {
        if self.history.ends_at(position) {
            encode_history_into(self.history.active(), &mut self.workspace.encoded);
        } else {
            encode_position_into(position, &mut self.workspace.encoded);
        }
        run_trunk(&self.weights, &mut self.workspace, self.inference_threads);
        run_policy_head(&self.weights, &mut self.workspace, self.inference_threads);
        let wdl = run_value_head(&self.weights, &mut self.workspace, self.inference_threads);
        let mut logits = Vec::with_capacity(legal_moves.len());
        for &mv in legal_moves {
            let Some(raw_index) = raw_policy_index(position, mv) else {
                continue;
            };
            let Some(&mapped) = self.weights.policy_map.get(raw_index) else {
                continue;
            };
            // A negative entry marks a move without a policy plane.
            let Ok(mapped) = usize::try_from(mapped) else {
                continue;
            };
            let Some(&logit) = self.workspace.policy_planes.get(mapped) else {
                continue;
            };
            if logit.is_finite() {
                logits.push((mv, logit));
            }
        }
        PolicyValue::with_logits(wdl[0] - wdl[2], wdl[1], logits)
    }

    /// Used for resetting the active MCTS window to a matching configured
    /// root history.
    ///
    /// When the supplied root equals the newest retained root-history
    /// position the whole retained window is copied; otherwise the window
    /// restarts from the supplied root alone, discarding stale history.
    ///
    /// # Arguments
    ///
    /// * `root` - root position of the MCTS path about to be walked
    fn begin_path(&mut self, root: &Position) {
        self.history.begin_path(root);
    }

    /// Used for appending one descendant while retaining the network's
    /// eight-slot window.
    ///
    /// A position equal to the current newest entry is ignored; otherwise the
    /// oldest entry is dropped once the window holds eight positions.
    ///
    /// # Arguments
    ///
    /// * `position` - descendant position selected by the current simulation
    fn append_path_position(&mut self, position: &Position) {
        self.history.append(position);
    }
}

impl Evaluator for CnnModel {
    /// Used for converting the value head's WDL distribution to a centipawn
    /// score.
    ///
    /// # Arguments
    ///
    /// * `position` - position evaluated from the side-to-move perspective
    ///
    /// # Returns
    ///
    /// A bounded Elo-logit centipawn score.
    fn evaluate(&mut self, position: &Position) -> i32 {
        wdl_to_centipawns(self.evaluate_value(position))
    }
}

impl MctsEvaluator for CnnModel {
    /// Used for returning a normalized value plus logits for representable
    /// legal moves.
    ///
    /// # Arguments
    ///
    /// * `position` - position evaluated from the side-to-move perspective
    /// * `legal_moves` - legal moves whose logits should be extracted
    ///
    /// # Returns
    ///
    /// A [`PolicyValue`] holding `win - loss`, the draw probability, and the
    /// per-move logits.
    fn evaluate_policy_value(&mut self, position: &Position, legal_moves: &[Move]) -> PolicyValue {
        self.evaluate_policy_and_value(position, legal_moves)
    }

    /// Used for rebuilding the bounded temporal window at the start of one
    /// MCTS path.
    ///
    /// # Arguments
    ///
    /// * `root` - root position of the MCTS path about to be walked
    fn begin_mcts_path(&mut self, root: &Position) {
        self.begin_path(root);
    }

    /// Used for adding one selected descendant to the active temporal window.
    ///
    /// # Arguments
    ///
    /// * `position` - descendant position selected by the current simulation
    fn mcts_path_position(&mut self, position: &Position) {
        self.append_path_position(position);
    }
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
