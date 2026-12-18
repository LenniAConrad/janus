#![allow(
    // Fixed architecture dimensions fit every destination type. Transcendental
    // results intentionally narrow at the Java reference's f64-to-f32 boundary.
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

//! Cache-conscious scalar inference for the pinned full CRTK BT4 v2 network.
//!
//! Activations use feature-major `[feature][token]` storage. A dense output
//! worker consequently reads each row-major weight once and applies it to the
//! contiguous 64-token lane, instead of re-reading the 706 MiB parameter set
//! once per token. One scoped team serves the CPU stages of each prediction.
//! Helpers own disjoint output chunks, and each output retains its original
//! accumulation order.
//!
//! This file holds the public surface: the model metadata and prediction types,
//! the [`Bt4Network`] handle with its backend selection, GPU admission and
//! `Evaluator` implementation, and the fixed architecture dimensions. The typed
//! parameter set and its loader are in `weights`, the slice-level dense,
//! activation, normalization and attention kernels in `kernels`, and the
//! activation workspace with the body, policy and value passes in `forward`.

mod forward;
mod kernels;
/// Startup tensor stream for the versioned `OpenCL` helper.
#[cfg(feature = "gpu")]
mod upload;
mod weights;
mod workers;

use crate::bt4::{
    Bt4Activation, Bt4Architecture, Bt4Error, Bt4ErrorKind, Bt4InputEmbedding, Bt4InputFormat,
    Bt4Model,
};
use crate::bt4_encoding::{
    encode_fen_history_into, encode_history_into, encode_lc0_fen_position_into,
    gather_legal_internal_logits, Bt4EncodingError, HISTORY,
};
pub use crate::bt4_encoding::{INPUT_CHANNELS, INTERNAL_POLICY_SIZE, POLICY_SIZE, TOKENS};
use crate::bt4_gpu::{Bt4Backend, Bt4BackendStatus};
#[cfg(feature = "gpu")]
use crate::bt4_gpu::{
    Bt4GpuClient, Bt4GpuError, INPUT_FLOATS as GPU_INPUT_FLOATS, POLICY_FLOATS as GPU_POLICY_FLOATS,
};
use crate::evaluator::{Evaluator, PolicyValue};
use crate::history_window::HistoryWindow;
use crate::loader_error::try_filled_vec;
use forward::{run_body, run_policy, run_value, Workspace};
use janus_core::{Move, Position};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use weights::{load_weights, Weights};

/// Used for capping the scoped CPU team accepted by the scalar dense kernels.
pub const MAX_INFERENCE_THREADS: usize = 16;

/// Execution widths shared by the loader, workspace and forward passes.
#[derive(Clone, Copy, Debug)]
struct Widths {
    /// Per-token preprocessor output features.
    preproc: usize,
    /// Per-token transformer and policy projection features.
    embedding: usize,
    /// Number of transformer encoder blocks.
    layers: usize,
    /// Independent attention heads in each body block.
    heads: usize,
    /// Hidden size of the input and body feed-forward layers.
    ffn: usize,
    /// Per-token smolgen compression features.
    smolgen_channels: usize,
    /// Hidden features of the first smolgen vector projection.
    smolgen_hidden: usize,
    /// Generated smolgen coefficients per attention head.
    smolgen_per_head: usize,
    /// Per-token value projection and first value dense output widths.
    value: usize,
}

/// The only profile admitted by the public BT4 loader.
const PINNED_WIDTHS: Widths = Widths {
    preproc: 512,
    embedding: 1_024,
    layers: 15,
    heads: 32,
    ffn: 1_536,
    smolgen_channels: 32,
    smolgen_hidden: 256,
    smolgen_per_head: 256,
    value: 128,
};

/// Used for counting the attention-bias cells generated for one head.
const ATTENTION_MAP: usize = TOKENS * TOKENS;
/// Used for counting the leading input features consumed by `PE_DENSE`
/// preprocessing.
const PREPROC_CHANNELS: usize = 12;
/// Used for sizing the win/draw/loss output.
const WDL_OUTPUTS: usize = 3;

/// Used for checking whether an architecture is the exact full v2 shape
/// implemented by this scalar backend.
///
/// # Arguments
///
/// * `architecture` - decoded container architecture header
///
/// # Returns
///
/// `true` only when every dimension, activation, and v2 extension flag
/// matches the pinned network.
#[must_use]
pub(crate) const fn architecture_supported(architecture: &Bt4Architecture) -> bool {
    matches_profile(architecture, PINNED_WIDTHS)
}

/// Checks v2 input, architecture widths, and operation flags before typing
/// weights. The tensor cursor checks dimensions absent from the header.
const fn matches_profile(architecture: &Bt4Architecture, widths: Widths) -> bool {
    if !matches!(
        architecture.input_embedding,
        Bt4InputEmbedding::PositionDense
    ) || architecture.input_channels != INPUT_CHANNELS as u32
        || architecture.tokens != TOKENS as u32
        || architecture.embedding_size != widths.embedding as u32
        || architecture.encoder_layers != widths.layers as u32
        || architecture.attention_heads != widths.heads as u32
        || architecture.policy_size != POLICY_SIZE as u32
    {
        return false;
    }
    let extension = &architecture.v2;
    extension.ffn_hidden_size == widths.ffn as u32
        && extension.smolgen_hidden_channels == widths.smolgen_channels as u32
        && extension.smolgen_hidden_size == widths.smolgen_hidden as u32
        && extension.smolgen_per_head_dim == widths.smolgen_per_head as u32
        && extension.smolgen_global_size == ATTENTION_MAP as u32
        && matches!(extension.default_activation, Bt4Activation::Mish)
        && matches!(extension.smolgen_activation, Bt4Activation::Swish)
        && matches!(extension.ffn_activation, Bt4Activation::Mish)
        && extension.has_input_preproc
        && extension.has_input_embedding_ffn
        && extension.has_input_gates
        && extension.has_smolgen
}

/// Shape and size metadata for a validated executable model.
///
/// Every dimension mirrors the pinned full BT4 v2 network confirmed by
/// `architecture_supported`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bt4Info {
    /// Used for recording the board-plane interpretation required before
    /// inference.
    pub input_format: Bt4InputFormat,
    /// Used for recording the number of caller-provided channel-major input
    /// features.
    pub input_channels: usize,
    /// Used for recording the number of square tokens processed together.
    pub tokens: usize,
    /// Used for recording the main transformer feature width.
    pub embedding_size: usize,
    /// Used for recording the number of body transformer blocks.
    pub encoder_layers: usize,
    /// Used for recording the number of attention heads in every body block.
    pub attention_heads: usize,
    /// Used for recording the compressed policy-logit count.
    pub policy_size: usize,
    /// Used for recording the total finite parameters retained by the
    /// network.
    pub parameter_count: u64,
}

/// Complete policy and WDL prediction from the encoded side-to-move view.
///
/// The policy is already gathered into compressed LC0 order; the value is
/// derived from the WDL head.
#[derive(Clone, Debug, PartialEq)]
pub struct Bt4Prediction {
    /// Used for holding the geometry-compressed attention-policy logits.
    pub policy: Vec<f32>,
    /// Used for holding the probabilities ordered win, draw, loss.
    pub wdl: [f32; WDL_OUTPUTS],
    /// Used for holding the expected game result, computed as win minus
    /// loss.
    pub value: f32,
}

/// Loaded scalar BT4 policy/value network with reusable inference buffers.
///
/// The model is intentionally mutable at prediction time because all large
/// activations are retained and overwritten. Create one network per concurrent
/// search; its internal dense workers remain bounded by
/// [`MAX_INFERENCE_THREADS`].
#[derive(Debug)]
pub struct Bt4Network {
    /// Used for holding the immutable finite parameters.
    weights: Arc<Weights>,
    /// Used for holding the reusable activations.
    workspace: Workspace,
    /// Used for selecting scoped output-feature workers for large dense
    /// layers.
    inference_threads: usize,
    /// Used for retaining at most eight real game positions ending at the
    /// configured search root, plus the positions on the current MCTS
    /// descent.
    history: HistoryWindow,
    /// Used for holding the persistent fault-isolated `OpenCL` helper when GPU
    /// execution was admitted.
    #[cfg(feature = "gpu")]
    gpu: Option<Bt4GpuClient>,
    /// Used for reporting the requested and active execution backend to UCI
    /// callers.
    backend_status: Bt4BackendStatus,
    /// Number of neutral predictions substituted in the current MCTS invocation.
    prediction_failures: u64,
    /// First substitution reason, retained once to keep diagnostics bounded.
    first_prediction_failure: Option<Bt4Error>,
}

impl Bt4Network {
    /// Used for opening, structurally validating, bulk-decoding, and typing
    /// the pinned full BT4 v2 model.
    ///
    /// # Arguments
    ///
    /// * `path` - model container path
    ///
    /// # Returns
    ///
    /// CPU-backed network ready for prediction.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] for I/O or format failures, non-finite parameters,
    /// resource-limit violations, unsupported BT4 variants, or scratch
    /// allocation failure.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Bt4Error> {
        let model = Bt4Model::open(path)?;
        Self::from_model(&model, PINNED_WIDTHS)
    }

    /// Builds an executable network after checking the supplied execution profile.
    fn from_model(model: &Bt4Model, widths: Widths) -> Result<Self, Bt4Error> {
        if !matches_profile(model.architecture(), widths) {
            return Err(Bt4Error::new(
                Bt4ErrorKind::UnsupportedShape,
                model.inference_unavailable_reason(),
            ));
        }
        let history = HistoryWindow::from_reserved(
            history_window("BT4 root history")?,
            history_window("BT4 active history")?,
        );
        let weights = load_weights(model, widths)?;
        let workspace = Workspace::new(&weights)?;
        Ok(Self {
            weights: Arc::new(weights),
            workspace,
            inference_threads: 1,
            history,
            #[cfg(feature = "gpu")]
            gpu: None,
            backend_status: Bt4BackendStatus::cpu(0),
            prediction_failures: 0,
            first_prediction_failure: None,
        })
    }

    /// Used for opening the pinned model and selecting CPU or persistent
    /// `OpenCL` execution.
    ///
    /// `Auto` attempts the helper and records an observable CPU fallback reason
    /// if process startup, model upload, or numerical admission fails. An
    /// explicit NVIDIA, AMD, or Intel request returns an error instead of
    /// silently changing backend. Every GPU candidate must agree with scalar CPU
    /// inference on complete zero-input and start-position policy/WDL predictions
    /// before it is admitted.
    ///
    /// # Arguments
    ///
    /// * `path` - model container path
    /// * `backend` - execution backend selection policy
    /// * `device` - zero-based vendor-local device index
    ///
    /// # Returns
    ///
    /// Network whose backend status reports the admitted execution backend.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] for the same model failures as [`Self::load`]. An
    /// explicitly selected GPU also returns [`Bt4ErrorKind::Backend`] when its
    /// helper is unavailable, malformed, times out, or fails admission.
    pub fn load_with_backend(
        path: impl AsRef<Path>,
        backend: Bt4Backend,
        device: usize,
    ) -> Result<Self, Bt4Error> {
        let mut network = Self::load(path)?;
        network.configure_backend(backend, device)?;
        Ok(network)
    }

    /// Used for retrieving validated executable model metadata.
    #[must_use]
    pub fn info(&self) -> Bt4Info {
        self.weights.info
    }

    /// Switch execution backends while keeping the loaded weights, history,
    /// and workspace. Identical requests keep the current backend, including
    /// any CPU fallback. CPU selection needs no access to the file.
    ///
    /// A new GPU request streams the resident validated weights to the helper.
    /// Admission compares the helper predictions against the CPU forward pass
    /// using the configured inference thread count.
    ///
    /// # Errors
    ///
    /// An explicit GPU startup or admission failure retains the current
    /// backend and returns an error. An automatic failure switches to CPU
    /// and records the reason in the backend status.
    pub fn configure_backend(
        &mut self,
        backend: Bt4Backend,
        device: usize,
    ) -> Result<(), Bt4Error> {
        if self.backend_status.requested() == backend
            && self.backend_status.device_index() == device
        {
            return Ok(());
        }
        if backend == Bt4Backend::Cpu {
            self.backend_status = Bt4BackendStatus::cpu(device);
            #[cfg(feature = "gpu")]
            {
                self.gpu = None;
            }
            return Ok(());
        }
        self.configure_gpu(backend, device)
    }

    /// Admit a replacement helper before releasing the current one. Automatic
    /// fallback publishes CPU status and releases any previous helper.
    #[cfg(feature = "gpu")]
    fn configure_gpu(&mut self, backend: Bt4Backend, device: usize) -> Result<(), Bt4Error> {
        debug_assert_eq!(GPU_INPUT_FLOATS, INPUT_CHANNELS * TOKENS);
        debug_assert_eq!(GPU_POLICY_FLOATS, INTERNAL_POLICY_SIZE);
        let weights = Arc::clone(&self.weights);
        let candidate = Bt4GpuClient::connect(backend, device, move |input| {
            upload::write_weights(input, &weights)
        })
        .map_err(|error| backend_error(&error))
        .and_then(|mut client| {
            self.admit_gpu(&mut client)?;
            Ok(client)
        });
        match candidate {
            Ok(client) => {
                self.backend_status = client.status().clone();
                self.gpu = Some(client);
            }
            Err(error) if backend == Bt4Backend::Auto => {
                self.backend_status = Bt4BackendStatus::fallback(device, error.to_string());
                self.gpu = None;
            }
            Err(error) => return Err(error),
        }
        Ok(())
    }

    /// Resolve an automatic request to CPU and refuse explicit GPU requests
    /// in a build without a helper client.
    #[cfg(not(feature = "gpu"))]
    fn configure_gpu(&mut self, backend: Bt4Backend, device: usize) -> Result<(), Bt4Error> {
        if backend == Bt4Backend::Auto {
            self.backend_status =
                Bt4BackendStatus::fallback(device, "GPU support was not compiled into this build");
            Ok(())
        } else {
            Err(Bt4Error::new(
                Bt4ErrorKind::Backend,
                format!("BT4 backend {backend} unavailable: GPU support was not compiled into this build"),
            ))
        }
    }

    /// Used for requiring complete zero-input and start-position CPU/GPU
    /// predictions to agree within the declared FP32 cross-device tolerances
    /// before GPU use is reported active.
    ///
    /// The CPU reference uses the configured inference team and clears the
    /// workspace before and after probing.
    ///
    /// # Arguments
    ///
    /// * `client` - connected helper candidate under admission
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when probe allocation, encoding, GPU prediction,
    /// or the tolerance comparison fails.
    #[cfg(feature = "gpu")]
    fn admit_gpu(&mut self, client: &mut Bt4GpuClient) -> Result<(), Bt4Error> {
        let mut baseline_policy = zeroed(GPU_POLICY_FLOATS, "BT4 admission CPU policy")?;
        let mut candidate_policy = zeroed(GPU_POLICY_FLOATS, "BT4 admission GPU policy")?;
        let admission = (|| {
            self.workspace.clear();
            self.admit_gpu_workspace(client, &mut baseline_policy, &mut candidate_policy)?;

            self.workspace.clear();
            encode_lc0_fen_position_into(&Position::start(), &mut self.workspace.encoded)
                .map_err(|error| encoding_error(&error))?;
            self.admit_gpu_workspace(client, &mut baseline_policy, &mut candidate_policy)
        })();
        self.workspace.clear();
        admission
    }

    /// Used for comparing every policy and WDL output for the encoding
    /// currently in the workspace.
    ///
    /// # Arguments
    ///
    /// * `client` - connected helper candidate under admission
    /// * `baseline_policy` - destination for the scalar CPU policy
    /// * `candidate_policy` - destination for the helper policy
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when CPU or GPU prediction fails or any output
    /// exceeds the admission tolerances.
    #[cfg(feature = "gpu")]
    fn admit_gpu_workspace(
        &mut self,
        client: &mut Bt4GpuClient,
        baseline_policy: &mut [f32],
        candidate_policy: &mut [f32],
    ) -> Result<(), Bt4Error> {
        let baseline_wdl = self.run_cpu_workspace()?;
        baseline_policy.copy_from_slice(&self.workspace.internal_policy);
        let candidate_wdl = client
            .predict(&self.workspace.encoded, candidate_policy)
            .map_err(|error| backend_error(&error))?;
        validate_gpu_admission(
            baseline_policy,
            candidate_policy,
            baseline_wdl,
            candidate_wdl,
        )
    }

    /// Used for selecting one to sixteen deterministic scoped dense workers.
    ///
    /// Zero becomes one and larger values are capped. Small operations retain
    /// their scalar path even when a larger team is configured.
    ///
    /// # Arguments
    ///
    /// * `threads` - requested worker count, clamped to
    ///   `1..=MAX_INFERENCE_THREADS`
    pub fn set_inference_threads(&mut self, threads: usize) {
        self.inference_threads = threads.clamp(1, MAX_INFERENCE_THREADS);
    }

    /// Used for retrieving the configured maximum worker count.
    #[must_use]
    pub const fn inference_threads(&self) -> usize {
        self.inference_threads
    }

    /// Used for retrieving the requested and currently active execution
    /// backend.
    #[must_use]
    pub const fn backend_status(&self) -> &Bt4BackendStatus {
        &self.backend_status
    }

    /// Used for retaining the newest eight real game positions ending at an
    /// MCTS root.
    ///
    /// Passing an empty slice clears temporal context. A search path whose root
    /// differs from the final retained position also falls back to the supplied
    /// root, preventing stale UCI history from leaking between games.
    ///
    /// # Arguments
    ///
    /// * `history_oldest_to_newest` - real game positions ending at the root
    pub fn set_root_history(&mut self, history_oldest_to_newest: &[Position]) {
        self.history.set_root(history_oldest_to_newest);
    }

    /// Used for evaluating caller-provided canonical channel-major
    /// `[112][64]` planes.
    ///
    /// # Arguments
    ///
    /// * `encoded` - exactly 7,168 finite channel-major input floats
    ///
    /// # Returns
    ///
    /// Complete compressed policy plus WDL prediction.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when the input length is not exactly 7,168, any
    /// input or prediction value is non-finite, or the returned policy
    /// allocation fails.
    pub fn predict_encoded(&mut self, encoded: &[f32]) -> Result<Bt4Prediction, Bt4Error> {
        let wdl = self.run_encoded(encoded)?;
        self.owned_prediction(wdl)
    }

    /// Used for evaluating one FEN-derived position with LC0's en-passant
    /// predecessor reconstruction.
    ///
    /// # Arguments
    ///
    /// * `position` - position to encode and evaluate
    ///
    /// # Returns
    ///
    /// Complete compressed policy plus WDL prediction.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] if encoding or allocation fails, or inference
    /// produces a non-finite policy logit or WDL probability.
    pub fn predict_position(&mut self, position: &Position) -> Result<Bt4Prediction, Bt4Error> {
        encode_lc0_fen_position_into(position, &mut self.workspace.encoded)
            .map_err(|error| encoding_error(&error))?;
        let wdl = self.run_workspace()?;
        self.owned_prediction(wdl)
    }

    /// Used for evaluating an oldest-to-current position history.
    ///
    /// Missing slots repeat the oldest supplied position. Call
    /// [`Self::predict_position`] for a FEN-only position so the immediately
    /// preceding double pawn push can be reconstructed when possible.
    ///
    /// # Arguments
    ///
    /// * `history_oldest_to_newest` - positions ending at the one evaluated
    ///
    /// # Returns
    ///
    /// Complete compressed policy plus WDL prediction.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] for an empty history or prediction allocation
    /// failure, or a non-finite policy logit or WDL probability.
    pub fn predict_history(
        &mut self,
        history_oldest_to_newest: &[Position],
    ) -> Result<Bt4Prediction, Bt4Error> {
        encode_history_into(history_oldest_to_newest, &mut self.workspace.encoded)
            .map_err(|error| encoding_error(&error))?;
        let wdl = self.run_workspace()?;
        self.owned_prediction(wdl)
    }

    /// Used for evaluating one position and extracting logits for only its
    /// legal moves.
    ///
    /// This is the normal MCTS entry point. It avoids allocating or copying the
    /// full 1,858-entry compressed policy.
    ///
    /// # Arguments
    ///
    /// * `position` - position to encode and evaluate
    /// * `legal_moves` - legal moves whose logits are gathered
    ///
    /// # Returns
    ///
    /// Shared MCTS policy/value output built from the WDL head and the
    /// gathered legal-move logits.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] if encoding or legal-policy gathering fails, or
    /// inference produces a non-finite policy logit or WDL probability.
    pub fn predict_policy_value(
        &mut self,
        position: &Position,
        legal_moves: &[Move],
    ) -> Result<PolicyValue, Bt4Error> {
        encode_lc0_fen_position_into(position, &mut self.workspace.encoded)
            .map_err(|error| encoding_error(&error))?;
        let wdl = self.run_workspace()?;
        self.policy_value(position, legal_moves, wdl)
    }

    /// Used for validating encoded planes and running the shared body plus
    /// both heads.
    ///
    /// # Arguments
    ///
    /// * `encoded` - exactly 7,168 finite channel-major input floats
    ///
    /// # Returns
    ///
    /// Win/draw/loss probabilities; the internal policy stays in the
    /// workspace.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] for a wrong input length or a non-finite input
    /// or prediction value.
    fn run_encoded(&mut self, encoded: &[f32]) -> Result<[f32; WDL_OUTPUTS], Bt4Error> {
        if encoded.len() != INPUT_CHANNELS * TOKENS {
            return Err(Bt4Error::invalid_format(format!(
                "encoded BT4 input has {} floats; expected {}",
                encoded.len(),
                INPUT_CHANNELS * TOKENS
            )));
        }
        if encoded.iter().any(|value| !value.is_finite()) {
            return Err(Bt4Error::invalid_format(
                "encoded BT4 input contains a non-finite value",
            ));
        }
        self.workspace.encoded.copy_from_slice(encoded);
        self.run_workspace()
    }

    /// Used for running both heads from an already-populated encoded-input
    /// workspace.
    ///
    /// An admitted GPU serves the prediction first; any GPU failure drops the
    /// helper, records a runtime fallback reason, and retries on the scalar
    /// CPU path.
    ///
    /// # Returns
    ///
    /// Win/draw/loss probabilities; the internal policy stays in the
    /// workspace.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] if CPU inference, including a GPU fallback,
    /// produces a non-finite policy logit or WDL probability.
    fn run_workspace(&mut self) -> Result<[f32; WDL_OUTPUTS], Bt4Error> {
        #[cfg(feature = "gpu")]
        if let Some(prediction) = self.try_gpu_workspace(None) {
            match prediction {
                Ok(wdl) => return Ok(wdl),
                Err(error) => self.disable_gpu(&error),
            }
        }
        self.run_cpu_workspace()
    }

    /// Runs the helper on the prepared input if the GPU backend is active.
    #[cfg(feature = "gpu")]
    fn try_gpu_workspace(
        &mut self,
        budget: Option<&dyn Fn() -> Option<Duration>>,
    ) -> Option<Result<[f32; WDL_OUTPUTS], Bt4GpuError>> {
        self.gpu.as_mut().map(|gpu| {
            gpu.predict_with_budget(
                &self.workspace.encoded,
                &mut self.workspace.internal_policy,
                budget,
            )
        })
    }

    /// Retires the helper and records the persistent CPU fallback.
    #[cfg(feature = "gpu")]
    fn disable_gpu(&mut self, error: &Bt4GpuError) {
        if let Some(mut gpu) = self.gpu.take() {
            gpu.abort();
        }
        self.backend_status = Bt4BackendStatus::runtime_fallback(
            self.backend_status.requested(),
            self.backend_status.device_index(),
            format!("GPU inference failed: {error}"),
        );
    }

    /// Used for running the scalar body and both heads from the populated
    /// encoded workspace.
    ///
    /// # Returns
    ///
    /// Win/draw/loss probabilities; the internal policy stays in the
    /// workspace.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] if finite inputs and parameters overflow during
    /// inference, leaving any policy or WDL output non-finite.
    fn run_cpu_workspace(&mut self) -> Result<[f32; WDL_OUTPUTS], Bt4Error> {
        let wdl = workers::with_team(self.inference_threads, |team| {
            run_body(&self.weights, &mut self.workspace, team);
            run_policy(&self.weights, &mut self.workspace, team);
            run_value(&self.weights, &mut self.workspace, team)
        });
        validate_cpu_prediction(&self.workspace.internal_policy, wdl)
    }

    /// Used for copying the geometry-compressed policy into an owned
    /// prediction.
    ///
    /// # Arguments
    ///
    /// * `wdl` - win/draw/loss probabilities from the value head
    ///
    /// # Returns
    ///
    /// Prediction with the gathered compressed policy and the value computed
    /// as win minus loss.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when the policy allocation fails or the gather
    /// table names an index outside the policy head.
    fn owned_prediction(&self, wdl: [f32; WDL_OUTPUTS]) -> Result<Bt4Prediction, Bt4Error> {
        let mut policy = Vec::new();
        policy
            .try_reserve_exact(POLICY_SIZE)
            .map_err(|_| Bt4Error::resource_limit("cannot allocate BT4 policy prediction"))?;
        for &internal in &self.weights.policy_gather {
            let Some(&logit) = self.workspace.internal_policy.get(internal) else {
                return Err(Bt4Error::new(
                    Bt4ErrorKind::UnsupportedShape,
                    format!("BT4 policy gather index {internal} is outside the policy head"),
                ));
            };
            policy.push(logit);
        }
        Ok(Bt4Prediction {
            policy,
            wdl,
            value: wdl[0] - wdl[2],
        })
    }

    /// Used for gathering legal internal logits and constructing the shared
    /// MCTS value type.
    ///
    /// # Arguments
    ///
    /// * `position` - position the logits belong to
    /// * `legal_moves` - legal moves whose logits are gathered
    /// * `wdl` - win/draw/loss probabilities from the value head
    ///
    /// # Returns
    ///
    /// Policy/value output carrying win-minus-loss, draw probability, and the
    /// gathered legal-move logits.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when legal-policy gathering fails.
    fn policy_value(
        &self,
        position: &Position,
        legal_moves: &[Move],
        wdl: [f32; WDL_OUTPUTS],
    ) -> Result<PolicyValue, Bt4Error> {
        let logits =
            gather_legal_internal_logits(position, legal_moves, &self.workspace.internal_policy)
                .map_err(|error| encoding_error(&error))?;
        Ok(PolicyValue::with_logits(wdl[0] - wdl[2], wdl[1], logits))
    }

    /// Encodes a leaf with the real path, falling back to the position alone
    /// for callers that have not supplied a matching history.
    fn encode_active_history(&mut self, position: &Position) -> Result<(), Bt4Error> {
        let history = if self.history.ends_at(position) {
            self.history.active()
        } else {
            std::slice::from_ref(position)
        };
        encode_fen_history_into(history, &mut self.workspace.encoded)
            .map_err(|error| encoding_error(&error))
    }

    /// Evaluates the active path. An interrupted GPU prediction leaves no
    /// leaf value for MCTS. The helper stays available for the next search.
    fn predict_active_policy_value(
        &mut self,
        position: &Position,
        legal_moves: &[Move],
        remaining: &dyn Fn() -> Option<Duration>,
    ) -> Result<Option<PolicyValue>, Bt4Error> {
        if remaining() == Some(Duration::ZERO) {
            return Ok(None);
        }
        self.encode_active_history(position)?;
        #[cfg(feature = "gpu")]
        if let Some(prediction) = self.try_gpu_workspace(Some(remaining)) {
            match prediction {
                Ok(wdl) => return self.policy_value(position, legal_moves, wdl).map(Some),
                Err(error) if error.interrupted() => return Ok(None),
                Err(error) => {
                    self.disable_gpu(&error);
                    // A CPU pass can last longer than the budget of a timed move.
                    if error.timed_out() || remaining().is_some() {
                        return Ok(None);
                    }
                }
            }
        }
        let wdl = self.run_cpu_workspace()?;
        self.policy_value(position, legal_moves, wdl).map(Some)
    }

    /// Returns the number and first cause of neutral predictions in the latest MCTS search.
    #[must_use]
    pub fn prediction_failure_summary(&self) -> Option<(u64, &Bt4Error)> {
        self.first_prediction_failure
            .as_ref()
            .map(|error| (self.prediction_failures, error))
    }

    /// Used for resetting the active MCTS window to a matching configured
    /// root history.
    ///
    /// A root that does not match the retained history starts a fresh
    /// single-position window instead.
    ///
    /// # Arguments
    ///
    /// * `root` - root position of the next MCTS simulation
    fn begin_path(&mut self, root: &Position) {
        self.history.begin_path(root);
    }

    /// Used for appending one descendant while retaining the network's
    /// eight-slot window.
    ///
    /// A repeated final position is ignored and the oldest entry is dropped
    /// once the window is full.
    ///
    /// # Arguments
    ///
    /// * `position` - position selected by the current MCTS descent
    fn append_path_position(&mut self, position: &Position) {
        self.history.append(position);
    }
}

/// Used for rejecting non-finite CPU outputs before prediction or MCTS publication.
///
/// Finite admitted inputs and parameters can still overflow or cancel
/// infinities during inference. Check the complete internal policy, matching
/// the helper's output contract, including entries not gathered for this root.
///
/// # Arguments
///
/// * `policy` - completed internal policy logits, borrowed without copying
/// * `wdl` - completed value-head probabilities, returned unchanged on success
///
/// # Errors
///
/// Returns a format-kind [`Bt4Error`] when any output is non-finite.
fn validate_cpu_prediction(
    policy: &[f32],
    wdl: [f32; WDL_OUTPUTS],
) -> Result<[f32; WDL_OUTPUTS], Bt4Error> {
    if policy.iter().chain(&wdl).any(|value| !value.is_finite()) {
        return Err(Bt4Error::invalid_format(
            "BT4 CPU prediction contains a non-finite value",
        ));
    }
    Ok(wdl)
}

/// Used for bounding the absolute policy difference accepted across scalar
/// CPU and `OpenCL` arithmetic.
#[cfg(any(test, feature = "gpu"))]
const GPU_POLICY_ABSOLUTE_TOLERANCE: f32 = 2.0e-2;
/// Used for bounding the magnitude-scaled policy difference accepted in
/// addition to the absolute term.
#[cfg(any(test, feature = "gpu"))]
const GPU_POLICY_RELATIVE_TOLERANCE: f32 = 5.0e-3;
/// Used for bounding the absolute WDL probability difference accepted during
/// GPU admission.
#[cfg(any(test, feature = "gpu"))]
const GPU_WDL_ABSOLUTE_TOLERANCE: f32 = 2.0e-3;

/// Used for validating one complete CPU/GPU admission pair without hiding a
/// single output.
///
/// # Arguments
///
/// * `baseline_policy` - scalar CPU internal policy of full internal width
/// * `candidate_policy` - helper internal policy of full internal width
/// * `baseline_wdl` - scalar CPU win/draw/loss probabilities
/// * `candidate_wdl` - helper win/draw/loss probabilities
///
/// # Errors
///
/// Returns [`Bt4Error`] with [`Bt4ErrorKind::Backend`] for a wrong-sized
/// policy, a non-finite value, or any element outside the declared
/// tolerances.
#[cfg(any(test, feature = "gpu"))]
fn validate_gpu_admission(
    baseline_policy: &[f32],
    candidate_policy: &[f32],
    baseline_wdl: [f32; WDL_OUTPUTS],
    candidate_wdl: [f32; WDL_OUTPUTS],
) -> Result<(), Bt4Error> {
    if baseline_policy.len() != INTERNAL_POLICY_SIZE
        || candidate_policy.len() != INTERNAL_POLICY_SIZE
    {
        return Err(Bt4Error::new(
            Bt4ErrorKind::Backend,
            "BT4 GPU admission received a wrong-sized policy",
        ));
    }
    for (index, (&baseline, &candidate)) in baseline_policy.iter().zip(candidate_policy).enumerate()
    {
        let tolerance =
            GPU_POLICY_ABSOLUTE_TOLERANCE + GPU_POLICY_RELATIVE_TOLERANCE * baseline.abs();
        if !baseline.is_finite()
            || !candidate.is_finite()
            || (baseline - candidate).abs() > tolerance
        {
            return Err(Bt4Error::new(
                Bt4ErrorKind::Backend,
                format!(
                    "BT4 GPU admission policy mismatch at {index}: CPU={baseline}, GPU={candidate}, tolerance={tolerance}"
                ),
            ));
        }
    }
    for (index, (&baseline, &candidate)) in baseline_wdl.iter().zip(&candidate_wdl).enumerate() {
        if !baseline.is_finite()
            || !candidate.is_finite()
            || (baseline - candidate).abs() > GPU_WDL_ABSOLUTE_TOLERANCE
        {
            return Err(Bt4Error::new(
                Bt4ErrorKind::Backend,
                format!(
                    "BT4 GPU admission WDL mismatch at {index}: CPU={baseline}, GPU={candidate}, tolerance={GPU_WDL_ABSOLUTE_TOLERANCE}"
                ),
            ));
        }
    }
    Ok(())
}

impl Evaluator for Bt4Network {
    /// Used for converting the network WDL expectation to a bounded logistic
    /// score.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Logistic centipawn score, or zero when prediction fails.
    fn evaluate(&mut self, position: &Position) -> i32 {
        self.predict_position(position)
            .map_or(0, |prediction| value_to_centipawns(prediction.value))
    }

    /// Used for returning full BT4 policy/value output for MCTS expansion.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `legal_moves` - legal moves whose logits are gathered
    ///
    /// # Returns
    ///
    /// Policy/value output, or an empty neutral output when prediction
    /// fails.
    fn evaluate_policy_value(&mut self, position: &Position, legal_moves: &[Move]) -> PolicyValue {
        self.evaluate_mcts_leaf(position, legal_moves, &|| None)
            .unwrap_or_else(|| PolicyValue::with_logits(0.0, 0.0, Vec::new()))
    }

    /// Keeps failure counts local to one search, independent of how many paths it visits.
    fn begin_mcts_search(&mut self) {
        self.prediction_failures = 0;
        self.first_prediction_failure = None;
    }

    /// Records hard prediction failures while retaining the neutral fallback.
    /// A clock interruption supplies no replacement value.
    fn evaluate_mcts_leaf(
        &mut self,
        position: &Position,
        legal_moves: &[Move],
        remaining: &dyn Fn() -> Option<Duration>,
    ) -> Option<PolicyValue> {
        match self.predict_active_policy_value(position, legal_moves, remaining) {
            Ok(prediction) => prediction,
            Err(error) => {
                self.prediction_failures = self.prediction_failures.saturating_add(1);
                if self.first_prediction_failure.is_none() {
                    self.first_prediction_failure = Some(error);
                }
                Some(PolicyValue::with_logits(0.0, 0.0, Vec::new()))
            }
        }
    }

    /// Used for rebuilding the temporal window for one deterministic MCTS
    /// simulation.
    ///
    /// # Arguments
    ///
    /// * `root` - root position of the simulation
    fn begin_mcts_path(&mut self, root: &Position) {
        self.begin_path(root);
    }

    /// Used for adding one selected descendant to the temporal network
    /// input.
    ///
    /// # Arguments
    ///
    /// * `position` - position selected by the current descent
    fn mcts_path_position(&mut self, position: &Position) {
        self.append_path_position(position);
    }

    /// Used for preventing a second full-network call inside recursive MCTS
    /// quiescence.
    ///
    /// # Returns
    ///
    /// Always `false`.
    fn allows_mcts_quiescence(&self) -> bool {
        false
    }
}

/// Used for converting an encoder contract error into the model's public
/// error family.
///
/// # Arguments
///
/// * `error` - encoding failure to convert
///
/// # Returns
///
/// Format-kind [`Bt4Error`] carrying the encoder message.
fn encoding_error(error: &Bt4EncodingError) -> Bt4Error {
    Bt4Error::invalid_format(error.to_string())
}

/// Used for converting a fault-isolated helper failure to the public BT4
/// error family.
///
/// # Arguments
///
/// * `error` - helper failure to convert
///
/// # Returns
///
/// Backend-kind [`Bt4Error`] carrying the helper diagnostic.
#[cfg(feature = "gpu")]
fn backend_error(error: &Bt4GpuError) -> Bt4Error {
    Bt4Error::new(Bt4ErrorKind::Backend, error.to_string())
}

/// Used for mapping a bounded WDL expectation to a finite logistic centipawn
/// score.
///
/// The expectation is clamped just inside `(-1, 1)` before the logistic
/// transform so the score stays finite.
///
/// # Arguments
///
/// * `value` - expected game result in `[-1, 1]`
///
/// # Returns
///
/// Rounded logistic centipawn score.
// The clamp bounds the logit to about 4,350 in magnitude, well inside i32.
#[allow(clippy::cast_possible_truncation)]
fn value_to_centipawns(value: f32) -> i32 {
    let bounded = f64::from(value).clamp(-0.999_999, 0.999_999);
    (300.0 * ((1.0 + bounded) / (1.0 - bounded)).ln()).round() as i32
}

/// Used for fallibly creating a zero-filled inference buffer.
///
/// # Arguments
///
/// * `elements` - float count to reserve exactly
/// * `label` - buffer name used in the failure diagnostic
///
/// # Returns
///
/// Zero-filled buffer of the requested length.
///
/// # Errors
///
/// Returns [`Bt4Error`] with [`Bt4ErrorKind::ResourceLimit`] when the
/// reservation fails.
fn zeroed(elements: usize, label: &str) -> Result<Vec<f32>, Bt4Error> {
    try_filled_vec(elements, 0.0, || {
        Bt4Error::resource_limit(format!("cannot reserve {elements} floats for {label}"))
    })
}

/// Used for fallibly admitting one bounded BT4 position-history window.
///
/// The complete eight-position capacity is reserved before a network is
/// published, so later bounded `extend` and `push` operations cannot encounter
/// the allocator after model admission.
///
/// # Arguments
///
/// * `label` - stable ownership name included in a refusal diagnostic
///
/// # Returns
///
/// Empty position vector with capacity for exactly [`HISTORY`] entries.
///
/// # Errors
///
/// Returns [`Bt4ErrorKind::ResourceLimit`] when the allocator refuses the
/// fixed history capacity.
fn history_window(label: &str) -> Result<Vec<Position>, Bt4Error> {
    history_window_with_capacity(HISTORY, label)
}

/// Used for testing and implementing fallible BT4 history reservation.
///
/// Production calls pass [`HISTORY`]; accepting the capacity explicitly lets
/// focused tests exercise arithmetic refusal without exhausting host memory.
///
/// # Arguments
///
/// * `capacity` - exact number of positions to reserve
/// * `label` - stable ownership name included in a refusal diagnostic
///
/// # Returns
///
/// Empty position vector with at least the requested capacity.
///
/// # Errors
///
/// Returns [`Bt4ErrorKind::ResourceLimit`] when capacity overflows or the
/// allocator refuses it.
fn history_window_with_capacity(capacity: usize, label: &str) -> Result<Vec<Position>, Bt4Error> {
    let mut history = Vec::new();
    history.try_reserve_exact(capacity).map_err(|_| {
        Bt4Error::resource_limit(format!("cannot reserve {capacity} positions for {label}"))
    })?;
    Ok(history)
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
