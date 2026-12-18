//! Validated layer parameters for the `LC0J` residual network, the reusable
//! inference buffers sized from them, and the arithmetic that needs only a
//! layer's own weights.
//!
//! Owns the immutable [`Weights`] tree built by
//! [`parse_weights`](super::parse::parse_weights) (input convolution, residual
//! blocks with optional squeeze/excitation units, policy and value heads, and
//! the policy map) and the mutable [`Workspace`] of channel-major scratch planes
//! that keeps repeated prediction allocation-free. The two linear layers live
//! here with their data: [`ConvLayer`] computes a padded 3x3 or direct 1x1
//! convolution, optionally split across a bounded scoped worker team by
//! disjoint output-channel ranges. [`DenseLayer`] supplies the same affine
//! kernel for the value head and squeeze/excitation projections.
//!
//! Invariants: nothing here re-validates shapes; the parser and
//! [`Workspace::try_new`] establish every dimension and the methods only
//! `debug_assert!` them. Every output element accumulates its inputs in a fixed
//! order, so a worker team and a single thread produce bit-identical planes.
//! The two `try_*` helpers are the only fallible operations: they return
//! [`CnnErrorKind::ResourceLimit`](super::CnnErrorKind::ResourceLimit) rather
//! than aborting on a refused reservation.
//!
//! The parser builds these types, the passes in `inference` run them, and the
//! parent model owns one [`Weights`] and one [`Workspace`] for its lifetime.

use super::{CnnError, CnnInfo, BOARD_SQUARES, WDL_OUTPUTS};
use crate::loader_error::try_filled_vec;
use crate::threading::spawn_scoped_or_run;

/// Validated channel-major convolution layer.
///
/// Weights are stored row-major as `[output][input][kernel_row][kernel_file]`
/// with one bias per output channel. Kernel widths of one and three are the
/// only shapes accepted by the v1 parser.
#[derive(Debug)]
pub(super) struct ConvLayer {
    /// Used for recording the number of `[64]` planes consumed by the layer.
    pub(super) input_channels: usize,
    /// Used for recording the number of `[64]` planes produced by the layer.
    pub(super) output_channels: usize,
    /// Used for recording the square kernel width; the v1 backend accepts one
    /// or three.
    pub(super) kernel: usize,
    /// Used for storing row-major `[output][input][kernel_row][kernel_file]`
    /// coefficients.
    pub(super) weights: Vec<f32>,
    /// Used for storing one additive value per output channel.
    pub(super) bias: Vec<f32>,
}

impl ConvLayer {
    /// Used for computing the convolution only; callers apply bias and
    /// activation.
    ///
    /// The parser and workspace constructor establish all slice-size
    /// preconditions. Debug builds assert them at the call boundary. The 1x1
    /// path and single-worker configurations run entirely on the caller
    /// thread; larger teams split disjoint contiguous output-channel ranges
    /// across scoped worker threads while the caller computes the first
    /// chunk, preserving per-output summation order.
    ///
    /// # Arguments
    ///
    /// * `input` - channel-major input planes of exactly
    ///   `input_channels * 64` values
    /// * `output` - destination holding at least `output_channels * 64`
    ///   values
    /// * `inference_threads` - bounded worker-team size requested by the
    ///   model
    ///
    /// # Panics
    ///
    /// Panics only if the layer has zero output channels, which the parser
    /// rejects before construction.
    pub(super) fn forward_no_bias(
        &self,
        input: &[f32],
        output: &mut [f32],
        inference_threads: usize,
    ) {
        debug_assert_eq!(input.len(), self.input_channels * BOARD_SQUARES);
        debug_assert!(output.len() >= self.output_channels * BOARD_SQUARES);
        let output = &mut output[..self.output_channels * BOARD_SQUARES];
        if self.kernel == 1 {
            self.forward_output_channels(input, output, 0);
            return;
        }
        let worker_count = inference_threads.min(self.output_channels);
        if worker_count <= 1 {
            self.forward_output_channels(input, output, 0);
            return;
        }
        let channels_per_worker = self.output_channels.div_ceil(worker_count);
        let values_per_worker = channels_per_worker * BOARD_SQUARES;
        std::thread::scope(|scope| {
            let mut chunks = output.chunks_mut(values_per_worker).enumerate();
            let Some((_, caller_output)) = chunks.next() else {
                return;
            };
            for (chunk_index, output_chunk) in chunks {
                let first_output_channel = chunk_index * channels_per_worker;
                spawn_scoped_or_run(scope, "janus-cnn-convolution", move || {
                    self.forward_output_channels(input, output_chunk, first_output_channel);
                });
            }
            self.forward_output_channels(input, caller_output, 0);
        });
    }

    /// Used for computing a disjoint contiguous range of output channels.
    ///
    /// The 1x1 path performs a direct per-square dot product over input
    /// channels. The padded path adds each kernel tap to a contiguous
    /// span of on-board squares, in the same row-major order for each sum.
    ///
    /// # Arguments
    ///
    /// * `input` - complete channel-major input planes
    /// * `output` - destination slice for this worker's whole-plane channels
    /// * `first_output_channel` - global index of the first channel written
    ///   into `output`
    ///
    /// # Panics
    ///
    /// Panics only if a non-unit convolution lacks its padding lookup, which
    /// the parser always constructs for 3x3 kernels.
    fn forward_output_channels(
        &self,
        input: &[f32],
        output: &mut [f32],
        first_output_channel: usize,
    ) {
        debug_assert_eq!(output.len() % BOARD_SQUARES, 0);
        let output_channels = output.len() / BOARD_SQUARES;
        if self.kernel == 1 {
            for local_output_channel in 0..output_channels {
                let output_channel = first_output_channel + local_output_channel;
                let weight_base = output_channel * self.input_channels;
                let output_base = local_output_channel * BOARD_SQUARES;
                for square in 0..BOARD_SQUARES {
                    let mut sum = 0.0_f32;
                    for input_channel in 0..self.input_channels {
                        sum += input[input_channel * BOARD_SQUARES + square]
                            * self.weights[weight_base + input_channel];
                    }
                    output[output_base + square] = sum;
                }
            }
            return;
        }

        let weights_per_channel = self.input_channels * 9;
        let first_weight = first_output_channel * weights_per_channel;
        for (plane, weights) in output
            .chunks_exact_mut(BOARD_SQUARES)
            .zip(self.weights[first_weight..].chunks_exact(weights_per_channel))
        {
            plane.fill(0.0);
            for (input_plane, kernel) in input
                .chunks_exact(BOARD_SQUARES)
                .zip(weights.chunks_exact(9))
            {
                convolve_3x3_plane(plane, input_plane, kernel);
            }
        }
    }
}

/// Adds one input channel in kernel-row, then kernel-file order. Shifted
/// spans omit off-board terms entirely, including when activations overflow.
fn convolve_3x3_plane(output: &mut [f32], input: &[f32], kernel: &[f32]) {
    for (kernel_row, weights) in kernel.chunks_exact(3).enumerate() {
        let first_output = 8 * usize::from(kernel_row == 0);
        let first_input = 8 * usize::from(kernel_row == 2);
        for (output_rank, input_rank) in output[first_output..]
            .chunks_exact_mut(8)
            .zip(input[first_input..].chunks_exact(8))
        {
            for (sum, value) in output_rank[1..].iter_mut().zip(&input_rank[..7]) {
                *sum += *value * weights[0];
            }
            for (sum, value) in output_rank.iter_mut().zip(input_rank) {
                *sum += *value * weights[1];
            }
            for (sum, value) in output_rank[..7].iter_mut().zip(&input_rank[1..]) {
                *sum += *value * weights[2];
            }
        }
    }
}

/// Validated row-major affine layer.
///
/// Weights are stored as `[output][input]` rows with one bias value per
/// output. Used by the flattened value head and both squeeze/excitation
/// projections, so all affine transforms share one shape and arithmetic contract.
#[derive(Debug)]
pub(super) struct DenseLayer {
    /// Used for recording the number of scalar inputs in each row.
    pub(super) input_dimension: usize,
    /// Used for recording the number of output rows and bias values.
    pub(super) output_dimension: usize,
    /// Used for storing row-major `[output][input]` coefficients.
    pub(super) weights: Vec<f32>,
    /// Used for storing one additive value per output.
    pub(super) bias: Vec<f32>,
}

impl DenseLayer {
    /// Used for applying the affine transform and an optional `ReLU` in row order.
    ///
    /// Each output starts at its bias and accumulates the weight row over
    /// ascending inputs. Only the first `output_dimension` destination values
    /// are written. With `relu`, strictly negative sums become positive zero;
    /// NaN and negative zero retain the existing affine-path behavior.
    ///
    /// # Arguments
    ///
    /// * `input` - exactly `input_dimension` scalar values
    /// * `output` - destination holding at least `output_dimension` values
    /// * `relu` - whether to clamp negative outputs to zero
    pub(super) fn forward(&self, input: &[f32], output: &mut [f32], relu: bool) {
        debug_assert_eq!(input.len(), self.input_dimension);
        debug_assert!(output.len() >= self.output_dimension);
        for (output_index, output_value) in output[..self.output_dimension].iter_mut().enumerate() {
            let mut sum = self.bias[output_index];
            let weight_base = output_index * input.len();
            for (input_index, input_value) in input.iter().enumerate() {
                sum += self.weights[weight_base + input_index] * *input_value;
            }
            *output_value = if relu && sum < 0.0 { 0.0 } else { sum };
        }
    }
}

/// Squeeze/excitation parameters attached to a residual block.
///
/// The parser fixes the first projection at `[hidden][channels]` and the second
/// at `[2 * channels][hidden]`. Their dimensions also size the active scratch
/// slices in [`apply_se`](super::inference::apply_se); no parallel raw-array
/// representation is needed.
#[derive(Debug)]
pub(super) struct SeUnit {
    /// Used for projecting pooled channel means into the hidden representation with `ReLU`.
    pub(super) first: DenseLayer,
    /// Used for projecting hidden activations into gamma logits followed by beta offsets.
    pub(super) second: DenseLayer,
}

/// Two-convolution residual unit with an optional squeeze/excitation branch.
///
/// The forward pass applies the first convolution with bias and `ReLU`, the
/// second convolution, then either the SE gamma/beta combination or a plain
/// residual addition before the final `ReLU`.
#[derive(Debug)]
pub(super) struct ResidualBlock {
    /// Used for storing the first convolution, followed by bias and `ReLU`.
    pub(super) first: ConvLayer,
    /// Used for storing the second convolution, combined with the residual
    /// before final `ReLU`.
    pub(super) second: ConvLayer,
    /// Used for storing the optional channel-wise gamma/beta generator.
    pub(super) se: Option<SeUnit>,
}

/// Immutable validated parameters for the complete residual network.
///
/// Constructed only by [`parse_weights`](super::parse::parse_weights) after
/// every tensor and cross-head shape has been checked, so inference code can
/// rely on all dimensions without re-validation.
#[derive(Debug)]
pub(super) struct Weights {
    /// Used for storing the public shape and parameter-count summary.
    pub(super) info: CnnInfo,
    /// Used for storing the input projection from 112 planes into the trunk
    /// width.
    pub(super) input: ConvLayer,
    /// Used for storing the ordered residual trunk blocks.
    pub(super) blocks: Vec<ResidualBlock>,
    /// Used for storing the first policy-head projection.
    pub(super) policy_stem: ConvLayer,
    /// Used for storing the projection into mapped policy planes.
    pub(super) policy_output: ConvLayer,
    /// Used for storing the spatial projection for the value head.
    pub(super) value_conv: ConvLayer,
    /// Used for storing the dense hidden value layer after flattening.
    pub(super) value_first: DenseLayer,
    /// Used for storing the three-logit WDL output layer.
    pub(super) value_output: DenseLayer,
    /// Used for mapping raw 73-plane indices to policy-plane offsets; `-1`
    /// marks no output.
    pub(super) policy_map: Vec<i32>,
    /// Used for recording the largest SE hidden width, sizing one shared
    /// scratch buffer.
    pub(super) max_se_hidden: usize,
}

/// Reusable buffers sized exactly from a validated [`Weights`] instance.
///
/// Keeping these allocations with the model makes repeated scalar inference
/// allocation-free apart from the returned policy vector. Buffers are
/// channel-major and may be overwritten by every prediction.
#[derive(Debug)]
pub(super) struct Workspace {
    /// Used for storing the classical `[input_channel][square]` input planes.
    pub(super) encoded: Vec<f32>,
    /// Used for storing the current trunk activation.
    pub(super) current: Vec<f32>,
    /// Used for storing the second-convolution output, activated in place before
    /// swapping with `current`; the previous block input stays in `current` until
    /// the swap.
    pub(super) next: Vec<f32>,
    /// Used for storing the first-convolution temporary for a residual block.
    pub(super) temporary: Vec<f32>,
    /// Used for storing the activated policy-stem planes.
    pub(super) policy_hidden: Vec<f32>,
    /// Used for storing the raw policy-head output addressed by the model's
    /// map.
    pub(super) policy_planes: Vec<f32>,
    /// Used for storing the flattened output of the value convolution.
    pub(super) value_input: Vec<f32>,
    /// Used for storing the dense value-head hidden activation.
    pub(super) value_hidden: Vec<f32>,
    /// Used for storing the win/draw/loss logits before softmax.
    pub(super) value_logits: [f32; WDL_OUTPUTS],
    /// Used for storing the spatially pooled SE channel values.
    pub(super) se_pooled: Vec<f32>,
    /// Used for storing the SE hidden-layer scratch values.
    pub(super) se_hidden: Vec<f32>,
    /// Used for storing the concatenated SE gamma and beta outputs.
    pub(super) se_gates: Vec<f32>,
}

/// Used for fallibly reserving a bounded vector before any caller-visible
/// state is published.
///
/// # Arguments
///
/// * `capacity` - exact number of elements the caller may later append
/// * `label` - diagnostic name of the admitted buffer
///
/// # Returns
///
/// An empty vector whose capacity is at least `capacity`.
///
/// # Errors
///
/// Returns [`CnnErrorKind::ResourceLimit`](super::CnnErrorKind::ResourceLimit)
/// for capacity overflow or allocator refusal.
pub(super) fn try_reserved_vec<T>(capacity: usize, label: &str) -> Result<Vec<T>, CnnError> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|_| {
        CnnError::resource_limit(format!(
            "could not reserve {capacity} elements for LC0J {label}"
        ))
    })?;
    Ok(values)
}

/// Used for fallibly allocating one exact zeroed floating-point buffer.
///
/// # Arguments
///
/// * `length` - number of zeroed lanes required
/// * `label` - diagnostic name of the admitted buffer
///
/// # Returns
///
/// A vector containing exactly `length` positive zero values.
///
/// # Errors
///
/// Returns [`CnnErrorKind::ResourceLimit`](super::CnnErrorKind::ResourceLimit)
/// for capacity overflow or allocator refusal.
pub(super) fn try_zeroed_f32(length: usize, label: &str) -> Result<Vec<f32>, CnnError> {
    try_filled_vec(length, 0.0, || {
        CnnError::resource_limit(format!(
            "could not reserve {length} elements for LC0J {label}"
        ))
    })
}

impl Workspace {
    /// Used for fallibly allocating all inference buffers from
    /// already-validated model dimensions.
    ///
    /// Every buffer is zero-initialized and sized exactly for the trunk,
    /// policy, value, and squeeze/excitation shapes recorded in the parsed
    /// [`Weights`].
    ///
    /// # Arguments
    ///
    /// * `weights` - validated network parameters providing all dimensions
    ///
    /// # Returns
    ///
    /// A workspace ready for repeated allocation-free inference.
    ///
    /// # Errors
    ///
    /// Returns [`CnnErrorKind::ResourceLimit`](super::CnnErrorKind::ResourceLimit)
    /// when any complete buffer cannot be admitted.
    pub(super) fn try_new(weights: &Weights) -> Result<Self, CnnError> {
        let trunk_size = weights.info.trunk_channels * BOARD_SQUARES;
        Ok(Self {
            encoded: try_zeroed_f32(
                weights.info.input_channels * BOARD_SQUARES,
                "encoded input workspace",
            )?,
            current: try_zeroed_f32(trunk_size, "current trunk workspace")?,
            next: try_zeroed_f32(trunk_size, "next trunk workspace")?,
            temporary: try_zeroed_f32(trunk_size, "temporary trunk workspace")?,
            policy_hidden: try_zeroed_f32(
                weights.policy_stem.output_channels * BOARD_SQUARES,
                "policy hidden workspace",
            )?,
            policy_planes: try_zeroed_f32(
                weights.info.policy_channels * BOARD_SQUARES,
                "policy plane workspace",
            )?,
            value_input: try_zeroed_f32(
                weights.info.value_channels * BOARD_SQUARES,
                "value input workspace",
            )?,
            value_hidden: try_zeroed_f32(
                weights.value_first.output_dimension,
                "value hidden workspace",
            )?,
            value_logits: [0.0; WDL_OUTPUTS],
            se_pooled: try_zeroed_f32(
                weights.info.trunk_channels,
                "squeeze/excitation pooling workspace",
            )?,
            se_hidden: try_zeroed_f32(
                weights.max_se_hidden,
                "squeeze/excitation hidden workspace",
            )?,
            se_gates: try_zeroed_f32(
                weights.info.trunk_channels * 2,
                "squeeze/excitation gate workspace",
            )?,
        })
    }
}
