//! Slice-level arithmetic of the BT4 forward pass: the dense affine layer, the
//! activation, layer-normalization, residual and softmax kernels, and the
//! smolgen and attention-head kernels.
//!
//! Every kernel works on feature-major `[feature][token]` slices handed in by
//! the passes of `forward`. [`Dense::forward`] reads each row-major weight once
//! and applies it to the contiguous token lane. The forward pass's team
//! partitions larger kernels at whole output-feature or head boundaries.
//!
//! Each scalar output accumulates its inputs in a fixed order across worker
//! counts. Transcendental functions evaluate in `f64` and narrow to `f32` at
//! the same points as the Java reference. Nothing here returns an error: the loader and the workspace
//! fix every shape, and the kernels only `debug_assert!` them.
//!
//! The passes in `forward` are the only production callers; the parent's
//! `tests` module drives the dense, layer-normalization and softmax kernels
//! directly.

use super::weights::{Dense, Smolgen};
use super::workers::{Kernel, Team};
use super::{Widths, ATTENTION_MAP, PINNED_WIDTHS};
use crate::bt4::Bt4Activation;
use crate::bt4_encoding::TOKENS;

/// Small dense layers stay on the caller to avoid dispatch and copying.
const PARALLEL_DENSE_WORK: usize = 4_000_000;

impl Dense {
    /// Computes feature-major token lanes in ascending input order.
    pub(super) fn forward<'weights>(
        &'weights self,
        input: &mut Vec<f32>,
        tokens: usize,
        output: &mut [f32],
        team: &mut Team<'_, 'weights>,
    ) {
        debug_assert_eq!(input.len(), self.input * tokens);
        debug_assert_eq!(output.len(), self.output * tokens);
        let work = self
            .input
            .saturating_mul(self.output)
            .saturating_mul(tokens);
        team.run(
            Kernel::Dense(self, tokens),
            &mut [input],
            output,
            tokens,
            work >= PARALLEL_DENSE_WORK,
        );
    }

    /// Used for computing a contiguous range of output features owned by one
    /// worker.
    ///
    /// # Arguments
    ///
    /// * `input` - feature-major `[input][tokens]` activations
    /// * `tokens` - token-lane width
    /// * `output` - destination slice covering whole output-feature lanes
    /// * `first_feature` - global index of the first output feature written
    pub(super) fn forward_features(
        &self,
        input: &[f32],
        tokens: usize,
        output: &mut [f32],
        first_feature: usize,
    ) {
        debug_assert_eq!(output.len() % tokens, 0);
        for (local_output, output_lane) in output.chunks_exact_mut(tokens).enumerate() {
            let output_feature = first_feature + local_output;
            output_lane.fill(self.bias[output_feature]);
            let weight_base = output_feature * self.input;
            let weights = &self.weights[weight_base..weight_base + self.input];
            for (&weight, input_lane) in weights.iter().zip(input.chunks_exact(tokens)) {
                for (sum, &value) in output_lane.iter_mut().zip(input_lane) {
                    *sum += weight * value;
                }
            }
        }
    }
}

/// Used for computing one block's complete `[head][query][key]` smolgen
/// bias.
///
/// # Arguments
///
/// * `input` - feature-major body activation
/// * `smolgen` - per-block smolgen parameters
/// * `shared` - globally shared smolgen projection matrix
/// * `epsilon` - layer-normalization epsilon
/// * `compressed` - scratch for the feature-major compression output
/// * `flat` - scratch for the token-major flattened compression
/// * `mid` - scratch for the first vector projection
/// * `generated` - scratch for the per-head coefficients
/// * `bias` - destination for the per-head attention biases
/// * `team` - the forward pass worker team
// Each scratch slice is a separate stage buffer; forward.rs passes disjoint field
// borrows of one Workspace, so the stages stay independent without copying.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_smolgen_bias<'weights>(
    input: &mut Vec<f32>,
    smolgen: &'weights Smolgen,
    shared: &'weights [f32],
    epsilon: f32,
    widths: Widths,
    compressed: &mut [f32],
    flat: &mut Vec<f32>,
    mid: &mut Vec<f32>,
    generated: &mut Vec<f32>,
    bias: &mut [f32],
    team: &mut Team<'_, 'weights>,
) {
    smolgen.compress.forward(input, TOKENS, compressed, team);
    for token in 0..TOKENS {
        for channel in 0..widths.smolgen_channels {
            flat[token * widths.smolgen_channels + channel] = compressed[channel * TOKENS + token];
        }
    }
    smolgen.dense1.forward(flat, 1, mid, team);
    activate_in_place(mid, Bt4Activation::Swish);
    layer_norm_feature_major(
        mid,
        1,
        widths.smolgen_hidden,
        &smolgen.ln1_gamma,
        &smolgen.ln1_beta,
        epsilon,
    );
    smolgen.dense2.forward(mid, 1, generated, team);
    activate_in_place(generated, Bt4Activation::Swish);
    layer_norm_feature_major(
        generated,
        1,
        widths.heads * widths.smolgen_per_head,
        &smolgen.ln2_gamma,
        &smolgen.ln2_beta,
        epsilon,
    );
    team.run(
        Kernel::Smolgen(shared, widths.smolgen_per_head),
        &mut [generated],
        bias,
        ATTENTION_MAP,
        true,
    );
}

/// Used for projecting a contiguous worker-owned range of smolgen heads.
///
/// # Arguments
///
/// * `shared` - shared `[attention_cell][per_head_feature]` matrix
/// * `generated` - per-head coefficient vectors for all heads
/// * `output` - destination slice covering whole heads
/// * `first_head` - global index of the first head written
pub(super) fn project_smolgen_heads(
    shared: &[f32],
    generated: &[f32],
    output: &mut [f32],
    first_head: usize,
    per_head: usize,
) {
    const HEAD_LANES: usize = 4;
    debug_assert_eq!(output.len() % ATTENTION_MAP, 0);
    let (groups, remaining) = output
        .split_at_mut(output.len() / (HEAD_LANES * ATTENTION_MAP) * HEAD_LANES * ATTENTION_MAP);
    let mut head = first_head;
    for group in groups.chunks_exact_mut(HEAD_LANES * ATTENTION_MAP) {
        // Transpose four heads' coefficients into contiguous lanes. The
        // shared weights stay in their original order for the helper upload.
        let mut coefficients = [[0.0; HEAD_LANES]; PINNED_WIDTHS.smolgen_per_head];
        for (dimension, lane) in coefficients[..per_head].iter_mut().enumerate() {
            *lane = std::array::from_fn(|offset| generated[(head + offset) * per_head + dimension]);
        }
        let (first, others) = group.split_at_mut(ATTENTION_MAP);
        let (second, others) = others.split_at_mut(ATTENTION_MAP);
        let (third, fourth) = others.split_at_mut(ATTENTION_MAP);
        for (cell, weights) in shared.chunks_exact(per_head).enumerate() {
            let mut sums = [0.0; HEAD_LANES];
            for (lane, &weight) in coefficients.iter().zip(weights) {
                for (sum, &coefficient) in sums.iter_mut().zip(lane) {
                    *sum += coefficient * weight;
                }
            }
            [first[cell], second[cell], third[cell], fourth[cell]] = sums;
        }
        head += HEAD_LANES;
    }

    for output_head in remaining.chunks_exact_mut(ATTENTION_MAP) {
        let coefficients = &generated[head * per_head..(head + 1) * per_head];
        for (output_value, weights) in output_head.iter_mut().zip(shared.chunks_exact(per_head)) {
            let mut sum = 0.0_f32;
            for (&coefficient, &weight) in coefficients.iter().zip(weights) {
                sum += coefficient * weight;
            }
            *output_value = sum;
        }
        head += 1;
    }
}

/// Used for computing a contiguous range of heads into its local
/// feature-major slice.
///
/// Each head applies scaled query-key scores plus its smolgen bias, a stable
/// softmax, and the value reduction for every query token.
///
/// # Arguments
///
/// * `query` - feature-major query projection
/// * `key` - feature-major key projection
/// * `value` - feature-major value projection
/// * `bias` - per-head `[head][query][key]` smolgen biases
/// * `output` - destination slice covering whole heads
/// * `first_head` - global index of the first head written
pub(super) fn attention_head_range(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    bias: &[f32],
    output: &mut [f32],
    first_head: usize,
    depth: usize,
) {
    debug_assert_eq!(output.len() % (depth * TOKENS), 0);
    let local_heads = output.len() / (depth * TOKENS);
    let inverse_scale = (1.0_f64 / (depth as f64).sqrt()) as f32;
    for local_head in 0..local_heads {
        let head = first_head + local_head;
        let feature_base = head * depth;
        let local_feature_base = local_head * depth;
        let bias_base = head * ATTENTION_MAP;
        let start = feature_base * TOKENS;
        let end = start + depth * TOKENS;
        let head_bias = &bias[bias_base..bias_base + ATTENTION_MAP];
        for (query_token, bias_row) in head_bias.chunks_exact(TOKENS).enumerate() {
            let mut scores = query_key_row(&query[start..end], &key[start..end], query_token);
            for (score, &bias) in scores.iter_mut().zip(bias_row) {
                *score = *score * inverse_scale + bias;
            }
            softmax_in_place(&mut scores);
            for dimension in 0..depth {
                let feature = feature_base + dimension;
                let mut sum = 0.0_f32;
                for key_token in 0..TOKENS {
                    sum += scores[key_token] * value[feature * TOKENS + key_token];
                }
                output[(local_feature_base + dimension) * TOKENS + query_token] = sum;
            }
        }
    }
}

/// Computes the query token's dot product with every key token. For each
/// output lane the feature order is unchanged. The inner loop works across
/// independent outputs so it can vectorize without reassociating the sums.
pub(super) fn query_key_row(query: &[f32], key: &[f32], token: usize) -> [f32; TOKENS] {
    let mut scores = [0.0; TOKENS];
    for (query_lane, key_lane) in query.chunks_exact(TOKENS).zip(key.chunks_exact(TOKENS)) {
        let query_value = query_lane[token];
        for (score, &key_value) in scores.iter_mut().zip(key_lane) {
            *score += query_value * key_value;
        }
    }
    scores
}

/// Used for applying an activation with the Java reference's f64
/// transcendental and f32 storage boundaries.
///
/// # Arguments
///
/// * `values` - activations rewritten in place
/// * `activation` - activation kind; `None` leaves the values untouched
pub(super) fn activate_in_place(values: &mut [f32], activation: Bt4Activation) {
    if matches!(activation, Bt4Activation::None) {
        return;
    }
    for value in values {
        let input = *value;
        *value = match activation {
            Bt4Activation::None => input,
            Bt4Activation::Relu => input.max(0.0),
            Bt4Activation::Mish => input * f64::from(softplus(input)).tanh() as f32,
            Bt4Activation::Swish => input / (1.0 + (-f64::from(input)).exp() as f32),
            Bt4Activation::Tanh => f64::from(input).tanh() as f32,
        };
    }
}

/// Used for computing the numerically stable softplus used by Mish.
///
/// Large positive inputs return themselves and large negative inputs return
/// the plain exponential, avoiding overflow in `ln(1 + e^x)`.
///
/// # Arguments
///
/// * `value` - softplus input
///
/// # Returns
///
/// Softplus of the input at the reference precision boundary.
fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else if value < -20.0 {
        f64::from(value).exp() as f32
    } else {
        f64::from(value).exp().ln_1p() as f32
    }
}

/// Used for applying layer normalization independently to every token of a
/// feature-major activation.
///
/// # Arguments
///
/// * `values` - feature-major `[feature][token]` activations rewritten in
///   place
/// * `tokens` - token count
/// * `features` - feature count normalized per token
/// * `gamma` - per-feature scale vector
/// * `beta` - per-feature bias vector
/// * `epsilon` - variance stabilizer added before the square root
pub(super) fn layer_norm_feature_major(
    values: &mut [f32],
    tokens: usize,
    features: usize,
    gamma: &[f32],
    beta: &[f32],
    epsilon: f32,
) {
    debug_assert_eq!(values.len(), features * tokens);
    debug_assert_eq!(gamma.len(), features);
    debug_assert_eq!(beta.len(), features);
    for token in 0..tokens {
        let mut mean = 0.0_f32;
        for feature in 0..features {
            mean += values[feature * tokens + token];
        }
        mean /= features as f32;
        let mut variance = 0.0_f32;
        for feature in 0..features {
            let centered = values[feature * tokens + token] - mean;
            variance += centered * centered;
        }
        let denominator = variance / features as f32 + epsilon;
        let inverse_standard_deviation = (1.0_f64 / f64::from(denominator).sqrt()) as f32;
        for feature in 0..features {
            let index = feature * tokens + token;
            values[index] = (values[index] - mean) * inverse_standard_deviation * gamma[feature]
                + beta[feature];
        }
    }
}

/// Used for scaling a sublayer output before adding the matching residual
/// activation.
///
/// # Arguments
///
/// * `output` - sublayer output scaled by `alpha` and rewritten in place
/// * `residual` - residual activation added element-wise
/// * `alpha` - `DeepNet` residual scale
pub(super) fn residual_add_in_place(output: &mut [f32], residual: &[f32], alpha: f32) {
    debug_assert_eq!(output.len(), residual.len());
    for index in 0..output.len() {
        output[index] *= alpha;
        output[index] += residual[index];
    }
}

/// Used for applying an in-place stable softmax using the reference f64
/// exponential and f32 accumulation behavior.
///
/// The maximum is subtracted before exponentiation; an all-zero sum leaves
/// the exponentials unnormalized instead of dividing by zero.
///
/// # Arguments
///
/// * `values` - logits rewritten in place with their softmax
pub(super) fn softmax_in_place(values: &mut [f32]) {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for value in values.iter_mut() {
        *value = f64::from(*value - maximum).exp() as f32;
        sum += *value;
    }
    if sum > 0.0 {
        for value in values {
            *value /= sum;
        }
    }
}
