//! The reusable activation workspace and the passes that run the pinned BT4 v2
//! network over it: the input stack and transformer body, the attention policy
//! head, and the WDL value head.
//!
//! [`Workspace`] holds every activation and scratch tensor, sized once from the
//! layer dimensions. [`run_body`] runs `PE_DENSE`, the gated input FFN and the
//! fifteen smolgen-biased attention blocks, leaving the final trunk activation
//! in `flow`; [`run_policy`] and [`run_value`] each read it, the policy head
//! writing the internal 67-plane attention policy into the workspace and the
//! value head returning softmax-normalized win/draw/loss. The passes sequence
//! the layers of [`Weights`] and the slice kernels of
//! [`kernels`](super::kernels) and add only the token-major/feature-major
//! reshuffles, the input gates, the policy products and the promotion planes.
//!
//! Invariants: the encoded input planes must already be in `encoded` before
//! [`run_body`], and the passes run in body, policy, value order. Each pass
//! overwrites its scratch before reading it. The single-thread passes allocate
//! no scratch beyond the workspace. Multi-thread stages use one scoped team
//! for the entire pass and fall back to inline work if admission fails.
//! [`Workspace::new`] reports a refused reservation as a `ResourceLimit`
//! [`Bt4Error`].
//!
//! [`Bt4Network`](super::Bt4Network) owns one workspace and is the only caller:
//! it fills `encoded`, runs the three passes and gathers from `internal_policy`.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::kernels::{
    activate_in_place, compute_smolgen_bias, layer_norm_feature_major, query_key_row,
    residual_add_in_place, softmax_in_place,
};
use super::weights::{EncoderBlock, Weights};
use super::workers::{Kernel, Team};
use super::{zeroed, ATTENTION_MAP, PREPROC_CHANNELS, WDL_OUTPUTS};
use crate::bt4::{Bt4Activation, Bt4Error};
use crate::bt4_encoding::{FROM_TO_POLICY_SIZE, INPUT_CHANNELS, INTERNAL_POLICY_SIZE, TOKENS};

/// Reusable model-sized activation buffers.
///
/// Every buffer is allocated once from validated layer dimensions and
/// overwritten on each prediction. Scoped workers have their own runtime costs.
#[derive(Debug)]
pub(super) struct Workspace {
    /// Used for holding the caller-provided `[channel][token]`
    /// planes.
    pub(super) encoded: Vec<f32>,
    /// Used for holding the token-major leading-feature vector for `PE_DENSE`.
    preproc_input: Vec<f32>,
    /// Used for holding the token-major `PE_DENSE` projection output.
    preproc_output: Vec<f32>,
    /// Used for holding the feature-major concatenated base and preprocessed
    /// input.
    embedding_input: Vec<f32>,
    /// Used for holding the current body activation.
    flow: Vec<f32>,
    /// Used for holding the attention or residual output activation.
    next: Vec<f32>,
    /// Used for holding the query projection scratch.
    query: Vec<f32>,
    /// Used for holding the key projection scratch.
    key: Vec<f32>,
    /// Used for holding the value projection scratch.
    value: Vec<f32>,
    /// Used for holding the concatenated attention-head output.
    combined: Vec<f32>,
    /// Used for holding the feed-forward hidden activation.
    ffn_hidden: Vec<f32>,
    /// Used for holding the feature-major smolgen compression output.
    smolgen_compressed: Vec<f32>,
    /// Used for holding the token-major flattened smolgen compression input.
    smolgen_flat: Vec<f32>,
    /// Used for holding the first smolgen vector projection.
    smolgen_mid: Vec<f32>,
    /// Used for holding the per-head smolgen coefficients.
    smolgen_generated: Vec<f32>,
    /// Used for holding the per-head square-to-square attention biases.
    smolgen_bias: Vec<f32>,
    /// Used for holding the policy embedding activation.
    policy_flow: Vec<f32>,
    /// Used for holding the policy query projection.
    policy_query: Vec<f32>,
    /// Used for holding the policy key projection.
    policy_key: Vec<f32>,
    /// Used for holding the internal 67-plane attention policy.
    pub(super) internal_policy: Vec<f32>,
    /// Used for holding the value embedding activation.
    value_embedding: Vec<f32>,
    /// Used for holding the token-major flattened value embedding.
    value_flat: Vec<f32>,
    /// Used for holding the value hidden activation.
    value_hidden: Vec<f32>,
    /// Used for holding the WDL logits before softmax.
    value_logits: Vec<f32>,
}

impl Workspace {
    /// Used for allocating every scratch tensor once from validated layer
    /// dimensions.
    ///
    /// # Arguments
    ///
    /// * `weights` - typed layers whose shapes size the buffers
    ///
    /// # Returns
    ///
    /// Zero-filled workspace covering the body, both heads, and smolgen.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when any buffer reservation fails.
    pub(super) fn new(weights: &Weights) -> Result<Self, Bt4Error> {
        let widths = weights.widths;
        let trunk = widths.embedding * TOKENS;
        let preproc_output = weights.input.preproc.output;
        let embedding_input = weights.input.embedding.input * TOKENS;
        let policy_width = weights.policy.embedding.output * TOKENS;
        let policy_projection = weights.policy.query.output * TOKENS;
        let value_width = weights.value.embedding.output * TOKENS;
        Ok(Self {
            encoded: zeroed(INPUT_CHANNELS * TOKENS, "BT4 encoded input")?,
            preproc_input: zeroed(PREPROC_CHANNELS * TOKENS, "BT4 preproc input")?,
            preproc_output: zeroed(preproc_output, "BT4 preproc output")?,
            embedding_input: zeroed(embedding_input, "BT4 embedding input")?,
            flow: zeroed(trunk, "BT4 body flow")?,
            next: zeroed(trunk, "BT4 body next")?,
            query: zeroed(trunk, "BT4 attention query")?,
            key: zeroed(trunk, "BT4 attention key")?,
            value: zeroed(trunk, "BT4 attention value")?,
            combined: zeroed(trunk, "BT4 combined attention")?,
            ffn_hidden: zeroed(widths.ffn * TOKENS, "BT4 FFN hidden")?,
            smolgen_compressed: zeroed(
                widths.smolgen_channels * TOKENS,
                "BT4 smolgen compression",
            )?,
            smolgen_flat: zeroed(widths.smolgen_channels * TOKENS, "BT4 smolgen flat")?,
            smolgen_mid: zeroed(widths.smolgen_hidden, "BT4 smolgen hidden")?,
            smolgen_generated: zeroed(
                widths.heads * widths.smolgen_per_head,
                "BT4 smolgen generated",
            )?,
            smolgen_bias: zeroed(widths.heads * ATTENTION_MAP, "BT4 smolgen bias")?,
            policy_flow: zeroed(policy_width, "BT4 policy embedding")?,
            policy_query: zeroed(policy_projection, "BT4 policy query")?,
            policy_key: zeroed(policy_projection, "BT4 policy key")?,
            internal_policy: zeroed(INTERNAL_POLICY_SIZE, "BT4 internal policy")?,
            value_embedding: zeroed(value_width, "BT4 value embedding")?,
            value_flat: zeroed(value_width, "BT4 flattened value")?,
            value_hidden: zeroed(weights.value.fc1.output, "BT4 value hidden")?,
            value_logits: zeroed(WDL_OUTPUTS, "BT4 WDL logits")?,
        })
    }

    /// Used for clearing every reusable activation before and after backend
    /// admission probing.
    #[cfg(feature = "gpu")]
    pub(super) fn clear(&mut self) {
        self.encoded.fill(0.0);
        self.preproc_input.fill(0.0);
        self.preproc_output.fill(0.0);
        self.embedding_input.fill(0.0);
        self.flow.fill(0.0);
        self.next.fill(0.0);
        self.query.fill(0.0);
        self.key.fill(0.0);
        self.value.fill(0.0);
        self.combined.fill(0.0);
        self.ffn_hidden.fill(0.0);
        self.smolgen_compressed.fill(0.0);
        self.smolgen_flat.fill(0.0);
        self.smolgen_mid.fill(0.0);
        self.smolgen_generated.fill(0.0);
        self.smolgen_bias.fill(0.0);
        self.policy_flow.fill(0.0);
        self.policy_query.fill(0.0);
        self.policy_key.fill(0.0);
        self.internal_policy.fill(0.0);
        self.value_embedding.fill(0.0);
        self.value_flat.fill(0.0);
        self.value_hidden.fill(0.0);
        self.value_logits.fill(0.0);
    }
}

/// Used for running `PE_DENSE`, the gated input FFN, and all transformer
/// body blocks.
///
/// The final body activation is left in `workspace.flow` for both heads.
///
/// # Arguments
///
/// * `weights` - complete typed parameter set
/// * `workspace` - buffers with `encoded` already populated
/// * `team` - the forward pass worker team
pub(super) fn run_body<'weights>(
    weights: &'weights Weights,
    workspace: &mut Workspace,
    team: &mut Team<'_, 'weights>,
) {
    for token in 0..TOKENS {
        for channel in 0..PREPROC_CHANNELS {
            workspace.preproc_input[token * PREPROC_CHANNELS + channel] =
                workspace.encoded[channel * TOKENS + token];
        }
    }
    weights.input.preproc.forward(
        &mut workspace.preproc_input,
        1,
        &mut workspace.preproc_output,
        team,
    );
    let preprocessed_per_token = weights.input.preproc.output / TOKENS;
    for channel in 0..INPUT_CHANNELS {
        let base = channel * TOKENS;
        workspace.embedding_input[base..base + TOKENS]
            .copy_from_slice(&workspace.encoded[base..base + TOKENS]);
    }
    for feature in 0..preprocessed_per_token {
        let output_base = (INPUT_CHANNELS + feature) * TOKENS;
        for token in 0..TOKENS {
            workspace.embedding_input[output_base + token] =
                workspace.preproc_output[token * preprocessed_per_token + feature];
        }
    }
    weights.input.embedding.forward(
        &mut workspace.embedding_input,
        TOKENS,
        &mut workspace.flow,
        team,
    );
    activate_in_place(&mut workspace.flow, Bt4Activation::Mish);
    layer_norm_feature_major(
        &mut workspace.flow,
        TOKENS,
        weights.widths.embedding,
        &weights.input.embedding_ln_gamma,
        &weights.input.embedding_ln_beta,
        weights.layer_norm_epsilon,
    );
    for index in 0..workspace.flow.len() {
        workspace.flow[index] *= weights.input.mult_gate[index];
        workspace.flow[index] += weights.input.add_gate[index];
    }
    weights
        .input
        .ffn_in
        .forward(&mut workspace.flow, TOKENS, &mut workspace.ffn_hidden, team);
    activate_in_place(&mut workspace.ffn_hidden, Bt4Activation::Mish);
    weights
        .input
        .ffn_out
        .forward(&mut workspace.ffn_hidden, TOKENS, &mut workspace.next, team);
    residual_add_in_place(&mut workspace.next, &workspace.flow, weights.residual_alpha);
    layer_norm_feature_major(
        &mut workspace.next,
        TOKENS,
        weights.widths.embedding,
        &weights.input.ffn_ln_gamma,
        &weights.input.ffn_ln_beta,
        weights.layer_norm_epsilon,
    );
    workspace.flow.copy_from_slice(&workspace.next);

    for block in &weights.encoders {
        run_attention(block, weights, workspace, team);
        residual_add_in_place(&mut workspace.next, &workspace.flow, weights.residual_alpha);
        layer_norm_feature_major(
            &mut workspace.next,
            TOKENS,
            weights.widths.embedding,
            &block.ln1_gamma,
            &block.ln1_beta,
            weights.layer_norm_epsilon,
        );
        block
            .ffn_in
            .forward(&mut workspace.next, TOKENS, &mut workspace.ffn_hidden, team);
        activate_in_place(&mut workspace.ffn_hidden, Bt4Activation::Mish);
        block
            .ffn_out
            .forward(&mut workspace.ffn_hidden, TOKENS, &mut workspace.flow, team);
        residual_add_in_place(&mut workspace.flow, &workspace.next, weights.residual_alpha);
        layer_norm_feature_major(
            &mut workspace.flow,
            TOKENS,
            weights.widths.embedding,
            &block.ln2_gamma,
            &block.ln2_beta,
            weights.layer_norm_epsilon,
        );
    }
}

/// Used for running smolgen-biased multi-head attention and writing its
/// output projection to `workspace.next`.
///
/// # Arguments
///
/// * `block` - encoder block supplying the attention parameters
/// * `weights` - shared smolgen projection and model widths
/// * `workspace` - buffers with `flow` holding the block input
/// * `team` - the forward pass worker team
fn run_attention<'weights>(
    block: &'weights EncoderBlock,
    weights: &'weights Weights,
    workspace: &mut Workspace,
    team: &mut Team<'_, 'weights>,
) {
    block
        .attention
        .query
        .forward(&mut workspace.flow, TOKENS, &mut workspace.query, team);
    block
        .attention
        .key
        .forward(&mut workspace.flow, TOKENS, &mut workspace.key, team);
    block
        .attention
        .value
        .forward(&mut workspace.flow, TOKENS, &mut workspace.value, team);
    compute_smolgen_bias(
        &mut workspace.flow,
        &block.attention.smolgen,
        &weights.smolgen_projection,
        weights.layer_norm_epsilon,
        weights.widths,
        &mut workspace.smolgen_compressed,
        &mut workspace.smolgen_flat,
        &mut workspace.smolgen_mid,
        &mut workspace.smolgen_generated,
        &mut workspace.smolgen_bias,
        team,
    );
    let depth = weights.widths.embedding / weights.widths.heads;
    team.run(
        Kernel::Attention(depth),
        &mut [
            &mut workspace.query,
            &mut workspace.key,
            &mut workspace.value,
            &mut workspace.smolgen_bias,
        ],
        &mut workspace.combined,
        depth * TOKENS,
        true,
    );
    block
        .attention
        .output
        .forward(&mut workspace.combined, TOKENS, &mut workspace.next, team);
}

/// Used for running the attention policy head into the reusable internal
/// policy tensor.
///
/// Scaled from/to query-key products fill the 64x64 portion; the promotion
/// planes are appended afterwards.
///
/// # Arguments
///
/// * `weights` - complete typed parameter set
/// * `workspace` - buffers with `flow` holding the final body activation
/// * `team` - the forward pass worker team
pub(super) fn run_policy<'weights>(
    weights: &'weights Weights,
    workspace: &mut Workspace,
    team: &mut Team<'_, 'weights>,
) {
    weights.policy.embedding.forward(
        &mut workspace.flow,
        TOKENS,
        &mut workspace.policy_flow,
        team,
    );
    activate_in_place(&mut workspace.policy_flow, Bt4Activation::Mish);
    weights.policy.query.forward(
        &mut workspace.policy_flow,
        TOKENS,
        &mut workspace.policy_query,
        team,
    );
    weights.policy.key.forward(
        &mut workspace.policy_flow,
        TOKENS,
        &mut workspace.policy_key,
        team,
    );
    workspace.internal_policy.fill(0.0);
    let policy_dimension = weights.policy.query.output;
    let inverse_scale = (1.0_f64 / (policy_dimension as f64).sqrt()) as f32;
    for (from, row) in workspace.internal_policy[..FROM_TO_POLICY_SIZE]
        .chunks_exact_mut(TOKENS)
        .enumerate()
    {
        let scores = query_key_row(&workspace.policy_query, &workspace.policy_key, from);
        for (logit, score) in row.iter_mut().zip(scores) {
            *logit = score * inverse_scale;
        }
    }
    add_promotion_logits(
        &workspace.policy_key,
        policy_dimension,
        &weights.policy.promotion_weights,
        &mut workspace.internal_policy,
    );
}

/// Used for adding the three promotion-offset planes exactly as LC0's
/// attention backend.
///
/// Each row combines the from/to knight baseline, one piece offset, and the
/// fourth shared knight-offset projection.
///
/// # Arguments
///
/// * `key` - feature-major policy key projection
/// * `policy_dimension` - policy projection width
/// * `promotion_weights` - four promotion projections in row-major order
/// * `internal` - internal policy tensor receiving the promotion planes
fn add_promotion_logits(
    key: &[f32],
    policy_dimension: usize,
    promotion_weights: &[f32],
    internal: &mut [f32],
) {
    for from_file in 0_usize..8 {
        let minimum_to = from_file.saturating_sub(1);
        let maximum_to = (from_file + 1).min(7);
        for to_file in minimum_to..=maximum_to {
            let from = 48 + from_file;
            let to = 56 + to_file;
            let base = internal[from * TOKENS + to];
            let shared_knight =
                promotion_projection(key, to, policy_dimension, promotion_weights, 3);
            for promotion in 0..3 {
                let index = FROM_TO_POLICY_SIZE + from_file * 24 + to_file * 3 + promotion;
                internal[index] = base
                    + shared_knight
                    + promotion_projection(key, to, policy_dimension, promotion_weights, promotion);
            }
        }
    }
}

/// Used for computing one destination-key promotion projection.
///
/// # Arguments
///
/// * `key` - feature-major policy key projection
/// * `token` - destination square token
/// * `policy_dimension` - policy projection width
/// * `weights` - four promotion projections in row-major order
/// * `output` - promotion projection row index
///
/// # Returns
///
/// Dot product of the destination key and the selected projection row.
fn promotion_projection(
    key: &[f32],
    token: usize,
    policy_dimension: usize,
    weights: &[f32],
    output: usize,
) -> f32 {
    let mut sum = 0.0_f32;
    let weight_base = output * policy_dimension;
    for dimension in 0..policy_dimension {
        sum += key[dimension * TOKENS + token] * weights[weight_base + dimension];
    }
    sum
}

/// Used for running the WDL head and returning normalized win/draw/loss
/// probabilities.
///
/// # Arguments
///
/// * `weights` - complete typed parameter set
/// * `workspace` - buffers with `flow` holding the final body activation
/// * `team` - the forward pass worker team
///
/// # Returns
///
/// Softmax-normalized probabilities ordered win, draw, loss.
pub(super) fn run_value<'weights>(
    weights: &'weights Weights,
    workspace: &mut Workspace,
    team: &mut Team<'_, 'weights>,
) -> [f32; WDL_OUTPUTS] {
    weights.value.embedding.forward(
        &mut workspace.flow,
        TOKENS,
        &mut workspace.value_embedding,
        team,
    );
    activate_in_place(&mut workspace.value_embedding, Bt4Activation::Mish);
    let value_features = weights.value.embedding.output;
    for token in 0..TOKENS {
        for feature in 0..value_features {
            workspace.value_flat[token * value_features + feature] =
                workspace.value_embedding[feature * TOKENS + token];
        }
    }
    weights.value.fc1.forward(
        &mut workspace.value_flat,
        1,
        &mut workspace.value_hidden,
        team,
    );
    activate_in_place(&mut workspace.value_hidden, Bt4Activation::Mish);
    weights.value.fc2.forward(
        &mut workspace.value_hidden,
        1,
        &mut workspace.value_logits,
        team,
    );
    softmax_in_place(&mut workspace.value_logits);
    [
        workspace.value_logits[0],
        workspace.value_logits[1],
        workspace.value_logits[2],
    ]
}
