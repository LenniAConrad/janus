//! The pinned BT4 v2 parameter set as typed layers, and the loader that builds
//! it from a decoded container.
//!
//! Owns [`Weights`]: the input stack, fifteen encoder blocks each carrying its
//! own smolgen generator, the shared smolgen matrix, the policy and value heads,
//! and the compressed-policy gather. Every projection is a [`Dense`] layer whose
//! arithmetic lives in [`kernels`](super::kernels) beside the other slice
//! kernels. [`load_weights`] takes the container's tensors in exact manifest
//! order through a private cursor that checks every hierarchical name and
//! element count against the pinned dimensions, transposes the two serialized
//! input gates to the feature-major activation layout, and derives the
//! `DeepNet` residual scale and the policy gather.
//!
//! Invariants: nothing here changes after load. Each tensor is checked for name
//! and element count as it is taken and the manifest for exact exhaustion, all
//! before a [`Weights`] value exists, so the forward passes only
//! `debug_assert!` shapes. Every failure is a [`Bt4Error`]: a name or shape
//! mismatch is `UnsupportedShape`, a manifest or payload disagreement is a
//! format error, and a refused reservation is `ResourceLimit`.
//!
//! [`Bt4Network::load`](super::Bt4Network::load) is
//! the only caller of [`load_weights`]; `forward` reads the layer fields, and
//! its workspace constructor sizes every buffer from the layer dimensions.

// Production code in this file has no panicking unwrap, expect or unchecked
// index or slice; tests keep theirs.
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)
)]

use super::{zeroed, Bt4Info, Widths, ATTENTION_MAP, PREPROC_CHANNELS, WDL_OUTPUTS};
use crate::bt4::{Bt4Error, Bt4ErrorKind, Bt4Model, Bt4TensorInfo};
use crate::bt4_encoding::{compressed_by_internal_map, INPUT_CHANNELS, POLICY_SIZE, TOKENS};
use crate::loader_error::try_filled_vec;

/// Immutable row-major affine layer.
///
/// The forward pass reads each `[output][input]` weight once and applies it
/// to a contiguous token lane of feature-major activations.
#[derive(Debug)]
pub(super) struct Dense {
    /// Used for recording the input feature count.
    pub(super) input: usize,
    /// Used for recording the output feature count and bias width.
    pub(super) output: usize,
    /// Used for holding the coefficients in `[output][input]` order.
    pub(super) weights: Vec<f32>,
    /// Used for holding one additive value per output feature.
    pub(super) bias: Vec<f32>,
}

/// Input projection, gates, and embedding FFN.
///
/// These layers turn the encoded classical planes into the feature-major
/// trunk activation consumed by the transformer body.
#[derive(Debug)]
pub(super) struct InputStack {
    /// Used for holding the global `PE_DENSE` preprocessor.
    pub(super) preproc: Dense,
    /// Used for holding the main per-token feature projection.
    pub(super) embedding: Dense,
    /// Used for holding the scale vector for embedding layer normalization.
    pub(super) embedding_ln_gamma: Vec<f32>,
    /// Used for holding the bias vector for embedding layer normalization.
    pub(super) embedding_ln_beta: Vec<f32>,
    /// Used for holding the multiplicative `[feature][token]` input gate.
    pub(super) mult_gate: Vec<f32>,
    /// Used for holding the additive `[feature][token]` input gate.
    pub(super) add_gate: Vec<f32>,
    /// Used for holding the first embedding-FFN projection.
    pub(super) ffn_in: Dense,
    /// Used for holding the second embedding-FFN projection.
    pub(super) ffn_out: Dense,
    /// Used for holding the scale vector for the embedding-FFN
    /// post-normalization.
    pub(super) ffn_ln_gamma: Vec<f32>,
    /// Used for holding the bias vector for the embedding-FFN
    /// post-normalization.
    pub(super) ffn_ln_beta: Vec<f32>,
}

/// Per-block smolgen attention-bias generator.
///
/// Smolgen compresses the board activation, projects it through two dense
/// layers, and produces per-head coefficients later expanded through the
/// globally shared projection matrix.
#[derive(Debug)]
pub(super) struct Smolgen {
    /// Used for holding the per-token compression from the body width.
    pub(super) compress: Dense,
    /// Used for holding the projection of the flattened compressed board.
    pub(super) dense1: Dense,
    /// Used for holding the first vector-normalization scale.
    pub(super) ln1_gamma: Vec<f32>,
    /// Used for holding the first vector-normalization bias.
    pub(super) ln1_beta: Vec<f32>,
    /// Used for holding the projection to all per-head coefficients.
    pub(super) dense2: Dense,
    /// Used for holding the second vector-normalization scale.
    pub(super) ln2_gamma: Vec<f32>,
    /// Used for holding the second vector-normalization bias.
    pub(super) ln2_beta: Vec<f32>,
}

/// Multi-head self-attention parameters.
#[derive(Debug)]
pub(super) struct Attention {
    /// Used for holding the query projection.
    pub(super) query: Dense,
    /// Used for holding the key projection.
    pub(super) key: Dense,
    /// Used for holding the value projection.
    pub(super) value: Dense,
    /// Used for holding the projection after concatenating the attention
    /// heads.
    pub(super) output: Dense,
    /// Used for holding the data-dependent attention-bias generator.
    pub(super) smolgen: Smolgen,
}

/// One post-layer-normalized transformer body block.
#[derive(Debug)]
pub(super) struct EncoderBlock {
    /// Used for holding the self-attention sublayer.
    pub(super) attention: Attention,
    /// Used for holding the first feed-forward projection.
    pub(super) ffn_in: Dense,
    /// Used for holding the second feed-forward projection.
    pub(super) ffn_out: Dense,
    /// Used for holding the attention residual-normalization scale.
    pub(super) ln1_gamma: Vec<f32>,
    /// Used for holding the attention residual-normalization bias.
    pub(super) ln1_beta: Vec<f32>,
    /// Used for holding the FFN residual-normalization scale.
    pub(super) ln2_gamma: Vec<f32>,
    /// Used for holding the FFN residual-normalization bias.
    pub(super) ln2_beta: Vec<f32>,
}

/// Attention policy-head tensors.
#[derive(Debug)]
pub(super) struct PolicyHead {
    /// Used for holding the per-token projection from the body.
    pub(super) embedding: Dense,
    /// Used for holding the query projection for from squares.
    pub(super) query: Dense,
    /// Used for holding the key projection for destination squares.
    pub(super) key: Dense,
    /// Used for holding three promoted-piece offsets plus the shared knight
    /// baseline projection.
    pub(super) promotion_weights: Vec<f32>,
}

/// Dense WDL value-head tensors.
#[derive(Debug)]
pub(super) struct ValueHead {
    /// Used for holding the per-token projection from the body.
    pub(super) embedding: Dense,
    /// Used for holding the hidden projection after token-major flattening.
    pub(super) fc1: Dense,
    /// Used for holding the three-logit WDL projection.
    pub(super) fc2: Dense,
}

/// Complete immutable executable parameter set.
///
/// All tensors are typed and shape-checked at load time; nothing here changes
/// during prediction.
#[derive(Debug)]
pub(super) struct Weights {
    /// Used for holding the public model metadata.
    pub(super) info: Bt4Info,
    /// Shape of the validated execution profile, also used to allocate the workspace.
    pub(super) widths: Widths,
    /// Used for holding the input projection stack.
    pub(super) input: InputStack,
    /// Used for holding the ordered transformer body blocks.
    pub(super) encoders: Vec<EncoderBlock>,
    /// Used for holding the shared smolgen matrix in
    /// `[attention_cell][per_head_feature]` order.
    pub(super) smolgen_projection: Vec<f32>,
    /// Used for holding the attention policy head.
    pub(super) policy: PolicyHead,
    /// Used for holding the WDL value head.
    pub(super) value: ValueHead,
    /// Used for holding the internal indices in compressed-policy order,
    /// inverted from the encoding module's internal-to-compressed map.
    pub(super) policy_gather: Vec<usize>,
    /// Used for holding the positive layer-normalization epsilon from the
    /// container header.
    pub(super) layer_norm_epsilon: f32,
    /// Used for holding the `DeepNet` residual scale applied to the
    /// input-embedding FFN and every body sublayer output.
    pub(super) residual_alpha: f32,
}

/// Cursor that moves already-decoded tensors into typed layers in manifest
/// order while checking every expected hierarchical name.
struct TensorCursor<'a> {
    /// Used for holding the structural manifest produced before any large
    /// allocation.
    manifest: &'a [Bt4TensorInfo],
    /// Used for holding the owned decoded payloads moved directly into
    /// immutable layers.
    payloads: std::vec::IntoIter<Vec<f32>>,
    /// Used for tracking the index of the next tensor in both sequences.
    index: usize,
}

impl<'a> TensorCursor<'a> {
    /// Used for creating a cursor over equal-length manifest and payload
    /// sequences.
    ///
    /// # Arguments
    ///
    /// * `manifest` - structural tensor descriptions in container order
    /// * `payloads` - decoded tensor values in the same order
    ///
    /// # Returns
    ///
    /// Cursor positioned at the first tensor.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when the sequences have different lengths.
    fn new(manifest: &'a [Bt4TensorInfo], payloads: Vec<Vec<f32>>) -> Result<Self, Bt4Error> {
        if manifest.len() != payloads.len() {
            return Err(Bt4Error::invalid_format(
                "BT4 decoded tensor table does not match its manifest",
            ));
        }
        Ok(Self {
            manifest,
            payloads: payloads.into_iter(),
            index: 0,
        })
    }

    /// Used for moving one exact-name, exact-length tensor out of the
    /// decoded sequence.
    ///
    /// # Arguments
    ///
    /// * `name` - expected hierarchical tensor name
    /// * `elements` - exact element count the executable shape requires
    ///
    /// # Returns
    ///
    /// Owned tensor values, advancing the cursor by one.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when the manifest is exhausted, the name or
    /// element count mismatches, or the decoded payload is absent or changed
    /// length after validation.
    fn tensor(&mut self, name: &str, elements: usize) -> Result<Vec<f32>, Bt4Error> {
        let info = self.manifest.get(self.index).ok_or_else(|| {
            Bt4Error::invalid_format(format!("missing executable BT4 tensor {name}"))
        })?;
        if info.name != name {
            return Err(Bt4Error::new(
                Bt4ErrorKind::UnsupportedShape,
                format!(
                    "executable BT4 tensor {} is {}; expected {name}",
                    self.index, info.name
                ),
            ));
        }
        if info.elements != elements as u64 {
            return Err(Bt4Error::new(
                Bt4ErrorKind::UnsupportedShape,
                format!(
                    "{name} has {} values; executable shape requires {elements}",
                    info.elements
                ),
            ));
        }
        let values = self.payloads.next().ok_or_else(|| {
            Bt4Error::invalid_format(format!("decoded payload for {name} is absent"))
        })?;
        if values.len() != elements {
            return Err(Bt4Error::invalid_format(format!(
                "decoded {name} length changed after validation"
            )));
        }
        self.index += 1;
        Ok(values)
    }

    /// Used for moving a row-major dense layer with an exact executable
    /// shape.
    ///
    /// # Arguments
    ///
    /// * `name` - layer name prefix; `.weights` and `.bias` are appended
    /// * `input` - input feature count
    /// * `output` - output feature count and bias width
    ///
    /// # Returns
    ///
    /// Typed dense layer built from the next two tensors.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when either underlying tensor fails validation.
    fn dense(&mut self, name: &str, input: usize, output: usize) -> Result<Dense, Bt4Error> {
        let weights = self.tensor(&format!("{name}.weights"), input * output)?;
        let bias = self.tensor(&format!("{name}.bias"), output)?;
        Ok(Dense {
            input,
            output,
            weights,
            bias,
        })
    }

    /// Used for requiring exact exhaustion after the final value-head
    /// tensor.
    ///
    /// # Errors
    ///
    /// Returns [`Bt4Error`] when the loader did not consume the exact tensor
    /// manifest.
    fn finish(mut self) -> Result<(), Bt4Error> {
        if self.index != self.manifest.len() || self.payloads.next().is_some() {
            return Err(Bt4Error::new(
                Bt4ErrorKind::UnsupportedShape,
                "executable BT4 loader did not consume the exact tensor manifest",
            ));
        }
        Ok(())
    }
}

/// Used for moving the validated manifest payloads into the pinned
/// executable layout.
///
/// Tensors are consumed in exact manifest order: the input stack, fifteen
/// encoder blocks, the shared smolgen matrix, and the policy and value heads.
/// The `DeepNet` residual scale is derived from the encoder-layer count.
///
/// # Arguments
///
/// * `model` - opened and structurally validated BT4 container
///
/// # Returns
///
/// Complete typed parameter set including the geometry-derived policy
/// gather.
///
/// # Errors
///
/// Returns [`Bt4Error`] when tensor decoding, any name or shape check, the
/// encoder-table reservation, or the policy-gather construction fails.
pub(super) fn load_weights(model: &Bt4Model, widths: Widths) -> Result<Weights, Bt4Error> {
    let payloads = model.load_all_tensors()?;
    let mut cursor = TensorCursor::new(model.tensors(), payloads)?;
    let input = load_input_stack(&mut cursor, widths)?;
    let encoders = load_encoder_blocks(&mut cursor, widths)?;
    let smolgen_projection =
        cursor.tensor("body.smolgen_w", widths.smolgen_per_head * ATTENTION_MAP)?;
    let policy = load_policy_head(&mut cursor, widths)?;
    let value = load_value_head(&mut cursor, widths)?;
    cursor.finish()?;
    let policy_gather = build_policy_gather()?;
    let residual_alpha = (2.0_f64 * widths.layers as f64).powf(-0.25) as f32;
    Ok(Weights {
        info: Bt4Info {
            input_format: model.architecture().input_format,
            input_channels: INPUT_CHANNELS,
            tokens: TOKENS,
            embedding_size: widths.embedding,
            encoder_layers: widths.layers,
            attention_heads: widths.heads,
            policy_size: POLICY_SIZE,
            parameter_count: model.parameter_count(),
        },
        widths,
        input,
        encoders,
        smolgen_projection,
        policy,
        value,
        policy_gather,
        layer_norm_epsilon: model.architecture().layer_norm_epsilon,
        residual_alpha,
    })
}

/// Used for taking the input stack's ten tensors from the cursor: the
/// preprocessing and embedding projections, the embedding layer norm, the two
/// serialized gates (transposed to feature-major here, once) and the input
/// feed-forward block with its layer norm.
///
/// # Arguments
///
/// * `cursor` - manifest cursor positioned at `input.preproc`
///
/// # Returns
///
/// The typed input stack; the cursor is left at the first encoder tensor.
///
/// # Errors
///
/// Returns [`Bt4Error`] when any name or element-count check fails or the
/// gate transposition cannot allocate.
fn load_input_stack(cursor: &mut TensorCursor<'_>, widths: Widths) -> Result<InputStack, Bt4Error> {
    let preproc = cursor.dense(
        "input.preproc",
        PREPROC_CHANNELS * TOKENS,
        widths.preproc * TOKENS,
    )?;
    let embedding = cursor.dense(
        "input.embedding",
        INPUT_CHANNELS + widths.preproc,
        widths.embedding,
    )?;
    let embedding_ln_gamma = cursor.tensor("input.embedding_ln_gamma", widths.embedding)?;
    let embedding_ln_beta = cursor.tensor("input.embedding_ln_beta", widths.embedding)?;
    let mult_gate = token_to_feature_major(
        &cursor.tensor("input.mult_gate", TOKENS * widths.embedding)?,
        widths.embedding,
        TOKENS,
    )?;
    let add_gate = token_to_feature_major(
        &cursor.tensor("input.add_gate", TOKENS * widths.embedding)?,
        widths.embedding,
        TOKENS,
    )?;
    let ffn_in = cursor.dense("input.ffn.in", widths.embedding, widths.ffn)?;
    let ffn_out = cursor.dense("input.ffn.out", widths.ffn, widths.embedding)?;
    let ffn_ln_gamma = cursor.tensor("input.ffn_ln_gamma", widths.embedding)?;
    let ffn_ln_beta = cursor.tensor("input.ffn_ln_beta", widths.embedding)?;
    Ok(InputStack {
        preproc,
        embedding,
        embedding_ln_gamma,
        embedding_ln_beta,
        mult_gate,
        add_gate,
        ffn_in,
        ffn_out,
        ffn_ln_gamma,
        ffn_ln_beta,
    })
}

/// Used for taking all declared encoder blocks from the cursor in
/// block order into a table reserved up front.
///
/// # Arguments
///
/// * `cursor` - manifest cursor positioned at `body.encoder[0]`
///
/// # Returns
///
/// The encoder blocks, index `n` holding `body.encoder[n]`; the cursor is left
/// at `body.smolgen_w`.
///
/// # Errors
///
/// Returns [`Bt4Error`] when the table reservation is refused or any block's
/// name or element-count check fails.
fn load_encoder_blocks(
    cursor: &mut TensorCursor<'_>,
    widths: Widths,
) -> Result<Vec<EncoderBlock>, Bt4Error> {
    let mut encoders = Vec::new();
    encoders
        .try_reserve_exact(widths.layers)
        .map_err(|_| Bt4Error::resource_limit("cannot reserve BT4 encoder table"))?;
    for block in 0..widths.layers {
        encoders.push(load_encoder_block(cursor, block, widths)?);
    }
    Ok(encoders)
}

/// Used for taking one encoder block's tensors in manifest order: the four
/// attention projections, the block's smolgen generator, the feed-forward
/// pair and the two layer norms.
///
/// # Arguments
///
/// * `cursor` - manifest cursor positioned at the block's first tensor
/// * `block` - encoder index forming the `body.encoder[block]` name prefix
///
/// # Returns
///
/// The typed block; the cursor is left at the next block's first tensor.
///
/// # Errors
///
/// Returns [`Bt4Error`] when any name or element-count check fails.
fn load_encoder_block(
    cursor: &mut TensorCursor<'_>,
    block: usize,
    widths: Widths,
) -> Result<EncoderBlock, Bt4Error> {
    let prefix = format!("body.encoder[{block}]");
    let query = cursor.dense(
        &format!("{prefix}.attention.query"),
        widths.embedding,
        widths.embedding,
    )?;
    let key = cursor.dense(
        &format!("{prefix}.attention.key"),
        widths.embedding,
        widths.embedding,
    )?;
    let value = cursor.dense(
        &format!("{prefix}.attention.value"),
        widths.embedding,
        widths.embedding,
    )?;
    let output = cursor.dense(
        &format!("{prefix}.attention.out"),
        widths.embedding,
        widths.embedding,
    )?;
    let smolgen = load_smolgen(cursor, &prefix, widths)?;
    let ffn_in = cursor.dense(&format!("{prefix}.ffn.in"), widths.embedding, widths.ffn)?;
    let ffn_out = cursor.dense(&format!("{prefix}.ffn.out"), widths.ffn, widths.embedding)?;
    let ln1_gamma = cursor.tensor(&format!("{prefix}.ln1_gamma"), widths.embedding)?;
    let ln1_beta = cursor.tensor(&format!("{prefix}.ln1_beta"), widths.embedding)?;
    let ln2_gamma = cursor.tensor(&format!("{prefix}.ln2_gamma"), widths.embedding)?;
    let ln2_beta = cursor.tensor(&format!("{prefix}.ln2_beta"), widths.embedding)?;
    Ok(EncoderBlock {
        attention: Attention {
            query,
            key,
            value,
            output,
            smolgen,
        },
        ffn_in,
        ffn_out,
        ln1_gamma,
        ln1_beta,
        ln2_gamma,
        ln2_beta,
    })
}

/// Used for taking one block's seven smolgen tensors: the channel compression,
/// the two dense stages and their layer norms.
///
/// # Arguments
///
/// * `cursor` - manifest cursor positioned at `<prefix>.smolgen.compress`
/// * `prefix` - the owning block's `body.encoder[n]` name prefix
///
/// # Returns
///
/// The typed generator; the cursor is left at `<prefix>.ffn.in`.
///
/// # Errors
///
/// Returns [`Bt4Error`] when any name or element-count check fails.
fn load_smolgen(
    cursor: &mut TensorCursor<'_>,
    prefix: &str,
    widths: Widths,
) -> Result<Smolgen, Bt4Error> {
    let generated = widths.heads * widths.smolgen_per_head;
    let compress = cursor.dense(
        &format!("{prefix}.smolgen.compress"),
        widths.embedding,
        widths.smolgen_channels,
    )?;
    let dense1 = cursor.dense(
        &format!("{prefix}.smolgen.dense1"),
        widths.smolgen_channels * TOKENS,
        widths.smolgen_hidden,
    )?;
    let ln1_gamma = cursor.tensor(
        &format!("{prefix}.smolgen.ln1_gamma"),
        widths.smolgen_hidden,
    )?;
    let ln1_beta = cursor.tensor(&format!("{prefix}.smolgen.ln1_beta"), widths.smolgen_hidden)?;
    let dense2 = cursor.dense(
        &format!("{prefix}.smolgen.dense2"),
        widths.smolgen_hidden,
        generated,
    )?;
    let ln2_gamma = cursor.tensor(&format!("{prefix}.smolgen.ln2_gamma"), generated)?;
    let ln2_beta = cursor.tensor(&format!("{prefix}.smolgen.ln2_beta"), generated)?;
    Ok(Smolgen {
        compress,
        dense1,
        ln1_gamma,
        ln1_beta,
        dense2,
        ln2_gamma,
        ln2_beta,
    })
}

/// Used for taking the policy head's three projections and its promotion
/// weights.
///
/// # Arguments
///
/// * `cursor` - manifest cursor positioned at `policy.embedding`
///
/// # Returns
///
/// The typed policy head; the cursor is left at `value.embedding`.
///
/// # Errors
///
/// Returns [`Bt4Error`] when any name or element-count check fails.
fn load_policy_head(cursor: &mut TensorCursor<'_>, widths: Widths) -> Result<PolicyHead, Bt4Error> {
    Ok(PolicyHead {
        embedding: cursor.dense("policy.embedding", widths.embedding, widths.embedding)?,
        query: cursor.dense("policy.query", widths.embedding, widths.embedding)?,
        key: cursor.dense("policy.key", widths.embedding, widths.embedding)?,
        promotion_weights: cursor.tensor("policy.promotion_weights", 4 * widths.embedding)?,
    })
}

/// Used for taking the value head's embedding and two fully connected layers.
///
/// # Arguments
///
/// * `cursor` - manifest cursor positioned at `value.embedding`
///
/// # Returns
///
/// The typed value head; the cursor is left at the end of the manifest.
///
/// # Errors
///
/// Returns [`Bt4Error`] when any name or element-count check fails.
fn load_value_head(cursor: &mut TensorCursor<'_>, widths: Widths) -> Result<ValueHead, Bt4Error> {
    Ok(ValueHead {
        embedding: cursor.dense("value.embedding", widths.embedding, widths.value)?,
        fc1: cursor.dense("value.fc1", widths.value * TOKENS, widths.value)?,
        fc2: cursor.dense("value.fc2", widths.value, WDL_OUTPUTS)?,
    })
}

/// Used for converting a serialized token-major gate to the activation
/// layout once at load time.
///
/// # Arguments
///
/// * `token_major` - serialized `[token][feature]` values
/// * `features` - feature count
/// * `tokens` - token count
///
/// # Returns
///
/// Transposed `[feature][token]` copy.
///
/// # Errors
///
/// Returns [`Bt4Error`] when `token_major` does not hold exactly
/// `features * tokens` values or the destination allocation fails.
fn token_to_feature_major(
    token_major: &[f32],
    features: usize,
    tokens: usize,
) -> Result<Vec<f32>, Bt4Error> {
    if features.checked_mul(tokens) != Some(token_major.len()) {
        return Err(Bt4Error::new(
            Bt4ErrorKind::UnsupportedShape,
            format!(
                "BT4 gate holds {} values; expected {features} features x {tokens} tokens",
                token_major.len()
            ),
        ));
    }
    let mut feature_major = zeroed(token_major.len(), "transposed BT4 gate")?;
    if tokens == 0 || features == 0 {
        return Ok(feature_major);
    }
    for (feature, column) in feature_major.chunks_exact_mut(tokens).enumerate() {
        let strided = token_major.iter().skip(feature).step_by(features);
        for (slot, &value) in column.iter_mut().zip(strided) {
            *slot = value;
        }
    }
    Ok(feature_major)
}

/// Used for building compressed-policy order by inverting
/// [`compressed_by_internal_map`], the encoding module's geometry table.
///
/// # Returns
///
/// Exactly [`POLICY_SIZE`] internal indices in compressed LC0 policy order.
///
/// # Errors
///
/// Returns [`Bt4Error`] when the reservation fails, the map names a slot
/// outside [`POLICY_SIZE`], or the map leaves any compressed slot unassigned.
pub(super) fn build_policy_gather() -> Result<Vec<usize>, Bt4Error> {
    let mut gather = try_filled_vec(POLICY_SIZE, usize::MAX, || {
        Bt4Error::resource_limit("cannot reserve BT4 policy gather")
    })?;
    for (internal, &compressed) in compressed_by_internal_map().iter().enumerate() {
        if let Ok(compressed) = usize::try_from(compressed) {
            let Some(slot) = gather.get_mut(compressed) else {
                return Err(Bt4Error::new(
                    Bt4ErrorKind::UnsupportedShape,
                    format!("BT4 policy map slot {compressed} is outside {POLICY_SIZE}"),
                ));
            };
            *slot = internal;
        }
    }
    if gather.contains(&usize::MAX) {
        return Err(Bt4Error::new(
            Bt4ErrorKind::UnsupportedShape,
            format!("BT4 policy map leaves a compressed slot unassigned; expected {POLICY_SIZE}"),
        ));
    }
    Ok(gather)
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Used for pinning the token-major to feature-major transpose that every
    /// attention gate load goes through.
    #[test]
    fn token_to_feature_major_transposes_exactly() {
        // Three tokens of two features each, token-major.
        let token_major = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let transposed = token_to_feature_major(&token_major, 2, 3).expect("transpose");
        assert_eq!(transposed, vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]);
    }

    /// Used for pinning that a gate of the wrong length is a typed error, not
    /// an index panic, and that empty dimensions are accepted.
    #[test]
    fn token_to_feature_major_rejects_length_mismatch() {
        let error = token_to_feature_major(&[0.0; 5], 2, 3).expect_err("5 != 2 * 3");
        assert_eq!(error.kind(), Bt4ErrorKind::UnsupportedShape);
        assert!(token_to_feature_major(&[], 0, 0).expect("empty").is_empty());
        assert!(token_to_feature_major(&[], 4, 0)
            .expect("no tokens")
            .is_empty());
        assert!(token_to_feature_major(&[], 0, 4)
            .expect("no features")
            .is_empty());
    }

    /// Used for verifying that dimension products that would overflow are
    /// rejected before allocation or iterator construction, in debug and
    /// release builds alike.
    #[test]
    fn token_to_feature_major_rejects_dimension_overflow() {
        for (features, tokens) in [(usize::MAX, 2), (2, usize::MAX)] {
            let error = token_to_feature_major(&[], features, tokens)
                .expect_err("overflowing dimensions must be rejected");
            assert_eq!(error.kind(), Bt4ErrorKind::UnsupportedShape);
        }
    }

    /// Used for pinning that the policy gather names one distinct, in-range
    /// internal slot for every compressed policy slot.
    #[test]
    fn policy_gather_names_distinct_internal_slots() {
        let gather = build_policy_gather().expect("gather");
        assert_eq!(gather.len(), POLICY_SIZE);
        let internal_size = compressed_by_internal_map().len();
        let mut seen = vec![false; internal_size];
        for &internal in &gather {
            assert!(internal < internal_size, "internal slot {internal}");
            assert!(!std::mem::replace(&mut seen[internal], true));
        }
    }
}
