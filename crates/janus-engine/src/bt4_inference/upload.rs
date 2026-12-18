//! Protocol 2 upload of the typed BT4 execution weights.
//!
//! The Rust loader owns container parsing, finite checks and layout
//! conversion. The helper only reads this fixed layout for its forward graph.
//! Every tensor carries an exact little-endian u32 float count followed by
//! little-endian f32 bits. The upload ends before the first JGPU frame.

use super::weights::{Dense, Weights};
use std::io::{self, Write};

/// Streams one startup upload with bounded scratch space and no copy of the model.
///
/// The header gives the two scalars used by the Rust forward pass. Gates are
/// already feature-major. Layers follow the order in the native forward graph.
/// Returns an I/O error on an interrupted pipe or an unrepresentable count.
pub(super) fn write_weights(output: &mut impl Write, weights: &Weights) -> io::Result<()> {
    output.write_all(b"BT4W")?;
    output.write_all(&weights.layer_norm_epsilon.to_le_bytes())?;
    output.write_all(&weights.residual_alpha.to_le_bytes())?;

    let mut sink = TensorWriter {
        output,
        bytes: [0; 16 * 1024],
    };
    let input = &weights.input;
    sink.dense(&input.preproc)?;
    sink.dense(&input.embedding)?;
    sink.norm(&input.embedding_ln_gamma, &input.embedding_ln_beta)?;
    sink.tensor(&input.mult_gate)?;
    sink.tensor(&input.add_gate)?;
    sink.dense(&input.ffn_in)?;
    sink.dense(&input.ffn_out)?;
    sink.norm(&input.ffn_ln_gamma, &input.ffn_ln_beta)?;

    for block in &weights.encoders {
        let attention = &block.attention;
        sink.dense(&attention.query)?;
        sink.dense(&attention.key)?;
        sink.dense(&attention.value)?;
        sink.dense(&attention.output)?;
        let smolgen = &attention.smolgen;
        sink.dense(&smolgen.compress)?;
        sink.dense(&smolgen.dense1)?;
        sink.norm(&smolgen.ln1_gamma, &smolgen.ln1_beta)?;
        sink.dense(&smolgen.dense2)?;
        sink.norm(&smolgen.ln2_gamma, &smolgen.ln2_beta)?;
        sink.dense(&block.ffn_in)?;
        sink.dense(&block.ffn_out)?;
        sink.norm(&block.ln1_gamma, &block.ln1_beta)?;
        sink.norm(&block.ln2_gamma, &block.ln2_beta)?;
    }
    sink.tensor(&weights.smolgen_projection)?;
    for dense in [
        &weights.policy.embedding,
        &weights.policy.query,
        &weights.policy.key,
    ] {
        sink.dense(dense)?;
    }
    sink.tensor(&weights.policy.promotion_weights)?;
    for dense in [
        &weights.value.embedding,
        &weights.value.fc1,
        &weights.value.fc2,
    ] {
        sink.dense(dense)?;
    }
    output.write_all(b"WEND")
}

/// Reuses one chunk buffer for every tensor sent to the helper.
struct TensorWriter<'a, W> {
    /// The startup pipe, with no other writer until the upload completes.
    output: &'a mut W,
    /// Scratch bytes for little-endian encoding, independent of model size.
    bytes: [u8; 16 * 1024],
}

impl<W: Write> TensorWriter<'_, W> {
    /// Sends a dense layer's row-major weights followed by its bias.
    fn dense(&mut self, dense: &Dense) -> io::Result<()> {
        self.tensor(&dense.weights)?;
        self.tensor(&dense.bias)
    }

    /// Sends a normalization scale followed by its bias.
    fn norm(&mut self, gamma: &[f32], beta: &[f32]) -> io::Result<()> {
        self.tensor(gamma)?;
        self.tensor(beta)
    }

    /// Sends a count and bounded chunks without reading any weight file.
    fn tensor(&mut self, values: &[f32]) -> io::Result<()> {
        let count = u32::try_from(values.len()).map_err(io::Error::other)?;
        self.output.write_all(&count.to_le_bytes())?;
        for values in values.chunks(self.bytes.len() / 4) {
            let bytes = &mut self.bytes[..values.len() * 4];
            for (slot, value) in bytes.chunks_exact_mut(4).zip(values) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
            self.output.write_all(bytes)?;
        }
        Ok(())
    }
}
