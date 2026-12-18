//! The `LC0J` v1 container grammar: how a byte slice becomes a validated
//! [`Weights`] tree.
//!
//! Owns the four-byte signature and version, every size limit the grammar
//! enforces (channel, block, dense-width and squeeze/excitation widths, and the
//! global parameter ceiling derived from [`MAX_MODEL_BYTES`]), and the
//! bounds-checked little-endian reader that all tensor decoding goes through.
//! [`parse_weights`] reads the header dimensions, then the input convolution,
//! each residual block with its optional squeeze/excitation unit, both policy
//! convolutions, the value convolution and dense layers, and finally the policy
//! map, checking every declared shape against the residual architecture as it
//! goes.
//!
//! Invariants: a declared length is compared with its expected value and its
//! limit before the tensor behind it is allocated; every tensor allocation is
//! fallible; every scalar is finite; and a parse succeeds only if the last byte
//! is consumed exactly. A rejected file yields no partial [`Weights`].
//!
//! Failures are [`CnnError`]s of three kinds: [`CnnErrorKind::UnsupportedFormat`]
//! for a wrong signature or version or an architecture outside the v1 contract
//! (input width, policy-map length, WDL width, kernel size),
//! [`CnnErrorKind::InvalidFormat`] for truncation, non-finite values, shape
//! mismatches and trailing bytes, and [`CnnErrorKind::ResourceLimit`] for a
//! limit violation or a refused reservation.
//! [`CnnModel::from_bytes`](super::CnnModel::from_bytes) is the only caller and
//! applies the whole-buffer size cap before this module reads a byte.

// Production code in this file has no panicking unwrap, expect or unchecked
// index or slice; tests keep theirs.
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)
)]

use super::layers::{ConvLayer, DenseLayer, ResidualBlock, SeUnit, Weights};
use super::{
    CnnError, CnnErrorKind, CnnInfo, BOARD_SQUARES, INPUT_CHANNELS, MAX_MODEL_BYTES,
    RAW_POLICY_SIZE, WDL_OUTPUTS,
};

/// Used for identifying the four-byte signature of the compact
/// residual-network format.
///
/// The parser rejects any input whose first four bytes differ from `LC0J`.
pub(super) const MAGIC: &[u8; 4] = b"LC0J";

/// Used for pinning the only `LC0J` container version implemented by this
/// module.
///
/// Files declaring any other version are rejected as unsupported.
pub(super) const VERSION: i32 = 1;

/// Used for bounding the accepted input, trunk, policy, or value channel
/// count.
///
/// Any declared channel dimension above this limit is rejected as a resource
/// violation before allocation.
const MAX_CHANNELS: usize = 2_048;

/// Used for bounding the accepted number of residual blocks.
///
/// Any declared block count above this limit is rejected as a resource
/// violation before allocation.
const MAX_BLOCKS: usize = 256;

/// Used for bounding the accepted logical width of a dense layer.
///
/// Any declared dense dimension above this limit is rejected as a resource
/// violation before allocation.
const MAX_DENSE_DIM: usize = 65_536;

/// Used for bounding the accepted squeeze/excitation hidden width.
///
/// Any declared SE hidden dimension above this limit is rejected as a
/// resource violation before allocation.
const MAX_SE_HIDDEN: usize = 16_384;

/// Used for capping the global parameter count, derived from the file-size
/// limit.
///
/// A valid file cannot contain more finite `f32` parameters than
/// [`MAX_MODEL_BYTES`] divided by four bytes per float.
const MAX_TENSOR_FLOATS: usize = MAX_MODEL_BYTES / std::mem::size_of::<f32>();

/// Used for carrying the dimensions declared by the `LC0J` header to the
/// tensor readers that check every layer against them.
///
/// Built only by [`read_header`], which has already compared the input width,
/// policy-map length and WDL width with the supported architecture.
struct Header {
    /// Used for the input plane count the input convolution must consume.
    input_channels: usize,
    /// Used for the residual trunk width every block and head must match.
    trunk_channels: usize,
    /// Used for the number of residual blocks, which may be zero.
    residual_blocks: usize,
    /// Used for the output planes the policy convolution must produce.
    policy_channels: usize,
    /// Used for the channels the value convolution must produce.
    value_channels: usize,
    /// Used for the hidden width of the first value dense layer.
    value_hidden: usize,
    /// Used for the entry count the policy-map payload must repeat.
    policy_map_length: usize,
}

/// Used for carrying the input convolution and residual blocks read from the
/// trunk section, with the totals the heads and the final info need.
struct Trunk {
    /// Used for the convolution from input planes to trunk channels.
    input: ConvLayer,
    /// Used for the residual blocks in file order.
    blocks: Vec<ResidualBlock>,
    /// Used for the widest squeeze/excitation hidden layer, zero when no
    /// block carries one.
    max_se_hidden: usize,
    /// Used for the parameter count of the input convolution and all blocks.
    parameter_count: usize,
}

/// Used for carrying the five layers of the policy and value heads.
struct Heads {
    /// Used for the policy convolution that follows the trunk.
    policy_stem: ConvLayer,
    /// Used for the policy convolution that produces the policy planes.
    policy_output: ConvLayer,
    /// Used for the value convolution that follows the trunk.
    value_conv: ConvLayer,
    /// Used for the first dense layer of the value head.
    value_first: DenseLayer,
    /// Used for the dense layer that produces the WDL outputs.
    value_output: DenseLayer,
}

/// Used for parsing the complete `LC0J` tensor grammar and enforcing
/// cross-head shapes.
///
/// Reads the header, the trunk, the policy and value heads, and finally the
/// bounds-checked policy map, in that order. Parameter counts accumulate under
/// the global limit, and any trailing bytes fail the parse.
///
/// # Arguments
///
/// * `bytes` - complete little-endian `LC0J` v1 container
///
/// # Returns
///
/// Fully validated [`Weights`] ready for inference.
///
/// # Errors
///
/// Returns [`CnnError`] for a wrong magic or version, invalid or oversized
/// dimensions, tensors that mismatch the declared architecture, out-of-range
/// policy-map entries, trailing bytes, or a parameter-count limit violation.
pub(super) fn parse_weights(bytes: &[u8]) -> Result<Weights, CnnError> {
    let mut reader = LeReader::new(bytes);
    let header = read_header(&mut reader)?;
    let trunk = read_trunk(&mut reader, &header)?;
    let heads = read_heads(&mut reader, &header)?;
    let parameter_count = heads.add_parameters(trunk.parameter_count)?;
    let policy_map = read_policy_map(&mut reader, &header)?;
    if !reader.is_at_end() {
        return Err(shape_error(format!(
            "unexpected {} trailing bytes in LC0J model",
            reader.remaining()
        )));
    }
    let info = CnnInfo {
        input_channels: header.input_channels,
        trunk_channels: header.trunk_channels,
        residual_blocks: header.residual_blocks,
        policy_channels: header.policy_channels,
        value_channels: header.value_channels,
        policy_size: header.policy_map_length,
        parameter_count,
    };
    Ok(Weights {
        info,
        input: trunk.input,
        blocks: trunk.blocks,
        policy_stem: heads.policy_stem,
        policy_output: heads.policy_output,
        value_conv: heads.value_conv,
        value_first: heads.value_first,
        value_output: heads.value_output,
        policy_map,
        max_se_hidden: trunk.max_se_hidden,
    })
}

/// Used for reading the signature, version and header dimensions, and
/// rejecting any that fall outside the supported v1 architecture.
///
/// # Arguments
///
/// * `reader` - reader positioned at the first byte of the container
///
/// # Returns
///
/// The declared dimensions, with the input width, policy-map length and WDL
/// width already checked against the fixed encoder contract.
///
/// # Errors
///
/// Returns [`CnnErrorKind::UnsupportedFormat`] for a wrong magic, version,
/// input width, policy-map length or WDL width, a shape error for a negative
/// or truncated field, and a resource-limit error for an oversized dimension.
fn read_header(reader: &mut LeReader<'_>) -> Result<Header, CnnError> {
    let magic = reader.read_array::<4>("magic")?;
    if &magic != MAGIC {
        return Err(CnnError::new(
            CnnErrorKind::UnsupportedFormat,
            "file is not an LC0J model",
        ));
    }
    let version = reader.read_i32("version")?;
    if version != VERSION {
        return Err(CnnError::new(
            CnnErrorKind::UnsupportedFormat,
            format!("unsupported LC0J version {version}"),
        ));
    }
    let input_channels = reader.read_dimension("input channels", MAX_CHANNELS, false)?;
    if input_channels != INPUT_CHANNELS {
        return Err(CnnError::new(
            CnnErrorKind::UnsupportedFormat,
            format!(
                "LC0J input has {input_channels} channels; classical encoder requires {INPUT_CHANNELS}"
            ),
        ));
    }
    let trunk_channels = reader.read_dimension("trunk channels", MAX_CHANNELS, false)?;
    let residual_blocks = reader.read_dimension("residual blocks", MAX_BLOCKS, true)?;
    let policy_channels = reader.read_dimension("policy channels", MAX_CHANNELS, false)?;
    let value_channels = reader.read_dimension("value channels", MAX_CHANNELS, false)?;
    let value_hidden = reader.read_dimension("value hidden", MAX_DENSE_DIM, false)?;
    let policy_map_length = reader.read_dimension("policy map length", RAW_POLICY_SIZE, false)?;
    if policy_map_length != RAW_POLICY_SIZE {
        return Err(CnnError::new(
            CnnErrorKind::UnsupportedFormat,
            format!("LC0J policy map has {policy_map_length} entries; expected {RAW_POLICY_SIZE}"),
        ));
    }
    let wdl_outputs = reader.read_dimension("WDL outputs", WDL_OUTPUTS, false)?;
    if wdl_outputs != WDL_OUTPUTS {
        return Err(CnnError::new(
            CnnErrorKind::UnsupportedFormat,
            format!("LC0J value head has {wdl_outputs} outputs; expected {WDL_OUTPUTS}"),
        ));
    }
    Ok(Header {
        input_channels,
        trunk_channels,
        residual_blocks,
        policy_channels,
        value_channels,
        value_hidden,
        policy_map_length,
    })
}

/// Used for reading the input convolution and every residual block, and
/// totalling their parameters under the global limit.
///
/// # Arguments
///
/// * `reader` - reader positioned after the header
/// * `header` - declared dimensions every layer is checked against
///
/// # Returns
///
/// The input convolution, the blocks in file order, the widest SE hidden
/// layer and the parameter count so far.
///
/// # Errors
///
/// Returns [`CnnError`] for a malformed or mismatched tensor, a failed block
/// reservation, or a parameter-count limit violation.
fn read_trunk(reader: &mut LeReader<'_>, header: &Header) -> Result<Trunk, CnnError> {
    let trunk_channels = header.trunk_channels;
    let input = reader.read_conv("input convolution")?;
    require_conv_shape(
        &input,
        header.input_channels,
        trunk_channels,
        "input convolution",
    )?;
    let mut parameter_count = conv_parameter_count(&input)?;
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(header.residual_blocks)
        .map_err(|_| {
            CnnError::resource_limit(format!(
                "could not reserve {} residual blocks",
                header.residual_blocks
            ))
        })?;
    let mut max_se_hidden = 0_usize;
    for block_index in 0..header.residual_blocks {
        let block = reader.read_residual_block(trunk_channels, block_index)?;
        parameter_count =
            checked_parameter_add(parameter_count, conv_parameter_count(&block.first)?)?;
        parameter_count =
            checked_parameter_add(parameter_count, conv_parameter_count(&block.second)?)?;
        if let Some(unit) = &block.se {
            max_se_hidden = max_se_hidden.max(unit.first.output_dimension);
            parameter_count = checked_parameter_add(parameter_count, se_parameter_count(unit)?)?;
        }
        blocks.push(block);
    }
    Ok(Trunk {
        input,
        blocks,
        max_se_hidden,
        parameter_count,
    })
}

/// Used for reading the policy and value head layers and checking them
/// against the trunk width and the declared head dimensions.
///
/// # Arguments
///
/// * `reader` - reader positioned after the last residual block
/// * `header` - declared dimensions every layer is checked against
///
/// # Returns
///
/// The policy stem, policy output, value convolution and both value dense
/// layers.
///
/// # Errors
///
/// Returns [`CnnError`] for a malformed tensor or a layer whose shape
/// disagrees with the header or with the layer before it.
fn read_heads(reader: &mut LeReader<'_>, header: &Header) -> Result<Heads, CnnError> {
    let trunk_channels = header.trunk_channels;
    let policy_stem = reader.read_conv("policy stem")?;
    if policy_stem.input_channels != trunk_channels {
        return Err(shape_error(format!(
            "policy stem input is {}, expected {trunk_channels}",
            policy_stem.input_channels
        )));
    }
    let policy_output = reader.read_conv("policy output")?;
    require_conv_shape(
        &policy_output,
        policy_stem.output_channels,
        header.policy_channels,
        "policy output",
    )?;
    let value_conv = reader.read_conv("value convolution")?;
    require_conv_shape(
        &value_conv,
        trunk_channels,
        header.value_channels,
        "value convolution",
    )?;
    let value_first = reader.read_dense("first value dense")?;
    require_dense_shape(
        &value_first,
        checked_product(header.value_channels, BOARD_SQUARES, "value flatten size")?,
        header.value_hidden,
        "first value dense",
    )?;
    let value_output = reader.read_dense("WDL dense")?;
    require_dense_shape(&value_output, header.value_hidden, WDL_OUTPUTS, "WDL dense")?;
    Ok(Heads {
        policy_stem,
        policy_output,
        value_conv,
        value_first,
        value_output,
    })
}

impl Heads {
    /// Used for adding the five head layers' parameters to the trunk total
    /// under the global limit.
    ///
    /// # Arguments
    ///
    /// * `trunk_total` - parameters already counted for the trunk
    ///
    /// # Returns
    ///
    /// The model's total parameter count.
    ///
    /// # Errors
    ///
    /// Returns a resource-limit error when a layer's own count or the running
    /// total overflows or exceeds [`MAX_TENSOR_FLOATS`].
    fn add_parameters(&self, trunk_total: usize) -> Result<usize, CnnError> {
        let mut total = trunk_total;
        for count in [
            conv_parameter_count(&self.policy_stem)?,
            conv_parameter_count(&self.policy_output)?,
            conv_parameter_count(&self.value_conv)?,
            dense_parameter_count(&self.value_first)?,
            dense_parameter_count(&self.value_output)?,
        ] {
            total = checked_parameter_add(total, count)?;
        }
        Ok(total)
    }
}

/// Used for reading the trailing policy map and checking every entry against
/// the policy plane count.
///
/// # Arguments
///
/// * `reader` - reader positioned after the value head
/// * `header` - declared policy channels and map length
///
/// # Returns
///
/// One `i32` per map entry: `-1` for an unmapped move or a policy-plane
/// index.
///
/// # Errors
///
/// Returns [`CnnError`] when the repeated entry count disagrees with the
/// header, an entry is below `-1` or beyond the planes, the reservation
/// fails, or the payload is truncated.
fn read_policy_map(reader: &mut LeReader<'_>, header: &Header) -> Result<Vec<i32>, CnnError> {
    let map_entries = reader.read_dimension("policy map entries", RAW_POLICY_SIZE, false)?;
    if map_entries != header.policy_map_length {
        return Err(shape_error(format!(
            "policy map payload has {map_entries} entries; header declares {}",
            header.policy_map_length
        )));
    }
    let policy_plane_size =
        checked_product(header.policy_channels, BOARD_SQUARES, "policy plane size")?;
    let policy_plane_size_i32 = i32::try_from(policy_plane_size).map_err(|_| {
        CnnError::resource_limit("policy plane size does not fit the LC0J index format")
    })?;
    let mut policy_map = Vec::new();
    policy_map.try_reserve_exact(map_entries).map_err(|_| {
        CnnError::resource_limit(format!(
            "could not reserve {map_entries} policy-map entries"
        ))
    })?;
    for index in 0..map_entries {
        let mapped = reader.read_i32("policy map value")?;
        if mapped < -1 || mapped >= policy_plane_size_i32 {
            return Err(shape_error(format!(
                "policy map entry {index} is {mapped}; expected -1 or 0..{}",
                policy_plane_size - 1
            )));
        }
        policy_map.push(mapped);
    }
    Ok(policy_map)
}

/// Used for checking a parsed convolution against its required channel
/// dimensions.
///
/// # Arguments
///
/// * `layer` - parsed convolution to check
/// * `expected_input` - required input channel count
/// * `expected_output` - required output channel count
/// * `label` - human-readable layer name for diagnostics
///
/// # Errors
///
/// Returns a shape error when either channel count differs from its
/// expectation.
fn require_conv_shape(
    layer: &ConvLayer,
    expected_input: usize,
    expected_output: usize,
    label: &str,
) -> Result<(), CnnError> {
    if layer.input_channels != expected_input || layer.output_channels != expected_output {
        return Err(shape_error(format!(
            "{label} shape is {}x{}, expected {expected_output}x{expected_input}",
            layer.output_channels, layer.input_channels
        )));
    }
    Ok(())
}

/// Used for checking a parsed dense layer against its required logical
/// dimensions.
///
/// # Arguments
///
/// * `layer` - parsed dense layer to check
/// * `expected_input` - required input dimension
/// * `expected_output` - required output dimension
/// * `label` - human-readable layer name for diagnostics
///
/// # Errors
///
/// Returns a shape error when either dimension differs from its expectation.
fn require_dense_shape(
    layer: &DenseLayer,
    expected_input: usize,
    expected_output: usize,
    label: &str,
) -> Result<(), CnnError> {
    if layer.input_dimension != expected_input || layer.output_dimension != expected_output {
        return Err(shape_error(format!(
            "{label} shape is {}x{}, expected {expected_output}x{expected_input}",
            layer.output_dimension, layer.input_dimension
        )));
    }
    Ok(())
}

/// Used for computing the checked weight-plus-bias count of a convolution.
///
/// # Arguments
///
/// * `layer` - convolution whose parameters are counted
///
/// # Returns
///
/// The combined weight and bias count.
///
/// # Errors
///
/// Returns a resource-limit error when the sum overflows or exceeds
/// [`MAX_TENSOR_FLOATS`].
fn conv_parameter_count(layer: &ConvLayer) -> Result<usize, CnnError> {
    checked_parameter_add(layer.weights.len(), layer.bias.len())
}

/// Used for computing the checked weight-plus-bias count of a dense layer.
///
/// # Arguments
///
/// * `layer` - dense layer whose parameters are counted
///
/// # Returns
///
/// The combined weight and bias count.
///
/// # Errors
///
/// Returns a resource-limit error when the sum overflows or exceeds
/// [`MAX_TENSOR_FLOATS`].
fn dense_parameter_count(layer: &DenseLayer) -> Result<usize, CnnError> {
    checked_parameter_add(layer.weights.len(), layer.bias.len())
}

/// Used for computing the checked total parameter count of a
/// squeeze/excitation unit.
///
/// # Arguments
///
/// * `unit` - squeeze/excitation unit whose parameters are counted
///
/// # Returns
///
/// The combined count of both projections' weights and biases.
///
/// # Errors
///
/// Returns a resource-limit error when any partial sum overflows or exceeds
/// [`MAX_TENSOR_FLOATS`].
fn se_parameter_count(unit: &SeUnit) -> Result<usize, CnnError> {
    let mut count = dense_parameter_count(&unit.first)?;
    count = checked_parameter_add(count, unit.second.weights.len())?;
    checked_parameter_add(count, unit.second.bias.len())
}

/// Used for adding parameter counts while enforcing the global model limit.
///
/// # Arguments
///
/// * `left` - first parameter count
/// * `right` - second parameter count
///
/// # Returns
///
/// The checked sum of both counts.
///
/// # Errors
///
/// Returns a resource-limit error when the addition overflows or the sum
/// exceeds [`MAX_TENSOR_FLOATS`].
fn checked_parameter_add(left: usize, right: usize) -> Result<usize, CnnError> {
    let sum = left
        .checked_add(right)
        .ok_or_else(|| CnnError::resource_limit("LC0J parameter count overflow"))?;
    if sum > MAX_TENSOR_FLOATS {
        return Err(CnnError::resource_limit(format!(
            "LC0J parameter count {sum} exceeds limit {MAX_TENSOR_FLOATS}"
        )));
    }
    Ok(sum)
}

/// Used for multiplying tensor dimensions with overflow and resource-limit
/// checks.
///
/// # Arguments
///
/// * `left` - first dimension
/// * `right` - second dimension
/// * `label` - human-readable quantity name for diagnostics
///
/// # Returns
///
/// The checked product of both dimensions.
///
/// # Errors
///
/// Returns a resource-limit error when the multiplication overflows or the
/// product exceeds [`MAX_TENSOR_FLOATS`].
fn checked_product(left: usize, right: usize, label: &str) -> Result<usize, CnnError> {
    let product = left
        .checked_mul(right)
        .ok_or_else(|| CnnError::resource_limit(format!("{label} overflows address space")))?;
    if product > MAX_TENSOR_FLOATS {
        return Err(CnnError::resource_limit(format!(
            "{label} is {product}; limit is {MAX_TENSOR_FLOATS}"
        )));
    }
    Ok(product)
}

/// Used for constructing a consistent malformed-shape error.
///
/// # Arguments
///
/// * `message` - static diagnostic or owned generated context; never borrows input
///
/// # Returns
///
/// A [`CnnErrorKind::InvalidFormat`] error carrying the message.
fn shape_error(message: impl Into<std::borrow::Cow<'static, str>>) -> CnnError {
    CnnError::invalid_format(message)
}

/// Bounds-checked little-endian reader for an in-memory `LC0J` container.
///
/// All tensor readers validate declared lengths before allocation and reject
/// non-finite parameters. A successful top-level parse also checks exact EOF.
struct LeReader<'a> {
    /// Used for holding the complete model bytes.
    bytes: &'a [u8],
    /// Used for tracking the offset of the next unread byte.
    offset: usize,
}

impl<'a> LeReader<'a> {
    /// Used for creating a reader positioned at the model header.
    ///
    /// # Arguments
    ///
    /// * `bytes` - complete model bytes to read from offset zero
    ///
    /// # Returns
    ///
    /// A reader with its offset at the start of the buffer.
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    /// Used for retrieving the number of unread model bytes.
    ///
    /// # Returns
    ///
    /// The count of bytes between the current offset and the buffer end.
    fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }

    /// Used for checking whether every model byte was consumed exactly.
    ///
    /// # Returns
    ///
    /// `true` when the offset equals the buffer length.
    fn is_at_end(&self) -> bool {
        self.offset == self.bytes.len()
    }

    /// Used for reading one fixed-size field without advancing on truncation.
    ///
    /// # Arguments
    ///
    /// * `label` - human-readable field name for diagnostics
    ///
    /// # Returns
    ///
    /// The next `N` bytes as a fixed array.
    ///
    /// # Errors
    ///
    /// Returns a shape error when the offset arithmetic overflows or fewer
    /// than `N` bytes remain.
    fn read_array<const N: usize>(&mut self, label: &str) -> Result<[u8; N], CnnError> {
        let end = self
            .offset
            .checked_add(N)
            .ok_or_else(|| shape_error(format!("offset overflow while reading LC0J {label}")))?;
        let source = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| shape_error(format!("truncated LC0J while reading {label}")))?;
        let mut value = [0_u8; N];
        value.copy_from_slice(source);
        self.offset = end;
        Ok(value)
    }

    /// Used for reading one unsigned byte field.
    ///
    /// # Arguments
    ///
    /// * `label` - human-readable field name for diagnostics
    ///
    /// # Returns
    ///
    /// The next byte.
    ///
    /// # Errors
    ///
    /// Returns a shape error when the buffer is exhausted.
    fn read_u8(&mut self, label: &str) -> Result<u8, CnnError> {
        Ok(self.read_array::<1>(label)?[0])
    }

    /// Used for reading one little-endian signed 32-bit field.
    ///
    /// # Arguments
    ///
    /// * `label` - human-readable field name for diagnostics
    ///
    /// # Returns
    ///
    /// The decoded `i32` value.
    ///
    /// # Errors
    ///
    /// Returns a shape error when fewer than four bytes remain.
    fn read_i32(&mut self, label: &str) -> Result<i32, CnnError> {
        Ok(i32::from_le_bytes(self.read_array::<4>(label)?))
    }

    /// Used for reading one little-endian finite IEEE-754 scalar.
    ///
    /// # Arguments
    ///
    /// * `label` - human-readable field name for diagnostics
    ///
    /// # Returns
    ///
    /// The decoded finite `f32` value.
    ///
    /// # Errors
    ///
    /// Returns a shape error when fewer than four bytes remain or the value
    /// is NaN or infinite.
    fn read_f32(&mut self, label: &str) -> Result<f32, CnnError> {
        let value = f32::from_le_bytes(self.read_array::<4>(label)?);
        if !value.is_finite() {
            return Err(shape_error(format!("non-finite LC0J value in {label}")));
        }
        Ok(value)
    }

    /// Used for reading a nonnegative bounded dimension, optionally
    /// permitting zero.
    ///
    /// # Arguments
    ///
    /// * `label` - human-readable field name for diagnostics
    /// * `maximum` - largest accepted dimension value
    /// * `allow_zero` - whether zero is a valid dimension
    ///
    /// # Returns
    ///
    /// The validated dimension as `usize`.
    ///
    /// # Errors
    ///
    /// Returns a shape error for negative or disallowed-zero values and a
    /// resource-limit error for values above `maximum`.
    fn read_dimension(
        &mut self,
        label: &str,
        maximum: usize,
        allow_zero: bool,
    ) -> Result<usize, CnnError> {
        let raw = self.read_i32(label)?;
        if raw < 0 || (!allow_zero && raw == 0) {
            return Err(shape_error(format!("invalid {label}: {raw}")));
        }
        let value =
            usize::try_from(raw).map_err(|_| shape_error(format!("invalid {label}: {raw}")))?;
        if value > maximum {
            return Err(CnnError::resource_limit(format!(
                "LC0J {label} is {value}; limit is {maximum}"
            )));
        }
        Ok(value)
    }

    /// Used for reading an exactly sized length-prefixed finite-`f32` tensor.
    ///
    /// The declared length must equal the expected count, the remaining bytes
    /// must cover the payload, and every scalar must be finite.
    ///
    /// # Arguments
    ///
    /// * `expected` - exact number of floats the tensor must contain
    /// * `label` - human-readable tensor name for diagnostics
    ///
    /// # Returns
    ///
    /// The decoded tensor values.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a length mismatch, truncation, or a
    /// non-finite scalar, and a resource-limit error for byte-size overflow
    /// or a failed reservation.
    fn read_float_vector(&mut self, expected: usize, label: &str) -> Result<Vec<f32>, CnnError> {
        let declared = self.read_dimension(&format!("{label} length"), MAX_TENSOR_FLOATS, true)?;
        if declared != expected {
            return Err(shape_error(format!(
                "{label} contains {declared} floats; expected {expected}"
            )));
        }
        let byte_count = expected
            .checked_mul(4)
            .ok_or_else(|| CnnError::resource_limit(format!("{label} byte size overflow")))?;
        if byte_count > self.remaining() {
            return Err(shape_error(format!(
                "truncated LC0J while reading {label}: need {byte_count} bytes, have {}",
                self.remaining()
            )));
        }
        let mut values = Vec::new();
        values.try_reserve_exact(expected).map_err(|_| {
            CnnError::resource_limit(format!("could not reserve {expected} floats for {label}"))
        })?;
        for _ in 0..expected {
            values.push(self.read_f32(label)?);
        }
        Ok(values)
    }

    /// Used for reading one 1x1 or 3x3 convolution.
    ///
    /// Reads the output channels, input channels, and kernel width, then the
    /// weight and bias tensors sized from those dimensions.
    ///
    /// # Arguments
    ///
    /// * `label` - human-readable layer name for diagnostics
    ///
    /// # Returns
    ///
    /// A validated [`ConvLayer`].
    ///
    /// # Errors
    ///
    /// Returns [`CnnError`] for invalid dimensions, an unsupported kernel
    /// width, size overflow, or a malformed weight or bias tensor.
    fn read_conv(&mut self, label: &str) -> Result<ConvLayer, CnnError> {
        let output_channels =
            self.read_dimension(&format!("{label} output channels"), MAX_CHANNELS, false)?;
        let input_channels =
            self.read_dimension(&format!("{label} input channels"), MAX_CHANNELS, false)?;
        let kernel = self.read_dimension(&format!("{label} kernel"), 3, false)?;
        if kernel != 1 && kernel != 3 {
            return Err(CnnError::new(
                CnnErrorKind::UnsupportedFormat,
                format!("{label} uses unsupported {kernel}x{kernel} kernel"),
            ));
        }
        let kernel_area = checked_product(kernel, kernel, &format!("{label} kernel area"))?;
        let weights_count = checked_product(
            checked_product(
                output_channels,
                input_channels,
                &format!("{label} channels"),
            )?,
            kernel_area,
            &format!("{label} weights"),
        )?;
        let weights = self.read_float_vector(weights_count, &format!("{label} weights"))?;
        let bias = self.read_float_vector(output_channels, &format!("{label} bias"))?;
        Ok(ConvLayer {
            input_channels,
            output_channels,
            kernel,
            weights,
            bias,
        })
    }

    /// Used for reading one row-major dense matrix and bias vector.
    ///
    /// Reads the output and input dimensions followed by the weight and bias
    /// tensors sized from them.
    ///
    /// # Arguments
    ///
    /// * `label` - human-readable layer name for diagnostics
    ///
    /// # Returns
    ///
    /// A validated [`DenseLayer`].
    ///
    /// # Errors
    ///
    /// Returns [`CnnError`] for invalid dimensions, size overflow, or a
    /// malformed weight or bias tensor.
    fn read_dense(&mut self, label: &str) -> Result<DenseLayer, CnnError> {
        let output_dimension =
            self.read_dimension(&format!("{label} output dimension"), MAX_DENSE_DIM, false)?;
        let input_dimension =
            self.read_dimension(&format!("{label} input dimension"), MAX_DENSE_DIM, false)?;
        let weights_count = checked_product(
            output_dimension,
            input_dimension,
            &format!("{label} weights"),
        )?;
        let weights = self.read_float_vector(weights_count, &format!("{label} weights"))?;
        let bias = self.read_float_vector(output_dimension, &format!("{label} bias"))?;
        Ok(DenseLayer {
            input_dimension,
            output_dimension,
            weights,
            bias,
        })
    }

    /// Used for reading one residual block: two 3x3 or 1x1 convolutions over
    /// the trunk width and the optional squeeze/excitation unit.
    ///
    /// # Arguments
    ///
    /// * `trunk_channels` - trunk width both convolutions must keep
    /// * `block_index` - zero-based block position for diagnostics
    ///
    /// # Returns
    ///
    /// The validated [`ResidualBlock`].
    ///
    /// # Errors
    ///
    /// Returns [`CnnError`] for a malformed convolution or SE unit, or a
    /// convolution whose channels differ from the trunk width.
    fn read_residual_block(
        &mut self,
        trunk_channels: usize,
        block_index: usize,
    ) -> Result<ResidualBlock, CnnError> {
        let first = self.read_conv(&format!("residual block {block_index} first convolution"))?;
        require_conv_shape(
            &first,
            trunk_channels,
            trunk_channels,
            "residual first convolution",
        )?;
        let second = self.read_conv(&format!("residual block {block_index} second convolution"))?;
        require_conv_shape(
            &second,
            trunk_channels,
            trunk_channels,
            "residual second convolution",
        )?;
        let se = self.read_se(trunk_channels, block_index)?;
        Ok(ResidualBlock { first, second, se })
    }

    /// Used for reading an optional squeeze/excitation unit for one residual
    /// block.
    ///
    /// A presence byte of zero yields `None`; one introduces the hidden and
    /// channel dimensions followed by both projections' weight and bias
    /// tensors. The declared channel count must match the trunk width.
    ///
    /// # Arguments
    ///
    /// * `channels` - trunk channel count the unit must match
    /// * `block` - residual block index for diagnostics
    ///
    /// # Returns
    ///
    /// The parsed unit, or `None` when the block carries no SE branch.
    ///
    /// # Errors
    ///
    /// Returns [`CnnError`] for an invalid presence byte, invalid dimensions,
    /// a channel mismatch, size overflow, or a malformed tensor.
    fn read_se(&mut self, channels: usize, block: usize) -> Result<Option<SeUnit>, CnnError> {
        let present = self.read_u8(&format!("residual block {block} SE presence"))?;
        if present == 0 {
            return Ok(None);
        }
        if present != 1 {
            return Err(shape_error(format!(
                "residual block {block} has invalid SE presence byte {present}"
            )));
        }
        let hidden = self.read_dimension(
            &format!("residual block {block} SE hidden"),
            MAX_SE_HIDDEN,
            false,
        )?;
        let declared_channels = self.read_dimension(
            &format!("residual block {block} SE channels"),
            MAX_CHANNELS,
            false,
        )?;
        if declared_channels != channels {
            return Err(shape_error(format!(
                "residual block {block} SE has {declared_channels} channels; expected {channels}"
            )));
        }
        let first_count = checked_product(hidden, channels, "SE first weights")?;
        let second_outputs = checked_product(channels, 2, "SE gate count")?;
        let second_count = checked_product(second_outputs, hidden, "SE second weights")?;
        let first_weights = self.read_float_vector(
            first_count,
            &format!("residual block {block} SE first weights"),
        )?;
        let first_bias =
            self.read_float_vector(hidden, &format!("residual block {block} SE first bias"))?;
        let second_weights = self.read_float_vector(
            second_count,
            &format!("residual block {block} SE second weights"),
        )?;
        let second_bias = self.read_float_vector(
            second_outputs,
            &format!("residual block {block} SE second bias"),
        )?;
        Ok(Some(SeUnit {
            first: DenseLayer {
                input_dimension: channels,
                output_dimension: hidden,
                weights: first_weights,
                bias: first_bias,
            },
            second: DenseLayer {
                input_dimension: hidden,
                output_dimension: second_outputs,
                weights: second_weights,
                bias: second_bias,
            },
        }))
    }
}
