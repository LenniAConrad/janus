//! Bounds-checked readers of the Stockfish NNUE byte stream: the cursor that
//! parses the header and tensors, the LEB128 reader and the checked size
//! arithmetic every loader uses before it allocates.

// Production code in this file has no panicking unwrap, expect or unchecked
// index or slice; tests keep theirs.
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)
)]

use super::{UpstreamNnueError, UpstreamNnueErrorKind, LEB128_MAGIC, MAX_UPSTREAM_MODEL_BYTES};

/// Limit the untrusted UTF-8 description to one MiB in every format.
const MAX_DESCRIPTION_BYTES: usize = 1 << 20;

/// Select the existing diagnostics for each Stockfish stream.
#[derive(Clone, Copy)]
pub(crate) enum NetworkFormat {
    /// CURRENT/BIG with full threats.
    CurrentBig,
    /// Small `HalfKA` network.
    Small,
    /// Stockfish 19 with pawn pairs.
    Sf19,
}

/// Bounds-checked cursor over the complete upstream NNUE byte sequence.
///
/// Fixed-width fields are little-endian. Compressed arrays are delegated to a
/// bounded [`LebReader`], and the top-level parser requires exact EOF.
pub(crate) struct Cursor<'a> {
    /// Used for the complete model bytes.
    bytes: &'a [u8],
    /// Used for the offset of the next unread byte.
    offset: usize,
}

impl<'a> Cursor<'a> {
    /// Used for creating a cursor at the version field.
    ///
    /// # Arguments
    ///
    /// * `bytes` - complete serialized model
    ///
    /// # Returns
    ///
    /// A cursor positioned at offset zero.
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    /// Validate both identity words before allocating the description.
    /// Each family validates its transformer next.
    ///
    /// # Arguments
    ///
    /// * `format` - family whose field names should appear in errors
    /// * `version` - accepted format version
    /// * `network_hash` - accepted architecture hash
    ///
    /// # Errors
    ///
    /// Rejects unsupported versions or architectures, truncated or malformed
    /// text, oversized descriptions and allocation failures.
    pub(crate) fn read_preamble(
        &mut self,
        format: NetworkFormat,
        version: u32,
        network_hash: u32,
    ) -> Result<String, UpstreamNnueError> {
        let (version_label, hash_label, length_label, name) = match format {
            NetworkFormat::Small => (
                "small network version",
                "small network hash",
                "small network description length",
                "small network",
            ),
            NetworkFormat::CurrentBig => (
                "version",
                "network hash",
                "description length",
                "Stockfish NNUE",
            ),
            NetworkFormat::Sf19 => (
                "version",
                "network hash",
                "description length",
                "Stockfish 19 NNUE",
            ),
        };
        let found = self.read_u32(version_label)?;
        if found != version {
            return Err(invalid(match format {
                NetworkFormat::CurrentBig => {
                    format!("unsupported Stockfish NNUE version 0x{found:08x}")
                }
                NetworkFormat::Small => format!("unsupported stream version 0x{found:08x}"),
                NetworkFormat::Sf19 => format!(
                    "unsupported Stockfish 19 NNUE version 0x{found:08x}; expected 0x{version:08x}"
                ),
            }));
        }
        let found = self.read_u32(hash_label)?;
        if found != network_hash {
            let message = match format {
                NetworkFormat::CurrentBig => format!("unsupported Stockfish NNUE architecture hash 0x{found:08x}; expected CURRENT/BIG 0x{network_hash:08x}"),
                NetworkFormat::Small => format!("unsupported architecture hash 0x{found:08x}; expected small 0x{network_hash:08x}"),
                NetworkFormat::Sf19 => format!("unsupported Stockfish 19 NNUE network hash 0x{found:08x}; expected 0x{network_hash:08x}"),
            };
            return Err(UpstreamNnueError::new(
                UpstreamNnueErrorKind::UnsupportedArchitecture,
                message,
            ));
        }
        let len = self.read_length(length_label, MAX_DESCRIPTION_BYTES)?;
        let bytes = self.read_slice(len, "description")?;
        let text = std::str::from_utf8(bytes)
            .map_err(|_| invalid(format!("{name} description is not valid UTF-8")))?;
        let mut description = String::new();
        description.try_reserve_exact(text.len()).map_err(|_| {
            UpstreamNnueError::resource_limit(format!("could not reserve {name} description"))
        })?;
        description.push_str(text);
        Ok(description)
    }

    /// Used for taking one bounded byte range, advancing only on success.
    ///
    /// # Arguments
    ///
    /// * `length` - number of bytes to read
    /// * `label` - diagnostic name of the field being read
    ///
    /// # Returns
    ///
    /// The borrowed byte range.
    ///
    /// # Errors
    ///
    /// Returns an error when the range overflows `usize` or runs past the
    /// end of the stream.
    pub(crate) fn read_slice(
        &mut self,
        length: usize,
        label: &str,
    ) -> Result<&'a [u8], UpstreamNnueError> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| invalid(format!("offset overflow while reading {label}")))?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| invalid(format!("Stockfish NNUE ended while reading {label}")))?;
        self.offset = end;
        Ok(value)
    }

    /// Used for reading one little-endian unsigned 32-bit field.
    ///
    /// # Arguments
    ///
    /// * `label` - diagnostic name of the field being read
    ///
    /// # Returns
    ///
    /// The decoded value.
    ///
    /// # Errors
    ///
    /// Returns an error when fewer than four bytes remain.
    pub(crate) fn read_u32(&mut self, label: &str) -> Result<u32, UpstreamNnueError> {
        let bytes = <[u8; 4]>::try_from(self.read_slice(4, label)?)
            .map_err(|_| invalid(format!("Stockfish NNUE {label} is not four bytes")))?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Used for reading one little-endian signed 32-bit field.
    ///
    /// # Arguments
    ///
    /// * `label` - diagnostic name of the field being read
    ///
    /// # Returns
    ///
    /// The decoded value.
    ///
    /// # Errors
    ///
    /// Returns an error when fewer than four bytes remain.
    pub(super) fn read_i32(&mut self, label: &str) -> Result<i32, UpstreamNnueError> {
        let bytes = <[u8; 4]>::try_from(self.read_slice(4, label)?)
            .map_err(|_| invalid(format!("Stockfish NNUE {label} is not four bytes")))?;
        Ok(i32::from_le_bytes(bytes))
    }

    /// Used for reading a nonnegative signed length bounded by a
    /// caller-supplied maximum.
    ///
    /// # Arguments
    ///
    /// * `label` - diagnostic name of the field being read
    /// * `maximum` - largest accepted length
    ///
    /// # Returns
    ///
    /// The validated length.
    ///
    /// # Errors
    ///
    /// Returns an invalid-format error for truncation or a negative value,
    /// and a resource-limit error when the length exceeds `maximum`.
    pub(crate) fn read_length(
        &mut self,
        label: &str,
        maximum: usize,
    ) -> Result<usize, UpstreamNnueError> {
        let signed = self.read_i32(label)?;
        let value = usize::try_from(signed)
            .map_err(|_| invalid(format!("negative Stockfish NNUE {label}: {signed}")))?;
        if value > maximum {
            return Err(UpstreamNnueError::resource_limit(format!(
                "Stockfish NNUE {label} is {value}; limit is {maximum}"
            )));
        }
        Ok(value)
    }

    /// Used for copying a fixed number of raw serialized weight bytes.
    ///
    /// # Arguments
    ///
    /// * `count` - number of bytes to copy
    /// * `label` - diagnostic name of the tensor being read
    ///
    /// # Returns
    ///
    /// The copied bytes.
    ///
    /// # Errors
    ///
    /// Returns an error for truncation or allocation failure.
    pub(crate) fn read_byte_vector(
        &mut self,
        count: usize,
        label: &str,
    ) -> Result<Vec<u8>, UpstreamNnueError> {
        let source = self.read_slice(count, label)?;
        let mut output = Vec::new();
        reserve_exact(&mut output, count, label)?;
        output.extend_from_slice(source);
        Ok(output)
    }

    /// Used for decoding an exact-size signed-LEB128 tensor whose values
    /// must fit `i16`.
    ///
    /// # Arguments
    ///
    /// * `count` - number of elements to decode
    /// * `label` - diagnostic name of the tensor being read
    ///
    /// # Returns
    ///
    /// The decoded values.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing marker, truncation, values outside
    /// `i16`, unused block bytes, or allocation failure.
    pub(crate) fn read_leb_i16_array(
        &mut self,
        count: usize,
        label: &str,
    ) -> Result<Vec<i16>, UpstreamNnueError> {
        let mut reader = self.begin_leb_array(count, label)?;
        let mut output = Vec::new();
        reserve_exact(&mut output, count, label)?;
        while output.len() < count {
            let index = output.len();
            if count - index >= 8 {
                if let Some(weights) = reader.try_eight_single_bytes() {
                    output.extend_from_slice(&weights);
                    continue;
                }
            }
            let value = reader.read_signed(label, index)?;
            output.push(i16::try_from(value).map_err(|_| {
                invalid(format!(
                    "Stockfish NNUE {label}[{index}]={value} does not fit i16"
                ))
            })?);
        }
        reader.finish(label)?;
        Ok(output)
    }

    /// Used for decoding an exact-size signed-LEB128 tensor of `i32`
    /// values.
    ///
    /// # Arguments
    ///
    /// * `count` - number of elements to decode
    /// * `label` - diagnostic name of the tensor being read
    ///
    /// # Returns
    ///
    /// The decoded values.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing marker, truncation, out-of-range
    /// values, unused block bytes, or allocation failure.
    pub(crate) fn read_leb_i32_array(
        &mut self,
        count: usize,
        label: &str,
    ) -> Result<Vec<i32>, UpstreamNnueError> {
        let mut reader = self.begin_leb_array(count, label)?;
        let mut output = Vec::new();
        reserve_exact(&mut output, count, label)?;
        for index in 0..count {
            output.push(reader.read_signed(label, index)?);
        }
        reader.finish(label)?;
        Ok(output)
    }

    /// Used for validating a compressed-block marker and returning its
    /// bounded payload.
    ///
    /// # Arguments
    ///
    /// * `label` - diagnostic name of the tensor being read
    ///
    /// # Returns
    ///
    /// The block's payload bytes.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing [`LEB128_MAGIC`] marker, an
    /// out-of-bounds block length, or truncation.
    pub(super) fn begin_leb(&mut self, label: &str) -> Result<&'a [u8], UpstreamNnueError> {
        if self.read_slice(LEB128_MAGIC.len(), "LEB128 marker")? != LEB128_MAGIC {
            return Err(invalid(format!(
                "missing Stockfish LEB128 marker for {label}"
            )));
        }
        let byte_count = self.read_length("LEB128 block length", MAX_UPSTREAM_MODEL_BYTES)?;
        self.read_slice(byte_count, label)
    }

    /// Used for opening a compressed block that must decode to `count`
    /// elements, refusing it before the caller reserves `count` values when
    /// the block is too short to hold one byte per element.
    ///
    /// # Arguments
    ///
    /// * `count` - number of elements the block must decode to
    /// * `label` - diagnostic name of the tensor being read
    ///
    /// # Returns
    ///
    /// A decoder positioned at the block's first encoded integer.
    ///
    /// # Errors
    ///
    /// Returns the [`Cursor::begin_leb`] errors, and an invalid-format
    /// error when the block holds fewer bytes than `count`.
    fn begin_leb_array(
        &mut self,
        count: usize,
        label: &str,
    ) -> Result<LebReader<'a>, UpstreamNnueError> {
        let block = self.begin_leb(label)?;
        if block.len() < count {
            return Err(invalid(format!(
                "truncated Stockfish LEB128 {label}: {} bytes cannot hold {count} elements",
                block.len()
            )));
        }
        Ok(LebReader::new(block))
    }

    /// Used for testing whether every model byte was consumed exactly.
    ///
    /// # Returns
    ///
    /// `true` when the cursor stands at the end of the stream.
    pub(crate) const fn is_at_end(&self) -> bool {
        self.offset == self.bytes.len()
    }

    /// Used for counting the unread model bytes.
    ///
    /// # Returns
    ///
    /// The number of bytes after the cursor.
    pub(crate) const fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }
}

/// Decoder for one length-delimited signed LEB128 tensor payload.
///
/// Operates on a block already bounded by [`Cursor::begin_leb`]; the block
/// must be consumed exactly by [`LebReader::finish`].
pub(super) struct LebReader<'a> {
    /// Used for the bytes inside one already-bounded compressed block.
    bytes: &'a [u8],
    /// Used for the offset of the next encoded integer.
    offset: usize,
}

impl<'a> LebReader<'a> {
    /// Used for creating a decoder at the first compressed integer.
    ///
    /// # Arguments
    ///
    /// * `bytes` - bounded compressed-block payload
    ///
    /// # Returns
    ///
    /// A decoder positioned at offset zero.
    pub(super) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    /// Decode eight one-byte signed weights, or leave the cursor untouched.
    ///
    /// Only the high bits matter for the length test, so byte order is
    /// immaterial. Flipping bit six and subtracting 64 sign-extends each
    /// seven-bit payload. Longer encodings still use the checked reader.
    fn try_eight_single_bytes(&mut self) -> Option<[i16; 8]> {
        let bytes: [u8; 8] = self.bytes.get(self.offset..)?.get(..8)?.try_into().ok()?;
        if u64::from_ne_bytes(bytes) & 0x8080_8080_8080_8080 != 0 {
            return None;
        }
        self.offset += 8;
        Some(bytes.map(|byte| i16::from(byte ^ 0x40) - 64))
    }

    /// Used for decoding one signed 32-bit value using at most five bytes.
    ///
    /// # Arguments
    ///
    /// * `label` - diagnostic tensor name
    /// * `index` - element index reported in diagnostics
    ///
    /// # Returns
    ///
    /// The sign-extended decoded value.
    ///
    /// # Errors
    ///
    /// Returns an error for truncation, encodings longer than five bytes,
    /// or values outside the signed 32-bit range.
    #[inline]
    pub(super) fn read_signed(
        &mut self,
        label: &str,
        index: usize,
    ) -> Result<i32, UpstreamNnueError> {
        // A two-byte weight breaks the eight-wide fast path. Decode it
        // and the adjacent short values without entering the general loop.
        // The last group contributes a signed seven-bit high part.
        if let Some(&[first, second, ..]) = self.bytes.get(self.offset..) {
            if first < 0x80 {
                self.offset += 1;
                return Ok(i32::from(first ^ 0x40) - 64);
            }
            if second < 0x80 {
                self.offset += 2;
                let high = i32::from(second ^ 0x40) - 64;
                return Ok((high << 7) | i32::from(first & 0x7f));
            }
        }
        self.read_signed_slow(label, index)
    }

    /// Decode long encodings and the final byte, checking range and truncation.
    fn read_signed_slow(&mut self, label: &str, index: usize) -> Result<i32, UpstreamNnueError> {
        let mut result = 0_i64;
        let mut shift = 0_u32;
        for byte_number in 0..5 {
            let byte = *self.bytes.get(self.offset).ok_or_else(|| {
                invalid(format!(
                    "truncated Stockfish LEB128 {label} at element {index}"
                ))
            })?;
            self.offset += 1;
            result |= i64::from(byte & 0x7f) << shift;
            shift += 7;
            if byte & 0x80 == 0 {
                if byte & 0x40 != 0 {
                    result |= (!0_i64) << shift;
                }
                return i32::try_from(result).map_err(|_| {
                    invalid(format!(
                        "Stockfish LEB128 {label}[{index}] exceeds signed 32-bit range"
                    ))
                });
            }

            if byte_number == 4 {
                return Err(invalid(format!(
                    "Stockfish LEB128 {label}[{index}] uses more than five bytes"
                )));
            }
        }
        unreachable!("five-byte loop always returns")
    }

    /// Used for requiring the compressed block to contain exactly the
    /// declared elements.
    ///
    /// # Arguments
    ///
    /// * `label` - diagnostic tensor name
    ///
    /// # Errors
    ///
    /// Returns an error when undecoded bytes remain in the block.
    pub(super) fn finish(&self, label: &str) -> Result<(), UpstreamNnueError> {
        if self.offset == self.bytes.len() {
            Ok(())
        } else {
            Err(invalid(format!(
                "{} unused bytes in Stockfish LEB128 {label} block",
                self.bytes.len() - self.offset
            )))
        }
    }
}

/// Used for constructing a consistent malformed-stream error.
///
/// # Arguments
///
/// * `message` - static diagnostic or owned generated detail; never borrows input
///
/// # Returns
///
/// An [`InvalidFormat`](super::UpstreamNnueErrorKind::InvalidFormat) error.
pub(super) fn invalid(message: impl Into<std::borrow::Cow<'static, str>>) -> UpstreamNnueError {
    UpstreamNnueError::invalid_format(message)
}

/// Used for multiplying tensor dimensions with platform-overflow
/// checking.
///
/// # Arguments
///
/// * `left` - first dimension
/// * `right` - second dimension
/// * `label` - diagnostic name of the computed count
///
/// # Returns
///
/// The exact product.
///
/// # Errors
///
/// Returns a resource-limit error when the product overflows `usize`.
pub(super) fn checked_product(
    left: usize,
    right: usize,
    label: &str,
) -> Result<usize, UpstreamNnueError> {
    left.checked_mul(right).ok_or_else(|| {
        UpstreamNnueError::resource_limit(format!("Stockfish NNUE {label} overflows this platform"))
    })
}

/// Used for rounding an affine input width upward with checked
/// arithmetic.
///
/// # Arguments
///
/// * `value` - width to round up
/// * `multiple` - required nonzero divisor of the result
///
/// # Returns
///
/// The smallest multiple of `multiple` not below `value`.
///
/// # Errors
///
/// Returns a resource-limit error when the rounding addition overflows.
pub(super) fn ceil_to_multiple(value: usize, multiple: usize) -> Result<usize, UpstreamNnueError> {
    value
        .checked_add(multiple - 1)
        .map(|sum| (sum / multiple) * multiple)
        .ok_or_else(|| {
            UpstreamNnueError::resource_limit("Stockfish NNUE padded affine width overflow")
        })
}

/// Used for reserving a model-sized vector allocation, mapping failure to
/// `ResourceLimit`.
///
/// # Arguments
///
/// * `values` - vector to grow
/// * `additional` - exact number of extra elements to reserve
/// * `label` - diagnostic name of the reserved tensor
///
/// # Errors
///
/// Returns a resource-limit error when the allocation cannot be reserved.
pub(crate) fn reserve_exact<T>(
    values: &mut Vec<T>,
    additional: usize,
    label: &str,
) -> Result<(), UpstreamNnueError> {
    values.try_reserve_exact(additional).map_err(|_| {
        UpstreamNnueError::resource_limit(format!(
            "could not reserve Stockfish NNUE {label} ({additional} elements)"
        ))
    })
}

/// Used for copying a tensor slice through the allocation-failure-aware
/// reserve path.
///
/// # Arguments
///
/// * `source` - slice to copy
/// * `label` - diagnostic name of the copied tensor
///
/// # Returns
///
/// An owned copy of `source`.
///
/// # Errors
///
/// Returns a resource-limit error when the allocation cannot be reserved.
pub(super) fn copy_slice<T: Copy>(source: &[T], label: &str) -> Result<Vec<T>, UpstreamNnueError> {
    let mut output = Vec::new();
    reserve_exact(&mut output, source.len(), label)?;
    output.extend_from_slice(source);
    Ok(output)
}
