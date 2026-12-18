//! Shared plumbing of the model loaders: their error type and their file read.
//!
//! `loader_error!` generates the `{kind, message}` struct, its
//! `new`/`kind`/`message` methods and the `Display`, `Error`,
//! `From<io::Error>` and `From<ModelFileError>` impls for
//! the optional CNN loader's `CnnError`, [`NnueError`](crate::nnue::NnueError),
//! [`Sf19NnueError`](crate::sf19_nnue::Sf19NnueError) and
//! [`UpstreamNnueError`](crate::upstream_nnue::UpstreamNnueError). Each loader
//! keeps its own hand-written kind enum and its own type documentation.
//! Fixed diagnostics borrow static text; generated context remains owned, so
//! errors never borrow rejected input or allocate to copy a literal.
//!
//! [`read_model_file`](crate::loader_error::read_model_file) is the one
//! size-capped read that the LC0J, NNUE, Stockfish NNUE, Stockfish 19 NNUE
//! and small NNUE loaders take before they parse a byte, so the guard against
//! an oversized or growing file exists once for those five.
//! [`check_buffer_len`](crate::loader_error::check_buffer_len) is the same cap
//! for a caller that already holds the bytes; all six `from_bytes`
//! entry points apply it before parsing. `Bt4Model::open`
//! streams under the BT4 metadata cap and uses neither helper.

// Production code in this file has no panicking unwrap, expect or unchecked
// index or slice; tests keep theirs.
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)
)]

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use crate::regular_file::open_regular_file;
use crate::sha256::HashingReader;

/// Used for reporting why [`read_model_file`] did not return a file's bytes.
///
/// Each loader's error type converts it through the `From` impl that
/// `loader_error!` generates, so a failed read is always an `Io` or a
/// `ResourceLimit` error of that loader.
#[derive(Debug)]
pub(crate) enum ModelFileError {
    /// Used for reporting that the file could not be opened, measured or read.
    Io(io::Error),
    /// Used for reporting that a size guard refused the file; the text names the kind
    /// of file and the figure that tripped the guard.
    ResourceLimit(String),
}

/// Used for reading one whole model file under a hard size cap.
///
/// The declared length is checked before allocation. The read and its fallible
/// reservation cover exactly that length plus one sentinel byte, so concurrent
/// growth cannot trigger an infallible buffer expansion. Length changes fail;
/// callers must preserve contents because same-length changes are not detected.
///
/// # Arguments
///
/// * `path` - filesystem location of the model file
/// * `limit` - largest accepted file length in bytes
/// * `label` - name of the file kind used in diagnostics, such as `LC0J`
///
/// # Returns
///
/// The file's complete contents, at most `limit` bytes.
///
/// # Errors
///
/// Returns [`ModelFileError::Io`] when the path does not name a regular file
/// (see [`open_regular_file`]) or the file cannot be opened, measured or read,
/// and [`ModelFileError::ResourceLimit`] when it is longer than `limit`,
/// its length does not fit `usize`, the buffer cannot be reserved, or it
/// changed length while being read.
pub(crate) fn read_model_file(
    path: &Path,
    limit: usize,
    label: &str,
) -> Result<Vec<u8>, ModelFileError> {
    let file = open_regular_file(path).map_err(ModelFileError::Io)?;
    let declared = file.metadata().map_err(ModelFileError::Io)?.len();
    read_model_contents(file, declared, limit, label)
}

/// Captures a bounded model image and hashes the same bytes as they are read.
///
/// The caller owns the already-open regular file positioned at byte zero.
/// Its handle supplies both the length and the data, so a replacement at
/// the original path cannot change the digest after parsing.
///
/// # Errors
///
/// Returns a model-file error if metadata, reservation or reading fails,
/// or if the file exceeds the limit or changes length during the read.
pub(crate) fn read_model_file_with_digest(
    file: File,
    limit: usize,
    label: &str,
) -> Result<(Vec<u8>, [u8; 32]), ModelFileError> {
    let declared = file.metadata().map_err(ModelFileError::Io)?.len();
    let mut reader = HashingReader::new(file);
    let bytes = read_model_contents(&mut reader, declared, limit, label)?;
    Ok((bytes, reader.digest()))
}

/// Used for reading a metadata-sized model snapshot without exceeding its reservation.
///
/// # Arguments
///
/// * `reader` - source positioned at the start of the model
/// * `declared` - byte length captured before reading
/// * `limit` - largest admitted model length
/// * `label` - model family used in diagnostics
///
/// # Errors
///
/// Returns [`ModelFileError::Io`] for read failures, or
/// [`ModelFileError::ResourceLimit`] for an oversized declaration, failed
/// reservation, unrepresentable sentinel capacity or changed source length.
fn read_model_contents(
    reader: impl Read,
    declared: u64,
    limit: usize,
    label: &str,
) -> Result<Vec<u8>, ModelFileError> {
    if declared > limit as u64 {
        return Err(ModelFileError::ResourceLimit(format!(
            "{label} file is {declared} bytes; limit is {limit}"
        )));
    }
    let capacity = usize::try_from(declared)
        .ok()
        .and_then(|len| len.checked_add(1))
        .ok_or_else(|| {
            ModelFileError::ResourceLimit(format!("{label} file length does not fit this platform"))
        })?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(capacity).map_err(|_| {
        ModelFileError::ResourceLimit(format!(
            "could not reserve {capacity} bytes for {label} file"
        ))
    })?;
    reader
        .take(capacity as u64)
        .read_to_end(&mut bytes)
        .map_err(ModelFileError::Io)?;
    if bytes.len() as u64 != declared {
        return Err(ModelFileError::ResourceLimit(format!(
            "{label} file changed length while reading: expected {declared} bytes, read {}",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Used for refusing an in-memory model image that is longer than a loader's cap.
///
/// The `from_bytes` of the LC0J, NNUE, Stockfish NNUE and Stockfish 19 NNUE
/// loaders calls it first, so a caller that already holds the bytes meets
/// the same limit as one that reads a file.
///
/// # Arguments
///
/// * `length` - length of the byte image
/// * `limit` - largest accepted length in bytes
/// * `label` - name of the file kind used in diagnostics, such as `LC0J`
///
/// # Errors
///
/// Returns [`ModelFileError::ResourceLimit`] when `length` exceeds `limit`.
pub(crate) fn check_buffer_len(
    length: usize,
    limit: usize,
    label: &str,
) -> Result<(), ModelFileError> {
    if length > limit {
        return Err(ModelFileError::ResourceLimit(format!(
            "{label} buffer is {length} bytes; limit is {limit}"
        )));
    }
    Ok(())
}

/// Used for declaring one loader's categorized error type and its impls.
///
/// The invocation carries the type's own Rustdoc, its name, the kind enum that
/// categorizes it (which must have `Io`, `InvalidFormat` and `ResourceLimit`
/// variants) and the label prefixed to the text of a raw I/O failure. `new`,
/// `resource_limit` and `invalid_format` stay private to the invoking module
/// unless the invocation adds `new: pub(crate)`, as `UpstreamNnueError` does
/// because the sibling `small_nnue` module constructs it. The malformed-input
/// kind defaults to `InvalidFormat`. Loaders with contextual I/O diagnostics
/// can opt in to carrying the original I/O error as a source.
macro_rules! loader_error {
    (
        $(#[$attr:meta])*
        pub struct $name:ident {
            kind: $kind:ident,
            io: $io:literal
            $(, new: $new_vis:vis)?
            $(, format: $format:ident)?
            $(, source: $source:ident)?
        }
    ) => {
        $(#[$attr])*
        #[derive(Debug)]
        pub struct $name {
            #[doc = concat!("Used for the stable [`", stringify!($kind), "`] category suitable for programmatic handling.")]
            kind: $kind,
            /// Used for the static diagnostic or owned generated context; never
            /// borrows model input.
            message: std::borrow::Cow<'static, str>,
            $(
                /// Underlying I/O error, available through the standard error chain.
                $source: Option<std::io::Error>,
            )?
        }

        impl $name {
            #[doc = concat!("Creates a categorized [`", stringify!($name), "`] borrowing static text or owning generated context.")]
            ///
            /// # Arguments
            ///
            /// * `kind` - stable failure category
            /// * `message` - static diagnostic or owned generated context
            ///
            /// # Returns
            ///
            /// A new error combining the category and diagnostic.
            $($new_vis)? fn new(kind: $kind, message: impl Into<std::borrow::Cow<'static, str>>) -> Self {
                Self { kind, message: message.into(), $($source: None,)? }
            }

            #[doc = concat!("Used for creating a [`", stringify!($kind), "::ResourceLimit`] error: a file, count or allocation that exceeds a fixed bound.")]
            ///
            /// # Arguments
            ///
            /// * `message` - static or owned diagnostic naming the bound that tripped
            ///
            /// # Returns
            ///
            /// A new `ResourceLimit` error carrying `message`.
            $($new_vis)? fn resource_limit(message: impl Into<std::borrow::Cow<'static, str>>) -> Self {
                Self::new($kind::ResourceLimit, message)
            }

            /// Reports truncated, inconsistent or otherwise malformed serialization.
            ///
            /// # Arguments
            ///
            /// * `message` - static or owned diagnostic naming the rejected field
            ///
            /// # Returns
            ///
            /// A new format error carrying `message`.
            $($new_vis)? fn invalid_format(message: impl Into<std::borrow::Cow<'static, str>>) -> Self {
                Self::new(loader_error!(@format $kind $($format)?), message)
            }

            $(
                /// Reports an I/O failure with operation-specific text and preserves its cause.
                fn io(message: impl Into<std::borrow::Cow<'static, str>>, error: std::io::Error) -> Self {
                    Self { kind: $kind::Io, message: message.into(), $source: Some(error) }
                }
            )?

            /// Used for retrieving the stable error category.
            ///
            /// # Returns
            ///
            #[doc = concat!("The [`", stringify!($kind), "`] attached at construction.")]
            #[must_use]
            pub const fn kind(&self) -> $kind {
                self.kind
            }

            /// Used for retrieving the human-readable diagnostic.
            ///
            /// # Returns
            ///
            /// The message text attached at construction.
            #[must_use]
            pub fn message(&self) -> &str {
                &self.message
            }
        }

        impl std::fmt::Display for $name {
            #[doc = concat!("Used for writing the [`", stringify!($name), "`] diagnostic.")]
            ///
            /// # Arguments
            ///
            /// * `formatter` - destination formatter for the message text
            ///
            /// # Errors
            ///
            /// Propagates any failure reported by the formatter.
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(&self.message)
            }
        }

        impl std::error::Error for $name {
            $(
                /// Exposes the original I/O cause for a filesystem or stream failure.
                fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                    self.$source.as_ref().map(|error| error as &dyn std::error::Error)
                }
            )?
        }

        impl From<std::io::Error> for $name {
            #[doc = concat!("Used for converting a raw I/O failure into [`", stringify!($name), "`].")]
            ///
            /// # Arguments
            ///
            /// * `error` - underlying filesystem or stream failure
            ///
            /// # Returns
            ///
            #[doc = concat!("A [`", stringify!($kind), "::Io`] error wrapping the original diagnostic.")]
            fn from(error: std::io::Error) -> Self {
                let message = format!("{}: {error}", $io);
                loader_error!(@io $kind message error $($source)?)
            }
        }

        impl From<$crate::loader_error::ModelFileError> for $name {
            #[doc = concat!("Used for converting a failed size-capped file read into [`", stringify!($name), "`].")]
            ///
            /// # Arguments
            ///
            /// * `error` - failure reported by the shared model-file read
            ///
            /// # Returns
            ///
            #[doc = concat!("An [`", stringify!($kind), "::Io`] error for a filesystem failure and a [`", stringify!($kind), "::ResourceLimit`] error for a size guard.")]
            fn from(error: $crate::loader_error::ModelFileError) -> Self {
                match error {
                    $crate::loader_error::ModelFileError::Io(error) => Self::from(error),
                    $crate::loader_error::ModelFileError::ResourceLimit(message) => {
                        Self::new($kind::ResourceLimit, message)
                    }
                }
            }
        }
    };
    (@format $kind:ident) => { $kind::InvalidFormat };
    (@format $kind:ident $format:ident) => { $kind::$format };
    (@io $kind:ident $message:ident $error:ident) => { Self::new($kind::Io, $message) };
    (@io $kind:ident $message:ident $error:ident $source:ident) => { Self::io($message, $error) };
}

pub(crate) use loader_error;

/// Reserves a model buffer before initializing it, so capacity overflow and
/// allocation failure use the caller's typed diagnostic.
#[cfg(any(feature = "cnn", feature = "bt4"))]
pub(crate) fn try_filled_vec<T: Copy, E>(
    len: usize,
    value: T,
    allocation_error: impl FnOnce() -> E,
) -> Result<Vec<T>, E> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| allocation_error())?;
    buffer.resize(len, value);
    Ok(buffer)
}

/// Deterministic corruption sweeps for complete network images and cut prefixes.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(crate) mod mutation;

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
