//! Error type shared by fallible chess-core operations.
//!
//! Fallible square, move, and position operations in this crate report
//! failure through the single [`CoreError`] type, which carries one
//! human-readable diagnostic string. Keeping one general-purpose error type
//! keeps the crate's fallible API surface uniform for downstream callers;
//! only the perft helpers use the separate [`crate::PerftError`].

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use core::fmt;
use std::borrow::Cow;

/// Error value describing a malformed position, square, or move.
///
/// Instances carry a single stable, human-readable diagnostic string and are
/// returned by the crate's fallible square, move, and position operations.
/// The type is cloneable and comparable so callers can inspect, propagate, or
/// store failures freely. Fixed diagnostics borrow static text; generated
/// diagnostics own their text and never borrow the input that failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CoreError {
    /// Used for storing a static or owned diagnostic, written verbatim by [`fmt::Display`].
    message: Cow<'static, str>,
}

impl CoreError {
    /// Used for retaining an owned diagnostic or borrowing static text without allocating.
    ///
    /// # Arguments
    ///
    /// * `message` - static text or an owned diagnostic, independent of input
    ///
    /// # Returns
    ///
    /// Error whose text remains valid after the rejected input is released.
    pub(crate) fn new(message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Used for retrieving the human-readable error text.
    ///
    /// # Returns
    ///
    /// Diagnostic text, valid for at least as long as the error is borrowed.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for CoreError {
    /// Used for writing the diagnostic without an additional prefix.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter for the diagnostic text
    ///
    /// # Returns
    ///
    /// Result of writing the message to `formatter`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for CoreError {}

/// Unit tests for the diagnostic carried by [`CoreError`].
#[cfg(test)]
mod tests {
    use super::*;

    /// Used for proving the message is stored and printed verbatim, with no
    /// added prefix, and that the error compares and clones by message.
    #[test]
    fn message_is_kept_and_displayed_verbatim() {
        for text in ["", "invalid square: z9", "multi\nline é"] {
            let error = CoreError::new(text);
            assert_eq!(error.message(), text);
            assert_eq!(error.to_string(), text);
            assert_eq!(error.clone(), error);
        }
        assert_ne!(CoreError::new("a"), CoreError::new("b"));
        assert_eq!(CoreError::new(String::from("owned")).message(), "owned");
    }

    /// Used for proving the type can travel as a boxed `std::error::Error`
    /// without a source chain.
    #[test]
    fn error_trait_object_reports_the_message() {
        let boxed: Box<dyn std::error::Error> = Box::new(CoreError::new("boom"));
        assert_eq!(boxed.to_string(), "boom");
        assert!(boxed.source().is_none());
    }
}
