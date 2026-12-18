//! Safe, deterministic Syzygy endgame tablebase probing.
//!
//! Bounded positional reads access standard WDL and DTZ files. Parsed
//! headers, small whole-file buffers and on-demand disk ranges share one
//! byte-budgeted LRU, backed by a bounded pool of open files. Cache eviction
//! changes I/O work while each probe keeps the same decoded result.
//!
//! Layer map over the private submodules:
//!
//! - `file` - bounded positional file access (`BoundedFile`).
//! - `cache` - shared byte-budgeted LRU.
//! - `encode` - deterministic position-encoding tables built at init.
//! - `material` - material keys, table naming, and the `Tablebases`
//!   registry re-exported here.
//! - `pairs` - RE-Pair plus canonical-Huffman symbol decoding.
//! - `table` - `.rtbw`/`.rtbz` header parsing into owned metadata.
//! - `probe` - WDL and DTZ probing over a position, including the
//!   capture/en-passant resolution search.
//! - `root` - root-move DTZ ranking with a WDL fallback filter.
//!
//! This safe-Rust implementation follows the Syzygy file format and uses
//! Stockfish's prober as its structural reference. See ACKNOWLEDGEMENTS.md.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

mod cache;
mod encode;
mod file;
mod material;
mod pairs;
mod probe;
mod root;
mod table;
// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;

pub use material::{Tablebases, DEFAULT_CACHE_MIB};
pub use probe::Prober;
pub use root::RootFilter;

use janus_core::Position;
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

/// Used for bounding the number of pieces any supported table may hold.
///
/// Syzygy tables exist up to seven men; every fixed-size piece array in this
/// module is sized by this constant.
pub(crate) const TB_PIECES: usize = 7;

/// Checks for mate in a probed child, distinguishing it from other
/// no-move positions at the DTZ and root draw boundaries.
fn is_checkmate(position: &Position) -> bool {
    position.in_check(position.side_to_move()) && !position.has_legal_move()
}

/// Error raised while opening, parsing, or decoding a tablebase file.
///
/// A probe that encounters this error is reported as a failed probe; the
/// search then continues without tablebase information, so corrupt or
/// truncated files can never abort the engine.
/// Fixed diagnostics borrow static text; generated diagnostics own their
/// text and never borrow the rejected input or table file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SyzygyError {
    /// Used for the static or owned diagnostic, written verbatim by [`fmt::Display`].
    message: Cow<'static, str>,
    /// Whether an unchanged table entry may load after resources recover.
    retryable: bool,
}

impl SyzygyError {
    /// Used for retaining owned diagnostic text or borrowing static text without allocating.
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
            retryable: false,
        }
    }

    /// Records an I/O or allocation failure that may clear before the next load.
    pub(crate) fn retryable(message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            message: message.into(),
            retryable: true,
        }
    }
}

impl fmt::Display for SyzygyError {
    /// Used for writing the wrapped diagnostic text.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter for the diagnostic
    ///
    /// # Returns
    ///
    /// Result of writing the message to `formatter`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for SyzygyError {}

/// Win/draw/loss verdict from the probed side to move's point of view.
///
/// The variant order is ascending in desirability for the side to move, so
/// the derived [`Ord`] matches the natural comparison of outcomes. The
/// "cursed" and "blessed" variants mark decisive results that the fifty-move
/// rule converts into draws with best play.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Wdl {
    /// Used for indicating a loss for the side to move.
    Loss,
    /// Used for indicating a loss saved by the fifty-move rule.
    BlessedLoss,
    /// Used for indicating a draw.
    Draw,
    /// Used for indicating a win spoiled by the fifty-move rule.
    CursedWin,
    /// Used for indicating a win for the side to move.
    Win,
}

impl Wdl {
    /// Used for converting the verdict to the standard signed value in
    /// `-2..=2`.
    ///
    /// # Returns
    ///
    /// `-2` for loss through `2` for win, matching the on-disk WDL encoding
    /// minus two.
    #[must_use]
    pub const fn value(self) -> i32 {
        match self {
            Self::Loss => -2,
            Self::BlessedLoss => -1,
            Self::Draw => 0,
            Self::CursedWin => 1,
            Self::Win => 2,
        }
    }

    /// Used for decoding a signed WDL value in `-2..=2`.
    ///
    /// # Arguments
    ///
    /// * `value` - candidate signed verdict value
    ///
    /// # Returns
    ///
    /// `Some` verdict for values `-2..=2`, `None` otherwise.
    #[must_use]
    pub const fn from_value(value: i32) -> Option<Self> {
        match value {
            -2 => Some(Self::Loss),
            -1 => Some(Self::BlessedLoss),
            0 => Some(Self::Draw),
            1 => Some(Self::CursedWin),
            2 => Some(Self::Win),
            _ => None,
        }
    }

    /// Used for flipping the verdict to the opponent's point of view.
    ///
    /// # Returns
    ///
    /// The verdict with its sign negated; draws map to draws.
    #[must_use]
    pub const fn negate(self) -> Self {
        match self {
            Self::Loss => Self::Win,
            Self::BlessedLoss => Self::CursedWin,
            Self::Draw => Self::Draw,
            Self::CursedWin => Self::BlessedLoss,
            Self::Win => Self::Loss,
        }
    }
}

/// Search-facing tablebase configuration installed on one alpha-beta worker.
///
/// Workers share the registry and cache through the [`Arc`]. Each worker
/// owns its probe policy and hit accounting.
#[derive(Clone)]
pub struct SyzygyConfig {
    /// Used for sharing the table registry and storage across workers.
    pub tables: Arc<Tablebases>,
    /// Used for capping the probed piece count (UCI `SyzygyProbeLimit`).
    pub probe_limit: u8,
    /// Used for requiring a minimum remaining depth before probing positions
    /// at the cardinality boundary (UCI `SyzygyProbeDepth`).
    pub probe_depth: u8,
    /// Used for honoring the fifty-move rule when mapping WDL verdicts to
    /// scores (UCI `Syzygy50MoveRule`).
    pub rule50: bool,
}
