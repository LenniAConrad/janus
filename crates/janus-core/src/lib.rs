#![allow(
    // Adding must_use to every cheap query obscures the state-changing methods.
    clippy::must_use_candidate
)]
#![warn(missing_docs)]
// No production path may panic through `unwrap` or `expect` unannotated: an
// invariant that must stay an assertion carries a visible, justified `allow`
// at its statement. Tests keep their unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
#![deny(rustdoc::broken_intra_doc_links)]

//! Deterministic, dependency-free chess rules for Janus.
//!
//! This crate is the rules boundary shared by Janus's search and evaluation
//! layers. It owns position parsing, legal move generation, reversible state
//! transitions, repetition keys, and perft. It performs no I/O and depends only
//! on the Rust standard library, so callers receive deterministic results for a
//! given position and move sequence.
//!
//! Squares deliberately match `ChessRTK`'s layout: [`Square::A8`] is index `0`
//! and [`Square::H1`] is index `63`. [`Position`] keeps a mailbox, per-piece
//! bitboards, color occupancy, and cached king squares synchronized. [`Move`]
//! uses the same compact 16-bit representation as the Java core.
//!
//! # Contracts
//!
//! - **Moves.** [`Position::legal_moves`] and [`Position::parse_uci_move`] yield
//!   legal moves only. [`Position::make_move`] is the low-level transition: it
//!   checks source ownership and special-move metadata, but ordinary movement,
//!   clear paths, and king safety are the caller's responsibility. Use moves
//!   generated for the current position. An `Err` leaves the entire position
//!   unchanged; an `Ok` alone does not establish legality.
//! - **Undo.** Every successful [`Position::make_move`] returns an [`Undo`]
//!   that must be passed back, with the same move, to
//!   [`Position::unmake_move`] in last-in-first-out order. Null moves pair the
//!   same way through [`NullUndo`]. Tokens are copyable bookkeeping, not
//!   runtime-checked evidence of their position or stack depth.
//! - **Keys.** [`Position::key`] identifies a position for repetition and
//!   ignores both clocks. [`Position::tt_key`] extends it with the halfmove
//!   clock and fullmove number for tables whose stored
//!   results may depend on the fifty-move rule or complete FEN metadata. These
//!   are finite hashes, not collision-free
//!   identities; neither key includes the game history or search path.
//! - **History.** [`Position`] owns one board state. Callers own repetition
//!   history, draw adjudication, evaluator accumulators, and the undo stack.
//!   Search-only null moves require a caller-managed repetition boundary.
//! - **Determinism.** Generation order, keys and perft counts depend only on
//!   the position, never on history or on the host.
//!
//! # Example
//!
//! ```
//! use janus_core::Position;
//!
//! let mut position = Position::start();
//! let mv = position.parse_uci_move("e2e4")?;
//! let undo = position.make_move(mv)?;
//! assert_eq!(position.side_to_move().to_string(), "black");
//! position.unmake_move(mv, undo);
//! assert_eq!(position, Position::start());
//! # Ok::<(), janus_core::CoreError>(())
//! ```
//!
//! # Stability
//!
//! This crate is workspace-internal: the workspace manifest sets
//! `publish = false`, and its Rust API carries no semantic-versioning
//! guarantee. Any commit may rename, narrow or remove an item, and the sibling
//! crates are changed with it. The supported contract is the UCI and
//! command-line interface of the `janus` binary, documented in
//! `docs/COMMANDS.md`.

/// Error values returned when encoded chess data is malformed or inapplicable.
///
/// Home of [`CoreError`], the general-purpose error type re-exported at the
/// crate root and shared by the crate's fallible square, move, and position
/// operations.
mod error;
/// Compact, `ChessRTK`-compatible move encoding.
///
/// Home of [`Move`] and the [`NO_MOVE`] sentinel, together with UCI
/// long-algebraic parsing and formatting.
mod mv;
/// Correctness tests for legal move generation.
///
/// Provides perft node counting and divide breakdowns, including the checked
/// and detailed variants re-exported at the crate root.
mod perft;
/// Position representation, state transitions, and move generation.
///
/// Home of [`Position`], [`CastlingRights`], and the [`Undo`]/[`NullUndo`]
/// tokens used to reverse make/unmake state transitions.
mod position;
/// Board-coordinate representation and algebraic conversion.
///
/// Home of [`Square`], which fixes the `ChessRTK` index layout (`a8 = 0`,
/// `h1 = 63`) used throughout the crate.
mod square;
/// Fundamental color and piece value types.
///
/// Home of [`Color`], [`PieceKind`], and [`Piece`], whose stable index
/// contracts underpin the position's storage layout.
mod types;

pub use error::CoreError;
pub use mv::{Move, NO_MOVE};
pub use perft::{
    checked_divide, checked_perft, detailed_divide, detailed_perft, divide, perft,
    PerftDivideEntry, PerftDivideResult, PerftError, PerftNodeEntry, PerftNodeResult, PerftStats,
    MAX_PERFT_DEPTH,
};
pub use position::{CastlingRight, CastlingRights, CheckInfo, NullUndo, Position, Undo, START_FEN};
pub use square::{BitboardSquares, Square};
pub use types::{Color, Piece, PieceKind};

/// Magic-bitboard slider attacks, shared with evaluation.
///
/// Move generation and evaluation share the magic tables. The attack set
/// includes the first blocker on every ray and excludes the origin.
pub mod sliding_attacks {
    use crate::{position::movegen, Square};

    /// All diagonal rays from a valid board square, through the first blocker.
    #[inline]
    pub fn bishop_attacks(square: Square, occupancy: u64) -> u64 {
        movegen::bishop_attacks(square.index(), occupancy)
    }

    /// All orthogonal rays from a valid board square, through the first blocker.
    #[inline]
    pub fn rook_attacks(square: Square, occupancy: u64) -> u64 {
        movegen::rook_attacks(square.index(), occupancy)
    }
}

/// Occupancy-independent attacks shared by move generation, evaluation and search.
pub mod non_sliding_attacks {
    pub use crate::position::movegen::{
        king_attacks, knight_attacks, pawn_attack_mask, pawn_origins,
    };
}
