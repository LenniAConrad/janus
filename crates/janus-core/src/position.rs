//! Position storage, board queries, and rule entry points.
//!
//! [`Position`] is the authoritative mutable state for chess rules. Its mailbox,
//! piece bitboards, color occupancy, and cached king squares are updated as one
//! invariant by the private placement primitives and complete transitions. Public mutation returns
//! opaque undo records so search can restore state without cloning at each ply.
//! A position contains no move stack, repetition history, or evaluator state;
//! callers maintain those alongside each successful transition and rollback.

// Untrusted FEN text and castling state reach this module, so it never panics
// on them. Tests keep their unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use crate::{Color, CoreError, Move, Piece, PieceKind, Square};
use core::fmt;

/// Castling permissions, rook identities, and travel geometry.
mod castling;
/// Strict position admission and FEN serialization.
mod fen;
/// Stable position hash domains and piece-square contributions.
mod key;
/// Position-aware UCI move text and resolution.
mod uci_moves;

pub use castling::{CastlingRight, CastlingRights};
pub use fen::START_FEN;
use key::piece_square_key;
pub use movegen::CheckInfo;

/// Shared CRTK-derived attack computation and move generation.
///
/// Backs the public attack queries and the pseudo-legal, legal, and tactical
/// move generators exposed by [`Position`].
pub(crate) mod movegen;
/// Shared CRTK-derived reversible position transitions.
///
/// Backs [`Position::make_move`], [`Position::unmake_move`],
/// [`Position::make_null`], and [`Position::unmake_null`].
mod transition;

/// Optional metadata repairs for GUI input, separate from the strict FEN oracle.
mod tolerant_fen;

/// Used for marking an unoccupied square in the mailbox board array.
///
/// The twelve piece indices occupy the values below `12`, leaving `12` as the
/// reserved out-of-band vacancy marker.
const EMPTY: u8 = 12;
/// Used for enumerating the eight file/row deltas reachable by a knight.
///
/// Consumed by the shared movegen attack tables and jump generators as well
/// as the test-only legacy scans.
const KNIGHT_OFFSETS: [(i8, i8); 8] = [
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, 2),
    (1, -2),
    (1, 2),
    (2, -1),
    (2, 1),
];
/// Used for enumerating the eight file/row deltas reachable by a king.
///
/// Consumed by the shared movegen attack tables and jump generators as well
/// as the test-only legacy scans.
const KING_OFFSETS: [(i8, i8); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];
/// Used for tracing the four diagonal ray directions of bishops and queens.
///
/// Consumed by the shared movegen pin detection and the test-only legacy
/// generators.
const BISHOP_DIRECTIONS: [(i8, i8); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
/// Used for tracing the four orthogonal ray directions of rooks and queens.
///
/// Consumed by the shared movegen pin detection and the test-only legacy
/// generators.
const ROOK_DIRECTIONS: [(i8, i8); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
/// Used for tracing every ray direction in the same order as full queen move
/// generation.
///
/// Concatenates [`BISHOP_DIRECTIONS`] then [`ROOK_DIRECTIONS`]; the shared
/// movegen ray tables and the test-only legacy queen generators both walk
/// rays in this order.
const QUEEN_DIRECTIONS: [(i8, i8); 8] = [
    BISHOP_DIRECTIONS[0],
    BISHOP_DIRECTIONS[1],
    BISHOP_DIRECTIONS[2],
    BISHOP_DIRECTIONS[3],
    ROOK_DIRECTIONS[0],
    ROOK_DIRECTIONS[1],
    ROOK_DIRECTIONS[2],
    ROOK_DIRECTIONS[3],
];

/// Extra piece locations required to reverse a castling move.
///
/// Stored inside [`Undo`] only when the recorded move castled, so ordinary
/// moves carry no castle bookkeeping.
#[derive(Clone, Copy, Debug)]
struct CastleUndo {
    /// Used for restoring the rook value moved during castling.
    rook: Piece,
    /// Used for restoring the rook to its square before castling.
    rook_from: Square,
    /// Used for locating the rook square after castling.
    rook_to: Square,
    /// Used for locating the king square after castling.
    king_to: Square,
}

// A checker mask cannot include the king's own square.
const CHECKERS_UNKNOWN: u64 = u64::MAX;

/// Opaque state required to reverse one successful [`Position::make_move`].
///
/// An undo record belongs to the exact position and move that produced it. It
/// intentionally exposes only search-relevant facts; restoration is performed
/// by [`Position::unmake_move`].
///
/// All later real and null transitions must be undone first. Although this
/// value is [`Copy`], it carries no position identity or stack index: the API
/// cannot detect every stale, reused, or mismatched record. The caller owns
/// the stack and must restore any external history or evaluator state too.
#[derive(Clone, Copy, Debug)]
pub struct Undo {
    /// Cached attackers of the side-to-move king, or `CHECKERS_UNKNOWN`.
    checkers: u64,
    /// Placement keys saved so unmake does no bitboard mixing.
    structure_keys: [u64; 3],
    /// Used for restoring the original value of the piece that moved, before
    /// promotion if applicable.
    moved: Piece,
    /// Used for restoring the captured piece and its original square,
    /// including en-passant captures.
    captured: Option<(Piece, Square)>,
    /// Used for restoring the additional king and rook locations of a castle.
    castle: Option<CastleUndo>,
    /// Used for restoring the castling permissions active before the move.
    castling_rights: CastlingRights,
    /// Used for restoring the en-passant target present before the move.
    en_passant: Option<Square>,
    /// Double-push evidence for clients reconstructing the previous board.
    double_push_history: Option<Square>,
    /// Used for restoring the halfmove clock value before the move.
    halfmove_clock: u16,
    /// Used for restoring the fullmove number before the move.
    fullmove_number: u16,
}

/// Opaque state required to reverse one successful [`Position::make_null`].
///
/// A null-undo record belongs to the exact position that produced it;
/// restoration is performed by [`Position::unmake_null`].
/// All later real and null transitions must be undone first. The copyable
/// record carries no provenance check and owns no repetition-history boundary.
#[derive(Clone, Copy, Debug)]
pub struct NullUndo {
    /// Cached attackers of the side-to-move king, or `CHECKERS_UNKNOWN`.
    checkers: u64,
    /// Used for restoring the side to move before the null move.
    side_to_move: Color,
    /// Used for restoring the en-passant target before the null move expired
    /// it.
    en_passant: Option<Square>,
    /// Double-push evidence for clients reconstructing the previous board.
    double_push_history: Option<Square>,
    /// Used for restoring the halfmove clock retained across the null move.
    halfmove_clock: u16,
    /// Used for restoring the fullmove number retained across the null move.
    fullmove_number: u16,
}

impl Undo {
    /// Used for retrieving the piece value before it moved or promoted.
    ///
    /// # Returns
    ///
    /// The moving piece as it stood on its source square.
    pub fn moved_piece(self) -> Piece {
        self.moved
    }

    /// Used for retrieving the captured piece and its original square, if
    /// any.
    ///
    /// For en passant, the square differs from the move's destination.
    ///
    /// # Returns
    ///
    /// The captured piece and the square it stood on, or `None` when the
    /// move captured nothing.
    pub fn captured(self) -> Option<(Piece, Square)> {
        self.captured
    }

    /// Used for testing whether this record represents a castling move.
    ///
    /// # Returns
    ///
    /// `true` when castle-specific undo data was recorded.
    pub fn was_castle(self) -> bool {
        self.castle.is_some()
    }
}

/// A complete mutable orthodox or Chess960 position.
///
/// The mailbox, twelve piece bitboards, two color-occupancy masks, and cached
/// king squares always describe the same board. Construction is restricted to
/// validated FEN or the built-in start position; mutation is reversible through
/// [`Undo`] and [`NullUndo`].
///
/// This is one state snapshot, not a game: it owns neither move history nor
/// repetition counts, evaluator accumulators, or an undo stack. A clone copies
/// only this snapshot. Low-level [`Self::make_move`] also accepts pseudo-legal
/// moves that expose the mover's king, so synchronized storage does not itself
/// establish that a state arose through legal play.
///
/// Equality includes the clocks, the legally capturable en-passant target, and the variant.
/// A castling rook's square participates only while its right remains active.
#[derive(Clone)]
pub struct Position {
    /// Cached attackers of the side-to-move king, or `CHECKERS_UNKNOWN`.
    checkers: u64,
    /// Used for storing the twelve piece bitboards in white then black
    /// pawn-through-king order.
    pieces: [u64; 12],
    /// Used for mailbox lookup of per-square piece indices, with [`EMPTY`]
    /// marking vacant squares.
    board: [u8; 64],
    /// Used for the incrementally maintained piece-placement hash.
    ///
    /// [`Position::put`], [`Position::take`] and [`Position::relocate`]
    /// update this key by XOR.
    ///
    /// This covers piece placement only; side to move, castling and en passant
    /// are still folded in by `key`, because they are a handful of cheap words
    /// rather than a sixty-four iteration loop.
    piece_key: u64,
    /// Used for keying a pawn-structure cache.
    ///
    /// Incrementally maintained over **pawns only**. That is the exact input
    /// set of the terms a cache can hold: doubled and isolated penalties come
    /// from per-file pawn counts, and which pawns are passers is decided by
    /// intersecting the enemy pawn bitboard with a precomputed mask.
    ///
    /// Kings are deliberately excluded even though passer realization reads
    /// them. Folding them in would invalidate the entry on every king move,
    /// and in the endgames where this cache matters most the kings move
    /// constantly — the king-dependent geometry is cheap and is recomputed
    /// outside the cache instead.
    ///
    /// Every classical engine in the reference tree keeps one — Stockfish 11
    /// probes `Pawns::probe`, Ethereal a `PKTable` of
    /// `PKEntry { pkhash, passed, eval, safetyw, safetyb }`.
    ///
    /// What this key must **not** be used to cache is anything reading a
    /// non-pawn piece — most importantly whether a passer's front square is
    /// occupied, which any piece can decide. Stockfish computes that outside
    /// its pawn hash for the same reason.
    pawn_key: u64,
    /// Mixed placement keys for pawns and the non-pawns of each color.
    /// Completed real transitions replace only the changed contributions.
    structure_keys: [u64; 3],
    /// Used for caching aggregate occupancy for white and black.
    occupancy: [u64; 2],
    /// King squares, valid after FEN admission and between transitions.
    kings: [Square; 2],
    /// Used for tracking the player that must make the next real move.
    side_to_move: Color,
    /// Used for tracking the currently active castling permissions.
    castling_rights: CastlingRights,
    /// Used for recording castling-rook identity in white K/Q, black K/Q
    /// order.
    ///
    /// Entries remain as metadata after a right is lost. Only active entries
    /// participate in equality and [`Position::key`].
    castling_rooks: [Option<Square>; 4],
    /// Used for selecting Chess960 king-to-rook internal castling move
    /// notation.
    chess960: bool,
    /// Target of at least one legal en-passant capture.
    en_passant: Option<Square>,
    /// Double-push evidence for clients reconstructing the previous board.
    double_push_history: Option<Square>,
    /// Used for counting plies since a pawn move or capture, saturating at [`u16::MAX`].
    /// Search-only null moves leave it unchanged.
    halfmove_clock: u16,
    /// Used for storing the positive FEN move number, incremented after real black moves
    /// with saturation at [`u16::MAX`]. Null moves leave it unchanged.
    fullmove_number: u16,
}

impl PartialEq for Position {
    /// Compare the snapshot, including its synchronized board data and keys.
    /// Expired rook identities and double-push history are excluded.
    fn eq(&self, other: &Self) -> bool {
        let Self {
            checkers: _,
            pieces,
            board,
            piece_key,
            pawn_key,
            structure_keys,
            occupancy,
            kings,
            side_to_move,
            castling_rights,
            castling_rooks: _,
            chess960,
            en_passant,
            double_push_history: _,
            halfmove_clock,
            fullmove_number,
        } = self;

        *pieces == other.pieces
            && *board == other.board
            && *piece_key == other.piece_key
            && *pawn_key == other.pawn_key
            && *structure_keys == other.structure_keys
            && *occupancy == other.occupancy
            && *kings == other.kings
            && *side_to_move == other.side_to_move
            && *castling_rights == other.castling_rights
            && *chess960 == other.chess960
            && *en_passant == other.en_passant
            && *halfmove_clock == other.halfmove_clock
            && *fullmove_number == other.fullmove_number
            && CastlingRight::ALL
                .into_iter()
                .all(|right| self.castling_rook_square(right) == other.castling_rook_square(right))
    }
}

impl Eq for Position {}

impl Default for Position {
    /// Used for creating the orthodox initial position.
    ///
    /// # Returns
    ///
    /// The result of [`Position::start`].
    fn default() -> Self {
        Self::start()
    }
}

impl fmt::Debug for Position {
    /// Used for formatting the position through its canonical six-field FEN.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter
    ///
    /// # Returns
    ///
    /// The outcome of writing the single-field debug representation.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Position")
            .field("fen", &self.to_fen())
            .finish()
    }
}

impl Position {
    /// Used for creating the orthodox initial position.
    ///
    /// # Returns
    ///
    /// A fresh [`Position`] parsed from [`START_FEN`].
    ///
    /// # Panics
    ///
    /// Panics if the built-in starting FEN fails to parse, which cannot
    /// happen for the shipped constant.
    #[allow(clippy::expect_used)] // Invariant: START_FEN is a valid FEN constant.
    pub fn start() -> Self {
        Self::from_fen(START_FEN).expect("built-in starting FEN is valid")
    }

    /// Used for creating the starting position in the dialect a UCI session
    /// selected with `UCI_Chess960`.
    ///
    /// With `chess960` set this is Chess960 start position 518: the same board,
    /// with castles represented king-to-rook, as a Chess960 GUI sending
    /// `position startpos` expects.
    ///
    /// # Arguments
    ///
    /// * `chess960` - whether the session plays Chess960
    ///
    /// # Returns
    ///
    /// The starting position in the requested dialect.
    ///
    /// # Panics
    ///
    /// Panics if the built-in starting FEN fails to parse, which cannot
    /// happen for the shipped constant.
    #[must_use]
    #[allow(clippy::expect_used)] // Invariant: START_FEN is a valid FEN constant.
    pub fn start_in_variant(chess960: bool) -> Self {
        Self::from_fen_in_variant(START_FEN, chess960).expect("built-in starting FEN is valid")
    }

    /// Used for creating a synchronized but kingless board for staged FEN
    /// construction.
    ///
    /// # Returns
    ///
    /// A position with empty bitboards, an all-[`EMPTY`] mailbox, white to
    /// move, no castling rights, no en-passant target, and clocks `0 1`.
    fn empty() -> Self {
        Self {
            checkers: CHECKERS_UNKNOWN,
            pieces: [0; 12],
            board: [EMPTY; 64],
            piece_key: 0,
            pawn_key: 0,
            structure_keys: [0; 3],
            occupancy: [0; 2],
            kings: [Square::A8; 2],
            side_to_move: Color::White,
            castling_rights: CastlingRights::default(),
            castling_rooks: [None; 4],
            chess960: false,
            en_passant: None,
            double_push_history: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        }
    }

    /// Used for retrieving the player that must make the next move.
    #[inline]
    pub const fn side_to_move(&self) -> Color {
        self.side_to_move
    }

    /// Returns the skipped square if the side to move has a legal en-passant capture.
    #[inline]
    pub const fn en_passant_square(&self) -> Option<Square> {
        self.en_passant
    }

    /// Returns the double-push square available to FEN-history encoders.
    ///
    /// Strict FEN can supply evidence of the preceding move even when no
    /// capture is legal. Played moves retain the hint for an adjacent enemy
    /// pawn, and tolerant FEN discards repaired targets. This historical
    /// information is excluded from position equality and canonical FEN.
    #[must_use]
    pub const fn double_push_history_square(&self) -> Option<Square> {
        self.double_push_history
    }

    /// Used for retrieving the plies since a pawn move or capture, capped at [`u16::MAX`].
    ///
    /// Real pawn moves and captures reset it to zero; other real moves
    /// increment it with saturation. Null moves preserve it. Reading the
    /// counter does not adjudicate a draw or check whether mate takes priority.
    #[inline]
    pub const fn halfmove_clock(&self) -> u16 {
        self.halfmove_clock
    }

    /// Used for retrieving the positive FEN move number, capped at [`u16::MAX`].
    ///
    /// It increments after real black moves and stays unchanged on null moves.
    #[inline]
    pub const fn fullmove_number(&self) -> u16 {
        self.fullmove_number
    }

    /// Used for testing whether the position uses Chess960 castling
    /// semantics.
    #[inline]
    pub const fn is_chess960(&self) -> bool {
        self.chess960
    }

    /// Used for retrieving the piece occupying `square`, or `None` when it
    /// is empty.
    ///
    /// # Arguments
    ///
    /// * `square` - board square to inspect
    #[inline]
    pub fn piece_at(&self, square: Square) -> Option<Piece> {
        Piece::from_index(self.board[square.index() as usize])
    }

    /// Used for retrieving the bitboard occupied by one exact color-and-kind
    /// combination.
    ///
    /// # Arguments
    ///
    /// * `piece` - color-and-kind combination to look up
    #[inline]
    pub const fn piece_bitboard(&self, piece: Piece) -> u64 {
        self.pieces[piece.index()]
    }

    /// Used for retrieving all squares occupied by `color`.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose occupancy mask is requested
    #[inline]
    pub const fn color_occupancy(&self, color: Color) -> u64 {
        self.occupancy[color.index()]
    }

    /// Used for retrieving all occupied board squares of both colors.
    #[inline]
    pub const fn occupancy(&self) -> u64 {
        self.occupancy[0] | self.occupancy[1]
    }

    /// Used for testing whether material alone proves that no mating
    /// sequence exists.
    ///
    /// This conservative dead-position predicate recognizes bare kings, a
    /// lone bishop or knight, and bishop-only positions in which every bishop
    /// stays on the same square color. Pawns, rooks, queens, knights
    /// alongside other minors, or bishops spanning both square colors remain
    /// playable because material alone cannot rule out a legal mating
    /// sequence.
    ///
    /// # Returns
    ///
    /// `true` when the remaining material can never produce checkmate.
    #[must_use]
    pub fn is_insufficient_material(&self) -> bool {
        for color in [Color::White, Color::Black] {
            for kind in [PieceKind::Pawn, PieceKind::Rook, PieceKind::Queen] {
                if self.piece_bitboard(Piece::new(color, kind)) != 0 {
                    return false;
                }
            }
        }

        let white_knights = self.piece_bitboard(Piece::new(Color::White, PieceKind::Knight));
        let black_knights = self.piece_bitboard(Piece::new(Color::Black, PieceKind::Knight));
        let white_bishops = self.piece_bitboard(Piece::new(Color::White, PieceKind::Bishop));
        let black_bishops = self.piece_bitboard(Piece::new(Color::Black, PieceKind::Bishop));
        let minor_count =
            (white_knights | black_knights | white_bishops | black_bishops).count_ones();
        if minor_count <= 1 {
            return true;
        }
        if white_knights | black_knights != 0 {
            return false;
        }

        let mut bishops = white_bishops | black_bishops;
        let first_index = bishops.trailing_zeros();
        let first_color = ((first_index & 7) + (first_index >> 3)) & 1;
        while bishops != 0 {
            let index = bishops.trailing_zeros();
            if ((index & 7) + (index >> 3)) & 1 != first_color {
                return false;
            }
            bishops &= bishops - 1;
        }
        true
    }

    /// Used for retrieving the cached king square for `color`.
    ///
    /// FEN admission requires one king of each color, and transitions preserve both.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose king square is requested
    #[inline]
    pub const fn king_square(&self, color: Color) -> Square {
        self.kings[color.index()]
    }

    /// Used for placing a piece on an empty square while updating every
    /// board index.
    ///
    /// The mailbox, piece bitboard, color occupancy, cached king square, and
    /// incremental piece/pawn hashes are updated together. The caller must
    /// remove an existing piece before placing its replacement. The caller
    /// maintains the mixed structure keys at the complete transition boundary.
    ///
    /// # Arguments
    ///
    /// * `piece` - piece value to place
    /// * `square` - destination square, which must currently be empty
    ///
    /// # Panics
    ///
    /// In debug builds, asserts that the destination square is empty.
    fn put(&mut self, piece: Piece, square: Square) {
        debug_assert_eq!(self.board[square.index() as usize], EMPTY);
        self.piece_key ^= piece_square_key(piece, square);
        if piece.kind == PieceKind::Pawn {
            self.pawn_key ^= piece_square_key(piece, square);
        }
        #[allow(clippy::cast_possible_truncation)] // Piece indices are 0..12.
        let code = piece.index() as u8;
        self.board[square.index() as usize] = code;
        self.pieces[piece.index()] |= square.bit();
        self.occupancy[piece.color.index()] |= square.bit();
        if piece.kind == PieceKind::King {
            self.kings[piece.color.index()] = square;
        }
    }

    /// Move an unchanged piece between distinct squares after removing
    /// any victim. Both endpoints affect the same bitboards and keys.
    /// The caller maintains structure keys at the transition boundary.
    ///
    /// # Panics
    ///
    /// Panics if the source does not contain the expected piece. In
    /// debug builds, also checks that the destination is empty.
    #[inline]
    fn relocate(&mut self, piece: Piece, from: Square, to: Square) {
        let index = piece.index();
        assert_eq!(
            usize::from(self.board[from.index() as usize]),
            index,
            "expected piece on relocation source"
        );
        debug_assert_eq!(self.board[to.index() as usize], EMPTY);
        let changed = from.bit() | to.bit();
        self.pieces[index] ^= changed;
        self.occupancy[piece.color.index()] ^= changed;
        self.board[to.index() as usize] = self.board[from.index() as usize];
        self.board[from.index() as usize] = EMPTY;
        let delta = piece_square_key(piece, from) ^ piece_square_key(piece, to);
        self.piece_key ^= delta;
        if piece.kind == PieceKind::Pawn {
            self.pawn_key ^= delta;
        }
        if piece.kind == PieceKind::King {
            self.kings[piece.color.index()] = to;
        }
    }

    /// Used for removing and returning a piece while updating every board
    /// index.
    ///
    /// Updates the mailbox, piece bitboard, color occupancy and hashes. A
    /// removed king keeps its cached square until the same transition places
    /// it again. A transition must complete before querying king geometry.
    ///
    /// # Arguments
    ///
    /// * `square` - square to clear
    ///
    /// # Returns
    ///
    /// The removed piece, or `None` when the square was already empty.
    fn take(&mut self, square: Square) -> Option<Piece> {
        let piece = self.piece_at(square)?;
        self.piece_key ^= piece_square_key(piece, square);
        if piece.kind == PieceKind::Pawn {
            self.pawn_key ^= piece_square_key(piece, square);
        }
        self.board[square.index() as usize] = EMPTY;
        self.pieces[piece.index()] &= !square.bit();
        self.occupancy[piece.color.index()] &= !square.bit();
        Some(piece)
    }
}

impl Position {
    /// Used for retrieving the geometric attack mask produced by the piece
    /// on `square`.
    ///
    /// Pawn attacks are diagonal regardless of occupancy. Sliding attacks
    /// stop at, and include, the first occupied square, so friendly blockers
    /// remain represented as defended squares. Empty source squares return
    /// zero.
    ///
    /// # Arguments
    ///
    /// * `square` - source square whose piece is queried
    ///
    /// # Returns
    ///
    /// Bitboard of every square attacked by the occupying piece.
    pub fn attacks_from(&self, square: Square) -> u64 {
        movegen::attacks_from(self, square)
    }

    /// Used for retrieving geometric attacks when a typed-bitboard caller
    /// already knows the piece occupying `square`.
    ///
    /// The supplied piece must match the position's occupant. Debug builds
    /// verify that contract. Pawn attacks remain occupancy-independent while
    /// sliding attacks stop at, and include, the first occupied square.
    ///
    /// # Arguments
    ///
    /// * `square` - occupied source square to query
    /// * `piece` - piece known to occupy `square`
    ///
    /// # Returns
    ///
    /// Bitboard of every square attacked by the supplied occupying piece.
    #[inline]
    pub fn attacks_for_piece(&self, square: Square, piece: Piece) -> u64 {
        movegen::attacks_for_piece(self, square, piece)
    }

    /// Used for retrieving the pieces absolutely pinned against `color`'s king.
    ///
    /// A pinned piece cannot leave its ray without exposing the king, so its
    /// apparent mobility overstates what it can actually do. That is a
    /// *relational* fact -- it depends on the king and the enemy sliders, not
    /// on the piece's square -- which is why a per-square evaluation table
    /// cannot represent it at any weighting.
    ///
    /// This is the same set the legal-move generator computes and relies on,
    /// so its geometry is already proven by every perft fixture rather than by
    /// a separate oracle.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose pinned pieces are collected
    ///
    /// # Returns
    ///
    /// Bitboard of `color`'s absolutely pinned pieces; zero without a king.
    #[inline]
    #[must_use]
    pub fn absolute_pins(&self, color: Color) -> u64 {
        movegen::pinned_pieces(self, color)
    }

    /// Used for testing whether a color attacks a square under a supplied
    /// occupancy.
    ///
    /// Slider rays are traced through `occupancy` rather than the position's
    /// own, so a caller simulating a move can pass the post-move occupancy and
    /// see attackers that the departure discovers. That exactness is the point:
    /// a test against the current occupancy would miss a slider whose line the
    /// moving piece was blocking.
    ///
    /// # Arguments
    ///
    /// * `square` - square under test
    /// * `by` - attacking color
    /// * `occupancy` - full-board occupancy used for slider lookups
    ///
    /// # Returns
    ///
    /// `true` when any `by` piece attacks `square` under `occupancy`.
    #[inline]
    #[must_use]
    pub fn is_attacked_under(&self, square: Square, by: Color, occupancy: u64) -> bool {
        movegen::attackers_to_with(self, square, by, occupancy) != 0
    }

    /// Used for testing whether `square` is attacked by `by` in the current
    /// position.
    ///
    /// Friendly blockers still count as defended squares, while sliding rays
    /// end at the first occupied square.
    ///
    /// # Arguments
    ///
    /// * `square` - square being probed
    /// * `by` - attacking side
    ///
    /// # Returns
    ///
    /// `true` when at least one piece of `by` attacks `square`.
    #[cfg(test)]
    fn is_square_attacked(&self, square: Square, by: Color) -> bool {
        movegen::is_square_attacked(self, square, by)
    }

    /// Used for testing whether `color`'s king is attacked.
    ///
    /// A temporarily kingless internal construction state returns `false`.
    ///
    /// # Arguments
    ///
    /// * `color` - side whose king is examined
    ///
    /// # Returns
    ///
    /// `true` when the opposing side attacks the king's square.
    pub fn in_check(&self, color: Color) -> bool {
        if color == self.side_to_move && self.checkers != CHECKERS_UNKNOWN {
            return self.checkers != 0;
        }
        movegen::is_king_attacked(self, color)
    }

    /// Reports check on the side to move and saves its checker mask for
    /// subsequent check and legality queries. Make and undo track the mask
    /// with their respective board states.
    pub fn in_check_cached(&mut self) -> bool {
        self.checkers = self.side_to_move_checkers();
        self.checkers != 0
    }

    /// Reads the cached checker mask or computes it from the current board.
    fn side_to_move_checkers(&self) -> u64 {
        if self.checkers == CHECKERS_UNKNOWN {
            let color = self.side_to_move;
            movegen::attackers_to(self, self.king_square(color), color.opposite())
        } else {
            self.checkers
        }
    }

    /// Starts a side-to-move check and legality view for repeated queries on
    /// this position. The view borrows the board until its last use.
    #[must_use]
    pub fn check_info(&self) -> CheckInfo<'_> {
        CheckInfo::new(self)
    }

    /// Used for testing whether `mv` captures in this position, including en
    /// passant.
    ///
    /// Castling is never classified as a capture, including Chess960's
    /// internal king-to-rook encoding.
    ///
    /// # Arguments
    ///
    /// * `mv` - candidate move to classify
    ///
    /// # Returns
    ///
    /// `true` when the destination is occupied or the move is a pawn's
    /// en-passant capture; `false` for empty sources and castles.
    pub fn is_capture(&self, mv: Move) -> bool {
        if let Some(piece) = self.piece_at(mv.from()) {
            if self.castle_right_for_move(piece, mv.to()).is_some() {
                return false;
            }
            self.piece_at(mv.to()).is_some()
                || (piece.kind == PieceKind::Pawn
                    && Some(mv.to()) == self.en_passant
                    && mv.from().file() != mv.to().file())
        } else {
            false
        }
    }

    /// Used for generating legal captures and promotions for quiescence
    /// search.
    ///
    /// Quiet promotions are included because promotion materially changes
    /// the position even without a capture. The generator emits the same
    /// ordered subsequence that filtering [`Self::legal_moves`] would
    /// produce, without first constructing or validating ordinary quiet
    /// moves.
    ///
    /// # Returns
    ///
    /// The ordered list of legal tactical moves for the side to move.
    pub fn legal_tactical_moves(&self) -> Vec<Move> {
        movegen::legal_tactical_moves(self)
    }

    /// Clears and refills `out` with the ordered captures and promotions from
    /// [`Self::legal_tactical_moves`], retaining the caller's allocation.
    pub fn legal_tactical_moves_into(&self, out: &mut Vec<Move>) {
        self.check_info().legal_tactical_moves_into(out);
    }

    /// Clears and refills `out` with the ordered non-captures from
    /// [`Self::legal_moves`], excluding all promotions. Castling is quiet.
    pub fn legal_quiet_moves_into(&self, out: &mut Vec<Move>) {
        self.check_info().legal_quiet_moves_into(out);
    }

    /// Used for generating movement-correct moves that may expose the moving
    /// king.
    ///
    /// The result excludes friendly captures and king captures. Castling
    /// paths must be empty, but attacks on the king's source, transit, and
    /// destination are checked only by [`Self::legal_moves`].
    ///
    /// # Returns
    ///
    /// The ordered pseudo-legal move list for the side to move.
    pub fn pseudo_legal_moves(&self) -> Vec<Move> {
        movegen::pseudo_legal_moves(self)
    }

    /// Used for generating every legal move for the side to move.
    ///
    /// Output order is deterministic and follows the crate's
    /// piece-generation order; callers must not treat it as a strength-based
    /// move ordering.
    ///
    /// # Returns
    ///
    /// The complete ordered legal move list; empty for mate or stalemate.
    pub fn legal_moves(&self) -> Vec<Move> {
        movegen::legal_moves(self)
    }

    /// Tests whether one internally encoded move is legal without generating
    /// the move list. In Chess960, encode castling as a king move to the rook.
    #[must_use]
    pub fn is_legal(&self, mv: Move) -> bool {
        movegen::is_legal(self, mv)
    }

    /// Used for generating every legal move into a caller-owned buffer.
    ///
    /// Identical output to [`Self::legal_moves`], but the caller keeps the
    /// allocation across calls. A search visiting a million nodes a second
    /// otherwise pays a heap allocation and free per node purely to hand back
    /// a vector it discards immediately.
    ///
    /// # Arguments
    ///
    /// * `out` - buffer cleared and refilled with the legal moves
    pub fn legal_moves_into(&self, out: &mut Vec<Move>) {
        self.check_info().legal_moves_into(out);
    }

    /// Used for testing whether the side to move has any legal move at all.
    ///
    /// This answers the mate-or-stalemate question that search asks on its
    /// hottest exits, where building the move list only to measure its length
    /// discards every move it just generated. The result equals
    /// `!self.legal_moves().is_empty()` exactly, so it is a drop-in
    /// replacement wherever emptiness is the only thing consulted.
    ///
    /// # Returns
    ///
    /// `true` when at least one legal move exists; `false` for mate or
    /// stalemate.
    #[must_use]
    pub fn has_legal_move(&self) -> bool {
        self.check_info().has_legal_move()
    }

    /// Used for testing whether `mv` is an en-passant capture by `moving`.
    ///
    /// En passant always receives a full legality probe because removing a
    /// pawn from a square other than the destination can uncover a rook or
    /// bishop ray.
    ///
    /// # Arguments
    ///
    /// * `moving` - piece on the move's source square
    /// * `mv` - candidate move to classify
    ///
    /// # Returns
    ///
    /// `true` for a diagonal pawn move onto the empty en-passant target.
    fn is_en_passant_move(&self, moving: Piece, mv: Move) -> bool {
        moving.kind == PieceKind::Pawn
            && Some(mv.to()) == self.en_passant
            && self.piece_at(mv.to()).is_none()
            && mv.from().file() != mv.to().file()
    }

    /// Used for applying a pseudo-legal move and returning exact undo data.
    ///
    /// `mv` must be movement-correct for this exact position, normally from
    /// [`Self::pseudo_legal_moves`], [`Self::legal_moves`], or
    /// [`Self::parse_uci_move`]. This transition checks source ownership,
    /// promotion and capture metadata, and a recognized castle's rook and
    /// final squares. It does not check ordinary piece geometry, traversed
    /// squares, castling transit attacks, or the mover's resulting king safety.
    /// Success alone is therefore not a legality test.
    ///
    /// Success updates the board indexes and piece/pawn hashes, strips lost
    /// castling rights, replaces en-passant metadata, updates the saturating
    /// clocks, and flips the side to move. It changes no caller-owned history
    /// or evaluator state. Pass the returned record and the same move to
    /// [`Self::unmake_move`] after undoing every later real or null transition.
    ///
    /// # Arguments
    ///
    /// * `mv` - pseudo-legal move in the internal encoding
    ///
    /// # Returns
    ///
    /// The [`Undo`] record required to reverse this exact transition.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when the source is empty, the piece is not
    /// owned by the side to move, promotion or capture metadata is
    /// inconsistent, or a recognized castle's rook/final squares are invalid.
    /// All fallible checks precede mutation: an `Err` leaves every position
    /// field unchanged and creates no outstanding undo obligation. Violating
    /// the movement precondition is not guaranteed to produce an error.
    pub fn make_move(&mut self, mv: Move) -> Result<Undo, CoreError> {
        transition::make_move(self, mv)
    }

    /// Used for reversing the corresponding successful [`Self::make_move`]
    /// call.
    ///
    /// `mv` and `undo` must be the exact pair produced for the current
    /// position, and all later real and null moves must be unwound first.
    /// With that precondition, all stored fields are restored, including the
    /// incremental hashes, clocks, and special-move metadata. External history
    /// and evaluator state are the caller's responsibility.
    ///
    /// This infallible API does not validate token provenance. An incompatible
    /// pair can corrupt state without panicking; a panic is not a rejection
    /// mechanism and need not leave the position unchanged.
    ///
    /// # Arguments
    ///
    /// * `mv` - move originally passed to [`Self::make_move`]
    /// * `undo` - record returned by that same call
    ///
    /// # Panics
    ///
    /// Panics in any build when incompatible or out-of-order undo data
    /// leaves a recorded square empty or an ordinary move's destination
    /// occupied by a different piece. Debug builds also check the board
    /// indexes during restoration.
    pub fn unmake_move(&mut self, mv: Move, undo: Undo) {
        transition::unmake_move(self, mv, undo);
    }

    /// Used for applying a reversible search-only null move.
    ///
    /// Castling and clocks remain unchanged; en-passant expires and the side
    /// toggles. A null move while checked is rejected because null-move
    /// pruning is unsound there.
    /// All board indexes, piece/pawn hashes, rook identities, and the variant
    /// flag are unchanged. The core neither stores a null marker nor updates
    /// repetition history: search must prevent repetition scans from crossing
    /// the active null boundary and restore that boundary when unwinding.
    ///
    /// # Returns
    ///
    /// The [`NullUndo`] record required to reverse this transition.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when the side to move is in check, leaving every
    /// field unchanged. Other search eligibility checks belong to the caller.
    pub fn make_null(&mut self) -> Result<NullUndo, CoreError> {
        transition::make_null(self)
    }

    /// Used for restoring a corresponding successful [`Self::make_null`]
    /// call exactly.
    ///
    /// The record must belong to this state after every subsequent real or
    /// null transition has been undone. This method restores the saved side,
    /// en-passant target, and clocks without checking provenance; it cannot
    /// repair an outstanding real move or restore caller-owned history.
    ///
    /// # Arguments
    ///
    /// * `undo` - record returned by the matching [`Self::make_null`] call
    pub fn unmake_null(&mut self, undo: NullUndo) {
        transition::unmake_null(self, undo);
    }
}

#[cfg(test)]
mod attack_tests;
#[cfg(test)]
mod castling_rights_tests;
#[cfg(test)]
mod oracle;
