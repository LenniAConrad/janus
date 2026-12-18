//! CRTK-compatible board and attention-policy encoding for BT4 networks.
//!
//! The routines in this module reproduce the Java BT4 encoder's observable
//! `CLASSICAL_112` layout: channel-major inputs in side-to-move perspective
//! and the 1,858-entry attention policy gather.
//! Castling policy uses LCZero's king-to-rook convention, matching the corrected
//! Java path for orthodox and Chess960 positions. This is compatibility with
//! ChessRTK's documented experimental BT4 path, not a claim of bit-exact
//! compatibility with every upstream LCZero input-history mode.
//!
//! Janus stores squares from `a8 = 0`, while the neural representation uses
//! `a1 = 0`. The board and policy encoders share that conversion.

use janus_core::{CastlingRight, Color, Move, Piece, PieceKind, Position, Square};
use std::fmt;

/// Used for sizing the piece and repetition planes reserved for one
/// historical board.
///
/// Each history slot holds twelve piece planes plus one repetition plane;
/// this encoder writes only the piece planes and leaves every repetition
/// plane zero.
pub const PLANES_PER_BOARD: usize = 13;
/// Used for counting the historical board slots consumed by the 112-plane
/// input format.
pub use crate::POLICY_VALUE_HISTORY as HISTORY;
/// Used for locating the first auxiliary channel after the eight historical
/// boards.
///
/// Equal to [`PLANES_PER_BOARD`] times [`HISTORY`].
pub const AUX_BASE: usize = PLANES_PER_BOARD * HISTORY;
/// Used for counting the total number of input feature channels.
pub const INPUT_CHANNELS: usize = 112;
/// Used for counting the square tokens in a chess board.
pub const TOKENS: usize = 64;
/// Used for sizing one channel-major encoded position in scalar values.
///
/// Equal to [`INPUT_CHANNELS`] times [`TOKENS`].
pub const INPUT_VALUES: usize = INPUT_CHANNELS * TOKENS;
/// Used for counting the direct from-square/to-square attention logits.
///
/// Equal to [`TOKENS`] squared.
#[cfg(feature = "bt4")]
pub const FROM_TO_POLICY_SIZE: usize = TOKENS * TOKENS;
/// Used for counting the internal policy planes, including three non-knight
/// promotion groups.
#[cfg(feature = "bt4")]
pub const INTERNAL_POLICY_PLANES: usize = 67;
/// Used for counting the logits emitted by the uncompressed attention policy
/// head.
///
/// Equal to [`INTERNAL_POLICY_PLANES`] times [`TOKENS`].
#[cfg(feature = "bt4")]
pub const INTERNAL_POLICY_SIZE: usize = INTERNAL_POLICY_PLANES * TOKENS;
/// Used for counting the geometrically valid logits in the compressed
/// attention policy.
#[cfg(feature = "bt4")]
pub const POLICY_SIZE: usize = 1_858;

/// A complete channel-major `CLASSICAL_112` input.
#[derive(Clone, Debug, PartialEq)]
pub struct Bt4EncodedInput {
    /// Used for storing the channel-major `[112][64]` feature values.
    planes: Vec<f32>,
}

impl Bt4EncodedInput {
    /// Used for borrowing the channel-major `[112][64]` input values.
    ///
    /// # Returns
    ///
    /// Slice of exactly [`INPUT_VALUES`] feature values.
    #[must_use]
    pub fn planes(&self) -> &[f32] {
        &self.planes
    }
}

/// Invalid input supplied to a BT4 encoding or policy-gather operation.
///
/// Every validation failure is reported through this enum so callers can
/// distinguish an empty history from a wrongly sized tensor or workspace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Bt4EncodingError {
    /// Used for reporting that the position history did not contain a current
    /// position.
    EmptyHistory,
    /// Used for reporting that a caller-provided tensor or workspace had the
    /// wrong exact length.
    LengthMismatch {
        /// Used for naming the tensor or workspace being validated.
        role: &'static str,
        /// Used for recording the required number of scalar values.
        expected: usize,
        /// Used for recording the number of values supplied by the caller.
        actual: usize,
    },
}

impl fmt::Display for Bt4EncodingError {
    /// Used for writing a stable, context-rich validation diagnostic.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter
    ///
    /// # Returns
    ///
    /// Propagated formatter result.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyHistory => formatter.write_str("BT4 position history is empty"),
            Self::LengthMismatch {
                role,
                expected,
                actual,
            } => write!(
                formatter,
                "BT4 {role} length is {actual}; expected {expected}"
            ),
        }
    }
}

impl std::error::Error for Bt4EncodingError {}

/// Used for encoding one position in the `CLASSICAL_112` format.
///
/// Since no earlier positions are supplied, the current placement is repeated
/// in all eight history slots, matching the Java single-position API.
///
/// # Arguments
///
/// * `position` - current position to encode
///
/// # Returns
///
/// The channel-major planes for this input.
#[must_use]
pub fn encode_position(position: &Position) -> Bt4EncodedInput {
    let mut planes = vec![0.0; INPUT_VALUES];
    encode_nonempty_history_into(std::slice::from_ref(position), &mut planes);
    Bt4EncodedInput { planes }
}

/// Used for encoding one FEN-derived position with LC0's known en-passant
/// predecessor.
///
/// A geometrically valid FEN en-passant target identifies the preceding
/// double pawn push even if no legal capture exists. Slot zero stores the
/// current board and all older missing slots restore that pawn to its source
/// square. Without that history, missing slots use the repeated-position
/// fallback from [`encode_position`].
///
/// This API is separate so explicit Java-compatible histories and existing
/// single-position callers do not silently change representation.
///
/// # Arguments
///
/// * `position` - current FEN-derived position to encode
///
/// # Returns
///
/// The channel-major planes for this input.
#[must_use]
pub fn encode_lc0_fen_position(position: &Position) -> Bt4EncodedInput {
    let mut input = encode_position(position);
    reconstruct_fen_en_passant_history(position, position.side_to_move(), 1, &mut input.planes);
    input
}

/// Used for encoding positions ordered from oldest to current.
///
/// When fewer than eight positions are supplied, the oldest available
/// placement is reused for the missing history slots. Every slot is oriented
/// from the current position's side-to-move perspective.
///
/// # Arguments
///
/// * `history_oldest_to_newest` - positions with the current one last
///
/// # Returns
///
/// The channel-major planes for this input.
///
/// # Errors
///
/// Returns [`Bt4EncodingError::EmptyHistory`] when no current position exists.
pub fn encode_history(
    history_oldest_to_newest: &[Position],
) -> Result<Bt4EncodedInput, Bt4EncodingError> {
    if history_oldest_to_newest.is_empty() {
        return Err(Bt4EncodingError::EmptyHistory);
    }
    let mut planes = vec![0.0; INPUT_VALUES];
    encode_nonempty_history_into(history_oldest_to_newest, &mut planes);
    Ok(Bt4EncodedInput { planes })
}

/// Used for writing one repeated-position encoding into an existing
/// workspace.
///
/// The exact-size destination permits allocation-free evaluator calls.
///
/// # Arguments
///
/// * `position` - current position to encode
/// * `planes` - destination workspace of exactly [`INPUT_VALUES`] values
///
/// # Errors
///
/// Returns [`Bt4EncodingError::LengthMismatch`] unless `planes` contains
/// exactly [`INPUT_VALUES`] elements.
pub fn encode_position_into(
    position: &Position,
    planes: &mut [f32],
) -> Result<(), Bt4EncodingError> {
    validate_length("input workspace", planes.len(), INPUT_VALUES)?;
    encode_nonempty_history_into(std::slice::from_ref(position), planes);
    Ok(())
}

/// Used for writing FEN-derived input with LC0's en-passant predecessor
/// reconstruction.
///
/// This is the allocation-free counterpart to [`encode_lc0_fen_position`].
///
/// # Arguments
///
/// * `position` - current FEN-derived position to encode
/// * `planes` - destination workspace of exactly [`INPUT_VALUES`] values
///
/// # Errors
///
/// Returns [`Bt4EncodingError::LengthMismatch`] unless `planes` contains
/// exactly [`INPUT_VALUES`] elements.
pub fn encode_lc0_fen_position_into(
    position: &Position,
    planes: &mut [f32],
) -> Result<(), Bt4EncodingError> {
    encode_fen_history_into(std::slice::from_ref(position), planes)
}

/// Encodes a search history and reconstructs only missing slots before its oldest
/// position when that position records a double pawn push.
///
/// Returns an error for an empty history or a workspace of the wrong length.
pub(crate) fn encode_fen_history_into(
    history: &[Position],
    planes: &mut [f32],
) -> Result<(), Bt4EncodingError> {
    encode_history_into(history, planes)?;
    if history.len() < HISTORY {
        if let (Some(oldest), Some(current)) = (history.first(), history.last()) {
            reconstruct_fen_en_passant_history(
                oldest,
                current.side_to_move(),
                history.len(),
                planes,
            );
        }
    }
    Ok(())
}

/// Used for writing an oldest-to-current position history into an existing
/// workspace.
///
/// This is the allocation-free counterpart to [`encode_history`], sharing its
/// padding and perspective rules.
///
/// # Arguments
///
/// * `history_oldest_to_newest` - positions with the current one last
/// * `planes` - destination workspace of exactly [`INPUT_VALUES`] values
///
/// # Errors
///
/// Returns an error for an empty history or unless `planes` contains exactly
/// [`INPUT_VALUES`] elements.
pub fn encode_history_into(
    history_oldest_to_newest: &[Position],
    planes: &mut [f32],
) -> Result<(), Bt4EncodingError> {
    if history_oldest_to_newest.is_empty() {
        return Err(Bt4EncodingError::EmptyHistory);
    }
    validate_length("input workspace", planes.len(), INPUT_VALUES)?;
    encode_nonempty_history_into(history_oldest_to_newest, planes);
    Ok(())
}

/// Used for computing the uncompressed attention-policy index for `mv`.
///
/// Ordinary moves and knight promotions use the `64 * 64` from/to matrix.
/// Queen, rook, and bishop promotions use the final three groups, in that
/// order. This is the upstream `LCZero` attention layout and the corrected
/// `ChessRTK` Java promotion layout.
///
/// # Arguments
///
/// * `position` - position the move belongs to
/// * `mv` - move to map into the attention layout
///
/// # Returns
///
/// Index into the internal `[67][64]` policy tensor, or `None` when the move
/// geometry has no attention representation.
#[must_use]
#[cfg(feature = "bt4")]
pub fn internal_policy_index(position: &Position, mv: Move) -> Option<usize> {
    let from = perspective_square(position, mv.from());
    let to = perspective_square(position, policy_destination(position, mv));

    if let Some(promotion) = mv.promotion() {
        if promotion != PieceKind::Knight {
            let promotion_index = match promotion {
                PieceKind::Queen => 0,
                PieceKind::Rook => 1,
                PieceKind::Bishop => 2,
                PieceKind::Pawn | PieceKind::Knight | PieceKind::King => return None,
            };
            let from_file = from & 7;
            let from_rank = from >> 3;
            let to_file = to & 7;
            let to_rank = to >> 3;
            if from_rank != 6 || to_rank != 7 || absolute_difference(from_file, to_file) > 1 {
                return None;
            }
            return Some(FROM_TO_POLICY_SIZE + from_file * 24 + to_file * 3 + promotion_index);
        }
    }

    if from == to || !is_queen_like_or_knight(from, to) {
        return None;
    }
    Some(from * TOKENS + to)
}

/// Used for extracting legal move logits directly from the internal attention
/// tensor.
///
/// MCTS reads legal logits directly from the internal tensor.
///
/// # Arguments
///
/// * `position` - position the moves belong to
/// * `legal_moves` - moves whose logits should be extracted
/// * `internal_logits` - uncompressed policy tensor of exactly
///   [`INTERNAL_POLICY_SIZE`] values
///
/// # Returns
///
/// Move/logit pairs in the order of `legal_moves`.
///
/// # Errors
///
/// Returns an error unless `internal_logits` has [`INTERNAL_POLICY_SIZE`]
/// values.
#[cfg(feature = "bt4")]
pub fn gather_legal_internal_logits(
    position: &Position,
    legal_moves: &[Move],
    internal_logits: &[f32],
) -> Result<Vec<(Move, f32)>, Bt4EncodingError> {
    validate_length(
        "internal policy tensor",
        internal_logits.len(),
        INTERNAL_POLICY_SIZE,
    )?;
    let mut output = Vec::with_capacity(legal_moves.len());
    for &mv in legal_moves {
        if let Some(index) = internal_policy_index(position, mv) {
            output.push((mv, internal_logits[index]));
        }
    }
    Ok(output)
}

/// Used for borrowing the immutable internal-to-compressed policy gather
/// table.
///
/// Negative entries are geometrically invalid; every non-negative entry is a
/// unique index in `0..POLICY_SIZE`.
///
/// # Returns
///
/// Reference to the compile-time `COMPRESSED_BY_INTERNAL` map.
#[must_use]
#[cfg(feature = "bt4")]
pub const fn compressed_by_internal_map() -> &'static [i16; INTERNAL_POLICY_SIZE] {
    &COMPRESSED_BY_INTERNAL
}

/// Used for encoding a known non-empty history after public validation.
///
/// The destination is zeroed, the eight history slots are filled newest-first
/// starting from the current position (reusing the oldest placement for
/// missing slots), and the auxiliary planes are written for the current
/// position.
///
/// # Arguments
///
/// * `history_oldest_to_newest` - non-empty positions with the current one
///   last
/// * `planes` - destination workspace of exactly [`INPUT_VALUES`] values
///
/// # Panics
///
/// Panics when the history is empty or `planes` is too short to hold
/// [`INPUT_VALUES`] values; debug builds additionally assert both conditions
/// up front. Public callers validate them first.
fn encode_nonempty_history_into(history_oldest_to_newest: &[Position], planes: &mut [f32]) {
    debug_assert!(!history_oldest_to_newest.is_empty());
    debug_assert_eq!(planes.len(), INPUT_VALUES);
    planes.fill(0.0);
    #[allow(clippy::expect_used)] // Invariant: Non-empty BT4 history has a current position.
    let current = history_oldest_to_newest
        .last()
        .expect("non-empty BT4 history has a current position");
    let black_to_move = current.side_to_move() == Color::Black;
    for slot in 0..HISTORY {
        let history_index = history_oldest_to_newest.len().saturating_sub(slot + 1);
        let historical = &history_oldest_to_newest[history_index];
        let perspective = to_side_perspective(collect_plane_bits(historical), black_to_move);
        write_history_slot(planes, slot, &perspective);
    }
    write_aux_planes(planes, current, black_to_move);
}

/// Used for rewriting missing slots using the double pawn push encoded by a
/// FEN target.
///
/// If the oldest position records a double pawn push, each missing slot's
/// pawn plane moves the pushed pawn back to its source square.
///
/// # Arguments
///
/// * `oldest` - oldest supplied position with possible double-push history
/// * `current_side` - perspective shared by every slot
/// * `first_missing` - first slot older than the supplied history
/// * `planes` - workspace of exactly [`INPUT_VALUES`] values already holding
///   the repeated-position encoding
///
/// # Panics
///
/// Panics in debug builds when the perspective en-passant square falls
/// outside the sixth-rank index window `40..48`.
fn reconstruct_fen_en_passant_history(
    oldest: &Position,
    current_side: Color,
    first_missing: usize,
    planes: &mut [f32],
) {
    let Some(en_passant) = oldest.double_push_history_square() else {
        return;
    };
    // Find the precursor from the target's own perspective, then orient the
    // reconstructed pawn plane from the current position like every real slot.
    let oldest_black = oldest.side_to_move() == Color::Black;
    let perspective = to_side_perspective(collect_plane_bits(oldest), oldest_black);
    // `perspective_square_bit` sets exactly one bit, so the lowest set bit is
    // the en-passant token index.
    let Some(en_passant_token) =
        Square::lowest_in(perspective_square_bit(en_passant, oldest_black))
    else {
        return;
    };
    let en_passant_index = usize::from(en_passant_token.index());
    debug_assert!((40..48).contains(&en_passant_index));
    let destination = 1_u64 << (en_passant_index - 8);
    let source = 1_u64 << (en_passant_index + 8);
    let predecessor_pawns = (perspective[6 + PieceKind::Pawn.index()] & !destination) | source;
    let reverse = current_side != oldest.side_to_move();
    let predecessor_pawns = if reverse {
        predecessor_pawns.swap_bytes()
    } else {
        predecessor_pawns
    };
    let pawn_plane = if reverse { 0 } else { 6 } + PieceKind::Pawn.index();
    for slot in first_missing..HISTORY {
        let plane = slot * PLANES_PER_BOARD + pawn_plane;
        fill_plane(planes, plane, 0.0);
        write_bits(planes, plane, predecessor_pawns);
    }
}

/// Used for converting Janus piece bitboards to a1-origin neural plane
/// coordinates.
///
/// Janus stores `a8 = 0`, so each bitboard is byte-swapped into the `a1 = 0`
/// orientation expected by the network planes.
///
/// # Arguments
///
/// * `position` - position whose piece bitboards are collected
///
/// # Returns
///
/// Twelve a1-origin bitboards indexed by [`Piece::index`], White pieces
/// first.
fn collect_plane_bits(position: &Position) -> [u64; 12] {
    let mut bits = [0_u64; 12];
    for color in [Color::White, Color::Black] {
        for kind in PieceKind::ALL {
            let piece = Piece::new(color, kind);
            bits[piece.index()] = position.piece_bitboard(piece).swap_bytes();
        }
    }
    bits
}

/// Used for swapping colors and ranks when Black owns the current
/// perspective.
///
/// White-to-move input passes through unchanged; for Black, the two color
/// groups exchange places and every bitboard is rank-mirrored so the side to
/// move always plays "up" the board.
///
/// # Arguments
///
/// * `bits` - twelve a1-origin piece bitboards, White pieces first
/// * `black_to_move` - whether Black owns the current perspective
///
/// # Returns
///
/// Perspective-oriented bitboards with side-to-move pieces in the first six
/// slots.
fn to_side_perspective(bits: [u64; 12], black_to_move: bool) -> [u64; 12] {
    if !black_to_move {
        return bits;
    }
    let mut output = [0_u64; 12];
    for piece in 0..6 {
        output[piece] = bits[6 + piece].swap_bytes();
        output[6 + piece] = bits[piece].swap_bytes();
    }
    output
}

/// Used for writing the twelve piece planes of one historical slot.
///
/// # Arguments
///
/// * `planes` - destination channel-major workspace
/// * `slot` - history slot index, 0 being the current position
/// * `bits` - perspective-oriented piece bitboards for the slot
fn write_history_slot(planes: &mut [f32], slot: usize, bits: &[u64; 12]) {
    let base = slot * PLANES_PER_BOARD;
    for (piece, &piece_bits) in bits.iter().enumerate() {
        write_bits(planes, base + piece, piece_bits);
    }
}

/// Writes castling rights, side to move, raw halfmove clock and the constant plane.
fn write_aux_planes(planes: &mut [f32], position: &Position, black_to_move: bool) {
    write_classical_castling_planes(planes, position, black_to_move);
    if black_to_move {
        fill_plane(planes, AUX_BASE + 4, 1.0);
    }
    fill_plane(planes, AUX_BASE + 5, f32::from(position.halfmove_clock()));
    fill_plane(planes, AUX_BASE + 7, 1.0);
}

/// Used for writing four constant castling-right planes from side-to-move
/// perspective.
///
/// The plane order is our queenside, our kingside, their queenside, their
/// kingside; each granted right fills its whole plane with ones.
///
/// # Arguments
///
/// * `planes` - destination channel-major workspace
/// * `position` - current position supplying the castling rights
/// * `black_to_move` - whether Black owns the current perspective
fn write_classical_castling_planes(planes: &mut [f32], position: &Position, black_to_move: bool) {
    let ours = if black_to_move {
        Color::Black
    } else {
        Color::White
    };
    let theirs = ours.opposite();
    let rights = position.castling_rights();
    for (plane, right) in [
        (AUX_BASE, CastlingRight::for_side(ours, false)),
        (AUX_BASE + 1, CastlingRight::for_side(ours, true)),
        (AUX_BASE + 2, CastlingRight::for_side(theirs, false)),
        (AUX_BASE + 3, CastlingRight::for_side(theirs, true)),
    ] {
        if rights.contains(right) {
            fill_plane(planes, plane, 1.0);
        }
    }
}

/// Used for converting one core square to an a1-origin side-to-move plane
/// bit.
///
/// Janus squares are a8-origin, so the White perspective byte-swaps the
/// square bit while the Black perspective uses it directly.
///
/// # Arguments
///
/// * `square` - core square to convert
/// * `black_to_move` - whether Black owns the current perspective
///
/// # Returns
///
/// Single-bit bitboard in perspective plane coordinates.
fn perspective_square_bit(square: Square, black_to_move: bool) -> u64 {
    if black_to_move {
        square.bit()
    } else {
        square.bit().swap_bytes()
    }
}

/// Used for converting one core square to an a1-origin side-to-move token
/// index.
///
/// # Arguments
///
/// * `position` - position supplying the side to move
/// * `square` - core square to convert
///
/// # Returns
///
/// Token index in `0..TOKENS` from the side-to-move perspective.
#[cfg(feature = "bt4")]
fn perspective_square(position: &Position, square: Square) -> usize {
    let file = usize::from(square.file());
    let white_rank = usize::from(square.rank() - 1);
    let rank = if position.side_to_move() == Color::Black {
        7 - white_rank
    } else {
        white_rank
    };
    rank * 8 + file
}

/// Used for converting an internally encoded castle to the neural policy
/// destination.
///
/// `LCZero` policy always represents castling as king-to-participating-rook.
/// Janus uses king-to-c/g for orthodox chess and king-to-rook for Chess960, so
/// only the orthodox form requires translation.
///
/// # Arguments
///
/// * `position` - position the move belongs to
/// * `mv` - move whose policy destination is requested
///
/// # Returns
///
/// The participating rook square for a recognized castle, otherwise the
/// move's ordinary destination.
pub(crate) fn policy_destination(position: &Position, mv: Move) -> Square {
    let Some(piece) = position.piece_at(mv.from()) else {
        return mv.to();
    };
    if piece.kind != PieceKind::King || piece.color != position.side_to_move() {
        return mv.to();
    }
    for kingside in [true, false] {
        let right = CastlingRight::for_side(piece.color, kingside);
        let Some(rook) = position.castling_rook_square(right) else {
            continue;
        };
        let internal_target = if position.is_chess960() {
            rook
        } else {
            Position::castle_king_target(piece.color, kingside)
        };
        if mv.to() == internal_target {
            return rook;
        }
    }
    mv.to()
}

/// Used for writing set bits into one channel-major plane.
///
/// # Arguments
///
/// * `planes` - destination channel-major workspace
/// * `plane` - channel index receiving the bits
/// * `bits` - a1-origin bitboard whose set squares become `1.0`
///
/// # Panics
///
/// Panics when `plane` addresses values beyond the end of `planes`.
fn write_bits(planes: &mut [f32], plane: usize, bits: u64) {
    let base = plane * TOKENS;
    // Only the bit index is read: it is the token index of this a1-origin
    // layout, which `Square` merely transports.
    for token in Square::in_bitboard(bits) {
        planes[base + usize::from(token.index())] = 1.0;
    }
}

/// Used for filling one channel-major plane with a scalar feature.
///
/// # Arguments
///
/// * `planes` - destination channel-major workspace
/// * `plane` - channel index to fill
/// * `value` - scalar written to all 64 squares of the plane
///
/// # Panics
///
/// Panics when `plane` addresses values beyond the end of `planes`.
fn fill_plane(planes: &mut [f32], plane: usize, value: f32) {
    let start = plane * TOKENS;
    planes[start..start + TOKENS].fill(value);
}

/// Used for validating one exact tensor or workspace length.
///
/// # Arguments
///
/// * `role` - stable name of the tensor or workspace being validated
/// * `actual` - number of values supplied by the caller
/// * `expected` - required number of values
///
/// # Errors
///
/// Returns [`Bt4EncodingError::LengthMismatch`] when the lengths differ.
fn validate_length(
    role: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), Bt4EncodingError> {
    if actual == expected {
        Ok(())
    } else {
        Err(Bt4EncodingError::LengthMismatch {
            role,
            expected,
            actual,
        })
    }
}

/// Used for computing the unsigned distance between two board coordinates.
///
/// # Arguments
///
/// * `left` - first coordinate
/// * `right` - second coordinate
///
/// # Returns
///
/// Absolute difference of the coordinates.
#[cfg(feature = "bt4")]
const fn absolute_difference(left: usize, right: usize) -> usize {
    left.abs_diff(right)
}

/// Used for reporting whether one from/to pair is represented by attention
/// geometry.
///
/// The attention policy covers queen-like moves (same file, same rank, or
/// same diagonal) and knight jumps; every other pair has no logit.
///
/// # Arguments
///
/// * `from` - source token index
/// * `to` - destination token index
///
/// # Returns
///
/// `true` when the pair is queen-like or a knight jump.
#[cfg(feature = "bt4")]
const fn is_queen_like_or_knight(from: usize, to: usize) -> bool {
    let file_difference = absolute_difference(from & 7, to & 7);
    let rank_difference = absolute_difference(from >> 3, to >> 3);
    file_difference == 0
        || rank_difference == 0
        || file_difference == rank_difference
        || (file_difference == 1 && rank_difference == 2)
        || (file_difference == 2 && rank_difference == 1)
}

/// Used for building the immutable geometric attention-policy gather map.
///
/// Valid from/to pairs are numbered first in row-major order, followed by the
/// queen, rook, and bishop promotion groups for each legal from-file/to-file
/// pair; unrepresented entries stay `-1`. The final counter equals
/// [`POLICY_SIZE`].
///
/// # Returns
///
/// Complete internal-to-compressed index map.
#[cfg(feature = "bt4")]
const fn build_compressed_by_internal() -> [i16; INTERNAL_POLICY_SIZE] {
    let mut map = [-1_i16; INTERNAL_POLICY_SIZE];
    let mut next = 0_i16;
    let mut from = 0;
    while from < TOKENS {
        let mut to = 0;
        while to < TOKENS {
            if from != to && is_queen_like_or_knight(from, to) {
                map[from * TOKENS + to] = next;
                next += 1;
            }
            to += 1;
        }
        from += 1;
    }
    let mut from_file = 0;
    while from_file < 8 {
        let minimum_to = if from_file == 0 { 0 } else { from_file - 1 };
        let maximum_to = if from_file == 7 { 7 } else { from_file + 1 };
        let mut to_file = minimum_to;
        while to_file <= maximum_to {
            let mut promotion = 0;
            while promotion < 3 {
                map[FROM_TO_POLICY_SIZE + from_file * 24 + to_file * 3 + promotion] = next;
                next += 1;
                promotion += 1;
            }
            to_file += 1;
        }
        from_file += 1;
    }
    map
}

/// Used for mapping uncompressed attention logits to compressed policy
/// indices at compile time.
///
/// Negative entries mark geometrically invalid logits; the table is built by
/// [`build_compressed_by_internal`] and exposed through
/// [`compressed_by_internal_map`].
#[cfg(feature = "bt4")]
const COMPRESSED_BY_INTERNAL: [i16; INTERNAL_POLICY_SIZE] = build_compressed_by_internal();

// Test code asserts with unwrap and expect.
#[cfg(feature = "bt4")]
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
