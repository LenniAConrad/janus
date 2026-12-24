//! Reversible position transitions translated from the frozen CRTK CPU core.
//!
//! One move updates the mailbox, piece bitboards, color occupancies, cached king
//! squares, castling permissions, en-passant metadata, clocks, and side to move
//! as a single invariant. Fallible validation is completed before mutation; the
//! returned typed undo record owns exactly the state needed for LIFO reversal.
//! Movement geometry and king safety belong to the generator or caller. This
//! module changes no history stack or evaluator cache and authenticates no undo
//! record; exact rollback requires the matching pair on its immediate child.

use super::{
    CastleUndo, CastlingRight, CastlingRights, NullUndo, Position, Undo, CHECKERS_UNKNOWN,
};
use crate::{Color, CoreError, Move, Piece, PieceKind, Square};

/// Used for applying one legal or pseudo-legal move through the shared
/// transition path.
///
/// Every fallible check (side to move, promotion metadata, recognized-castle
/// endpoints, and capture targets) is completed before any board mutation.
/// An `Err` therefore preserves all fields. These checks do not prove movement
/// geometry, clear travel paths, castling transit safety, or king safety; the
/// caller must supply a move generated for this position. The update
/// then strips castling rights via [`castling_keep_mask`], moves the pieces
/// through the mailbox/bitboard accessors, recomputes the en-passant target,
/// updates both clocks, and flips the side to move as one invariant.
///
/// # Arguments
///
/// * `position` - position mutated in place
/// * `mv` - encoded move to apply
///
/// # Returns
///
/// Typed undo record owning exactly the state needed for LIFO reversal by
/// [`unmake_move`].
///
/// # Errors
///
/// Returns a [`CoreError`] when the source square is empty, the moving piece
/// does not belong to the side to move, promotion metadata is inconsistent,
/// an en-passant capture leaves the board or finds no capturable pawn, the
/// capture target is not capturable, or castling preconditions fail.
///
/// # Panics
///
/// Panics only if a square validated as occupied is unexpectedly empty while
/// pieces are removed, which would indicate a violated internal invariant.
// Not an error path: the board was already mutated when these run, so
// returning `Err` would leave a half-applied move behind a "failed" result.
#[allow(clippy::expect_used)] // Invariant: a validated square is occupied.
pub(super) fn make_move(position: &mut Position, mv: Move) -> Result<Undo, CoreError> {
    let from = mv.from();
    let encoded_to = mv.to();
    let moving = position
        .piece_at(from)
        .ok_or_else(|| CoreError::new(format!("no piece on {from}")))?;
    if moving.color != position.side_to_move {
        return Err(CoreError::new(format!(
            "piece on {from} is not side to move"
        )));
    }
    validate_promotion(moving, encoded_to, mv)?;

    if let Some(right) = position.castle_right_for_move(moving, encoded_to) {
        return make_castle(position, moving, from, right);
    }

    // A non-pawn move to an empty square can no longer be a capture,
    // a promotion or a double push. Only king and rook moves affect rights.
    if moving.kind != PieceKind::Pawn && position.piece_at(encoded_to).is_none() {
        let undo = begin_move(position, moving, from, None);
        relocate(position, moving, from, encoded_to);
        position.double_push_history = None;
        position.en_passant = None;
        finish_turn(position, false);
        return Ok(undo);
    }

    let en_passant_capture = moving.kind == PieceKind::Pawn
        && position.en_passant == Some(encoded_to)
        && position.piece_at(encoded_to).is_none()
        && from.file() != encoded_to.file();
    let capture_square = if en_passant_capture {
        encoded_to
            .offset(0, if moving.color == Color::White { 1 } else { -1 })
            .ok_or_else(|| CoreError::new("en-passant capture leaves the board"))?
    } else {
        encoded_to
    };
    let captured = validate_capture(position, moving, capture_square, en_passant_capture)?;
    let undo = begin_move(position, moving, from, captured);
    if let Some((piece, square)) = captured {
        position
            .take(square)
            .expect("validated captured square remains occupied");
        position.update_structure_key(piece, square.bit());
    }
    if let Some(kind) = mv.promotion() {
        let placed = Piece::new(moving.color, kind);
        position
            .take(from)
            .expect("validated move source remains occupied");
        position.put(placed, encoded_to);
        position.update_structure_key(moving, from.bit());
        position.update_structure_key(placed, encoded_to.bit());
    } else {
        relocate(position, moving, from, encoded_to);
    }

    // Only a double pawn push can leave an en-passant target. All other
    // moves expire both the capture right and the history hint.
    (position.double_push_history, position.en_passant) =
        if moving.kind == PieceKind::Pawn && from.row().abs_diff(encoded_to.row()) == 2 {
            let target = Square::from_file_row(from.file(), (from.row() + encoded_to.row()) / 2);
            super::movegen::en_passant_targets(position, moving.color.opposite(), target)
        } else {
            (None, None)
        };
    finish_turn(
        position,
        moving.kind == PieceKind::Pawn || captured.is_some(),
    );
    Ok(undo)
}

/// Save the pre-move state and revoke any rights lost by this move.
#[inline]
fn begin_move(
    position: &mut Position,
    moving: Piece,
    from: Square,
    captured: Option<(Piece, Square)>,
) -> Undo {
    let undo = snapshot(position, moving, captured, None);

    if position.castling_rights.bits() != 0 {
        position
            .castling_rights
            .retain(castling_keep_mask(position, moving, from, captured));
    }
    undo
}

/// Move a piece without promotion and update its structure contribution.
/// Undo restores the previous structure keys directly from the snapshot.
#[inline]
fn relocate(position: &mut Position, moving: Piece, from: Square, to: Square) {
    position.relocate(moving, from, to);
    position.update_structure_key(moving, from.bit() ^ to.bit());
}

/// Save the reversible fields after validation and before any board writes.
#[inline]
fn snapshot(
    position: &Position,
    moving: Piece,
    captured: Option<(Piece, Square)>,
    castle: Option<CastleUndo>,
) -> Undo {
    Undo {
        checkers: position.checkers,
        structure_keys: position.structure_keys,
        moved: moving,
        captured,
        castle,
        castling_rights: position.castling_rights,
        en_passant: position.en_passant,
        double_push_history: position.double_push_history,
        halfmove_clock: position.halfmove_clock,
        fullmove_number: position.fullmove_number,
    }
}

/// Advance the clocks and invalidate the checker mask for the new side.
#[inline]
fn finish_turn(position: &mut Position, reset_clock: bool) {
    if reset_clock {
        position.halfmove_clock = 0;
    } else {
        position.halfmove_clock = position.halfmove_clock.saturating_add(1);
    }
    if position.side_to_move == Color::Black {
        position.fullmove_number = position.fullmove_number.saturating_add(1);
    }
    position.side_to_move = position.side_to_move.opposite();
    position.checkers = CHECKERS_UNKNOWN;
}

/// Keep the two-piece transition separate from ordinary moves. In Chess960
/// either piece can stay put or land on the other piece's starting square.
#[allow(clippy::expect_used)] // Invariant: the validated king and rook occupy distinct squares.
#[cold]
fn make_castle(
    position: &mut Position,
    king: Piece,
    from: Square,
    right: CastlingRight,
) -> Result<Undo, CoreError> {
    let castle = prepare_castle(position, king, from, right)?;
    let undo = snapshot(position, king, None, Some(castle));
    position
        .castling_rights
        .retain(!CastlingRights::color_mask(king.color));
    position
        .take(from)
        .expect("validated castling king remains occupied");
    position
        .take(castle.rook_from)
        .expect("validated castling rook remains occupied");
    position.put(castle.rook, castle.rook_to);
    position.put(king, castle.king_to);
    position.update_structure_key(king, from.bit() ^ castle.king_to.bit());
    position.update_structure_key(castle.rook, castle.rook_from.bit() ^ castle.rook_to.bit());
    position.double_push_history = None;
    position.en_passant = None;
    finish_turn(position, false);
    Ok(undo)
}

/// Used for reversing the exact LIFO move/undo pair produced by [`make_move`].
///
/// Restores the side to move, castling rights, en-passant target, and both
/// clocks from the undo record, then returns the moved piece (undoing any
/// promotion) plus any captured piece or castling rook to their original
/// squares. Reversing the piece operations restores the piece and pawn
/// hashes. The mixed structure keys are restored from the undo record.
/// Every later real or null transition must already have been undone.
/// Mismatched records can corrupt state without triggering an assertion.
///
/// # Arguments
///
/// * `position` - position mutated back to its exact pre-move state
/// * `mv` - move previously applied by [`make_move`]
/// * `undo` - undo record returned by the matching [`make_move`] call
///
/// # Panics
///
/// Panics if a recorded square is unexpectedly empty or an ordinary
/// move's destination no longer contains the piece being returned.
// Not an error path: `unmake_move` has no result, and continuing after a
// broken LIFO discipline would corrupt the board silently.
#[allow(clippy::expect_used)] // Invariant: the undo pair names occupied squares.
pub(super) fn unmake_move(position: &mut Position, mv: Move, undo: Undo) {
    position.side_to_move = position.side_to_move.opposite();
    position.castling_rights = undo.castling_rights;
    position.en_passant = undo.en_passant;
    position.double_push_history = undo.double_push_history;
    position.halfmove_clock = undo.halfmove_clock;
    position.fullmove_number = undo.fullmove_number;
    if let Some(castle) = undo.castle {
        position
            .take(castle.king_to)
            .expect("castling king remains on its undo square");
        position
            .take(castle.rook_to)
            .expect("castling rook remains on its undo square");
        position.put(undo.moved, mv.from());
        position.put(castle.rook, castle.rook_from);
    } else {
        if mv.promotion().is_none() {
            position.relocate(undo.moved, mv.to(), mv.from());
        } else {
            position
                .take(mv.to())
                .expect("promoted piece remains on its undo square");
            position.put(undo.moved, mv.from());
        }
        if let Some((piece, square)) = undo.captured {
            position.put(piece, square);
        }
    }
    position.checkers = undo.checkers;
    position.structure_keys = undo.structure_keys;
}

/// Used for applying a reversible search-only null move after the normal
/// check guard.
///
/// Clears the en-passant target and flips the side to move without touching
/// any pieces. Both clocks are captured in the undo record but intentionally
/// left unchanged on the position.
///
/// # Arguments
///
/// * `position` - position mutated in place
///
/// # Returns
///
/// Undo record consumed by [`unmake_null`] to restore the saved state.
///
/// # Errors
///
/// Returns a [`CoreError`] when the side to move is in check, where a null
/// move is illegal. The error leaves the entire position unchanged. Repetition
/// boundaries and all other pruning eligibility checks belong to search.
pub(super) fn make_null(position: &mut Position) -> Result<NullUndo, CoreError> {
    if position.in_check(position.side_to_move) {
        return Err(CoreError::new("cannot make a null move while in check"));
    }
    let undo = NullUndo {
        checkers: position.checkers,
        side_to_move: position.side_to_move,
        en_passant: position.en_passant,
        double_push_history: position.double_push_history,
        halfmove_clock: position.halfmove_clock,
        fullmove_number: position.fullmove_number,
    };
    position.en_passant = None;
    position.double_push_history = None;
    position.side_to_move = position.side_to_move.opposite();
    position.checkers = CHECKERS_UNKNOWN;
    Ok(undo)
}

/// Used for restoring the exact state saved by [`make_null`].
///
/// Writes the recorded side to move, en-passant target, and clocks straight
/// back onto the position; no piece state was changed by the null move.
/// Caller-owned repetition boundaries are restored separately. This method
/// cannot detect an intervening real move that the caller forgot to unmake.
///
/// # Arguments
///
/// * `position` - position mutated back to its pre-null-move state
/// * `undo` - undo record returned by the matching [`make_null`] call
pub(super) fn unmake_null(position: &mut Position, undo: NullUndo) {
    position.side_to_move = undo.side_to_move;
    position.checkers = undo.checkers;
    position.en_passant = undo.en_passant;
    position.double_push_history = undo.double_push_history;
    position.halfmove_clock = undo.halfmove_clock;
    position.fullmove_number = undo.fullmove_number;
}

/// Used for validating promotion metadata before any state is changed.
///
/// Only a pawn may carry a promotion. A pawn reaching the back rank (rank
/// eight for White, rank one for Black) must promote, and a pawn move to any
/// other rank must not carry a promotion.
///
/// # Arguments
///
/// * `moving` - piece found on the move's source square
/// * `target` - encoded destination square
/// * `mv` - move supplying the optional promotion kind
///
/// # Errors
///
/// Returns a [`CoreError`] for a non-pawn promotion, a missing required
/// back-rank promotion, or a promotion away from the back rank.
fn validate_promotion(moving: Piece, target: Square, mv: Move) -> Result<(), CoreError> {
    if mv.promotion().is_some() && moving.kind != PieceKind::Pawn {
        return Err(CoreError::new("only a pawn can promote"));
    }
    if moving.kind == PieceKind::Pawn {
        let promotion_rank = if moving.color == Color::White { 8 } else { 1 };
        if target.rank() == promotion_rank && mv.promotion().is_none() {
            return Err(CoreError::new("pawn move to back rank requires promotion"));
        }
        if target.rank() != promotion_rank && mv.promotion().is_some() {
            return Err(CoreError::new("pawn can promote only on the back rank"));
        }
    }
    Ok(())
}

/// Used for validating one optional captured piece and returning undo
/// metadata.
///
/// # Arguments
///
/// * `position` - position queried before any mutation
/// * `moving` - piece performing the move
/// * `square` - square any captured piece must occupy (the en-passant pawn
///   square for en-passant captures, the destination otherwise)
/// * `en_passant` - whether the move was classified as an en-passant capture
///
/// # Returns
///
/// `Some((piece, square))` describing the captured piece for a capture, or
/// `None` for a quiet move.
///
/// # Errors
///
/// Returns a [`CoreError`] when the target square holds a friendly piece or
/// a king, or when an en-passant capture finds no pawn on `square`, whether
/// it is empty or holds another piece kind.
fn validate_capture(
    position: &Position,
    moving: Piece,
    square: Square,
    en_passant: bool,
) -> Result<Option<(Piece, Square)>, CoreError> {
    let captured = position.piece_at(square);
    if let Some(piece) = captured {
        if piece.color == moving.color || piece.kind == PieceKind::King {
            return Err(CoreError::new("move target is not capturable"));
        }
        if en_passant && piece.kind != PieceKind::Pawn {
            return Err(CoreError::new("en-passant target has no capturable pawn"));
        }
        Ok(Some((piece, square)))
    } else if en_passant {
        Err(CoreError::new("en-passant target has no capturable pawn"))
    } else {
        Ok(None)
    }
}

/// Used for resolving and validating castling rook/target metadata before
/// mutation.
///
/// The permission selects the king and rook targets. The bound rook must be a friendly
/// rook on its recorded square, and both final squares must be empty unless
/// they coincide with the king's or rook's current square.
/// Complete path clearance and attacks are checked by move generation, not
/// here; accepting these endpoints does not establish a legal castle.
///
/// # Arguments
///
/// * `position` - position queried before any mutation
/// * `moving` - castling king piece
/// * `king_from` - king's current square
/// * `right` - resolved castling-right bit
///
/// # Returns
///
/// The rook, both rook squares and the king's destination.
///
/// # Errors
///
/// Returns a [`CoreError`] when the right has no recorded rook square, the
/// rook is missing from that square, or a castling destination is occupied by
/// an uninvolved piece.
fn prepare_castle(
    position: &Position,
    moving: Piece,
    king_from: Square,
    right: CastlingRight,
) -> Result<CastleUndo, CoreError> {
    let kingside = right.is_kingside();
    let rook_from = position
        .castling_rook(right)
        .ok_or_else(|| CoreError::new("castling right has no rook"))?;
    let rook = Piece::new(moving.color, PieceKind::Rook);
    if position.piece_at(rook_from) != Some(rook) {
        return Err(CoreError::new("castling rook is missing"));
    }
    let king_to = Position::castle_king_target(moving.color, kingside);
    let rook_to = Position::castle_rook_target(moving.color, kingside);
    for target in [king_to, rook_to] {
        if target != king_from && target != rook_from && position.piece_at(target).is_some() {
            return Err(CoreError::new("castling destination is occupied"));
        }
    }
    Ok(CastleUndo {
        rook,
        rook_from,
        rook_to,
        king_to,
    })
}

/// Only a king move, a rook move or a rook capture can revoke a
/// permission. Both sides can lose rights on the same move.
fn castling_keep_mask(
    position: &Position,
    moving: Piece,
    from: Square,
    captured: Option<(Piece, Square)>,
) -> u8 {
    let mut lost = match moving.kind {
        PieceKind::King => CastlingRights::color_mask(moving.color),
        PieceKind::Rook => rook_permission(position, moving.color, from),
        _ => 0,
    };
    if let Some((victim, square)) = captured {
        if victim.kind == PieceKind::Rook {
            lost |= rook_permission(position, victim.color, square);
        }
    }
    !lost
}

/// A rook may be promoted or share a wing with another rook. Match
/// its recorded square, including the original Chess960 rook file.
fn rook_permission(position: &Position, color: Color, square: Square) -> u8 {
    let kingside = square.file() > position.king_square(color).file();
    let right = CastlingRight::for_side(color, kingside);
    if position.castling_rook(right) == Some(square) {
        right.bit()
    } else {
        0
    }
}
