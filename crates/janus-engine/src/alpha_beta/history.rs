//! Move ordering and the history tables behind it: butterfly, capture and
//! continuation history with their saturating updates, killers, and the ordering score that combines them.

use std::cell::OnceCell;
use std::cmp::Reverse;

use super::exchange::{captured_piece_with_mover, CaptureExchange};

use super::{
    material_value, LesserThreats, Move, Piece, PieceKind, Position, SearchContext,
    SearchEvaluator, MAX_SEARCH_PLY,
};

/// Used for saturating history and continuation-history values at an
/// absolute bound.
pub(super) const HISTORY_MAX: i32 = 1 << 14;

/// Used for sizing the capture-history table over colored-mover, destination,
/// and victim-kind cells.
pub(super) const CAPTURE_HISTORY_BUCKETS: usize = 12 * 64 * 6;

/// Used for saturating capture history while preserving Janus's fixed capture
/// and killer base bands.
///
/// This adjustment alone cannot move the lowest non-losing capture below the
/// 70,000 primary-killer base or a losing capture above the 69,000 secondary
/// base. Quiet history, continuation, and evaluator priors remain independent
/// ordering inputs and are deliberately not constrained by this bound.
pub(super) const CAPTURE_HISTORY_MAX: i32 = 1 << 13;

/// Used for marking a missing piece-square continuation context.
pub(super) const NO_CONTINUATION: u16 = u16::MAX;

/// Used for sizing one continuation-history dimension in piece-square
/// values.
pub(super) const CONTINUATION_BUCKETS: usize = 12 * 64;

/// Used for thresholding the continuation history at or above which
/// late-move reduction shrinks by one ply.
pub(super) const CONTINUATION_GOOD: i32 = 1 << 12;

/// Used for thresholding the continuation history at or below which
/// late-move reduction grows by one ply.
pub(super) const CONTINUATION_BAD: i32 = -(1 << 12);

/// Used for mapping a move's source and destination to the butterfly-history
/// array.
///
/// # Arguments
///
/// * `mv` - move whose source and destination squares are combined
///
/// # Returns
///
/// A flat index into the 64x64 butterfly-history table.
pub(super) fn history_index(mv: Move) -> usize {
    usize::from(mv.from().index()) * 64 + usize::from(mv.to().index())
}

/// Used for encoding the moving piece and destination as a
/// continuation-history target.
///
/// # Arguments
///
/// * `position` - position the move belongs to
/// * `mv` - move whose piece-square target is encoded
///
/// # Returns
///
/// The piece-square target, or [`NO_CONTINUATION`] when the source square is
/// empty.
pub(super) fn continuation_target(position: &Position, mv: Move) -> u16 {
    position
        .piece_at(mv.from())
        .map_or(NO_CONTINUATION, |piece| {
            u16::try_from(piece_square_index(piece, mv)).unwrap_or(NO_CONTINUATION)
        })
}

/// Flattens the moving piece and destination for both history tables.
fn piece_square_index(piece: Piece, mv: Move) -> usize {
    piece.index() * 64 + usize::from(mv.to().index())
}

/// Used for mapping a prior context and current target into a continuation
/// table index.
///
/// # Arguments
///
/// * `context` - piece-square context of the earlier move
/// * `target` - piece-square target of the current move
///
/// # Returns
///
/// A flat index into one continuation-history table.
pub(super) fn continuation_index(context: u16, target: u16) -> usize {
    usize::from(context) * CONTINUATION_BUCKETS + usize::from(target)
}

/// Used for applying a bounded gravity update to one continuation-history
/// value.
///
/// # Arguments
///
/// * `current` - current continuation-history value
/// * `delta` - signed depth-squared update signal
///
/// # Returns
///
/// The updated value clamped to `-HISTORY_MAX..=HISTORY_MAX`.
fn gravity_i16(current: i16, delta: i32) -> i16 {
    let current = i32::from(current);
    let updated = current + delta - current * delta.abs() / HISTORY_MAX;
    i16::try_from(updated.clamp(-HISTORY_MAX, HISTORY_MAX)).unwrap_or(0)
}

/// Used for applying bounded gravity to one capture-ordering history cell.
///
/// Clamping the signal before the update keeps hostile test inputs and future
/// tuning changes within the ordering-stage invariant expressed by
/// [`CAPTURE_HISTORY_MAX`].
///
/// # Arguments
///
/// * `current` - current capture-history value
/// * `delta` - signed depth-squared update signal, clamped before use
///
/// # Returns
///
/// The updated value clamped to `-CAPTURE_HISTORY_MAX..=CAPTURE_HISTORY_MAX`.
pub(super) fn capture_gravity_i16(current: i16, delta: i32) -> i16 {
    let current = i32::from(current);
    let delta = delta.clamp(-CAPTURE_HISTORY_MAX, CAPTURE_HISTORY_MAX);
    let updated = current + delta - current * delta.abs() / CAPTURE_HISTORY_MAX;
    i16::try_from(updated.clamp(-CAPTURE_HISTORY_MAX, CAPTURE_HISTORY_MAX)).unwrap_or(0)
}

/// Used for mapping a legal capture to its colored-mover, destination, and
/// victim bucket.
///
/// The victim lookup delegates to [`captured_piece_with_mover`], so ordinary captures and
/// en passant use the same stable six-kind victim dimension. Non-captures and
/// malformed move/position pairs return `None` instead of touching history.
/// A Chess960 castle, encoded as the king landing on its own rook, is one of
/// those non-captures: the bucket carries no victim colour, so the castle
/// would otherwise share the cell a real king-takes-rook capture on that
/// square reads.
///
/// # Arguments
///
/// * `position` - position the move belongs to
/// * `mv` - candidate capture to bucket
///
/// # Returns
///
/// The capture-history bucket index, or `None` for a non-capture.
pub(super) fn capture_history_index(position: &Position, mv: Move) -> Option<usize> {
    let moving = position.piece_at(mv.from())?;
    let victim = captured_piece_with_mover(position, mv, Some(moving))?;
    Some(capture_bucket(moving, mv, victim))
}

fn capture_bucket(moving: Piece, mv: Move, victim: Piece) -> usize {
    piece_square_index(moving, mv) * 6 + victim.kind.index()
}

/// Used for scoring a quiet move by the lesser-piece threats it leaves and
/// enters.
///
/// A knight, bishop, rook or queen standing where a cheaper enemy piece
/// attacks it is likely to be lost unless it moves, and one arriving on such a
/// square is likely to be lost after it does. Stockfish 19 and Reckless both
/// add this static term to quiet ordering; the per-kind weights are Janus's
/// own (half, three quarters and one whole butterfly-history bound for a
/// minor, rook and queen), and leaving and entering are scored symmetrically.
///
/// # Arguments
///
/// * `threats` - the move list's lesser-threat sets, traced on first use
/// * `position` - position the quiet move is played from
/// * `mv` - quiet move being ordered
/// * `moving` - piece standing on the move's source square
///
/// # Returns
///
/// The weight when the move escapes a lesser threat into safety, its negation
/// when it walks into one from safety, and zero otherwise.
fn lesser_threat_order_term(
    threats: &OnceCell<LesserThreats>,
    position: &Position,
    mv: Move,
    moving: Piece,
) -> i32 {
    let weight = match moving.kind {
        PieceKind::Pawn | PieceKind::King => return 0,
        PieceKind::Knight | PieceKind::Bishop => HISTORY_MAX / 2,
        PieceKind::Rook => HISTORY_MAX * 3 / 4,
        PieceKind::Queen => HISTORY_MAX,
    };
    let threats = threats.get_or_init(|| LesserThreats::new(position, moving.color.opposite()));
    let leaves = threats.attacks(mv.from(), moving.kind);
    let enters = threats.attacks(mv.to(), moving.kind);
    weight * (i32::from(leaves) - i32::from(enters))
}

/// One move in a scored row. The original index breaks equal-score ties in
/// generation order, so the sort itself needs no stable-sort allocation.
pub(super) struct OrderedMove {
    /// Move to search.
    pub(super) mv: Move,
    /// SEE result shared by ordering and pruning.
    pub(super) exchange: CaptureExchange,
    /// Descending ordering score followed by ascending generation index.
    key: (Reverse<i32>, usize),
}

impl<E: SearchEvaluator> SearchContext<'_, E> {
    /// Scores legal moves into a reusable row and sorts it in place.
    ///
    /// # Arguments
    ///
    /// * `position` - position the moves belong to
    /// * `moves` - legal moves in their original generation order
    /// * `tt_move` - transposition-table move ordered first, if any
    /// * `ply` - distance from the root, selecting the killer slots
    /// * `ordered` - caller-owned scoring row, cleared before reuse
    pub(super) fn order_moves(
        &self,
        position: &Position,
        moves: &[Move],
        tt_move: Option<Move>,
        ply: usize,
        ordered: &mut Vec<OrderedMove>,
    ) {
        // The whole list belongs to one side. Trace lesser threats only if
        // a quiet needs them.
        let threats = OnceCell::new();
        ordered.clear();
        ordered.extend(moves.iter().enumerate().map(|(index, &mv)| {
            let (score, exchange) = if moves.len() == 1 {
                (0, CaptureExchange::Unscored)
            } else {
                self.ordered_move_score(position, mv, tt_move, ply, &threats)
            };
            OrderedMove {
                mv,
                exchange,
                key: (Reverse(score), index),
            }
        }));
        ordered.sort_unstable_by_key(|entry| entry.key);
    }

    /// Used for computing the deterministic ordering score of one legal move.
    ///
    /// Tests score one move at a time through this; the search scores whole
    /// lists through [`Self::order_moves`], which shares one lesser-threat
    /// trace across the list.
    ///
    /// The transposition move ranks highest, followed by the overlapping
    /// non-losing capture and promotion bands, killer moves, and
    /// history-scored quiets; losing captures rank below neutral quiets.
    ///
    /// # Arguments
    ///
    /// * `position` - position the move belongs to
    /// * `mv` - legal move to score
    /// * `tt_move` - transposition-table move ordered first, if any
    /// * `ply` - distance from the root, selecting the killer slots
    ///
    /// # Returns
    ///
    /// The move's ordering score; larger values are searched earlier.
    ///
    /// # Panics
    ///
    /// Panics when `mv` has no moving piece on its source square.
    #[cfg(test)]
    pub(super) fn move_order_score(
        &self,
        position: &Position,
        mv: Move,
        tt_move: Option<Move>,
        ply: usize,
    ) -> i32 {
        self.ordered_move_score(position, mv, tt_move, ply, &OnceCell::new())
            .0
    }

    /// Used for computing the test-only `move_order_score` with the
    /// lesser-threat sets shared across one move list.
    ///
    /// # Arguments
    ///
    /// * `position` - position the move belongs to
    /// * `mv` - legal move to score
    /// * `tt_move` - transposition-table move ordered first, if any
    /// * `ply` - distance from the root, selecting the killer slots
    /// * `threats` - the list's lesser-threat sets, traced on first use
    ///
    /// # Returns
    ///
    /// The move's ordering score; larger values are searched earlier.
    ///
    /// # Panics
    ///
    /// Panics when `mv` has no moving piece on its source square.
    #[allow(clippy::expect_used)] // Invariant: callers pass legal moves with a moving piece.
    fn ordered_move_score(
        &self,
        position: &Position,
        mv: Move,
        tt_move: Option<Move>,
        ply: usize,
        threats: &OnceCell<LesserThreats>,
    ) -> (i32, CaptureExchange) {
        if Some(mv) == tt_move {
            return (1_000_000, CaptureExchange::Unscored);
        }
        let moving = position
            .piece_at(mv.from())
            .expect("legal move has a moving piece");
        if let Some(victim) = captured_piece_with_mover(position, mv, Some(moving)) {
            let exchange = CaptureExchange::classify_capture(position, mv, moving, victim);
            let base = if exchange.loses_material() {
                -20_000
            } else {
                100_000
            };
            let promotion = mv.promotion().map_or(0, material_value);
            let capture_history =
                i32::from(self.capture_history[capture_bucket(moving, mv, victim)]);
            let material = material_value(victim.kind) * 16 - material_value(moving.kind);
            return (base + material + promotion + capture_history, exchange);
        }
        if let Some(promotion) = mv.promotion() {
            return (
                80_000 + material_value(promotion),
                CaptureExchange::NonLosing,
            );
        }
        let target = u16::try_from(piece_square_index(moving, mv)).unwrap_or(NO_CONTINUATION);
        let quiet_score = self.history[history_index(mv)]
            + self.continuation_score(ply, target)
            + self.continuation_four_score(ply, target);
        if ply < MAX_SEARCH_PLY {
            if self.killers[ply][0] == mv.raw() {
                return (70_000 + quiet_score, CaptureExchange::NonLosing);
            }
            if self.killers[ply][1] == mv.raw() {
                return (69_000 + quiet_score, CaptureExchange::NonLosing);
            }
        }
        (
            quiet_score + lesser_threat_order_term(threats, position, mv, moving),
            CaptureExchange::NonLosing,
        )
    }

    /// Used for promoting a quiet beta-cutoff move into the ply's killer
    /// slots.
    ///
    /// # Arguments
    ///
    /// * `ply` - distance from the root, selecting the killer slots
    /// * `mv` - quiet move that caused the beta cutoff
    pub(super) fn record_killer(&mut self, ply: usize, mv: Move) {
        if ply >= MAX_SEARCH_PLY || self.killers[ply][0] == mv.raw() {
            return;
        }
        self.killers[ply][1] = self.killers[ply][0];
        self.killers[ply][0] = mv.raw();
    }

    /// Used for applying a depth-scaled gravity update to butterfly history.
    ///
    /// # Arguments
    ///
    /// * `mv` - quiet move whose source-destination cell is rewarded
    /// * `depth` - remaining depth scaling the depth-squared bonus
    pub(super) fn update_history(&mut self, mv: Move, depth: i32) {
        let bonus = depth.saturating_mul(depth).clamp(1, 2_048);
        let index = history_index(mv);
        let slot = &mut self.history[index];
        *slot = (*slot + bonus - *slot * bonus / HISTORY_MAX).clamp(-HISTORY_MAX, HISTORY_MAX);
    }

    /// Used for rewarding a quiet move whose depth-qualified TT score proves
    /// a beta cutoff.
    ///
    /// A table cutoff bypasses the ordinary move loop, so without this hook its
    /// best move cannot teach butterfly or continuation ordering. Captures,
    /// promotions, and entries whose source square has no piece remain outside
    /// quiet history.
    ///
    /// # Arguments
    ///
    /// * `position` - position the stored move belongs to
    /// * `mv` - stored transposition move that proved the cutoff
    /// * `depth` - remaining depth scaling the history bonus
    /// * `ply` - distance from the root, selecting continuation contexts
    pub(super) fn reward_quiet_tt_cutoff(
        &mut self,
        position: &Position,
        mv: Move,
        depth: i32,
        ply: usize,
    ) {
        if position.is_capture(mv) || mv.promotion().is_some() {
            return;
        }
        let target = continuation_target(position, mv);
        if target == NO_CONTINUATION {
            return;
        }
        self.update_history(mv, depth);
        self.update_continuation(ply, Some(target), &[target], depth);
    }

    /// Used for penalizing a first quiet predecessor when its child has a stored refutation.
    ///
    /// The move entering `ply` supplies the target, while the preceding one- and
    /// two-ply path contexts select the same continuation cells that would have
    /// learned from an ordinary search. Root moves without an earlier context,
    /// later moves, tactical moves, and null moves leave the tables unchanged.
    pub(super) fn penalize_first_quiet_predecessor(&mut self, depth: i32, ply: usize) {
        if ply == 0 || !self.first_quiet_predecessor[ply] {
            return;
        }
        let target = self.path_context[ply];
        if target == NO_CONTINUATION {
            return;
        }
        let malus = -depth.saturating_mul(depth).clamp(1, HISTORY_MAX);
        #[cfg(test)]
        if self.path_context[ply - 1] != NO_CONTINUATION
            || (ply >= 2 && self.path_context[ply - 2] != NO_CONTINUATION)
        {
            self.tt_predecessor_penalties = self.tt_predecessor_penalties.saturating_add(1);
        }
        if self.path_context[ply - 1] != NO_CONTINUATION {
            let index = continuation_index(self.path_context[ply - 1], target);
            self.continuation_one[index] = gravity_i16(self.continuation_one[index], malus);
        }
        if ply >= 2 && self.path_context[ply - 2] != NO_CONTINUATION {
            let index = continuation_index(self.path_context[ply - 2], target);
            self.continuation_two[index] = gravity_i16(self.continuation_two[index], malus);
        }
    }

    /// Used for rewarding a best capture and penalizing searched captures it
    /// surpassed.
    ///
    /// Updates use Janus's depth-squared signal and bounded gravity. The caller
    /// records unique buckets, and the best bucket is excluded from penalties,
    /// so promotion variants cannot multiply or cancel one ordering signal.
    ///
    /// # Arguments
    ///
    /// * `best` - capture-history bucket of the best move, if it captured
    /// * `tried` - unique buckets of the captures searched at this node
    /// * `depth` - remaining depth scaling the depth-squared signal
    pub(super) fn update_capture_history(
        &mut self,
        best: Option<usize>,
        tried: &[usize],
        depth: i32,
    ) {
        let bonus = depth.saturating_mul(depth).clamp(1, 2_048);
        if let Some(index) = best {
            self.capture_history[index] = capture_gravity_i16(self.capture_history[index], bonus);
        }
        for index in tried.iter().copied().filter(|index| Some(*index) != best) {
            self.capture_history[index] = capture_gravity_i16(self.capture_history[index], -bonus);
        }
    }

    /// Used for testing whether `mv` occupies either killer slot at `ply`.
    ///
    /// # Arguments
    ///
    /// * `ply` - distance from the root, selecting the killer slots
    /// * `mv` - move compared against both stored killers
    ///
    /// # Returns
    ///
    /// `true` when `mv` matches a killer stored at `ply`.
    pub(super) fn is_killer(&self, ply: usize, mv: Move) -> bool {
        ply < MAX_SEARCH_PLY
            && (self.killers[ply][0] == mv.raw() || self.killers[ply][1] == mv.raw())
    }

    /// Used for combining one- and two-ply continuation history for a move
    /// target.
    ///
    /// # Arguments
    ///
    /// * `ply` - distance from the root, selecting the prior contexts
    /// * `target` - piece-square target of the candidate move
    ///
    /// # Returns
    ///
    /// The summed continuation score, or zero without a valid context.
    pub(super) fn continuation_score(&self, ply: usize, target: u16) -> i32 {
        if target == NO_CONTINUATION {
            return 0;
        }
        let mut score = 0;
        if self.path_context[ply] != NO_CONTINUATION {
            score += i32::from(
                self.continuation_one[continuation_index(self.path_context[ply], target)],
            );
        }
        if ply >= 1 && self.path_context[ply - 1] != NO_CONTINUATION {
            score += i32::from(
                self.continuation_two[continuation_index(self.path_context[ply - 1], target)],
            );
        }
        score
    }

    /// Used for the continuation evidence of the side to move's own move two
    /// turns ago, which only quiet ordering reads.
    ///
    /// `path_context[ply]` is the move that reached this node, so four plies
    /// back is `ply - 3`. Stockfish 19 and Reckless both add this table to
    /// their quiet ordering and keep it out of the statistics that drive
    /// reductions and pruning, which read the one- and two-ply tables only;
    /// so does Janus.
    ///
    /// # Arguments
    ///
    /// * `ply` - distance from the root, selecting the prior context
    /// * `target` - piece-square target of the candidate move
    ///
    /// # Returns
    ///
    /// The four-ply continuation score, or zero without a valid context.
    pub(super) fn continuation_four_score(&self, ply: usize, target: u16) -> i32 {
        if target == NO_CONTINUATION || ply < 3 || self.path_context[ply - 3] == NO_CONTINUATION {
            return 0;
        }
        i32::from(self.continuation_four[continuation_index(self.path_context[ply - 3], target)])
    }

    /// Used for rewarding the continuation causing a cutoff and penalizing
    /// alternatives.
    ///
    /// # Arguments
    ///
    /// * `ply` - distance from the root, selecting the prior contexts
    /// * `cutoff` - piece-square target of the cutoff move, if quiet
    /// * `tried` - piece-square targets of the quiets searched at this node
    /// * `depth` - remaining depth scaling the depth-squared signal
    pub(super) fn update_continuation(
        &mut self,
        ply: usize,
        cutoff: Option<u16>,
        tried: &[u16],
        depth: i32,
    ) {
        let Some(cutoff) = cutoff else {
            return;
        };
        let bonus = depth.saturating_mul(depth).clamp(1, HISTORY_MAX);
        for target in tried {
            let delta = if *target == cutoff { bonus } else { -bonus };
            if self.path_context[ply] != NO_CONTINUATION {
                let index = continuation_index(self.path_context[ply], *target);
                self.continuation_one[index] = gravity_i16(self.continuation_one[index], delta);
            }
            if ply >= 1 && self.path_context[ply - 1] != NO_CONTINUATION {
                let index = continuation_index(self.path_context[ply - 1], *target);
                self.continuation_two[index] = gravity_i16(self.continuation_two[index], delta);
            }
            if ply >= 3 && self.path_context[ply - 3] != NO_CONTINUATION {
                let index = continuation_index(self.path_context[ply - 3], *target);
                self.continuation_four[index] = gravity_i16(self.continuation_four[index], delta);
            }
        }
    }
}
