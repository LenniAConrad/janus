//! Move ordering and the history tables behind it: butterfly, capture and
//! continuation history with their saturating updates, killers, and the ordering score that combines them.

use std::cell::OnceCell;

use super::exchange::{captured_piece_with_mover, evaluator_material_value, CaptureExchange};

use super::{
    material_value, LesserThreats, Move, Piece, PieceKind, Position, SearchContext,
    SearchEvaluator, Square, MAX_SEARCH_PLY, NO_MOVE,
};

/// Used for saturating history and continuation-history values at an
/// absolute bound.
pub(super) const HISTORY_MAX: i32 = 1 << 14;

/// Used for sizing the capture-history table over colored-mover, destination,
/// and victim-kind cells.
pub(super) const CAPTURE_HISTORY_BUCKETS: usize = 12 * 64 * 6;

// These are base scores. Quiet history and evaluator priors can still
// change the final order of quiet moves.
const ORDER_TT: i32 = 1_000_000;
const ORDER_GOOD_CAPTURE: i32 = 100_000;
const ORDER_PROMOTION: i32 = 80_000;
const ORDER_PRIMARY_KILLER: i32 = 70_000;
const ORDER_SECONDARY_KILLER: i32 = 69_000;
const ORDER_LOSING_CAPTURE: i32 = -20_000;
const VICTIM_WEIGHT: i32 = 16;
const MAX_CUTOFF_BONUS: i32 = 2_048;

/// Saturate capture history inside the fixed capture and killer bands.
pub(super) const CAPTURE_HISTORY_MAX: i32 = 1 << 13;

// Every legal victim is worth between a pawn and a queen. A king can
// capture, and a promoting pawn can receive an extra queen's value.
const _: () = {
    let pawn = material_value(PieceKind::Pawn);
    let queen = material_value(PieceKind::Queen);
    let least = pawn * VICTIM_WEIGHT - material_value(PieceKind::King);
    let most = queen * VICTIM_WEIGHT - pawn + queen;
    assert!(ORDER_GOOD_CAPTURE + least - CAPTURE_HISTORY_MAX > ORDER_PRIMARY_KILLER);
    assert!(ORDER_PRIMARY_KILLER > ORDER_SECONDARY_KILLER);
    assert!(ORDER_LOSING_CAPTURE + most + CAPTURE_HISTORY_MAX < ORDER_SECONDARY_KILLER);
};

/// Used for marking a missing piece-square continuation context.
pub(super) const NO_CONTINUATION: u16 = u16::MAX;

/// Used for sizing one continuation-history dimension in piece-square
/// values.
pub(super) const CONTINUATION_BUCKETS: usize = 12 * 64;

/// A row retains the earlier mover's color. Each table has one fixed
/// distance, so the target color is opposite at one ply and the same at
/// two or four plies. A null move still switches sides and never supplies
/// a row itself. Only the piece kind and destination vary within a row.
pub(super) const CONTINUATION_TARGETS: usize = 6 * 64;

/// Strip the color from a stored piece-square target. Keep the full
/// target on the path since it selects a colored row at the next node.
fn continuation_column(target: u16) -> usize {
    debug_assert!(usize::from(target) < CONTINUATION_BUCKETS);
    usize::from(target) % CONTINUATION_TARGETS
}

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

/// Both history tables use the original mover, even on a promotion.
pub(super) fn piece_square_target(piece: Piece, mv: Move) -> u16 {
    u16::try_from(piece.index() * 64 + usize::from(mv.to().index())).unwrap_or(NO_CONTINUATION)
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
    usize::from(context) * CONTINUATION_TARGETS + continuation_column(target)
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

/// Add the victim dimension to the same target used for continuations.
pub(super) fn capture_bucket(target: u16, victim: PieceKind) -> usize {
    usize::from(target) * 6 + victim.index()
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
        PieceKind::Pawn | PieceKind::King => 0,
        PieceKind::Knight | PieceKind::Bishop => HISTORY_MAX / 2,
        PieceKind::Rook => HISTORY_MAX * 3 / 4,
        PieceKind::Queen => HISTORY_MAX,
    };
    if weight == 0 {
        return 0;
    }
    let threats = threats.get_or_init(|| LesserThreats::new(position, moving.color.opposite()));
    let mask = threats.mask(moving.kind);
    let leaves = mask & mv.from().bit() != 0;
    let enters = mask & mv.to().bit() != 0;
    weight * (i32::from(leaves) - i32::from(enters))
}

/// Bits reserved for the original generation index in each ordering key.
const ORDER_INDEX_BITS: u32 = 11;

/// Compare descending scores and break ties in original generation order
/// with a single signed comparison. The top score is the TT move (1,000,000).
/// Eleven low bits hold even 64 origins with 27 queen destinations each.
/// A pawn with all promotion choices or a king with castles needs fewer.
#[inline]
fn order_key(score: i32, index: usize) -> i32 {
    debug_assert!((-1_048_575..=1_048_576).contains(&score));
    debug_assert!(index < 1 << ORDER_INDEX_BITS);
    // Narrow to the tie field before converting the machine-sized index.
    let slot = index & ((1 << ORDER_INDEX_BITS) - 1);
    (-score << ORDER_INDEX_BITS) | i32::try_from(slot).unwrap_or_default()
}

/// One move in a scored row. The original index breaks equal-score ties in
/// generation order, so the sort itself needs no stable-sort allocation.
pub(super) struct OrderedMove {
    /// Move to search.
    pub(super) mv: Move,
    /// SEE result shared by ordering and pruning.
    pub(super) exchange: CaptureExchange,
    /// Descending ordering score followed by ascending generation index.
    key: i32,
}

impl OrderedMove {
    /// Search the best move before sorting the rest. The score snapshot
    /// stays fixed even if the first child changes the history tables.
    /// Generation indices in the keys preserve every tie after the swap.
    pub(super) fn best_first(row: &mut [Self]) -> impl Iterator<Item = &Self> {
        // The key already includes the original slot, so a single
        // integer minimum finds both the winning score and its index.
        if let Some(key) = row.iter().map(|entry| entry.key).min() {
            let slot = usize::try_from(key & ((1 << ORDER_INDEX_BITS) - 1)).unwrap_or_default();
            if row.get(slot).is_some_and(|entry| entry.key == key) {
                row.swap(0, slot);
            } else if let Some(current) = row.iter().position(|entry| entry.key == key) {
                // A reordered row or subslice can have different slots.
                row.swap(0, current);
            }
        }
        let (first, rest) = row.split_at_mut(row.len().min(1));
        first.iter().chain(
            std::iter::once_with(|| {
                rest.sort_unstable_by_key(|entry| entry.key);
                rest.iter()
            })
            .flatten(),
        )
    }
}

impl<E: SearchEvaluator> SearchContext<'_, E> {
    /// Order every move in an evasion list or a `ProbCut` candidate list.
    pub(super) fn order_moves(
        &self,
        position: &Position,
        moves: &[Move],
        tt_move: Option<Move>,
        ply: usize,
        ordered: &mut Vec<OrderedMove>,
    ) {
        self.score_moves(position, moves, tt_move, ply, ordered);
        ordered.sort_unstable_by_key(|entry| entry.key);
    }

    /// Outside check, quiescence only searches captures and promotions.
    /// Filter before ranking, even for the hash move. Only a null window
    /// supplies a fixed victim limit. Wider windows retest as alpha rises.
    #[allow(clippy::expect_used)] // Invariant: Legal tactics have a mover and capture or promote.
    pub(super) fn order_quiescence_tactics(
        &self,
        position: &Position,
        moves: &[Move],
        tt_move: Option<Move>,
        victim_limit: Option<i32>,
        ordered: &mut Vec<OrderedMove>,
    ) {
        ordered.clear();
        let tt_raw = tt_move.map_or(NO_MOVE, Move::raw);
        for (index, &mv) in moves.iter().enumerate() {
            let moving = position.piece_at(mv.from()).expect("legal mover");
            let victim = captured_piece_with_mover(position, mv, Some(moving));
            let exchange = if let Some(victim) = victim {
                if mv.promotion().is_none()
                    && victim_limit
                        .is_some_and(|limit| evaluator_material_value(victim.kind) <= limit)
                {
                    continue;
                }
                let exchange = CaptureExchange::classify_capture(position, mv, moving, victim);
                if exchange.loses_material() {
                    continue;
                }
                exchange
            } else {
                CaptureExchange::NON_CAPTURE
            };
            let score = if moves.len() == 1 || mv.raw() == tt_raw {
                ORDER_TT
            } else if let Some(victim) = victim {
                self.capture_order_score(mv, moving, victim.kind, exchange)
            } else {
                let promotion = mv
                    .promotion()
                    .expect("non-capturing tactical move promotes");
                ORDER_PROMOTION + material_value(promotion)
            };
            ordered.push(OrderedMove {
                mv,
                exchange,
                key: order_key(score, index),
            });
        }
        ordered.sort_unstable_by_key(|entry| entry.key);
    }

    /// Combine the exchange class, material and learned capture history.
    fn capture_order_score(
        &self,
        mv: Move,
        moving: Piece,
        victim: PieceKind,
        exchange: CaptureExchange,
    ) -> i32 {
        let base = if exchange.loses_material() {
            ORDER_LOSING_CAPTURE
        } else {
            ORDER_GOOD_CAPTURE
        };
        let promotion = mv.promotion().map_or(0, material_value);
        let bucket = capture_bucket(piece_square_target(moving, mv), victim);
        let capture_history = i32::from(self.capture_history[bucket]);
        let material = material_value(victim) * VICTIM_WEIGHT - material_value(moving.kind);
        base + material + promotion + capture_history
    }

    /// Score legal moves in generation order before searching any child.
    ///
    /// # Arguments
    ///
    /// * `position` - position the moves belong to
    /// * `moves` - legal moves in their original generation order
    /// * `tt_move` - transposition-table move ordered first, if any
    /// * `ply` - distance from the root, selecting the killer slots
    /// * `ordered` - caller-owned scoring row, cleared before reuse
    ///
    /// Returns any attack masks already traced for quiet ordering.
    pub(super) fn score_moves(
        &self,
        position: &Position,
        moves: &[Move],
        tt_move: Option<Move>,
        ply: usize,
        ordered: &mut Vec<OrderedMove>,
    ) -> Option<LesserThreats> {
        ordered.clear();
        if let [mv] = moves {
            ordered.push(OrderedMove {
                mv: *mv,
                exchange: CaptureExchange::UNSCORED,
                key: order_key(0, 0),
            });
            return None;
        }

        // Every move sees the same path. Borrow its three history rows
        // until the list is scored, before any child can update them.
        let rows = self.ordering_rows(ply);
        let threats = OnceCell::new();
        // Compare one encoded value per move, including any promotion bits.
        let tt_raw = tt_move.map_or(NO_MOVE, Move::raw);
        ordered.extend(moves.iter().enumerate().map(|(index, &mv)| {
            let (score, exchange) =
                self.ordered_move_score(position, mv, tt_raw, ply, &threats, &rows);
            OrderedMove {
                mv,
                exchange,
                key: order_key(score, index),
            }
        }));
        threats.into_inner()
    }

    /// Used for computing the deterministic ordering score of one legal move.
    ///
    /// Tests score one move at a time through this; the search scores whole
    /// lists through [`Self::score_moves`], which shares one lesser-threat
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
        self.ordered_move_score(
            position,
            mv,
            tt_move.map_or(NO_MOVE, Move::raw),
            ply,
            &OnceCell::new(),
            &self.ordering_rows(ply),
        )
        .0
    }

    /// Score a legal move, sharing lesser-threat sets across the list.
    ///
    /// # Arguments
    ///
    /// * `position` - position the move belongs to
    /// * `mv` - legal move to score
    /// * `tt_raw` - encoded transposition move or `NO_MOVE`
    /// * `ply` - distance from the root, selecting the killer slots
    /// * `rows` - one-, two- and four-ply continuation history for this list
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
        tt_raw: u16,
        ply: usize,
        threats: &OnceCell<LesserThreats>,
        rows: &[&[i16]; 3],
    ) -> (i32, CaptureExchange) {
        if mv.raw() == tt_raw {
            return (ORDER_TT, CaptureExchange::UNSCORED);
        }
        let moving = position
            .piece_at(mv.from())
            .expect("legal move has a moving piece");
        // Only enemy occupancy and the en passant square can yield a
        // capture. Castling onto a friendly rook is quiet in Chess960.
        let targets = position.color_occupancy(position.side_to_move().opposite())
            | position.en_passant_square().map_or(0, Square::bit);
        let victim = if targets & mv.to().bit() != 0 {
            captured_piece_with_mover(position, mv, Some(moving))
        } else {
            None
        };
        if let Some(victim) = victim {
            let exchange = CaptureExchange::classify_capture(position, mv, moving, victim);
            return (
                self.capture_order_score(mv, moving, victim.kind, exchange),
                exchange,
            );
        }
        if let Some(promotion) = mv.promotion() {
            return (
                ORDER_PROMOTION + material_value(promotion),
                CaptureExchange::NON_CAPTURE,
            );
        }
        let target = moving.kind.index() * 64 + usize::from(mv.to().index());
        let quiet_score = self.history[history_index(mv)]
            + i32::from(rows[0][target])
            + i32::from(rows[1][target])
            + i32::from(rows[2][target]);
        if ply < MAX_SEARCH_PLY {
            if self.killers[ply][0] == mv.raw() {
                return (
                    ORDER_PRIMARY_KILLER + quiet_score,
                    CaptureExchange::NON_CAPTURE,
                );
            }
            if self.killers[ply][1] == mv.raw() {
                return (
                    ORDER_SECONDARY_KILLER + quiet_score,
                    CaptureExchange::NON_CAPTURE,
                );
            }
        }
        (
            quiet_score + lesser_threat_order_term(threats, position, mv, moving),
            CaptureExchange::NON_CAPTURE,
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
        let bonus = depth.saturating_mul(depth).clamp(1, MAX_CUTOFF_BONUS);
        let index = history_index(mv);
        let slot = &mut self.history[index];
        *slot = (*slot + bonus - *slot * bonus / HISTORY_MAX).clamp(-HISTORY_MAX, HISTORY_MAX);
    }

    /// Apply a depth-qualified TT cutoff to the predecessor and quiet histories.
    ///
    /// A table cutoff bypasses the ordinary move loop, so without this hook its
    /// best move cannot teach butterfly or continuation ordering. Captures,
    /// promotions and missing or opposing movers remain outside quiet history.
    ///
    /// # Arguments
    ///
    /// * `position` - position the stored move belongs to
    /// * `mv` - stored transposition move that proved the cutoff
    /// * `depth` - remaining depth scaling the history bonus
    /// * `ply` - distance from the root, selecting continuation contexts
    pub(super) fn update_tt_cutoff_history(
        &mut self,
        position: &Position,
        mv: Move,
        depth: i32,
        ply: usize,
    ) {
        // A table supplied by the caller can name an opposing piece.
        // Its destination must not alias a real continuation column.
        let Some(moving) = position.piece_at(mv.from()) else {
            return;
        };
        if moving.color != position.side_to_move() {
            return;
        }
        self.penalize_first_quiet_predecessor(depth, ply);
        if position.is_capture(mv) || mv.promotion().is_some() {
            return;
        }
        let target = piece_square_target(moving, mv);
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
        let column = continuation_column(target);
        if self.path_context[ply - 1] != NO_CONTINUATION {
            let cell = &mut self.continuation_one.row_mut(self.path_context[ply - 1])[column];
            *cell = gravity_i16(*cell, malus);
        }
        if ply >= 2 && self.path_context[ply - 2] != NO_CONTINUATION {
            let cell = &mut self.continuation_two.row_mut(self.path_context[ply - 2])[column];
            *cell = gravity_i16(*cell, malus);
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
        let bonus = depth.saturating_mul(depth).clamp(1, MAX_CUTOFF_BONUS);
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
                self.continuation_one.cells()[continuation_index(self.path_context[ply], target)],
            );
        }
        if ply >= 1 && self.path_context[ply - 1] != NO_CONTINUATION {
            score += i32::from(
                self.continuation_two.cells()
                    [continuation_index(self.path_context[ply - 1], target)],
            );
        }
        score
    }

    /// Select history rows for quiet ordering. The move reaching this
    /// node is at `ply`, so the four-ply context is at `ply - 3`.
    /// Missing predecessors and null moves supply a zero row. Reductions
    /// still read only the one- and two-ply tables via `continuation_score`.
    fn ordering_rows(&self, ply: usize) -> [&[i16]; 3] {
        fn row(table: &[i16], context: u16) -> &[i16] {
            if context == NO_CONTINUATION {
                return &[0; CONTINUATION_TARGETS];
            }
            let start = continuation_index(context, 0);
            &table[start..start + CONTINUATION_TARGETS]
        }

        let context = |back| {
            ply.checked_sub(back)
                .map_or(NO_CONTINUATION, |i| self.path_context[i])
        };
        [
            row(self.continuation_one.cells(), context(0)),
            row(self.continuation_two.cells(), context(1)),
            row(self.continuation_four.cells(), context(3)),
        ]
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
        // A whole batch writes the same predecessor rows. Select and
        // mark each once, then apply the original per-target updates.
        let update = |row: &mut [i16]| {
            for &target in tried {
                let delta = if target == cutoff { bonus } else { -bonus };
                let cell = &mut row[continuation_column(target)];
                *cell = gravity_i16(*cell, delta);
            }
        };
        if self.path_context[ply] != NO_CONTINUATION {
            update(self.continuation_one.row_mut(self.path_context[ply]));
        }
        if ply >= 1 && self.path_context[ply - 1] != NO_CONTINUATION {
            update(self.continuation_two.row_mut(self.path_context[ply - 1]));
        }
        if ply >= 3 && self.path_context[ply - 3] != NO_CONTINUATION {
            update(self.continuation_four.row_mut(self.path_context[ply - 3]));
        }
    }
}

/// Check score and generation order independently across the key boundaries.
#[test]
fn packed_order_keys_preserve_signed_scores_and_all_ties() {
    assert_eq!(std::mem::size_of::<OrderedMove>(), 8);
    let mut previous = None;
    for score in [1_048_576, 1_000_000, 100_000, 1, 0, -1, -20_000, -1_048_575] {
        for index in 0..2048 {
            let key = order_key(score, index);
            if let Some(last) = previous {
                assert!(last < key, "score {score}, index {index}");
            }
            previous = Some(key);
        }
    }
}

/// A first-move cutoff must leave the tail unsorted. Consuming the full
/// iterator must reproduce the original order, including tied moves.
#[test]
fn best_first_only_sorts_the_tail_on_demand() {
    let moves = Position::start().legal_moves();
    let mut row = Vec::new();
    assert!(OrderedMove::best_first(&mut row).next().is_none());
    for (index, score) in [0, -1, 1, 0, 100, 1].into_iter().enumerate() {
        row.push(OrderedMove {
            mv: moves[index],
            exchange: CaptureExchange::UNSCORED,
            key: order_key(score, index),
        });
    }
    assert_eq!(
        OrderedMove::best_first(&mut row)
            .next()
            .map(|entry| entry.mv),
        Some(moves[4])
    );
    assert_eq!(row[1].mv, moves[1]);
    let sorted: Vec<_> = OrderedMove::best_first(&mut row)
        .map(|entry| entry.mv)
        .collect();
    assert_eq!(sorted, [4, 2, 5, 0, 3, 1].map(|index| moves[index]));
    assert_eq!(OrderedMove::best_first(&mut row[..1]).count(), 1);
}

/// Generation slots can change after a swap or when only part of the row
/// remains. Preserve tie order even when the winning slot is outside it.
#[test]
fn best_first_accepts_reordered_and_partial_rows() {
    let moves = Position::start().legal_moves();
    let mut row: Vec<_> = moves
        .iter()
        .enumerate()
        .map(|(index, &mv)| OrderedMove {
            mv,
            exchange: CaptureExchange::UNSCORED,
            key: order_key(
                if index == 18 || index == 19 {
                    1_000_000
                } else {
                    -20_000
                },
                index,
            ),
        })
        .collect();
    row.reverse();
    let actual: Vec<_> = OrderedMove::best_first(&mut row[..4])
        .map(|entry| entry.mv)
        .collect();
    assert_eq!(actual, [18, 19, 16, 17].map(|index| moves[index]));
}
