//! Search-facing `sf_19` evaluator and its lazily maintained per-ply state.
//!
//! Owns [`Sf19NnueEvaluator`], the [`SearchEvaluator`] adapter that gives each
//! search worker private accumulator slots over one shared, immutable
//! [`Sf19Nnue`], together with the [`Sf19HalfKaSlot`] those slots store and the
//! `Sf19Nnue` methods that refresh a slot from a board or advance it to a
//! child board. Move hooks only record a placement; evaluation materializes a
//! slot by walking forward from an accurate ancestor or rebuilding it, and the
//! slot's board is compared before it is trusted, so the incremental path is an
//! optimisation that can cost time but never change a score.
//!
//! The parent module's `transform_seeded` reads a slot's summed lanes as the
//! seed of a full evaluation and adds `FullThreats` on top. The row kernels
//! come from `kernels` and the feature index programs from `threats`.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::fmt;
use std::sync::Arc;

use super::kernels::{add_i16_row, add_i8_row, sub_i16_row};
use super::threats::{threat_orientation, Pawns};
use super::{Sf19Nnue, BUCKET_COUNT, TRANSFORMED_DIMENSIONS};
use crate::evaluator::{validate_search_plies, Evaluator, SearchEvaluator, SearchStateError};
use crate::upstream_nnue::{
    add_psqt_row, find_king, half_ka_index, stockfish_board, sub_psqt_row, StockfishBoard, PAWN,
};
use janus_core::{Move, Position, Undo};

/// Search-facing Stockfish 19 evaluator with worker-local lazy accumulator state.
///
/// The validated model is shared through [`Arc`]; the accumulator slots are
/// not. Cloning deliberately drops another worker's search path, so every
/// Lazy-SMP worker gets its own slots when alpha-beta calls
/// [`SearchEvaluator::begin_search`].
///
/// Slots retain `HalfKA` and separate `PP_3Wide` sums. Materialization applies
/// changed-square `HalfKA` deltas, refreshing a perspective when its king moves.
/// Pawn-pair sums are reused until pawn placement or pair orientation changes;
/// `FullThreats` is rebuilt on every evaluation.
///
/// **The incremental path is an optimisation and never the source of
/// truth.** A slot that is not known to describe the position being
/// evaluated is rebuilt from that position, so a missed update, an
/// unexpected call order, or a move encoding this code does not understand
/// costs time and cannot change a score.
pub struct Sf19NnueEvaluator {
    /// Used for sharing the validated Stockfish 19 model across workers.
    network: Arc<Sf19Nnue>,
    /// Per-ply `HalfKA` and pawn-pair accumulators. An empty vector means
    /// there is no active search, even when its allocation is retained.
    search: Vec<Sf19HalfKaSlot>,
    /// Used for counting evaluations answered by walking forward from an
    /// accurate ancestor.
    #[cfg(test)]
    pub(super) forward_materializations: u64,
    /// Used for counting evaluations that had to rebuild the accumulators from
    /// the position.
    #[cfg(test)]
    pub(super) rebuild_materializations: u64,
}

// Test fixtures assert with unwrap and expect; production retains its denial.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod psqt_bounds;

impl Sf19NnueEvaluator {
    /// Used for wrapping one loaded model for use by a search worker.
    ///
    /// # Arguments
    ///
    /// * `network` - shared validated model
    ///
    /// # Returns
    ///
    /// An evaluator with no open search state.
    #[must_use]
    pub const fn new(network: Arc<Sf19Nnue>) -> Self {
        Self {
            network,
            search: Vec::new(),
            #[cfg(test)]
            forward_materializations: 0,
            #[cfg(test)]
            rebuild_materializations: 0,
        }
    }

    /// Used for retrieving the immutable shared model.
    ///
    /// # Returns
    ///
    /// A borrow of the wrapped [`Sf19Nnue`].
    #[must_use]
    pub fn network(&self) -> &Sf19Nnue {
        &self.network
    }
}

impl Sf19NnueEvaluator {
    /// Used for capping the steps the forward walk will take before rebuilding instead.
    ///
    /// A rebuild fetches about 205 KB of weight rows; one forward step costs
    /// the accumulator copy plus the handful of rows the move changed, on the
    /// order of 32 KB. Beyond six steps the walk switches to a rebuild.
    const MAX_FORWARD_STEPS: usize = 6;

    /// Used for making one ply's accumulators describe a given board.
    ///
    /// Prefers walking forward from the nearest ancestor that is already
    /// accurate. After a long stretch of cached scores, rebuild the recorded
    /// parent once so its other children can reuse it.
    ///
    /// **The exactness argument does not rest on the walk.** The ply being
    /// evaluated is only advanced when its recorded board *is* the board
    /// asked for. Every step compares complete placements. Without a recorded
    /// parent the requested placement itself is rebuilt.
    ///
    /// # Arguments
    ///
    /// * `network` - shared model supplying the weight rows
    /// * `slots` - this worker's per-ply accumulators
    /// * `ply` - ply to make accurate
    /// * `board` - piece placement `ply` must end up describing
    ///
    /// # Returns
    ///
    /// `true` when the walk supplied the state, `false` when it was rebuilt.
    fn materialize(
        network: &Sf19Nnue,
        slots: &mut [Sf19HalfKaSlot],
        ply: usize,
        board: &StockfishBoard,
    ) -> bool {
        if slots[ply].accurate && slots[ply].board == *board {
            return true;
        }
        if ply == 0
            || !slots[ply].recorded
            || slots[ply].board != *board
            || !slots[ply - 1].recorded
        {
            network.refresh_half_ka(board, &mut slots[ply]);
            return false;
        }
        let mut anchor = ply - 1;
        while !slots[anchor].accurate
            && anchor > 0
            && ply - anchor < Self::MAX_FORWARD_STEPS
            && slots[anchor - 1].recorded
        {
            anchor -= 1;
        }
        let walked = slots[anchor].accurate;
        if !walked {
            anchor = ply - 1;
            let parent_board = slots[anchor].board;
            network.refresh_half_ka(&parent_board, &mut slots[anchor]);
        }
        for step in (anchor + 1)..=ply {
            let (ancestors, rest) = slots.split_at_mut(step);
            let child = &mut rest[0];
            let child_board = child.board;
            network.advance_half_ka(&ancestors[step - 1], &child_board, child);
        }
        walked
    }
}

impl Clone for Sf19NnueEvaluator {
    /// Used for sharing model tensors while discarding another worker's
    /// search path.
    ///
    /// # Returns
    ///
    /// A new evaluator over the same [`Arc`]-shared model with no open
    /// search state.
    fn clone(&self) -> Self {
        Self::new(Arc::clone(&self.network))
    }
}

impl fmt::Debug for Sf19NnueEvaluator {
    /// Used for printing model metadata and whether a search state is open.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter
    ///
    /// # Errors
    ///
    /// Propagates any failure reported by the formatter.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut fields = formatter.debug_struct("Sf19NnueEvaluator");
        fields
            .field("network", &self.network)
            .field("search_open", &!self.search.is_empty());
        #[cfg(test)]
        fields
            .field("forward_materializations", &self.forward_materializations)
            .field("rebuild_materializations", &self.rebuild_materializations);
        fields.finish()
    }
}

impl Evaluator for Sf19NnueEvaluator {
    /// Used for scoring a position with no incremental state (spec section
    /// 6), which is the position-only and MCTS contract.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The selected bucket's total in internal score units.
    fn evaluate(&mut self, position: &Position) -> i32 {
        self.network.predict(position).internal_units()
    }
}

impl SearchEvaluator for Sf19NnueEvaluator {
    /// Used for opening per-ply accumulator storage for one search.
    ///
    /// # Arguments
    ///
    /// * `root` - root position of the search
    /// * `max_plies` - deepest root-relative ply the search may reach
    ///
    /// # Errors
    ///
    /// Returns [`SearchStateError::ResourceExhausted`] for a `max_plies` of
    /// zero or `usize::MAX`, or if the slots cannot be allocated. After
    /// an error the slot vector is empty and evaluation rebuilds from the
    /// position.
    fn begin_search(&mut self, root: &Position, max_plies: usize) -> Result<(), SearchStateError> {
        let slots = &mut self.search;
        if validate_search_plies(max_plies).is_err()
            || slots
                .try_reserve_exact((max_plies + 1).saturating_sub(slots.len()))
                .is_err()
        {
            slots.clear();
            return Err(SearchStateError::ResourceExhausted);
        }
        slots.resize_with(max_plies + 1, Sf19HalfKaSlot::new);
        for slot in &mut slots[1..] {
            slot.recorded = false;
            slot.accurate = false;
        }
        // A cached root score can bypass evaluate_at entirely.
        let board = stockfish_board(root);
        if !slots[0].accurate || slots[0].board != board {
            self.network.refresh_half_ka(&board, &mut slots[0]);
        }
        Ok(())
    }

    /// Used for reporting whether this search has incremental state open.
    fn uses_incremental_search_state(&self) -> bool {
        !self.search.is_empty()
    }

    /// Used for recording a child placement and invalidating its cached feature sums.
    ///
    /// Accumulation is deferred until evaluation. Materialization compares
    /// boards instead of interpreting `mv` or `undo`, so this hook records only
    /// the child board and does not need a move-type-specific delta.
    ///
    /// # Arguments
    ///
    /// * `child` - position after the move has been made
    /// * `_mv` - move that was played
    /// * `_undo` - undo record returned by `Position::make_move`
    /// * `ply` - root-relative ply of the child position
    fn move_played(&mut self, child: &Position, _mv: Move, _undo: Undo, ply: usize) {
        let slots = &mut self.search;
        if ply == 0 || ply >= slots.len() {
            return;
        }
        // Record the board here and defer accumulator work to `evaluate_at`.
        // A move cut or pruned before evaluation needs no accumulator.
        let target = &mut slots[ply];
        target.board = stockfish_board(child);
        target.recorded = true;
        target.accurate = false;
    }

    /// Used for advancing the child ply's state after a search-only null
    /// move.
    ///
    /// Passing changes neither stored feature family. The child records the
    /// parent's placement and is marked inaccurate; an eventual materialization
    /// can advance through the unchanged board without applying feature rows.
    ///
    /// # Arguments
    ///
    /// * `ply` - root-relative ply reached by the null move
    fn null_move_played(&mut self, ply: usize) {
        let slots = &mut self.search;
        if ply == 0 || ply >= slots.len() {
            return;
        }
        // The child ply has the parent's piece placement exactly, so it is
        // recorded like any other move and materialized only if used. The
        // forward step will then find an empty board diff and do no work.
        let parent_board = slots[ply - 1].board;
        let parent_recorded = slots[ply - 1].recorded;
        let target = &mut slots[ply];
        target.board = parent_board;
        target.recorded = parent_recorded;
        target.accurate = false;
    }

    /// Used for evaluating the current search position at an explicit ply.
    ///
    /// The slot is trusted only when it is marked accurate *and* its board
    /// is the position's own. That second test is what makes the score
    /// independent of the search's call order: a slot describing any other
    /// position is rebuilt rather than used.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `ply` - root-relative ply of the position
    ///
    /// # Returns
    ///
    /// The selected bucket's total in internal score units.
    fn evaluate_at(&mut self, position: &Position, ply: usize) -> i32 {
        let network = &self.network;
        let slots = &mut self.search;
        if ply >= slots.len() {
            return network.predict(position).internal_units();
        }
        let board = stockfish_board(position);
        let walked = Self::materialize(network, slots, ply, &board);
        #[cfg(test)]
        {
            if walked {
                self.forward_materializations += 1;
            } else {
                self.rebuild_materializations += 1;
            }
        }
        #[cfg(not(test))]
        let _ = walked;
        let slot = &slots[ply];
        let state = network.transform_seeded(position, Some(slot));
        let prediction = network.propagate_bucket(&state, state.selected_bucket);
        prediction.internal_units()
    }
}

/// One ply's lazily maintained `HalfKAv2_hm` and `PP_3Wide` state.
///
/// Holds the feature-transformer bias plus every active `HalfKA` row for
/// both king perspectives, separate pawn-pair sums, and the board those rows
/// describe when accurate. `FullThreats` is rebuilt per evaluation and is not
/// stored in the slot. Move hooks may record a new board before either stored
/// family is materialized, so `recorded` and `accurate` have distinct meanings.
///
/// The board copy is what makes the update move-type agnostic. A child's
/// changed squares are found by diffing it against the parent's, so
/// castling, en passant and promotion need no special case - they are
/// simply squares whose contents differ - and there is no way for a move
/// encoding this code does not know about to corrupt the accumulator.
#[derive(Clone)]
pub(super) struct Sf19HalfKaSlot {
    /// Used for holding the recorded placement; the stored sums reflect it only
    /// when `accurate`.
    pub(super) board: StockfishBoard,
    /// Used for holding the bias plus active `HalfKA` rows, per king perspective.
    pub(super) lanes: [[i32; TRANSFORMED_DIMENSIONS]; 2],
    /// Used for holding the exact wide PSQT sums, per king perspective, before
    /// output scaling.
    pub(super) psqt: [[i64; BUCKET_COUNT]; 2],
    /// Used for holding the active `PP_3Wide` rows, per king perspective,
    /// without the bias.
    ///
    /// Kept apart from `lanes` because the two families go stale on
    /// different events: `HalfKA` changes whenever any piece moves, pairs
    /// only when a pawn changes or the perspective's orientation flips.
    /// Summing them costs one pass over 1,024 L1-resident lanes; rebuilding
    /// the pairs costs 74 KB of weight rows.
    pub(super) pair_lanes: [[i32; TRANSFORMED_DIMENSIONS]; 2],
    /// Used for holding the exact wide `PP_3Wide` PSQT sums, kept separate
    /// until seed composition.
    pub(super) pair_psqt: [[i64; BUCKET_COUNT]; 2],
    /// Used for recording each perspective's pawn orientation when the pair
    /// rows were built.
    pair_orientation: [usize; 2],
    /// A valid placement recorded from the root, a move or a full refresh.
    recorded: bool,
    /// Used for tracking whether both feature families' sums and pair
    /// orientations describe `board`.
    ///
    /// False means "rebuild before use". Correctness never depends on the
    /// incremental path having run: an inaccurate slot is refreshed from
    /// the position, so a missed or declined update costs time and cannot
    /// change a score.
    accurate: bool,
}

impl Sf19HalfKaSlot {
    /// Used for allocating one zeroed slot.
    ///
    /// # Returns
    ///
    /// A slot marked inaccurate, so its first use rebuilds it.
    fn new() -> Self {
        Self {
            board: StockfishBoard::EMPTY,
            lanes: [[0; TRANSFORMED_DIMENSIONS]; 2],
            psqt: [[0; BUCKET_COUNT]; 2],
            pair_lanes: [[0; TRANSFORMED_DIMENSIONS]; 2],
            pair_psqt: [[0; BUCKET_COUNT]; 2],
            pair_orientation: [0; 2],
            recorded: false,
            accurate: false,
        }
    }
}

impl Sf19Nnue {
    /// Used for rebuilding one slot's `HalfKA` and pawn-pair sums from a board.
    ///
    /// # Arguments
    ///
    /// * `board` - 64-square piece codes to build from
    /// * `slot` - destination, marked accurate on return
    fn refresh_half_ka(&self, board: &StockfishBoard, slot: &mut Sf19HalfKaSlot) {
        let pawn_pairs = Pawns::from_board(board);
        for perspective in [0_usize, 1_usize] {
            let king_square = find_king(board, perspective);
            self.rebuild_half_ka_perspective(board, perspective, king_square, slot);
            self.rebuild_pairs_perspective(pawn_pairs, perspective, king_square, slot);
        }
        slot.board = *board;
        slot.recorded = true;
        slot.accurate = true;
    }

    /// Used for rebuilding one perspective's `HalfKA` lanes from a board.
    ///
    /// # Arguments
    ///
    /// * `board` - 64-square piece codes to build from
    /// * `perspective` - king perspective to rebuild
    /// * `king_square` - that perspective's king square on `board`
    /// * `slot` - destination slot
    fn rebuild_half_ka_perspective(
        &self,
        board: &StockfishBoard,
        perspective: usize,
        king_square: usize,
        slot: &mut Sf19HalfKaSlot,
    ) {
        let lanes = &mut slot.lanes[perspective];
        let psqt = &mut slot.psqt[perspective];
        for (lane, &bias) in lanes.iter_mut().zip(&self.ft_biases) {
            *lane = i32::from(bias);
        }
        psqt.fill(0);
        for (square, piece) in board.pieces().enumerate() {
            if piece == 0 {
                continue;
            }
            let feature = half_ka_index(perspective, square, piece, king_square);
            add_i16_row(lanes, &self.half_ka_weights, feature);
            add_psqt_row(psqt, &self.half_ka_psqt_weights, feature);
        }
    }

    /// Used for rebuilding one perspective's `PP_3Wide` lanes.
    ///
    /// # Arguments
    ///
    /// * `pawn_pairs` - the board's pawn pairs
    /// * `perspective` - king perspective to rebuild
    /// * `king_square` - that perspective's king square
    /// * `slot` - destination slot
    fn rebuild_pairs_perspective(
        &self,
        pawn_pairs: Pawns,
        perspective: usize,
        king_square: usize,
        slot: &mut Sf19HalfKaSlot,
    ) {
        let lanes = &mut slot.pair_lanes[perspective];
        let psqt = &mut slot.pair_psqt[perspective];
        lanes.fill(0);
        psqt.fill(0);
        for row in pawn_pairs.rows(perspective, king_square) {
            add_i8_row(lanes, &self.pair_weights, row);
            add_psqt_row(psqt, &self.pair_psqt_weights, row);
        }
        slot.pair_orientation[perspective] = threat_orientation(king_square, perspective);
    }

    /// Used for advancing one slot's `HalfKA` and pawn-pair state to a child board.
    ///
    /// Applies one signed row per changed square per perspective, which is
    /// two rows for a quiet move and three or four for a capture,
    /// promotion or castle - against the thirty-two a rebuild costs.
    ///
    /// A perspective whose king moved is refreshed rather than updated,
    /// because every one of its features is king-relative and so all of
    /// them changed. That is the standard `HalfKA` rule and it is checked
    /// from the diff rather than from the move's type.
    /// Pawn-pair sums are copied from the parent, then rebuilt per perspective
    /// only when a pawn changes or that perspective's pair orientation differs.
    ///
    /// # Arguments
    ///
    /// * `parent` - accurate parent slot
    /// * `board` - child's 64-square piece codes
    /// * `child` - destination, marked accurate on return
    fn advance_half_ka(
        &self,
        parent: &Sf19HalfKaSlot,
        board: &StockfishBoard,
        child: &mut Sf19HalfKaSlot,
    ) {
        debug_assert!(parent.accurate, "callers must check the parent first");
        child.lanes = parent.lanes;
        child.psqt = parent.psqt;

        // Both perspectives need the same changes. A full mask also covers
        // a caller replacing a recorded position with an unrelated board.
        let mut changed = 0_u64;
        let mut pawns_changed = false;
        for (square, (before, after)) in parent.board.pieces().zip(board.pieces()).enumerate() {
            if before != after {
                changed |= 1_u64 << square;
                pawns_changed |= before & 7 == PAWN || after & 7 == PAWN;
            }
        }
        let mut pawn_pairs = None;

        for perspective in [0_usize, 1_usize] {
            let king_square = find_king(board, perspective);

            if pawns_changed
                || threat_orientation(king_square, perspective)
                    != parent.pair_orientation[perspective]
            {
                let pairs = pawn_pairs.get_or_insert_with(|| Pawns::from_board(board));
                self.rebuild_pairs_perspective(*pairs, perspective, king_square, child);
            } else {
                child.pair_lanes[perspective] = parent.pair_lanes[perspective];
                child.pair_psqt[perspective] = parent.pair_psqt[perspective];
                child.pair_orientation[perspective] = parent.pair_orientation[perspective];
            }

            if changed & (1_u64 << king_square) != 0 {
                // Every `HalfKA` feature of this perspective is relative to
                // its own king, so all of them changed at once.
                self.rebuild_half_ka_perspective(board, perspective, king_square, child);
                continue;
            }

            let lanes = &mut child.lanes[perspective];
            let psqt = &mut child.psqt[perspective];
            let mut remaining = changed;
            while remaining != 0 {
                let square = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                let before = parent.board.piece(square);
                let after = board.piece(square);
                if before != 0 {
                    let feature = half_ka_index(perspective, square, before, king_square);
                    sub_i16_row(lanes, &self.half_ka_weights, feature);
                    sub_psqt_row(psqt, &self.half_ka_psqt_weights, feature);
                }
                if after != 0 {
                    let feature = half_ka_index(perspective, square, after, king_square);
                    add_i16_row(lanes, &self.half_ka_weights, feature);
                    add_psqt_row(psqt, &self.half_ka_psqt_weights, feature);
                }
            }
        }

        child.board = *board;
        child.accurate = true;
    }
}
