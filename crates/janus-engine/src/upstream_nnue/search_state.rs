//! Allocate and maintain the physical path shared by both feature families.

#[cfg(test)]
use super::search_counters;
use super::{
    bucket,
    contacts::ActiveThreatInstances,
    find_king,
    half_ka::{HalfKaRefreshCache, HalfKaSlot},
    network, stockfish_board, stockfish_piece, stockfish_square,
    threat_delta::StepDelta,
    threats::{ThreatRefreshEntry, ThreatSlot},
    SearchStateError, UpstreamNnue, UpstreamPrediction, BLACK, FC0_OUTPUT_DIMENSIONS,
    HALF_TRANSFORMED_DIMENSIONS, WHITE,
};
use crate::evaluator::validate_search_plies;
use janus_core::{Color, Move, Piece, Position, Undo};

/// Used for admitting one fully initialized bounded vector without invoking
/// the process-aborting allocation path.
///
/// # Arguments
///
/// * `length` - exact number of elements required
/// * `initializer` - constructor called once for each admitted element
///
/// # Returns
///
/// The completely initialized vector.
///
/// # Errors
///
/// Returns [`SearchStateError::ResourceExhausted`] for capacity overflow or an
/// allocator refusal.
pub(super) fn try_initialized_vec<T, F>(
    length: usize,
    mut initializer: F,
) -> Result<Vec<T>, SearchStateError>
where
    F: FnMut() -> T,
{
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| SearchStateError::ResourceExhausted)?;
    for _ in 0..length {
        values.push(initializer());
    }
    Ok(values)
}

/// Resizes retained slot storage and reports allocation refusal to the caller.
/// Only new slots need initialization. The caller resets the live path.
fn try_resize_slots<T>(
    slots: &mut Vec<T>,
    length: usize,
    initializer: impl FnMut() -> T,
) -> Result<(), SearchStateError> {
    slots
        .try_reserve_exact(length.saturating_sub(slots.len()))
        .map_err(|_| SearchStateError::ResourceExhausted)?;
    slots.resize_with(length, initializer);
    Ok(())
}

/// Worker-local lazy `HalfKA` and `FullThreats` state.
///
/// Logical ply `p` reads physical slot `active[p]`. Real moves write slot `p`
/// with a dependency on `active[p - 1]`; null moves copy only that index.
/// Each live real slot has `active[p] == p`. Returning to a parent needs no
/// inverse accumulator update because its slot was never overwritten.
/// Callers must keep the position and lifecycle hooks aligned: slots carry no
/// position hash that could detect an omitted or mismatched move notification.
pub(super) struct UpstreamNnueSearchState {
    /// Used for holding the dedicated `HalfKA` child storage indexed by physical ply.
    pub(super) slots: Vec<HalfKaSlot>,
    /// Used for holding the dedicated lazy threat storage indexed by the same physical ply.
    pub(super) threat_slots: Vec<ThreatSlot>,
    /// Both feature families replay the same real moves. A missing link
    /// ends replay at the root or at a castling move.
    pub(super) links: Vec<Option<PlyLink>>,
    /// Used for the active physical slot per logical ply; null moves alias
    /// their parent.
    pub(super) active: Vec<usize>,
    /// Used for bias-seeded FC0 scratch rebuilt in transformed-lane order
    /// per evaluation.
    pub(super) fc0: [i32; FC0_OUTPUT_DIMENSIONS],
    /// Used for the canonical contact collection of a position whose
    /// threat perspective is being rebuilt.
    ///
    /// One reusable collection per worker. Its fixed-capacity array is
    /// allocated once per search rather than zero-filled per evaluation, and
    /// only its initialized prefix is copied into a rebuild cache entry.
    pub(super) contacts: ActiveThreatInstances,
    /// Used for the contact difference of the step a seed chain is replaying.
    ///
    /// One reusable buffer per worker, refilled for every replayed step.
    pub(super) step_delta: StepDelta,
    /// Used for the per-search `HalfKA` refresh cache anchored per
    /// perspective and king square.
    pub(super) refresh_cache: HalfKaRefreshCache,
    /// Used for the per-search `FullThreats` rebuild cache, one entry per
    /// perspective and king orientation at index `2 * perspective +
    /// orientation`.
    pub(super) threat_refresh: Vec<ThreatRefreshEntry>,
    /// Work counters for incremental-search assertions and profiles.
    #[cfg(test)]
    pub(super) counters: search_counters::SearchCounters,
}

/// A physical parent and the move from it are always recorded together.
#[derive(Clone, Copy)]
pub(super) struct PlyLink {
    /// Physical slot of the most recent real parent.
    pub(super) parent: usize,
    /// Reversible change to the Stockfish placement.
    pub(super) step: MoveStep,
}

/// One real non-castling move in Stockfish piece and square codes.
///
/// Used for replaying a seed chain backward: from a child's board, undoing
/// the step restores the parent's board, and the contacts each piece removal
/// or placement disturbs are exactly the difference between the two
/// positions' contact collections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MoveStep {
    /// Used for holding the origin square of the moving piece.
    pub(super) from: u8,
    /// Used for holding the destination square of the moving piece.
    pub(super) to: u8,
    /// Used for holding the moving piece as it stood on `from`.
    pub(super) moved: u8,
    /// Used for holding the piece standing on `to` afterwards; differs from
    /// `moved` only for a promotion.
    pub(super) placed: u8,
    /// Used for holding the captured piece, or `0` when nothing was captured.
    pub(super) captured: u8,
    /// Used for holding the square the captured piece stood on; differs from `to`
    /// only for en passant. Meaningless when `captured` is `0`.
    pub(super) captured_square: u8,
}

/// Used for recording a made move for both accumulator families.
///
/// # Arguments
///
/// * `mv` - move that was made
/// * `undo` - undo record captured when it was made
///
/// # Returns
///
/// The move in Stockfish codes, or `None` for castling, whose rook squares
/// the undo record does not expose.
pub(super) fn move_step(mv: Move, undo: Undo) -> Option<MoveStep> {
    if undo.was_castle() {
        return None;
    }
    let moved = undo.moved_piece();
    let placed = Piece::new(moved.color, mv.promotion().unwrap_or(moved.kind));
    let (captured, captured_square) = undo.captured().map_or((0, 0), |(piece, square)| {
        (stockfish_piece(piece), stockfish_square(square))
    });
    // Stockfish piece codes are below 16 and squares below 64, so every
    // narrowing below is lossless.
    Some(MoveStep {
        from: stockfish_square(mv.from()) as u8,
        to: stockfish_square(mv.to()) as u8,
        moved: stockfish_piece(moved),
        placed: stockfish_piece(placed),
        captured,
        captured_square: captured_square as u8,
    })
}

impl UpstreamNnue {
    /// Used for evaluating one position from an already-aligned incremental
    /// search slot.
    ///
    /// Both feature families materialize the ply's sums on demand and
    /// combine directly into bias-seeded FC0 scratch.
    ///
    /// # Arguments
    ///
    /// * `state` - worker-local incremental state
    /// * `position` - position whose slot is aligned at `ply`
    /// * `ply` - root-relative ply of `position`
    ///
    /// # Returns
    ///
    /// The decomposed side-to-move prediction in model-native units after each
    /// half's [`super::OUTPUT_SCALE`] division, matching [`Self::predict`].
    ///
    /// Outside the announced search bound, evaluate from the board without
    /// touching the active path.
    pub(super) fn evaluate_incremental(
        &self,
        state: &mut UpstreamNnueSearchState,
        position: &Position,
        ply: usize,
    ) -> UpstreamPrediction {
        let Some(&slot_index) = state.active.get(ply) else {
            return self.predict(position);
        };
        let board = stockfish_board(position);
        // Stockfish numbering is Janus numbering with the rank index flipped,
        // which for a square mask is exactly a byte reversal.
        let occupied = position.occupancy().swap_bytes();
        let king_squares =
            [Color::White, Color::Black].map(|color| stockfish_square(position.king_square(color)));
        debug_assert_eq!(king_squares[WHITE], find_king(&board, WHITE));
        debug_assert_eq!(king_squares[BLACK], find_king(&board, BLACK));
        self.materialize_half_ka_slot(state, &board, king_squares, slot_index);
        self.materialize_threat_slot(state, &board, occupied, king_squares, slot_index);

        let piece_count = position.occupancy().count_ones() as usize;
        debug_assert_eq!(
            piece_count,
            board.pieces().filter(|&piece| piece != 0).count()
        );
        let bucket = bucket(piece_count);
        let stm = position.side_to_move().index();
        let opponent = stm ^ 1;
        let slot = &state.slots[slot_index];
        let threats = &state.threat_slots[slot_index];
        let psqt = network::psqt_difference(&slot.psqt, &threats.psqt, stm, bucket);
        let architecture = &self.stacks[bucket];
        architecture.fc0.initialize_output(&mut state.fc0);
        architecture.fc0.accumulate_combined_perspective(
            &mut state.fc0,
            0,
            &slot.accumulation[stm],
            &threats.accumulation[stm],
        );
        architecture.fc0.accumulate_combined_perspective(
            &mut state.fc0,
            HALF_TRANSFORMED_DIMENSIONS,
            &slot.accumulation[opponent],
            &threats.accumulation[opponent],
        );
        let positional = architecture.propagate_fc0(&state.fc0);
        let prediction = UpstreamPrediction::from_raw(psqt, positional);
        // Sample stable position keys without adding state to the release path.
        #[cfg(debug_assertions)]
        if position.key().trailing_zeros() >= 8 {
            debug_assert_eq!(
                prediction,
                self.predict(position),
                "incremental NNUE slot disagrees with the board at ply {ply}"
            );
        }
        prediction
    }
}

impl UpstreamNnueSearchState {
    /// Used for fallibly allocating bounded per-ply slots and initializing the
    /// root accumulator.
    ///
    /// # Arguments
    ///
    /// * `network` - model supplying the transformer parameters
    /// * `root` - search root position
    /// * `max_plies` - number of per-ply slots to allocate
    ///
    /// # Returns
    ///
    /// A state whose slot zero holds the root's refreshed `HalfKA` sums.
    ///
    /// # Errors
    ///
    /// Returns [`SearchStateError::ResourceExhausted`] when `max_plies` is
    /// zero or `usize::MAX`, or when any complete backing vector cannot be
    /// admitted.
    pub(super) fn try_new(
        network: &UpstreamNnue,
        root: &Position,
        max_plies: usize,
    ) -> Result<Self, SearchStateError> {
        validate_search_plies(max_plies)?;
        let mut state = Self {
            slots: Vec::new(),
            threat_slots: Vec::new(),
            links: Vec::new(),
            active: Vec::new(),
            fc0: [0; FC0_OUTPUT_DIMENSIONS],
            contacts: ActiveThreatInstances::new(),
            step_delta: StepDelta::new(),
            refresh_cache: HalfKaRefreshCache::try_new(&network.transformer.biases)?,
            threat_refresh: try_initialized_vec(4, ThreatRefreshEntry::new)?,
            #[cfg(test)]
            counters: search_counters::SearchCounters::default(),
        };
        state.reset_root(network, root, max_plies)?;
        Ok(state)
    }

    /// Starts a cold incremental path over retained storage. Until a real
    /// move opens a child slot, every logical ply refers to the new root.
    /// A real move replaces the child's dependency and marks its sums
    /// pending before publishing the slot in `active`.
    ///
    /// A refused resize can leave partially resized scratch. The evaluator
    /// keeps it closed until a later call completes the entire reset.
    pub(super) fn reset_root(
        &mut self,
        network: &UpstreamNnue,
        root: &Position,
        max_plies: usize,
    ) -> Result<(), SearchStateError> {
        try_resize_slots(&mut self.slots, max_plies, HalfKaSlot::new)?;
        try_resize_slots(&mut self.threat_slots, max_plies, ThreatSlot::new)?;
        try_resize_slots(&mut self.active, max_plies, || 0)?;
        self.active.fill(0);
        try_resize_slots(&mut self.links, max_plies, || None)?;
        self.links[0] = None;
        self.threat_slots[0].accurate = false;
        for entry in &mut self.threat_refresh {
            entry.valid = false;
        }
        self.refresh_cache.reset(&network.transformer.biases);

        let board = stockfish_board(root);
        let mut root_changed_rows = 0;
        for perspective in [WHITE, BLACK] {
            root_changed_rows += network.transformer.refresh_half_ka_perspective_cached(
                &mut self.slots[0],
                &board,
                perspective,
                &mut self.refresh_cache,
            );
        }
        self.slots[0].accurate = [true; 2];
        #[cfg(test)]
        {
            self.counters = search_counters::SearchCounters::new(root_changed_rows);
        }
        #[cfg(not(test))]
        let _ = root_changed_rows;
        Ok(())
    }

    /// Used for constructing admitted incremental state in tests that
    /// exercise accumulator semantics rather than allocation failure.
    ///
    /// # Arguments
    ///
    /// * `network` - model supplying the transformer parameters
    /// * `root` - search root position
    /// * `max_plies` - positive number of per-ply slots to allocate
    ///
    /// # Returns
    ///
    /// Fully admitted root-aligned state.
    ///
    /// # Panics
    ///
    /// Panics for a zero or `usize::MAX` bound, or if the test process cannot
    /// admit the requested fixed state.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    pub(super) fn new(network: &UpstreamNnue, root: &Position, max_plies: usize) -> Self {
        Self::try_new(network, root, max_plies)
            .expect("test upstream search-state allocation succeeds")
    }

    /// Opens a physical child slot with a shared move record for both feature
    /// families. Reused slots contain stale sums until materialization.
    pub(super) fn move_played(&mut self, mv: Move, undo: Undo, ply: usize) {
        if ply == 0 || ply >= self.active.len() {
            return;
        }
        #[cfg(test)]
        self.counters.record_move();
        self.links[ply] = move_step(mv, undo).map(|step| PlyLink {
            parent: self.active[ply - 1],
            step,
        });
        self.threat_slots[ply].accurate = false;
        self.slots[ply].accurate = [false; 2];
        self.active[ply] = ply;
    }

    /// Used for making a null child share its parent's unchanged piece
    /// accumulators.
    ///
    /// # Arguments
    ///
    /// * `ply` - root-relative child ply. Ignore root and out-of-range hooks.
    pub(super) fn null_move_played(&mut self, ply: usize) {
        if ply == 0 || ply >= self.active.len() {
            return;
        }
        self.active[ply] = self.active[ply - 1];
    }

    /// Used for recording one batch of cached `HalfKA` refreshes in test
    /// builds.
    ///
    /// Release builds keep the call so both configurations share one
    /// control flow; the arguments are simply discarded.
    ///
    /// # Arguments
    ///
    /// * `refreshes` - number of cache-backed perspective refreshes
    /// * `changed_rows` - number of feature rows added or subtracted
    pub(super) fn record_half_ka_refreshes(&mut self, refreshes: usize, changed_rows: usize) {
        #[cfg(test)]
        self.counters
            .record_half_ka_refreshes(refreshes, changed_rows);
        #[cfg(not(test))]
        let _ = (self, refreshes, changed_rows);
    }
}
