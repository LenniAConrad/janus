//! `HalfKAv2_hm` feature indexing and incremental accumulator maintenance.
//!
//! Owns the king-relative row index program shared with the small and `sf_19`
//! loaders, the per-ply [`HalfKaSlot`] accumulators and their per-search
//! [`HalfKaRefreshCache`], and the fused child-delta writers.
//! `FeatureTransformer` (in `network`) supplies the weight rows these routines
//! read; the `FullThreats` counterpart lives in `threats`.

use super::simd::{self, Backend as _};
#[cfg(test)]
use super::HALF_KA_DIMENSIONS;
use super::{
    color_of, file, find_king, make_piece, rank, try_initialized_vec, type_of, ActiveFeatures,
    SearchStateError, UpstreamNnue, UpstreamNnueSearchState, BLACK, KING, LAYER_STACKS,
    MAX_ACTIVE_HALF_KA, TRANSFORMED_DIMENSIONS, WHITE,
};
use super::{stockfish_piece, stockfish_square};
#[cfg(test)]
use super::{FeatureTransformer, ALL_PIECES, PAWN};
use janus_core::{Piece, Square};

/// One per-ply `HalfKA` accumulator owned by an alpha-beta worker.
///
/// Holds the bias-seeded piece accumulation and PSQT lanes for both king
/// perspectives; `FullThreats` contributions live in a separate
/// [`ThreatSlot`](super::ThreatSlot).
pub(super) struct HalfKaSlot {
    /// Used for the bias plus active `HalfKA` rows for the White and Black
    /// king perspectives.
    pub(super) accumulation: [[i16; TRANSFORMED_DIMENSIONS]; 2],
    /// Used for holding the exact material-bucket sums of full-range `i32` rows
    /// for both perspectives.
    pub(super) psqt: [[i64; LAYER_STACKS]; 2],
    /// Whether each perspective describes this slot's current placement.
    pub(super) accurate: [bool; 2],
}

impl HalfKaSlot {
    /// Used for allocating zeroed fixed-size accumulator storage.
    ///
    /// # Returns
    ///
    /// A slot with every accumulation and PSQT lane set to zero.
    pub(super) const fn new() -> Self {
        Self {
            accumulation: [[0; TRANSFORMED_DIMENSIONS]; 2],
            psqt: [[0; LAYER_STACKS]; 2],
            accurate: [false; 2],
        }
    }
}

impl UpstreamNnue {
    /// Materializes a requested slot from the nearest accurate ancestor,
    /// independently for each king. A moved anchor or castling breaks the
    /// chain for that perspective, so refresh directly from the target board.
    pub(super) fn materialize_half_ka_slot(
        &self,
        state: &mut UpstreamNnueSearchState,
        board: &[usize; 64],
        king_squares: [usize; 2],
        slot_index: usize,
    ) {
        for perspective in [WHITE, BLACK] {
            let mut ancestor = slot_index;
            while !state.slots[ancestor].accurate[perspective] {
                let dependency = &state.threat_slots[ancestor];
                match (dependency.parent, dependency.step) {
                    (Some(parent), Some(step))
                        if usize::from(step.moved) != make_piece(perspective, KING) =>
                    {
                        ancestor = parent;
                    }
                    _ => {
                        let changed_rows = self.transformer.refresh_half_ka_perspective_cached(
                            &mut state.slots[slot_index],
                            board,
                            perspective,
                            &mut state.refresh_cache,
                        );
                        state.slots[slot_index].accurate[perspective] = true;
                        state.record_half_ka_refreshes(1, changed_rows);
                        ancestor = slot_index;
                        break;
                    }
                }
            }

            // Follow the live path forward, skipping logical null plies.
            // Saving intermediate results lets later siblings reuse the work.
            for child in ancestor + 1..=slot_index {
                if state.active[child] != child {
                    continue;
                }
                let dependency = &state.threat_slots[child];
                #[allow(clippy::expect_used)] // Invariant: replay only crosses recorded real moves.
                let (parent, step) = dependency
                    .parent
                    .zip(dependency.step)
                    .expect("the ancestor walk only crosses recorded real moves");
                let king_square = king_squares[perspective];
                let index = |square, piece| {
                    half_ka_index(
                        perspective,
                        usize::from(square),
                        usize::from(piece),
                        king_square,
                    )
                };
                let (ancestors, children) = state.slots.split_at_mut(child);
                self.transformer.write_half_ka_child_delta(
                    &mut children[0],
                    &ancestors[parent],
                    perspective,
                    index(step.from, step.moved),
                    index(step.to, step.placed),
                    (step.captured != 0).then(|| index(step.captured_square, step.captured)),
                );
                children[0].accurate[perspective] = true;
            }
        }
    }
}

/// Used for counting `HalfKA` refresh cache entries: one per perspective and
/// anchor king square.
///
/// [`half_ka_index`] depends on the anchoring king only through its square
/// (king bucket plus file-half mirror), so one entry per perspective and
/// king square keeps every cached row index valid for the entry's whole
/// lifetime.
pub(super) const HALF_KA_REFRESH_CACHE_ENTRIES: usize = 2 * 64;

/// One `HalfKA` refresh cache entry.
///
/// Stores the last bias-seeded accumulator built for one perspective
/// anchored at one king square, together with the Stockfish-coded piece
/// placement those sums reflect. A later refresh with the same anchor
/// applies only the placement difference instead of re-adding every piece.
/// PSQT sums use `i64`; transformer lanes retain their `i16` wrapping contract.
pub(super) struct HalfKaRefreshEntry {
    /// Used for the cached bias-plus-active-row sums of the anchored
    /// perspective.
    pub(super) accumulation: [i16; TRANSFORMED_DIMENSIONS],
    /// Used for holding the exact material-bucket PSQT sums for the cached
    /// piece placement.
    pub(super) psqt: [i64; LAYER_STACKS],
    /// Used for the Stockfish piece codes the cached sums reflect; `0`
    /// marks an empty square.
    pub(super) board: [u8; 64],
}

/// Per-search `HalfKA` accumulator refresh cache over all anchor king
/// squares.
///
/// Owned by [`UpstreamNnueSearchState`], so its
/// lifetime and reset discipline match the per-ply slots exactly: every
/// [`SearchEvaluator::begin_search`](crate::evaluator::SearchEvaluator::begin_search)
/// starts from bias-seeded empty-board entries, and no cached sums leak across
/// searches.
pub(super) struct HalfKaRefreshCache {
    /// Used for the entries stored row-major as `[perspective][king_square]`.
    pub(super) entries: Vec<HalfKaRefreshEntry>,
}

impl HalfKaRefreshCache {
    /// Used for fallibly allocating a cold cache whose entries reflect empty
    /// boards.
    ///
    /// # Arguments
    ///
    /// * `biases` - transformer biases seeding every cached accumulator
    ///
    /// # Returns
    ///
    /// A cache in which every entry equals a bias-seeded rebuild of an empty
    /// board, so an entry's first use reproduces a cold rebuild exactly.
    ///
    /// # Errors
    ///
    /// Returns [`SearchStateError::ResourceExhausted`] when the complete cache
    /// cannot be admitted.
    pub(super) fn try_new(biases: &[i16]) -> Result<Self, SearchStateError> {
        let mut seeded = [0_i16; TRANSFORMED_DIMENSIONS];
        seeded.copy_from_slice(&biases[..TRANSFORMED_DIMENSIONS]);
        let entries = try_initialized_vec(HALF_KA_REFRESH_CACHE_ENTRIES, || HalfKaRefreshEntry {
            accumulation: seeded,
            psqt: [0; LAYER_STACKS],
            board: [0; 64],
        })?;
        Ok(Self { entries })
    }

    /// Returns every anchor to the bias-seeded empty board.
    pub(super) fn reset(&mut self, biases: &[i16]) {
        for entry in &mut self.entries {
            entry
                .accumulation
                .copy_from_slice(&biases[..TRANSFORMED_DIMENSIONS]);
            entry.psqt.fill(0);
            entry.board.fill(0);
        }
    }

    /// Used for constructing an admitted cache in tests that exercise cache
    /// semantics rather than allocation failure.
    ///
    /// # Arguments
    ///
    /// * `biases` - transformer biases seeding every cached accumulator
    ///
    /// # Returns
    ///
    /// A fully admitted cold cache.
    ///
    /// # Panics
    ///
    /// Panics if the test process cannot admit the fixed cache.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    pub(super) fn new(biases: &[i16]) -> Self {
        Self::try_new(biases).expect("test refresh-cache allocation succeeds")
    }

    /// Used for selecting the entry anchored at one perspective and king
    /// square.
    ///
    /// # Arguments
    ///
    /// * `perspective` - Stockfish color selector of the anchoring king
    /// * `king_square` - Stockfish square of the anchoring king
    ///
    /// # Returns
    ///
    /// The mutable cache entry.
    ///
    /// # Panics
    ///
    /// Panics when `king_square` is not a valid square index; callers pass
    /// squares located by [`find_king`].
    pub(super) fn entry_mut(
        &mut self,
        perspective: usize,
        king_square: usize,
    ) -> &mut HalfKaRefreshEntry {
        &mut self.entries[perspective * 64 + king_square]
    }
}

/// Used for returning one king-relative `HalfKA` row for a piece-square observation.
pub(crate) fn half_ka_feature(
    perspective: usize,
    piece: Piece,
    square: Square,
    king_square: Square,
) -> usize {
    half_ka_index(
        perspective,
        stockfish_square(square),
        stockfish_piece(piece),
        stockfish_square(king_square),
    )
}

/// Used for writing an `i16`-weighted accumulator child without an intermediate copy.
///
/// Every weight slice must have [`TRANSFORMED_DIMENSIONS`] entries. The
/// destination may not alias the parent; per-ply `HalfKA` ownership enforces that
/// invariant. A capture row, when present, is applied last to preserve the
/// established signed operation order, now in `i16` lanes.
pub(super) fn write_half_ka_accumulator_delta(
    child: &mut [i16; TRANSFORMED_DIMENSIONS],
    parent: &[i16; TRANSFORMED_DIMENSIONS],
    removed: &[i16],
    added: &[i16],
    captured: Option<&[i16]>,
) {
    debug_assert_eq!(removed.len(), TRANSFORMED_DIMENSIONS);
    debug_assert_eq!(added.len(), TRANSFORMED_DIMENSIONS);
    debug_assert!(captured.map_or(true, |weights| weights.len() == TRANSFORMED_DIMENSIONS));
    simd::Active::acc16_write_i16_delta(child, parent, removed, added, captured);
}

/// Used for writing the eight material-bucket PSQT lanes for one fused child delta.
///
/// All slices must cover exactly [`LAYER_STACKS`] entries. The update order
/// matches [`write_half_ka_accumulator_delta`], keeping every bucket bit-exact
/// with the former copy and sequential row applications.
pub(super) fn write_half_ka_psqt_delta(
    child: &mut [i64; LAYER_STACKS],
    parent: &[i64; LAYER_STACKS],
    removed: &[i32],
    added: &[i32],
    captured: Option<&[i32]>,
) {
    debug_assert_eq!(removed.len(), LAYER_STACKS);
    debug_assert_eq!(added.len(), LAYER_STACKS);
    debug_assert!(captured.map_or(true, |weights| weights.len() == LAYER_STACKS));
    if let Some(captured) = captured {
        for ((((target, &source), &removed), &added), &captured) in child
            .iter_mut()
            .zip(parent)
            .zip(removed)
            .zip(added)
            .zip(captured)
        {
            *target = source - i64::from(removed) + i64::from(added) - i64::from(captured);
        }
    } else {
        for (((target, &source), &removed), &added) in
            child.iter_mut().zip(parent).zip(removed).zip(added)
        {
            *target = source - i64::from(removed) + i64::from(added);
        }
    }
}

/// Used for adding or removing one king-relative `HalfKA` row and its
/// PSQT lanes.
///
/// # Arguments
///
/// * `slot` - accumulator slot updated in place
/// * `perspective` - Stockfish color selector of the updated side
/// * `piece` - Janus piece whose feature changes
/// * `square` - Janus square the piece occupies or leaves
/// * `king_square` - Janus square of the perspective's king
/// * `sign` - `1` to add the feature, `-1` to remove it
/// * `transformer` - source of the transform and PSQT weight rows
#[cfg(test)]
pub(super) fn apply_half_ka_feature(
    slot: &mut HalfKaSlot,
    perspective: usize,
    piece: Piece,
    square: Square,
    king_square: Square,
    sign: i32,
    transformer: &FeatureTransformer,
) {
    debug_assert!(matches!(sign, -1 | 1));
    let feature = half_ka_feature(perspective, piece, square, king_square);
    let base = feature * TRANSFORMED_DIMENSIONS;
    let row = &transformer.psq_weights[base..base + TRANSFORMED_DIMENSIONS];
    if sign > 0 {
        simd::Active::acc16_add_i16_row(&mut slot.accumulation[perspective], row);
    } else {
        simd::Active::acc16_sub_i16_row(&mut slot.accumulation[perspective], row);
    }
    let psqt_base = feature * LAYER_STACKS;
    for (target, &weight) in slot.psqt[perspective]
        .iter_mut()
        .zip(&transformer.psqt_weights[psqt_base..psqt_base + LAYER_STACKS])
    {
        *target += i64::from(sign) * i64::from(weight);
    }
}

/// Used for enumerating active king-relative `HalfKA` features for one
/// perspective.
///
/// # Arguments
///
/// * `board` - Stockfish-coded piece placement
/// * `perspective` - Stockfish color selector of the anchoring king
///
/// # Returns
///
/// One feature index per occupied square, in ascending square order.
///
/// # Panics
///
/// Panics if the board lacks the perspective's king.
///
/// Each returned index addresses the transform and PSQT tensors directly.
pub(super) fn active_half_ka(
    board: &[usize; 64],
    perspective: usize,
) -> ActiveFeatures<MAX_ACTIVE_HALF_KA> {
    let king_square = find_king(board, perspective);
    let mut active = ActiveFeatures::new();
    for (square, &piece) in board.iter().enumerate() {
        if piece != 0 {
            active.push(half_ka_index(perspective, square, piece, king_square));
        }
    }
    active
}

/// Used for mapping one piece to its perspective- and
/// king-bucket-relative `HalfKA` index.
///
/// The square is flipped for the Black perspective and mirrored when the
/// king stands on files A-D.
///
/// Widened to `pub(crate)` (from private) so the sibling `sf_19` evaluator
/// (`crate::sf19_nnue`) can reuse this exact formula instead of re-deriving
/// it: `HalfKAv2_hm` is byte-for-byte unchanged between the `CURRENT/BIG`
/// and `sf_19` architectures (same hash, same 22,528 rows, same
/// king-bucket table). Every other symbol this function calls stays
/// private; only this entry point needed crate visibility.
///
/// # Arguments
///
/// * `perspective` - Stockfish color selector of the anchoring king
/// * `square` - Stockfish square of the piece
/// * `piece` - Stockfish piece code
/// * `king_square` - Stockfish square of the anchoring king
///
/// # Returns
///
/// The sparse `HalfKA` feature index.
pub(crate) fn half_ka_index(
    perspective: usize,
    square: usize,
    piece: usize,
    king_square: usize,
) -> usize {
    let flip = 56 * perspective;
    let orientation = if file(king_square) < 4 { 7 } else { 0 };
    (square ^ orientation ^ flip)
        + piece_square_offset(perspective, piece)
        + king_bucket(king_square ^ flip)
}

/// Used for computing the relative-color piece-plane offset within a
/// `HalfKA` king bucket.
///
/// # Arguments
///
/// * `perspective` - Stockfish color selector of the anchoring king
/// * `piece` - Stockfish piece code
///
/// # Returns
///
/// The plane offset in squares; both kings share the final plane.
fn piece_square_offset(perspective: usize, piece: usize) -> usize {
    let kind = type_of(piece);
    if kind == KING {
        return 10 * 64;
    }
    let same_color = color_of(piece) == perspective;
    let plane = 2 * (kind - 1) + usize::from(!same_color);
    plane * 64
}

/// Used for computing the horizontally mirrored `HalfKA` king-bucket
/// base.
///
/// # Arguments
///
/// * `square` - perspective-flipped Stockfish king square
///
/// # Returns
///
/// The bucket base offset, each bucket spanning eleven 64-square planes.
pub(super) fn king_bucket(square: usize) -> usize {
    let rank_from_top = 7 - rank(square);
    let mirrored_file = file(square).min(7 - file(square));
    ((rank_from_top * 4) + mirrored_file) * 11 * 64
}

/// Used for the Chebyshev distance between two Stockfish-numbered squares.
///
/// # Returns
///
/// The larger of the file and rank differences -- king adjacency (the two
/// kings included) is exactly a distance of 1.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
fn king_distance(a: usize, b: usize) -> usize {
    file(a).abs_diff(file(b)).max(rank(a).abs_diff(rank(b)))
}

/// Which `HalfKAv2_hm` rows a legal position can ever address.
///
/// Used by tests that pin the partition.
/// Mirrors `ThreatRowSupport`, but `HalfKA`'s dead rows come from chess's
/// own legality rules rather than from a gap in an index program, so the
/// guards in [`half_ka_row_support`] restate those rules at the row level
/// instead of calling a production index function to find its blind spots.
#[cfg(test)]
pub(super) struct HalfKaRowSupport {
    /// Used for holding one flag per row of [`HALF_KA_DIMENSIONS`], true when
    /// some legal perspective/king-square/piece/square tuple addresses it.
    pub(super) addressable: Vec<bool>,
}

/// Used for enumerating every `HalfKA` row a legal position can address.
///
/// Walks perspective, king square, piece and square directly and calls the
/// real [`half_ka_index`] rather than reimplementing its arithmetic, then
/// discards four kinds of tuple no legal position can produce: (a) a piece
/// other than the perspective's own king standing on the king's own square,
/// (b) the own king standing on any other square, (c) the opposing king
/// within one king-move of the perspective's king -- the side not to move
/// would be in check -- and (d) a pawn on the back rank. (a) and (b) are
/// tested together as one "own king exactly occupies its own square"
/// equivalence, which also refuses the opposing king (or any other piece)
/// standing on the perspective's king square, since it is a non-king piece
/// there. Janus's own board representation and move legality already refuse
/// every one of these (`position.rs:732` for (d), `position.rs:737` for
/// (c), and one-piece-per-square plus "both sides have exactly one king" for
/// (a) and (b)), so no caller inside the search can ever ask for a discarded
/// row; the discarding here only has to match those rules, not re-derive
/// them.
///
/// # Returns
///
/// One flag per row of [`HALF_KA_DIMENSIONS`], true where some kept tuple
/// addresses it.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) fn half_ka_row_support() -> HalfKaRowSupport {
    let mut addressable = vec![false; HALF_KA_DIMENSIONS];
    for perspective in [WHITE, BLACK] {
        let own_king = make_piece(perspective, KING);
        let opposing_king = make_piece(perspective ^ 1, KING);
        for king_square in 0..64 {
            for piece in ALL_PIECES {
                let is_own_king = piece == own_king;
                for square in 0..64 {
                    if is_own_king != (square == king_square) {
                        // (a) a non-king piece on the king's own square, or
                        // (b) the own king anywhere but its own square.
                        continue;
                    }
                    if piece == opposing_king && king_distance(square, king_square) <= 1 {
                        continue;
                    }
                    if type_of(piece) == PAWN && matches!(rank(square), 0 | 7) {
                        continue;
                    }
                    addressable[half_ka_index(perspective, square, piece, king_square)] = true;
                }
            }
        }
    }
    HalfKaRowSupport { addressable }
}
