//! `FullThreats` contact enumeration and lazily materialised accumulator slots.
//!
//! Enumerates the occupied attacker/victim contacts of a board, both as the
//! canonical sorted [`ThreatInstance`] collection a rebuild starts from and
//! as the per-perspective projected feature list, and owns the ray and leaper
//! tables those enumerators share. [`ThreatSlot`] holds one physical ply's
//! sums and the [`ThreatStep`] that produced it; the `UpstreamNnue` methods
//! here seed a slot from an accurate ancestor by replaying the steps between
//! them backward, or rebuild it from the enumerated contacts, which is what
//! keeps the incremental path equal to a full rebuild. The index tables live
//! in `threat_tables`; the `HalfKA` counterpart in `half_ka`.

use super::network::{add_i8_features, apply_i8_feature_delta};
use super::simd::{self, Backend as _};
use super::{
    color_of, file, find_king, make_piece, on_board, rank, square, type_of, ActiveFeatures,
    ThreatTables, UpstreamNnue, UpstreamNnueSearchState, BISHOP, BLACK, KING, KING_DELTAS, KNIGHT,
    KNIGHT_DELTAS, LAYER_STACKS, NUM_VALID_TARGETS, PAWN, QUEEN, QUEEN_DIRECTIONS, ROOK,
    THREAT_DIMENSIONS, TRANSFORMED_DIMENSIONS, WHITE,
};

/// Used for capping the physical parent links followed while looking for a threat seed.
///
/// Null plies alias slots and add no link, so this is not a logical ply bound.
/// A seed must be accurate and share the observing king's file half, and
/// every slot between it and the child must carry a step (see
/// [`chain_ancestor`]). A seed further away is not used: the perspective is
/// rebuilt through its cache entry instead.
///
/// The limit is a cost choice, not a correctness one; every limit gives the
/// same sums. Replaying costs about one step's contact scan per link, while a
/// cached rebuild costs one enumeration and one merge whatever the distance.
pub(super) const MAX_THREAT_ANCESTOR_GAP: usize = 3;

/// Used for bounding occupied contacts emitted by all non-king attackers
/// on one board.
///
/// Each of at most 64 occupied origins can contribute no more than eight
/// contacts (queen rays, knight jumps, or adjacent king squares). Kings are not
/// emitted as `FullThreats` attackers, so 512 is a conservative fixed bound.
pub(super) const MAX_ACTIVE_THREATS: usize = 64 * 8;

/// Used for sizing the contact-position batches of
/// [`UpstreamNnue::apply_threat_instance_diff`].
///
/// A child's difference from its parent is usually a few dozen contacts, so
/// one batch a sign covers it, and the two 128-byte arrays cost nothing to
/// initialize per call; a longer difference is applied batch by batch.
pub(super) const MERGE_BATCH: usize = 64;

/// Used for reporting whether each [`QUEEN_DIRECTIONS`] entry advances toward
/// higher square indices, which selects the bit scan that finds its blocker.
///
/// A Stockfish square is `rank * 8 + file`, so a direction's index step is
/// `file_delta + 8 * rank_delta`: `(1, 1)` is `+9` and `(1, -1)` is `-7`.
pub(super) const DIRECTION_TOWARD_HIGHER: [bool; 8] =
    [true, false, true, false, true, false, true, false];

/// A coded board together with the occupancy mask that must describe it.
///
/// Used for passing both views of one position to the threat enumerators. They
/// are separate because the search already holds an incrementally maintained
/// mask and rebuilding it per call would undo the saving, and they travel
/// together because a mask that disagrees with the board silently produces
/// wrong contacts -- so the invariant is asserted once, here, in debug builds.
#[derive(Clone, Copy)]
pub(super) struct Placement<'a> {
    /// Used for holding the Stockfish-coded piece placement.
    pub(super) board: &'a [usize; 64],
    /// Used for holding the Stockfish-indexed occupancy mask of `board`.
    pub(super) occupied: u64,
}

impl<'a> Placement<'a> {
    /// Used for pairing a board with a mask a caller already holds.
    pub(super) fn new(board: &'a [usize; 64], occupied: u64) -> Self {
        debug_assert_eq!(occupied, stockfish_occupancy_of(board));
        Self { board, occupied }
    }

    /// Used for pairing a board with a mask derived from it.
    ///
    /// Only the fixtures and profilers take this path; the search always holds
    /// a mask already.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    pub(super) fn of(board: &'a [usize; 64]) -> Self {
        Self::new(board, stockfish_occupancy_of(board))
    }
}

/// Used for finding a slider's first contact in one bit scan per ray.
///
/// `RAY_MASKS[from][d]` is every square strictly beyond `from` along
/// [`QUEEN_DIRECTIONS`]`[d]`. Intersected with occupancy it gives that ray's
/// occupants, and the one nearest `from` is the lowest or highest set bit
/// according to [`DIRECTION_TOWARD_HIGHER`] -- which is exactly the square a
/// square-by-square walk stops at. The first four entries are the bishop
/// directions and the last four the rook directions, matching
/// [`BISHOP_DIRECTIONS`](super::BISHOP_DIRECTIONS) and
/// [`ROOK_DIRECTIONS`](super::ROOK_DIRECTIONS) element for element, so one
/// table serves all three sliders and the emission order is unchanged.
pub(super) static RAY_MASKS: [[u64; 8]; 64] = ray_masks();

/// Used for a knight's geometric targets, indexed by Stockfish origin square.
pub(super) static KNIGHT_ATTACKS: [u64; 64] = jump_attacks(&KNIGHT_DELTAS);

/// Used for a pawn's two capture squares, indexed by color selector and origin.
///
/// Index zero is [`WHITE`], which advances toward higher ranks. The format's
/// pawn-on-pawn push contact is not geometric -- it depends on what occupies
/// the square ahead -- so it is not in this table.
pub(super) static PAWN_ATTACKS: [[u64; 64]; 2] = [pawn_attacks(1), pawn_attacks(-1)];

/// Used for building a leaper's attack table at compile time.
const fn jump_attacks(deltas: &[(i32, i32); 8]) -> [u64; 64] {
    let mut attacks = [0_u64; 64];
    let mut from = 0;
    while from < 64 {
        let mut index = 0;
        while index < 8 {
            let (file_delta, rank_delta) = deltas[index];
            let to_file = (from & 7) as i32 + file_delta;
            let to_rank = (from >> 3) as i32 + rank_delta;
            if to_file >= 0 && to_file < 8 && to_rank >= 0 && to_rank < 8 {
                attacks[from] |= 1_u64 << (to_rank * 8 + to_file);
            }
            index += 1;
        }
        from += 1;
    }
    attacks
}

/// Used for building one color's pawn capture table at compile time.
const fn pawn_attacks(forward: i32) -> [u64; 64] {
    let mut attacks = [0_u64; 64];
    let mut from = 0;
    while from < 64 {
        let to_rank = (from >> 3) as i32 + forward;
        if to_rank >= 0 && to_rank < 8 {
            let mut file_delta = -1;
            while file_delta <= 1 {
                let to_file = (from & 7) as i32 + file_delta;
                if file_delta != 0 && to_file >= 0 && to_file < 8 {
                    attacks[from] |= 1_u64 << (to_rank * 8 + to_file);
                }
                file_delta += 2;
            }
        }
        from += 1;
    }
    attacks
}

/// Used for building [`RAY_MASKS`] at compile time by walking each ray once.
const fn ray_masks() -> [[u64; 8]; 64] {
    let mut masks = [[0_u64; 8]; 64];
    let mut from = 0;
    while from < 64 {
        let mut direction = 0;
        while direction < 8 {
            let (file_delta, rank_delta) = QUEEN_DIRECTIONS[direction];
            let mut to_file = (from & 7) as i32 + file_delta;
            let mut to_rank = (from >> 3) as i32 + rank_delta;
            while to_file >= 0 && to_file < 8 && to_rank >= 0 && to_rank < 8 {
                masks[from][direction] |= 1_u64 << (to_rank * 8 + to_file);
                to_file += file_delta;
                to_rank += rank_delta;
            }
            direction += 1;
        }
        from += 1;
    }
    masks
}

/// One perspective-independent occupied contact in the `FullThreats` feature set.
///
/// The fixed packing orders contacts without allocating and retains every field
/// needed to project the same board relation through either king perspective.
/// Six bits each hold origin and target squares, followed by four bits each for
/// the Stockfish attacker and victim codes.
///
/// **Origin occupies the most significant bits**, so the derived `Ord` orders
/// contacts by origin square first. That is the order the enumerator already
/// walks -- occupancy ascending, and within one origin its targets ascending --
/// which is why [`ActiveThreatInstances`] is sorted by construction and pays no
/// sort. Nothing outside this type reads the layout, and
/// the contact list's order is private to the parent/child merge: the two
/// feature projections are compared as multisets, not as sequences.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct ThreatInstance(u32);

impl ThreatInstance {
    /// Used for padding the area outside the initialized contact prefix with a
    /// zero-valued placeholder.
    pub(super) const EMPTY: Self = Self(0);

    /// Used for packing one occupied attack relation into its canonical sortable form.
    pub(super) fn new(attacker: usize, from: usize, victim: usize, to: usize) -> Self {
        debug_assert!(attacker < 16 && victim < 16 && from < 64 && to < 64);
        Self(
            u32::try_from(victim).unwrap_or(0)
                | (u32::try_from(attacker).unwrap_or(0) << 4)
                | (u32::try_from(to).unwrap_or(0) << 8)
                | (u32::try_from(from).unwrap_or(0) << 14),
        )
    }

    /// Used for returning the attacker origin square.
    pub(super) fn from(self) -> usize {
        ((self.0 >> 14) & 63) as usize
    }

    /// Used for returning the occupied target square.
    pub(super) fn to(self) -> usize {
        ((self.0 >> 8) & 63) as usize
    }

    /// Used for returning the attacking Stockfish piece code.
    pub(super) fn attacker(self) -> usize {
        ((self.0 >> 4) & 15) as usize
    }

    /// Used for returning the attacked Stockfish piece code.
    pub(super) fn victim(self) -> usize {
        (self.0 & 15) as usize
    }

    /// Used for projecting the contact into one king-oriented feature index or sentinel.
    pub(super) fn feature(
        self,
        perspective: usize,
        king_square: usize,
        tables: &ThreatTables,
    ) -> usize {
        tables.threat_index(
            perspective,
            self.attacker(),
            self.from(),
            self.to(),
            self.victim(),
            king_square,
        )
    }
}

/// Fixed-capacity sorted contacts stored with each materialized search slot.
#[derive(Clone, Copy)]
pub(super) struct ActiveThreatInstances {
    /// Used for holding the packed storage whose initialized prefix is kept in
    /// ascending order.
    pub(super) values: [ThreatInstance; MAX_ACTIVE_THREATS],
    /// Used for counting the initialized packed contacts.
    pub(super) len: usize,
}

impl ActiveThreatInstances {
    /// Used for creating an empty contact collection without heap allocation.
    pub(super) const fn new() -> Self {
        Self {
            values: [ThreatInstance::EMPTY; MAX_ACTIVE_THREATS],
            len: 0,
        }
    }

    /// Used for emptying the collection without touching its storage.
    ///
    /// Only the initialized prefix is ever read, so reusing one collection
    /// across materializations replaces a two-kilobyte zero-fill per
    /// evaluation with a single store.
    pub(super) fn clear(&mut self) {
        self.len = 0;
    }

    /// Used for replacing this collection with another's initialized prefix.
    ///
    /// Copies the prefix rather than the whole fixed-capacity array, which is
    /// two kilobytes against roughly a quarter of one for a real position.
    fn copy_prefix_from(&mut self, source: &Self) {
        self.values[..source.len].copy_from_slice(&source.values[..source.len]);
        self.len = source.len;
    }

    /// Used for adding one board-derived contact within the conservative chess bound.
    pub(super) fn push(&mut self, instance: ThreatInstance) {
        assert!(
            self.len < MAX_ACTIVE_THREATS,
            "NNUE threat contact count exceeded its board-derived bound"
        );
        self.values[self.len] = instance;
        self.len += 1;
    }

    /// Used for sorting the initialized prefix and checking the contact
    /// emitter is unique. Checks in debug builds that the collection is
    /// strictly increasing.
    ///
    /// This replaced a `sort_unstable` call. The enumerator now emits contacts
    /// in the order the packing compares in, so the sort became a no-op that
    /// still cost 86-151 ns a materialization; what it was really enforcing was
    /// this invariant, and the merge in `apply_threat_instance_diff` is the
    /// only thing that depends on it. Strict increase also proves distinctness,
    /// which the sort's own assertion used to check separately.
    fn debug_assert_sorted(&self) {
        debug_assert!(
            self.values[..self.len]
                .windows(2)
                .all(|pair| pair[0] < pair[1]),
            "the contact collection must be strictly increasing"
        );
    }

    /// Used for returning the canonical initialized contact prefix.
    pub(super) fn as_slice(&self) -> &[ThreatInstance] {
        &self.values[..self.len]
    }
}

/// Lazily materialized `FullThreats` state for one physical search ply.
///
/// A real move overwrites the child slot's parent link and step and clears
/// `accurate` before any evaluation can reuse its sums. The sums and
/// orientations may still hold a previous sibling's data until
/// materialization completes. Null children alias an existing physical slot
/// instead of invalidating it.
pub(super) struct ThreatSlot {
    /// Used for holding the active threat-row sums for White and Black king perspectives.
    pub(super) accumulation: [[i16; TRANSFORMED_DIMENSIONS]; 2],
    /// Used for holding the material-bucket threat PSQT sums for both perspectives.
    pub(super) psqt: [[i64; LAYER_STACKS]; 2],
    /// Used for recording the file-half orientation of each perspective's king
    /// when sums were built.
    pub(super) orientations: [u8; 2],
    /// Used for referring to the physical parent slot eligible to seed the next
    /// materialization.
    pub(super) parent: Option<usize>,
    /// Shared move record for replaying the placement change in either feature family.
    ///
    /// `None` for the root and for castling, whose rook squares the core
    /// undo record does not expose; a seed chain cannot pass through such a
    /// slot to its parent.
    pub(super) step: Option<ThreatStep>,
    /// Used for tracking whether sums and orientations describe the current placement.
    ///
    /// This is maintained by lifecycle calls, not verified by a position key.
    pub(super) accurate: bool,
}

impl ThreatSlot {
    /// Used for allocating an inaccurate zeroed slot with no parent dependency.
    pub(super) const fn new() -> Self {
        Self {
            accumulation: [[0; TRANSFORMED_DIMENSIONS]; 2],
            psqt: [[0; LAYER_STACKS]; 2],
            orientations: [0; 2],
            parent: None,
            step: None,
            accurate: false,
        }
    }

    /// Makes the retained root require a rebuild with no parent dependency.
    pub(super) fn invalidate_from_root(&mut self) {
        self.parent = None;
        self.step = None;
        self.accurate = false;
    }

    /// Used for marking a reused physical child inaccurate and recording its
    /// active parent and the move that leads there from the parent.
    pub(super) fn invalidate_from(&mut self, parent: usize, step: Option<ThreatStep>) {
        self.parent = Some(parent);
        self.step = step;
        self.accurate = false;
    }
}

/// One real non-castling move in Stockfish piece and square codes.
///
/// Used for replaying a seed chain backward: from a child's board, undoing
/// the step restores the parent's board, and the contacts each piece removal
/// or placement disturbs are exactly the difference between the two
/// positions' contact collections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ThreatStep {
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

impl ThreatStep {
    /// Used for turning `board` and `occupied` from this step's child
    /// placement into its parent's, recording the contacts the step changed
    /// in `delta`.
    ///
    /// The forward move removed the captured piece, then the moving piece,
    /// then placed the moved or promoted piece. Each of those three edits is
    /// measured on the board where its piece stands, in reverse order, so each
    /// sees exactly the board the forward edit saw. The forward difference is
    /// appended to `delta`: contacts the move created to `added`, contacts it
    /// destroyed to `removed`. A contact both destroyed and recreated appears
    /// in both lists; [`StepDelta::sort`] lines such pairs up so the merge
    /// that applies the lists cancels them.
    ///
    /// # Arguments
    ///
    /// * `board` - the child's placement, rewritten to the parent's
    /// * `occupied` - the occupancy of `board`, kept in step with it
    /// * `delta` - difference this step's contacts are appended to
    pub(super) fn replay_backward(
        self,
        board: &mut [usize; 64],
        occupied: &mut u64,
        delta: &mut StepDelta,
    ) {
        let from = usize::from(self.from);
        let to = usize::from(self.to);
        debug_assert_eq!(board[to], usize::from(self.placed));
        piece_contact_delta(Placement::new(board, *occupied), to, true, delta);
        board[to] = 0;
        *occupied &= !(1_u64 << to);
        board[from] = usize::from(self.moved);
        *occupied |= 1_u64 << from;
        piece_contact_delta(Placement::new(board, *occupied), from, false, delta);
        if self.captured != 0 {
            let square = usize::from(self.captured_square);
            debug_assert_eq!(board[square], 0);
            board[square] = usize::from(self.captured);
            *occupied |= 1_u64 << square;
            piece_contact_delta(Placement::new(board, *occupied), square, false, delta);
        }
    }
}

/// Used for bounding the contacts one side of one step's difference can
/// hold.
///
/// One piece edit disturbs at most its own eight contacts, the attacks onto
/// its square (eight slider rays, eight knights, four pawn captures and two
/// pawn pushes) and eight slider x-rays through it. A step makes three edits,
/// so either list stays below 3 * 38 = 114.
pub(super) const MAX_STEP_CONTACTS: usize = 128;

/// Used for bounding the contacts one side of a [`StepDelta`] can hold: the
/// longest chain a seed replays, at the most a step can record.
pub(super) const MAX_CHAIN_CONTACTS: usize = MAX_THREAT_ANCESTOR_GAP * MAX_STEP_CONTACTS;

/// The contact difference of a replayed chain of [`ThreatStep`]s, split by
/// sign.
///
/// Both lists are multisets: a contact a chain creates and later destroys is
/// in each once. Sorted, they apply as one merge that cancels such pairs, so
/// the rows applied are the chain's net difference, exactly what merging the
/// two end positions' contact collections would apply.
pub(super) struct StepDelta {
    /// Used for holding the contacts the forward move created.
    added: [ThreatInstance; MAX_CHAIN_CONTACTS],
    /// Used for counting the initialized entries of `added`.
    added_len: usize,
    /// Used for holding the contacts the forward move destroyed.
    removed: [ThreatInstance; MAX_CHAIN_CONTACTS],
    /// Used for counting the initialized entries of `removed`.
    removed_len: usize,
}

impl StepDelta {
    /// Used for creating an empty difference without heap allocation.
    pub(super) const fn new() -> Self {
        Self {
            added: [ThreatInstance::EMPTY; MAX_CHAIN_CONTACTS],
            added_len: 0,
            removed: [ThreatInstance::EMPTY; MAX_CHAIN_CONTACTS],
            removed_len: 0,
        }
    }

    /// Used for emptying both lists without touching their storage.
    pub(super) fn clear(&mut self) {
        self.added_len = 0;
        self.removed_len = 0;
    }

    /// Used for sorting both lists in place so equal contacts are
    /// adjacent and the lists can be merged.
    pub(super) fn sort(&mut self) {
        self.added[..self.added_len].sort_unstable();
        self.removed[..self.removed_len].sort_unstable();
    }

    /// Used for recording one contact on the side `added` selects.
    fn push(&mut self, instance: ThreatInstance, added: bool) {
        let (values, len) = if added {
            (&mut self.added, &mut self.added_len)
        } else {
            (&mut self.removed, &mut self.removed_len)
        };
        assert!(
            *len < MAX_CHAIN_CONTACTS,
            "a seed chain's threat contact difference exceeded its board-derived bound"
        );
        values[*len] = instance;
        *len += 1;
    }

    /// Used for returning the contacts the forward move created.
    pub(super) fn added(&self) -> &[ThreatInstance] {
        &self.added[..self.added_len]
    }

    /// Used for returning the contacts the forward move destroyed.
    pub(super) fn removed(&self) -> &[ThreatInstance] {
        &self.removed[..self.removed_len]
    }
}

/// Used for the index in [`QUEEN_DIRECTIONS`] of each direction's reverse.
pub(super) static OPPOSITE_DIRECTION: [usize; 8] = opposite_directions();

/// Used for pairing every queen direction with its reverse at compile time.
const fn opposite_directions() -> [usize; 8] {
    let mut opposite = [0_usize; 8];
    let mut direction = 0;
    while direction < 8 {
        let (file_delta, rank_delta) = QUEEN_DIRECTIONS[direction];
        let mut candidate = 0;
        while candidate < 8 {
            let (other_file, other_rank) = QUEEN_DIRECTIONS[candidate];
            if other_file == -file_delta && other_rank == -rank_delta {
                opposite[direction] = candidate;
            }
            candidate += 1;
        }
        direction += 1;
    }
    opposite
}

/// Used for returning the nearest occupied square along one ray, if any.
fn nearest_on_ray(from: usize, direction: usize, occupied: u64) -> Option<usize> {
    let blockers = RAY_MASKS[from][direction] & occupied;
    if blockers == 0 {
        None
    } else if DIRECTION_TOWARD_HIGHER[direction] {
        Some(blockers.trailing_zeros() as usize)
    } else {
        Some(blockers.ilog2() as usize)
    }
}

/// Used for recording how the contact collection changes when the piece
/// on `square` appears (`placed`) or disappears (otherwise).
///
/// Measured on a board where the piece stands. Exactly three kinds of
/// contact depend on it: its own contacts as an attacker, every contact onto
/// its square, and the x-ray contacts of sliders whose ray it blocks, which
/// exist only without it. The first two are created by a placement and
/// destroyed by a removal; the x-rays the other way round. No other contact
/// depends on the square: leaper and pawn-capture contacts depend only on
/// their own target's occupancy, and the pawn push contact only on the
/// square directly ahead, which is this one when the pushing pawn is behind
/// it.
///
/// # Arguments
///
/// * `placement` - a board on which `square` holds the edited piece
/// * `square` - the edited square
/// * `placed` - whether the forward edit placed the piece rather than
///   removed it
/// * `delta` - difference receiving the contacts
fn piece_contact_delta(
    placement: Placement<'_>,
    square: usize,
    placed: bool,
    delta: &mut StepDelta,
) {
    let Placement { board, occupied } = placement;
    let piece = board[square];
    debug_assert_ne!(piece, 0, "the edited square must hold the edited piece");

    let mut targets = contact_targets(placement, piece, square);
    while targets != 0 {
        let to = targets.trailing_zeros() as usize;
        targets &= targets - 1;
        delta.push(ThreatInstance::new(piece, square, board[to], to), placed);
    }

    let mut knights = KNIGHT_ATTACKS[square] & occupied;
    while knights != 0 {
        let from = knights.trailing_zeros() as usize;
        knights &= knights - 1;
        if type_of(board[from]) == KNIGHT {
            delta.push(
                ThreatInstance::new(board[from], from, piece, square),
                placed,
            );
        }
    }
    for color in [WHITE, BLACK] {
        let pawn = make_piece(color, PAWN);
        // A pawn of `color` on `from` captures toward `square` exactly when
        // `square` captures toward `from` as the other color.
        let mut pawns = PAWN_ATTACKS[color ^ 1][square] & occupied;
        while pawns != 0 {
            let from = pawns.trailing_zeros() as usize;
            pawns &= pawns - 1;
            if board[from] == pawn {
                delta.push(ThreatInstance::new(pawn, from, piece, square), placed);
            }
        }
    }
    if type_of(piece) == PAWN {
        // The push contact onto a pawn, from a pawn of either color directly
        // behind it in that pawn's own direction of travel.
        if rank(square) > 0 && board[square - 8] == make_piece(WHITE, PAWN) {
            delta.push(
                ThreatInstance::new(board[square - 8], square - 8, piece, square),
                placed,
            );
        }
        if rank(square) < 7 && board[square + 8] == make_piece(BLACK, PAWN) {
            delta.push(
                ThreatInstance::new(board[square + 8], square + 8, piece, square),
                placed,
            );
        }
    }

    for (direction, &opposite) in OPPOSITE_DIRECTION.iter().enumerate() {
        let Some(from) = nearest_on_ray(square, direction, occupied) else {
            continue;
        };
        let slider = board[from];
        let slides_here = match type_of(slider) {
            QUEEN => true,
            BISHOP => direction < 4,
            ROOK => direction >= 4,
            _ => false,
        };
        if !slides_here {
            continue;
        }
        delta.push(ThreatInstance::new(slider, from, piece, square), placed);
        if let Some(beyond) = nearest_on_ray(square, opposite, occupied) {
            delta.push(
                ThreatInstance::new(slider, from, board[beyond], beyond),
                !placed,
            );
        }
    }
}

/// The last rebuilt sums of one threat perspective in one king orientation.
///
/// A perspective with no seedable ancestor (its king crossed a file half, or
/// every ancestor within [`MAX_THREAT_ANCESTOR_GAP`] is inaccurate) would
/// otherwise add every contact row again. The entry holds the sums and the
/// contacts of the last such position for its `(perspective, orientation)`,
/// so the next one can apply the contact difference instead, as a parent
/// seed does. The feature index depends on the king only through its
/// orientation, so the entry's rows mean the same in every position that
/// shares it, and the sums are the same wrapping total either way.
pub(super) struct ThreatRefreshEntry {
    /// Used for the perspective's transform sums at the recorded contacts.
    pub(super) accumulation: [i16; TRANSFORMED_DIMENSIONS],
    /// Used for holding the exact material-bucket PSQT sums for the recorded contacts.
    pub(super) psqt: [i64; LAYER_STACKS],
    /// Used for the canonical contacts the sums were built from.
    pub(super) instances: ActiveThreatInstances,
    /// Used for tracking whether the entry has recorded any position in this search.
    pub(super) valid: bool,
}

impl ThreatRefreshEntry {
    /// Used for allocating an empty entry that no rebuild may seed from.
    pub(super) const fn new() -> Self {
        Self {
            accumulation: [0; TRANSFORMED_DIMENSIONS],
            psqt: [0; LAYER_STACKS],
            instances: ActiveThreatInstances::new(),
            valid: false,
        }
    }
}

/// Used for selecting the slot one perspective's threat sums should be seeded from.
///
/// The search path is walked upwards from the slot being materialized. A
/// candidate is usable only when its sums are accurate and its king shares
/// `orientation`, because the `FullThreats` feature index depends on the
/// seeding position's king solely through `threat_orientation`; every other
/// property of that position is accounted for by replaying the chain's steps.
/// The first usable candidate ends the walk. A slot without a step (the root,
/// or a castle) ends it unsuccessfully, because the board before it cannot be
/// replayed.
///
/// # Arguments
///
/// * `slots` - per-ply threat slots of the current search path
/// * `slot_index` - slot being materialized
/// * `perspective` - Stockfish color selector of the observing king
/// * `orientation` - file half of the observing king in the new position
///
/// # Returns
///
/// The slot to seed from and the number of steps to replay, or `None` when
/// the perspective must be rebuilt. Null plies alias slots and add no step.
fn chain_ancestor(
    slots: &[ThreatSlot],
    slot_index: usize,
    perspective: usize,
    orientation: u8,
) -> Option<(usize, usize)> {
    let mut current = slot_index;
    for gap in 1..=MAX_THREAT_ANCESTOR_GAP {
        slots[current].step?;
        let index = slots[current].parent.filter(|&index| index < current)?;
        let ancestor = &slots[index];
        if ancestor.accurate && ancestor.orientations[perspective] == orientation {
            return Some((index, gap));
        }
        current = index;
    }
    None
}

/// Used for counting the contacts that differ between two canonical sorted collections.
///
/// This is the number of rows [`UpstreamNnue::apply_threat_instance_diff`]
/// would consider, before the model-validity filter that both it and a full
/// rebuild apply. Comparing it against the unfiltered rebuild width is
/// therefore the consistent comparison, and it needs no index projection.
///
/// # Arguments
///
/// * `left` - contacts of the candidate seed position, ascending
/// * `right` - contacts of the position being materialized, ascending
///
/// # Returns
///
/// The size of the symmetric difference of the two collections.
fn contact_difference_len(left: &[ThreatInstance], right: &[ThreatInstance]) -> usize {
    let mut difference = 0;
    let mut left_index = 0;
    let mut right_index = 0;
    // Cursors and count advance by comparison results, not branches, as in
    // `UpstreamNnue::apply_threat_instance_diff`.
    while left_index < left.len() && right_index < right.len() {
        let a = left[left_index];
        let b = right[right_index];
        difference += usize::from(a != b);
        left_index += usize::from(a <= b);
        right_index += usize::from(b <= a);
    }
    difference + (left.len() - left_index) + (right.len() - right_index)
}

/// Used for returning the only king-square property used by `FullThreats` feature indices.
pub(super) const fn threat_orientation(king_square: usize) -> u8 {
    if file(king_square) < 4 {
        0
    } else {
        1
    }
}

/// Used for enumerating one sorted perspective-independent occupied-contact collection.
///
/// Kings are not `FullThreats` attackers. Invalid attacker/victim classes stay
/// in the contact collection and are filtered only when projected; retaining
/// them keeps the board relation canonical across both perspectives.
///
/// Owning-return convenience for fixtures and profilers. The search path calls
/// [`active_threat_instances_into`] with reusable storage instead, so it pays
/// neither the fixed-capacity array's zero-fill nor a copy of it.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) fn active_threat_instances(board: &[usize; 64]) -> ActiveThreatInstances {
    let mut instances = ActiveThreatInstances::new();
    active_threat_instances_into(Placement::of(board), &mut instances);
    instances
}

/// Used for enumerating the same collection into storage the caller already owns.
///
/// The search path calls this once per materialization with one reusable
/// collection, so neither the fixed-capacity array's zero-fill nor a
/// return-by-value copy of it is paid per evaluation.
///
/// # Arguments
///
/// * `placement` - board and the occupancy mask describing it
/// * `instances` - collection overwritten with the canonical sorted contacts
pub(super) fn active_threat_instances_into(
    placement: Placement<'_>,
    instances: &mut ActiveThreatInstances,
) {
    let Placement { board, occupied } = placement;
    instances.clear();
    let mut remaining = occupied;
    while remaining != 0 {
        let from = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        let attacker = board[from];
        if type_of(attacker) == KING {
            continue;
        }
        // Ascending target order within an ascending origin, which is exactly
        // the order `ThreatInstance`'s packing compares in -- so the collection
        // leaves this loop sorted and no sort is paid.
        let mut targets = contact_targets(placement, attacker, from);
        while targets != 0 {
            let to = targets.trailing_zeros() as usize;
            targets &= targets - 1;
            instances.push(ThreatInstance::new(attacker, from, board[to], to));
        }
    }
    instances.debug_assert_sorted();
}

/// Used for deriving the Stockfish-indexed occupancy mask of a coded board.
///
/// Used by the non-incremental paths and by the debug checks that pin the
/// mask a [`Position`](janus_core::Position) supplies against the board
/// actually being enumerated.
pub(super) fn stockfish_occupancy_of(board: &[usize; 64]) -> u64 {
    let mut occupied = 0_u64;
    for (square, &piece) in board.iter().enumerate() {
        if piece != 0 {
            occupied |= 1_u64 << square;
        }
    }
    occupied
}

/// Used for projecting canonical contacts into one perspective's valid feature indices.
pub(super) fn project_threat_instances(
    instances: &[ThreatInstance],
    perspective: usize,
    king_square: usize,
    tables: &ThreatTables,
) -> ActiveFeatures<MAX_ACTIVE_THREATS> {
    let mut features = ActiveFeatures::new();
    for &instance in instances {
        let feature = instance.feature(perspective, king_square, tables);
        if feature < THREAT_DIMENSIONS {
            features.push(feature);
        }
    }
    features
}

/// Used for enumerating occupied-target `FullThreats` features for one
/// perspective.
///
/// The validated Stockfish piece codes are indexed once into stack-owned origin
/// bitsets. Traversal retains the format's relative-color, piece-type, and
/// ascending-square order, so the resulting fixed-capacity list remains
/// byte-for-byte compatible with scalar board scanning. Contact ordering within
/// each origin is still owned by [`append_threats_from`].
///
/// # Arguments
///
/// * `board` - Stockfish-coded piece placement
/// * `perspective` - Stockfish color selector of the observing king
/// * `tables` - validated `FullThreats` index tables
///
/// # Returns
///
/// The active feature indices in the format's deterministic order.
///
/// # Panics
///
/// Panics if the board lacks the perspective's king.
pub(super) fn active_threats(
    board: &[usize; 64],
    perspective: usize,
    tables: &ThreatTables,
) -> ActiveFeatures<MAX_ACTIVE_THREATS> {
    let king_square = find_king(board, perspective);
    let mut origins_by_piece = [0_u64; NUM_VALID_TARGETS.len()];
    let mut occupied = 0_u64;
    for (from, &piece) in board.iter().enumerate() {
        debug_assert!(piece < origins_by_piece.len());
        if piece != 0 {
            origins_by_piece[piece] |= 1_u64 << from;
            occupied |= 1_u64 << from;
        }
    }
    let placement = Placement::new(board, occupied);

    let mut active = ActiveFeatures::new();
    for color_selector in [WHITE, BLACK] {
        let color = perspective ^ color_selector;
        for piece_type in PAWN..KING {
            let attacker = make_piece(color, piece_type);
            let mut origins = origins_by_piece[attacker];
            while origins != 0 {
                let from = origins.trailing_zeros() as usize;
                origins &= origins - 1;
                append_threats_from(
                    placement,
                    perspective,
                    attacker,
                    from,
                    king_square,
                    tables,
                    &mut active,
                );
            }
        }
    }
    active
}

/// Used for appending occupied targets attacked by one piece, stopping
/// slider rays at first contact.
///
/// # Arguments
///
/// * `placement` - board and the occupancy mask describing it
/// * `perspective` - Stockfish color selector of the observing king
/// * `attacker` - Stockfish piece code at `from`
/// * `from` - Stockfish origin square
/// * `king_square` - Stockfish square of the perspective's king
/// * `tables` - validated `FullThreats` index tables
/// * `active` - destination feature list
pub(super) fn append_threats_from(
    placement: Placement<'_>,
    perspective: usize,
    attacker: usize,
    from: usize,
    king_square: usize,
    tables: &ThreatTables,
    active: &mut ActiveFeatures<MAX_ACTIVE_THREATS>,
) {
    visit_threat_contacts_from(placement, attacker, from, |instance| {
        let index = instance.feature(perspective, king_square, tables);
        if index < THREAT_DIMENSIONS {
            active.push(index);
        }
    });
}

/// Used for collecting one attacker's occupied contacts as a square mask.
///
/// The sorted enumeration path wants its targets in ascending square order, not
/// in the ray order [`visit_threat_contacts_from`] must preserve, so it takes
/// the whole set at once and iterates the mask. Kings are not `FullThreats`
/// attackers and yield nothing.
///
/// # Arguments
///
/// * `placement` - board and the occupancy mask describing it
/// * `attacker` - Stockfish piece code at `from`
/// * `from` - Stockfish origin square
///
/// # Returns
///
/// The occupied squares this attacker contacts.
pub(super) fn contact_targets(placement: Placement<'_>, attacker: usize, from: usize) -> u64 {
    let Placement { board, occupied } = placement;
    let piece_type = type_of(attacker);
    match piece_type {
        PAWN => {
            let mut targets = PAWN_ATTACKS[color_of(attacker)][from] & occupied;
            // The format's pawn-on-pawn push contact: not a capture square, and
            // present only when the square ahead holds a pawn of either color.
            let forward = if color_of(attacker) == WHITE { 1 } else { -1 };
            let next_rank = rank(from) as i32 + forward;
            if (0..8).contains(&next_rank) {
                let ahead = square(file(from), next_rank as usize);
                if type_of(board[ahead]) == PAWN {
                    targets |= 1_u64 << ahead;
                }
            }
            targets
        }
        KNIGHT => KNIGHT_ATTACKS[from] & occupied,
        BISHOP | ROOK | QUEEN => {
            let directions = match piece_type {
                BISHOP => 0..4,
                ROOK => 4..8,
                _ => 0..8,
            };
            let rays = &RAY_MASKS[from];
            let mut targets = 0_u64;
            for direction in directions {
                let blockers = rays[direction] & occupied;
                if blockers == 0 {
                    continue;
                }
                let to = if DIRECTION_TOWARD_HIGHER[direction] {
                    blockers.trailing_zeros()
                } else {
                    blockers.ilog2()
                };
                targets |= 1_u64 << to;
            }
            targets
        }
        _ => 0,
    }
}

/// Used for visiting every occupied contact emitted by one `FullThreats` attacker.
///
/// Slider rays stop at their first occupant, leapers emit only occupied
/// targets, and pawns include the format's pawn-on-pawn push contact. The
/// caller chooses whether to project contacts immediately or retain them for a
/// later parent/child diff.
///
/// Emission order is part of the contract: [`active_threats`] does not sort,
/// so its feature list stays byte-for-byte what a square-by-square board scan
/// produced. Each ray therefore yields its blocker in [`QUEEN_DIRECTIONS`]
/// order, which is what the bit scan reproduces.
///
/// # Arguments
///
/// * `placement` - board and the occupancy mask describing it
/// * `attacker` - Stockfish piece code at `from`
/// * `from` - Stockfish origin square
/// * `visit` - receives each contact in emission order
pub(super) fn visit_threat_contacts_from(
    placement: Placement<'_>,
    attacker: usize,
    from: usize,
    mut visit: impl FnMut(ThreatInstance),
) {
    let Placement { board, occupied } = placement;
    let piece_type = type_of(attacker);
    match piece_type {
        PAWN => {
            let forward = if color_of(attacker) == WHITE { 1 } else { -1 };
            let next_rank = rank(from) as i32 + forward;
            if !(0..8).contains(&next_rank) {
                return;
            }
            for file_delta in [-1, 1] {
                let target_file = file(from) as i32 + file_delta;
                if (0..8).contains(&target_file) {
                    let to = square(target_file as usize, next_rank as usize);
                    if board[to] != 0 {
                        visit(ThreatInstance::new(attacker, from, board[to], to));
                    }
                }
            }
            let to = square(file(from), next_rank as usize);
            if type_of(board[to]) == PAWN {
                visit(ThreatInstance::new(attacker, from, board[to], to));
            }
        }
        KNIGHT | KING => {
            let deltas = if piece_type == KNIGHT {
                &KNIGHT_DELTAS[..]
            } else {
                &KING_DELTAS[..]
            };
            for &(file_delta, rank_delta) in deltas {
                let to_file = file(from) as i32 + file_delta;
                let to_rank = rank(from) as i32 + rank_delta;
                if on_board(to_file, to_rank) {
                    let to = square(to_file as usize, to_rank as usize);
                    if board[to] != 0 {
                        visit(ThreatInstance::new(attacker, from, board[to], to));
                    }
                }
            }
        }
        BISHOP | ROOK | QUEEN => {
            // One masked bit scan per ray replaces the square-by-square walk.
            // `RAY_MASKS` is ordered so these ranges are exactly
            // `BISHOP_DIRECTIONS`, `ROOK_DIRECTIONS` and `QUEEN_DIRECTIONS`.
            let directions = match piece_type {
                BISHOP => 0..4,
                ROOK => 4..8,
                _ => 0..8,
            };
            let rays = &RAY_MASKS[from];
            for direction in directions {
                let blockers = rays[direction] & occupied;
                if blockers == 0 {
                    continue;
                }
                let to = if DIRECTION_TOWARD_HIGHER[direction] {
                    blockers.trailing_zeros() as usize
                } else {
                    blockers.ilog2() as usize
                };
                debug_assert_ne!(board[to], 0, "occupancy must agree with the board");
                visit(ThreatInstance::new(attacker, from, board[to], to));
            }
        }
        _ => {}
    }
}

impl UpstreamNnue {
    /// Used for materializing one inaccurate threat slot from an ancestor seed or a refresh.
    ///
    /// Contact work happens only at a real incremental evaluation. Each
    /// perspective is seeded independently from the nearest accurate ancestor
    /// slot whose king shares this position's file half: that slot's sums are
    /// copied, and the steps between the two are replayed backward from this
    /// position's board, each step's contact difference applied with its
    /// forward sign. Both perspectives share one replay, so a step is measured
    /// once however many perspectives need it. A perspective with no such
    /// ancestor within [`MAX_THREAT_ANCESTOR_GAP`] steps, or whose chain meets
    /// a slot without a step, is rebuilt from this position's canonical
    /// contact set through its rebuild cache entry; only then are this
    /// position's contacts enumerated. The completed slot is exact and
    /// reusable by later calls.
    ///
    /// # Arguments
    ///
    /// * `state` - worker-local incremental state
    /// * `board` - Stockfish-coded piece placement of the new position
    /// * `occupied` - Stockfish-indexed occupancy mask of `board`, supplied by
    ///   the caller because a [`Position`](janus_core::Position) already holds
    ///   it
    /// * `king_squares` - Stockfish king square per perspective, supplied by
    ///   the caller because a [`Position`](janus_core::Position) already knows
    ///   both and scanning the board for them costs two sweeps per evaluation
    /// * `slot_index` - slot to materialize
    ///
    /// # Panics
    ///
    /// Panics only when the slot links break the invariant the ancestor walk
    /// just checked, or when a step's contact difference exceeds its
    /// board-derived bound.
    pub(super) fn materialize_threat_slot(
        &self,
        state: &mut UpstreamNnueSearchState,
        board: &[usize; 64],
        occupied: u64,
        king_squares: [usize; 2],
        slot_index: usize,
    ) {
        if state.threat_slots[slot_index].accurate {
            return;
        }

        let UpstreamNnueSearchState {
            threat_slots,
            contacts,
            threat_refresh,
            step_delta,
            ..
        } = state;
        let orientations = king_squares.map(threat_orientation);
        let sources = [WHITE, BLACK].map(|perspective| {
            chain_ancestor(
                threat_slots,
                slot_index,
                perspective,
                orientations[perspective],
            )
        });

        let (ancestors, children) = threat_slots.split_at_mut(slot_index);
        let child = &mut children[0];
        let mut seed_gaps = [0_usize; 2];
        for perspective in [WHITE, BLACK] {
            if let Some((index, gap)) = sources[perspective] {
                let source = &ancestors[index];
                child.accumulation[perspective].copy_from_slice(&source.accumulation[perspective]);
                child.psqt[perspective] = source.psqt[perspective];
                seed_gaps[perspective] = gap;
            }
        }

        if seed_gaps.iter().any(|&gap| gap > 0) {
            let changed_rows = self.replay_seed_chain(
                ancestors,
                child,
                Placement::new(board, occupied),
                king_squares,
                seed_gaps,
                step_delta,
            );
            #[cfg(test)]
            state.counters.record_threat_replay(changed_rows);
            #[cfg(not(test))]
            let _ = changed_rows;
        }

        if sources.iter().any(Option::is_none) {
            active_threat_instances_into(Placement::new(board, occupied), contacts);
            for perspective in [WHITE, BLACK] {
                if sources[perspective].is_none() {
                    let (rows, cached) = self.rebuild_threat_perspective(
                        &mut threat_refresh
                            [2 * perspective + usize::from(orientations[perspective])],
                        &mut child.accumulation[perspective],
                        &mut child.psqt[perspective],
                        contacts,
                        perspective,
                        king_squares[perspective],
                    );
                    #[cfg(test)]
                    state.counters.record_threat_refresh(rows, cached);
                    #[cfg(not(test))]
                    let _ = (rows, cached);
                }
            }
        }
        child.orientations = orientations;
        child.accurate = true;

        #[cfg(test)]
        state.counters.record_threat_sources(seed_gaps);
    }

    /// Used for replaying a seed chain backward from the child's board and
    /// applying, to each seeded perspective, the net contact difference
    /// between the child and that perspective's seed.
    ///
    /// The child's sums must already hold each seeded perspective's ancestor
    /// sums. The steps' differences accumulate as the replay walks back; when
    /// it reaches a perspective's seed, the accumulated lists are sorted and
    /// merged, so contacts the chain created and destroyed again cost no row.
    ///
    /// # Arguments
    ///
    /// * `ancestors` - slots below the child, holding the chain's steps
    /// * `child` - the slot being materialized
    /// * `placement` - the child's board and occupancy
    /// * `king_squares` - Stockfish king square per perspective
    /// * `seed_gaps` - steps to each perspective's seed, `0` when it has none
    /// * `step_delta` - reusable difference buffer
    ///
    /// # Returns
    ///
    /// The number of model-valid rows applied.
    ///
    /// # Panics
    ///
    /// Panics when the chain lacks a step or link that [`chain_ancestor`]
    /// found.
    fn replay_seed_chain(
        &self,
        ancestors: &[ThreatSlot],
        child: &mut ThreatSlot,
        placement: Placement<'_>,
        king_squares: [usize; 2],
        seed_gaps: [usize; 2],
        step_delta: &mut StepDelta,
    ) -> usize {
        let replay = seed_gaps[WHITE].max(seed_gaps[BLACK]);
        let mut scratch = *placement.board;
        let mut scratch_occupied = placement.occupied;
        let mut step = child.step;
        let mut parent = child.parent;
        let mut changed_rows = 0;
        step_delta.clear();
        for depth in 1..=replay {
            // Invariant: `chain_ancestor` found a step at every depth to its gap.
            #[allow(clippy::expect_used)]
            step.expect("a seed chain has a step at every replayed depth")
                .replay_backward(&mut scratch, &mut scratch_occupied, step_delta);
            for perspective in [WHITE, BLACK] {
                if depth == seed_gaps[perspective] {
                    step_delta.sort();
                    changed_rows += self.apply_threat_instance_diff(
                        &mut child.accumulation[perspective],
                        &mut child.psqt[perspective],
                        step_delta.removed(),
                        step_delta.added(),
                        perspective,
                        king_squares[perspective],
                    );
                }
            }
            if depth < replay {
                // Invariant: `chain_ancestor` followed this link to a deeper seed.
                #[allow(clippy::expect_used)]
                let index = parent.expect("a seed chain has a parent below its seed");
                step = ancestors[index].step;
                parent = ancestors[index].parent;
            }
        }
        changed_rows
    }

    /// Used for rebuilding one perspective that no ancestor can seed, then
    /// recording the result in its rebuild cache entry.
    ///
    /// The entry's sums seed the rebuild when its contacts differ from this
    /// position's by fewer rows than a full rebuild would add; otherwise the
    /// perspective is rebuilt from nothing. Either way the entry then holds
    /// this position, so the next rebuild in the same orientation starts
    /// from it.
    ///
    /// # Arguments
    ///
    /// * `entry` - the rebuild cache entry for this perspective and its king
    ///   orientation
    /// * `accumulation` - the perspective's transform sums, overwritten
    /// * `psqt` - the perspective's PSQT sums, overwritten
    /// * `instances` - this position's canonical contacts
    /// * `perspective` - perspective being rebuilt
    /// * `king_square` - that perspective's Stockfish king square
    ///
    /// # Returns
    ///
    /// The rows applied, and whether the entry seeded the rebuild.
    fn rebuild_threat_perspective(
        &self,
        entry: &mut ThreatRefreshEntry,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        instances: &ActiveThreatInstances,
        perspective: usize,
        king_square: usize,
    ) -> (usize, bool) {
        let cached = entry.valid
            && contact_difference_len(entry.instances.as_slice(), instances.as_slice())
                < instances.as_slice().len();
        let rows = if cached {
            accumulation.copy_from_slice(&entry.accumulation);
            *psqt = entry.psqt;
            self.apply_threat_instance_diff(
                accumulation,
                psqt,
                entry.instances.as_slice(),
                instances.as_slice(),
                perspective,
                king_square,
            )
        } else {
            self.refresh_threat_perspective(
                accumulation,
                psqt,
                instances.as_slice(),
                perspective,
                king_square,
            )
        };
        entry.accumulation.copy_from_slice(accumulation);
        entry.psqt = *psqt;
        entry.instances.copy_prefix_from(instances);
        entry.valid = true;
        (rows, cached)
    }

    /// Used for rebuilding one perspective from a canonical occupied-contact collection.
    ///
    /// # Returns
    ///
    /// The number of model-valid rows accumulated, which is every valid
    /// contact of the perspective. Callers compare it against the changed-row
    /// count of a parent-seeded delta to see how threat row work divides.
    fn refresh_threat_perspective(
        &self,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        instances: &[ThreatInstance],
        perspective: usize,
        king_square: usize,
    ) -> usize {
        accumulation.fill(0);
        psqt.fill(0);
        let features =
            project_threat_instances(instances, perspective, king_square, &self.threat_tables);
        add_i8_features(
            accumulation,
            psqt,
            features.as_slice(),
            &self.transformer.threat_weights,
            &self.transformer.threat_psqt_weights,
        );
        features.as_slice().len()
    }

    /// Used for applying the sorted multiset difference between two contact collections.
    ///
    /// Rows of contacts only `source` holds are subtracted and rows of
    /// contacts only `child` holds are added; equal contacts cancel one for
    /// one. `source` is a rebuild cache entry's contacts and `child` the
    /// position's, or `source` the contacts a seed chain destroyed and
    /// `child` those it created. Feature indices are valid for both because
    /// callers require the seed's king to share the child's file half, which
    /// is the only king property the `FullThreats` index depends on.
    ///
    /// One merge pass walks both sorted collections and records the positions
    /// of contacts only `source` has and contacts only `child` has. The pass
    /// advances its two cursors and its two output counts by comparison
    /// results rather than by branches, so its cost does not depend on how
    /// the collections interleave. Positions are collected in batches of
    /// [`MERGE_BATCH`]; each batch's model-valid rows are then applied,
    /// same-sign rows two at a time so each pair costs one pass over the
    /// 1,024-lane destination. Row order differs from a removed-then-added
    /// walk, but every row is one wrapping addition or subtraction, so the
    /// sums are identical.
    ///
    /// # Returns
    ///
    /// The number of model-valid changed rows applied.
    pub(super) fn apply_threat_instance_diff(
        &self,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        source: &[ThreatInstance],
        child: &[ThreatInstance],
        perspective: usize,
        king_square: usize,
    ) -> usize {
        let mut removed = [0_u16; MERGE_BATCH];
        let mut added = [0_u16; MERGE_BATCH];
        let mut removed_count = 0;
        let mut added_count = 0;
        let mut changed_rows = 0;
        let mut source_index = 0;
        let mut child_index = 0;
        while source_index < source.len() && child_index < child.len() {
            let left = source[source_index];
            let right = child[child_index];
            let only_source = left < right;
            let only_child = right < left;
            // Contact positions are below MAX_ACTIVE_THREATS, far inside u16.
            removed[removed_count] = source_index as u16;
            removed_count += usize::from(only_source);
            added[added_count] = child_index as u16;
            added_count += usize::from(only_child);
            source_index += usize::from(!only_child);
            child_index += usize::from(!only_source);
            if removed_count == MERGE_BATCH || added_count == MERGE_BATCH {
                changed_rows += self.apply_contact_rows(
                    accumulation,
                    psqt,
                    removed[..removed_count]
                        .iter()
                        .map(|&position| source[usize::from(position)]),
                    -1,
                    perspective,
                    king_square,
                );
                changed_rows += self.apply_contact_rows(
                    accumulation,
                    psqt,
                    added[..added_count]
                        .iter()
                        .map(|&position| child[usize::from(position)]),
                    1,
                    perspective,
                    king_square,
                );
                removed_count = 0;
                added_count = 0;
            }
        }
        for index in source_index..source.len() {
            if removed_count == MERGE_BATCH {
                changed_rows += self.apply_contact_rows(
                    accumulation,
                    psqt,
                    removed
                        .iter()
                        .map(|&position| source[usize::from(position)]),
                    -1,
                    perspective,
                    king_square,
                );
                removed_count = 0;
            }
            removed[removed_count] = index as u16;
            removed_count += 1;
        }
        for index in child_index..child.len() {
            if added_count == MERGE_BATCH {
                changed_rows += self.apply_contact_rows(
                    accumulation,
                    psqt,
                    added.iter().map(|&position| child[usize::from(position)]),
                    1,
                    perspective,
                    king_square,
                );
                added_count = 0;
            }
            added[added_count] = index as u16;
            added_count += 1;
        }
        changed_rows += self.apply_contact_rows(
            accumulation,
            psqt,
            removed[..removed_count]
                .iter()
                .map(|&position| source[usize::from(position)]),
            -1,
            perspective,
            king_square,
        );
        changed_rows += self.apply_contact_rows(
            accumulation,
            psqt,
            added[..added_count]
                .iter()
                .map(|&position| child[usize::from(position)]),
            1,
            perspective,
            king_square,
        );
        changed_rows
    }

    /// Used for applying the model-valid rows of a sequence of contacts with one sign.
    ///
    /// # Arguments
    ///
    /// * `accumulation` - 1,024-lane transform sums to update
    /// * `psqt` - material-bucket PSQT sums to update
    /// * `contacts` - the contacts whose rows to apply
    /// * `sign` - exactly `-1` for removed rows or `1` for added rows
    /// * `perspective` - king perspective of the sums
    /// * `king_square` - that perspective's king square
    ///
    /// # Returns
    ///
    /// The number of model-valid rows applied.
    fn apply_contact_rows(
        &self,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        contacts: impl Iterator<Item = ThreatInstance>,
        sign: i32,
        perspective: usize,
        king_square: usize,
    ) -> usize {
        let mut applied = 0;
        let mut pending: Option<usize> = None;
        for contact in contacts {
            let feature = contact.feature(perspective, king_square, &self.threat_tables);
            if feature < THREAT_DIMENSIONS {
                applied += 1;
                if let Some(first) = pending.take() {
                    self.apply_i8_feature_pair(accumulation, psqt, first, feature, sign);
                } else {
                    pending = Some(feature);
                }
            }
        }
        if let Some(feature) = pending {
            apply_i8_feature_delta(
                accumulation,
                psqt,
                feature,
                sign,
                &self.transformer.threat_weights,
                &self.transformer.threat_psqt_weights,
            );
        }
        applied
    }

    /// Used for applying two same-sign `FullThreats` rows in one destination pass.
    ///
    /// # Arguments
    ///
    /// * `accumulation` - 1,024-lane transform sums to update
    /// * `psqt` - material-bucket PSQT sums to update
    /// * `first` - first model-valid threat feature index
    /// * `second` - second model-valid threat feature index
    /// * `sign` - exactly `-1` for removed rows or `1` for added rows
    fn apply_i8_feature_pair(
        &self,
        accumulation: &mut [i16; TRANSFORMED_DIMENSIONS],
        psqt: &mut [i64; LAYER_STACKS],
        first: usize,
        second: usize,
        sign: i32,
    ) {
        debug_assert!(matches!(sign, -1 | 1));
        let weights = &self.transformer.threat_weights;
        let psqt_weights = &self.transformer.threat_psqt_weights;
        let first_base = first * TRANSFORMED_DIMENSIONS;
        let second_base = second * TRANSFORMED_DIMENSIONS;
        let first_row = &weights[first_base..first_base + TRANSFORMED_DIMENSIONS];
        let second_row = &weights[second_base..second_base + TRANSFORMED_DIMENSIONS];
        if sign > 0 {
            simd::Active::acc16_add_i8_row_pair(accumulation, first_row, second_row);
        } else {
            simd::Active::acc16_sub_i8_row_pair(accumulation, first_row, second_row);
        }

        let first_psqt = first * LAYER_STACKS;
        let second_psqt = second * LAYER_STACKS;
        for ((target, &first_weight), &second_weight) in psqt
            .iter_mut()
            .zip(&psqt_weights[first_psqt..first_psqt + LAYER_STACKS])
            .zip(&psqt_weights[second_psqt..second_psqt + LAYER_STACKS])
        {
            *target += i64::from(sign) * (i64::from(first_weight) + i64::from(second_weight));
        }
    }
}
