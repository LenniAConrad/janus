//! Board geometry, canonical attacker/victim contacts and their projection
//! onto the two king orientations of `FullThreats`.

use super::{
    color_of, file, find_king, make_piece, on_board, rank, square, type_of, ActiveFeatures,
    StockfishBoard, ThreatTables, BISHOP, BLACK, KING, KING_DELTAS, KNIGHT, KNIGHT_DELTAS,
    NUM_VALID_TARGETS, PAWN, QUEEN, QUEEN_DIRECTIONS, ROOK, THREAT_DIMENSIONS, WHITE,
};

/// Used for bounding occupied contacts emitted by all non-king attackers
/// on one board.
///
/// Each of at most 64 occupied origins can contribute no more than eight
/// contacts (queen rays, knight jumps, or adjacent king squares). Kings are not
/// emitted as `FullThreats` attackers, so 512 is a conservative fixed bound.
pub(super) const MAX_ACTIVE_THREATS: usize = 64 * 8;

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
    pub(super) board: &'a StockfishBoard,
    /// Used for holding the Stockfish-indexed occupancy mask of `board`.
    pub(super) occupied: u64,
}

impl<'a> Placement<'a> {
    /// Used for pairing a board with a mask a caller already holds.
    pub(super) fn new(board: &'a StockfishBoard, occupied: u64) -> Self {
        debug_assert_eq!(occupied, stockfish_occupancy_of(board));
        Self { board, occupied }
    }

    /// Used for pairing a board with a mask derived from it.
    ///
    /// Only the fixtures and profilers take this path; the search always holds
    /// a mask already.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    pub(super) fn of(board: &'a StockfishBoard) -> Self {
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
    pub(super) fn copy_prefix_from(&mut self, source: &Self) {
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
pub(super) fn active_threat_instances(board: &StockfishBoard) -> ActiveThreatInstances {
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
        let attacker = board.piece(from);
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
            instances.push(ThreatInstance::new(attacker, from, board.piece(to), to));
        }
    }
    instances.debug_assert_sorted();
}

/// Used for deriving the Stockfish-indexed occupancy mask of a coded board.
///
/// Used by the non-incremental paths and by the debug checks that pin the
/// mask a [`Position`](janus_core::Position) supplies against the board
/// actually being enumerated.
pub(super) fn stockfish_occupancy_of(board: &StockfishBoard) -> u64 {
    let mut occupied = 0_u64;
    for (square, piece) in board.pieces().enumerate() {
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
    board: &StockfishBoard,
    perspective: usize,
    tables: &ThreatTables,
) -> ActiveFeatures<MAX_ACTIVE_THREATS> {
    let king_square = find_king(board, perspective);
    let mut origins_by_piece = [0_u64; NUM_VALID_TARGETS.len()];
    let mut occupied = 0_u64;
    for (from, piece) in board.pieces().enumerate() {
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
                if type_of(board.piece(ahead)) == PAWN {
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
                    if board.piece(to) != 0 {
                        visit(ThreatInstance::new(attacker, from, board.piece(to), to));
                    }
                }
            }
            let to = square(file(from), next_rank as usize);
            if type_of(board.piece(to)) == PAWN {
                visit(ThreatInstance::new(attacker, from, board.piece(to), to));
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
                    if board.piece(to) != 0 {
                        visit(ThreatInstance::new(attacker, from, board.piece(to), to));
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
                debug_assert_ne!(board.piece(to), 0, "occupancy must agree with the board");
                visit(ThreatInstance::new(attacker, from, board.piece(to), to));
            }
        }
        _ => {}
    }
}
