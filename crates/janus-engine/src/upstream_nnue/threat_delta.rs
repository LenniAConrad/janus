//! Record only the contact changes along a bounded sequence of real moves.

use super::contacts::{
    Placement, ThreatInstance, DIRECTION_TOWARD_HIGHER, KNIGHT_ATTACKS, OPPOSITE_DIRECTION,
    PAWN_ATTACKS, RAY_MASKS,
};
use super::{contacts::contact_targets, rank, StockfishBoard};
use super::{
    make_piece, search_state::MoveStep, threats::MAX_THREAT_ANCESTOR_GAP, type_of, BISHOP, BLACK,
    KNIGHT, PAWN, QUEEN, ROOK, WHITE,
};

impl MoveStep {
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
        board: &mut StockfishBoard,
        occupied: &mut u64,
        delta: &mut StepDelta,
    ) {
        let from = usize::from(self.from);
        let to = usize::from(self.to);
        debug_assert_eq!(board.codes[to], self.placed);
        piece_contact_delta(Placement::new(board, *occupied), to, true, delta);
        board.codes[to] = 0;
        *occupied &= !(1_u64 << to);
        board.codes[from] = self.moved;
        *occupied |= 1_u64 << from;
        piece_contact_delta(Placement::new(board, *occupied), from, false, delta);
        if self.captured != 0 {
            let square = usize::from(self.captured_square);
            debug_assert_eq!(board.piece(square), 0);
            board.codes[square] = self.captured;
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

/// The contact difference of a replayed chain of [`MoveStep`]s, split by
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
    let piece = board.piece(square);
    debug_assert_ne!(piece, 0, "the edited square must hold the edited piece");

    let mut targets = contact_targets(placement, piece, square);
    while targets != 0 {
        let to = targets.trailing_zeros() as usize;
        targets &= targets - 1;
        delta.push(
            ThreatInstance::new(piece, square, board.piece(to), to),
            placed,
        );
    }

    let mut knights = KNIGHT_ATTACKS[square] & occupied;
    while knights != 0 {
        let from = knights.trailing_zeros() as usize;
        knights &= knights - 1;
        if type_of(board.piece(from)) == KNIGHT {
            delta.push(
                ThreatInstance::new(board.piece(from), from, piece, square),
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
            if board.piece(from) == pawn {
                delta.push(ThreatInstance::new(pawn, from, piece, square), placed);
            }
        }
    }
    if type_of(piece) == PAWN {
        // The push contact onto a pawn, from a pawn of either color directly
        // behind it in that pawn's own direction of travel.
        if rank(square) > 0 && board.piece(square - 8) == make_piece(WHITE, PAWN) {
            delta.push(
                ThreatInstance::new(board.piece(square - 8), square - 8, piece, square),
                placed,
            );
        }
        if rank(square) < 7 && board.piece(square + 8) == make_piece(BLACK, PAWN) {
            delta.push(
                ThreatInstance::new(board.piece(square + 8), square + 8, piece, square),
                placed,
            );
        }
    }

    for (direction, &opposite) in OPPOSITE_DIRECTION.iter().enumerate() {
        let Some(from) = nearest_on_ray(square, direction, occupied) else {
            continue;
        };
        let slider = board.piece(from);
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
                ThreatInstance::new(slider, from, board.piece(beyond), beyond),
                !placed,
            );
        }
    }
}
