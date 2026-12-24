//! `FullThreats` and `PP_3Wide` row index programs for the `sf_19` transformer.
//!
//! Owns the two sparse index programs that decide which feature-transformer
//! rows a position activates: the process-wide [`Sf19ThreatTables`] with the
//! contact enumeration that consumes them (spec section 5b), and the pawn-pair
//! enumeration and per-perspective projection of `PP_3Wide` (spec section 5c).
//! Both share one king-relative orientation mask. Every function here is a
//! pure function of a position and its Stockfish-coded board. It returns row indices
//! below [`THREAT_INPUT_DIMENSIONS`] or `PAIR_INPUT_DIMENSIONS` and never reads a
//! weight, so callers may sum the rows in any order.
//!
//! The full-rebuild transform in the parent module calls the threat and pair
//! programs together; the evaluator calls only the pair program, because its
//! per-ply slots keep `FullThreats` out of the incremental state. The
//! `HalfKAv2_hm` program is reused from `upstream_nnue` rather than repeated
//! here, and the `kernels` module adds the rows these programs name.

use std::sync::OnceLock;

use janus_core::{PieceKind, Position, Square};

use super::THREAT_INPUT_DIMENSIONS;
pub(super) use crate::upstream_nnue::threat_orientation;
#[cfg(test)]
use crate::upstream_nnue::{
    color_of, find_king, on_board, rank, square, visit_slider_targets, BISHOP, KING, KNIGHT,
    KNIGHT_DELTAS, QUEEN, ROOK, WHITE,
};
use crate::upstream_nnue::{
    file, make_piece, stockfish_square, type_of, StockfishBoard, ThreatTables, BLACK, PAWN,
};

/// Used for counting `FullThreats`'s attacked-piece class lanes per attacker
/// piece code (spec section 5b): `sf_19`'s pawn row drops from six to four
/// because a pawn is no longer a valid attacked class for a pawn attacker.
pub(super) const NUM_VALID_TARGETS: [usize; 16] =
    [0, 4, 10, 8, 8, 10, 0, 0, 0, 4, 10, 8, 8, 10, 0, 0];

/// Used for mapping `FullThreats`'s attacker/attacked classes (spec section
/// 5b), indexed `[attacker_type - 1][attacked_type - 1]`; `-1` excludes a
/// combination. Only the pawn row (index `0`) differs from the sibling
/// `CURRENT/BIG` architecture's own map.
pub(super) const THREAT_MAP: [[i32; 6]; 6] = [
    [-1, 0, -1, 1, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [-1, -1, -1, -1, -1, -1],
];

/// SF19 excludes pawn-on-pawn contacts. Omitting the forward square
/// leaves 84 target squares per pawn colour (spec section 5b).
/// The row count distinguishes this type from the CURRENT/BIG table.
pub(super) type Sf19ThreatTables = ThreatTables<THREAT_INPUT_DIMENSIONS>;

/// Used for caching the reconstructed `sf_19` `FullThreats` tables process-wide.
///
/// The tables depend on nothing but this module's own constants, so they
/// are built once, lazily, on first use rather than on every
/// [`Sf19Nnue::predict_all_buckets`](super::Sf19Nnue::predict_all_buckets) call.
static SF19_THREAT_TABLES: OnceLock<Sf19ThreatTables> = OnceLock::new();

/// Used for retrieving the process-wide `sf_19` `FullThreats` tables,
/// building them on first use.
pub(super) fn sf19_threat_tables() -> &'static Sf19ThreatTables {
    SF19_THREAT_TABLES.get_or_init(|| {
        Sf19ThreatTables::build(&NUM_VALID_TARGETS, &THREAT_MAP, vec![0; 16 * 64 * 64])
    })
}

/// A contact is a geometric attack on an occupied square. Include friendly
/// blockers, ignore pins, and project the same contact into both perspectives.
/// The SF19 pawn map excludes pawn-on-pawn rows, including forward pushes.
pub(super) fn visit_active_threats(
    position: &Position,
    board: &StockfishBoard,
    kings: [usize; 2],
    mut visit: impl FnMut(usize, usize),
) {
    let tables = sf19_threat_tables();
    let occupied = position.occupancy();
    for origin in Square::in_bitboard(occupied) {
        let Some(piece) = position.piece_at(origin) else {
            continue;
        };
        if piece.kind == PieceKind::King {
            continue;
        }
        let from = stockfish_square(origin);
        let contacts = position.attacks_for_piece(origin, piece) & occupied;
        for target in Square::in_bitboard(contacts) {
            let to = stockfish_square(target);
            for (perspective, king) in kings.into_iter().enumerate() {
                let index = tables.threat_index(
                    perspective,
                    board.piece(from),
                    from,
                    to,
                    board.piece(to),
                    king,
                );
                if index < THREAT_INPUT_DIMENSIONS {
                    visit(perspective, index);
                }
            }
        }
    }
}

// Keep the independent ray walk as a test oracle for the bitboard path.
/// Used for visiting every occupied contact one `FullThreats` attacker
/// makes, stopping slider rays at their first occupant (spec section 5b).
///
/// Unlike the sibling `upstream_nnue` module's equivalent
/// `visit_threat_contacts_from`, this does not special-case a pawn's
/// forward-push square: under `sf_19`'s class map, attacker = pawn,
/// attacked = pawn is always excluded (see [`Sf19ThreatTables`]'s
/// documentation), so that contact could never survive
/// [`Sf19ThreatTables::threat_index`]'s filtering anyway. King is never
/// queried as an attacker (`FullThreats`'s active-feature scan only walks
/// pawn through queen; a king attacker's class-map row is entirely `-1`),
/// so no king branch is needed here either.
///
/// # Arguments
///
/// * `board` - Stockfish-coded piece placement
/// * `attacker` - Stockfish piece code at `from`
/// * `from` - Stockfish origin square
/// * `visit` - called with `(attacked piece code, destination square)`
///   for every occupied contact
#[cfg(test)]
fn visit_full_threats_contacts(
    board: &StockfishBoard,
    attacker: usize,
    from: usize,
    mut visit: impl FnMut(usize, usize),
) {
    match type_of(attacker) {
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
                        visit(board.piece(to), to);
                    }
                }
            }
        }
        KNIGHT => {
            for &(file_delta, rank_delta) in &KNIGHT_DELTAS {
                let target_file = file(from) as i32 + file_delta;
                let target_rank = rank(from) as i32 + rank_delta;
                if on_board(target_file, target_rank) {
                    let to = square(target_file as usize, target_rank as usize);
                    if board.piece(to) != 0 {
                        visit(board.piece(to), to);
                    }
                }
            }
        }
        BISHOP | ROOK | QUEEN => {
            visit_slider_targets(type_of(attacker), from, |to| {
                let attacked = board.piece(to);
                if attacked == 0 {
                    return true;
                }
                visit(attacked, to);
                false
            });
        }
        _ => {}
    }
}

/// Used for enumerating one perspective's active `FullThreats` features
/// for the whole board.
///
/// Traversal order (piece type, then color, then ascending square) does
/// not need to match Stockfish's own incremental-update scan order: this
/// is a full, non-incremental rebuild that only sums weight rows into an
/// accumulator, and integer addition is commutative, so any traversal
/// order that visits the same *set* of active features once each gives
/// the identical accumulator.
///
/// # Arguments
///
/// * `board` - Stockfish-coded piece placement
/// * `perspective` - Stockfish color selector of the observing king
/// * `tables` - the reconstructed `sf_19` `FullThreats` tables
///
/// # Returns
///
/// The active feature indices, each below [`THREAT_INPUT_DIMENSIONS`].
#[cfg(test)]
pub(super) fn active_full_threats(
    board: &StockfishBoard,
    perspective: usize,
    tables: &Sf19ThreatTables,
) -> Vec<usize> {
    let king_square = find_king(board, perspective);
    let mut active = Vec::new();
    // One pass over the board, not one per attacker code. Both colours
    // encode the piece type in the low three bits - White as `type`, Black
    // as `type + 8` - so `occupant & 7` names the type for either, and the
    // two king codes are the only non-empty ones this program skips.
    //
    // The emitted set is the same either way; only its order differs, and
    // every consumer sums it with plain `+=`, which is order-independent.
    for (from, occupant) in board.pieces().enumerate() {
        if occupant == 0 || occupant & 7 == KING {
            continue;
        }
        visit_full_threats_contacts(board, occupant, from, |attacked, to| {
            let index = tables.threat_index(perspective, occupant, from, to, attacked, king_square);
            if index < THREAT_INPUT_DIMENSIONS {
                active.push(index);
            }
        });
    }
    active
}

/// Used for numbering a pawn's identity within `PP_3Wide`'s 96-id space
/// (spec section 5c): forty-eight ranks-2-7 squares per color.
///
/// # Arguments
///
/// * `color` - Stockfish color selector, already perspective-relative
/// * `square` - Stockfish square, already perspective-oriented, always in
///   `SQ_A2..=SQ_H7` for a real pawn under any combination of this
///   module's orientation flips (see [`Pawns::rows`])
///
/// # Returns
///
/// The pawn id, in `0..96`.
const fn pawn_id(color: usize, square: usize) -> usize {
    48 * color + (square - 8)
}

/// Pawn placement in Stockfish square order. Both perspectives share these
/// masks. A pair is eligible when its files are equal or adjacent.
#[derive(Clone, Copy)]
pub(super) struct Pawns {
    all: u64,
    black: u64,
}

impl Pawns {
    pub(super) fn from_board(board: &StockfishBoard) -> Self {
        let mut pawns = Self { all: 0, black: 0 };
        for (square, piece) in board.pieces().enumerate() {
            if type_of(piece) == PAWN {
                pawns.all |= 1_u64 << square;
                if piece == make_piece(BLACK, PAWN) {
                    pawns.black |= 1_u64 << square;
                }
            }
        }
        pawns
    }

    /// Emit the triangular `PP_3Wide` index once per unordered pair. Removing
    /// the first pawn before selecting partners excludes self-pairs and
    /// duplicates, including when both pawns belong to the same side.
    pub(super) fn rows(
        self,
        perspective: usize,
        king_square: usize,
    ) -> impl Iterator<Item = usize> {
        let orientation = threat_orientation(king_square, perspective);
        let id = move |sq: usize| {
            let color = usize::from(self.black & (1_u64 << sq) != 0);
            pawn_id(color ^ perspective, sq ^ orientation)
        };
        let mut remaining = self.all;
        let mut partners = 0_u64;
        let mut first = 0;
        std::iter::from_fn(move || {
            while partners == 0 {
                if remaining == 0 {
                    return None;
                }
                let sq = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                first = id(sq);
                let file_bit = 1_u8 << file(sq);
                let files = file_bit | (file_bit << 1) | (file_bit >> 1);
                partners = remaining & (0x0101_0101_0101_0101 * u64::from(files));
            }
            let second = id(partners.trailing_zeros() as usize);
            partners &= partners - 1;
            let high = first.max(second);
            Some(high * (high - 1) / 2 + first.min(second))
        })
    }
}

/// Compare both row multisets with independent ray walks and all pawn
/// combinations. Sorting keeps duplicate rows visible to the comparison.
#[cfg(test)]
#[test]
#[allow(clippy::unwrap_used)]
fn bitboard_rows_match_the_reference_for_both_perspectives() {
    let tables = sf19_threat_tables();
    let mut random = 17_u16;
    for _ in 0..16 {
        let mut position = Position::start();
        for _ in 0..64 {
            let board = crate::upstream_nnue::stockfish_board(&position);
            let kings = [WHITE, BLACK].map(|side| find_king(&board, side));
            let mut rows = [Vec::new(), Vec::new()];
            visit_active_threats(&position, &board, kings, |side, row| rows[side].push(row));
            for side in [WHITE, BLACK] {
                let mut expected = active_full_threats(&board, side, tables);
                expected.sort_unstable();
                rows[side].sort_unstable();
                assert_eq!(rows[side], expected, "{}", position.to_fen());

                let orientation = threat_orientation(kings[side], side);
                let id = |sq: usize| pawn_id(color_of(board.piece(sq)) ^ side, sq ^ orientation);
                expected.clear();
                for a in 0..64 {
                    if type_of(board.piece(a)) != PAWN {
                        continue;
                    }
                    for (b, piece) in board.pieces().enumerate().skip(a + 1) {
                        if type_of(piece) == PAWN && file(a).abs_diff(file(b)) <= 1 {
                            let high = id(a).max(id(b));
                            expected.push(high * (high - 1) / 2 + id(a).min(id(b)));
                        }
                    }
                }
                let mut actual: Vec<_> =
                    Pawns::from_board(&board).rows(side, kings[side]).collect();
                actual.sort_unstable();
                expected.sort_unstable();
                assert_eq!(actual, expected, "{}", position.to_fen());
            }
            let moves = position.legal_moves();
            if moves.is_empty() {
                break;
            }
            random = random.wrapping_mul(25173).wrapping_add(13849);
            position
                .make_move(moves[usize::from(random) % moves.len()])
                .unwrap();
        }
    }
}
