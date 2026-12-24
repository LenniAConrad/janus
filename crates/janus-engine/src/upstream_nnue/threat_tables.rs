//! Stockfish `FullThreats` tables shared by CURRENT/BIG and SF19.
//! Each format supplies its own class map, target counts and row limit.
//! Both number targets in ascending Stockfish square order.

use janus_core::Square;

use super::{
    color_of, file, on_board, rank, reserve_exact, square, type_of, visit_slider_targets,
    UpstreamNnueError, ALL_PIECES, BISHOP, KING, KING_DELTAS, KNIGHT, KNIGHT_DELTAS,
    NUM_VALID_TARGETS, PAWN, QUEEN, ROOK, THREAT_DIMENSIONS, THREAT_MAP, WHITE,
};

/// Lookup tables reproducing Stockfish `FullThreats` feature ordering.
///
/// Invalid pairs use the format's row count as a sentinel.
/// Valid indices are assembled from an attacker/target
/// class base, an origin-square prefix, and a deterministic target order.
pub(crate) struct ThreatTables<const DIMENSIONS: usize = THREAT_DIMENSIONS> {
    /// Used for the per-class feature stride of each attacker piece code:
    /// its pseudo-target total over valid origin squares (pawn back ranks
    /// excluded).
    pub(crate) helper_piece_offsets: [usize; 16],
    /// Used for the global feature-space base per attacker piece code.
    pub(super) helper_global_offsets: [usize; 16],
    /// Used for the prefix offset for each attacker piece code and origin
    /// square.
    offsets: [[usize; 64]; 16],
    /// Used for the base selected by oriented attacker, attacked piece,
    /// and square ordering.
    pub(crate) index_lut1: [[[usize; 2]; 16]; 16],
    /// Used for the target-order rank indexed by piece code, origin, and
    /// destination.
    index_lut2: Vec<u8>,
}

impl ThreatTables {
    /// Used for reconstructing the immutable CURRENT `FullThreats`
    /// ordering tables.
    ///
    /// Walks every piece code and origin square in serialization order,
    /// recording per-square prefix offsets, target-order ranks, and
    /// attacker/attacked class bases.
    ///
    /// # Returns
    ///
    /// The fully populated tables.
    ///
    /// # Errors
    ///
    /// Returns an error when the target-order table allocation fails.
    pub(super) fn current() -> Result<Self, UpstreamNnueError> {
        let index_lut2_length = 16 * 64 * 64;
        let mut index_lut2 = Vec::new();
        reserve_exact(
            &mut index_lut2,
            index_lut2_length,
            "FullThreats target-order table",
        )?;
        index_lut2.resize(index_lut2_length, 0);
        Ok(Self::build(&NUM_VALID_TARGETS, &THREAT_MAP, index_lut2))
    }
}

impl<const DIMENSIONS: usize> ThreatTables<DIMENSIONS> {
    /// Build the origin prefixes, target ranks and class offsets once.
    /// The caller supplies storage so CURRENT/BIG can report allocation
    /// failure and SF19 can keep its process-wide lazy table.
    ///
    /// # Arguments
    ///
    /// * `target_counts` - number of classes for each attacker code
    /// * `class_map` - victim classes by piece type, negative for excluded pairs
    /// * `index_lut2` - zeroed storage for each piece, origin and destination
    pub(crate) fn build(
        target_counts: &[usize; 16],
        class_map: &[[i32; 6]; 6],
        index_lut2: Vec<u8>,
    ) -> Self {
        debug_assert_eq!(index_lut2.len(), 16 * 64 * 64);
        let mut tables = Self {
            helper_piece_offsets: [0; 16],
            helper_global_offsets: [0; 16],
            offsets: [[0; 64]; 16],
            index_lut1: [[[DIMENSIONS; 2]; 16]; 16],
            index_lut2,
        };
        // Only CURRENT/BIG has a pawn-on-pawn class. Its ordering
        // includes the forward square as well as both diagonals.
        let pawn_push = class_map[PAWN - 1][PAWN - 1] >= 0;
        let mut cumulative_offset = 0;
        for piece in ALL_PIECES {
            let mut cumulative_piece_offset = 0;
            for from in 0..64 {
                tables.offsets[piece][from] = cumulative_piece_offset;
                let targets = pseudo_targets(type_of(piece), color_of(piece), from, pawn_push);
                let count = targets.len();
                // At most 27 targets (a queen on an empty board).
                for (order, target) in (0_u8..).zip(targets) {
                    tables.index_lut2[target_order_offset(piece, from, target)] = order;
                }
                if type_of(piece) != PAWN || (8..=55).contains(&from) {
                    cumulative_piece_offset += count;
                }
            }
            tables.helper_piece_offsets[piece] = cumulative_piece_offset;
            tables.helper_global_offsets[piece] = cumulative_offset;
            cumulative_offset += target_counts[piece] * cumulative_piece_offset;
        }
        debug_assert_eq!(cumulative_offset, DIMENSIONS);

        for attacker in ALL_PIECES {
            for attacked in ALL_PIECES {
                let attacker_type = type_of(attacker);
                let attacked_type = type_of(attacked);
                let Ok(mapped) = usize::try_from(class_map[attacker_type - 1][attacked_type - 1])
                else {
                    continue;
                };
                let feature = tables.helper_global_offsets[attacker]
                    + (color_of(attacked) * (target_counts[attacker] / 2) + mapped)
                        * tables.helper_piece_offsets[attacker];
                tables.index_lut1[attacker][attacked][0] = feature;
                let enemy = (attacker ^ attacked) == 8;
                let semi_excluded =
                    attacker_type == attacked_type && (enemy || attacker_type != PAWN);
                if !semi_excluded {
                    tables.index_lut1[attacker][attacked][1] = feature;
                }
            }
        }
        tables
    }

    /// Maps one occupied attack to a king-oriented row or sentinel.
    ///
    /// Squares are mirrored by king file and flipped by perspective; piece
    /// codes swap colors for the Black perspective. The square-ordering lane
    /// resolves semi-excluded same-type attacks.
    ///
    /// # Arguments
    ///
    /// * `perspective` - Stockfish color selector of the observing king
    /// * `attacker` - Stockfish piece code at `from`
    /// * `from` - Stockfish origin square
    /// * `to` - Stockfish destination square
    /// * `attacked` - Stockfish piece code at `to`
    /// * `king_square` - Stockfish square of the perspective's king
    ///
    /// # Returns
    ///
    /// A row below the format's dimension, or a value at least that large
    /// for unsupported combinations.
    pub(crate) fn threat_index(
        &self,
        perspective: usize,
        attacker: usize,
        from: usize,
        to: usize,
        attacked: usize,
        king_square: usize,
    ) -> usize {
        let orientation = threat_orientation(king_square, perspective);
        let from_oriented = from ^ orientation;
        let to_oriented = to ^ orientation;
        let swap = 8 * perspective;
        let attacker_oriented = attacker ^ swap;
        let attacked_oriented = attacked ^ swap;
        self.index_lut1[attacker_oriented][attacked_oriented]
            [usize::from(from_oriented < to_oriented)]
            + self.offsets[attacker_oriented][from_oriented]
            + usize::from(
                self.index_lut2[target_order_offset(attacker_oriented, from_oriented, to_oriented)],
            )
    }
}

/// Which `FullThreats` rows the index program can name, and how far its
/// arithmetic reaches.
///
/// Used by tests that pin the partition.
#[cfg(test)]
pub(super) struct ThreatRowSupport {
    /// Used for one flag per row of [`THREAT_DIMENSIONS`], true when some
    /// attacker/victim/origin/destination tuple addresses it.
    pub(super) addressable: Vec<bool>,
    /// Used for one past the largest value the index can take, including sentinel combinations.
    pub(super) raw_index_bound: usize,
}

/// Used for enumerating every `FullThreats` row the index program can name.
///
/// Walks the oriented frame directly — perspective `WHITE` with a king on a
/// file below `e` leaves the orientation at the identity — and calls the real
/// [`ThreatTables::threat_index`] rather than reimplementing it. One frame
/// suffices because the orientation is applied by `XOR` with a constant, which
/// is a bijection on squares, so the set of reachable indices is the same in
/// every frame.
///
/// # Arguments
///
/// * `tables` - fully built `FullThreats` index tables
///
/// # Returns
///
/// The row partition and the largest index exclusive, including sentinels.
#[cfg(test)]
pub(super) fn threat_row_support(tables: &ThreatTables) -> ThreatRowSupport {
    let mut addressable = vec![false; THREAT_DIMENSIONS];
    let mut highest = 0;
    for attacker in ALL_PIECES {
        for from in 0..64 {
            if type_of(attacker) == PAWN && !(8..=55).contains(&from) {
                continue;
            }
            for to in pseudo_targets(type_of(attacker), color_of(attacker), from, true) {
                for attacked in ALL_PIECES {
                    let index = tables.threat_index(WHITE, attacker, from, to, attacked, 0);
                    highest = highest.max(index);
                    if index < THREAT_DIMENSIONS {
                        addressable[index] = true;
                    }
                }
            }
        }
    }
    ThreatRowSupport {
        addressable,
        raw_index_bound: highest + 1,
    }
}

/// Used for flattening a piece/origin/destination tuple into the
/// target-order table.
///
/// # Arguments
///
/// * `piece` - Stockfish piece code
/// * `from` - Stockfish origin square
/// * `to` - Stockfish destination square
///
/// # Returns
///
/// The flat `index_lut2` offset.
const fn target_order_offset(piece: usize, from: usize, to: usize) -> usize {
    piece * 64 * 64 + from * 64 + to
}

/// Orient both `FullThreats` and SF19 pawn pairs relative to the observing king.
pub(crate) const fn threat_orientation(king_square: usize, perspective: usize) -> usize {
    (if file(king_square) < 4 { 0 } else { 7 }) ^ (56 * perspective)
}

/// Enumerate empty-board targets by increasing Stockfish square number.
/// The mask stores Stockfish indices directly. Use the raw bit indices
/// without converting between board orientations.
fn pseudo_targets(
    piece_type: usize,
    color: usize,
    from: usize,
    pawn_push: bool,
) -> impl ExactSizeIterator<Item = usize> {
    let mut targets = 0_u64;
    match piece_type {
        PAWN => {
            let next_rank = rank(from) as i32 + if color == WHITE { 1 } else { -1 };
            if (0..8).contains(&next_rank) {
                if pawn_push {
                    targets |= 1_u64 << square(file(from), next_rank as usize);
                }
                if file(from) > 0 {
                    targets |= 1_u64 << square(file(from) - 1, next_rank as usize);
                }
                if file(from) < 7 {
                    targets |= 1_u64 << square(file(from) + 1, next_rank as usize);
                }
            }
        }
        KNIGHT | KING => {
            let deltas = if piece_type == KNIGHT {
                &KNIGHT_DELTAS[..]
            } else {
                &KING_DELTAS[..]
            };
            for &(file_delta, rank_delta) in deltas {
                let target_file = file(from) as i32 + file_delta;
                let target_rank = rank(from) as i32 + rank_delta;
                if on_board(target_file, target_rank) {
                    targets |= 1_u64 << square(target_file as usize, target_rank as usize);
                }
            }
        }
        BISHOP | ROOK | QUEEN => {
            visit_slider_targets(piece_type, from, |to| {
                targets |= 1_u64 << to;
                true
            });
        }
        _ => {}
    }
    Square::in_bitboard(targets).map(|target| usize::from(target.index()))
}

/// Recompute target order independently of the ray walker and jump tables.
/// The two formats differ only in pawn pushes.
#[test]
fn empty_board_targets_match_every_origin_in_stockfish_order() {
    for piece in ALL_PIECES {
        let kind = type_of(piece);
        let color = color_of(piece);
        for from in 0..64 {
            for pawn_push in [false, true] {
                let expected = (0..64).filter(|&to| {
                    let dx = file(from).abs_diff(file(to));
                    let dy = rank(from).abs_diff(rank(to));
                    let diagonal = dx == dy;
                    let straight = dx == 0 || dy == 0;
                    from != to
                        && match kind {
                            PAWN => {
                                dy == 1
                                    && (to > from) == (color == WHITE)
                                    && (dx == 1 || (pawn_push && dx == 0))
                            }
                            KNIGHT => dx * dy == 2,
                            BISHOP => diagonal,
                            ROOK => straight,
                            QUEEN => straight || diagonal,
                            KING => dx.max(dy) == 1,
                            _ => unreachable!(),
                        }
                });
                assert!(
                    pseudo_targets(kind, color, from, pawn_push).eq(expected),
                    "piece {piece}, from {from}, pawn push {pawn_push}"
                );
            }
        }
    }
}
