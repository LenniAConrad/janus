//! Construction of the Stockfish `FullThreats` feature tables: the per-piece
//! pseudo-attack target lists, the flattened target-order lookup, and the
//! reachable-row support that decides which of the 60,720 threat dimensions a
//! stored network can address.

use super::{
    color_of, file, on_board, rank, reserve_exact, square, type_of, visit_slider_targets,
    UpstreamNnueError, ALL_PIECES, BISHOP, KING, KING_DELTAS, KNIGHT, KNIGHT_DELTAS,
    NUM_VALID_TARGETS, PAWN, QUEEN, ROOK, THREAT_DIMENSIONS, THREAT_MAP, WHITE,
};

/// Lookup tables reproducing Stockfish `FullThreats` feature ordering.
///
/// Invalid attacker/target combinations map to the sentinel
/// [`THREAT_DIMENSIONS`]. Valid indices are assembled from an attacker/target
/// class base, an origin-square prefix, and a deterministic target order.
pub(super) struct ThreatTables {
    /// Used for the per-class feature stride of each attacker piece code:
    /// its pseudo-target total over valid origin squares (pawn back ranks
    /// excluded).
    pub(super) helper_piece_offsets: [usize; 16],
    /// Used for the global feature-space base per attacker piece code.
    pub(super) helper_global_offsets: [usize; 16],
    /// Used for the prefix offset for each attacker piece code and origin
    /// square.
    offsets: [[usize; 64]; 16],
    /// Used for the base selected by oriented attacker, attacked piece,
    /// and square ordering.
    index_lut1: [[[usize; 2]; 16]; 16],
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
        let mut tables = Self {
            helper_piece_offsets: [0; 16],
            helper_global_offsets: [0; 16],
            offsets: [[0; 64]; 16],
            index_lut1: [[[THREAT_DIMENSIONS; 2]; 16]; 16],
            index_lut2,
        };
        let mut cumulative_offset = 0;
        for piece in ALL_PIECES {
            let mut cumulative_piece_offset = 0;
            for from in 0..64 {
                tables.offsets[piece][from] = cumulative_piece_offset;
                let targets = pseudo_targets(type_of(piece), color_of(piece), from);
                for (order, &target) in targets.iter().enumerate() {
                    tables.index_lut2[target_order_offset(piece, from, target)] =
                        u8::try_from(order).unwrap_or(u8::MAX);
                }
                if type_of(piece) != PAWN || (8..=55).contains(&from) {
                    cumulative_piece_offset += targets.len();
                }
            }
            tables.helper_piece_offsets[piece] = cumulative_piece_offset;
            tables.helper_global_offsets[piece] = cumulative_offset;
            cumulative_offset += NUM_VALID_TARGETS[piece] * cumulative_piece_offset;
        }
        debug_assert_eq!(cumulative_offset, THREAT_DIMENSIONS);

        for attacker in ALL_PIECES {
            for attacked in ALL_PIECES {
                let attacker_type = type_of(attacker);
                let attacked_type = type_of(attacked);
                let mapped = THREAT_MAP[attacker_type - 1][attacked_type - 1];
                if mapped < 0 {
                    continue;
                }
                let feature = tables.helper_global_offsets[attacker]
                    + (color_of(attacked) * (NUM_VALID_TARGETS[attacker] / 2) + mapped as usize)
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
        Ok(tables)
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
    /// A row below [`THREAT_DIMENSIONS`], or a sentinel value no smaller than
    /// it for unsupported combinations.
    pub(super) fn threat_index(
        &self,
        perspective: usize,
        attacker: usize,
        from: usize,
        to: usize,
        attacked: usize,
        king_square: usize,
    ) -> usize {
        let orientation = (if file(king_square) < 4 { 0 } else { 7 }) ^ (56 * perspective);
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
            for to in pseudo_targets(type_of(attacker), color_of(attacker), from) {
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

/// Used for producing the sorted pseudo-legal target squares behind
/// Stockfish feature ordering.
///
/// # Arguments
///
/// * `piece_type` - Stockfish type component
/// * `color` - Stockfish color selector, deciding pawn direction
/// * `from` - Stockfish origin square
///
/// # Returns
///
/// Ascending target squares reachable on an empty board.
pub(super) fn pseudo_targets(piece_type: usize, color: usize, from: usize) -> Vec<usize> {
    let mut targets = Vec::with_capacity(32);
    match piece_type {
        PAWN => {
            let next_rank = rank(from) as i32 + if color == WHITE { 1 } else { -1 };
            if (0..8).contains(&next_rank) {
                targets.push(square(file(from), next_rank as usize));
                if file(from) > 0 {
                    targets.push(square(file(from) - 1, next_rank as usize));
                }
                if file(from) < 7 {
                    targets.push(square(file(from) + 1, next_rank as usize));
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
                    targets.push(square(target_file as usize, target_rank as usize));
                }
            }
        }
        BISHOP | ROOK | QUEEN => {
            visit_slider_targets(piece_type, from, |to| {
                targets.push(to);
                true
            });
        }
        _ => {}
    }
    targets.sort_unstable();
    targets
}
