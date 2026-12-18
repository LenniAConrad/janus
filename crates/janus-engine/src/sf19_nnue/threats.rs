//! `FullThreats` and `PP_3Wide` row index programs for the `sf_19` transformer.
//!
//! Owns the two sparse index programs that decide which feature-transformer
//! rows a position activates: the process-wide [`Sf19ThreatTables`] with the
//! contact enumeration that consumes them (spec section 5b), and the pawn-pair
//! enumeration and per-perspective projection of `PP_3Wide` (spec section 5c).
//! Both share one king-relative orientation mask. Every function here is a
//! pure function of a Stockfish-coded 64-square board: it returns row indices
//! below [`THREAT_INPUT_DIMENSIONS`] or `PAIR_INPUT_DIMENSIONS` and never reads a
//! weight, so callers may sum the rows in any order.
//!
//! The full-rebuild transform in the parent module calls the threat and pair
//! programs together; the evaluator calls only the pair program, because its
//! per-ply slots keep `FullThreats` out of the incremental state. The
//! `HalfKAv2_hm` program is reused from `upstream_nnue` rather than repeated
//! here, and the `kernels` module adds the rows these programs name.

use std::sync::OnceLock;

use super::THREAT_INPUT_DIMENSIONS;
use crate::upstream_nnue::{
    color_of, file, find_king, make_piece, on_board, rank, square, type_of, visit_slider_targets,
    ALL_PIECES, BISHOP, BLACK, KING, KING_DELTAS, KNIGHT, KNIGHT_DELTAS, PAWN, QUEEN, ROOK, WHITE,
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

/// Used for capping the pawns one side can have, and so the capacity of each
/// side's pawn square list.
const MAX_PAWNS_PER_SIDE: usize = 8;

/// Used for reserving capacity for one position's `PP_3Wide` pawn pairs.
///
/// Sixteen pawns on adjacent files cannot produce more than this, and an
/// over-estimate costs one reservation while an under-estimate costs a
/// reallocation on every node.
const MAX_PAWN_PAIRS: usize = 128;

/// Used for reserving capacity for one perspective's active `FullThreats` rows.
///
/// The row census puts a dense middlegame at under forty per perspective;
/// this leaves headroom without the list ever growing.
const MAX_ACTIVE_THREATS: usize = 128;

/// Used for computing the king-relative orientation XOR mask shared by
/// the `FullThreats` and `PP_3Wide` index programs (spec sections 5b and
/// 5c: `PP_3Wide` explicitly reuses `FullThreats::OrientTBL`). The table
/// is rank-independent and the opposite file assignment from
/// `HalfKAv2_hm`'s own orientation table: file a-d maps to `0`, e-h to
/// `7`.
///
/// # Arguments
///
/// * `king_square` - Stockfish square of the observing perspective's own
///   king
/// * `perspective` - Stockfish color selector of the observing king
///
/// # Returns
///
/// The combined orientation mask to XOR into every square before further
/// index arithmetic.
pub(super) const fn threat_orientation(king_square: usize, perspective: usize) -> usize {
    (if file(king_square) < 4 { 0 } else { 7 }) ^ (56 * perspective)
}

/// Used for producing the sorted pseudo-legal target squares one piece
/// type/color reaches from one origin square on an empty board (spec
/// section 5b's `helper_offsets` derivation).
///
/// Unlike the sibling `upstream_nnue` module's own `pseudo_targets`, a
/// pawn's forward-push square is **not** included: `sf_19`'s class map
/// excludes every pawn-attacks-pawn combination
/// (`THREAT_MAP[PAWN - 1][PAWN - 1] == -1`), so the forward-push contact
/// the `CURRENT/BIG` architecture used this slot for can never produce a
/// feature here (see [`Sf19ThreatTables`]'s documentation). Only this
/// smaller per-pawn shape reproduces the specification's independently
/// verified `W_PAWN` `totalAttackSquares = 84`.
///
/// # Arguments
///
/// * `piece_type` - Stockfish piece-type ordinal
/// * `color` - Stockfish color selector, deciding pawn direction
/// * `from` - Stockfish origin square
///
/// # Returns
///
/// Ascending target squares reachable on an empty board.
fn pseudo_targets(piece_type: usize, color: usize, from: usize) -> Vec<usize> {
    let mut targets = Vec::with_capacity(27);
    match piece_type {
        PAWN => {
            let next_rank = rank(from) as i32 + if color == WHITE { 1 } else { -1 };
            if (0..8).contains(&next_rank) {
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

/// Reconstructed lookup tables for `sf_19`'s `FullThreats` index program
/// (spec section 5b).
///
/// `FullThreats` is unchanged from the `CURRENT/BIG` architecture except
/// for one row of its attacker/attacked class map (the pawn row) and the
/// resulting `numValidTargets`/`Dimensions` totals (spec section 2). The
/// sibling `upstream_nnue` module already reconstructs the equivalent
/// `CURRENT/BIG` tables (its own private `ThreatTables` type, built the
/// same way from its own `THREAT_MAP`/`NUM_VALID_TARGETS`/dimension
/// constants), but that construction is private and specific to its own
/// hot search path. Rather than widen its visibility or parameterize it
/// -- risking that path for a loader-only consumer -- this type is a
/// separate, `sf_19`-specific copy built the same way from `sf_19`'s own
/// constants, per this task's explicit instruction to build a separate
/// copy when parameterizing the sibling would disturb it.
///
/// One subtlety the specification's textual "what changed" list does not
/// spell out, but which its own from-scratch `helper_offsets` totals
/// (spec section 5b) require, and which this type's
/// `debug_assert_eq!` checks: `sf_19`'s pawn no longer has *any* valid
/// "attacked = pawn" class (`THREAT_MAP[PAWN - 1][PAWN - 1] == -1`), so
/// the `CURRENT/BIG` architecture's special "pawn blocks another pawn's
/// forward push" contact can never produce a feature under `sf_19`'s map.
/// This implementation therefore omits that contact from the runtime scan
/// ([`visit_full_threats_contacts`]) and the forward-push square from
/// each pawn's pseudo-target set ([`pseudo_targets`]) entirely, dropping
/// a pawn's per-square target count from three (push plus two diagonals,
/// the `CURRENT/BIG` shape) to at most two (the two diagonals only).
/// Keeping the forward-push slot would silently overcount `W_PAWN`'s
/// `totalAttackSquares` from the specification's verified 84 to 132, and
/// `Dimensions` from 59,808 to 60,192.
pub(super) struct Sf19ThreatTables {
    /// Used for the per-attacker-piece-code pseudo-target stride (spec's
    /// `helper_offsets[piece].totalAttackSquares`, restricted to origin
    /// squares a real piece of that type can occupy).
    pub(super) helper_piece_offsets: [usize; 16],
    /// Used for the per-attacker-piece-code global feature-space base (spec's
    /// `helper_offsets[piece].blockOffset`).
    pub(super) helper_global_offsets: [usize; 16],
    /// Used for the per-attacker-piece-code, per-origin-square running prefix
    /// within that piece's stride.
    pub(super) offsets: [[usize; 64]; 16],
    /// Used for the per-`(attacker, attacked, from' < to')` feature-class
    /// base, or the sentinel [`THREAT_INPUT_DIMENSIONS`] for an excluded
    /// combination (an invalid class, or the suppressed direction of a
    /// same-type mutual threat).
    pub(super) index_lut1: [[[usize; 2]; 16]; 16],
    /// Used for the per-`(attacker, origin, destination)` rank of
    /// `destination` among that attacker's pseudo-attacked squares from
    /// `origin`, flattened by [`threat_target_order_offset`] into one
    /// `16 * 64 * 64` vector.
    ///
    /// Heap-allocated rather than a `[[[u8; 64]; 64]; 16]` field: at 64KiB
    /// that fixed shape trips `clippy::large_stack_arrays` on every
    /// [`Self::build`] call, and a `Vec` here matches the sibling
    /// `upstream_nnue` module's own `ThreatTables::index_lut2`, which is a
    /// `Vec<u8>` flattened the same way for the same reason.
    pub(super) index_lut2: Vec<u8>,
}

/// Used for flattening a `(piece, origin, destination)` triple into
/// [`Sf19ThreatTables::index_lut2`]'s flat storage, mirroring the sibling
/// `upstream_nnue` module's identically-shaped `target_order_offset`.
///
/// # Arguments
///
/// * `piece` - Stockfish piece code
/// * `from` - Stockfish origin square
/// * `to` - Stockfish destination square
///
/// # Returns
///
/// The flat offset into a `16 * 64 * 64`-element vector.
const fn threat_target_order_offset(piece: usize, from: usize, to: usize) -> usize {
    piece * 64 * 64 + from * 64 + to
}

impl Sf19ThreatTables {
    /// Used for reconstructing the immutable `sf_19` `FullThreats`
    /// ordering tables from this module's own constants, following the
    /// same two-pass construction as the sibling `upstream_nnue` module's
    /// private `ThreatTables::current` (see this type's documentation for
    /// why this is a separate copy).
    ///
    /// The first pass walks every piece code and origin square to record
    /// each attacker's per-square prefix offsets, target-order ranks, and
    /// per-piece/global feature-space bases. The second pass walks every
    /// attacker/attacked piece-code pair to record each valid
    /// combination's feature-class base, suppressing the `from' < to'`
    /// direction for a same-type mutual threat so the pair is never
    /// counted twice (spec section 5b's `index_lut1` derivation).
    ///
    /// # Returns
    ///
    /// The fully populated tables.
    pub(super) fn build() -> Self {
        let mut tables = Self {
            helper_piece_offsets: [0; 16],
            helper_global_offsets: [0; 16],
            offsets: [[0; 64]; 16],
            index_lut1: [[[THREAT_INPUT_DIMENSIONS; 2]; 16]; 16],
            index_lut2: vec![0_u8; 16 * 64 * 64],
        };

        let mut cumulative_offset = 0_usize;
        for piece in ALL_PIECES {
            let mut cumulative_piece_offset = 0_usize;
            for from in 0..64 {
                tables.offsets[piece][from] = cumulative_piece_offset;
                let targets = pseudo_targets(type_of(piece), color_of(piece), from);
                for (order, &target) in targets.iter().enumerate() {
                    tables.index_lut2[threat_target_order_offset(piece, from, target)] =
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
        debug_assert_eq!(cumulative_offset, THREAT_INPUT_DIMENSIONS);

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
        tables
    }

    /// Used for mapping one occupied attack to its king-oriented feature
    /// index or sentinel (spec section 5b's `make_index` formula).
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
    /// A valid index below [`THREAT_INPUT_DIMENSIONS`], or a sentinel
    /// value no smaller than it for an unsupported combination.
    fn threat_index(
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
                self.index_lut2
                    [threat_target_order_offset(attacker_oriented, from_oriented, to_oriented)],
            )
    }
}

/// Used for caching the reconstructed `sf_19` `FullThreats` tables process-wide.
///
/// The tables depend on nothing but this module's own constants, so they
/// are built once, lazily, on first use rather than on every
/// [`Sf19Nnue::predict_all_buckets`](super::Sf19Nnue::predict_all_buckets) call.
static SF19_THREAT_TABLES: OnceLock<Sf19ThreatTables> = OnceLock::new();

/// Used for retrieving the process-wide `sf_19` `FullThreats` tables,
/// building them on first use.
pub(super) fn sf19_threat_tables() -> &'static Sf19ThreatTables {
    SF19_THREAT_TABLES.get_or_init(Sf19ThreatTables::build)
}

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
fn visit_full_threats_contacts(
    board: &[usize; 64],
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
                    if board[to] != 0 {
                        visit(board[to], to);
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
                    if board[to] != 0 {
                        visit(board[to], to);
                    }
                }
            }
        }
        BISHOP | ROOK | QUEEN => {
            visit_slider_targets(type_of(attacker), from, |to| {
                let attacked = board[to];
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
pub(super) fn active_full_threats(
    board: &[usize; 64],
    perspective: usize,
    tables: &Sf19ThreatTables,
) -> Vec<usize> {
    let king_square = find_king(board, perspective);
    let mut active = Vec::with_capacity(MAX_ACTIVE_THREATS);
    // One pass over the board, not one per attacker code. Both colours
    // encode the piece type in the low three bits - White as `type`, Black
    // as `type + 8` - so `occupant & 7` names the type for either, and the
    // two king codes are the only non-empty ones this program skips.
    //
    // The emitted set is the same either way; only its order differs, and
    // every consumer sums it with plain `+=`, which is order-independent.
    for (from, &occupant) in board.iter().enumerate() {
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
///   module's orientation flips (see [`enumerate_pawn_pairs`])
///
/// # Returns
///
/// The pawn id, in `0..96`.
const fn pawn_id(color: usize, square: usize) -> usize {
    48 * color + (square - 8)
}

/// One geometrically eligible unordered pawn pair, in raw (unoriented)
/// board coordinates (spec section 5c's `pawn_pair_bb` restriction).
///
/// Built once per position by [`enumerate_pawn_pairs`] and then projected
/// into a feature row separately for each perspective by
/// [`active_pawn_pairs`], since a pair's eligibility does not depend on
/// perspective but its row does.
#[derive(Clone, Copy)]
pub(super) struct PawnPair {
    /// Used for holding the absolute Stockfish color of the first pawn.
    color_a: usize,
    /// Used for holding the Stockfish square of the first pawn.
    square_a: usize,
    /// Used for holding the absolute Stockfish color of the second pawn.
    color_b: usize,
    /// Used for holding the Stockfish square of the second pawn.
    square_b: usize,
}

/// Used for enumerating every geometrically eligible pawn pair on the
/// board exactly once (spec section 5c; trap 4 in the specification's
/// verification section).
///
/// Mirrors Stockfish's own emission order without needing to replicate
/// it: white pawns are matched against every *other* white pawn (via an
/// ascending-square `i < j` scan, equivalent to Stockfish's own
/// bitboard-consuming loop) and every black pawn, then black pawns are
/// matched only against remaining black pawns -- so a white-white or
/// black-black pair is produced from its lower-indexed square once, and a
/// white-black pair is produced from the white side once. The
/// specification's geometric restriction itself
/// (`pawn_pair_bb(s) = own file and its two neighbors, any rank`,
/// `bitboard.h:130-137`) reduces to a plain file-adjacency check because
/// both squares of any real pawn pair already lie on ranks 2-7.
///
/// # Arguments
///
/// * `board` - Stockfish-coded piece placement
///
/// # Returns
///
/// Every eligible pair, each appearing exactly once.
pub(super) fn enumerate_pawn_pairs(board: &[usize; 64]) -> Vec<PawnPair> {
    let white_pawn = make_piece(WHITE, PAWN);
    let black_pawn = make_piece(BLACK, PAWN);
    // Capacities are the position's own maxima, so none of these grow.
    // A rebuild runs on every node, and a `Vec` that starts empty
    // reallocates its way up on every one of them.
    let mut white: Vec<usize> = Vec::with_capacity(MAX_PAWNS_PER_SIDE);
    let mut black: Vec<usize> = Vec::with_capacity(MAX_PAWNS_PER_SIDE);
    for (square, &piece) in board.iter().enumerate() {
        if piece == white_pawn {
            white.push(square);
        } else if piece == black_pawn {
            black.push(square);
        }
    }

    let file_adjacent = |a: usize, b: usize| (file(a) as i32 - file(b) as i32).abs() <= 1;

    let mut pairs = Vec::with_capacity(MAX_PAWN_PAIRS);
    for (index, &square_a) in white.iter().enumerate() {
        for &square_b in &white[index + 1..] {
            if file_adjacent(square_a, square_b) {
                pairs.push(PawnPair {
                    color_a: WHITE,
                    square_a,
                    color_b: WHITE,
                    square_b,
                });
            }
        }
        for &square_b in &black {
            if file_adjacent(square_a, square_b) {
                pairs.push(PawnPair {
                    color_a: WHITE,
                    square_a,
                    color_b: BLACK,
                    square_b,
                });
            }
        }
    }
    for (index, &square_a) in black.iter().enumerate() {
        for &square_b in &black[index + 1..] {
            if file_adjacent(square_a, square_b) {
                pairs.push(PawnPair {
                    color_a: BLACK,
                    square_a,
                    color_b: BLACK,
                    square_b,
                });
            }
        }
    }
    pairs
}

/// Used for projecting the position's geometrically eligible pawn pairs
/// into one perspective's `PP_3Wide` feature rows (spec section 5c).
///
/// # Arguments
///
/// * `pairs` - geometrically eligible pairs, in raw board coordinates
/// * `perspective` - Stockfish color selector of the observing king
/// * `king_square` - Stockfish square of that king
///
/// # Returns
///
/// One local `pair_weights`/`pair_psqt_weights` row index per input pair
/// (always below [`PAIR_INPUT_DIMENSIONS`](super::PAIR_INPUT_DIMENSIONS)). The specification's
/// `IndexBase = 59808` offset is a detail of Stockfish's single combined
/// weight array; it does not apply here because this loader keeps
/// `FullThreats`, `PP_3Wide`, and `HalfKAv2_hm` weights in three
/// separately zero-indexed tables (spec section 3, fields 7, 9, and 11).
pub(super) fn active_pawn_pairs(
    pairs: &[PawnPair],
    perspective: usize,
    king_square: usize,
) -> Vec<usize> {
    let orientation = threat_orientation(king_square, perspective);
    pairs
        .iter()
        .map(|pair| {
            let id_a = pawn_id(pair.color_a ^ perspective, pair.square_a ^ orientation);
            let id_b = pawn_id(pair.color_b ^ perspective, pair.square_b ^ orientation);
            let (high, low) = if id_a > id_b {
                (id_a, id_b)
            } else {
                (id_b, id_a)
            };
            high * (high - 1) / 2 + low
        })
        .collect()
}
