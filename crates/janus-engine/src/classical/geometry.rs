//! Stateless bitboard and square geometry for the hand-crafted evaluator.
//!
//! Knight and slider attack sets (with the hand-walked ray references the
//! lookup-table versions are tested against), file, rank, camp, flank and
//! center masks, pawn attack and push masks, king rings, and the small square
//! and bit-count conversions that every evaluation term shares. Each function
//! is a pure function of squares, colors, and bitboards: none reads a
//! [`Position`](janus_core::Position) or the per-evaluation attack maps, so any
//! term module may call them without depending on evaluator state.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::{FILE_A, FILE_H};
use janus_core::{Color, Square};

/// Used for converting a square to a zero-based rank increasing toward
/// `color`'s promotion rank.
///
/// # Arguments
///
/// * `color` - color defining the forward direction
/// * `square` - square whose rank is converted
///
/// # Returns
///
/// Rank in `0..=7`, `0` on the color's home rank.
pub(super) fn relative_rank(color: Color, square: Square) -> i32 {
    match color {
        Color::White => i32::from(square.rank()) - 1,
        Color::Black => 8 - i32::from(square.rank()),
    }
}

/// Used for measuring the Chebyshev king distance between two board squares.
///
/// # Arguments
///
/// * `first` - first square
/// * `second` - second square
///
/// # Returns
///
/// Maximum of the file and row distances.
pub(super) fn king_distance(first: Square, second: Square) -> i32 {
    (i32::from(first.file()) - i32::from(second.file()))
        .abs()
        .max((i32::from(first.row()) - i32::from(second.row())).abs())
}

/// Used for testing whether two squares lie on the same broad board flank.
///
/// The board splits between the d- and e-files.
///
/// # Arguments
///
/// * `first` - first square
/// * `second` - second square
///
/// # Returns
///
/// `true` when both squares are queenside or both are kingside.
pub(super) fn same_flank(first: Square, second: Square) -> bool {
    (first.file() <= 3) == (second.file() <= 3)
}

#[cfg(any(test, janus_research_tools))]
/// Used for building the adjacent ring around a king square.
///
/// The ring contains up to eight neighbors and excludes the king's own
/// square; edge and corner kings have smaller rings.
///
/// # Arguments
///
/// * `king` - square at the ring's center
///
/// # Returns
///
/// Bitboard of the squares adjacent to `king`.
pub(super) fn king_ring(king: Square) -> u64 {
    let mut adjacent = 0;
    for file_delta in -1..=1 {
        for row_delta in -1..=1 {
            if file_delta != 0 || row_delta != 0 {
                if let Some(square) = square_offset(king, file_delta, row_delta) {
                    adjacent |= square.bit();
                }
            }
        }
    }
    adjacent
}

/// Used for building every pseudo-legal knight destination from one square.
///
/// # Arguments
///
/// * `square` - knight's square
///
/// # Returns
///
/// Bitboard of the up to eight knight-move targets on the board.
pub(super) fn knight_attacks(square: Square) -> u64 {
    /// Used for enumerating the eight file/row offsets of a knight move.
    const OFFSETS: [(i8, i8); 8] = [
        (-2, -1),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
        (2, -1),
        (2, 1),
    ];
    OFFSETS.iter().fold(0, |bits, &(file, row)| {
        bits | square_offset(square, file, row).map_or(0, Square::bit)
    })
}

/// Used for building diagonal slider attacks through the first occupied
/// square per ray.
///
/// # Arguments
///
/// * `square` - slider's square
/// * `occupancy` - bitboard of blocking pieces
///
/// # Returns
///
/// Bitboard of attacked squares on all four diagonals, including each ray's
/// first blocker.
pub(super) fn diagonal_attacks(square: Square, occupancy: u64) -> u64 {
    janus_core::sliding_attacks::bishop_attacks(square.index(), occupancy)
}

/// Used for building diagonal slider attacks by walking each ray by hand.
///
/// Superseded by [`diagonal_attacks`], which reads the move generator's magic
/// tables instead. Retained because `magic_slider_attacks_match_the_ray_walk`
/// proves the two agree on every square and occupancy it can reach; without a
/// reference implementation that proof has nothing to compare against.
///
/// # Arguments
///
/// * `square` - slider's square
/// * `occupancy` - bitboard of blocking pieces
///
/// # Returns
///
/// Bitboard of attacked squares on all four diagonals, including each ray's
/// first blocker.
#[cfg(test)]
pub(super) fn ray_walk_diagonal_attacks(square: Square, occupancy: u64) -> u64 {
    ray_attacks(square, occupancy, &[(-1, -1), (-1, 1), (1, -1), (1, 1)])
}

/// Used for building orthogonal slider attacks through the first occupied
/// square per ray.
///
/// # Arguments
///
/// * `square` - slider's square
/// * `occupancy` - bitboard of blocking pieces
///
/// # Returns
///
/// Bitboard of attacked squares on the file and rank, including each ray's
/// first blocker.
pub(super) fn orthogonal_attacks(square: Square, occupancy: u64) -> u64 {
    janus_core::sliding_attacks::rook_attacks(square.index(), occupancy)
}

/// Used for building orthogonal slider attacks by walking each ray by hand.
///
/// Superseded by [`orthogonal_attacks`]; retained as the reference the
/// equivalence test compares against.
///
/// # Arguments
///
/// * `square` - slider's square
/// * `occupancy` - bitboard of blocking pieces
///
/// # Returns
///
/// Bitboard of attacked squares on the file and rank, including each ray's
/// first blocker.
#[cfg(test)]
pub(super) fn ray_walk_orthogonal_attacks(square: Square, occupancy: u64) -> u64 {
    ray_attacks(square, occupancy, &[(-1, 0), (1, 0), (0, -1), (0, 1)])
}

/// Used for walking a collection of slider rays until each ray's first
/// blocker.
///
/// # Arguments
///
/// * `square` - ray origin, itself never included
/// * `occupancy` - bitboard of blocking pieces
/// * `directions` - file/row direction pairs to walk
///
/// # Returns
///
/// Bitboard of every visited square, including each ray's first blocker.
#[cfg(test)]
fn ray_attacks(square: Square, occupancy: u64, directions: &[(i8, i8)]) -> u64 {
    let mut attacks = 0;
    for &(file_delta, row_delta) in directions {
        let mut cursor = square;
        while let Some(target) = square_offset(cursor, file_delta, row_delta) {
            attacks |= target.bit();
            if occupancy & target.bit() != 0 {
                break;
            }
            cursor = target;
        }
    }
    attacks
}

/// Used for building all pawn attacks for a bitboard of one color's pawns.
///
/// Shifts the whole pawn set at once, masking the a- and h-files so captures
/// never wrap around the board edge.
///
/// # Arguments
///
/// * `color` - color owning the pawns, defining the attack direction
/// * `pawns` - bitboard of the color's pawns
///
/// # Returns
///
/// Bitboard of every square the pawns attack.
pub(super) fn pawn_attack_mask(color: Color, pawns: u64) -> u64 {
    match color {
        Color::White => ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7),
        Color::Black => ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9),
    }
}

/// Used for building empty one- and two-step pawn-push destinations for one
/// color.
///
/// Double pushes are only generated through an empty intermediate square
/// on the color's third rank, mirroring legal pawn movement.
///
/// # Arguments
///
/// * `color` - color owning the pawns, defining the push direction
/// * `pawns` - bitboard of the color's pawns
/// * `empty` - bitboard of unoccupied squares
///
/// # Returns
///
/// Bitboard of reachable single- and double-push destinations.
pub(super) fn pawn_push_mask(color: Color, pawns: u64, empty: u64) -> u64 {
    match color {
        Color::White => {
            let single = (pawns >> 8) & empty;
            single | (((single & rank_mask(3)) >> 8) & empty)
        }
        Color::Black => {
            let single = (pawns << 8) & empty;
            single | (((single & rank_mask(6)) << 8) & empty)
        }
    }
}

/// Used for building the three-file mask centered as closely as possible on
/// a king file.
///
/// Kings on the a- or h-file use the b- or g-file as center so the mask
/// always spans exactly three files.
///
/// # Arguments
///
/// * `king` - king's square
///
/// # Returns
///
/// Bitboard covering the three flank files.
pub(super) fn king_flank_mask(king: Square) -> u64 {
    let center = king.file().clamp(1, 6);
    file_mask(center - 1) | file_mask(center) | file_mask(center + 1)
}

/// Used for building the home-side five ranks used for king-flank pressure.
///
/// # Arguments
///
/// * `color` - color whose camp is masked
///
/// # Returns
///
/// Bitboard of the five ranks nearest the color's home rank.
pub(super) const fn camp_mask(color: Color) -> u64 {
    match color {
        Color::White => 0xffff_ffffff_000000,
        Color::Black => 0x0000_00ff_ffff_ffff,
    }
}

/// Used for building every square on one zero-based file.
///
/// # Arguments
///
/// * `file` - zero-based file in `0..=7`
///
/// # Returns
///
/// Bitboard of the eight squares on the file.
pub(super) const fn file_mask(file: u8) -> u64 {
    FILE_A << file
}

/// Used for splitting a passer's file into strict forward and rear rays.
///
/// Bit indices increase from the eighth rank toward the first, so White's
/// forward ray is the lower-index half and Black's is the higher-index half.
/// The passer square itself is excluded from both masks.
///
/// # Arguments
///
/// * `square` - passed-pawn square splitting the file
/// * `color` - owner defining forward and rear directions
///
/// # Returns
///
/// `(forward, rear)` file masks in the owner's orientation.
pub(super) fn passed_file_masks(square: Square, color: Color) -> (u64, u64) {
    let bit = square.bit();
    let lower = file_mask(square.file()) & bit.wrapping_sub(1);
    let higher = file_mask(square.file()) & !(bit | bit.wrapping_sub(1));
    match color {
        Color::White => (lower, higher),
        Color::Black => (higher, lower),
    }
}

/// Used for building every square on one human rank in `1..=8`.
///
/// # Arguments
///
/// * `rank` - human rank in `1..=8`
///
/// # Returns
///
/// Bitboard of the eight squares on the rank.
pub(super) const fn rank_mask(rank: u8) -> u64 {
    0xff_u64 << ((8 - rank) * 8)
}

/// Used for building the four central squares consumed by the bishop
/// activity oracle.
///
/// # Returns
///
/// Bitboard of the d4, e4, d5, and e5 bit indices.
pub(super) const fn center_squares() -> u64 {
    (1_u64 << 27) | (1_u64 << 28) | (1_u64 << 35) | (1_u64 << 36)
}

/// Used for applying a board-coordinate offset, returning `None` across an
/// edge.
///
/// # Arguments
///
/// * `square` - starting square
/// * `file_delta` - signed file offset
/// * `row_delta` - signed row offset
///
/// # Returns
///
/// Offset square, or `None` when the result leaves the board.
pub(super) fn square_offset(square: Square, file_delta: i8, row_delta: i8) -> Option<Square> {
    let file = i16::from(square.file()) + i16::from(file_delta);
    let row = i16::from(square.row()) + i16::from(row_delta);
    // A negative coordinate fails the conversion and an over-range one is
    // rejected by `from_file_row`, so both off-board sides return `None`.
    Square::from_file_row(u8::try_from(file).ok()?, u8::try_from(row).ok()?)
}

/// Used for converting a known bitboard index into its square.
///
/// # Arguments
///
/// * `index` - bitboard index in `0..64`
///
/// # Returns
///
/// Square for the index.
///
/// # Panics
///
/// Panics when `index` is 64 or above.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) fn board_square(index: u8) -> Square {
    Square::new(index).expect("board index is below 64")
}

/// Used for reading the only occupied square of a bitboard.
///
/// # Arguments
///
/// * `board` - bitboard to inspect
///
/// # Returns
///
/// `Some(square)` when exactly one bit is set, `None` when the board is empty
/// or holds more than one piece.
pub(super) fn lone_square(board: u64) -> Option<Square> {
    // A bitboard with exactly one occupied square is, as an integer, a power
    // of two; the standard predicate already excludes zero.
    if board.is_power_of_two() {
        Square::lowest_in(board)
    } else {
        None
    }
}

/// Used for counting set bits in the signed score type used by evaluation
/// formulas.
///
/// # Arguments
///
/// * `bits` - bitboard to count
///
/// # Returns
///
/// Population count in `0..=64` as an `i32`.
pub(super) fn bit_count(bits: u64) -> i32 {
    i32::from(Square::count_in(bits))
}
