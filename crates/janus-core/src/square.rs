//! Validated board squares and algebraic-coordinate conversion.
//!
//! Squares use the `ChessRTK` layout: index `0` is `a8`, indices grow along
//! each rank toward the h-file, and index `63` is `h1`. Every constructor
//! validates its coordinates, so a [`Square`] value always refers to a real
//! board coordinate and its accessors never need range checks.

// Decoding a packed square or move never panics. Tests keep their unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use crate::CoreError;
use core::fmt::{self, Write as _};
use core::str::FromStr;

/// A validated board square in `ChessRTK` order (`A8 = 0`, `H1 = 63`).
///
/// The wrapped index is always inside `0..64`: each constructor rejects
/// out-of-range coordinates, so files, rows, ranks, and bitboard masks can be
/// decoded without further checks.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct Square(u8);

impl Square {
    /// Used for referring to square `a8`, the first square in `ChessRTK`
    /// index order.
    pub const A8: Self = Self(0);
    /// Used for referring to square `e8`, the orthodox black king home
    /// square.
    pub const E8: Self = Self(4);
    /// Used for referring to square `h8`, the orthodox black kingside-rook
    /// home square.
    pub const H8: Self = Self(7);
    /// Used for referring to square `a1`, the orthodox white queenside-rook
    /// home square.
    pub const A1: Self = Self(56);
    /// Used for referring to square `c1`, the white queenside-castling king
    /// destination.
    pub const C1: Self = Self(58);
    /// Used for referring to square `d1`, the white queenside-castling rook
    /// destination.
    pub const D1: Self = Self(59);
    /// Used for referring to square `e1`, the orthodox white king home
    /// square.
    pub const E1: Self = Self(60);
    /// Used for referring to square `f1`, the white kingside-castling rook
    /// destination.
    pub const F1: Self = Self(61);
    /// Used for referring to square `g1`, the white kingside-castling king
    /// destination.
    pub const G1: Self = Self(62);
    /// Used for referring to square `h1`, the last square in `ChessRTK` index
    /// order.
    pub const H1: Self = Self(63);
    /// Used for referring to square `c8`, the black queenside-castling king
    /// destination.
    pub const C8: Self = Self(2);
    /// Used for referring to square `d8`, the black queenside-castling rook
    /// destination.
    pub const D8: Self = Self(3);
    /// Used for referring to square `f8`, the black kingside-castling rook
    /// destination.
    pub const F8: Self = Self(5);
    /// Used for referring to square `g8`, the black kingside-castling king
    /// destination.
    pub const G8: Self = Self(6);

    /// Used for creating a square from a `ChessRTK` board index.
    ///
    /// # Arguments
    ///
    /// * `index` - candidate board index in `ChessRTK` order
    ///
    /// # Returns
    ///
    /// `Some(square)` when `index` is inside `0..64`, `None` otherwise.
    #[inline]
    pub const fn new(index: u8) -> Option<Self> {
        if index < 64 {
            Some(Self(index))
        } else {
            None
        }
    }

    /// Used for decoding a square from the low six bits of a wider integer.
    ///
    /// Bits above the sixth are discarded, so the result is always a valid
    /// square and hot decode paths such as [`crate::Move::from`] and
    /// [`crate::Move::to`] need no fallible conversion.
    ///
    /// # Arguments
    ///
    /// * `bits` - integer whose low six bits hold a board index
    ///
    /// # Returns
    ///
    /// Square at index `bits & 0x3f`.
    #[inline]
    pub(crate) const fn from_low_bits(bits: u16) -> Self {
        // The mask keeps the value inside `0..64`, which fits `u8`.
        Self((bits & 0x3f) as u8)
    }

    /// Used for reading the square of the lowest set bit of a bitboard.
    ///
    /// Bit `n` of the mask is the square with index `n`, so the least
    /// significant bit is the square nearest `a8` in `ChessRTK` order.
    ///
    /// # Arguments
    ///
    /// * `bits` - bitboard to scan
    ///
    /// # Returns
    ///
    /// `Some(square)` for the lowest occupied square, `None` for an empty
    /// bitboard.
    #[inline]
    pub const fn lowest_in(bits: u64) -> Option<Self> {
        if bits == 0 {
            None
        } else {
            // A nonzero `u64` has a trailing-zero count below 64.
            Some(Self((bits.trailing_zeros() & 0x3f) as u8))
        }
    }

    /// Used for counting the squares set in a bitboard without a fallible
    /// width conversion.
    ///
    /// # Arguments
    ///
    /// * `bits` - bitboard to count
    ///
    /// # Returns
    ///
    /// Population count in `0..=64`.
    #[inline]
    #[allow(clippy::cast_possible_truncation)] // At most 64 occupied squares.
    pub const fn count_in(bits: u64) -> u8 {
        // The population count of a `u64` is at most 64, which fits `u8`.
        bits.count_ones() as u8
    }

    /// Used for visiting every set square of a bitboard in ascending index
    /// order.
    ///
    /// # Arguments
    ///
    /// * `bits` - bitboard whose set bits are visited
    ///
    /// # Returns
    ///
    /// Iterator over the occupied squares, lowest index first, that does not
    /// borrow `bits`.
    #[inline]
    pub const fn in_bitboard(bits: u64) -> BitboardSquares {
        BitboardSquares(bits)
    }

    /// Used for creating a square from a zero-based file and top-origin row.
    ///
    /// Both coordinates must be inside `0..8`; row `0` is rank eight,
    /// matching the top-origin `ChessRTK` layout.
    ///
    /// # Arguments
    ///
    /// * `file` - zero-based file, where `a` is `0` and `h` is `7`
    /// * `row_from_eighth` - zero-based row counted downwards from rank eight
    ///
    /// # Returns
    ///
    /// `Some(square)` when both coordinates are inside `0..8`, `None`
    /// otherwise.
    #[inline]
    pub const fn from_file_row(file: u8, row_from_eighth: u8) -> Option<Self> {
        if file < 8 && row_from_eighth < 8 {
            Some(Self(row_from_eighth * 8 + file))
        } else {
            None
        }
    }

    /// Used for creating a square from a zero-based file and human chess
    /// rank.
    ///
    /// `file` must be inside `0..8` and `rank` inside `1..=8`; rank `1` is
    /// the bottom rank from white's point of view.
    ///
    /// # Arguments
    ///
    /// * `file` - zero-based file, where `a` is `0` and `h` is `7`
    /// * `rank` - human chess rank in `1..=8`
    ///
    /// # Returns
    ///
    /// `Some(square)` when both coordinates are in range, `None` otherwise.
    #[inline]
    pub const fn from_file_rank(file: u8, rank: u8) -> Option<Self> {
        if file < 8 && rank >= 1 && rank <= 8 {
            Some(Self((8 - rank) * 8 + file))
        } else {
            None
        }
    }

    /// Used for retrieving the `ChessRTK` board index in `0..64`.
    ///
    /// # Returns
    ///
    /// Wrapped board index of this square.
    #[inline]
    pub const fn index(self) -> u8 {
        self.0
    }

    /// Used for retrieving the zero-based file, where `a` is `0` and `h` is
    /// `7`.
    ///
    /// # Returns
    ///
    /// File component of the board index, in `0..8`.
    #[inline]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    /// Used for retrieving the zero-based row counted downwards from rank
    /// eight.
    ///
    /// Row `0` is rank eight and row `7` is rank one.
    ///
    /// # Returns
    ///
    /// Top-origin row component of the board index, in `0..8`.
    #[inline]
    pub const fn row(self) -> u8 {
        self.0 >> 3
    }

    /// Used for retrieving the human chess rank in `1..=8`.
    ///
    /// The rank is the top-origin row mirrored, so rank `8` corresponds to
    /// row `0`.
    ///
    /// # Returns
    ///
    /// Rank component of this square, in `1..=8`.
    #[inline]
    pub const fn rank(self) -> u8 {
        8 - self.row()
    }

    /// Used for producing a bitboard containing only this square.
    ///
    /// The set bit sits at this square's `ChessRTK` index inside the `u64`
    /// mask.
    ///
    /// # Returns
    ///
    /// Single-bit bitboard mask for this square.
    #[inline]
    pub const fn bit(self) -> u64 {
        1_u64 << self.0
    }

    /// Used for offsetting this square in file/top-origin-row coordinates over the full
    /// signed-byte range.
    ///
    /// Widen before addition so even extreme displacements reach the board
    /// check without arithmetic overflow.
    ///
    /// # Arguments
    ///
    /// * `file_delta` - signed file displacement, positive toward the h-file
    /// * `row_delta` - signed row displacement, positive toward rank one
    ///
    /// # Returns
    ///
    /// `Some(square)` for an on-board destination, `None` when the offset
    /// would leave the board.
    pub(crate) const fn offset(self, file_delta: i8, row_delta: i8) -> Option<Self> {
        match Self::offset_index(self.index(), file_delta, row_delta) {
            Some(index) => Some(Self::from_low_bits(index as u16)),
            None => None,
        }
    }

    /// Applies a signed file and row displacement to an on-board index.
    ///
    /// Table builders and typed squares share the same edge checks. Widening
    /// before addition also permits the full signed delta range.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Both coordinates checked below.
    pub(crate) const fn offset_index(index: u8, file_delta: i8, row_delta: i8) -> Option<u8> {
        let file = (index & 7) as i16 + file_delta as i16;
        let row = (index >> 3) as i16 + row_delta as i16;
        if file >= 0 && file < 8 && row >= 0 && row < 8 {
            Some((row * 8 + file) as u8)
        } else {
            None
        }
    }
}

/// Iterator over the set squares of a bitboard, lowest index first.
///
/// Created by [`Square::in_bitboard`]. It holds the not-yet-visited bits by
/// value, so the source bitboard stays usable while it runs. The yielded
/// order is the ascending square index, the same order as the manual
/// `trailing_zeros` / `bits &= bits - 1` loop it replaces.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BitboardSquares(u64);

impl Iterator for BitboardSquares {
    type Item = Square;

    /// Used for taking the lowest remaining square.
    ///
    /// # Returns
    ///
    /// The lowest unvisited square, or `None` once every set bit was yielded.
    #[inline]
    fn next(&mut self) -> Option<Square> {
        let square = Square::lowest_in(self.0)?;
        // Clears exactly the bit just read.
        self.0 &= self.0 - 1;
        Some(square)
    }

    /// Used for sizing collections that consume the remaining squares.
    ///
    /// # Returns
    ///
    /// Exact remaining count as both bounds.
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = usize::from(Square::count_in(self.0));
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for BitboardSquares {}

impl core::iter::FusedIterator for BitboardSquares {}

impl fmt::Display for Square {
    /// Used for writing the lowercase algebraic coordinate, such as `e4`.
    ///
    /// Both output bytes are always ASCII, so the internal UTF-8 conversion
    /// cannot fail.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter for the coordinate text
    ///
    /// # Returns
    ///
    /// Result of writing the two-character coordinate to `formatter`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `file()` and `rank()` are below 8, so both bytes are ASCII.
        formatter.write_char(char::from(b'a' + self.file()))?;
        formatter.write_char(char::from(b'0' + self.rank()))
    }
}

impl FromStr for Square {
    /// Error type produced when the coordinate text is malformed.
    type Err = CoreError;

    /// Used for parsing a lowercase algebraic coordinate in `a1..=h8`.
    ///
    /// # Arguments
    ///
    /// * `text` - candidate two-character coordinate text
    ///
    /// # Returns
    ///
    /// Parsed square on success.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] unless `text` is exactly a lowercase file letter
    /// followed by a rank digit.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let bytes = text.as_bytes();
        if bytes.len() != 2
            || !(b'a'..=b'h').contains(&bytes[0])
            || !(b'1'..=b'8').contains(&bytes[1])
        {
            return Err(CoreError::new(format!("invalid square: {text}")));
        }
        Self::from_file_rank(bytes[0] - b'a', bytes[1] - b'0')
            .ok_or_else(|| CoreError::new(format!("invalid square: {text}")))
    }
}

/// Unit tests for square construction, decoding, and coordinate text.
#[cfg(test)]
mod tests {
    use super::*;

    /// Used for proving the bitboard helpers agree with a bit-by-bit scan on
    /// empty, single, edge, and dense masks.
    #[test]
    fn bitboard_helpers_match_a_bit_by_bit_scan() {
        let masks = [
            0_u64,
            1,
            1 << 63,
            0x8000_0000_0000_0001,
            0x00ff_00ff_00ff_00ff,
            0x8040_2010_0804_0201,
            u64::MAX,
            0x0123_4567_89ab_cdef,
        ];
        for mask in masks {
            let expected: Vec<u8> = (0..64_u8).filter(|&i| mask >> i & 1 == 1).collect();
            let visited: Vec<u8> = Square::in_bitboard(mask).map(Square::index).collect();
            assert_eq!(visited, expected, "mask {mask:#018x}");
            assert_eq!(Square::in_bitboard(mask).len(), expected.len());
            assert_eq!(usize::from(Square::count_in(mask)), expected.len());
            assert_eq!(
                Square::lowest_in(mask).map(Square::index),
                expected.first().copied()
            );
        }
        let mut iter = Square::in_bitboard(0b101);
        assert_eq!(iter.size_hint(), (2, Some(2)));
        assert_eq!(iter.next().map(Square::index), Some(0));
        assert_eq!(iter.size_hint(), (1, Some(1)));
        assert_eq!(iter.next().map(Square::index), Some(2));
        assert_eq!(iter.next(), None);
        assert_eq!(iter.next(), None);
    }

    /// Used for proving every one of the 64 squares displays as its
    /// coordinate, parses back to itself, and agrees with each accessor.
    ///
    /// The expected text is built from the loop's own file and rank rather
    /// than from `Square`'s accessors, so a swapped file/row decode fails.
    #[test]
    fn all_sixty_four_squares_round_trip_through_text() {
        for index in 0..64_u8 {
            let square = Square::new(index).unwrap();
            let file = index % 8;
            let rank = 8 - index / 8;
            let text = format!("{}{}", char::from(b'a' + file), rank);
            assert_eq!(square.to_string(), text);
            assert_eq!(text.parse::<Square>().unwrap(), square);
            assert_eq!(square.index(), index);
            assert_eq!(
                (square.file(), square.row(), square.rank()),
                (file, 7 - (rank - 1), rank)
            );
            assert_eq!(square.bit(), 1_u64 << index);
            assert_eq!(Square::from_file_row(file, square.row()), Some(square));
            assert_eq!(Square::from_file_rank(file, rank), Some(square));
            assert_eq!(Square::from_low_bits(u16::from(index)), square);
        }
    }

    /// Used for pinning the named constants to their coordinates.
    #[test]
    fn named_squares_match_their_coordinates() {
        let named = [
            (Square::A8, "a8"),
            (Square::C8, "c8"),
            (Square::D8, "d8"),
            (Square::E8, "e8"),
            (Square::F8, "f8"),
            (Square::G8, "g8"),
            (Square::H8, "h8"),
            (Square::A1, "a1"),
            (Square::C1, "c1"),
            (Square::D1, "d1"),
            (Square::E1, "e1"),
            (Square::F1, "f1"),
            (Square::G1, "g1"),
            (Square::H1, "h1"),
        ];
        for (square, text) in named {
            assert_eq!(square.to_string(), text);
        }
    }

    /// Used for proving the constructors reject every out-of-range input and
    /// that the low-bit decoder wraps instead of rejecting.
    #[test]
    fn constructors_reject_out_of_range_coordinates() {
        for index in 64..=u8::MAX {
            assert_eq!(Square::new(index), None, "index {index}");
        }
        assert_eq!(Square::from_file_row(8, 0), None);
        assert_eq!(Square::from_file_row(0, 8), None);
        assert_eq!(Square::from_file_rank(8, 1), None);
        assert_eq!(Square::from_file_rank(0, 0), None);
        assert_eq!(Square::from_file_rank(0, 9), None);
        assert_eq!(Square::from_low_bits(64), Square::A8);
        assert_eq!(Square::from_low_bits(0xffff), Square::H1);
    }

    /// Used for verifying that every signed-byte offset either matches widened coordinate
    /// arithmetic or returns `None`, including displacements that overflow i8.
    #[test]
    fn offset_never_leaves_the_board() {
        for index in 0..64_u8 {
            let square = Square::new(index).unwrap();
            for file_delta in i8::MIN..=i8::MAX {
                for row_delta in i8::MIN..=i8::MAX {
                    let file = i16::from(square.file()) + i16::from(file_delta);
                    let row = i16::from(square.row()) + i16::from(row_delta);
                    let expected = if (0..8).contains(&file) && (0..8).contains(&row) {
                        Square::from_file_row(
                            u8::try_from(file).unwrap(),
                            u8::try_from(row).unwrap(),
                        )
                    } else {
                        None
                    };
                    assert_eq!(square.offset(file_delta, row_delta), expected);
                }
            }
        }
    }

    /// Used for proving the parser accepts exactly the 64 lowercase
    /// coordinates among all two-byte strings, including multibyte UTF-8.
    ///
    /// Every pair of ASCII bytes is tried, then a spread of two-byte
    /// characters, so no other input can sneak through the byte checks.
    #[test]
    fn parser_accepts_exactly_the_sixty_four_coordinates() {
        let mut accepted = 0;
        for first in 0..=0x7f_u8 {
            for second in 0..=0x7f_u8 {
                let text = String::from_utf8(vec![first, second]).unwrap();
                let valid = (b'a'..=b'h').contains(&first) && (b'1'..=b'8').contains(&second);
                match text.parse::<Square>() {
                    Ok(_) => {
                        assert!(valid, "{text:?} must be rejected");
                        accepted += 1;
                    }
                    Err(error) => {
                        assert!(!valid, "{text:?} must parse");
                        assert_eq!(error.message(), format!("invalid square: {text}"));
                    }
                }
            }
        }
        assert_eq!(accepted, 64);
        for text in [
            "é",
            "é1",
            "aé",
            "a\u{0661}",
            "ａ1",
            "a１",
            "😀",
            "e4 ",
            " e4",
            "E4",
            "A1",
            "e44",
            "",
            "e",
            "i1",
            "a9",
            "a0",
        ] {
            assert!(text.parse::<Square>().is_err(), "{text:?}");
        }
    }
}
