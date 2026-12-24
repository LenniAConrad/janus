//! Deterministic magic-bitboard attacks translated from the frozen CRTK CPU core.
//!
//! The tables are built at compile time from safe reference line arithmetic.
//! Masked occupancies are multiplied by a deterministic per-square magic and
//! shifted into a collision-free attack table. Construction uses only
//! fixed-size arrays and wrapping integer operations that match Java's
//! two's-complement `long` arithmetic.

use super::{ray_mask, BISHOP_DIRECTIONS, ROOK_DIRECTIONS};
use crate::Square;

/// Used for hashing bishop occupancies with the multipliers produced by the
/// frozen CRTK deterministic search.
///
/// Materializing the search result keeps normal engine startup bounded while a
/// regeneration test below proves that these values remain tied to the source
/// algorithm rather than becoming an independent generated-data authority.
const BISHOP_MAGICS: [u64; 64] = [
    0x2228_2008_0210_2028,
    0x0008_0808_08b0_2109,
    0x8010_00c0_8100_4400,
    0x002c_0403_9202_4018,
    0x4111_1040_0300_1000,
    0xd006_0610_a524_4c82,
    0x2804_0404_0209_8090,
    0x0002_1446_0a20_2000,
    0x4002_1020_4881_0b48,
    0x0000_08d0_0400_8028,
    0x0040_0438_0210_4800,
    0x2000_0821_8228_0801,
    0x0280_0110_4000_0040,
    0x0006_0888_2008_1055,
    0x2352_1901_1010_8600,
    0x2020_0046_0090_1800,
    0x2920_0040_0841_0100,
    0x0002_0550_7002_4080,
    0x0044_0208_0028_2200,
    0x2008_0200_8200_4086,
    0x001c_0186_0211_0400,
    0x3100_2246_0210_0200,
    0x0404_a082_0610_0240,
    0x0000_8081_1088_0100,
    0x0c82_0800_9260_2800,
    0x2024_2000_0401_0400,
    0x9500_4120_4802_0400,
    0x0800_8080_0802_0202,
    0x0000_8400_0880_2020,
    0x2002_1200_1348_0210,
    0x0202_0400_044c_0200,
    0x0801_0208_00a2_0540,
    0x4004_2044_0049_1000,
    0x2210_8260_0038_0808,
    0x0020_4110_002a_2410,
    0x0201_0200_8008_0080,
    0x0044_2002_0000_2080,
    0x000a_0c87_0092_0058,
    0x0004_0810_a502_0080,
    0x0002_2405_1190_4044,
    0x0051_0110_11a0_4010,
    0x0000_4108_0819_6001,
    0x0800_4200_4044_0400,
    0x0024_01a2_1400_1802,
    0x4001_0282_0a00_0402,
    0x42a4_9088_0040_0602,
    0x1028_0800_c405_0080,
    0x0008_0109_0208_0421,
    0x1000_4442_2010_0290,
    0x0200_2201_1421_0802,
    0x8400_1020_8410_0080,
    0x6840_1042_0504_0001,
    0x08c0_1090_0202_1901,
    0x0000_4108_0101_0000,
    0x0010_1030_0100_6040,
    0x2191_0202_0400_2004,
    0x0130_e380_4820_3000,
    0x4088_0200_8c84_9010,
    0x0104_4a01_0108_4901,
    0x0002_0040_0084_0404,
    0x0180_1400_2421_8200,
    0x0000_0140_0418_4484,
    0x8008_0808_c808_0840,
    0x0204_200a_4a02_0410,
];
/// Used for hashing rook occupancies with the multipliers produced by the
/// frozen CRTK deterministic search.
const ROOK_MAGICS: [u64; 64] = [
    0x0080_0080_2010_4000,
    0x0140_0020_0010_01c0,
    0x5080_0810_0020_0080,
    0x0100_1001_0020_0804,
    0x0080_0400_8008_0002,
    0x0500_0100_2204_0008,
    0x0400_1000_8801_0402,
    0x8880_09a0_8000_5300,
    0x2218_8000_2188_c000,
    0x4400_8020_0040_0080,
    0x8008_8020_0090_0a80,
    0x0010_8008_0010_0080,
    0x0013_0008_0013_0004,
    0xc800_8080_0200_0400,
    0x2004_0021_0802_9410,
    0x4002_0001_0200_40a4,
    0x0000_2080_0080_4000,
    0x9010_0140_0042_2000,
    0x0010_8080_2000_1008,
    0x1090_2100_1001_0008,
    0x1000_8180_1c00_0800,
    0x000a_0101_0004_0008,
    0x0080_0101_0004_0200,
    0x02ad_8200_0044_8d24,
    0x0880_00c2_4001_2001,
    0x0800_2004_4010_0540,
    0x0100_8202_0010_2041,
    0x0000_0800_8080_1000,
    0x0418_0101_0008_0411,
    0x1004_0004_8002_0080,
    0x4000_0a84_0070_0108,
    0x0002_8842_0001_04b4,
    0x0280_8040_0680_0020,
    0x8000_2000_4040_1008,
    0x1803_8010_0280_2002,
    0x0008_0010_0080_0884,
    0x0403_0004_1100_0800,
    0x2502_8102_0080_0400,
    0x0002_0608_0c00_1005,
    0x1040_0100_4200_0084,
    0x4140_08f1_8040_8000,
    0x4000_2010_0042_4000,
    0x0081_0020_0041_0010,
    0x0000_2010_0101_0008,
    0x0048_0011_0009_0005,
    0x2102_0020_1004_0400,
    0x1021_0042_0021_0004,
    0x0000_0043_0286_0004,
    0x0010_8001_a043_0100,
    0x0124_2002_8040_0380,
    0x0004_2005_0210_4500,
    0x0120_2010_0100_0900,
    0x8100_0400_0800_8080,
    0x0880_0200_8004_0080,
    0x0000_3062_0841_0400,
    0x8b04_1110_8044_0200,
    0x0080_0300_4080_6455,
    0x4004_8a00_a100_50c2,
    0x8041_4020_0011_000d,
    0x0401_0421_0810_0101,
    0x1012_0120_8804_1002,
    0x0001_0002_0400_0801,
    0x0802_0810_0102_0084,
    0x0700_0080_4401_0022,
];

/// Used for counting one slider family's attack slots over the whole board:
/// `2^bits` for each square's relevant-blocker mask.
///
/// # Arguments
///
/// * `directions` - the family's four ray directions
///
/// # Returns
///
/// The family's share of [`ATTACK_SLOTS`].
const fn family_slots(directions: &[(i8, i8)]) -> usize {
    let mut slots = 0;
    let mut square = 0_u8;
    while square < 64 {
        slots += 1_usize << relevant_blockers(square, directions).count_ones();
        square += 1;
    }
    slots
}

/// Used for sizing the shared attack buffer: every bishop square's table,
/// then every rook square's, back to back.
const ATTACK_SLOTS: usize = family_slots(&BISHOP_DIRECTIONS) + family_slots(&ROOK_DIRECTIONS);

/// Used for sizing the per-square slot-occupancy scratch: a rook in a corner
/// has twelve relevant blockers, the most of any square in either family.
const MAX_SQUARE_SLOTS: usize = 1 << 12;

// Every table offset is stored as a `u32` in [`MagicEntry::offset`].
const _: () = assert!(ATTACK_SLOTS <= u32::MAX as usize);

/// Used for storing the attack tables shared by every position, built at
/// compile time.
///
/// The tables have no runtime input, so evaluating [`SlidingTables::new`] in
/// the compiler yields exactly the tables the former lazy initializer built,
/// with the same collision check: an invalid frozen magic now fails the build
/// rather than the first lookup. A lookup is a plain static read with no
/// readiness check, and the callers carry no cold initializer call.
// About 1.4 million subset steps run in the compiler. The loop bounds are
// fixed by the frozen masks, so the evaluation always terminates.
#[allow(long_running_const_eval)]
static TABLES: SlidingTables = SlidingTables::new();

/// Complete bishop and rook lookup tables.
///
/// Both families index one contiguous attack buffer through a per-square
/// offset, so a lookup costs a fixed-array read and a single indexed load
/// instead of walking two separate allocations.
struct SlidingTables {
    /// Used for looking up per-square bishop magic parameters.
    bishops: [MagicEntry; 64],
    /// Used for looking up per-square rook magic parameters.
    rooks: [MagicEntry; 64],
    /// Used for storing every square's attacks for both families back to back.
    attacks: [u64; ATTACK_SLOTS],
}

impl SlidingTables {
    /// Used for building both slider families in the same deterministic
    /// order as CRTK.
    ///
    /// For each square, every subset of the relevant-blocker mask is
    /// enumerated with the Carry-Rippler walk
    /// `subset = subset.wrapping_sub(mask) & mask`, its reference attacks are
    /// computed, and each subset's hashed slot must agree with any earlier
    /// occupant. Bishops fill the buffer first, square 0 to 63, then rooks.
    ///
    /// # Returns
    ///
    /// Tables holding one collision-free [`MagicEntry`] per square for each
    /// family.
    ///
    /// # Panics
    ///
    /// Panics, at compile time, when a frozen multiplier maps two occupancies
    /// with different reference attacks to the same slot, which would mean
    /// the frozen CRTK magic is invalid.
    // Invariant: offsets stay below `ATTACK_SLOTS`, asserted above to fit `u32`.
    #[allow(clippy::cast_possible_truncation)]
    // The only caller is the initializer of `TABLES`, so the compiler evaluates
    // this body and the buffer never occupies a runtime stack.
    #[allow(clippy::large_stack_arrays)]
    const fn new() -> Self {
        let lines = LineMasks::new();
        let mut tables = Self {
            bishops: [MagicEntry::EMPTY; 64],
            rooks: [MagicEntry::EMPTY; 64],
            attacks: [0; ATTACK_SLOTS],
        };
        let mut offset = 0_usize;
        let mut family = 0;
        while family < 2 {
            let bishop = family == 0;
            let mut square = 0_u8;
            while square < 64 {
                let (mask, magic) = if bishop {
                    (
                        relevant_blockers(square, &BISHOP_DIRECTIONS),
                        BISHOP_MAGICS[square as usize],
                    )
                } else {
                    (
                        relevant_blockers(square, &ROOK_DIRECTIONS),
                        ROOK_MAGICS[square as usize],
                    )
                };
                let bits = mask.count_ones();
                let shift = 64 - bits;
                let mut used = [false; MAX_SQUARE_SLOTS];
                let mut subset = 0_u64;
                loop {
                    let reference = if bishop {
                        bishop_reference(square, subset, &lines)
                    } else {
                        rook_reference(square, subset, &lines)
                    };
                    let slot = (subset.wrapping_mul(magic) >> shift) as usize;
                    if used[slot] {
                        assert!(
                            tables.attacks[offset + slot] == reference,
                            "frozen CRTK magic collision"
                        );
                    } else {
                        used[slot] = true;
                        tables.attacks[offset + slot] = reference;
                    }
                    subset = subset.wrapping_sub(mask) & mask;
                    if subset == 0 {
                        break;
                    }
                }
                let entry = MagicEntry {
                    mask,
                    magic,
                    shift,
                    offset: offset as u32,
                };
                if bishop {
                    tables.bishops[square as usize] = entry;
                } else {
                    tables.rooks[square as usize] = entry;
                }
                offset += 1 << bits;
                square += 1;
            }
            family += 1;
        }
        tables
    }

    /// Used for reading one family's attacks for a full-board occupancy.
    ///
    /// # Arguments
    ///
    /// * `entry` - per-square magic parameters selecting the table slice
    /// * `occupancy` - full-board occupancy; irrelevant bits are masked off
    ///
    /// # Returns
    ///
    /// Attack bitboard stored for the hashed relevant occupancy.
    #[inline]
    fn lookup(&self, entry: &MagicEntry, occupancy: u64) -> u64 {
        let index = ((occupancy & entry.mask).wrapping_mul(entry.magic) >> entry.shift) as usize;
        self.attacks[entry.offset as usize + index]
    }
}

/// Full board lines used by the reference hyperbola implementation.
struct LineMasks {
    /// Used for masking the rank through each square, including the origin.
    ranks: [u64; 64],
    /// Used for masking the file through each square, including the origin.
    files: [u64; 64],
    /// Used for masking the main diagonal through each square, including the
    /// origin.
    diagonals: [u64; 64],
    /// Used for masking the anti-diagonal through each square, including the
    /// origin.
    anti_diagonals: [u64; 64],
}

impl LineMasks {
    /// Used for constructing every full line mask from explicit
    /// board-coordinate rays.
    ///
    /// Each line combines the two opposing [`ray_mask`] rays with the origin
    /// bit itself.
    ///
    /// # Returns
    ///
    /// Complete rank, file, diagonal, and anti-diagonal masks for all 64
    /// squares.
    const fn new() -> Self {
        let mut lines = Self {
            ranks: [0; 64],
            files: [0; 64],
            diagonals: [0; 64],
            anti_diagonals: [0; 64],
        };
        let mut square = 0_u8;
        while square < 64 {
            let origin = 1_u64 << square;
            lines.ranks[square as usize] =
                ray_mask(square, 1, 0) | ray_mask(square, -1, 0) | origin;
            lines.files[square as usize] =
                ray_mask(square, 0, 1) | ray_mask(square, 0, -1) | origin;
            lines.diagonals[square as usize] =
                ray_mask(square, 1, 1) | ray_mask(square, -1, -1) | origin;
            lines.anti_diagonals[square as usize] =
                ray_mask(square, 1, -1) | ray_mask(square, -1, 1) | origin;
            square += 1;
        }
        lines
    }
}

/// Collision-free magic parameters for one origin square.
#[derive(Clone, Copy)]
struct MagicEntry {
    /// Used for selecting the occupancy bits that can change the attack
    /// result.
    mask: u64,
    /// Used for mapping relevant occupancies to unique attack slots through
    /// a wrapping multiplication.
    magic: u64,
    /// Used for right-shifting the product down to the table index width.
    shift: u32,
    /// Used for locating this square's slice inside the shared attack buffer.
    offset: u32,
}

impl MagicEntry {
    /// Used for filling the entry arrays before construction writes every
    /// square's real parameters.
    const EMPTY: Self = Self {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    };
}

/// Used for retrieving bishop attacks from `square`, including the first
/// blocker on each ray.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `occupancy` - full-board occupancy bitboard
///
/// # Returns
///
/// Bishop attack bitboard under the given occupancy.
#[inline]
pub(crate) fn bishop_attacks(square: u8, occupancy: u64) -> u64 {
    TABLES.lookup(&TABLES.bishops[square as usize], occupancy)
}

/// Used for retrieving rook attacks from `square`, including the first
/// blocker on each ray.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `occupancy` - full-board occupancy bitboard
///
/// # Returns
///
/// Rook attack bitboard under the given occupancy.
#[inline]
pub(crate) fn rook_attacks(square: u8, occupancy: u64) -> u64 {
    TABLES.lookup(&TABLES.rooks[square as usize], occupancy)
}

/// Used for drawing a sparse deterministic candidate magic from three
/// xorshift draws.
///
/// # Arguments
///
/// * `state` - xorshift64 state advanced three times
///
/// # Returns
///
/// AND of three consecutive [`next_random`] values, biasing toward sparse
/// bit patterns.
#[cfg(test)]
fn sparse_random(state: &mut u64) -> u64 {
    next_random(state) & next_random(state) & next_random(state)
}

/// Used for advancing the translated xorshift64 state with wrapping bit
/// operations.
///
/// # Arguments
///
/// * `state` - generator state updated in place
///
/// # Returns
///
/// The freshly advanced state value.
#[cfg(test)]
fn next_random(state: &mut u64) -> u64 {
    let mut value = *state;
    value ^= value << 13;
    value ^= value >> 7;
    value ^= value << 17;
    *state = value;
    value
}

/// Used for computing reference bishop attacks through the square's two
/// diagonals.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `occupancy` - full-board occupancy bitboard
/// * `lines` - full-board line masks for the hyperbola arithmetic
///
/// # Returns
///
/// Union of [`line_attacks`] over the diagonal and anti-diagonal.
const fn bishop_reference(square: u8, occupancy: u64, lines: &LineMasks) -> u64 {
    line_attacks(square, occupancy, lines.diagonals[square as usize])
        | line_attacks(square, occupancy, lines.anti_diagonals[square as usize])
}

/// Used for computing reference rook attacks through the square's rank and
/// file.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `occupancy` - full-board occupancy bitboard
/// * `lines` - full-board line masks for the hyperbola arithmetic
///
/// # Returns
///
/// Union of [`line_attacks`] over the rank and file.
const fn rook_reference(square: u8, occupancy: u64, lines: &LineMasks) -> u64 {
    line_attacks(square, occupancy, lines.ranks[square as usize])
        | line_attacks(square, occupancy, lines.files[square as usize])
}

/// Used for building the interior blocker mask for one origin and slider
/// family.
///
/// Board-edge squares are excluded because a blocker on the edge cannot
/// change the attack result, keeping the mask (and table size) minimal.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `directions` - the family's four ray directions
///
/// # Returns
///
/// Bitboard of occupancy bits that can change the square's attack result.
const fn relevant_blockers(square: u8, directions: &[(i8, i8)]) -> u64 {
    let mut mask = 0_u64;
    let mut next = 0;
    while next < directions.len() {
        let (file_delta, row_delta) = directions[next];
        let mut current = square;
        while let Some(target) = Square::offset_index(current, file_delta, row_delta) {
            // The end of a ray is never a relevant blocker.
            if Square::offset_index(target, file_delta, row_delta).is_none() {
                break;
            }
            mask |= 1_u64 << target;
            current = target;
        }
        next += 1;
    }
    mask
}

/// Used for computing attacks on one full rank, file, or diagonal by
/// hyperbola arithmetic.
///
/// The forward direction uses `o - 2s` subtraction on the masked occupancy;
/// the reverse direction applies the same subtraction on bit-reversed
/// operands, and the XOR of both restricted to `mask` yields the attacks up
/// to and including the first blocker on each side.
///
/// # Arguments
///
/// * `square` - origin square index in 0..64
/// * `occupancy` - full-board occupancy bitboard
/// * `mask` - full line mask through the square, including the origin
///
/// # Returns
///
/// Attack bitboard along the masked line under the given occupancy.
const fn line_attacks(square: u8, occupancy: u64, mask: u64) -> u64 {
    let bit = 1_u64 << square;
    let forward = (occupancy & mask).wrapping_sub(bit << 1);
    let reverse_bit = bit.reverse_bits();
    let reverse_occupancy = (occupancy & mask).reverse_bits();
    let reverse = reverse_occupancy.wrapping_sub(reverse_bit << 1);
    (forward ^ reverse.reverse_bits()) & mask
}

#[cfg(test)]
mod tests;
