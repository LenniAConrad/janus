//! Deterministic regression tests tying the frozen magic data to the
//! translated CRTK search and reference attacks.

use super::*;

/// Used for regenerating every frozen multiplier from the translated
/// CRTK search.
///
/// The xorshift seed mixes a fixed base with a per-family constant, and
/// candidate magics are rejected until each relevant occupancy hashes
/// without a reference-attack collision, exactly as in the frozen CRTK
/// generator.
///
/// # Arguments
///
/// * `directions` - the family's four ray directions
/// * `expected` - frozen multipliers the search must reproduce
/// * `bishop` - `true` for the bishop family, `false` for the rook
/// * `lines` - full-board line masks feeding the reference attacks
///
/// # Panics
///
/// Panics when a regenerated multiplier differs from its frozen value.
fn assert_generated_magics(
    directions: &[(i8, i8)],
    expected: &[u64; 64],
    bishop: bool,
    lines: &LineMasks,
) {
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64
        ^ if bishop {
            0xd1b5_4a32_d192_ed03
        } else {
            0xa076_1d64_78bd_642f
        };
    for square in 0_u8..64 {
        let mask = relevant_blockers(square, directions);
        let bits = mask.count_ones();
        let size = 1_usize << bits;
        let shift = 64 - bits;
        let mut occupancies = vec![0_u64; size];
        let mut references = vec![0_u64; size];
        let mut subset = 0_u64;
        for index in 0..size {
            occupancies[index] = subset;
            references[index] = if bishop {
                bishop_reference(square, subset, lines)
            } else {
                rook_reference(square, subset, lines)
            };
            subset = subset.wrapping_sub(mask) & mask;
        }

        let mut attacks = vec![0_u64; size];
        let mut used_epoch = vec![0_u32; size];
        let mut epoch = 0_u32;
        let generated = loop {
            let magic = sparse_random(&mut rng);
            if ((mask.wrapping_mul(magic)) & 0xff00_0000_0000_0000).count_ones() < 6 {
                continue;
            }
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                used_epoch.fill(0);
                epoch = 1;
            }
            let mut valid = true;
            for index in 0..size {
                let slot = (occupancies[index].wrapping_mul(magic) >> shift) as usize;
                if used_epoch[slot] != epoch {
                    used_epoch[slot] = epoch;
                    attacks[slot] = references[index];
                } else if attacks[slot] != references[index] {
                    valid = false;
                    break;
                }
            }
            if valid {
                break magic;
            }
        };
        assert_eq!(generated, expected[square as usize], "square {square}");
    }
}

/// Used for verifying that both frozen magic arrays match the CRTK
/// deterministic search output for every square.
#[test]
fn frozen_magics_match_the_crtk_deterministic_search() {
    let lines = LineMasks::new();
    assert_generated_magics(&BISHOP_DIRECTIONS, &BISHOP_MAGICS, true, &lines);
    assert_generated_magics(&ROOK_DIRECTIONS, &ROOK_MAGICS, false, &lines);
}

/// Used for verifying that every magic-table lookup equals the hyperbola
/// reference for every relevant occupancy of every square.
#[test]
fn magic_tables_match_reference_for_every_relevant_occupancy() {
    let tables = &TABLES;
    let lines = LineMasks::new();
    for square in 0_u8..64 {
        for (entry, bishop) in [
            (&tables.bishops[square as usize], true),
            (&tables.rooks[square as usize], false),
        ] {
            let mut subset = 0_u64;
            loop {
                let expected = if bishop {
                    bishop_reference(square, subset, &lines)
                } else {
                    rook_reference(square, subset, &lines)
                };
                assert_eq!(
                    tables.lookup(entry, subset),
                    expected,
                    "square {square} occupancy {subset:#018x}"
                );
                subset = subset.wrapping_sub(entry.mask) & entry.mask;
                if subset == 0 {
                    break;
                }
            }
        }
    }
}
