//! Checks on the shared fuzz kit itself, in `tests/common/mod.rs`.
//!
//! A fuzz test is only as good as its inputs, and a kit fault shows as nothing
//! at all: a generator that is not the one documented makes every printed seed
//! replay a different run, and a Chess960 numbering that repeats or skips
//! back ranks quietly shrinks the positions every walk starts from. Both are
//! pinned here, once, rather than trusted in each test that uses them.

// Each test binary compiles the whole fuzz kit and uses only part of it.
#[allow(dead_code)]
mod common;

use common::{chess960_start_fen, SplitMix64};
use janus_core::Position;
use std::collections::HashSet;

/// Used for verifying that the kit's generator is `SplitMix64` exactly, so a
/// printed seed means the same stream in every checkout.
///
/// The expected values are the published first outputs of `SplitMix64` from
/// seed zero, as used to seed the xoshiro family.
#[test]
fn the_generator_reproduces_the_published_splitmix64_stream() {
    let mut rng = SplitMix64::new(0);
    assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
    assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
    assert_eq!(rng.next_u64(), 0x06c4_5d18_8009_454f);
}

/// Used for verifying that bounded draws stay in range and reach both ends.
#[test]
fn bounded_draws_cover_their_whole_range_and_nothing_else() {
    let mut rng = SplitMix64::new(0x6b69_7420_7261_6e67);
    for bound in [1_usize, 2, 3, 7, 64, 960] {
        let mut seen = vec![false; bound];
        for _ in 0..bound * 64 {
            let drawn = rng.below(bound);
            assert!(drawn < bound, "{drawn} drawn below {bound}");
            seen[drawn] = true;
        }
        assert!(
            seen.iter().all(|&hit| hit),
            "a value below {bound} was never drawn"
        );
    }
}

/// Used for verifying that the Scharnagl numbering names 960 distinct, legal
/// Chess960 starts, with number 518 the orthodox array.
///
/// A legal parse with all four rook-file rights already implies the king
/// stands between its rooks on both sides; the bishop check covers what the
/// parser does not, the opposite square colours.
#[test]
fn the_chess960_numbering_names_every_start_once() {
    let mut boards = HashSet::new();
    for index in 0..960 {
        let fen = chess960_start_fen(index);
        let position = Position::from_fen_in_variant(&fen, true)
            .unwrap_or_else(|error| panic!("start {index} ({fen}) is illegal: {error}"));
        assert_eq!(position.to_fen(), fen, "start {index} does not round-trip");
        let placement = fen.split_whitespace().next().unwrap_or_default();
        let back_rank = placement.split('/').nth(7).unwrap_or_default().to_owned();
        let bishops: Vec<usize> = back_rank.match_indices('B').map(|(file, _)| file).collect();
        assert_eq!(bishops.len(), 2, "start {index}: {back_rank}");
        assert_ne!(
            bishops[0] % 2,
            bishops[1] % 2,
            "start {index} puts both bishops on one colour: {back_rank}"
        );
        assert!(
            boards.insert(back_rank),
            "start {index} repeats a back rank"
        );
    }
    assert_eq!(
        Position::from_fen_in_variant(&chess960_start_fen(518), true).ok(),
        Some(Position::start_in_variant(true)),
        "start 518 is not the orthodox array"
    );
}
