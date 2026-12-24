//! Worker-local refresh entries for the small network.
//!
//! The king square and perspective determine the interpretation of every
//! piece row. Keep the last board seen for each such pair. The next board can
//! be a sibling, a null move or an unrelated position. Comparing all twelve
//! bitboards catches captures on occupied squares and changes of piece type.

use super::{
    bucket, half_ka_feature, SmallNnue, BUCKET_COUNT, HALF_TRANSFORMED_DIMENSIONS,
    TRANSFORMED_DIMENSIONS,
};
use crate::evaluator::{EvaluationCachePolicy, Evaluator, SearchEvaluator};
use janus_core::{Color, Piece, PieceKind, Position, Square};
use std::ops::{AddAssign, SubAssign};
use std::sync::Arc;

// A legal board contributes at most 32 rows per perspective. During a
// refresh we may briefly have rows from both the old and new placement.
const MAX_ROWS: u32 = 32;

/// A `HalfKA` row consists of a 64-square plane plus the oriented square.
/// Janus numbers A8 as zero. The rank and file flips are XORs on the low
/// six bits, so the A8 feature is a mask for every square in that plane.
/// Derive it once from the same mapping used by full evaluation and training.
fn feature_masks() -> &'static [[u16; 12]; 128] {
    static MASKS: std::sync::OnceLock<[[u16; 12]; 128]> = std::sync::OnceLock::new();
    MASKS.get_or_init(|| {
        let mut masks = [[0; 12]; 128];
        for side in [Color::White, Color::Black] {
            for king in Square::in_bitboard(u64::MAX) {
                let slot = side.index() * 64 + usize::from(king.index());
                for color in [Color::White, Color::Black] {
                    for kind in PieceKind::ALL {
                        let piece = Piece::new(color, kind);
                        let mask = half_ka_feature(side.index(), piece, Square::A8, king);
                        #[allow(clippy::expect_used)] // Invariant: HalfKA indices fit in 15 bits.
                        let mask = u16::try_from(mask).expect("HalfKA feature fits in u16");
                        masks[slot][piece.index()] = mask;
                    }
                }
            }
        }
        masks
    })
}

fn compact_sums_fit(model: &SmallNnue) -> bool {
    let magnitude =
        |weights: &[i16]| u32::from(weights.iter().map(|w| w.unsigned_abs()).max().unwrap_or(0));
    let lanes = magnitude(&model.ft_biases) + MAX_ROWS * magnitude(&model.ft_weights);
    let material = model
        .ft_psqt
        .iter()
        .map(|w| w.unsigned_abs())
        .max()
        .unwrap_or(0);
    i16::try_from(lanes).is_ok()
        && i32::try_from(u64::from(MAX_ROWS) * 2 * u64::from(material)).is_ok()
}

/// Only the completed sum is observed. A compact lane may wrap during a
/// refresh, but addition and subtraction modulo 2^16 recover the exact
/// final value because the bound above holds for the entire placement.
trait Lane: Copy + From<i16> + Into<i32> {
    fn add(&mut self, weight: i16);
    fn remove(&mut self, weight: i16);
}

impl Lane for i16 {
    fn add(&mut self, weight: i16) {
        *self = self.wrapping_add(weight);
    }

    fn remove(&mut self, weight: i16) {
        *self = self.wrapping_sub(weight);
    }
}

impl Lane for i32 {
    fn add(&mut self, weight: i16) {
        *self += i32::from(weight);
    }

    fn remove(&mut self, weight: i16) {
        *self -= i32::from(weight);
    }
}

#[derive(Clone)]
struct Entry<L, P> {
    pieces: [u64; 12],
    lanes: [L; TRANSFORMED_DIMENSIONS],
    psqt: [P; BUCKET_COUNT],
}

impl<L, P> Entry<L, P>
where
    L: Lane,
    P: Copy + From<i32> + Into<i64> + AddAssign + SubAssign,
{
    fn allocate(model: &SmallNnue) -> Vec<Self> {
        const COUNT: usize = 2 * 64;
        let mut entries = Vec::new();
        if entries.try_reserve_exact(COUNT).is_ok() {
            entries.resize(
                COUNT,
                Self {
                    pieces: [0; 12],
                    lanes: std::array::from_fn(|i| L::from(model.ft_biases[i])),
                    psqt: [P::from(0); BUCKET_COUNT],
                },
            );
        }
        entries
    }

    /// Update the sums of this king perspective using just the changed rows.
    fn refresh(&mut self, model: &SmallNnue, position: &Position, masks: &[u16; 12]) {
        // A single move often affects several rows. Accumulate all row
        // changes locally so the worker writes the final sums just once.
        let mut lanes = self.lanes;
        let mut material = self.psqt;
        for color in [Color::White, Color::Black] {
            for kind in PieceKind::ALL {
                let piece = Piece::new(color, kind);
                let current = position.piece_bitboard(piece);
                let prior = self.pieces[piece.index()];
                if prior == current {
                    continue;
                }
                self.pieces[piece.index()] = current;
                let mask = usize::from(masks[piece.index()]);
                for square in Square::in_bitboard(current ^ prior) {
                    let feature = mask ^ usize::from(square.index());
                    let base = feature * TRANSFORMED_DIMENSIONS;
                    let row = &model.ft_weights[base..base + TRANSFORMED_DIMENSIONS];
                    let base = feature * BUCKET_COUNT;
                    let psqt = &model.ft_psqt[base..base + BUCKET_COUNT];
                    if current & square.bit() != 0 {
                        for (lane, &w) in lanes.iter_mut().zip(row) {
                            lane.add(w);
                        }
                        for i in 0..BUCKET_COUNT {
                            material[i] += P::from(psqt[i]);
                        }
                    } else {
                        for (lane, &w) in lanes.iter_mut().zip(row) {
                            lane.remove(w);
                        }
                        for i in 0..BUCKET_COUNT {
                            material[i] -= P::from(psqt[i]);
                        }
                    }
                }
            }
        }
        self.lanes = lanes;
        self.psqt = material;
    }

    fn evaluate(entries: &mut [Self], model: &SmallNnue, position: &Position) -> i32 {
        let count = position.occupancy().count_ones();
        if entries.is_empty() || count > MAX_ROWS {
            return model.predict(position);
        }
        let bucket = bucket(count as usize);
        let mut transformed = [0; TRANSFORMED_DIMENSIONS];
        let mut psqt = [0; 2];
        let masks = feature_masks();
        let us = position.side_to_move();
        for (half, side) in [us, us.opposite()].into_iter().enumerate() {
            let king = position.king_square(side);
            let slot = side.index() * 64 + usize::from(king.index());
            let entry = &mut entries[slot];
            entry.refresh(model, position, &masks[slot]);
            psqt[half] = entry.psqt[bucket].into();
            let offset = half * HALF_TRANSFORMED_DIMENSIONS;
            SmallNnue::activate(
                &entry.lanes,
                &mut transformed[offset..offset + HALF_TRANSFORMED_DIMENSIONS],
            );
        }
        model.finish(&transformed, psqt[0] - psqt[1], bucket)
    }
}

enum Cache {
    Compact(Vec<Entry<i16, i32>>),
    Wide(Vec<Entry<i32, i64>>),
}

/// A SMALLNNUE evaluator with a private piece-placement cache.
///
/// Clones share the immutable network and start with empty entries.
/// Evaluation has no move-order or search-lifetime requirements.
pub struct SmallNnueEvaluator {
    model: Arc<SmallNnue>,
    entries: Cache,
}

impl SmallNnueEvaluator {
    /// Prepare one entry per color and king square. A worker without space
    /// for the cache keeps using the network's full evaluation.
    #[must_use]
    pub fn new(model: Arc<SmallNnue>) -> Self {
        let compact = compact_sums_fit(&model);
        Self::with_storage(model, compact)
    }

    fn with_storage(model: Arc<SmallNnue>, compact: bool) -> Self {
        let entries = if compact {
            Cache::Compact(Entry::allocate(&model))
        } else {
            Cache::Wide(Entry::allocate(&model))
        };
        Self { model, entries }
    }
}

impl Clone for SmallNnueEvaluator {
    fn clone(&self) -> Self {
        Self::with_storage(
            Arc::clone(&self.model),
            matches!(self.entries, Cache::Compact(_)),
        )
    }
}

impl Evaluator for SmallNnueEvaluator {
    fn evaluate(&mut self, position: &Position) -> i32 {
        match &mut self.entries {
            Cache::Compact(entries) => Entry::evaluate(entries, &self.model, position),
            Cache::Wide(entries) => Entry::evaluate(entries, &self.model, position),
        }
    }
}

impl SearchEvaluator for SmallNnueEvaluator {
    fn evaluation_cache_policy(&self) -> EvaluationCachePolicy {
        EvaluationCachePolicy::PersistentPosition
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // Test positions and moves must parse successfully.
mod tests {
    use super::*;
    use crate::small_nnue::{tests::psqt_fixture, HALF_KA_DIMENSIONS};

    /// Exercise both orientations and every color, piece and square, even
    /// combinations a legal board cannot contain.
    #[test]
    fn feature_masks_match_all_half_ka_rows() {
        let masks = feature_masks();
        for (slot, row) in masks.iter().enumerate() {
            let king = Square::new(u8::try_from(slot % 64).unwrap()).unwrap();
            for color in [Color::White, Color::Black] {
                for kind in PieceKind::ALL {
                    let piece = Piece::new(color, kind);
                    let mask = usize::from(row[piece.index()]);
                    for square in Square::in_bitboard(u64::MAX) {
                        let expected = half_ka_feature(slot / 64, piece, square, king);
                        assert_eq!(mask ^ usize::from(square.index()), expected);
                    }
                }
            }
        }
    }

    /// Keep a full-width reference sum independent of the refresh order.
    /// Check all buckets before clipping, including weights that cancel.
    fn check(worker: &mut SmallNnueEvaluator, position: &Position) {
        let expected = worker.model.predict(position);
        assert_eq!(worker.evaluate(position), expected);
        let model = &worker.model;
        let us = position.side_to_move();
        let (sides, _) = SmallNnue::active_features(position);
        for (perspective, features) in [us, us.opposite()].into_iter().zip(sides) {
            let square = usize::from(position.king_square(perspective).index());
            let slot = perspective.index() * 64 + square;
            let mut lanes = std::array::from_fn(|i| i32::from(model.ft_biases[i]));
            let mut psqt = [0_i64; BUCKET_COUNT];
            for index in features {
                for (i, lane) in lanes.iter_mut().enumerate() {
                    *lane += i32::from(model.ft_weights[index * TRANSFORMED_DIMENSIONS + i]);
                }
                for (i, sum) in psqt.iter_mut().enumerate() {
                    *sum += i64::from(model.ft_psqt[index * BUCKET_COUNT + i]);
                }
            }
            match &worker.entries {
                Cache::Compact(entries) => {
                    assert_eq!(entries[slot].lanes.map(i32::from), lanes);
                    assert_eq!(entries[slot].psqt.map(i64::from), psqt);
                }
                Cache::Wide(entries) => {
                    assert_eq!(entries[slot].lanes, lanes);
                    assert_eq!(entries[slot].psqt, psqt);
                }
            }
        }
    }

    #[test]
    fn compact_cache_checks_the_signed_limits_and_temporary_wrap() {
        assert_eq!(std::mem::size_of::<Entry<i16, i32>>(), 384);
        assert_eq!(std::mem::size_of::<Entry<i32, i64>>(), 672);
        let mut model = psqt_fixture(&vec![0; HALF_KA_DIMENSIONS * BUCKET_COUNT], 0);
        // Bias ±31 and 32 rows of ±1023 reach exactly ±32767. One more
        // row while relocating a pawn crosses the boundary in both signs.
        for (i, w) in model.ft_weights.iter_mut().enumerate() {
            *w = if i % 2 == 0 { 1023 } else { -1023 };
        }
        for (i, bias) in model.ft_biases.iter_mut().enumerate() {
            *bias = if i % 2 == 0 { 31 } else { -31 };
        }
        model.ft_psqt.fill(-(i32::MAX / 64));
        assert!(compact_sums_fit(&model));
        for invalid in [32, -32, i16::MIN] {
            model.ft_biases[0] = invalid;
            assert!(!compact_sums_fit(&model));
        }
        model.ft_biases[0] = 31;
        for invalid in [1024, -1024, i16::MIN] {
            model.ft_weights[0] = invalid;
            assert!(!compact_sums_fit(&model));
        }
        model.ft_weights[0] = 1023;
        for invalid in [i32::MAX / 64 + 1, i32::MIN / 64, i32::MIN] {
            model.ft_psqt[0] = invalid;
            assert!(!compact_sums_fit(&model));
        }
        model.ft_psqt[0] = i32::MAX / 64;
        exercise(model, true);
    }

    #[test]
    fn refresh_tracks_arbitrary_board_changes_at_full_weight_range() {
        let mut model = psqt_fixture(&vec![0; HALF_KA_DIMENSIONS * BUCKET_COUNT], 0);
        for (i, weight) in model.ft_weights.iter_mut().enumerate() {
            *weight = match i % 7 {
                0 => i16::MIN,
                1 => i16::MAX,
                _ => i16::try_from(i % 101).unwrap() - 50,
            };
        }
        for (i, weight) in model.ft_psqt.iter_mut().enumerate() {
            *weight = match i % 5 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => i32::try_from(i).unwrap(),
            };
        }
        model.ft_biases.fill(i16::MAX);
        exercise(model, false);
    }

    fn exercise(model: SmallNnue, compact: bool) {
        let mut worker = SmallNnueEvaluator::new(Arc::new(model));
        assert_eq!(matches!(worker.entries, Cache::Compact(_)), compact);
        let root = Position::start();
        check(&mut worker, &root);
        let mut other = worker.clone();
        assert!(Arc::ptr_eq(&worker.model, &other.model));
        assert_eq!(matches!(other.entries, Cache::Compact(_)), compact);
        match &other.entries {
            Cache::Compact(entries) => assert!(entries.iter().all(|e| e.pieces == [0; 12])),
            Cache::Wide(entries) => assert!(entries.iter().all(|e| e.pieces == [0; 12])),
        }
        let mut full = root.clone();
        let mv = full.parse_uci_move("e2e4").unwrap();
        let undo = full.make_move(mv).unwrap();
        check(&mut worker, &full);
        full.unmake_move(mv, undo);
        check(&mut worker, &full);
        for fen in [
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/8/8/8/8/8/8/4K3 b - - 0 1",
        ] {
            let mut position = Position::from_fen(fen).unwrap();
            check(&mut worker, &position);
            for mv in position.legal_moves() {
                let undo = position.make_move(mv).unwrap();
                check(&mut worker, &position);
                position.unmake_move(mv, undo);
                // No parent evaluation here. The next comparison is of siblings.
            }
            let undo = position.make_null().unwrap();
            check(&mut worker, &position);
            position.unmake_null(undo);
            check(&mut other, &position);
        }
        // Chess960 castling can swap two pieces on occupied squares.
        // Occupancy alone misses both changes for the stationary king.
        let mut swap =
            Position::from_fen_in_variant("4k3/8/8/8/8/8/8/5KR1 w G - 0 1", true).unwrap();
        let occupied = swap.occupancy();
        check(&mut worker, &swap);
        let castle = swap.parse_uci_move("f1g1").unwrap();
        let undo = swap.make_move(castle).unwrap();
        assert_eq!(swap.occupancy(), occupied);
        check(&mut worker, &swap);
        swap.unmake_move(castle, undo);
        check(&mut worker, &swap);
        check(&mut worker, &root);
        match &mut worker.entries {
            Cache::Compact(entries) => entries.clear(),
            Cache::Wide(entries) => entries.clear(),
        }
        assert_eq!(worker.evaluate(&root), worker.model.predict(&root));
    }

    /// Compare every input lane and material bucket with a cold evaluation
    /// after a mix of adjacent moves, skipped positions and distant siblings.
    #[test]
    fn refresh_matches_rebuild_across_unrelated_king_perspectives() {
        let mut model = psqt_fixture(&vec![0; HALF_KA_DIMENSIONS * BUCKET_COUNT], 0);
        for (i, weight) in model.ft_weights.iter_mut().enumerate() {
            *weight = i16::try_from(i % 251).unwrap() - 125;
        }
        for (i, weight) in model.ft_psqt.iter_mut().enumerate() {
            *weight = i32::try_from(i % 509).unwrap() - 254;
        }
        let model = Arc::new(model);
        assert!(compact_sums_fit(&model));
        let mut compact = SmallNnueEvaluator::new(Arc::clone(&model));
        let mut wide = SmallNnueEvaluator::with_storage(model, false);
        let mut stream = crate::split_mix::SplitMix64::new(0x1845_0ca9);
        let mut positions = [Position::start(), Position::start()];
        for i in 0..512 {
            let position = &mut positions[(i / 7) % 2];
            let legal = position.legal_moves();
            if legal.is_empty() {
                *position = Position::start();
            } else {
                let index = usize::try_from(stream.below(legal.len() as u64)).unwrap();
                position.make_move(legal[index]).unwrap();
            }
            if i % 5 != 0 {
                check(&mut compact, position);
                check(&mut wide, position);
            }
        }
    }
}
