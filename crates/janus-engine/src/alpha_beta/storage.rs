//! Search-owned memory: the persistent evaluation cache, the
//! transposition-table storage switch, and the fallible allocation helpers
//! both use.

use super::history::{
    OrderedMove, CAPTURE_HISTORY_BUCKETS, CONTINUATION_BUCKETS, CONTINUATION_TARGETS,
};
#[cfg(janus_search_stats)]
use super::search_stats;
use super::MAX_SEARCH_PLY;
use super::{Move, SearchError, SharedTranspositionTable, TranspositionTable, TtHit, TtPayload};
use crate::score::MAX_STATIC_SCORE;
use crate::tt::LineHit;
use std::sync::Arc;

/// Used for sizing the exact-key static-evaluation cache of one search.
const EVAL_CACHE_ENTRIES: usize = 1 << 16;

/// Used as the evaluation-cache size when memory is not the binding
/// constraint.
///
/// Growing the cache preserves output because a miss recomputes the
/// same exact score that a hit returns.
pub(super) const EVAL_CACHE_ENTRIES_LARGE: usize = 1 << 20;

/// Sixteen full-size caches. This budget covers static evaluations only.
const EVAL_CACHE_POOL_BYTES: usize = 16 * EVAL_CACHE_ENTRIES_LARGE * std::mem::size_of::<u64>();

/// Choose the largest power-of-two cache that fits each worker's share
/// of 128 MiB. Keep at least 65,536 buckets (1 MiB) even above 128 workers.
///
/// # Arguments
///
/// * `threads` - configured worker count sharing this machine
///
/// # Returns
///
/// Bucket count for each worker's evaluation cache.
#[must_use]
pub fn eval_cache_size_for_threads(threads: usize) -> usize {
    let budget = EVAL_CACHE_POOL_BYTES / threads.max(1);
    let mut entries = EVAL_CACHE_ENTRIES_LARGE;
    while entries > EVAL_CACHE_ENTRIES {
        // The first step below COMPACT_BUCKETS doubles the slot size,
        // so halving the entry count there saves no memory.
        let bytes = if entries >= COMPACT_BUCKETS {
            std::mem::size_of::<u64>()
        } else {
            std::mem::size_of::<EvaluationCacheEntry>()
        };
        if entries * bytes <= budget {
            break;
        }
        entries /= 2;
    }
    entries
}

/// Rounds a requested bucket count to a representable power of two.
pub(super) fn bounded_eval_cache_size(entries: usize) -> usize {
    entries
        .max(EVAL_CACHE_ENTRIES)
        .checked_next_power_of_two()
        .unwrap_or(1 << (usize::BITS - 1))
}

/// One full-key cache bucket. Eight-byte alignment keeps the stride 16
/// bytes even on targets that align u64 to four bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C, align(8))]
pub(super) struct EvaluationCacheEntry {
    key: u64,
    score: i32,
    occupied: bool,
}

/// The mixed index provides 18 bits of the key on tables this large.
/// The remaining 46 bits and a biased static score fit in one word.
const COMPACT_BUCKETS: usize = 1 << 18;
const SCORE_MASK: u64 = (COMPACT_BUCKETS - 1) as u64;
const SCORE_BIAS: i32 = MAX_STATIC_SCORE + 1;
const _: () = assert!((MAX_STATIC_SCORE + SCORE_BIAS) as u64 <= SCORE_MASK);

/// One direct-mapped bucket per position index in either representation.
enum EvaluationBuckets {
    Compact(Vec<u64>),
    Full(Vec<EvaluationCacheEntry>),
}

/// A borrowed bucket paired with the key that selected it. Keeping them
/// together prevents a lookup or store with a different index.
pub(super) enum EvaluationSlot<'a> {
    Compact(&'a mut u64, u64),
    Full(&'a mut EvaluationCacheEntry, u64),
}

impl EvaluationSlot<'_> {
    /// Return the exact cached score. Biasing the compact score by one
    /// more than its maximum magnitude leaves the all-zero word empty.
    #[inline]
    pub(super) fn score(&self) -> Option<i32> {
        let result = match *self {
            Self::Compact(ref word, tag) => {
                let value = **word;
                let score = i32::try_from(value & SCORE_MASK).unwrap_or(0) - SCORE_BIAS;
                (value != 0 && value & !SCORE_MASK == tag).then_some(score)
            }
            Self::Full(ref entry, key) => {
                (entry.occupied && entry.key == key).then_some(entry.score)
            }
        };
        #[cfg(janus_search_stats)]
        search_stats::record_eval_probe(result.is_some());
        result
    }

    /// Cache the clamped evaluator output before correction history.
    #[inline]
    pub(super) fn store(self, score: i32) {
        match self {
            Self::Compact(word, tag) => {
                // Out-of-range scores must never overwrite tag bits.
                *word = if (-MAX_STATIC_SCORE..=MAX_STATIC_SCORE).contains(&score) {
                    tag | u64::from((score + SCORE_BIAS).unsigned_abs())
                } else {
                    0
                };
            }
            Self::Full(entry, key) => {
                *entry = EvaluationCacheEntry {
                    key,
                    score,
                    occupied: true,
                }
            }
        }
    }
}

/// Exact-key, direct-mapped cache with evaluator-declared reuse lifetime.
///
/// Alpha-beta caches only clamped, position-pure static evaluations.
/// Evaluators whose scores depend on history bypass this cache. The index
/// fixes the low bits of key XOR (key >> 32). Matching the high 46 bits of
/// the key therefore fixes all 64 bits, including for the zero key. Smaller
/// tables keep the complete key and a separate occupancy bit.
pub(super) struct EvaluationCache {
    entries: EvaluationBuckets,
    /// Masks a mixed key into the power-of-two bucket count.
    mask: usize,
}

/// Used for admitting one fully initialized heap array without invoking the
/// process-aborting allocation path.
///
/// Capacity is reserved before initialization, so `resize` cannot grow the
/// allocation and a refusal is returned through [`SearchError`].
///
/// # Arguments
///
/// * `length` - number of initialized elements required
/// * `value` - value cloned into every element
///
/// # Returns
///
/// The initialized vector on success.
///
/// # Errors
///
/// Returns [`SearchError::ResourceExhausted`] for capacity overflow or an
/// allocator refusal.
pub(super) fn try_filled_vec<T: Clone>(length: usize, value: T) -> Result<Vec<T>, SearchError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| SearchError::ResourceExhausted)?;
    values.resize(length, value);
    Ok(values)
}

/// Initial capacities, not limits on legal moves or variation length.
const PV_CAPACITY: usize = 16;
const MOVE_CAPACITY: usize = 64;
const TRIED_CAPACITY: usize = 32;

/// A continuation table has one row per colored piece and destination.
/// Record writes at row granularity so a short search never has to zero
/// three entire 768 by 384 tables. Reads need no generation checks.
#[derive(Default)]
pub(super) struct ContinuationTable {
    cells: Vec<i16>,
    dirty: [u64; CONTINUATION_BUCKETS.div_ceil(64)],
}

impl ContinuationTable {
    fn try_new() -> Result<Self, SearchError> {
        Ok(Self {
            cells: try_filled_vec(CONTINUATION_BUCKETS * CONTINUATION_TARGETS, 0)?,
            ..Self::default()
        })
    }

    pub(super) fn cells(&self) -> &[i16] {
        &self.cells
    }

    /// The only mutable access to cells also schedules the row for reset.
    pub(super) fn row_mut(&mut self, context: u16) -> &mut [i16] {
        let row = usize::from(context);
        self.dirty[row / 64] |= 1_u64 << (row % 64);
        let start = row * CONTINUATION_TARGETS;
        &mut self.cells[start..start + CONTINUATION_TARGETS]
    }

    fn clear(&mut self) {
        for (group, mask) in self.dirty.iter_mut().enumerate() {
            let mut rows = std::mem::take(mask);
            while rows != 0 {
                let row = group * 64 + rows.trailing_zeros() as usize;
                let start = row * CONTINUATION_TARGETS;
                self.cells[start..start + CONTINUATION_TARGETS].fill(0);
                rows &= rows - 1;
            }
        }
    }
}

/// Move-ordering tables and temporary rows owned by one worker. Each root
/// resets their contents independently of the worker's learned corrections.
#[derive(Default)]
pub(super) struct OrderingHistory {
    /// Butterfly history indexed by source and destination squares.
    pub(super) butterfly: Vec<i32>,
    /// Capture history indexed by colored mover, target, and victim kind.
    pub(super) captures: Vec<i16>,
    /// Piece-square continuation history one ply back.
    pub(super) one: ContinuationTable,
    /// Piece-square continuation history two plies back.
    pub(super) two: ContinuationTable,
    /// Piece-square continuation history four plies back.
    pub(super) four: ContinuationTable,
    pub(super) pv: Vec<Vec<Move>>,
    pub(super) moves: Vec<Vec<Move>>,
    pub(super) ordered: Vec<Vec<OrderedMove>>,
    pub(super) verification: Vec<Vec<OrderedMove>>,
    pub(super) quiets: Vec<Vec<u16>>,
    pub(super) tried_captures: Vec<Vec<usize>>,
}

impl OrderingHistory {
    /// Admit the whole workspace before installing any part of it.
    pub(super) fn try_new() -> Result<Self, SearchError> {
        Ok(Self {
            butterfly: try_filled_vec(64 * 64, 0)?,
            captures: try_filled_vec(CAPTURE_HISTORY_BUCKETS, 0)?,
            one: ContinuationTable::try_new()?,
            two: ContinuationTable::try_new()?,
            four: ContinuationTable::try_new()?,
            pv: try_empty_rows(MAX_SEARCH_PLY, PV_CAPACITY)?,
            moves: try_empty_rows(MAX_SEARCH_PLY + 1, MOVE_CAPACITY)?,
            ordered: try_empty_rows(MAX_SEARCH_PLY + 1, MOVE_CAPACITY)?,
            // Only plies that actually verify an exclusion need a second list.
            verification: try_empty_rows(MAX_SEARCH_PLY, 0)?,
            quiets: try_empty_rows(MAX_SEARCH_PLY + 1, TRIED_CAPACITY)?,
            tried_captures: try_empty_rows(MAX_SEARCH_PLY + 1, TRIED_CAPACITY)?,
        })
    }

    /// Later searches reuse all capacity, including rows that grew during play.
    pub(super) fn prepare(&mut self) -> Result<(), SearchError> {
        if self.butterfly.is_empty() {
            *self = Self::try_new()?;
            return Ok(());
        }
        self.butterfly.fill(0);
        self.captures.fill(0);
        self.one.clear();
        self.two.clear();
        self.four.clear();
        self.pv.iter_mut().for_each(Vec::clear);
        self.moves.iter_mut().for_each(Vec::clear);
        self.ordered.iter_mut().for_each(Vec::clear);
        self.verification.iter_mut().for_each(Vec::clear);
        self.quiets.iter_mut().for_each(Vec::clear);
        self.tried_captures.iter_mut().for_each(Vec::clear);
        Ok(())
    }
}

/// Used for admitting empty per-ply scratch rows without an infallible
/// intermediate allocation.
///
/// Both the outer table and each row reserve their complete initial capacity;
/// an incomplete table is dropped before an error reaches the caller.
///
/// # Arguments
///
/// * `row_count` - number of independently owned scratch rows
/// * `row_capacity` - initial element capacity of each empty row
///
/// # Returns
///
/// The complete table of empty rows.
///
/// # Errors
///
/// Returns [`SearchError::ResourceExhausted`] when the outer table or any row
/// cannot reserve its complete initial capacity.
pub(super) fn try_empty_rows<T>(
    row_count: usize,
    row_capacity: usize,
) -> Result<Vec<Vec<T>>, SearchError> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(row_count)
        .map_err(|_| SearchError::ResourceExhausted)?;
    for _ in 0..row_count {
        let mut row = Vec::new();
        row.try_reserve_exact(row_capacity)
            .map_err(|_| SearchError::ResourceExhausted)?;
        rows.push(row);
    }
    Ok(rows)
}

/// Local reference storage or one atomically shared Lazy-SMP allocation.
///
/// The wrapper lets one search implementation run against either the exact
/// single-thread [`TranspositionTable`] or an [`Arc`]-shared
/// [`SharedTranspositionTable`] without duplicating call sites.
#[derive(Debug)]
pub(super) enum TableStorage {
    /// Used for exact, non-atomic storage retained by every one-thread
    /// search.
    Local(TranspositionTable),
    /// Used for one allocation shared by all workers in a parallel search
    /// pool.
    Shared(Arc<SharedTranspositionTable>),
}

impl TableStorage {
    /// Used for clearing every entry in the selected table implementation.
    pub(super) fn clear(&mut self) {
        self.clear_with_workers(usize::MAX);
    }

    /// Forwards the caller's current maintenance budget to the physical table.
    pub(super) fn clear_with_workers(&mut self, workers: usize) {
        match self {
            Self::Local(table) => table.clear_with_workers(workers),
            Self::Shared(table) => table.clear_with_workers(workers),
        }
    }

    /// Used for invalidating a shared allocation through a shared reference,
    /// as a pool coordinator does before one search.
    ///
    /// Local storage is left untouched; its single owner clears it through
    /// [`Self::clear`].
    pub(super) fn clear_if_shared(&self) {
        if let Self::Shared(table) = self {
            table.clear();
        }
    }

    /// Used for probing the selected table implementation.
    ///
    /// # Arguments
    ///
    /// * `key` - full transposition key identifying the position
    ///
    /// # Returns
    ///
    /// The stored hit for `key`, or `None` when no entry matches.
    #[inline]
    pub(super) fn probe(&self, key: u64) -> Option<TtHit> {
        match self {
            Self::Local(table) => table.probe(key),
            Self::Shared(table) => table.probe(key),
        }
    }

    /// Used for storing a validated search payload in the selected
    /// implementation.
    ///
    /// # Arguments
    ///
    /// * `key` - full transposition key identifying the position
    /// * `payload` - depth, score, bound, and best-move payload to record
    /// * `generation` - age tag of the storing search
    pub(super) fn store(&mut self, key: u64, payload: TtPayload, generation: u16) {
        match self {
            Self::Local(table) => table.store(key, payload, generation),
            Self::Shared(table) => table.store(key, payload, generation),
        }
    }

    /// Used for keeping an exact principal-variation result for the reported
    /// line, out of reach of the search's own stores.
    ///
    /// Only a shared table has a line section, so the one-thread reference
    /// path keeps its table, and with it every reported line, exactly as
    /// before. There the search is the table's only writer; the reused
    /// buckets this guards against come from helpers searching other lines.
    ///
    /// # Arguments
    ///
    /// * `key` - full transposition key identifying the position
    /// * `payload` - exact-bound payload the node also stored in the table
    /// * `continuation` - the node's principal variation after the payload's
    ///   move
    /// * `generation` - age tag of the storing search
    pub(super) fn store_line(
        &mut self,
        key: u64,
        payload: TtPayload,
        continuation: &[Move],
        generation: u16,
    ) {
        match self {
            Self::Local(_) => {}
            Self::Shared(table) => table.store_line(key, payload, continuation, generation),
        }
    }

    /// Used for probing the line section, where the reported line is
    /// continued before the main section is asked.
    ///
    /// # Arguments
    ///
    /// * `key` - full transposition key identifying the position
    ///
    /// # Returns
    ///
    /// The stored line hit and its continuation for `key`, or `None`, always
    /// `None` for a local table.
    pub(super) fn probe_line(&self, key: u64) -> Option<LineHit> {
        match self {
            Self::Local(_) => None,
            Self::Shared(table) => table.probe_line(key),
        }
    }

    /// Used for sampling current-generation occupancy in per mille.
    ///
    /// # Arguments
    ///
    /// * `generation` - age tag whose entries count as current
    ///
    /// # Returns
    ///
    /// Sampled occupancy in per mille for the given generation.
    pub(super) fn hashfull_per_mille(&self, generation: u16) -> u16 {
        match self {
            Self::Local(table) => table.hashfull_per_mille(generation),
            Self::Shared(table) => table.hashfull_per_mille(generation),
        }
    }

    /// Used for returning and advancing the shared generation, if storage is
    /// shared.
    ///
    /// # Returns
    ///
    /// The newly advanced shared generation, or `None` for local storage.
    pub(super) fn advance_shared_generation(&self) -> Option<u16> {
        match self {
            Self::Local(_) => None,
            Self::Shared(table) => Some(table.advance_generation()),
        }
    }

    /// Used for reading the current shared generation, if storage is shared.
    ///
    /// # Returns
    ///
    /// The current shared generation, or `None` for local storage.
    pub(super) fn shared_generation(&self) -> Option<u16> {
        match self {
            Self::Local(_) => None,
            Self::Shared(table) => Some(table.generation()),
        }
    }

    /// Used for counting the buckets in either storage implementation.
    ///
    /// # Returns
    ///
    /// The number of buckets in the selected table.
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Local(table) => table.len(),
            Self::Shared(table) => table.len(),
        }
    }

    /// Used for testing whether this storage references an atomic shared
    /// allocation.
    ///
    /// # Returns
    ///
    /// `true` when the storage wraps a [`SharedTranspositionTable`].
    pub(super) fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }
}

impl EvaluationCache {
    /// Used for fallibly allocating an empty cache with a power-of-two number
    /// of buckets.
    ///
    /// # Arguments
    ///
    /// * `entry_count` - number of direct-mapped buckets; must be a power of
    ///   two
    ///
    /// # Returns
    ///
    /// An empty cache whose buckets are all unoccupied.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::ResourceExhausted`] when the bucket array
    /// cannot be admitted.
    ///
    /// # Panics
    ///
    /// Panics when `entry_count` is not a power of two.
    pub(super) fn try_new(entry_count: usize) -> Result<Self, SearchError> {
        assert!(
            entry_count.is_power_of_two(),
            "evaluation-cache size must be a power of two"
        );
        Ok(Self {
            entries: if entry_count >= COMPACT_BUCKETS {
                EvaluationBuckets::Compact(try_filled_vec(entry_count, 0)?)
            } else {
                EvaluationBuckets::Full(try_filled_vec(
                    entry_count,
                    EvaluationCacheEntry::default(),
                )?)
            },
            mask: entry_count - 1,
        })
    }

    /// Used for constructing an admitted cache in tests that exercise cache
    /// semantics rather than allocation failure.
    ///
    /// # Arguments
    ///
    /// * `entry_count` - power-of-two number of cache buckets
    ///
    /// # Returns
    ///
    /// A fully admitted empty cache.
    ///
    /// # Panics
    ///
    /// Panics if the test process cannot admit its small requested cache.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    pub(super) fn new(entry_count: usize) -> Self {
        Self::try_new(entry_count).expect("test evaluation cache allocation succeeds")
    }

    /// Counts the buckets in the resident allocation.
    pub(super) fn len(&self) -> usize {
        self.mask + 1
    }

    /// Invalidates every bucket while keeping the allocation.
    pub(super) fn clear(&mut self) {
        match &mut self.entries {
            EvaluationBuckets::Compact(words) => words.fill(0),
            EvaluationBuckets::Full(slots) => {
                for entry in slots {
                    entry.occupied = false;
                }
            }
        }
    }

    /// Counts the entries that can participate in a lookup.
    #[cfg(test)]
    pub(super) fn occupied_count(&self) -> usize {
        match &self.entries {
            EvaluationBuckets::Compact(words) => words.iter().filter(|word| **word != 0).count(),
            EvaluationBuckets::Full(slots) => slots.iter().filter(|entry| entry.occupied).count(),
        }
    }

    /// Reports the capacity retained across searches and clears.
    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        match &self.entries {
            EvaluationBuckets::Compact(words) => words.capacity(),
            EvaluationBuckets::Full(slots) => slots.capacity(),
        }
    }

    /// Returns the direct-mapped bucket for the position key.
    #[inline]
    pub(super) fn entry(&mut self, key: u64) -> EvaluationSlot<'_> {
        let index = self.index(key);
        match &mut self.entries {
            EvaluationBuckets::Compact(words) => {
                EvaluationSlot::Compact(&mut words[index], key & !SCORE_MASK)
            }
            EvaluationBuckets::Full(slots) => EvaluationSlot::Full(&mut slots[index], key),
        }
    }

    /// Used for mixing a 64-bit key and mapping it into the cache's bucket
    /// range.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit key to fold and mask
    ///
    /// # Returns
    ///
    /// A bucket index below the cache's power-of-two size.
    #[inline]
    pub(super) fn index(&self, key: u64) -> usize {
        let mixed = key ^ (key >> 32);
        // The masked value is below 2^32; only a sub-32-bit `usize` could refuse it.
        usize::try_from(mixed & u64::from(u32::MAX)).unwrap_or(0) & self.mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_cache_budget_uses_resident_bytes_across_layouts() {
        // Inspect the actual allocation at each tier, including the two
        // different bucket counts that occupy exactly the same space.
        let tiers = (16..=20)
            .rev()
            .map(|bits| {
                let count = 1 << bits;
                let cache = EvaluationCache::new(count);
                let bytes = match &cache.entries {
                    EvaluationBuckets::Compact(words) => std::mem::size_of_val(words.as_slice()),
                    EvaluationBuckets::Full(slots) => std::mem::size_of_val(slots.as_slice()),
                };
                (count, bytes)
            })
            .collect::<Vec<_>>();
        for workers in (0..=1024).chain([usize::MAX]) {
            let budget = (128 << 20) / workers.max(1);
            let expected = tiers
                .iter()
                .find(|(_, bytes)| *bytes <= budget)
                .map_or(1 << 16, |&(count, _)| count);
            assert_eq!(eval_cache_size_for_threads(workers), expected, "{workers}");
        }
    }

    #[test]
    fn fallible_evaluation_cache_admission_preserves_initial_state() {
        let cache = EvaluationCache::new(4);
        assert_eq!(std::mem::size_of::<EvaluationCacheEntry>(), 16);
        let EvaluationBuckets::Full(entries) = &cache.entries else {
            panic!("expected full keys")
        };
        assert_eq!(*entries, vec![EvaluationCacheEntry::default(); 4]);
        assert_eq!(cache.mask, 3);
    }

    #[test]
    fn clearing_cache_keeps_the_allocation_and_invalidates_every_record() {
        let mut cache = EvaluationCache::new(4);
        for (key, score) in [(0, i32::MIN), (1, i32::MAX), (2, 0), (3, -1)] {
            cache.entry(key).store(score);
            assert_eq!(cache.entry(key).score(), Some(score));
        }
        let EvaluationBuckets::Full(entries) = &cache.entries else {
            panic!("expected full keys")
        };
        let allocation = entries.as_ptr();
        let prior = entries.clone();
        cache.clear();
        let EvaluationBuckets::Full(entries) = &cache.entries else {
            panic!("expected full keys")
        };
        assert_eq!(entries.as_ptr(), allocation);
        for (entry, old) in entries.iter().zip(&prior) {
            assert_eq!(entry.key, old.key);
            assert_eq!(entry.score, old.score);
            assert!(!entry.occupied);
        }
        for old in prior {
            assert_eq!(cache.entry(old.key).score(), None);
        }
    }

    #[test]
    fn compact_cache_round_trips_every_static_score_and_rejects_bad_scores() {
        let mut cache = EvaluationCache::new(COMPACT_BUCKETS);
        for key in [0, u64::MAX] {
            assert_eq!(cache.entry(key).score(), None);
            for score in -MAX_STATIC_SCORE..=MAX_STATIC_SCORE {
                cache.entry(key).store(score);
                assert_eq!(cache.entry(key).score(), Some(score));
            }
            for bad in [
                i32::MIN,
                -MAX_STATIC_SCORE - 1,
                MAX_STATIC_SCORE + 1,
                i32::MAX,
            ] {
                cache.entry(key).store(0);
                cache.entry(key).store(bad);
                assert_eq!(cache.entry(key).score(), None);
            }
        }
    }

    #[test]
    fn compact_cache_checks_all_tag_bits_and_clears_in_place() {
        for size in [COMPACT_BUCKETS, EVAL_CACHE_ENTRIES_LARGE] {
            let mut cache = EvaluationCache::new(size);
            let EvaluationBuckets::Compact(words) = &cache.entries else {
                panic!("expected compact buckets")
            };
            let allocation = words.as_ptr();
            assert_eq!(std::mem::size_of_val(words.as_slice()), 8 * size);
            // These keys have the same tag but select different buckets.
            cache.entry(0).store(0);
            cache.entry(1).store(1);
            assert_eq!(cache.entry(0).score(), Some(0));
            assert_eq!(cache.entry(1).score(), Some(1));
            assert_eq!(cache.entry(2).score(), None);
            assert_eq!(cache.entry(COMPACT_BUCKETS as u64).score(), None);
            for key in [0, 1, u64::MAX, 0x1020_3040_5060_7080] {
                cache.entry(key).store(-MAX_STATIC_SCORE);
                for bit in size.trailing_zeros()..64 {
                    let change = 1_u64 << bit;
                    // Cancel the high half's contribution to the index.
                    let other = key ^ change ^ (change >> 32);
                    assert_eq!(cache.index(other), cache.index(key));
                    assert_eq!(cache.entry(other).score(), None);
                    cache.entry(other).store(MAX_STATIC_SCORE);
                    assert_eq!(cache.entry(key).score(), None);
                    cache.entry(key).store(-MAX_STATIC_SCORE);
                    assert_eq!(cache.entry(other).score(), None);
                }
            }
            cache.clear();
            assert_eq!(cache.occupied_count(), 0);
            let EvaluationBuckets::Compact(words) = &cache.entries else {
                panic!("expected compact buckets")
            };
            assert_eq!(words.as_ptr(), allocation);
        }
    }
}
