//! Search-owned memory: the persistent evaluation cache, the
//! transposition-table storage switch, and the fallible allocation helpers
//! both use.

use super::history::{CAPTURE_HISTORY_BUCKETS, CONTINUATION_BUCKETS};
#[cfg(janus_search_stats)]
use super::search_stats;
use super::{Move, SearchError, SharedTranspositionTable, TranspositionTable, TtHit, TtPayload};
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

/// Used for the thread count above which the evaluation cache is shrunk.
///
/// The cache is **per worker**, so a flat large size becomes gigabytes at
/// competition thread counts: 2^20 buckets occupy 16 MiB, which is 16 GiB
/// across 1024 threads. Above this many workers the size is halved for each
/// doubling of the thread count, down to [`EVAL_CACHE_ENTRIES`].
const EVAL_CACHE_FULL_SIZE_THREADS: usize = 16;

/// Used for choosing the evaluation-cache size for a worker pool.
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
    let workers = threads.max(1);
    if workers <= EVAL_CACHE_FULL_SIZE_THREADS {
        return EVAL_CACHE_ENTRIES_LARGE;
    }
    let shrink = (workers / EVAL_CACHE_FULL_SIZE_THREADS).next_power_of_two();
    (EVAL_CACHE_ENTRIES_LARGE / shrink).max(EVAL_CACHE_ENTRIES)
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

impl EvaluationCacheEntry {
    /// Used for retrieving the cached score only when the bucket contains the
    /// exact key.
    ///
    /// # Arguments
    ///
    /// * `key` - clock-free position key to look up
    ///
    /// # Returns
    ///
    /// The cached score, or `None` on an empty or colliding bucket.
    pub(super) fn score(&self, key: u64) -> Option<i32> {
        let hit = self.occupied && self.key == key;
        #[cfg(janus_search_stats)]
        search_stats::record_eval_probe(hit);
        hit.then_some(self.score)
    }

    /// Used for replacing the key and score in the key's direct-mapped
    /// bucket.
    ///
    /// # Arguments
    ///
    /// * `key` - clock-free position key to store
    /// * `score` - static score associated with `key`
    pub(super) fn store(&mut self, key: u64, score: i32) {
        *self = Self {
            key,
            score,
            occupied: true,
        };
    }
}

/// Exact-key, direct-mapped cache with evaluator-declared reuse lifetime.
///
/// Alpha-beta treats
/// [`SearchEvaluator::evaluate`](crate::evaluator::SearchEvaluator::evaluate)
/// as position-pure during a search; its mutable receiver may hold inference
/// scratch, but the returned score must depend only on the position. Every
/// bucket carries an explicit occupancy bit and the complete key, so key zero
/// and every `i32` score remain representable and cache-index collisions are
/// detected by exact key checks.
pub(super) struct EvaluationCache {
    entries: Vec<EvaluationCacheEntry>,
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

/// Move-ordering allocations owned by one worker. Every root context zeros
/// the cells before use, independently of the worker's learned corrections.
#[derive(Default)]
pub(super) struct OrderingHistory {
    /// Butterfly history indexed by source and destination squares.
    pub(super) butterfly: Vec<i32>,
    /// Capture history indexed by colored mover, target, and victim kind.
    pub(super) captures: Vec<i16>,
    /// Piece-square continuation history one ply back.
    pub(super) one: Vec<i16>,
    /// Piece-square continuation history two plies back.
    pub(super) two: Vec<i16>,
    /// Piece-square continuation history four plies back.
    pub(super) four: Vec<i16>,
}

impl OrderingHistory {
    /// Admits all five allocations, returning a resource error on refusal.
    pub(super) fn try_new() -> Result<Self, SearchError> {
        let continuation_cells = CONTINUATION_BUCKETS * CONTINUATION_BUCKETS;
        Ok(Self {
            butterfly: try_filled_vec(64 * 64, 0)?,
            captures: try_filled_vec(CAPTURE_HISTORY_BUCKETS, 0)?,
            one: try_filled_vec(continuation_cells, 0)?,
            two: try_filled_vec(continuation_cells, 0)?,
            four: try_filled_vec(continuation_cells, 0)?,
        })
    }

    /// Admits the tables on first use. The empty default is replaced only
    /// after all five allocations succeed.
    pub(super) fn prepare(&mut self) -> Result<(), SearchError> {
        if self.butterfly.is_empty() {
            *self = Self::try_new()?;
        }
        Ok(())
    }

    /// Resets the ordering heuristics without releasing their backing storage.
    pub(super) fn clear(&mut self) {
        self.butterfly.fill(0);
        self.captures.fill(0);
        self.one.fill(0);
        self.two.fill(0);
        self.four.fill(0);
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
            entries: try_filled_vec(entry_count, EvaluationCacheEntry::default())?,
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
        self.entries.len()
    }

    /// Invalidates every bucket while keeping the allocation.
    pub(super) fn clear(&mut self) {
        for entry in &mut self.entries {
            entry.occupied = false;
        }
    }

    /// Counts the entries that can participate in a lookup.
    #[cfg(test)]
    pub(super) fn occupied_count(&self) -> usize {
        self.entries.iter().filter(|entry| entry.occupied).count()
    }

    /// Reports the capacity retained across searches and clears.
    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    /// Returns the direct-mapped bucket for the position key.
    pub(super) fn entry(&mut self, key: u64) -> &mut EvaluationCacheEntry {
        let index = self.index(key);
        &mut self.entries[index]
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
    fn fallible_evaluation_cache_admission_preserves_initial_state() {
        let cache = EvaluationCache::new(4);
        assert_eq!(std::mem::size_of::<EvaluationCacheEntry>(), 16);
        assert_eq!(cache.entries, vec![EvaluationCacheEntry::default(); 4]);
        assert_eq!(cache.mask, 3);
    }

    #[test]
    fn clearing_cache_keeps_the_allocation_and_invalidates_every_record() {
        let mut cache = EvaluationCache::new(4);
        for (key, score) in [(0, i32::MIN), (1, i32::MAX), (2, 0), (3, -1)] {
            cache.entry(key).store(key, score);
            assert_eq!(cache.entry(key).score(key), Some(score));
        }
        let allocation = cache.entries.as_ptr();
        let prior = cache.entries.clone();
        cache.clear();
        assert_eq!(cache.entries.as_ptr(), allocation);
        for (entry, old) in cache.entries.iter().zip(prior) {
            assert_eq!(entry.key, old.key);
            assert_eq!(entry.score, old.score);
            assert!(!entry.occupied);
            assert_eq!(entry.score(entry.key), None);
        }
    }
}
