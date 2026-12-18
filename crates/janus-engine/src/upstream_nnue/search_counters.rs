//! Per-worker measurements used by incremental NNUE tests and profiles.

use super::threats::MAX_THREAT_ANCESTOR_GAP;

/// Counts search work at the sites that perform it in test builds.
#[derive(Default)]
pub(super) struct SearchCounters {
    /// Used for counting cache-backed `HalfKA` perspective refreshes in test builds.
    pub(super) half_ka_cached_refreshes: usize,
    /// Used for counting real moves notified to the incremental state.
    ///
    /// The denominator for the refresh counts above: without it a refresh
    /// total says nothing about whether ordinary quiet moves cause one.
    pub(super) half_ka_moves: usize,
    /// Used for counting changed `HalfKA` rows applied by cached refreshes in test
    /// builds.
    pub(super) half_ka_refresh_changed_rows: usize,
    /// Used for counting parent-seeded threat materializations in test builds.
    pub(super) threat_parent_materializations: usize,
    /// Used for counting full perspective refreshes in test builds.
    pub(super) threat_perspective_refreshes: usize,
    /// Used for counting those refreshes served from the rebuild cache in test builds.
    pub(super) threat_cached_refreshes: usize,
    /// Used for counting changed threat rows applied by cached refreshes in test
    /// builds.
    pub(super) threat_cached_refresh_rows: usize,
    /// Used for counting changed threat rows applied in test builds.
    pub(super) threat_changed_rows: usize,
    /// Used for counting model-valid threat rows added by full perspective
    /// refreshes in test builds.
    ///
    /// Counted separately from [`Self::threat_changed_rows`] because a refresh
    /// adds every valid contact row of a perspective while a parent-seeded
    /// delta adds only the rows that changed. Comparing the two is the only
    /// way to see how threat row work actually divides, since the event counts
    /// alone understate refreshes by roughly the ratio of those two row
    /// counts.
    pub(super) threat_refresh_rows: usize,
    /// Used for recording a histogram over materialized perspectives of where
    /// their sums came from, in test builds.
    ///
    /// Bin `n` for `1 <= n <= MAX_THREAT_ANCESTOR_GAP` counts perspectives
    /// seeded through `n` parent links; null plies do not add links because
    /// they alias a physical slot. Bin `0` is unused and the final bin
    /// counts perspectives rebuilt from scratch. Its total is therefore twice
    /// the materialization count, and its final bin equals
    /// [`Self::threat_perspective_refreshes`].
    pub(super) threat_ancestor_gap: [usize; MAX_THREAT_ANCESTOR_GAP + 2],
}

impl SearchCounters {
    /// Initializes the two cached `HalfKA` root perspectives without counting a move.
    pub(super) fn new(root_changed_rows: usize) -> Self {
        Self {
            half_ka_cached_refreshes: 2,
            half_ka_refresh_changed_rows: root_changed_rows,
            ..Self::default()
        }
    }

    /// Counts a move entering a new physical accumulator slot.
    pub(super) fn record_move(&mut self) {
        self.half_ka_moves += 1;
    }

    /// Counts cache-backed `HalfKA` perspectives and the corresponding row changes.
    pub(super) fn record_half_ka_refreshes(&mut self, refreshes: usize, changed_rows: usize) {
        self.half_ka_cached_refreshes += refreshes;
        self.half_ka_refresh_changed_rows += changed_rows;
    }

    /// Counts rows added or removed when replay supplies a threat perspective.
    pub(super) fn record_threat_replay(&mut self, changed_rows: usize) {
        self.threat_changed_rows += changed_rows;
    }

    /// Records one rebuilt threat perspective and the rows applied.
    pub(super) fn record_threat_refresh(&mut self, rows: usize, cached: bool) {
        self.threat_perspective_refreshes += 1;
        if cached {
            self.threat_cached_refreshes += 1;
            self.threat_cached_refresh_rows += rows;
        } else {
            self.threat_refresh_rows += rows;
        }
    }

    /// Counts slots with an ancestor seed and records both perspectives' sources.
    pub(super) fn record_threat_sources(&mut self, seed_gaps: [usize; 2]) {
        self.threat_parent_materializations += usize::from(seed_gaps != [0; 2]);
        for gap in seed_gaps {
            let bin = if gap == 0 {
                MAX_THREAT_ANCESTOR_GAP + 1
            } else {
                gap
            };
            self.threat_ancestor_gap[bin] += 1;
        }
    }
}
