//! Runtime inputs to the alpha-beta driver and effective pruning margins.

use super::AlphaBeta;
use crate::evaluator::SearchEvaluator;

/// Plies removed per consecutive root fail-high retry in the released search.
pub const DEFAULT_ROOT_FAIL_HIGH_REDUCTION: i32 = 1;

/// First aspiration half-width around the last completed score.
pub(super) const ASPIRATION_WINDOW: i32 = 37;

/// Per-ply score subtracted before reverse futility can return a lower bound.
pub(super) const REVERSE_FUTILITY_MARGIN: i32 = 90;

/// Per-ply allowance before shallow forward futility can skip a quiet move.
pub(super) const FUTILITY_MARGIN: i32 = 112;

/// Amount added to beta before `ProbCut` attempts its verification.
pub(super) const PROBCUT_MARGIN: i32 = 135;

/// Depth-scaled coefficient subtracted from the TT score during singular verification.
pub(super) const SINGULAR_MARGIN: i32 = 72;

/// Allowance above stand pat plus the victim's evaluator value in quiescence.
pub(super) const DELTA_MARGIN: i32 = 150;

/// Centipawns of permissible material loss per squared ply for a quiet move.
pub(super) const QUIET_SEE_PRUNE_MARGIN: i32 = 10;

/// Runtime inputs copied from an alpha-beta searcher when it admits a root.
#[derive(Clone, Copy, Debug)]
pub(super) struct SearchParams {
    /// Additional soft time per centipawn of root score decline.
    #[cfg(janus_research_tools)]
    pub(super) falling_eval_percent: i32,
    /// Plies to subtract per consecutive root fail-high retry.
    pub(super) root_fail_high_reduction: i32,
    /// Whether the profiler extends TT reads and writes beyond quiescence entry.
    #[cfg(janus_research_tools)]
    pub(super) quiescence_tt_all_plies: bool,
    /// Suppresses partial results in the test control after search returns.
    #[cfg(test)]
    pub(super) ignore_partial_root: bool,
}

impl Default for SearchParams {
    /// Uses the root and quiescence settings shipped in the UCI engine.
    fn default() -> Self {
        Self {
            #[cfg(janus_research_tools)]
            falling_eval_percent: 0,
            root_fail_high_reduction: DEFAULT_ROOT_FAIL_HIGH_REDUCTION,
            #[cfg(janus_research_tools)]
            quiescence_tt_all_plies: false,
            #[cfg(test)]
            ignore_partial_root: false,
        }
    }
}

impl<E: SearchEvaluator> AlphaBeta<E> {
    /// Creates a profiler arm that reads and writes the TT at every quiescence
    /// ply. The regular constructor confines quiescence TT access to entry.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - position evaluator used for leaf scores
    /// * `entries` - number of entries in the new local transposition table
    #[doc(hidden)]
    #[must_use]
    #[cfg(janus_research_tools)]
    pub fn research_quiescence_tt(evaluator: E, entries: usize) -> Self {
        let mut searcher = Self::with_tt_entries(evaluator, entries);
        searcher.params.quiescence_tt_all_plies = true;
        searcher
    }

    /// Sets the soft-budget extension per centipawn of root score decline.
    ///
    /// The driver measures the decline across completed iterations and caps
    /// the decline at 200 centipawns.
    ///
    /// # Arguments
    ///
    /// * `percent` - thousandths of the budget per centipawn. Zero disables the extension.
    #[cfg(janus_research_tools)]
    pub fn set_falling_eval_percent(&mut self, percent: i32) {
        self.params.falling_eval_percent = percent;
    }

    /// Sets the root fail-high depth reduction used by aspiration retries.
    ///
    /// # Arguments
    ///
    /// * `reduction` - plies per consecutive fail high. Zero disables the reduction.
    pub fn set_root_fail_high_reduction(&mut self, reduction: i32) {
        self.params.root_fail_high_reduction = reduction;
    }
}
