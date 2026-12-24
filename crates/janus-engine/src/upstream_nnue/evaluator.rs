//! Search hooks for the shared model and its worker-local evaluator.

use super::{UpstreamNnue, UpstreamNnueSearchState, MIN_INCREMENTAL_PIECES};
use crate::evaluator::{
    validate_search_plies, Evaluator, MctsEvaluator, SearchEvaluator, SearchStateError,
};
use janus_core::{Move, Position, Undo};
use std::{fmt, sync::Arc};

/// Search-facing upstream NNUE evaluator with worker-local incremental state.
///
/// Large immutable model tensors are shared through [`Arc`]. Cloning this
/// wrapper deliberately starts with no search state, so every Lazy-SMP worker
/// receives independent accumulator slots when alpha-beta calls
/// [`SearchEvaluator::begin_search`]. Position-only and MCTS evaluation still
/// use the exact full-rebuild path.
pub struct UpstreamNnueEvaluator {
    /// Used for sharing the validated CURRENT/BIG model across workers.
    pub(super) network: Arc<UpstreamNnue>,
    /// Fallibly admitted zero-or-one workspace kept across searches.
    pub(super) search: Vec<UpstreamNnueSearchState>,
    /// Whether the retained workspace is aligned to the current root.
    pub(super) search_open: bool,
}

impl UpstreamNnueEvaluator {
    /// Used for wrapping one loaded model for use by alpha-beta or MCTS
    /// workers.
    ///
    /// # Arguments
    ///
    /// * `network` - shared validated model
    ///
    /// # Returns
    ///
    /// An evaluator with no open search state.
    #[must_use]
    pub const fn new(network: Arc<UpstreamNnue>) -> Self {
        Self {
            network,
            search: Vec::new(),
            search_open: false,
        }
    }

    /// Used for retrieving the immutable shared model.
    ///
    /// # Returns
    ///
    /// A borrow of the wrapped [`UpstreamNnue`].
    #[must_use]
    pub fn network(&self) -> &UpstreamNnue {
        &self.network
    }
}

impl Clone for UpstreamNnueEvaluator {
    /// Used for sharing model tensors while discarding another worker's
    /// search path.
    ///
    /// # Returns
    ///
    /// A new evaluator over the same [`Arc`]-shared model with no open
    /// search state.
    fn clone(&self) -> Self {
        Self::new(Arc::clone(&self.network))
    }
}

impl fmt::Debug for UpstreamNnueEvaluator {
    /// Used for printing model metadata and whether a search state is
    /// currently open.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter
    ///
    /// # Errors
    ///
    /// Propagates any failure reported by the formatter.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UpstreamNnueEvaluator")
            .field("network", &self.network)
            .field("search_open", &self.search_open)
            .field("workspace_allocated", &!self.search.is_empty())
            .finish()
    }
}

impl Evaluator for UpstreamNnue {
    /// Used for supplying the side-to-move scalar score to the general
    /// evaluator API.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The complete model-native score from
    /// [`UpstreamNnue::evaluate_internal_units`].
    fn evaluate(&mut self, position: &Position) -> i32 {
        self.evaluate_internal_units(position)
    }
}

impl MctsEvaluator for UpstreamNnue {}

impl SearchEvaluator for UpstreamNnue {
    /// Used for reporting that fixed weights and board features produce
    /// stable clock-free scores; incremental scratch changes the
    /// computation, not its value.
    fn evaluation_cache_policy(&self) -> crate::evaluator::EvaluationCachePolicy {
        crate::evaluator::EvaluationCachePolicy::PersistentPosition
    }
}

impl Evaluator for UpstreamNnueEvaluator {
    /// Used for evaluating with the full-rebuild oracle outside
    /// alpha-beta's lifecycle hooks.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The complete side-to-move score in model-native units.
    fn evaluate(&mut self, position: &Position) -> i32 {
        self.network.evaluate_internal_units(position)
    }
}

impl MctsEvaluator for UpstreamNnueEvaluator {}

impl SearchEvaluator for UpstreamNnueEvaluator {
    /// Used for reporting that fixed weights and board features produce
    /// stable clock-free scores; incremental scratch changes the
    /// computation, not its value.
    fn evaluation_cache_policy(&self) -> crate::evaluator::EvaluationCachePolicy {
        crate::evaluator::EvaluationCachePolicy::PersistentPosition
    }

    /// Used for opening independent worker-local `HalfKA` slots at the
    /// current root.
    ///
    /// Roots below `MIN_INCREMENTAL_PIECES` pieces skip incremental state
    /// and fall back to sparse full rebuilds.
    ///
    /// # Arguments
    ///
    /// * `root` - position searched from
    /// * `max_plies` - number of slots; every later ply must be strictly smaller
    ///
    /// # Returns
    ///
    /// Success after either opening incremental state or selecting the
    /// low-material full-rebuild path.
    ///
    /// # Errors
    ///
    /// Returns [`SearchStateError::ResourceExhausted`] for a `max_plies` of
    /// zero or `usize::MAX`, whatever the root's material, or when the
    /// complete incremental state cannot be admitted. After an error, the
    /// workspace stays closed and evaluation rebuilds from the board.
    fn begin_search(&mut self, root: &Position, max_plies: usize) -> Result<(), SearchStateError> {
        self.search_open = false;
        validate_search_plies(max_plies)?;
        if root.occupancy().count_ones() < MIN_INCREMENTAL_PIECES {
            return Ok(());
        }
        if let Some(state) = self.search.first_mut() {
            state.reset_root(&self.network, root, max_plies)?;
        } else {
            self.search
                .try_reserve_exact(1)
                .map_err(|_| SearchStateError::ResourceExhausted)?;
            let state = UpstreamNnueSearchState::try_new(&self.network, root, max_plies)?;
            self.search.push(state);
        }
        self.search_open = true;
        Ok(())
    }

    /// Used for reporting whether this root selected per-ply `HalfKA`
    /// accumulation.
    ///
    /// # Returns
    ///
    /// `true` when [`SearchEvaluator::begin_search`] opened incremental
    /// state.
    fn uses_incremental_search_state(&self) -> bool {
        self.search_open
    }

    /// Records the move dependency and invalidates both feature families
    /// for this child.
    ///
    /// # Arguments
    ///
    /// * `_child` - resulting position supplied by the shared evaluator interface
    /// * `mv` - move that produced `child`
    /// * `undo` - undo record captured when the move was made
    /// * `ply` - root-relative ply of `child`
    fn move_played(&mut self, _child: &Position, mv: Move, undo: Undo, ply: usize) {
        if let Some(state) = self.search.first_mut().filter(|_| self.search_open) {
            state.move_played(mv, undo, ply);
        }
    }

    /// Used for reusing the parent piece accumulators for a null-move
    /// child.
    ///
    /// # Arguments
    ///
    /// * `ply` - root-relative ply of the null-move child
    fn null_move_played(&mut self, ply: usize) {
        if let Some(state) = self.search.first_mut().filter(|_| self.search_open) {
            state.null_move_played(ply);
        }
    }

    /// Materializes and combines the incremental `HalfKA` and `FullThreats` sums.
    ///
    /// `position` must match the root and move notifications at `ply`. Debug
    /// builds sample position keys and check the prediction against a rebuild.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `ply` - root-relative ply of `position`
    ///
    /// # Returns
    ///
    /// The complete side-to-move score in model-native units.
    fn evaluate_at(&mut self, position: &Position, ply: usize) -> i32 {
        self.search
            .first_mut()
            .filter(|_| self.search_open)
            .map_or_else(
                || self.network.evaluate_internal_units(position),
                |state| {
                    self.network
                        .evaluate_incremental(state, position, ply)
                        .internal_units()
                },
            )
    }
}
