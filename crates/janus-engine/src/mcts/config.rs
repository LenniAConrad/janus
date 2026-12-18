//! Configuration, per-call limits and the error type of the MCTS driver.
//!
//! [`MctsConfig`] holds the PUCT and prior settings validated once at
//! construction, [`MctsLimits`] carries the simulation, time and tree-size
//! budgets of one search, and [`MctsError`] reports a rejected configuration.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::DEFAULT_MCTS_TREE_NODE_LIMIT;
use crate::limits::SearchClock;
use janus_core::Move;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Tunable PUCT and handcrafted-prior settings.
///
/// Values are validated by [`Mcts::with_config`](super::Mcts::with_config):
/// `cpuct` must be finite and positive, `fpu_reduction` finite and
/// non-negative, and every handcrafted prior term non-negative. [`Default`]
/// supplies the current deterministic Janus settings. Prior arithmetic retains
/// the full non-negative `i32` range without wrapping or clipping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MctsConfig {
    /// Used for weighting the PUCT exploration term during child selection.
    ///
    /// Larger values favor low-visit, high-prior children over exploitation
    /// of the current mean value. All finite positive values are accepted;
    /// selection rescales extreme values to avoid arithmetic overflow.
    pub cpuct: f64,
    /// Used for reducing the first-play urgency of an unvisited child.
    ///
    /// The unvisited-child value starts from the parent mean and is lowered
    /// by this amount scaled by the square root of the prior mass already
    /// visited.
    pub fpu_reduction: f64,
    /// Used for adding a policy-logit bonus to a move that gives check.
    ///
    /// Applied only when handcrafted priors are in use, i.e. when the
    /// evaluator supplies no finite policy logits.
    pub check_prior_bonus: i32,
    /// Used for penalizing the policy logit of a capture whose static
    /// exchange value is negative.
    ///
    /// Applied only when handcrafted priors are in use.
    pub losing_capture_prior_penalty: i32,
    /// Used for scaling a positive static exchange value, capped at 900
    /// centipawns, into the handcrafted policy logit.
    ///
    /// Applied only when handcrafted priors are in use.
    pub winning_capture_prior_scale: i32,
}

impl Default for MctsConfig {
    /// Used for returning the current deterministic Janus search settings.
    ///
    /// # Returns
    ///
    /// Configuration with `cpuct` 2.0, `fpu_reduction` 0.05, and the tuned
    /// handcrafted-prior terms.
    fn default() -> Self {
        Self {
            cpuct: 2.0,
            fpu_reduction: 0.05,
            check_prior_bonus: 4_000,
            losing_capture_prior_penalty: 8_000,
            winning_capture_prior_scale: 8,
        }
    }
}

/// Resource limits for one MCTS invocation.
///
/// The search checks `hard_time` between simulations and during recursive leaf
/// quiescence, and admits arena expansions only below `max_tree_nodes`. One
/// evaluator call already in progress is allowed to finish, so evaluators
/// should keep an individual evaluation bounded.
#[derive(Clone, Debug)]
pub struct MctsLimits {
    /// Used for capping the number of completed simulations.
    ///
    /// A tree-proven root result may stop the search before the cap is
    /// consumed. Each invocation completes at most `u32::MAX` simulations so
    /// compact visit counters cannot overflow; larger requests use that cap.
    pub max_simulations: u64,
    /// Used for bounding elapsed wall-clock time; `None` means unlimited.
    ///
    /// Checked between simulations and inside recursive leaf quiescence.
    pub hard_time: Option<Duration>,
    /// Used for capping arena nodes allocated by this invocation, including
    /// the root.
    ///
    /// Counts potential states (the root plus policy edges); visited states
    /// allocate statistics lazily. Every legal child edge of a leaf fits, or
    /// none are appended. Full leaves still contribute value evaluations.
    pub(super) max_tree_nodes: usize,
    /// Used for an optional one-shot deadline activated while the tree
    /// remains live.
    ///
    /// Shared through [`SearchClock`]; clock identity, not clock state,
    /// participates in equality.
    pub(super) live_clock: Option<Arc<SearchClock>>,
    /// Used for an optional canonical root subset; `None` permits every legal
    /// root move.
    ///
    /// Stored sorted by UCI order and de-duplicated by
    /// [`MctsLimits::with_root_moves`].
    pub(super) root_moves: Option<Vec<Move>>,
}

impl PartialEq for MctsLimits {
    /// Used for comparing fixed budgets and the identity of an optional live
    /// clock.
    ///
    /// Two limits holding distinct [`SearchClock`] allocations compare
    /// unequal even when both clocks carry the same state.
    ///
    /// # Arguments
    ///
    /// * `other` - limits compared against `self`
    ///
    /// # Returns
    ///
    /// `true` when budgets, root subsets, and clock identity all match.
    fn eq(&self, other: &Self) -> bool {
        self.max_simulations == other.max_simulations
            && self.hard_time == other.hard_time
            && self.max_tree_nodes == other.max_tree_nodes
            && match (&self.live_clock, &other.live_clock) {
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                (None, None) => true,
                _ => false,
            }
            && self.root_moves == other.root_moves
    }
}

impl Eq for MctsLimits {}

impl MctsLimits {
    /// Used for creating an exact simulation limit with no wall-clock
    /// deadline.
    ///
    /// # Arguments
    ///
    /// * `max_simulations` - maximum number of completed simulations
    ///
    /// # Returns
    ///
    /// Limits with the production tree-node ceiling and no time bound, live
    /// clock, or root-move restriction.
    #[must_use]
    pub const fn simulations(max_simulations: u64) -> Self {
        Self {
            max_simulations,
            hard_time: None,
            max_tree_nodes: DEFAULT_MCTS_TREE_NODE_LIMIT,
            live_clock: None,
            root_moves: None,
        }
    }

    /// Used for lowering or explicitly replacing the arena-node ceiling.
    ///
    /// A value of zero is normalized to one because every result owns a root
    /// node. Library callers may explicitly select a value above
    /// [`DEFAULT_MCTS_TREE_NODE_LIMIT`]; the UCI shell enforces that production
    /// value as its hard maximum.
    ///
    /// # Arguments
    ///
    /// * `max_tree_nodes` - maximum arena nodes including the root
    ///
    /// # Returns
    ///
    /// The limits with a node ceiling of at least one installed.
    #[must_use]
    pub const fn with_tree_node_limit(mut self, max_tree_nodes: usize) -> Self {
        self.max_tree_nodes = if max_tree_nodes == 0 {
            1
        } else {
            max_tree_nodes
        };
        self
    }

    /// Used for adding a hard elapsed-time limit.
    ///
    /// # Arguments
    ///
    /// * `hard_time` - maximum elapsed wall-clock time for the invocation
    ///
    /// # Returns
    ///
    /// The limits with the hard deadline installed.
    #[must_use]
    pub const fn with_time(mut self, hard_time: Duration) -> Self {
        self.hard_time = Some(hard_time);
        self
    }

    /// Used for adding a shared one-shot clock for a later live deadline
    /// transition.
    ///
    /// A fixed hard limit, when also present, remains independently binding.
    ///
    /// # Arguments
    ///
    /// * `clock` - shared clock that may later activate a hard deadline
    ///
    /// # Returns
    ///
    /// The limits with the live clock installed.
    #[must_use]
    pub fn with_live_clock(mut self, clock: Arc<SearchClock>) -> Self {
        self.live_clock = Some(clock);
        self
    }

    /// Used for restricting the root to a canonical, de-duplicated move
    /// subset.
    ///
    /// The search intersects this subset with the root's complete legal moves.
    /// An explicit empty or wholly non-legal subset fails closed with no move;
    /// it never falls back to an unrestricted search. Evaluators still receive
    /// the complete legal root policy request before the permitted prior mass
    /// is conditioned.
    ///
    /// # Arguments
    ///
    /// * `root_moves` - requested root moves; sorted and de-duplicated here
    ///
    /// # Returns
    ///
    /// The limits with the canonical root subset installed.
    #[must_use]
    pub fn with_root_moves(mut self, mut root_moves: Vec<Move>) -> Self {
        root_moves.sort_by_key(|mv| mv.uci_order_key());
        root_moves.dedup();
        self.root_moves = Some(root_moves);
        self
    }

    /// Used for computing remaining room under the earliest active hard
    /// deadline.
    ///
    /// # Arguments
    ///
    /// * `started` - instant the invocation began, anchoring the fixed limit
    ///
    /// # Returns
    ///
    /// The smaller remaining duration of the fixed and live deadlines, or
    /// `None` when neither is active.
    pub(super) fn hard_remaining(&self, started: Instant) -> Option<Duration> {
        let fixed = self
            .hard_time
            .map(|hard| hard.saturating_sub(started.elapsed()));
        let live = self
            .live_clock
            .as_ref()
            .and_then(|clock| clock.hard_remaining());
        match (fixed, live) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (Some(remaining), None) | (None, Some(remaining)) => Some(remaining),
            (None, None) => None,
        }
    }
}

/// Invalid MCTS configuration.
///
/// Produced by [`Mcts::with_config`](super::Mcts::with_config) when a numeric
/// setting fails validation. Diagnostics borrow fixed text and retain no
/// configuration data or heap allocation, including when cloned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MctsError(&'static str);

impl MctsError {
    /// Used for retrieving the configuration diagnostic.
    ///
    /// # Returns
    ///
    /// The human-readable validation message.
    #[must_use]
    pub fn message(&self) -> &str {
        self.0
    }
}

impl fmt::Display for MctsError {
    /// Used for writing the configuration diagnostic to the formatter.
    ///
    /// # Arguments
    ///
    /// * `formatter` - output sink receiving the diagnostic text
    ///
    /// # Returns
    ///
    /// The result of writing the message to `formatter`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for MctsError {}

/// Used for validating all tunable parameters before they enter the selection
/// formulas.
///
/// # Arguments
///
/// * `config` - candidate configuration
///
/// # Errors
///
/// Returns [`MctsError`] when `cpuct` is non-finite or non-positive, when
/// `fpu_reduction` is non-finite or negative, or when any handcrafted prior
/// term is negative.
pub(super) fn validate_config(config: MctsConfig) -> Result<(), MctsError> {
    if !config.cpuct.is_finite() || config.cpuct <= 0.0 {
        return Err(MctsError("cpuct must be finite and positive"));
    }
    if !config.fpu_reduction.is_finite() || config.fpu_reduction < 0.0 {
        return Err(MctsError("fpu_reduction must be finite and non-negative"));
    }
    if config.check_prior_bonus < 0
        || config.losing_capture_prior_penalty < 0
        || config.winning_capture_prior_scale < 0
    {
        return Err(MctsError(
            "handcrafted prior bonuses and scales must be non-negative",
        ));
    }
    Ok(())
}
