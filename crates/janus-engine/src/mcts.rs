//! Deterministic single-thread PUCT Monte Carlo tree search.
//!
//! The implementation deliberately favors a small, auditable search: one
//! arena, one evaluator, and limits checked before arena growth, between
//! simulations, and inside recursive leaf quiescence.
//! Exact simulation budgets remain deterministic; optional wall-clock limits
//! make the same search usable through timed UCI commands. Neural evaluators
//! can replace handcrafted move priors through the shared
//! [`MctsEvaluator`](crate::evaluator::MctsEvaluator) contract.

use crate::alpha_beta::static_exchange_eval;
use crate::evaluator::{MctsEvaluator, PolicyValue};
use janus_core::{Move, Position};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::{Duration, Instant};

mod config;
mod priors;
mod proof;
mod result;
mod tree;

pub use config::{MctsConfig, MctsError, MctsLimits};
pub use result::{GameOutcome, MctsResult, RootMove};

use config::validate_config;
use priors::{
    conditioned_root_policy, match_policy_logits, order_quiescence_moves,
    softmax_with_missing_floor, tactical_prior, POLICY_LOGIT_SCALE,
};
use proof::{has_mate_in_one, propagate_proof, ProofState};
use result::{build_result, root_terminal, zero_simulation_result};
use tree::{
    backup, commit_tree_expansion, edge_limit, finite_value, mark_terminal, reserve_tree_expansion,
    select_child, Tree,
};

/// Used for capping the number of tactical plies evaluated below an expanded
/// leaf.
///
/// Quiescence returns a static evaluation once this recursion depth is
/// reached.
const QUIESCENCE_MAX_PLY: u8 = 4;
/// Used for capping the non-evasion tactical candidates searched at one
/// quiescence node.
///
/// Check evasions are exempt: when the side to move is in check, every legal
/// evasion is searched.
const QUIESCENCE_MAX_MOVES: usize = 12;

/// Maximum number of potential states (the root plus stored edges) in a UCI MCTS tree.
///
/// The root counts as one node. UCI may lower this limit for constrained
/// environments, but never raises it above this default. A complete child
/// batch that would cross the ceiling is refused before the arena changes.
pub const DEFAULT_MCTS_TREE_NODE_LIMIT: usize = 1_048_576;

/// Reusable board and path storage for one sequence of MCTS simulations.
///
/// `keys` begins with the immutable pre-root history plus the root key, while
/// `path` begins with the arena root. A completed simulation may append to both
/// vectors but must never modify those prefixes; [`Self::reset`] restores them
/// without reallocating or recopying the game history.
struct SimulationScratch {
    /// Used for the mutable position rebuilt to the search root before every
    /// simulation.
    ///
    /// Selection pushes moves onto it; quiescence makes and unmakes moves on
    /// it in place.
    position: Position,
    /// Used for repetition keys covering the immutable game prefix and the
    /// current search path.
    ///
    /// The first `history_len + 1` entries (prefix plus root key) are never
    /// modified by a simulation.
    keys: Vec<u64>,
    /// Used for arena node indices from the root through the selected leaf.
    ///
    /// Index `0` always refers to the arena root node.
    path: Vec<usize>,
    /// Used for counting repetition keys preceding the root position.
    ///
    /// Splits true game history from search-path keys in repetition checks.
    history_len: usize,
}

impl SimulationScratch {
    /// Used for taking ownership of the complete immutable root-key prefix for reuse
    /// across simulations without copying it.
    ///
    /// # Arguments
    ///
    /// * `root` - search root cloned into the mutable position
    /// * `root_keys` - owned pre-root history keys followed by the root key
    ///
    /// # Returns
    ///
    /// Scratch whose path contains only the arena root index.
    ///
    /// # Panics
    ///
    /// Panics when `root_keys` is empty, because the prefix must contain the
    /// root key.
    fn new(root: &Position, root_keys: Vec<u64>) -> Self {
        #[allow(clippy::expect_used)] // Invariant: MCTS root-key prefix contains the root.
        let history_len = root_keys
            .len()
            .checked_sub(1)
            .expect("MCTS root-key prefix contains the root");
        Self {
            position: root.clone(),
            keys: root_keys,
            path: vec![0],
            history_len,
        }
    }

    /// Used for restoring root state while retaining the largest allocated
    /// capacities.
    ///
    /// Truncates the key and path buffers back to their immutable prefixes
    /// without reallocating or recopying the game history.
    ///
    /// # Arguments
    ///
    /// * `root` - search root cloned into the mutable position
    fn reset(&mut self, root: &Position) {
        self.position.clone_from(root);
        let root_key_count = self.history_len + 1;
        debug_assert!(self.keys.len() >= root_key_count);
        self.keys.truncate(root_key_count);
        debug_assert!(!self.path.is_empty());
        self.path.truncate(1);
        debug_assert_eq!(self.path[0], 0);
    }
}

/// Immutable root and cancellation context shared by every simulation.
///
/// Bundles the borrowed inputs of one invocation so the simulation loop can
/// pass them as a unit.
struct SimulationControl<'a> {
    /// Used for the search root restored before each simulation.
    ///
    /// Never mutated; simulations clone from it into scratch storage.
    root: &'a Position,
    /// Used for the canonical legal moves admitted only at the root.
    ///
    /// Deeper nodes always expand their complete legal move set.
    permitted_root_moves: &'a [Move],
    /// Used for the external cancellation token.
    ///
    /// Checked between simulations and inside recursive leaf quiescence.
    stop: &'a AtomicBool,
    /// Used for the start instant anchoring fixed elapsed limits.
    ///
    /// Shared by every deadline check throughout one invocation.
    started: Instant,
    /// Used for the complete per-invocation resource and live-clock limits.
    ///
    /// Consulted together with `started` for wall-clock exhaustion checks.
    limits: &'a MctsLimits,
}

impl SimulationControl<'_> {
    /// Supplies the current hard budget, including a late ponder hit or stop.
    fn remaining(&self) -> Option<Duration> {
        if self.stop.load(AtomicOrdering::Relaxed) {
            Some(Duration::ZERO)
        } else {
            self.limits.hard_remaining(self.started)
        }
    }
}

/// Completion state of one attempted MCTS simulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SimulationStatus {
    /// Used when selection, optional expansion, evaluation, and backup all
    /// completed.
    Completed,
    /// A leaf evaluation was backed up without allocating more children.
    CompletedWithoutExpansion,
    /// Used when the next complete child batch exceeded the node ceiling or
    /// its fallible reservation was refused.
    TreeCapacityExhausted,
    /// The evaluator did not return a prediction, so the path has no sample to back up.
    NoPrediction,
}

/// Bounded recent costs for deadline admission; a cold evaluation ages out
/// after eight later simulations while recent slow evaluations retain margin.
#[derive(Default)]
struct SimulationCosts {
    /// Last eight completed simulation durations; unused entries are zero.
    samples: [Duration; 8],
    /// Ring slot overwritten by the next completed simulation.
    next: usize,
}

impl SimulationCosts {
    /// Record one completed attempt without retaining an all-time maximum.
    fn record(&mut self, cost: Duration) {
        self.samples[self.next] = cost;
        self.next = (self.next + 1) % self.samples.len();
    }

    /// Slowest recent duration, or zero before the first attempt.
    fn recent_maximum(&self) -> Duration {
        self.samples.iter().copied().max().unwrap_or(Duration::ZERO)
    }
}

/// Reusable deterministic MCTS instance owning one evaluator.
///
/// One instance can run any number of sequential searches; every invocation
/// builds a fresh arena while the evaluator persists across calls.
pub struct Mcts<E: MctsEvaluator> {
    /// Used for the position evaluator and optional policy provider owned by
    /// this searcher.
    ///
    /// Borrowed through [`Mcts::evaluator`].
    evaluator: E,
    /// Used for the validated exploration and handcrafted-prior parameters.
    ///
    /// Set at construction and never modified afterwards.
    config: MctsConfig,
}

impl<E: MctsEvaluator> Mcts<E> {
    /// Used for creating a search with the current Janus PUCT settings.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - position evaluator owned by the new searcher
    ///
    /// # Returns
    ///
    /// A searcher configured with [`MctsConfig::default`].
    #[must_use]
    pub fn new(evaluator: E) -> Self {
        Self {
            evaluator,
            config: MctsConfig::default(),
        }
    }

    /// Used for creating a search after validating all numeric settings.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - position evaluator owned by the new searcher
    /// * `config` - candidate configuration validated before use
    ///
    /// # Returns
    ///
    /// A searcher using `config` when validation succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`MctsError`] when a setting is non-finite, out of range, or a
    /// handcrafted-prior bonus is negative.
    pub fn with_config(evaluator: E, config: MctsConfig) -> Result<Self, MctsError> {
        validate_config(config)?;
        Ok(Self { evaluator, config })
    }

    /// Used for retrieving the active search configuration.
    ///
    /// # Returns
    ///
    /// A copy of the validated configuration.
    #[must_use]
    pub const fn config(&self) -> MctsConfig {
        self.config
    }

    /// Used for borrowing the owned evaluator.
    ///
    /// # Returns
    ///
    /// A shared reference to the evaluator.
    #[must_use]
    pub const fn evaluator(&self) -> &E {
        &self.evaluator
    }

    /// Used for running at most `node_budget` simulations for a non-terminal
    /// root.
    ///
    /// Search stops early when the explored tree proves the root result.
    ///
    /// # Arguments
    ///
    /// * `root` - position searched from
    /// * `node_budget` - maximum number of completed simulations
    ///
    /// # Returns
    ///
    /// Complete root statistics for the bounded invocation.
    #[must_use]
    pub fn search(&mut self, root: &Position, node_budget: u64) -> MctsResult {
        self.search_with_limits(root, MctsLimits::simulations(node_budget))
    }

    /// Used for searching with both a simulation cap and an optional
    /// elapsed-time limit.
    ///
    /// Search stops early when either limit is reached or the explored tree
    /// proves the root result.
    ///
    /// # Arguments
    ///
    /// * `root` - position searched from
    /// * `limits` - per-invocation simulation, time, and root-move limits
    ///
    /// # Returns
    ///
    /// Complete root statistics for the bounded invocation.
    #[must_use]
    pub fn search_with_limits(&mut self, root: &Position, limits: MctsLimits) -> MctsResult {
        self.search_with_history_limits(root, &[], limits)
    }

    /// Used for searching with repetition keys for positions occurring before
    /// `root`.
    ///
    /// `previous_keys` must be a dense oldest-to-newest sequence containing
    /// exactly one [`Position::key`] for every played ply immediately preceding
    /// `root`; it must not include the root key itself. Sparse repetition
    /// candidates are invalid because search uses sequence indices for
    /// side-to-move parity and reversible-cycle boundaries. The search appends
    /// the root once, requires two pre-root matches for a rule threefold, and
    /// treats the first recurrence wholly inside the search path as a cycle draw
    /// estimate.
    ///
    /// # Arguments
    ///
    /// * `root` - position searched from
    /// * `previous_keys` - dense oldest-to-newest pre-root repetition keys
    /// * `node_budget` - maximum number of completed simulations
    ///
    /// # Returns
    ///
    /// Complete root statistics for the bounded invocation.
    #[must_use]
    pub fn search_with_history(
        &mut self,
        root: &Position,
        previous_keys: &[u64],
        node_budget: u64,
    ) -> MctsResult {
        self.search_with_history_limits(root, previous_keys, MctsLimits::simulations(node_budget))
    }

    /// Used for searching with repetition history and bounded simulation/time
    /// resources.
    ///
    /// `previous_keys` must be a dense oldest-to-newest sequence containing
    /// exactly one [`Position::key`] for every played ply immediately preceding
    /// `root`; it must not include the root key itself. Sparse repetition
    /// candidates are invalid because search uses sequence indices for
    /// side-to-move parity and reversible-cycle boundaries. The search appends
    /// the root once, requires two pre-root matches for a rule threefold, and
    /// treats the first recurrence wholly inside the search path as a cycle draw
    /// estimate. Terminal root outcomes take precedence over exhausted limits.
    ///
    /// # Arguments
    ///
    /// * `root` - position searched from
    /// * `previous_keys` - dense oldest-to-newest pre-root repetition keys
    /// * `limits` - per-invocation simulation, time, and root-move limits
    ///
    /// # Returns
    ///
    /// Complete root statistics for the bounded invocation.
    #[must_use]
    pub fn search_with_history_limits(
        &mut self,
        root: &Position,
        previous_keys: &[u64],
        limits: MctsLimits,
    ) -> MctsResult {
        let stop = AtomicBool::new(false);
        self.search_with_history_limits_and_stop(root, previous_keys, limits, &stop)
    }

    /// Used for searching with repetition history, bounded resources, and an
    /// external stop token checked between simulations and inside leaf
    /// quiescence.
    ///
    /// `previous_keys` must be a dense oldest-to-newest sequence containing
    /// exactly one [`Position::key`] for every played ply immediately preceding
    /// `root`; it must not include the root key itself. Sparse repetition
    /// candidates are invalid because search uses sequence indices for
    /// side-to-move parity and reversible-cycle boundaries. Terminal root
    /// outcomes take precedence over an already-set stop token. An interrupted
    /// leaf backs up its latest bounded estimate, ensuring the returned tree
    /// remains internally consistent; one evaluator call in progress may still
    /// finish.
    ///
    /// # Arguments
    ///
    /// * `root` - position searched from
    /// * `previous_keys` - dense oldest-to-newest pre-root repetition keys
    /// * `limits` - per-invocation simulation, time, and root-move limits
    /// * `stop` - external cancellation token
    ///
    /// # Returns
    ///
    /// Complete root statistics for the bounded invocation.
    #[must_use]
    // Resource-limit entry points consistently take ownership of one invocation's
    // configuration, including the shared live-clock handle.
    #[allow(clippy::needless_pass_by_value)]
    pub fn search_with_history_limits_and_stop(
        &mut self,
        root: &Position,
        previous_keys: &[u64],
        limits: MctsLimits,
        stop: &AtomicBool,
    ) -> MctsResult {
        self.search_with_history_limits_and_stop_observer::<_, false>(
            root,
            previous_keys,
            &limits,
            stop,
            Duration::MAX,
            |_| {},
        )
    }

    /// Used for searching with external stopping while periodically reporting
    /// complete tree snapshots to `observer`.
    ///
    /// `previous_keys` must be a dense oldest-to-newest sequence containing
    /// exactly one [`Position::key`] for every played ply immediately preceding
    /// `root`; it must not include the root key itself. Sparse repetition
    /// candidates are invalid because search uses sequence indices for
    /// side-to-move parity and reversible-cycle boundaries.
    ///
    /// The callback runs only between simulations and therefore always sees a
    /// consistent [`MctsResult`]. `progress_interval` is a minimum wall-clock
    /// interval; a long-running simulation can delay a report. Terminal roots
    /// and searches stopped before their first simulation return normally
    /// without a progress callback. The final return value remains authoritative
    /// and may be newer than the last reported snapshot.
    ///
    /// # Arguments
    ///
    /// * `root` - position searched from
    /// * `previous_keys` - dense oldest-to-newest pre-root repetition keys
    /// * `limits` - per-invocation simulation, time, and root-move limits
    /// * `stop` - external cancellation token
    /// * `progress_interval` - minimum wall-clock time between reports
    /// * `observer` - callback receiving consistent tree snapshots
    ///
    /// # Returns
    ///
    /// Complete root statistics for the bounded invocation.
    #[must_use]
    // Keep the same owned per-invocation contract as the other limit entry points.
    #[allow(clippy::needless_pass_by_value)]
    pub fn search_with_progress<F>(
        &mut self,
        root: &Position,
        previous_keys: &[u64],
        limits: MctsLimits,
        stop: &AtomicBool,
        progress_interval: Duration,
        observer: F,
    ) -> MctsResult
    where
        F: FnMut(&MctsResult),
    {
        self.search_with_history_limits_and_stop_observer::<_, true>(
            root,
            previous_keys,
            &limits,
            stop,
            progress_interval,
            observer,
        )
    }

    /// Used for implementing stopped searches with a compile-time removable
    /// progress path.
    ///
    /// `REPORT_PROGRESS` selects at compile time whether the observer and
    /// interval are consulted. Terminal roots, empty permitted root sets, and
    /// pre-exhausted limits return deterministic fallbacks without running a
    /// simulation or allocating repetition-history storage.
    ///
    /// # Arguments
    ///
    /// * `root` - position searched from
    /// * `previous_keys` - dense oldest-to-newest pre-root repetition keys
    /// * `limits` - per-invocation simulation, time, and root-move limits
    /// * `stop` - external cancellation token
    /// * `progress_interval` - minimum wall-clock time between reports
    /// * `observer` - callback receiving consistent tree snapshots
    ///
    /// # Returns
    ///
    /// Complete root statistics for the bounded invocation.
    fn search_with_history_limits_and_stop_observer<F, const REPORT_PROGRESS: bool>(
        &mut self,
        root: &Position,
        previous_keys: &[u64],
        limits: &MctsLimits,
        stop: &AtomicBool,
        progress_interval: Duration,
        mut observer: F,
    ) -> MctsResult
    where
        F: FnMut(&MctsResult),
    {
        let started = Instant::now();
        self.evaluator.begin_mcts_search();
        let mut last_progress = started;
        let tree_edge_limit = edge_limit(limits.max_tree_nodes);
        let complete_root_legal = sorted_legal_moves(root);
        if let Some((outcome, value)) = root_terminal(root, &complete_root_legal) {
            return MctsResult {
                best_move: None,
                principal_variation: Vec::new(),
                simulations: 0,
                tree_nodes: 1,
                tree_edges: 0,
                tree_edge_limit,
                tree_capacity_exhausted: false,
                root_visits: 0,
                value,
                outcome: Some(outcome),
                root_moves: Vec::new(),
            };
        }
        let root_legal = permitted_root_moves(complete_root_legal, limits.root_moves.as_deref());
        if root_legal.is_empty() {
            return zero_simulation_result(root_legal, tree_edge_limit, false);
        }

        if limits.max_simulations == 0
            || stop.load(AtomicOrdering::Relaxed)
            || time_exhausted(started, limits)
        {
            return zero_simulation_result(root_legal, tree_edge_limit, false);
        }

        // Positions before the last irreversible move cannot participate in
        // a repetition at this root. Copy only the reversible suffix, and only
        // after admission, so zero-work fallbacks need no history storage.
        let history_start = previous_keys
            .len()
            .saturating_sub(usize::from(root.halfmove_clock()));
        let mut root_keys = previous_keys[history_start..].to_vec();
        root_keys.push(root.key());
        let mut tree = Tree::new();
        let mut scratch = SimulationScratch::new(root, root_keys);
        let mut simulations = 0_u64;
        let mut tree_capacity_exhausted = false;
        let mut simulation_costs = SimulationCosts::default();
        let simulation_control = SimulationControl {
            root,
            permitted_root_moves: &root_legal,
            stop,
            started,
            limits,
        };
        while simulations < limits.max_simulations.min(u64::from(u32::MAX))
            && tree[0].proof == ProofState::Unknown
            && !stop.load(AtomicOrdering::Relaxed)
            && !time_exhausted(started, limits)
            && next_simulation_fits(
                || limits.hard_remaining(started),
                simulations,
                simulation_costs.recent_maximum(),
            )
        {
            let simulation_started = Instant::now();
            let status = self.simulate(&simulation_control, &mut tree, &mut scratch);
            simulation_costs.record(simulation_started.elapsed());
            match status {
                SimulationStatus::Completed | SimulationStatus::CompletedWithoutExpansion => {
                    tree_capacity_exhausted |=
                        status == SimulationStatus::CompletedWithoutExpansion;
                    simulations += 1;
                    if REPORT_PROGRESS && last_progress.elapsed() >= progress_interval {
                        observer(&build_result(
                            &tree,
                            simulations,
                            tree_edge_limit,
                            tree_capacity_exhausted,
                        ));
                        last_progress = Instant::now();
                    }
                }
                SimulationStatus::TreeCapacityExhausted => {
                    tree_capacity_exhausted = true;
                    break;
                }
                SimulationStatus::NoPrediction => break,
            }
        }
        if simulations == 0 {
            return zero_simulation_result(root_legal, tree_edge_limit, tree_capacity_exhausted);
        }
        build_result(&tree, simulations, tree_edge_limit, tree_capacity_exhausted)
    }

    /// Used for performing selection, expansion/evaluation, backup, and proof
    /// propagation.
    ///
    /// The position is rebuilt from the root while repetition and arena-path
    /// buffers retain their allocations between simulations.
    ///
    /// # Arguments
    ///
    /// * `control` - immutable root and cancellation context
    /// * `tree` - arena extended in place with newly expanded children
    /// * `scratch` - reusable board, key, and path storage
    ///
    /// # Panics
    ///
    /// Panics if arena invariants are violated: an empty simulation path, a
    /// non-root path node without an incoming move, or a generated child move
    /// that fails to apply.
    // Keep cancellation, allocation, and the single backup site visible together.
    #[allow(clippy::too_many_lines)]
    fn simulate(
        &mut self,
        control: &SimulationControl<'_>,
        tree: &mut Tree,
        scratch: &mut SimulationScratch,
    ) -> SimulationStatus {
        scratch.reset(control.root);
        self.evaluator.begin_mcts_path(control.root);
        let history_len = scratch.history_len;
        let position = &mut scratch.position;
        let keys = &mut scratch.keys;
        let path = &mut scratch.path;
        let mut expanded = true;

        let leaf_value = loop {
            #[allow(clippy::expect_used)] // Invariant: Simulation path contains root.
            let node_index = *path.last().expect("simulation path contains root");
            if tree[node_index].proof != ProofState::Unknown {
                break tree[node_index].proof.value();
            }
            // The root (arena index 0) is never adjudicated a rule draw; see
            // `root_terminal`. Every node below it keeps the full rules.
            let at_root = node_index == 0;
            if !at_root && is_repetition_draw(keys, history_len, position.halfmove_clock()) {
                break 0.0;
            }

            if !tree[node_index].expanded {
                let legal = sorted_legal_moves(position);
                if legal.is_empty() {
                    let proof = if position.in_check(position.side_to_move()) {
                        ProofState::Loss
                    } else {
                        ProofState::Draw
                    };
                    mark_terminal(&mut tree[node_index], proof);
                    break proof.value();
                }
                if !at_root && is_static_draw(position) {
                    mark_terminal(&mut tree[node_index], ProofState::Draw);
                    break 0.0;
                }

                let child_count = if node_index == 0 {
                    control.permitted_root_moves.len()
                } else {
                    legal.len()
                };
                let children =
                    reserve_tree_expansion(tree, child_count, control.limits.max_tree_nodes);
                // Without root edges there is no evaluated legal choice to report.
                if children.is_none() && at_root {
                    return SimulationStatus::TreeCapacityExhausted;
                }

                let Some(prediction) = self
                    .evaluator
                    .evaluate_mcts_leaf(position, &legal, &|| control.remaining())
                else {
                    return SimulationStatus::NoPrediction;
                };
                if children.is_some() {
                    self.expand_reserved_leaf(
                        tree,
                        node_index,
                        position,
                        &legal,
                        &prediction,
                        control.permitted_root_moves,
                    );
                } else {
                    expanded = false;
                }
                if tree[node_index].proof != ProofState::Unknown {
                    break tree[node_index].proof.value();
                }
                break self.quiescence_value(
                    position,
                    keys,
                    history_len,
                    if node_index == 0 {
                        control.permitted_root_moves
                    } else {
                        &legal
                    },
                    Some(&prediction),
                    0,
                    -1.0,
                    1.0,
                    control.stop,
                    control.started,
                    control.limits,
                );
            }

            let edge_index = select_child(tree, node_index, self.config);
            let mv = tree.child(edge_index).incoming_move;
            #[allow(clippy::expect_used)] // Invariant: MCTS child was generated as legal.
            position
                .make_move(mv)
                .expect("MCTS child was generated as legal");
            self.evaluator.mcts_path_position(position);
            keys.push(position.key());
            let Some(child_index) = tree.visit_child(edge_index, control.limits.max_tree_nodes)
            else {
                // The board is now at an unstored child. Its value needs one
                // negation before backing up the path ending at its parent.
                expanded = false;
                let Some(value) = self.unstored_leaf_value(position, keys, history_len, control)
                else {
                    return SimulationStatus::NoPrediction;
                };
                break -value;
            };
            path.push(child_index);
        };

        backup(tree, path, leaf_value);
        propagate_proof(tree, path);
        if expanded {
            SimulationStatus::Completed
        } else {
            SimulationStatus::CompletedWithoutExpansion
        }
    }

    /// Commit a policy after its complete edge range has been reserved.
    /// A restricted root conditions the complete evaluator policy before
    /// publication; deeper nodes always retain every legal move.
    fn expand_reserved_leaf(
        &mut self,
        tree: &mut Tree,
        node_index: usize,
        position: &mut Position,
        legal: &[Move],
        prediction: &PolicyValue,
        permitted_root_moves: &[Move],
    ) {
        let priors = self.normalized_priors(position, legal, prediction);
        if node_index == 0 && permitted_root_moves.len() < legal.len() {
            let policy = conditioned_root_policy(legal, &priors, permitted_root_moves);
            commit_tree_expansion(tree, node_index, position, policy.into_iter(), ());
        } else {
            commit_tree_expansion(
                tree,
                node_index,
                position,
                legal.iter().copied().zip(priors),
                (),
            );
        }
    }

    /// Evaluate an already-applied child whose statistics could not be
    /// allocated. The caller negates this child-relative value before backing
    /// up the path that still ends at its parent; board and keys stay at the child.
    fn unstored_leaf_value(
        &mut self,
        position: &mut Position,
        keys: &mut Vec<u64>,
        history_len: usize,
        control: &SimulationControl<'_>,
    ) -> Option<f64> {
        let legal = sorted_legal_moves(position);
        if let Some((_, value)) = root_terminal(position, &legal) {
            return Some(value);
        }
        if is_search_draw(position, keys, history_len) {
            return Some(0.0);
        }
        let prediction = self
            .evaluator
            .evaluate_mcts_leaf(position, &legal, &|| control.remaining())?;
        Some(self.quiescence_value(
            position,
            keys,
            history_len,
            &legal,
            Some(&prediction),
            0,
            -1.0,
            1.0,
            control.stop,
            control.started,
            control.limits,
        ))
    }

    /// Used for the tactical moves quiescence searches at a node that is not in
    /// check: every legal capture and promotion, or, at a root restricted by
    /// `searchmoves`, only those inside `legal`, so a forbidden root move never
    /// raises the root value.
    ///
    /// # Arguments
    ///
    /// * `position` - the node's position, not in check
    /// * `legal` - the node's searchable moves; at a restricted root, the permitted ones
    /// * `restricted` - whether this node is a root restricted by `searchmoves`
    ///
    /// # Returns
    ///
    /// The tactical moves to search, in generation order.
    fn permitted_tactical_moves(
        position: &Position,
        legal: &[Move],
        restricted: bool,
    ) -> Vec<Move> {
        let mut tactical = position.legal_tactical_moves();
        if restricted {
            tactical.retain(|mv| legal.contains(mv));
        }
        tactical
    }

    /// Used for resolving forcing leaf tactics with a bounded negamax
    /// quiescence search.
    ///
    /// Checks search every legal evasion. Other nodes search tactical moves in
    /// deterministic order, discard losing non-promotion captures, and cap
    /// branching at `QUIESCENCE_MAX_MOVES`; recursion stops at
    /// `QUIESCENCE_MAX_PLY`. The search root itself, recognised by `keys`
    /// holding nothing past the game history and the root key, is never
    /// adjudicated a rule draw; see `root_terminal`. A root restricted by
    /// `limits` searches only tactical moves inside `legal`, so a forbidden
    /// root move never raises the root value; deeper nodes stay unrestricted.
    ///
    /// # Arguments
    ///
    /// * `position` - node position, mutated and restored around each move
    /// * `keys` - repetition keys extended and popped around each move
    /// * `history_len` - number of keys preceding the search root
    /// * `legal` - legal moves searched at `position`; the permitted subset
    ///   at a restricted root, the complete legal set elsewhere
    /// * `initial` - optional already-computed prediction for this node
    /// * `qply` - current quiescence depth below the expanded leaf
    /// * `alpha` - lower search bound for the side to move
    /// * `beta` - upper search bound for the side to move
    /// * `stop` - external cancellation token
    /// * `started` - invocation start instant for deadline checks
    /// * `limits` - per-invocation resource limits and optional root filter
    ///
    /// # Returns
    ///
    /// A bounded value in `[-1, 1]` from the side to move at `position`.
    ///
    /// # Panics
    ///
    /// Panics if a generated legal move fails to apply.
    // Invariant: a generated legal move applies.
    #[allow(clippy::expect_used)]
    // quiescence_value recurses on itself with the negated child call, and every argument
    // is search state threaded through that recursion unchanged or updated in place.
    #[allow(clippy::too_many_arguments)]
    fn quiescence_value(
        &mut self,
        position: &mut Position,
        keys: &mut Vec<u64>,
        history_len: usize,
        legal: &[Move],
        initial: Option<&PolicyValue>,
        qply: u8,
        mut alpha: f64,
        beta: f64,
        stop: &AtomicBool,
        started: Instant,
        limits: &MctsLimits,
    ) -> f64 {
        if legal.is_empty() {
            return if position.in_check(position.side_to_move()) {
                -1.0
            } else {
                0.0
            };
        }
        let at_root = keys.len() == history_len + 1;
        if !at_root && is_search_draw(position, keys, history_len) {
            return 0.0;
        }
        if has_mate_in_one(position, legal) {
            return 1.0;
        }
        if let Some(prediction) = initial {
            if !self.evaluator.allows_mcts_quiescence() {
                return finite_value(prediction.value);
            }
        }
        if search_interrupted(stop, started, limits) {
            return initial.map_or(0.0, |prediction| finite_value(prediction.value));
        }

        let in_check = position.in_check(position.side_to_move());
        if qply >= QUIESCENCE_MAX_PLY {
            return initial.map_or_else(
                || finite_value(self.evaluator.evaluate_policy_value(position, legal).value),
                |prediction| finite_value(prediction.value),
            );
        }
        let stand_pat = if in_check {
            -1.0
        } else if let Some(prediction) = initial {
            finite_value(prediction.value)
        } else {
            finite_value(self.evaluator.evaluate_policy_value(position, legal).value)
        };
        if search_interrupted(stop, started, limits) {
            return stand_pat;
        }
        if !in_check {
            if stand_pat >= beta {
                return stand_pat;
            }
            alpha = alpha.max(stand_pat);
        }

        let mut moves = if in_check {
            legal.to_vec()
        } else {
            Self::permitted_tactical_moves(position, legal, at_root && limits.root_moves.is_some())
        };
        if moves.is_empty() {
            return stand_pat;
        }
        order_quiescence_moves(position, &mut moves);
        if !in_check && moves.len() > QUIESCENCE_MAX_MOVES {
            moves.truncate(QUIESCENCE_MAX_MOVES);
        }

        let mut best = stand_pat;
        for mv in moves {
            if search_interrupted(stop, started, limits) {
                break;
            }
            if !in_check
                && mv.promotion().is_none()
                && position.is_capture(mv)
                && static_exchange_eval::<false>(position, mv) < 0
            {
                continue;
            }
            let undo = position
                .make_move(mv)
                .expect("quiescence move was generated as legal");
            keys.push(position.key());
            let child_legal = sorted_legal_moves(position);
            let value = -self.quiescence_value(
                position,
                keys,
                history_len,
                &child_legal,
                None,
                qply + 1,
                -beta,
                -alpha,
                stop,
                started,
                limits,
            );
            keys.pop();
            position.unmake_move(mv, undo);
            if value > best {
                best = value;
            }
            if value > alpha {
                alpha = value;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    }

    /// Used for producing normalized priors in the complete legal-move order.
    ///
    /// Any matched finite policy logits take precedence. An absent policy skips
    /// matching and its temporary buffer; absent or unusable policies combine
    /// evaluator ordering and handcrafted tactical terms at `POLICY_LOGIT_SCALE`.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose legal moves receive priors
    /// * `legal` - complete legal moves in stable order
    /// * `prediction` - evaluator output that may carry policy logits
    ///
    /// # Returns
    ///
    /// Normalized prior probabilities aligned with `legal`.
    fn normalized_priors(
        &mut self,
        position: &Position,
        legal: &[Move],
        prediction: &PolicyValue,
    ) -> Vec<f64> {
        if !prediction.policy_logits.is_empty() {
            let supplied = match_policy_logits(legal, &prediction.policy_logits);
            if supplied.iter().any(Option::is_some) {
                return softmax_with_missing_floor(&supplied);
            }
        }

        let mut working = position.clone();
        let mut logits = Vec::with_capacity(legal.len());
        for mv in legal {
            let ordering = self.evaluator.move_ordering_score(position, *mv);
            let tactical = tactical_prior(position, &mut working, *mv, self.config);
            logits.push(Some((f64::from(ordering) + tactical) / POLICY_LOGIT_SCALE));
        }
        softmax_with_missing_floor(&logits)
    }
}

/// Used for generating legal moves in deterministic UCI-text order without sort scratch.
///
/// The key encodes every part of a move, so equal keys imply identical values;
/// an unstable sort preserves the observable order even if duplicates occur.
fn sorted_legal_moves(position: &Position) -> Vec<Move> {
    let mut legal = position.legal_moves();
    legal.sort_unstable_by_key(|mv| mv.uci_order_key());
    legal
}

/// Used for consuming the complete legal root list, retaining requested moves in place.
///
/// An absent filter reuses the whole list. Filtering preserves its stable UCI
/// order and uniqueness; duplicate or illegal requests cannot add moves, and a
/// filter with no legal matches returns an empty list.
fn permitted_root_moves(mut legal: Vec<Move>, requested: Option<&[Move]>) -> Vec<Move> {
    if let Some(requested) = requested {
        legal.retain(|mv| requested.contains(mv));
    }
    legal
}

/// Used for testing whether the earliest active wall-clock deadline has
/// elapsed.
///
/// # Arguments
///
/// * `started` - invocation start instant
/// * `limits` - per-invocation resource limits
///
/// # Returns
///
/// `true` when a hard deadline is active and fully consumed.
fn time_exhausted(started: Instant, limits: &MctsLimits) -> bool {
    limits.hard_remaining(started) == Some(Duration::ZERO)
}

/// Used for predicting whether another complete simulation fits its hard
/// deadline.
///
/// The first simulation is always admitted so a non-terminal search can obtain
/// one real policy/value result. Later simulations reserve the slowest of the
/// last eight simulations plus a one-eighth jitter margin and one millisecond. This avoids
/// repeatedly starting an uninterruptible neural call just before its deadline
/// while remaining a no-op for fixed-work searches.
///
/// # Arguments
///
/// * `remaining` - reads the remaining hard budget when a reservation is needed
/// * `completed` - number of simulations already completed
/// * `recent_maximum` - slowest duration in the bounded recent cost window
///
/// # Returns
///
/// `true` when the reserved cost fits inside the remaining deadline or no
/// deadline is active.
fn next_simulation_fits(
    remaining: impl FnOnce() -> Option<Duration>,
    completed: u64,
    recent_maximum: Duration,
) -> bool {
    if completed == 0 || recent_maximum.is_zero() {
        return true;
    }
    let Some(remaining) = remaining() else {
        return true;
    };
    let reserve = recent_maximum
        .saturating_add(recent_maximum / 8)
        .saturating_add(Duration::from_millis(1));
    reserve < remaining
}

/// Used for testing whether cancellation or an elapsed deadline should stop
/// leaf work.
///
/// # Arguments
///
/// * `stop` - external cancellation token
/// * `started` - invocation start instant
/// * `limits` - per-invocation resource limits
///
/// # Returns
///
/// `true` when the stop token is set or a hard deadline has elapsed.
fn search_interrupted(stop: &AtomicBool, started: Instant, limits: &MctsLimits) -> bool {
    stop.load(AtomicOrdering::Relaxed) || time_exhausted(started, limits)
}

/// Used for converting a bounded move count for probability normalization.
///
/// # Arguments
///
/// * `count` - number of moves to convert
///
/// # Returns
///
/// The count as `f64`, saturating at `u32::MAX` for larger inputs.
fn count_as_f64(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

/// Used for detecting true game-history threefolds and search-local
/// reversible cycles.
///
/// `history_len` splits the keys preceding the root from the root and its
/// descendants. Two matching keys are required before that boundary because
/// the current position is the third rule occurrence. One same-side match at
/// or after the boundary is deliberately scored as a draw to stop a reversible
/// search cycle. The result is path-dependent and must not be stored as an
/// intrinsic terminal proof in the tree.
///
/// # Arguments
///
/// * `keys` - repetition keys ending with the current position key
/// * `history_len` - number of keys preceding the search root
/// * `halfmove_clock` - reversible-ply count bounding the scan distance
///
/// # Returns
///
/// `true` when the current position should be scored as a repetition draw.
fn is_repetition_draw(keys: &[u64], history_len: usize, halfmove_clock: u16) -> bool {
    let Some((&current, preceding)) = keys.split_last() else {
        return false;
    };
    debug_assert!(history_len <= preceding.len());
    let reversible = usize::from(halfmove_clock).min(preceding.len());
    let current_index = preceding.len();
    let mut historical_occurrences = 0_u8;
    // Both sides must move and undo their changes before a position can recur.
    for distance in (4..=reversible).step_by(2) {
        let index = current_index - distance;
        if keys[index] != current {
            continue;
        }
        if index >= history_len {
            return true;
        }
        historical_occurrences += 1;
        if historical_occurrences >= 2 {
            return true;
        }
    }
    false
}

/// Used for detecting a repetition/cycle estimate or a position-intrinsic
/// rule draw.
///
/// # Arguments
///
/// * `position` - current position
/// * `keys` - repetition keys ending with the current position key
/// * `history_len` - number of keys preceding the search root
///
/// # Returns
///
/// `true` when either the repetition or the static draw detection fires.
fn is_search_draw(position: &Position, keys: &[u64], history_len: usize) -> bool {
    is_repetition_draw(keys, history_len, position.halfmove_clock()) || is_static_draw(position)
}

/// Used for detecting the fifty-move rule and supported
/// insufficient-material cases.
///
/// # Arguments
///
/// * `position` - position tested for an intrinsic rule draw
///
/// # Returns
///
/// `true` at a halfmove clock of one hundred or more, or with insufficient
/// material.
fn is_static_draw(position: &Position) -> bool {
    position.halfmove_clock() >= 100 || position.is_insufficient_material()
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
