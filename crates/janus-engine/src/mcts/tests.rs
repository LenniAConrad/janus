//! Deterministic unit tests for search limits, proofs, and priors.
//!
//! Test evaluators simulate slow, policy-forcing, and path-observing behavior
//! without a neural network.

use super::priors::match_unordered_policy_logits;
use super::proof::root_child_proof;
use super::tree::{Child, Edge, Node};
use super::*;
use crate::evaluator::{Evaluator, MaterialEvaluator};
use crate::limits::SearchClock;
use std::sync::Arc;

/// Per-visit statistics must fit in a compact arena record without a child heap.
#[test]
fn audit06_tree_statistics_fit_twenty_four_bytes() {
    assert_eq!(std::mem::size_of::<Node>(), 24);
    assert_eq!(std::mem::size_of::<Edge>(), 12);
}

/// One fractional backup still changes node and child means at 2^24 visits.
#[test]
fn backup_keeps_precision_past_2_pow_24() {
    let visits = 1 << 24;
    let mut tree = Tree::new();
    tree[0].visits = visits + 1;
    tree[0].value_sum = -16_777_216.0;
    tree.fixture_children(
        0,
        &[Child {
            incoming_move: Position::start().legal_moves()[0],
            prior: 1.0,
            visits,
            value_sum: 16_777_216.0,
            proof: ProofState::Unknown,
            proof_plies: u16::MAX,
        }],
    );
    let leaf = tree.child_node(0).unwrap();
    backup(&mut tree, &[0, leaf], 0.25);

    let sum = 16_777_216.25;
    let leaf_mean = sum / f64::from(visits + 1);
    let root_mean = -sum / f64::from(visits + 2);
    assert_eq!(tree[leaf].visits, visits + 1);
    assert_eq!(tree[0].visits, visits + 2);
    assert_eq!(tree[leaf].q().to_bits(), leaf_mean.to_bits());
    assert_eq!(tree.child(0).q().to_bits(), leaf_mean.to_bits());
    assert_eq!(tree[0].q().to_bits(), root_mean.to_bits());
}

/// Expansion stores only edges; a visit allocates one record and a refused
/// visit leaves the edge's proof, prior and move available without mutation.
#[test]
fn audit06_child_records_are_lazy_and_visits_fail_atomically() {
    let mut position = Position::start();
    let legal = sorted_legal_moves(&position);
    let mut tree = Tree::new();
    reserve_tree_expansion(&mut tree, legal.len(), 21).unwrap();
    commit_tree_expansion(
        &mut tree,
        0,
        &mut position,
        legal.iter().copied().map(|mv| (mv, 0.05)),
        (),
    );
    assert_eq!(tree.len(), 1);
    let before = tree.child(0);
    assert_eq!(tree.visit_child(0, 1), None);
    assert_eq!(tree.len(), 1);
    assert_eq!(tree.child(0).incoming_move, before.incoming_move);
    assert_eq!(tree.child(0).prior.to_bits(), before.prior.to_bits());
    assert_eq!(tree.child(0).proof, before.proof);
    assert_eq!(tree.child_node(0), None);
    let first = tree.visit_child(0, 21).unwrap();
    assert_eq!(tree.len(), 2);
    assert_eq!(tree.visit_child(0, 21), Some(first));
    assert_eq!(tree.len(), 2);
    assert_eq!(
        Mcts::new(MaterialEvaluator).search(&position, 1).tree_nodes,
        1
    );
    assert_eq!(
        Mcts::new(MaterialEvaluator).search(&position, 2).tree_nodes,
        2
    );
}

/// A full arena must keep backing up leaf evaluations to its fixed-work limit.
#[test]
fn audit06_full_tree_keeps_simulating() {
    let position = Position::start();
    let limit = position.legal_moves().len() + 1;
    let result = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(32).with_tree_node_limit(limit),
    );
    assert_eq!(result.simulations, 32, "{result:?}");
    assert_eq!(result.root_visits, 32);
    assert_eq!(result.tree_nodes, limit);
    assert!(result.tree_capacity_exhausted);
    assert_eq!(
        result.root_moves.iter().map(|mv| mv.visits).sum::<u64>(),
        31
    );
    assert!(position.legal_moves().contains(&result.best_move.unwrap()));
}

/// A visited winning continuation must outrank an immediately known stalemate.
#[test]
fn audit05_winning_queen_avoids_stalemate() {
    let position = Position::from_fen("k7/8/8/8/1Q6/8/8/7K w - - 0 1").unwrap();
    let result = Mcts::new(crate::Classical).search(&position, 5_000);
    let selected = result.best_move.unwrap();
    let mut after = position;
    after.make_move(selected).unwrap();
    assert!(
        !after.legal_moves().is_empty() || after.in_check(after.side_to_move()),
        "{result:?}"
    );
    assert!(result.root_moves[0].value > 0.0, "{result:?}");
    assert_eq!(result.principal_variation.first(), Some(&selected));
}

/// Capturing the queen resets the clock and keeps the winning rook ending.
#[test]
fn audit05_queen_capture_avoids_fifty_move_draw() {
    let position = Position::from_fen("6k1/8/8/8/8/8/q7/R3K3 w - - 99 100").unwrap();
    let capture = position.parse_uci_move("a1a2").unwrap();
    let result = Mcts::new(crate::Classical).search(&position, 2_000);
    assert_eq!(result.best_move, Some(capture), "{result:?}");
    assert!(result.root_moves[0].value > 0.0, "{result:?}");
    assert_eq!(result.principal_variation.first(), Some(&capture));
}

/// Exact draws compare with the sign of the unknown value at every PV ply,
/// regardless of which child has more visits or which sibling appears first.
#[test]
fn audit05_draw_competes_with_unknown_value_in_results_and_pv() {
    let moves = Position::start().legal_moves();
    for value in [-0.75, 0.0, 0.75] {
        for (draw_visits, unknown_visits) in [(0, 100), (100, 1)] {
            let children = [
                Child {
                    incoming_move: moves[0],
                    prior: 0.9,
                    visits: draw_visits,
                    value_sum: 0.0,
                    proof: ProofState::Draw,
                    proof_plies: 0,
                },
                Child {
                    incoming_move: moves[1],
                    prior: 0.1,
                    visits: unknown_visits,
                    value_sum: -value * f64::from(unknown_visits),
                    proof: ProofState::Unknown,
                    proof_plies: u16::MAX,
                },
            ];
            let mut tree = Tree::new();
            tree.fixture_children(0, &children);
            let expected = if value < 0.0 { moves[0] } else { moves[1] };
            for _ in 0..2 {
                let result = result::build_result(&tree, 0, edge_limit(usize::MAX), false);
                assert_eq!(
                    result.best_move,
                    Some(expected),
                    "value {value}: {result:?}"
                );
                assert_eq!(result.principal_variation.first(), Some(&expected));
                tree.reverse_fixture_children(0);
            }
            // Put the same choice below a forced root move to check deeper PVs.
            let mut tree = Tree::new();
            tree.fixture_children(
                0,
                &[Child {
                    incoming_move: moves[2],
                    prior: 1.0,
                    visits: 1,
                    value_sum: 0.0,
                    proof: ProofState::Unknown,
                    proof_plies: u16::MAX,
                }],
            );
            let forced = tree.child_node(0).unwrap();
            tree.fixture_children(forced, &children);
            assert_eq!(result::principal_variation(&tree), vec![moves[2], expected]);
        }
    }
}

/// Check the complete root ranking and its first PV move in both storage orders.
fn assert_result_order(children: &[Child], expected: &[Move]) {
    let mut tree = Tree::new();
    tree.fixture_children(0, children);
    for _ in 0..2 {
        let result = result::build_result(&tree, 0, edge_limit(usize::MAX), false);
        let ranked_moves: Vec<_> = result.root_moves.iter().map(|entry| entry.mv).collect();
        assert_eq!(ranked_moves, expected, "{result:?}");
        assert_eq!(result.best_move.as_ref(), expected.first(), "{result:?}");
        assert_eq!(result.principal_variation.first(), expected.first());
        tree.reverse_fixture_children(0);
    }
}

/// Search evidence outranks an unexplored move even when all estimates are negative.
#[test]
fn losing_root_never_prefers_unvisited_child() {
    let moves = Position::start().legal_moves();
    let unvisited = Child {
        incoming_move: moves[0],
        prior: 0.75,
        visits: 0,
        value_sum: 0.0,
        proof: ProofState::Unknown,
        proof_plies: u16::MAX,
    };
    let most_visited = Child {
        incoming_move: moves[1],
        prior: 0.10,
        visits: 10,
        value_sum: 5.0,
        ..unvisited
    };
    let less_visited = Child {
        incoming_move: moves[2],
        prior: 0.15,
        visits: 5,
        value_sum: 2.5,
        ..unvisited
    };
    let siblings = [unvisited, most_visited, less_visited];
    assert_result_order(&siblings, &[moves[1], moves[2], moves[0]]);

    let mut tree = Tree::new();
    let only_root_move = Child {
        incoming_move: moves[3],
        prior: 1.0,
        visits: 1,
        ..unvisited
    };
    tree.fixture_children(0, &[only_root_move]);
    let child_node = tree.child_node(0).unwrap();
    tree.fixture_children(child_node, &siblings);
    assert_eq!(result::principal_variation(&tree), vec![moves[3], moves[1]]);
}

/// Without a proven draw, one positive estimate loses to a larger visit count.
#[test]
fn visits_beat_sign_between_visited_children() {
    let moves = Position::start().legal_moves();
    let positive = Child {
        incoming_move: moves[0],
        prior: 0.5,
        visits: 1,
        value_sum: -0.01,
        proof: ProofState::Unknown,
        proof_plies: u16::MAX,
    };
    let most_visited = Child {
        incoming_move: moves[1],
        visits: 1_000,
        value_sum: 1.0,
        ..positive
    };
    assert_result_order(&[positive, most_visited], &[moves[1], moves[0]]);
}

/// A proven draw ranks above an unexplored move, which can still avoid a forced loss.
#[test]
fn proven_draw_and_forced_loss_bracket_unvisited_child() {
    let moves = Position::start().legal_moves();
    let unvisited = Child {
        incoming_move: moves[0],
        prior: 0.75,
        visits: 0,
        value_sum: 0.0,
        proof: ProofState::Unknown,
        proof_plies: u16::MAX,
    };
    let draw = Child {
        incoming_move: moves[1],
        prior: 0.10,
        proof: ProofState::Draw,
        proof_plies: 0,
        ..unvisited
    };
    let forced_loss = Child {
        incoming_move: moves[2],
        prior: 0.15,
        visits: 100,
        proof: ProofState::Win,
        proof_plies: 1,
        ..unvisited
    };
    assert_result_order(
        &[unvisited, draw, forced_loss],
        &[moves[1], moves[0], moves[2]],
    );
    assert_result_order(&[unvisited, forced_loss], &[moves[0], moves[2]]);
}

/// Mixing proofs and visit counts must retain a total deterministic order;
/// a special draw-versus-unknown comparison alone can create sort cycles.
#[test]
fn audit05_result_order_is_transitive_across_draws_and_unknowns() {
    let moves = Position::start().legal_moves();
    let mut tree = Vec::new();
    for proof in [
        ProofState::Loss,
        ProofState::Draw,
        ProofState::Unknown,
        ProofState::Win,
    ] {
        for value in [-0.75, 0.0, 0.75] {
            for visits in [0, 1, 100] {
                let plies = if proof == ProofState::Unknown {
                    u16::MAX
                } else {
                    1
                };
                tree.push(Child {
                    incoming_move: moves[tree.len() % moves.len()],
                    prior: 0.5,
                    visits,
                    value_sum: -value * f64::from(visits),
                    proof,
                    proof_plies: plies,
                });
            }
        }
    }
    for has_proven_draw in [false, true] {
        let compare = |left: usize, right: usize| {
            result::compare_children(&tree[left], &tree[right], has_proven_draw)
        };
        for a in 0..tree.len() {
            for b in 0..tree.len() {
                let ab = compare(a, b);
                assert_eq!(ab, compare(b, a).reverse());
                for c in 0..tree.len() {
                    if ab.is_le() && compare(b, c).is_le() {
                        assert!(compare(a, c).is_le(), "{a}, {b}, {c}, {has_proven_draw}");
                    }
                }
            }
        }
    }
}

/// Used for verifying that admitted exploration weights distinguish children even when
/// the unscaled numerator or complete exploration term exceeds `f64::MAX`.
#[test]
fn child_selection_retains_ordering_at_maximum_cpuct() {
    let position = Position::start();
    let moves = position.legal_moves();
    for (parent_visits, visits, priors, fpu_reduction) in [
        (7, [5, 1, 0], [0.5, 0.5, 0.0], 0.05),
        (101, [0, 0, 100], [0.25, 0.75, 0.0], 0.05),
        (7, [5, 0, 1], [0.5, 0.5, 0.0], f64::MAX),
    ] {
        let config = MctsConfig {
            cpuct: f64::MAX,
            fpu_reduction,
            ..MctsConfig::default()
        };
        validate_config(config).unwrap();
        let mut tree = Tree::new();
        tree[0].visits = parent_visits;
        let children: Vec<_> = (0..3)
            .map(|index| Child {
                incoming_move: moves[index],
                prior: priors[index],
                visits: visits[index],
                value_sum: 0.0,
                proof: ProofState::Unknown,
                proof_plies: u16::MAX,
            })
            .collect();
        tree.fixture_children(0, &children);
        assert_eq!(
            tree.child(select_child(&tree, 0, config)).incoming_move,
            moves[1]
        );
        tree.reverse_fixture_children(0);
        assert_eq!(
            tree.child(select_child(&tree, 0, config)).incoming_move,
            moves[1]
        );
    }
}

/// Evaluator stub that assigns one overwhelming policy logit.
///
/// Every prediction carries a single logit of `8.0` for the preferred
/// move and neutral values otherwise.
#[derive(Clone, Copy)]
struct PreferredMove {
    /// Used for the move receiving the dominant policy logit.
    ///
    /// Must be legal in the positions the test searches.
    preferred: Move,
}

impl Evaluator for PreferredMove {
    /// Used for returning a neutral static evaluation.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored
    ///
    /// # Returns
    ///
    /// Always zero centipawns.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        0
    }
}

impl MctsEvaluator for PreferredMove {
    /// Used for supplying the single preferred-move logit.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored
    /// * `_legal_moves` - ignored
    ///
    /// # Returns
    ///
    /// A neutral prediction with one logit of `8.0` for the preferred
    /// move.
    fn evaluate_policy_value(
        &mut self,
        _position: &Position,
        _legal_moves: &[Move],
    ) -> PolicyValue {
        PolicyValue::with_logits(0.0, 0.0, vec![(self.preferred, 8.0)])
    }
}

/// Evaluator stub that sleeps five milliseconds per evaluation.
///
/// Guarantees measurable simulation cost for timing tests.
struct SlowEvaluator;

impl Evaluator for SlowEvaluator {
    /// Used for returning zero after a five-millisecond delay.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored
    ///
    /// # Returns
    ///
    /// Always zero centipawns.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        std::thread::sleep(Duration::from_millis(5));
        0
    }
}

impl MctsEvaluator for SlowEvaluator {}

/// Evaluator stub that activates a live deadline on its first call.
///
/// Lets deadline tests assert exactly how many evaluations were admitted
/// without relying on scheduler timing.
struct DeadlineActivatingEvaluator {
    /// Used for counting completed static evaluations.
    ///
    /// Incremented once per `evaluate` call.
    calls: usize,
    /// Used for publishing an already-expired deadline during evaluation.
    clock: Arc<SearchClock>,
}

impl Evaluator for DeadlineActivatingEvaluator {
    /// Used for counting the call and expiring the shared live clock.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored
    ///
    /// # Returns
    ///
    /// Always zero centipawns after activating a zero-duration deadline.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        self.calls += 1;
        let _ = self.clock.activate(None, Duration::ZERO);
        0
    }
}

impl MctsEvaluator for DeadlineActivatingEvaluator {}

/// Slow direct-leaf evaluator that exposes prediction admission to a test.
///
/// Disables quiescence so each simulation performs exactly one bounded
/// static evaluation, signalling when it begins and then holding the
/// prediction open until the test releases it.
struct SignallingSlowEvaluator {
    /// Used for the notification sent immediately before the bounded
    /// prediction begins.
    ///
    /// The receiving test synchronizes deadline activation on it.
    entered: std::sync::mpsc::Sender<()>,
    /// Used for holding the prediction open until the test has activated
    /// its deadline, so the admission under test never depends on how
    /// quickly the test thread is scheduled.
    ///
    /// A five-second bound keeps a broken test from hanging.
    release: std::sync::mpsc::Receiver<()>,
}

impl Evaluator for SignallingSlowEvaluator {
    /// Used for signalling admission and then evaluating slowly.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored
    ///
    /// # Returns
    ///
    /// Always zero centipawns, once the test releases the prediction or
    /// five seconds have passed.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        let _ = self.entered.send(());
        let _ = self.release.recv_timeout(Duration::from_secs(5));
        0
    }
}

impl MctsEvaluator for SignallingSlowEvaluator {
    /// Used for disabling leaf quiescence below expanded nodes.
    ///
    /// # Returns
    ///
    /// Always `false`.
    fn allows_mcts_quiescence(&self) -> bool {
        false
    }
}

/// Expensive policy/value stand-in that requests direct leaf backup.
///
/// Counts predictions so tests can assert exactly how many complete leaf
/// evaluations the search admitted.
struct DirectLeafEvaluator {
    /// Used for counting complete predictions requested by the search.
    ///
    /// Incremented once per `evaluate` call.
    calls: usize,
}

impl Evaluator for DirectLeafEvaluator {
    /// Used for counting the prediction and returning a neutral value.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored
    ///
    /// # Returns
    ///
    /// Always zero centipawns.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        self.calls += 1;
        0
    }
}

impl MctsEvaluator for DirectLeafEvaluator {
    /// Used for disabling leaf quiescence below expanded nodes.
    ///
    /// # Returns
    ///
    /// Always `false`.
    fn allows_mcts_quiescence(&self) -> bool {
        false
    }
}

/// Supplies one overwhelming policy move at each position in a reversible
/// line.
///
/// Positions are matched by key, forcing MCTS to walk the stored line and
/// letting the test count how many evaluations occur before a cycle draw.
struct ForcedLineEvaluator {
    /// Used for the position keys and moves forming the selected line.
    ///
    /// Each entry maps one position key to its forced continuation.
    line: Vec<(u64, Move)>,
    /// Used for counting complete leaf predictions requested by MCTS.
    ///
    /// Incremented once per `evaluate_policy_value` call.
    calls: usize,
}

impl Evaluator for ForcedLineEvaluator {
    /// Used for rejecting static evaluation in this test.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored
    ///
    /// # Returns
    ///
    /// Never returns normally.
    ///
    /// # Panics
    ///
    /// Always panics; the forced-line evaluator expects policy/value
    /// evaluation only.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        panic!("forced-line test evaluator expects policy/value evaluation")
    }
}

impl MctsEvaluator for ForcedLineEvaluator {
    /// Used for supplying one overwhelming logit along the forced line.
    ///
    /// # Arguments
    ///
    /// * `position` - position matched by key against the stored line
    /// * `legal_moves` - complete legal moves; must contain the line move
    ///
    /// # Returns
    ///
    /// A neutral prediction with a logit of `20.0` for the line move, or
    /// no logits off the line.
    ///
    /// # Panics
    ///
    /// Panics when the stored line move is not legal at the matched
    /// position.
    fn evaluate_policy_value(&mut self, position: &Position, legal_moves: &[Move]) -> PolicyValue {
        self.calls += 1;
        let logits = self
            .line
            .iter()
            .find(|(key, _)| *key == position.key())
            .map(|(_, mv)| {
                assert!(legal_moves.contains(mv), "forced line move remains legal");
                vec![(*mv, 20.0)]
            })
            .unwrap_or_default();
        PolicyValue::with_logits(0.0, 0.0, logits)
    }

    /// Used for disabling leaf quiescence below expanded nodes.
    ///
    /// # Returns
    ///
    /// Always `false`.
    fn allows_mcts_quiescence(&self) -> bool {
        false
    }
}

/// Records the temporal positions exposed to a history-aware evaluator.
///
/// Lets tests assert that MCTS reports the complete root-to-leaf path and
/// the full legal move width at every expansion.
struct PathObserver {
    /// Used for the positions on the current root-to-leaf path.
    ///
    /// Reset at each simulation root and extended per selected move.
    active: Vec<Position>,
    /// Used for the complete paths observed at expansion calls.
    ///
    /// One snapshot of the active path per policy/value request.
    observed: Vec<Vec<Position>>,
    /// Used for the complete legal policy widths supplied at each
    /// expanded position.
    ///
    /// One entry per policy/value request.
    legal_counts: Vec<usize>,
}

impl Evaluator for PathObserver {
    /// Used for returning a neutral static evaluation.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored
    ///
    /// # Returns
    ///
    /// Always zero centipawns.
    fn evaluate(&mut self, _position: &Position) -> i32 {
        0
    }
}

impl MctsEvaluator for PathObserver {
    /// Used for restarting the active path at a new simulation root.
    ///
    /// # Arguments
    ///
    /// * `root` - search root beginning the new path
    fn begin_mcts_path(&mut self, root: &Position) {
        self.active.clear();
        self.active.push(root.clone());
    }

    /// Used for appending the next path position after a selected move.
    ///
    /// # Arguments
    ///
    /// * `position` - position reached by the latest selection step
    fn mcts_path_position(&mut self, position: &Position) {
        self.active.push(position.clone());
    }

    /// Used for disabling leaf quiescence below expanded nodes.
    ///
    /// # Returns
    ///
    /// Always `false`.
    fn allows_mcts_quiescence(&self) -> bool {
        false
    }

    /// Used for recording the complete path and legal width at expansion.
    ///
    /// # Arguments
    ///
    /// * `_position` - ignored; the active path already ends here
    /// * `legal_moves` - complete legal moves whose count is recorded
    ///
    /// # Returns
    ///
    /// A neutral prediction with no policy logits.
    fn evaluate_policy_value(&mut self, _position: &Position, legal_moves: &[Move]) -> PolicyValue {
        self.observed.push(self.active.clone());
        self.legal_counts.push(legal_moves.len());
        PolicyValue::with_logits(0.0, 0.0, Vec::new())
    }
}

/// Used for verifying the default `cpuct` remains the screened value of
/// 2.0.
///
/// Guards the tuned default against accidental drift.
#[test]
fn default_cpuct_retains_the_rust_screen_winner() {
    assert!((MctsConfig::default().cpuct - 2.0).abs() < f64::EPSILON);
}

/// Used for verifying a root-only arena fails closed before evaluation.
///
/// The complete root expansion cannot fit, so search returns the stable
/// legal fallback without visits or partial children and reports capacity
/// exhaustion.
#[test]
fn root_only_tree_limit_returns_a_legal_zero_work_fallback() {
    let position = Position::start();
    let result = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(u64::MAX).with_tree_node_limit(1),
    );

    assert_eq!(result.simulations, 0);
    assert_eq!(result.root_visits, 0);
    assert_eq!(result.tree_nodes, 1);
    assert_eq!((result.tree_edges, result.tree_edge_limit), (0, 0));
    assert!(result.tree_capacity_exhausted);
    assert_eq!(result.best_move, position.parse_uci_move("a2a3").ok());
}

/// Used for verifying an exactly fitting expansion commits atomically.
///
/// The start-position root and all twenty children fit exactly. The first
/// simulation expands the root, while later leaf batches are refused without
/// growing beyond the ceiling or ending the requested work.
#[test]
fn exact_root_tree_limit_keeps_simulating_without_expansion() {
    let position = Position::start();
    let limit = position.legal_moves().len() + 1;
    let result = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(64).with_tree_node_limit(limit),
    );

    assert_eq!(result.simulations, 64);
    assert_eq!(result.root_visits, 64);
    assert_eq!(result.tree_nodes, limit);
    assert_eq!((result.tree_edges, result.tree_edge_limit), (20, 20));
    assert!(result.tree_capacity_exhausted);
    assert!(result.best_move.is_some());
}

/// Used for verifying arena-size arithmetic fails before allocation.
///
/// An impossible child count must leave both tree length and root state
/// unchanged rather than wrapping the required capacity.
#[test]
fn tree_expansion_reservation_rejects_size_overflow_without_mutation() {
    let mut tree = Tree::new();
    assert!(reserve_tree_expansion(&mut tree, usize::MAX, usize::MAX).is_none());
    assert_eq!(tree.len(), 1);
    assert!(!tree[0].expanded);
    assert!(tree[0].children().is_empty());
}

/// Used for verifying the linear subsequence matcher agrees with the
/// complete-scan fallback.
///
/// Covers NaN logits, duplicate moves, an illegal extra move, and
/// reversed policy and legal orders.
#[test]
fn policy_subsequence_and_fallback_match_complete_scan_semantics() {
    let position = Position::start();
    let legal = sorted_legal_moves(&position);
    let illegal: Move = "a1a8".parse().unwrap();
    assert!(!legal.contains(&illegal));

    let subsequence = vec![
        (legal[0], -3.0),
        (legal[2], f32::NAN),
        (*legal.last().unwrap(), -7.0),
    ];
    assert_eq!(
        match_policy_logits(&legal, &subsequence),
        match_unordered_policy_logits(&legal, &subsequence)
    );

    let mut policy = vec![
        (legal[0], -3.0),
        (legal[0], 4.0),
        (legal[1], f32::NAN),
        (legal[2], -0.0),
        (legal[2], 0.0),
        (illegal, 99.0),
        (*legal.last().unwrap(), -7.0),
    ];
    policy.sort_by_key(|(mv, _)| mv.uci_order_key());

    let expected = match_unordered_policy_logits(&legal, &policy);
    assert_eq!(match_policy_logits(&legal, &policy), expected);

    policy.reverse();
    assert_eq!(match_policy_logits(&legal, &policy), expected);

    let mut reversed_legal = legal;
    reversed_legal.reverse();
    let reversed_expected = match_unordered_policy_logits(&reversed_legal, &policy);
    assert_eq!(
        match_policy_logits(&reversed_legal, &policy),
        reversed_expected
    );
}

/// Used for verifying admission control reserves room for the slowest
/// observed simulation.
///
/// A 90 ms observed cost is rejected under a 100 ms budget while 60 ms
/// fits, and unlimited searches always admit another simulation.
#[test]
fn measured_simulation_cost_reserves_neural_deadline_room() {
    let remaining = || Some(Duration::from_millis(100));
    assert!(next_simulation_fits(
        remaining,
        1,
        Duration::from_millis(60)
    ));
    assert!(!next_simulation_fits(
        remaining,
        1,
        Duration::from_millis(90)
    ));
    assert!(next_simulation_fits(|| None, 1, Duration::from_secs(1)));

    // 60 ms plus one eighth and 1 ms leaves no spare room at 68.5 ms.
    let reserve = Duration::from_micros(68_500);
    let cost = Duration::from_millis(60);
    assert!(!next_simulation_fits(|| Some(reserve), 1, cost));
    assert!(next_simulation_fits(
        || Some(reserve + Duration::from_nanos(1)),
        1,
        cost
    ));
}

/// Used for verifying an exact simulation budget is fully consumed and
/// the chosen move is legal.
///
/// Root visits must equal the requested simulation count.
#[test]
fn exact_budget_is_consumed_and_move_is_legal() {
    let position = Position::start();
    let mut search = Mcts::new(MaterialEvaluator);
    let result = search.search(&position, 37);
    assert_eq!(result.simulations, 37);
    assert_eq!(result.root_visits, 37);
    assert!(!result.tree_capacity_exhausted);
    assert!(position
        .legal_moves()
        .contains(&result.best_move.expect("start has a move")));
}

/// Used for verifying a direct-leaf evaluator backs up exactly one
/// complete prediction per simulation.
///
/// A single-simulation search must request exactly one evaluation.
#[test]
fn expensive_evaluator_can_back_up_one_complete_leaf_prediction() {
    let position = Position::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1").unwrap();
    let mut search = Mcts::new(DirectLeafEvaluator { calls: 0 });

    let result = search.search(&position, 1);

    assert_eq!(result.simulations, 1);
    assert_eq!(search.evaluator().calls, 1);
}

/// Used for verifying a history-aware evaluator receives each complete
/// root-to-leaf path.
///
/// The first expansion sees only the root; the second sees the root plus
/// one selected position.
#[test]
fn temporal_evaluator_receives_each_complete_mcts_path() {
    let root = Position::start();
    let mut search = Mcts::new(PathObserver {
        active: Vec::new(),
        observed: Vec::new(),
        legal_counts: Vec::new(),
    });

    let result = search.search(&root, 2);

    assert_eq!(result.simulations, 2);
    assert_eq!(search.evaluator().observed.len(), 2);
    assert_eq!(search.evaluator().observed[0], vec![root.clone()]);
    assert_eq!(search.evaluator().observed[1].first(), Some(&root));
    assert_eq!(search.evaluator().observed[1].len(), 2);
}

/// Used for verifying a root filter still requests complete legal
/// policies at the root and below.
///
/// The evaluator must see the full legal width both at the restricted
/// root and at the permitted child.
#[test]
fn root_filter_keeps_complete_predictions_and_full_deeper_move_sets() {
    let root = Position::start();
    let permitted = root.parse_uci_move("e2e4").unwrap();
    let mut search = Mcts::new(PathObserver {
        active: Vec::new(),
        observed: Vec::new(),
        legal_counts: Vec::new(),
    });

    let result = search.search_with_limits(
        &root,
        MctsLimits::simulations(2).with_root_moves(vec![permitted]),
    );

    assert_eq!(result.best_move, Some(permitted));
    assert_eq!(result.root_moves.len(), 1);
    assert_eq!(search.evaluator().legal_counts[0], root.legal_moves().len());
    let mut child = root.clone();
    child.make_move(permitted).unwrap();
    assert_eq!(
        search.evaluator().legal_counts[1],
        child.legal_moves().len()
    );
}

/// Used for verifying the first search-path recurrence scores a cycle
/// draw without another evaluation.
///
/// A forced four-ply knight shuffle must trigger exactly four policy
/// evaluations across five simulations and prove no outcome.
#[test]
fn search_path_first_recurrence_stops_before_another_evaluation() {
    let root = Position::start();
    let mut position = root.clone();
    let mut line = Vec::new();
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] {
        let mv = position.parse_uci_move(uci).unwrap();
        line.push((position.key(), mv));
        position.make_move(mv).unwrap();
    }
    assert_eq!(position.key(), root.key());

    let mut search = Mcts::new(ForcedLineEvaluator { line, calls: 0 });
    let result = search.search(&root, 5);

    assert_eq!(result.simulations, 5);
    assert_eq!(search.evaluator().calls, 4);
    assert_eq!(result.outcome, None);
}

/// Used for verifying the progress observer receives complete, monotonic
/// tree snapshots.
///
/// With a zero interval every simulation reports once, each snapshot
/// stays internally consistent, and the final result matches.
#[test]
fn progress_observer_receives_complete_monotonic_snapshots() {
    let position = Position::start();
    let stop = AtomicBool::new(false);
    let mut simulations = Vec::new();
    let result = Mcts::new(MaterialEvaluator).search_with_progress(
        &position,
        &[],
        MctsLimits::simulations(3),
        &stop,
        Duration::ZERO,
        |snapshot| {
            simulations.push(snapshot.simulations);
            assert_eq!(snapshot.root_visits, snapshot.simulations);
            assert!(position
                .legal_moves()
                .contains(&snapshot.best_move.expect("start has a move")));
        },
    );

    assert_eq!(simulations, vec![1, 2, 3]);
    assert_eq!(result.simulations, 3);
}

/// Used for verifying combined limits stop at the simulation cap when
/// time remains.
///
/// Seven simulations must complete under a generous one-second deadline.
#[test]
fn combined_limits_stop_at_the_simulation_cap() {
    let position = Position::start();
    let limits = MctsLimits::simulations(7).with_time(Duration::from_secs(1));
    let result = Mcts::new(MaterialEvaluator).search_with_limits(&position, limits);
    assert_eq!(result.simulations, 7);
    assert_eq!(result.root_visits, 7);
}

/// Used for verifying combined limits stop early when the deadline
/// expires before the cap.
///
/// A slow evaluator under one millisecond must finish below the cap while
/// still returning a legal move.
#[test]
fn combined_limits_stop_when_time_expires_first() {
    let position = Position::start();
    let limits = MctsLimits::simulations(100).with_time(Duration::from_millis(1));
    let result = Mcts::new(SlowEvaluator).search_with_limits(&position, limits);
    assert!(result.simulations < 100);
    assert!(position
        .legal_moves()
        .contains(&result.best_move.expect("start has a fallback move")));
}

/// Used for verifying an elapsed deadline stops recursive leaf
/// quiescence evaluations.
///
/// The counting evaluator must be called exactly once for the single
/// admitted simulation.
#[test]
fn elapsed_deadline_stops_recursive_leaf_evaluations() {
    let position = Position::from_fen("7k/8/4q3/8/2B5/8/8/4K3 w - - 0 1").unwrap();
    let clock = Arc::new(SearchClock::new());
    let limits = MctsLimits::simulations(100).with_live_clock(Arc::clone(&clock));
    let mut search = Mcts::new(DeadlineActivatingEvaluator { calls: 0, clock });
    let result = search.search_with_limits(&position, limits);
    assert_eq!(result.simulations, 1);
    assert_eq!(search.evaluator().calls, 1);
}

/// Used for verifying the external stop token is honored between
/// complete simulations.
///
/// Setting the token from another thread must end the search below its
/// cap while a best move remains available.
#[test]
fn external_stop_is_checked_between_complete_simulations() {
    let position = Position::start();
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let worker_stop = std::sync::Arc::clone(&stop);
    let handle = std::thread::spawn(move || {
        Mcts::new(SlowEvaluator).search_with_history_limits_and_stop(
            &position,
            &[],
            MctsLimits::simulations(100),
            &worker_stop,
        )
    });
    std::thread::sleep(Duration::from_millis(2));
    stop.store(true, AtomicOrdering::Relaxed);
    let result = handle.join().unwrap();
    assert!(result.simulations < 100);
    assert!(result.best_move.is_some());
}

/// Used for verifying a live deadline lets an admitted prediction finish.
///
/// Activating the clock mid-prediction must still yield one completed
/// simulation, one root visit, and a best move.
#[test]
fn live_deadline_waits_for_an_admitted_prediction_to_finish() {
    let position = Position::start();
    let (entered, admission) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel();
    let clock = Arc::new(SearchClock::new());
    let limits = MctsLimits::simulations(100).with_live_clock(Arc::clone(&clock));
    let handle = std::thread::spawn(move || {
        Mcts::new(SignallingSlowEvaluator {
            entered,
            release: released,
        })
        .search_with_limits(&position, limits)
    });

    admission
        .recv_timeout(Duration::from_secs(5))
        .expect("first prediction began");
    assert!(clock.activate(None, Duration::ZERO));
    // Only now may the admitted prediction finish: on a slow runner a
    // fixed sleep could end first and let a second simulation in.
    release.send(()).unwrap();
    let result = handle.join().unwrap();
    assert_eq!(result.simulations, 1);
    assert_eq!(result.root_visits, 1);
    assert!(result.best_move.is_some());
}

/// Used for verifying an already-set stop token yields the
/// zero-simulation fallback.
///
/// No simulation runs, yet a deterministic legal move is still returned.
#[test]
fn pre_set_external_stop_returns_zero_simulation_fallback() {
    let position = Position::start();
    let stop = AtomicBool::new(true);
    let result = Mcts::new(MaterialEvaluator).search_with_history_limits_and_stop(
        &position,
        &[],
        MctsLimits::simulations(u64::MAX),
        &stop,
    );
    assert_eq!(result.simulations, 0);
    assert!(result.best_move.is_some());
}

/// Used for verifying root filters bound zero-work fallbacks and fail
/// closed when wholly non-legal.
///
/// Duplicate filters collapse to one canonical move for zero-budget and
/// pre-stopped searches; a non-legal filter returns no move, no root
/// moves, and no outcome.
#[test]
fn root_filter_bounds_zero_work_and_fails_closed_when_empty() {
    let position = Position::start();
    let permitted = position.parse_uci_move("e2e4").unwrap();
    let duplicate_filter = vec![permitted, permitted];
    let zero = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(0).with_root_moves(duplicate_filter.clone()),
    );
    assert_eq!(zero.best_move, Some(permitted));
    assert_eq!(
        zero.root_moves
            .iter()
            .map(|entry| entry.mv)
            .collect::<Vec<_>>(),
        vec![permitted]
    );

    let stop = AtomicBool::new(true);
    let stopped = Mcts::new(MaterialEvaluator).search_with_history_limits_and_stop(
        &position,
        &[],
        MctsLimits::simulations(u64::MAX).with_root_moves(duplicate_filter),
        &stop,
    );
    assert_eq!(stopped.best_move, Some(permitted));

    let non_legal: Move = "a1a8".parse().unwrap();
    let empty = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(8).with_root_moves(vec![non_legal]),
    );
    assert_eq!(empty.best_move, None);
    assert!(empty.root_moves.is_empty());
    assert_eq!(empty.simulations, 0);
    assert_eq!(empty.outcome, None);
}

/// Used for verifying an already-expired deadline returns a legal
/// zero-simulation fallback.
///
/// The first legal move in stable UCI order is chosen without any search
/// work.
#[test]
fn expired_time_returns_a_legal_zero_simulation_fallback() {
    let position = Position::start();
    let limits = MctsLimits::simulations(u64::MAX).with_time(Duration::ZERO);
    let result = Mcts::new(MaterialEvaluator).search_with_limits(&position, limits);
    assert_eq!(result.simulations, 0);
    assert_eq!(result.root_visits, 0);
    assert_eq!(result.best_move, position.parse_uci_move("a2a3").ok());
}

/// Used for verifying a terminal root outranks every exhausted limit.
///
/// A checkmated root with zero budget, zero time, and an empty root
/// filter still reports the loss with no best move.
#[test]
fn terminal_root_precedes_exhausted_limits() {
    let checkmate = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let limits = MctsLimits::simulations(0)
        .with_time(Duration::ZERO)
        .with_root_moves(Vec::new());
    let result = Mcts::new(MaterialEvaluator).search_with_limits(&checkmate, limits);
    assert_eq!(result.outcome, Some(GameOutcome::Loss));
    assert_eq!(result.best_move, None);
    assert_eq!(result.simulations, 0);
    assert!((result.value + 1.0).abs() < f64::EPSILON);
}

/// Used for verifying two identical searches produce identical results.
///
/// Equal budgets over the same root must match field for field.
#[test]
fn searches_are_deterministic() {
    let position = Position::start();
    let first = Mcts::new(MaterialEvaluator).search(&position, 48);
    let second = Mcts::new(MaterialEvaluator).search(&position, 48);
    assert_eq!(first, second);
}

/// Used for verifying a supplied policy dominates selection before any
/// child visit.
///
/// The preferred move must win with a prior of `0.95` while the complete
/// prior mass still sums to one.
#[test]
fn supplied_policy_selects_its_move_before_any_child_visit() {
    let position = Position::start();
    let preferred = position.parse_uci_move("e2e4").unwrap();
    let mut search = Mcts::new(PreferredMove { preferred });
    let result = search.search(&position, 1);
    assert_eq!(result.best_move, Some(preferred));
    let prior_sum = result
        .root_moves
        .iter()
        .map(|entry| entry.prior)
        .sum::<f64>();
    assert!((prior_sum - 1.0).abs() < 1.0e-12);
    let preferred_prior = result
        .root_moves
        .iter()
        .find(|entry| entry.mv == preferred)
        .expect("preferred move is legal")
        .prior;
    assert!((preferred_prior - 0.95).abs() < 1.0e-12);
}

/// Used for verifying root filters condition prior mass and reset
/// between invocations.
///
/// Filtered priors renormalize to unit mass with their ordering
/// preserved, and a later single-move filter fully replaces the earlier
/// subset.
#[test]
fn root_filter_conditions_priors_and_is_invocation_local() {
    let position = Position::start();
    let first = position.parse_uci_move("d2d4").unwrap();
    let preferred = position.parse_uci_move("e2e4").unwrap();
    let mut search = Mcts::new(PreferredMove { preferred });
    let filtered = search.search_with_limits(
        &position,
        MctsLimits::simulations(1).with_root_moves(vec![preferred, first, first]),
    );
    assert_eq!(filtered.best_move, Some(preferred));
    assert_eq!(
        filtered
            .root_moves
            .iter()
            .map(|entry| entry.mv)
            .collect::<Vec<_>>(),
        vec![preferred, first]
    );
    assert!(
        (filtered
            .root_moves
            .iter()
            .map(|entry| entry.prior)
            .sum::<f64>()
            - 1.0)
            .abs()
            < 1.0e-12
    );
    assert!(filtered.root_moves[0].prior > filtered.root_moves[1].prior);

    let second = search.search_with_limits(
        &position,
        MctsLimits::simulations(4).with_root_moves(vec![first]),
    );
    assert_eq!(second.best_move, Some(first));
    assert_eq!(second.root_moves.len(), 1);
    assert!((second.root_moves[0].prior - 1.0).abs() < f64::EPSILON);
}

/// Used for verifying a complete root filter reproduces the unrestricted
/// search exactly.
///
/// Reversal and duplication of the full legal set must not change any
/// result field.
#[test]
fn complete_root_filter_is_exactly_unrestricted() {
    let position = Position::start();
    let unrestricted = Mcts::new(MaterialEvaluator).search(&position, 16);
    let mut complete = position.legal_moves();
    complete.reverse();
    complete.push(complete[0]);
    let filtered = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(16).with_root_moves(complete),
    );
    assert_eq!(filtered, unrestricted);
}

/// Used for verifying root quiescence honours a searchmoves filter while
/// deeper quiescence stays unrestricted.
///
/// White can win Black's undefended queen, but a filter permitting only a
/// quiet king move must back up the level stand-pat value on the first
/// simulation instead of the forbidden capture. Permitting the capture
/// restores the unrestricted root value, and the permitted child's own
/// quiescence still finds Black's free capture of the White queen.
#[test]
fn root_quiescence_ignores_captures_outside_searchmoves() {
    let position = Position::from_fen("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1").unwrap();
    let capture = position.parse_uci_move("d1d5").unwrap();
    let quiet = position.parse_uci_move("e1f2").unwrap();
    let unrestricted = Mcts::new(MaterialEvaluator).search(&position, 1);
    let forbidden = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(1).with_root_moves(vec![quiet]),
    );
    let permitted = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(1).with_root_moves(vec![quiet, capture]),
    );
    let deeper = Mcts::new(MaterialEvaluator).search_with_limits(
        &position,
        MctsLimits::simulations(2).with_root_moves(vec![quiet]),
    );

    assert_eq!(unrestricted.simulations, 1);
    assert!(unrestricted.value > 0.9, "{unrestricted:?}");
    assert_eq!(forbidden.simulations, 1);
    assert_eq!(forbidden.best_move, Some(quiet));
    assert!(forbidden.value.abs() < f64::EPSILON, "{forbidden:?}");
    assert_eq!(permitted.simulations, 1);
    assert!(
        (permitted.value - unrestricted.value).abs() < f64::EPSILON,
        "{permitted:?}"
    );
    assert_eq!(deeper.simulations, 2);
    assert_eq!(deeper.root_moves.len(), 1);
    assert_eq!(deeper.root_moves[0].visits, 1);
    assert!(deeper.root_moves[0].value < -0.9, "{deeper:?}");
}

/// Used for verifying the root-child proof pass rejects a policy
/// favorite that permits mate in one.
///
/// The dominant-prior blunder must be proven losing on the first
/// simulation, and probing must leave the position unchanged.
#[test]
fn root_proof_rejects_a_policy_move_that_allows_mate_in_one() {
    let position = Position::from_fen("8/8/8/8/8/1qk5/8/K6R w - - 0 1").unwrap();
    let blunder = position.parse_uci_move("h1h6").unwrap();
    let result = Mcts::new(PreferredMove { preferred: blunder }).search(&position, 1);
    let selected = result.best_move.expect("the nonterminal root has a move");
    let blunder_entry = result
        .root_moves
        .iter()
        .find(|entry| entry.mv == blunder)
        .expect("the policy blunder is a legal root move");

    assert_eq!(result.simulations, 1);
    assert_eq!(result.root_visits, 1);
    assert_ne!(selected, blunder);
    assert!((blunder_entry.prior - 0.95).abs() < 1.0e-12);
    assert!((blunder_entry.value + 1.0).abs() < f64::EPSILON);

    let mut probe = position.clone();
    assert_eq!(root_child_proof(&mut probe, blunder), (ProofState::Win, 1));
    assert_ne!(
        root_child_proof(&mut probe, selected).0,
        ProofState::Win,
        "the selected root move must not permit mate in one"
    );
    assert_eq!(probe, position);
}

/// Used for verifying mate in one is proven on the first simulation.
///
/// The proof must end the search immediately with a one-move principal
/// variation and a root value of one.
#[test]
fn mate_in_one_is_proven_on_the_first_simulation() {
    let position = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1").unwrap();
    let mate = position.parse_uci_move("g6g7").unwrap();
    let result = Mcts::new(MaterialEvaluator).search(&position, 10_000);
    assert_eq!(result.best_move, Some(mate));
    assert_eq!(result.outcome, Some(GameOutcome::Win));
    assert_eq!(result.simulations, 1);
    assert_eq!(result.root_visits, 1);
    assert!((result.value - 1.0).abs() < f64::EPSILON);
    assert_eq!(result.principal_variation, vec![mate]);
}

/// Used for verifying terminal proofs propagate through a forced mate in
/// four.
///
/// The proof must stop the search below its budget and produce a
/// seven-ply principal variation.
#[test]
fn terminal_proofs_propagate_through_a_forced_mate_in_four() {
    let position = Position::from_fen("7k/3rrrpp/8/8/8/8/PP6/1KR5 w - - 0 1").unwrap();
    let mate = position.parse_uci_move("c1c8").unwrap();
    let result = Mcts::new(MaterialEvaluator).search(&position, 50_000);
    assert_eq!(result.best_move, Some(mate));
    assert_eq!(result.outcome, Some(GameOutcome::Win));
    assert!(result.simulations < 50_000);
    assert_eq!(result.principal_variation.len(), 7);
}

/// Used for verifying checkmate takes precedence over the halfmove draw
/// rule.
///
/// A mated side at a halfmove clock of one hundred still loses.
#[test]
fn checkmate_precedes_the_halfmove_draw_rule() {
    let checkmate = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 100 1").unwrap();
    let result = Mcts::new(MaterialEvaluator).search(&checkmate, 8);
    assert_eq!(result.outcome, Some(GameOutcome::Loss));
    assert!((result.value + 1.0).abs() < f64::EPSILON);
}

/// Used for verifying terminal roots consume no simulation budget while
/// a root that is already a threefold is searched.
///
/// Checkmate and stalemate return immediately. A threefold must be
/// claimed, so a root with two prior occurrences is searched exactly as a
/// root without history (JAN-UCI-006): the history repeats only the root,
/// which no descendant reaches without first repeating on the search path.
#[test]
fn terminal_roots_spend_no_budget_while_threefold_roots_search() {
    let checkmate = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let result = Mcts::new(MaterialEvaluator).search(&checkmate, 99);
    assert_eq!(result.outcome, Some(GameOutcome::Loss));
    assert_eq!(result.simulations, 0);
    assert!((result.value + 1.0).abs() < f64::EPSILON);

    let stalemate = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let result = Mcts::new(MaterialEvaluator).search(&stalemate, 99);
    assert_eq!(result.outcome, Some(GameOutcome::Draw));
    assert_eq!(result.simulations, 0);

    let repeated =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 8 5").unwrap();
    let key = repeated.key();
    let other = key ^ u64::MAX;
    let one_prior_occurrence = [key, other, other, other];
    let result =
        Mcts::new(MaterialEvaluator).search_with_history(&repeated, &one_prior_occurrence, 1);
    assert_eq!(result.simulations, 1);
    assert_eq!(result.outcome, None);

    let two_prior_occurrences = [key, other, other, other, key, other, other, other];
    let threefold =
        Mcts::new(MaterialEvaluator).search_with_history(&repeated, &two_prior_occurrences, 99);
    assert_eq!(threefold.simulations, 99);
    assert!(threefold.best_move.is_some());
    assert!(!threefold.principal_variation.is_empty());
    assert_eq!(
        threefold,
        Mcts::new(MaterialEvaluator).search(&repeated, 99)
    );
}

/// Used for proving that irrelevant old game history is not copied into
/// every MCTS invocation while the recent repetition suffix remains
/// authoritative.
///
/// The repeated position is the only permitted root child, since the root
/// itself is never adjudicated (JAN-UCI-006). White is a queen up, so the
/// child scores well for the root unless the suffix makes it a threefold.
#[test]
fn long_history_keeps_only_the_reversible_suffix_for_repetition() {
    let root =
        Position::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 8 5").unwrap();
    let knight_out = root.parse_uci_move("g1f3").unwrap();
    let mut child = root.clone();
    child.make_move(knight_out).unwrap();
    let key = child.key();
    let other = key ^ u64::MAX;
    let limits = || MctsLimits::simulations(99).with_root_moves(vec![knight_out]);
    let mut history = vec![other; 100_000];
    history.extend([other, other, other]);
    let unrepeated =
        Mcts::new(MaterialEvaluator).search_with_history_limits(&root, &history, limits());
    history.extend([key, other, other, other, key, other, other]);
    let repeated =
        Mcts::new(MaterialEvaluator).search_with_history_limits(&root, &history, limits());

    assert_eq!(unrepeated.root_moves.len(), 1);
    assert!(unrepeated.root_moves[0].value > 0.1, "{unrepeated:?}");
    assert_eq!(repeated.root_moves.len(), 1);
    assert!(repeated.root_moves[0].visits > 0, "{repeated:?}");
    assert!(
        repeated.root_moves[0].value.abs() < f64::EPSILON,
        "{repeated:?}"
    );
}

/// Used for verifying repetition detection respects the path boundary,
/// side parity, and the reversible clock.
///
/// A four-ply path cycle draws only within the reversible window, one
/// historical match is insufficient, and two historical matches draw.
#[test]
fn repetition_detection_respects_path_boundary_parity_and_reversible_clock() {
    let root = 11_u64;
    let path_cycle = [root, 22, 33, 44, root];
    assert!(is_repetition_draw(&path_cycle, 0, 4));
    assert!(!is_repetition_draw(&path_cycle, 0, 3));

    assert!(!is_repetition_draw(&path_cycle, 1, 4));
    let wrong_parity = [root, 22, 33, 44, 55, root];
    assert!(!is_repetition_draw(&wrong_parity, 0, 5));

    let two_historical = [root, 22, 33, 44, root, 22, 33, 44, root];
    assert!(is_repetition_draw(&two_historical, 5, 8));
    assert!(!is_repetition_draw(&two_historical, 5, 7));
    assert!(is_repetition_draw(&two_historical, 4, 4));
}

/// A matching key two plies back cannot be a legal repetition.
#[test]
fn repetition_detection_ignores_two_ply_key_matches() {
    let current = 11;
    assert!(!is_repetition_draw(&[current, 22, current], 0, 2));
    assert!(!is_repetition_draw(
        &[current, 22, current, 44, current],
        4,
        4,
    ));
}

/// Used for verifying fifty-move and basic insufficient-material draws
/// are detected.
///
/// Covers an expired halfmove clock, bare kings, and same-colored
/// bishops. The root itself is not adjudicated (JAN-UCI-006): every child
/// is a rule draw, which proves the root drawn, and the search still
/// returns a move.
#[test]
fn fifty_move_and_basic_insufficient_material_are_draws() {
    for fen in [
        "4k3/8/8/8/8/8/R7/4K3 w - - 100 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "7k/8/8/8/8/4B3/8/K1B5 w - - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let result = Mcts::new(MaterialEvaluator).search(&position, 8);
        assert_eq!(result.outcome, Some(GameOutcome::Draw), "{fen}");
        assert!(result.simulations > 0, "{fen}");
        let best = result.best_move.expect("a drawn root still has a move");
        assert!(position.legal_moves().contains(&best), "{fen}");
    }
}

/// Used for verifying the handcrafted prior ranks a winning queen
/// capture highest.
///
/// Without supplied logits, the bishop-takes-queen capture must receive
/// the maximum normalized prior.
#[test]
fn handcrafted_prior_prefers_winning_queen_capture() {
    let position = Position::from_fen("7k/8/4q3/8/2B5/8/8/4K3 w - - 0 1").unwrap();
    let capture = position.parse_uci_move("c4e6").unwrap();
    let mut search = Mcts::new(MaterialEvaluator);
    let legal = sorted_legal_moves(&position);
    let prediction = PolicyValue::from_centipawns(0);
    let priors = search.normalized_priors(&position, &legal, &prediction);
    let capture_prior = priors[legal.iter().position(|mv| *mv == capture).unwrap()];
    assert!(priors.iter().all(|prior| capture_prior >= *prior));
}

/// Used for verifying that every nonnegative prior setting accepted at construction
/// yields finite, normalized probabilities and preserves the sign of its tactical preference.
#[test]
fn handcrafted_priors_accept_maximum_config_terms() {
    for (fen, favored, quiet, config, favored_is_larger) in [
        (
            "7k/8/4q3/8/2B5/8/8/4K3 w - - 0 1",
            "c4e6",
            "e1d1",
            MctsConfig {
                winning_capture_prior_scale: i32::MAX,
                ..MctsConfig::default()
            },
            true,
        ),
        (
            "6k1/5q2/8/8/2B5/8/8/4K3 w - - 0 1",
            "c4f7",
            "c4d3",
            MctsConfig {
                check_prior_bonus: i32::MAX,
                ..MctsConfig::default()
            },
            true,
        ),
        (
            "k7/8/3p4/4p3/8/8/8/4Q2K w - - 0 1",
            "e1e5",
            "e1f1",
            MctsConfig {
                losing_capture_prior_penalty: i32::MAX,
                ..MctsConfig::default()
            },
            false,
        ),
    ] {
        let position = Position::from_fen(fen).unwrap();
        let mut search = Mcts::with_config(MaterialEvaluator, config).unwrap();
        let legal = sorted_legal_moves(&position);
        let prediction = PolicyValue::from_centipawns(0);
        let priors = search.normalized_priors(&position, &legal, &prediction);
        assert!(priors
            .iter()
            .all(|prior| prior.is_finite() && *prior >= 0.0));
        assert!((priors.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
        let prior = |text| {
            let mv = position.parse_uci_move(text).unwrap();
            priors[legal.iter().position(|candidate| *candidate == mv).unwrap()]
        };
        if favored_is_larger {
            assert!(prior(favored) > prior(quiet), "{fen}");
        } else {
            assert!(prior(favored) < prior(quiet), "{fen}");
        }
    }
}

/// Used for verifying that evaluator ordering terms span all of `i32`; tactical
/// adjustments do not wrap at either endpoint or change their relative probability.
#[test]
fn handcrafted_priors_accept_full_ordering_score_range() {
    /// A neutral evaluator with one constant, unrestricted ordering term.
    struct ConstantOrdering(i32);

    impl Evaluator for ConstantOrdering {
        fn evaluate(&mut self, _position: &Position) -> i32 {
            0
        }
    }

    impl MctsEvaluator for ConstantOrdering {
        fn move_ordering_score(&mut self, _position: &Position, _mv: Move) -> i32 {
            self.0
        }
    }

    for (fen, adjusted, quiet, ordering, expected_difference) in [
        (
            "7k/8/8/8/8/8/8/R6K w - - 0 1",
            "a1a8",
            "a1b1",
            i32::MAX,
            4_000.0,
        ),
        (
            "k7/8/3p4/4p3/8/8/8/4Q2K w - - 0 1",
            "e1e5",
            "e1f1",
            i32::MIN,
            -9_400.0,
        ),
    ] {
        let position = Position::from_fen(fen).unwrap();
        let mut search = Mcts::new(ConstantOrdering(ordering));
        let legal = sorted_legal_moves(&position);
        let prediction = PolicyValue::from_centipawns(0);
        let priors = search.normalized_priors(&position, &legal, &prediction);
        assert!(priors.iter().all(|prior| prior.is_finite() && *prior > 0.0));
        assert!((priors.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
        let prior = |text| {
            let mv = position.parse_uci_move(text).unwrap();
            priors[legal.iter().position(|candidate| *candidate == mv).unwrap()]
        };
        let expected_ratio = (expected_difference / POLICY_LOGIT_SCALE).exp();
        assert!((prior(adjusted) / prior(quiet) - expected_ratio).abs() < 1.0e-10);
    }
}

/// Used for verifying leaf quiescence resolves a hanging queen instead
/// of trusting the static value.
///
/// One simulation must return a near-neutral or better root value after
/// the tactical resolution.
#[test]
fn quiescence_resolves_a_hanging_queen_at_the_leaf() {
    let position = Position::from_fen("7k/8/4q3/8/2B5/8/8/4K3 w - - 0 1").unwrap();
    let result = Mcts::new(MaterialEvaluator).search(&position, 1);
    assert!(result.value > -0.05, "leaf value was {}", result.value);
}

/// Used for verifying a zero budget returns the deterministic legal
/// fallback.
///
/// The first legal move in stable UCI order is chosen without any
/// simulation.
#[test]
fn zero_budget_returns_a_deterministic_legal_fallback() {
    let position = Position::start();
    let result = Mcts::new(MaterialEvaluator).search(&position, 0);
    assert_eq!(result.simulations, 0);
    assert_eq!(result.best_move, position.parse_uci_move("a2a3").ok());
}

/// One cold prediction must age out instead of reserving time forever.
#[test]
fn audit06_cold_first_simulation_does_not_end_the_search_early() {
    // Replay a 50 ms first evaluation and 1 ms steady-state evaluations.
    // Scheduler delays in a real sleep can consume the whole search budget.
    let mut costs = SimulationCosts::default();
    let mut remaining = Duration::from_millis(200);
    let mut completed = 0;
    while next_simulation_fits(|| Some(remaining), completed, costs.recent_maximum()) {
        let cost = Duration::from_millis(if completed == 0 { 50 } else { 1 });
        remaining -= cost;
        costs.record(cost);
        completed += 1;
    }

    // The steady-state reserve is 2.125 ms. A stale cold cost would stop
    // the search with 57 ms still available.
    assert_eq!(completed, 149);
    assert_eq!(remaining, Duration::from_millis(2));
}

/// The cold cost remains protective for eight completions, then expires;
/// a new slow evaluation immediately restores the same protection.
#[test]
fn audit06_simulation_cost_window_expires_old_maxima() {
    let mut costs = SimulationCosts::default();
    assert_eq!(costs.recent_maximum(), Duration::ZERO);
    costs.record(Duration::from_millis(90));
    for _ in 0..7 {
        costs.record(Duration::from_millis(1));
    }
    assert_eq!(costs.recent_maximum(), Duration::from_millis(90));
    costs.record(Duration::from_millis(1));
    assert_eq!(costs.recent_maximum(), Duration::from_millis(1));
    costs.record(Duration::from_millis(95));
    assert_eq!(costs.recent_maximum(), Duration::from_millis(95));
}

/// A refused statistics allocation must keep intrinsic terminal/draw checks
/// ahead of inference, just as an ordinary stored leaf does.
#[test]
fn audit06_unstored_terminals_need_no_evaluation() {
    struct NoEvaluation;
    impl Evaluator for NoEvaluation {
        fn evaluate(&mut self, _position: &Position) -> i32 {
            panic!("terminal leaf must not request inference");
        }
    }

    impl MctsEvaluator for NoEvaluation {}
    let root = Position::start();
    let limits = MctsLimits::simulations(1);
    let stop = AtomicBool::new(false);
    let control = SimulationControl {
        root: &root,
        permitted_root_moves: &[],
        stop: &stop,
        started: Instant::now(),
        limits: &limits,
    };
    for (fen, expected) in [
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", -1.0_f64),
        ("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", 0.0_f64),
        ("4k3/8/8/8/8/8/8/R3K3 w - - 100 1", 0.0_f64),
    ] {
        let mut position = Position::from_fen(fen).unwrap();
        let mut keys = vec![root.key(), position.key()];
        let value =
            Mcts::new(NoEvaluation).unstored_leaf_value(&mut position, &mut keys, 0, &control);
        assert_eq!(value.map(f64::to_bits), Some(expected.to_bits()), "{fen}");
    }
}

#[test]
fn interrupted_leaf_preserves_completed_visits_and_does_not_mark_tree_exhausted() {
    struct InterruptAfterRoot {
        calls: u8,
    }

    impl Evaluator for InterruptAfterRoot {
        fn evaluate(&mut self, _position: &Position) -> i32 {
            panic!("no extra evaluation expected")
        }
    }

    impl MctsEvaluator for InterruptAfterRoot {
        fn allows_mcts_quiescence(&self) -> bool {
            false
        }

        fn evaluate_mcts_leaf(
            &mut self,
            _position: &Position,
            _legal_moves: &[Move],
            _remaining: &dyn Fn() -> Option<Duration>,
        ) -> Option<PolicyValue> {
            self.calls += 1;
            (self.calls == 1).then(|| PolicyValue::from_centipawns(400))
        }
    }

    let root = Position::start();
    let mut baseline = Mcts::new(InterruptAfterRoot { calls: 0 });
    let expected = baseline.search(&root, 1);
    let mut interrupted = Mcts::new(InterruptAfterRoot { calls: 0 });
    let actual = interrupted.search(&root, 10);
    assert_eq!(interrupted.evaluator().calls, 2);
    assert_eq!(actual.simulations, 1);
    assert_eq!(actual.root_visits, expected.root_visits);
    assert_eq!(actual.best_move, expected.best_move);
    assert_eq!(actual.value.to_bits(), expected.value.to_bits());
    assert!(!actual.tree_capacity_exhausted);
}
