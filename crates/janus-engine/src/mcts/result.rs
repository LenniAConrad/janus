//! The public result of a search: the root's game outcome, the ranked root
//! moves, and the principal variation read back out of the tree.

use super::proof::{compare_proof_distance, ProofState};
use super::tree::{Child, Tree};
use janus_core::{Move, Position};
use std::cmp::Ordering;

/// Terminal or tree-proven result of the root position.
///
/// Reported from the root side-to-move perspective, either because the root
/// is intrinsically terminal or because the explored tree proves an exact
/// minimax result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GameOutcome {
    /// Used for indicating the root side to move has a proven win in the
    /// explored tree.
    ///
    /// Corresponds to a root value of `1.0`.
    Win,
    /// Used for indicating the position is drawn.
    ///
    /// Covers intrinsic rule draws and tree-proven forced draws; corresponds
    /// to a root value of `0.0`.
    Draw,
    /// Used for indicating the root side to move has a proven loss.
    ///
    /// Corresponds to a root value of `-1.0`.
    Loss,
}

/// Public statistics for one root move.
///
/// In [`MctsResult::root_moves`], a proven win for the mover comes first
/// and a proven loss comes last. Visited estimates and proven draws precede
/// unvisited unknown moves. When a draw is available it ranks between
/// nonnegative and negative estimates. Ties within a rank are resolved by
/// proof distance, visits, value, prior and UCI move text, in that order.
#[derive(Clone, Debug, PartialEq)]
pub struct RootMove {
    /// Used for identifying the legal root move these statistics describe.
    ///
    /// Always a member of the (possibly restricted) legal root move set.
    pub mv: Move,
    /// Used for counting the simulations that traversed the move.
    ///
    /// Zero for children that were expanded but never selected.
    pub visits: u64,
    /// Used for reporting the mean result from the root side-to-move
    /// perspective.
    ///
    /// Proven children report their exact proof value; unvisited unproven
    /// children report `0.0`.
    pub value: f64,
    /// Exact outcome for the root mover and the distance in plies from the root
    /// along the proof found. This distance includes the root move and can
    /// exceed the length of the reported principal variation.
    pub proof: Option<(GameOutcome, u16)>,
    /// Used for reporting the normalized expansion prior of the move.
    ///
    /// Zero-simulation fallback results report `0.0` for every move.
    pub prior: f64,
}

/// Result of one bounded MCTS invocation.
///
/// Snapshots of this structure are also reported through
/// [`Mcts::search_with_progress`](super::Mcts::search_with_progress); the final
/// return value remains authoritative.
#[derive(Clone, Debug, PartialEq)]
pub struct MctsResult {
    /// Used for reporting the highest-ranked legal move under the shared
    /// result ordering, including the exact-zero comparison for draws.
    ///
    /// `None` only for a terminal root or an empty permitted root move set.
    pub best_move: Option<Move>,
    /// Used for reporting the principal variation formed by following the
    /// same child ordering.
    ///
    /// The line stops at the first unvisited or unexpanded node.
    pub principal_variation: Vec<Move>,
    /// Used for counting completed simulations; may be below the request
    /// after a tree proof or a deadline/cancellation. Full non-root leaves
    /// keep contributing evaluations without expansion.
    ///
    /// Zero when the root is terminal or no simulation could begin.
    pub simulations: u64,
    /// Used for counting initialized statistics records in the search arena, including the
    /// root.
    ///
    /// Terminal and zero-simulation results report exactly one node.
    pub tree_nodes: usize,
    /// Number of materialized policy edges, including those never traversed.
    pub tree_edges: usize,
    /// Maximum policy edges after accounting for the root and arena index limit.
    pub tree_edge_limit: usize,
    /// A complete leaf expansion or a first-visit record could not be admitted.
    ///
    /// This is `true` for either the configured potential-state ceiling or a
    /// fallible edge/node reservation refusal. The returned policies remain
    /// complete; simulations continue evaluating leaves without expansion.
    pub tree_capacity_exhausted: bool,
    /// Used for reporting the root visit count; equal to `simulations` for a
    /// non-terminal search.
    ///
    /// Zero when no simulation completed.
    pub root_visits: u64,
    /// Used for reporting the mean root value from the root side-to-move
    /// perspective.
    ///
    /// A proven root reports its exact proof value instead of the visit mean.
    pub value: f64,
    /// Used for reporting an intrinsic or tree-proven root result.
    ///
    /// `None` while the explored tree has not established an exact result.
    pub outcome: Option<GameOutcome>,
    /// Used for reporting root moves sorted by the shared result ordering.
    ///
    /// Empty for terminal roots and empty permitted root move sets.
    pub root_moves: Vec<RootMove>,
}

/// Used for building a deterministic legal fallback when no simulation can
/// begin.
///
/// The first permitted legal move, when present, becomes the best move and a
/// single-ply principal variation with zeroed statistics.
///
/// # Arguments
///
/// * `root_legal` - permitted legal root moves in stable order
/// * `tree_edge_limit` - maximum stored policy edges
/// * `tree_capacity_exhausted` - whether capacity refusal prevented all work
///
/// # Returns
///
/// A zero-simulation result reporting one arena node.
pub(super) fn zero_simulation_result(
    root_legal: Vec<Move>,
    tree_edge_limit: usize,
    tree_capacity_exhausted: bool,
) -> MctsResult {
    MctsResult {
        best_move: root_legal.first().copied(),
        principal_variation: root_legal.first().copied().into_iter().collect(),
        simulations: 0,
        tree_nodes: 1,
        tree_edges: 0,
        tree_edge_limit,
        tree_capacity_exhausted,
        root_visits: 0,
        value: 0.0,
        outcome: None,
        root_moves: root_legal
            .into_iter()
            .map(|mv| RootMove {
                mv,
                visits: 0,
                value: 0.0,
                proof: None,
                prior: 0.0,
            })
            .collect(),
    }
}

/// Used for detecting checkmate and stalemate at the root.
///
/// Only a root without legal moves is terminal. A root that is already a
/// repetition, fifty-move or insufficient-material draw is deliberately not:
/// a threefold or fifty-move draw must be claimed, and an engine asked to move
/// from one still owes its best move (JAN-UCI-006). Every node below the root
/// keeps the full draw rules.
///
/// # Arguments
///
/// * `position` - root position
/// * `legal` - complete legal root moves
///
/// # Returns
///
/// The outcome and root value when the root is terminal, otherwise `None`.
pub(super) fn root_terminal(position: &Position, legal: &[Move]) -> Option<(GameOutcome, f64)> {
    if !legal.is_empty() {
        None
    } else if position.in_check(position.side_to_move()) {
        Some((GameOutcome::Loss, -1.0))
    } else {
        Some((GameOutcome::Draw, 0.0))
    }
}

/// Used for converting the arena into stable public root statistics and a PV.
///
/// Root children are sorted with the deterministic sibling ordering; a proven
/// root reports its exact value and outcome.
///
/// # Arguments
///
/// * `tree` - complete search arena with the root at index zero
/// * `simulations` - number of completed simulations
/// * `tree_edge_limit` - maximum stored policy edges
/// * `tree_capacity_exhausted` - whether arena growth was refused
///
/// # Returns
///
/// The public result mirroring the current tree state.
///
pub(super) fn build_result(
    tree: &Tree,
    simulations: u64,
    tree_edge_limit: usize,
    tree_capacity_exhausted: bool,
) -> MctsResult {
    let root = &tree[0];
    let mut root_children = root.children().collect::<Vec<_>>();
    root_children.sort_by(sibling_order(tree, 0));
    let root_moves: Vec<RootMove> = root_children
        .iter()
        .map(|index| {
            let child = tree.child(*index);
            RootMove {
                mv: child.incoming_move,
                visits: u64::from(child.visits),
                value: root_child_value(&child),
                proof: match child.proof {
                    ProofState::Unknown => None,
                    ProofState::Loss => Some(GameOutcome::Win),
                    ProofState::Draw => Some(GameOutcome::Draw),
                    ProofState::Win => Some(GameOutcome::Loss),
                }
                .map(|outcome| (outcome, child.proof_plies.saturating_add(1))),
                prior: child.prior,
            }
        })
        .collect();
    let best_move = root_moves.first().map(|entry| entry.mv);
    let principal_variation = principal_variation(tree);
    MctsResult {
        best_move,
        principal_variation,
        simulations,
        tree_nodes: tree.len(),
        tree_edges: tree.edge_count(),
        tree_edge_limit,
        tree_capacity_exhausted,
        root_visits: u64::from(root.visits),
        value: if root.proof == ProofState::Unknown {
            root.q()
        } else {
            root.proof.value()
        },
        outcome: match root.proof {
            ProofState::Unknown => None,
            ProofState::Win => Some(GameOutcome::Win),
            ProofState::Draw => Some(GameOutcome::Draw),
            ProofState::Loss => Some(GameOutcome::Loss),
        },
        root_moves,
    }
}

/// Used for converting a child's node-relative value to the root parent's
/// perspective.
///
/// Proven children report their negated exact proof value; unvisited unproven
/// children report `0.0`.
///
/// # Arguments
///
/// * `child` - root child node
///
/// # Returns
///
/// The child value from the parent side-to-move perspective.
pub(super) fn root_child_value(child: &Child) -> f64 {
    if child.proof == ProofState::Unknown {
        if child.visits == 0 {
            0.0
        } else {
            -child.q()
        }
    } else {
        -child.proof.value()
    }
}

/// Used for reading a PV from the root at index zero without copying sibling lists.
///
/// Each step takes the first minimum under the result ordering, matching the
/// first entry of a stable sibling sort. Include an unvisited child, then stop;
/// a node without children ends the line without adding a move.
///
pub(super) fn principal_variation(tree: &Tree) -> Vec<Move> {
    let mut pv = Vec::new();
    let mut node_index = 0_usize;
    while let Some(edge) = tree[node_index]
        .children()
        .min_by(sibling_order(tree, node_index))
    {
        let child = tree.child(edge);
        pv.push(child.incoming_move);
        if child.visits == 0 {
            break;
        }
        let Some(next) = tree.child_node(edge) else {
            break;
        };
        node_index = next;
    }
    pv
}

/// Compute one ordering for the whole sibling set, both at the root and along
/// the PV. A draw must separate negative from nonnegative estimates for every
/// comparison at this node. Doing so only for pairs containing the draw
/// would allow a cycle through a third move with a different visit count.
fn sibling_order(tree: &Tree, parent: usize) -> impl Fn(&usize, &usize) -> Ordering + '_ {
    let has_proven_draw = tree[parent]
        .children()
        .any(|edge| tree.child(edge).proof == ProofState::Draw);
    move |&left, &right| compare_children(&tree.child(left), &tree.child(right), has_proven_draw)
}

/// Larger ranks are better for the mover. Without a draw to compare against,
/// all visited estimates share a rank so visits decide across either sign.
fn result_rank(child: &Child, has_proven_draw: bool) -> u8 {
    match child.proof {
        ProofState::Loss => 5, // The move wins for the parent.
        ProofState::Unknown if child.visits == 0 => 1,
        ProofState::Unknown if has_proven_draw && root_child_value(child) < 0.0 => 2,
        ProofState::Unknown => 4,
        ProofState::Draw => 3,
        ProofState::Win => 0, // The move loses for the parent.
    }
}

/// Rank siblings by result, proof distance, visits, value, prior and UCI
/// move text. Both children use the same parent-wide draw flag.
pub(super) fn compare_children(left: &Child, right: &Child, has_proven_draw: bool) -> Ordering {
    result_rank(right, has_proven_draw)
        .cmp(&result_rank(left, has_proven_draw))
        .then_with(|| compare_proof_distance(left, right))
        .then_with(|| right.visits.cmp(&left.visits))
        .then_with(|| root_child_value(right).total_cmp(&root_child_value(left)))
        .then_with(|| right.prior.total_cmp(&left.prior))
        .then_with(|| {
            let left_key = left.incoming_move.uci_order_key();
            let right_key = right.incoming_move.uci_order_key();
            left_key.cmp(&right_key)
        })
}
