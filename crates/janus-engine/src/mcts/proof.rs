//! Exact proof propagation through the search tree.
//!
//! A node whose subtree has been solved is marked [`ProofState::Win`],
//! [`ProofState::Draw`] or [`ProofState::Loss`] from its own side to move, and
//! the proof distance orders sibling results so a fast win is preferred to a
//! slow one and a forced loss is delayed as long as possible.

use super::is_static_draw;
use super::tree::{Child, Node, Tree};
use janus_core::{Move, Position};
use std::cmp::Ordering;

/// Exact result known for a node from its own side-to-move perspective.
///
/// A child loss is a parent win; sibling ordering prefers fast wins and
/// delayed forced losses through the stored proof distances.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ProofState {
    /// Used for indicating the explored subtree has not established an exact
    /// result.
    ///
    /// Maps to a neutral value of `0.0`.
    Unknown,
    /// Used for indicating the side to move can force a win.
    ///
    /// Maps to a value of `1.0`.
    Win,
    /// Used for indicating the side to move can force a draw but no known
    /// win.
    ///
    /// Maps to a value of `0.0`.
    Draw,
    /// Used for indicating every legal continuation loses.
    ///
    /// Maps to a value of `-1.0`.
    Loss,
}

impl ProofState {
    /// Used for mapping an exact proof to the MCTS value convention.
    ///
    /// # Returns
    ///
    /// `1.0` for a win, `-1.0` for a loss, and `0.0` for draws and unknown
    /// states.
    pub(super) const fn value(self) -> f64 {
        match self {
            Self::Win => 1.0,
            Self::Draw | Self::Unknown => 0.0,
            Self::Loss => -1.0,
        }
    }
}

/// Used for recomputing exact minimax proofs from the leaf to the root.
///
/// Each node on the path is refreshed against the current exact states of its
/// children.
///
/// # Arguments
///
/// * `tree` - arena containing every node on the path
/// * `path` - node indices from the root through the leaf
pub(super) fn propagate_proof(tree: &mut Tree, path: &[usize]) {
    for index in path.iter().rev() {
        refresh_proof(tree, *index);
    }
}

/// Used for updating one parent proof from the exact states of its children.
///
/// A losing child proves the parent win. If all children are known, any draw
/// proves a draw and otherwise every child win proves a loss. Proof distance
/// chooses the fastest win/draw and the slowest forced loss.
///
/// # Arguments
///
/// * `tree` - arena containing the parent and its children
/// * `node_index` - index of the parent; childless nodes are left unchanged
pub(super) fn refresh_proof(tree: &mut Tree, node_index: usize) {
    if tree[node_index].children().is_empty() {
        return;
    }
    let mut winning_child: Option<u16> = None;
    let mut drawing_child: Option<u16> = None;
    let mut longest_losing_child: Option<u16> = None;
    let mut all_known = true;
    for child_index in tree[node_index].children() {
        let child = tree.child(child_index);
        match child.proof {
            ProofState::Loss => {
                winning_child = Some(
                    winning_child.map_or(child.proof_plies, |plies| plies.min(child.proof_plies)),
                );
            }
            ProofState::Draw => {
                drawing_child = Some(
                    drawing_child.map_or(child.proof_plies, |plies| plies.min(child.proof_plies)),
                );
            }
            ProofState::Win => {
                longest_losing_child = Some(
                    longest_losing_child
                        .map_or(child.proof_plies, |plies| plies.max(child.proof_plies)),
                );
            }
            ProofState::Unknown => all_known = false,
        }
    }
    let proof = if let Some(plies) = winning_child {
        Some((ProofState::Win, plies.saturating_add(1)))
    } else if all_known {
        if let Some(plies) = drawing_child {
            Some((ProofState::Draw, plies.saturating_add(1)))
        } else {
            longest_losing_child.map(|plies| (ProofState::Loss, plies.saturating_add(1)))
        }
    } else {
        None
    };
    if let Some((proof, plies)) = proof {
        tree[node_index].proof = proof;
        tree[node_index].proof_plies = plies;
    }
}

/// Used for choosing the distance-optimal exact continuation when proofs
/// permit one.
///
/// A proven winning child is always taken with the fastest proof. A drawing
/// child is taken only when the parent itself is proven drawn, and the
/// slowest losing child only when every child is exactly known.
///
/// # Arguments
///
/// * `tree` - arena containing the children
/// * `parent` - node whose children are inspected
///
/// # Returns
///
/// The preferred child index, or `None` when no exact choice applies.
pub(super) fn proof_preferred_child(tree: &Tree, parent: &Node) -> Option<usize> {
    let mut winning: Option<usize> = None;
    let mut drawing: Option<usize> = None;
    let mut delaying_loss: Option<usize> = None;
    let mut all_known = true;
    for index in parent.children() {
        let child = tree.child(index);
        match child.proof {
            ProofState::Loss => {
                if winning.map_or(true, |best| {
                    child.proof_plies < tree.child(best).proof_plies
                }) {
                    winning = Some(index);
                }
            }
            ProofState::Draw => {
                if drawing.map_or(true, |best| {
                    child.proof_plies < tree.child(best).proof_plies
                }) {
                    drawing = Some(index);
                }
            }
            ProofState::Win => {
                if delaying_loss.map_or(true, |best| {
                    child.proof_plies > tree.child(best).proof_plies
                }) {
                    delaying_loss = Some(index);
                }
            }
            ProofState::Unknown => all_known = false,
        }
    }
    winning
        .or_else(|| {
            (parent.proof == ProofState::Draw)
                .then_some(drawing)
                .flatten()
        })
        .or_else(|| all_known.then_some(delaying_loss).flatten())
}

/// Used for proving terminal root children and root moves allowing mate in
/// one.
///
/// The returned proof is from the opponent-to-move child perspective. This
/// exact root-wide safety pass prevents an unvisited neural-policy favorite
/// from outranking a safe move when the favorite permits mate on the reply.
/// The temporary root move and every tested reply are unmade before returning.
///
/// # Arguments
///
/// * `position` - root position; restored before returning
/// * `mv` - legal root move under test
///
/// # Returns
///
/// The child proof state and its ply distance; `u16::MAX` when unknown.
///
/// # Panics
///
/// Panics when `mv` is not legal in `position`.
pub(super) fn root_child_proof(position: &mut Position, mv: Move) -> (ProofState, u16) {
    #[allow(clippy::expect_used)] // Invariant: MCTS root child was generated as legal.
    let undo = position
        .make_move(mv)
        .expect("MCTS root child was generated as legal");
    let replies = position.legal_moves();
    let result = if replies.is_empty() {
        if position.in_check(position.side_to_move()) {
            (ProofState::Loss, 0)
        } else {
            (ProofState::Draw, 0)
        }
    } else if is_static_draw(position) {
        (ProofState::Draw, 0)
    } else if has_mate_in_one(position, &replies) {
        (ProofState::Win, 1)
    } else {
        (ProofState::Unknown, u16::MAX)
    };
    position.unmake_move(mv, undo);
    result
}

/// Used for detecting immediate checkmate or static draw after one legal
/// move.
///
/// The temporary move is always unmade before returning.
///
/// # Arguments
///
/// * `position` - parent position; restored before returning
/// * `mv` - legal move under test
///
/// # Returns
///
/// The child proof state, or unknown when neither detection applies;
/// stalemate is not probed here and is detected later at child expansion.
///
/// # Panics
///
/// Panics when `mv` is not legal in `position`.
pub(super) fn direct_child_proof(position: &mut Position, mv: Move) -> ProofState {
    #[allow(clippy::expect_used)] // Invariant: MCTS child was generated as legal.
    let undo = position
        .make_move(mv)
        .expect("MCTS child was generated as legal");
    let proof = if position.in_check(position.side_to_move()) && !position.has_legal_move() {
        ProofState::Loss
    } else if is_static_draw(position) {
        ProofState::Draw
    } else {
        ProofState::Unknown
    };
    position.unmake_move(mv, undo);
    proof
}

/// Used for testing whether any supplied legal move checkmates immediately.
///
/// Each temporary move is unmade before testing the next candidate.
///
/// # Arguments
///
/// * `position` - position to move from; restored before returning
/// * `legal` - candidate legal moves
///
/// # Returns
///
/// `true` when at least one candidate delivers checkmate.
///
/// # Panics
///
/// Panics when a candidate move is not legal in `position`.
pub(super) fn has_mate_in_one(position: &mut Position, legal: &[Move]) -> bool {
    for mv in legal {
        #[allow(clippy::expect_used)] // Invariant: Mate candidate was generated as legal.
        let undo = position
            .make_move(*mv)
            .expect("mate candidate was generated as legal");
        let mate = position.in_check(position.side_to_move()) && !position.has_legal_move();
        position.unmake_move(*mv, undo);
        if mate {
            return true;
        }
    }
    false
}

/// Used for preferring fast wins/draws and delaying forced losses between
/// equal proof types.
///
/// Child losses and draws compare fastest-first even when mixed; pairs
/// involving an unknown proof, or a child win paired with any other type,
/// compare equal.
///
/// # Arguments
///
/// * `left` - first sibling node
/// * `right` - second sibling node
///
/// # Returns
///
/// The ordering that ranks the preferred proof distance first.
pub(super) fn compare_proof_distance(left: &Child, right: &Child) -> Ordering {
    match (left.proof, right.proof) {
        // Win quickly, draw quickly, and delay a forced loss.
        (ProofState::Loss | ProofState::Draw, ProofState::Loss | ProofState::Draw) => {
            left.proof_plies.cmp(&right.proof_plies)
        }
        (ProofState::Win, ProofState::Win) => right.proof_plies.cmp(&left.proof_plies),
        _ => Ordering::Equal,
    }
}
