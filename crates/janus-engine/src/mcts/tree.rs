//! Separate contiguous policy edges and lazily initialized visit records.
//!
//! Every expansion reserves its policy before publishing its complete edge
//! range. An edge's link either names its first-visit node or encodes the exact
//! proof established before that visit. No child owns a heap allocation.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::config::MctsConfig;
use super::proof::{
    direct_child_proof, proof_preferred_child, refresh_proof, root_child_proof, ProofState,
};
use janus_core::{Move, Position};
use std::ops::{Index, IndexMut, Range};

/// Largest arena index; the final four link values encode unvisited proofs.
const MAX_NODE_INDEX: u32 = u32::MAX - 4;

/// One legal move, its normalized policy mass, and a lazy node/proof link.
#[derive(Clone, Copy, Debug)]
pub(super) struct Edge {
    /// Finite non-negative policy mass rounded once when expansion commits.
    prior: f32,
    /// Node index after the first visit, otherwise an encoded exact proof.
    link: u32,
    /// Legal move from the owning parent, in deterministic UCI order.
    mv: Move,
    /// Distance of an unvisited proof; unknown edges use `u16::MAX`.
    proof_plies: u16,
}

/// Statistics allocated only when selection first traverses an edge.
#[derive(Clone, Debug)]
pub(super) struct Node {
    /// Completed backups through this node, bounded by the invocation work cap.
    pub(super) visits: u32,
    /// Finite accumulated result from this node's side to move.
    /// Keep fractional backups at high visit counts.
    pub(super) value_sum: f64,
    /// First edge of this node's contiguous child range.
    first_child: u32,
    /// Complete legal child count; zero for unexpanded or terminal nodes.
    child_count: u16,
    /// Exact proof distance, or `u16::MAX` for unknown results.
    pub(super) proof_plies: u16,
    /// Exact result from this node's side to move.
    pub(super) proof: ProofState,
    /// Whether the complete child range or an intrinsic terminal is known.
    pub(super) expanded: bool,
}

impl Node {
    /// Construct an unvisited record with a previously established proof.
    fn new(proof: ProofState, proof_plies: u16) -> Self {
        Self {
            visits: 0,
            value_sum: 0.0,
            first_child: 0,
            child_count: 0,
            proof_plies,
            proof,
            expanded: proof != ProofState::Unknown,
        }
    }

    /// Stable range into the edge arena; never contains node indices.
    pub(super) fn children(&self) -> Range<usize> {
        let first = self.first_child as usize;
        first..first + usize::from(self.child_count)
    }

    /// Mean result from this node's perspective, or zero before its first backup.
    pub(super) fn q(&self) -> f64 {
        if self.visits == 0 {
            0.0
        } else {
            self.value_sum / f64::from(self.visits)
        }
    }
}

/// Read-only sibling statistics, combining an edge with its optional node.
#[derive(Clone, Copy, Debug)]
pub(super) struct Child {
    /// Legal move from the parent.
    pub(super) incoming_move: Move,
    /// Normalized expansion mass, promoted for PUCT arithmetic.
    pub(super) prior: f64,
    /// Completed backups, or zero for an unvisited edge.
    pub(super) visits: u32,
    /// Finite side-to-move value sum, or zero before the first visit.
    pub(super) value_sum: f64,
    /// Exact child-relative result.
    pub(super) proof: ProofState,
    /// Proof distance, or `u16::MAX` when unknown.
    pub(super) proof_plies: u16,
}

impl Child {
    /// Mean child-relative value; unvisited unknowns have no estimate.
    pub(super) fn q(self) -> f64 {
        if self.visits == 0 {
            0.0
        } else {
            self.value_sum / f64::from(self.visits)
        }
    }
}

/// Owned arenas with stable node and edge indices for one search invocation.
#[derive(Debug)]
pub(super) struct Tree {
    /// Root followed by records initialized on first traversal.
    nodes: Vec<Node>,
    /// Complete contiguous policies; each edge has at most one node record.
    edges: Vec<Edge>,
    /// Full-precision public root policy; bounded by one legal move set.
    root_priors: Vec<f64>,
}

impl Tree {
    /// Start with one unexpanded root and no policies.
    pub(super) fn new() -> Self {
        Self {
            nodes: vec![Node::new(ProofState::Unknown, u16::MAX)],
            edges: Vec::new(),
            root_priors: Vec::new(),
        }
    }

    /// Number of initialized statistics records, including the root.
    pub(super) fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Number of materialized policy edges, including edges never visited.
    pub(super) fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Complete child statistics without allocating an unvisited node.
    pub(super) fn child(&self, edge_index: usize) -> Child {
        let edge = &self.edges[edge_index];
        let (visits, value_sum, proof, proof_plies) = if edge.link <= MAX_NODE_INDEX {
            let node = &self.nodes[edge.link as usize];
            (node.visits, node.value_sum, node.proof, node.proof_plies)
        } else {
            let proof = match u32::MAX - edge.link {
                0 => ProofState::Unknown,
                1 => ProofState::Win,
                2 => ProofState::Draw,
                _ => ProofState::Loss,
            };
            (0, 0.0, proof, edge.proof_plies)
        };
        Child {
            incoming_move: edge.mv,
            prior: self
                .root_priors
                .get(edge_index)
                .copied()
                .unwrap_or_else(|| f64::from(edge.prior)),
            visits,
            value_sum,
            proof,
            proof_plies,
        }
    }

    /// Fallibly initialize the selected child once, without changing its edge on refusal.
    pub(super) fn visit_child(&mut self, edge_index: usize, max_nodes: usize) -> Option<usize> {
        let link = self.edges[edge_index].link;
        if link <= MAX_NODE_INDEX {
            return Some(link as usize);
        }
        let child = self.child(edge_index);
        let index = self.nodes.len();
        reserve_arena(
            &mut self.nodes,
            index.checked_add(1)?,
            max_nodes.min(MAX_NODE_INDEX as usize),
        )?;
        self.nodes.push(Node::new(child.proof, child.proof_plies));
        #[allow(clippy::cast_possible_truncation)] // Expansion reserves only representable indices.
        {
            self.edges[edge_index].link = index as u32;
        }
        Some(index)
    }

    /// Node already initialized for a PV edge, if selection has visited it.
    pub(super) fn child_node(&self, edge_index: usize) -> Option<usize> {
        let link = self.edges[edge_index].link;
        (link <= MAX_NODE_INDEX).then_some(link as usize)
    }

    /// Install synthetic siblings while retaining lazy links for unvisited ones.
    #[cfg(test)]
    #[allow(clippy::cast_possible_truncation, clippy::unwrap_used)]
    pub(super) fn fixture_children(&mut self, parent: usize, children: &[Child]) {
        reserve_tree_expansion(self, children.len(), MAX_NODE_INDEX as usize).unwrap();
        let first = self.edges.len();
        for child in children {
            let tag = match child.proof {
                ProofState::Unknown => 0,
                ProofState::Win => 1,
                ProofState::Draw => 2,
                ProofState::Loss => 3,
            };
            self.edges.push(Edge {
                mv: child.incoming_move,
                prior: child.prior as f32,
                link: u32::MAX - tag,
                proof_plies: child.proof_plies,
            });
            if parent == 0 {
                self.root_priors.push(child.prior);
            }
            if child.visits > 0 {
                let node = self
                    .visit_child(self.edges.len() - 1, MAX_NODE_INDEX as usize)
                    .unwrap();
                self[node].visits = child.visits;
                self[node].value_sum = child.value_sum;
            }
        }
        self[parent].first_child = first as u32;
        self[parent].child_count = children.len() as u16;
        self[parent].expanded = true;
    }

    /// Reverse synthetic sibling storage without changing node identities.
    #[cfg(test)]
    pub(super) fn reverse_fixture_children(&mut self, parent: usize) {
        let children = self[parent].children();
        self.edges[children].reverse();
        if parent == 0 {
            self.root_priors.reverse();
        }
    }
}

impl Index<usize> for Tree {
    /// Statistics addressed by node index, independent of policy edge indices.
    type Output = Node;
    /// Borrow a previously initialized node.
    fn index(&self, index: usize) -> &Node {
        &self.nodes[index]
    }
}

impl IndexMut<usize> for Tree {
    /// Mutate a previously initialized node without changing either arena.
    fn index_mut(&mut self, index: usize) -> &mut Node {
        &mut self.nodes[index]
    }
}

/// Maximum policy edges after reserving one potential state for the root.
pub(super) fn edge_limit(max_tree_nodes: usize) -> usize {
    max_tree_nodes
        .min(MAX_NODE_INDEX as usize)
        .saturating_sub(1)
}

/// Reserve a complete edge batch before publishing any part of it.
///
/// The ceiling counts all potential states (root plus edges), preserving the
/// caller's bound. Statistics storage is allocated only on traversal. A failed reservation
/// may increase capacity, but never changes lengths or published child ranges.
pub(super) fn reserve_tree_expansion(
    tree: &mut Tree,
    child_count: usize,
    max_tree_nodes: usize,
) -> Option<()> {
    u16::try_from(child_count).ok()?;
    let required_edges = tree.edges.len().checked_add(child_count)?;
    let ceiling = edge_limit(max_tree_nodes);
    if max_tree_nodes == 0 || required_edges > ceiling {
        return None;
    }
    if tree.edges.is_empty() {
        reserve_arena(&mut tree.root_priors, child_count, child_count)?;
    }
    reserve_arena(&mut tree.edges, required_edges, ceiling)?;
    Some(())
}

/// Fallibly reserve geometric capacity, never beyond the caller's ceiling.
fn reserve_arena<T>(arena: &mut Vec<T>, required: usize, ceiling: usize) -> Option<()> {
    if required > ceiling {
        return None;
    }
    if arena.capacity() < required {
        let target = required
            .max(arena.capacity().max(1).saturating_mul(2))
            .min(ceiling);
        arena
            .try_reserve_exact(target.checked_sub(arena.len())?)
            .ok()?;
    }
    Some(())
}

/// Publish one previously reserved complete policy, preserving direct proofs.
#[allow(clippy::cast_possible_truncation)] // Priors are in [0,1]; arena/count bounds were checked at reservation.
pub(super) fn commit_tree_expansion(
    tree: &mut Tree,
    node_index: usize,
    position: &mut Position,
    child_policy: impl ExactSizeIterator<Item = (Move, f64)>,
    _reserved: (),
) {
    let first_child = tree.edges.len();
    let count = child_policy.len();
    for (mv, prior) in child_policy {
        if node_index == 0 {
            tree.root_priors.push(prior);
        }
        let (proof, proof_plies) = if node_index == 0 {
            root_child_proof(position, mv)
        } else {
            let proof = direct_child_proof(position, mv);
            (
                proof,
                if proof == ProofState::Unknown {
                    u16::MAX
                } else {
                    0
                },
            )
        };
        let tag = match proof {
            ProofState::Unknown => 0,
            ProofState::Win => 1,
            ProofState::Draw => 2,
            ProofState::Loss => 3,
        };
        tree.edges.push(Edge {
            mv,
            prior: prior as f32,
            link: u32::MAX - tag,
            proof_plies,
        });
    }
    tree[node_index].first_child = first_child as u32;
    tree[node_index].child_count = count as u16;
    tree[node_index].expanded = true;
    refresh_proof(tree, node_index);
}

/// Mark an intrinsic loss or draw without storing a redundant terminal value.
pub(super) fn mark_terminal(node: &mut Node, proof: ProofState) {
    debug_assert!(matches!(proof, ProofState::Loss | ProofState::Draw));
    node.expanded = true;
    node.proof = proof;
    node.proof_plies = 0;
}

/// Choose a policy edge by exact proof and PUCT, retaining stable arena ties.
pub(super) fn select_child(tree: &Tree, parent_index: usize, config: MctsConfig) -> usize {
    let parent = &tree[parent_index];
    if let Some(proven) = proof_preferred_child(tree, parent) {
        return proven;
    }
    let parent_q = parent.q();
    let visit_scale = f64::from(parent.visits.max(1)).sqrt();
    let rescale = !(config.cpuct * visit_scale).is_finite();
    let cpuct = if rescale { 1.0 } else { config.cpuct };
    let visited_prior = parent
        .children()
        .map(|i| tree.child(i))
        .filter(|child| child.visits > 0)
        .map(|child| child.prior)
        .sum::<f64>()
        .clamp(0.0, 1.0);
    let first_play = parent_q - config.fpu_reduction * visited_prior.sqrt();
    let mut best = parent.children().start;
    let mut best_score = f64::NEG_INFINITY;
    for child_index in parent.children() {
        let child = tree.child(child_index);
        let exploitation = if child.proof != ProofState::Unknown {
            -child.proof.value()
        } else if child.visits == 0 {
            first_play
        } else {
            -child.q()
        };
        let exploration = if child.proof == ProofState::Unknown {
            cpuct * child.prior * visit_scale / (1.0 + f64::from(child.visits))
        } else {
            0.0
        };
        let value = if rescale {
            exploitation / config.cpuct
        } else {
            exploitation
        };
        let score = value + exploration;
        if score > best_score {
            best = child_index;
            best_score = score;
        }
    }
    best
}

/// Back up one finite leaf value through initialized nodes, alternating sides.
pub(super) fn backup(tree: &mut Tree, path: &[usize], leaf_value: f64) {
    let mut value = leaf_value;
    for index in path.iter().rev() {
        tree[*index].visits += 1;
        tree[*index].value_sum += value;
        value = -value;
    }
}

/// Clamp a raw evaluator prediction to the finite search interval.
pub(super) fn finite_value(value: f32) -> f64 {
    if value.is_finite() {
        f64::from(value.clamp(-1.0, 1.0))
    } else {
        0.0
    }
}
