//! The main alpha-beta node: `negamax` with its pruning, reduction and
//! extension stack (null move, reverse futility, futility, late-move
//! pruning and reductions, singular and `ProbCut` verification, hindsight depth
//! changes), the tuning constants those decisions read, and the pure
//! predicates that gate each of them.

use super::history::{capture_bucket, history_index, piece_square_target, OrderedMove};
use super::params::{
    FUTILITY_MARGIN, PROBCUT_MARGIN, QUIET_SEE_PRUNE_MARGIN, REVERSE_FUTILITY_MARGIN,
    SINGULAR_MARGIN,
};
#[cfg(janus_search_stats)]
use super::search_stats;
use super::static_eval::CORRECTION_TABLES;
use super::LesserThreats;
use super::{
    depth_u16, late_move_prune_threshold, lmr_reduction, null_move_reduction, ply_i32, ply_u16,
    score_to_tt, terminal_score, Bound, CheckSquares, Move, Piece, PieceKind, Position,
    QuietThreats, SearchContext, SearchEvaluator, TtHit, TtPayload, CONTINUATION_BAD,
    CONTINUATION_GOOD, INFINITY, MATE_SCORE, MAX_SEARCH_PLY, NO_CONTINUATION, NO_MOVE,
    NO_STATIC_SCORE,
};
use crate::score::is_decisive;
use std::ops::ControlFlow;

/// Whether a stored or probed bound decides the current search window.
fn cuts_window(bound: Bound, score: i32, alpha: i32, beta: i32) -> bool {
    match bound {
        Bound::Exact => true,
        Bound::Lower => score >= beta,
        Bound::Upper => score <= alpha,
    }
}

/// Bound the distinct captures considered for history penalties per node.
const MAX_TRIED_CAPTURES: usize = 32;

/// Used for gating null-move pruning at a minimum remaining depth.
const NULL_MOVE_MIN_DEPTH: i32 = 3;

/// Used for selecting the minimum remaining depth at which a null fail-high
/// requires verification.
///
/// Shallower null searches retain Janus's established pruning policy. At deep
/// nodes, re-searching the original position prevents a zugzwang-like null
/// result from becoming an unverified cutoff.
pub(super) const NULL_MOVE_VERIFICATION_MIN_DEPTH: i32 = 16;

/// Used for bounding the deepest node at which reverse futility pruning is
/// allowed.
pub(super) const REVERSE_FUTILITY_MAX_DEPTH: i32 = 4;

/// Used for bounding the deepest node at which quiet-move futility pruning is
/// allowed.
pub(super) const FUTILITY_MAX_DEPTH: i32 = 3;

/// Used for bounding the deepest node at which late quiet moves may be pruned
/// outright.
pub(super) const LATE_MOVE_PRUNING_MAX_DEPTH: i32 = 5;

/// Maximum remaining depth for the material-only quiet prune.
///
/// The exchange simulation is not free, so the prune is confined to the
/// shallow nodes where a quiet move losing a piece outright is both common and
/// cheap to detect.
const QUIET_SEE_PRUNE_MAX_DEPTH: i32 = 8;

/// Used as the smallest reduction, in plies, after which a node that looks no
/// better for its side to move than the parent's evaluation implied gains
/// back a ply.
const HINDSIGHT_EXTEND_MIN_REDUCTION: i32 = 3;

/// Used as the smallest reduction, in plies, after which a node that looks
/// settled gives up a further ply.
const HINDSIGHT_REDUCE_MIN_REDUCTION: i32 = 2;

/// Used as the margin, in the evaluator's unit, by which the node's and its
/// parent's static evaluations must sum above zero for the position to count
/// as settled: the move the parent reduced left the parent's side clearly
/// worse off than the parent expected.
const HINDSIGHT_SETTLED_MARGIN: i32 = 100;

/// Used for correcting a reduced node's depth once its own static evaluation
/// is known.
///
/// The parent reduced this node's move on ordering evidence alone. Seen from
/// the node, the two static evaluations say whether that was right: their sum
/// is near zero when the move changed nothing, negative when it turned out
/// better for the parent's side than the parent's own evaluation, positive
/// when worse. A heavily reduced move whose sum is not positive, so the side
/// now to move is no better off than the parent expected, gets a ply back; a
/// reduced move whose position is clearly settled against the parent loses one
/// more.
///
/// Stockfish 19 (`search.cpp`, `priorReduction` and `!opponentWorsening`) uses
/// the same reduction thresholds with a settle margin of 166, before its TT
/// cutoff, and substitutes the evaluation from two plies earlier at an in-check
/// node. Janus adjusts after the TT cutoff and tablebase probe, uses a margin of
/// 100, and makes no change when either static evaluation is absent: an
/// in-check node, or the child of an in-check parent.
///
/// # Arguments
///
/// * `prior_reduction` - plies the parent took off this node's depth
/// * `depth` - this node's remaining depth before the adjustment
/// * `static_eval` - this node's static evaluation, side to move
/// * `parent_static` - the parent's static evaluation, the parent's side
///
/// # Returns
///
/// `+1`, `-1` or `0`, the change to apply to `depth`.
pub(super) fn hindsight_depth_change(
    prior_reduction: i32,
    depth: i32,
    static_eval: i32,
    parent_static: i32,
) -> i32 {
    if prior_reduction <= 0 || static_eval == NO_STATIC_SCORE || parent_static == NO_STATIC_SCORE {
        return 0;
    }
    let sum = static_eval.saturating_add(parent_static);
    if prior_reduction >= HINDSIGHT_EXTEND_MIN_REDUCTION && sum <= 0 {
        1
    } else if prior_reduction >= HINDSIGHT_REDUCE_MIN_REDUCTION
        && depth >= 2
        && sum > HINDSIGHT_SETTLED_MARGIN
    {
        -1
    } else {
        0
    }
}

/// Used for the first move index late-move reduction may touch.
///
/// The released search leaves the first three moves of every node unreduced.
const LMR_MIN_SEARCHED: u16 = 3;

/// Used for gating internal iterative reduction at the minimum depth from
/// which it may remove one ply.
pub(super) const IIR_MIN_DEPTH: i32 = 4;

/// Used for gating singular-extension checks at a minimum remaining depth.
pub(super) const SINGULAR_MIN_DEPTH: i32 = 8;

/// Used for bounding how much shallower than the current remaining depth a
/// transposition entry may be while still seeding a singular check.
pub(super) const SINGULAR_TT_DEPTH_MARGIN: i32 = 3;

/// Used for gating conservative `ProbCut` at a minimum remaining depth.
///
/// `ProbCut` is only attempted with at least this much full-width depth left, so
/// the reduced verification search still has meaningful horizon after the
/// [`PROBCUT_REDUCTION`] cut. The value is deliberately more cautious than the
/// depth-3 gate used by Stockfish, Reckless, and Viridithas; conservative v1
/// only prunes where the verification is comparatively trustworthy.
pub(super) const PROBCUT_MIN_DEPTH: i32 = 5;

/// Used for the depth reduction applied to the `ProbCut` verification search.
///
/// The reduced search runs at `depth - PROBCUT_REDUCTION`. With the depth-5 gate
/// this leaves at least one full-width ply. The reduction matches the middle of
/// the reference range (Stockfish reduces by 3-5 depending on `improving`);
/// conservative v1 uses the fixed, deeper reduction of 4.
pub(super) const PROBCUT_REDUCTION: i32 = 4;

/// Result of pruning before the main move loop.
enum PruneOutcome {
    /// An interrupted verification has no usable score.
    Interrupted,
    /// Search the ordinary move list.
    Continue,
    /// Return this score in the caller's window.
    Cutoff(i32),
}

/// Table data that survives the immediate cutoff checks.
struct NodeProbe {
    /// Raw hit, including depth and bound, for singular verification.
    tt_hit: Option<TtHit>,
    /// Score decoded at this ply if the clock permits its use.
    tt_score: Option<i32>,
    /// Current or inherited principal-variation status.
    tt_pv: bool,
    /// Non-cutting tablebase bound for the principal variation.
    tablebase_bound: Option<(Bound, i32)>,
}

/// Used for tightening a static evaluation with a directionally compatible
/// TT score.
///
/// A lower bound is useful only above the evaluator's score, and an upper
/// bound only below it. Exact entries support either direction. The returned
/// value is a pruning estimate rather than a depth-qualified TT cutoff, so
/// mate and tablebase claims must remain outside static pruning.
///
/// # Arguments
///
/// * `static_eval` - clamped static evaluation of the node
/// * `tt_score` - decoded score stored in the transposition table
/// * `bound` - bound type qualifying `tt_score`
///
/// # Returns
///
/// The tightened pruning estimate, or `static_eval` when the stored score
/// cannot help.
pub(super) fn bound_aligned_tt_estimate(static_eval: i32, tt_score: i32, bound: Bound) -> i32 {
    if is_decisive(tt_score) {
        return static_eval;
    }
    match bound {
        Bound::Exact => tt_score,
        Bound::Lower if tt_score > static_eval => tt_score,
        Bound::Upper if tt_score < static_eval => tt_score,
        Bound::Lower | Bound::Upper => static_eval,
    }
}

/// Used for deciding whether a null fail-high needs a verification search.
///
/// A nonzero minimum ply means that an outer verification is already active;
/// nested verification is suppressed until that outer call restores its guard.
///
/// # Arguments
///
/// * `depth` - remaining depth at the null-pruning node
/// * `null_move_pruning_min_ply` - active verification boundary, zero when
///   none
///
/// # Returns
///
/// `true` when the fail-high must be re-searched before it may cut off.
pub(super) fn requires_null_move_verification(
    depth: i32,
    null_move_pruning_min_ply: usize,
) -> bool {
    depth >= NULL_MOVE_VERIFICATION_MIN_DEPTH && null_move_pruning_min_ply == 0
}

/// Used for gating the singular-extension check at one node.
///
/// The check requires a non-root node without an active exclusion, enough
/// remaining depth, a transposition entry deep enough to trust, a lower-bound
/// entry whose stored move failed high, and a score outside the decisive bands.
/// The caller separately requires the stored move itself to be present.
///
/// # Arguments
///
/// * `ply` - distance from the search root
/// * `exclusion_active` - whether this node already excludes a move
/// * `depth` - remaining full-width depth at the node
/// * `tt_depth` - depth recorded by the transposition entry
/// * `bound` - bound type recorded by the transposition entry
/// * `tt_score` - decoded transposition score
///
/// # Returns
///
/// `true` when the node may run a singular verification search.
pub(super) fn singular_trigger_allowed(
    ply: usize,
    exclusion_active: bool,
    depth: i32,
    tt_depth: i32,
    bound: Bound,
    tt_score: i32,
) -> bool {
    ply > 0
        && !exclusion_active
        && depth >= SINGULAR_MIN_DEPTH
        && tt_depth >= depth - SINGULAR_TT_DEPTH_MARGIN
        && bound == Bound::Lower
        && !is_decisive(tt_score)
}

/// Used for gating the conservative `ProbCut` attempt at one node.
///
/// The attempt requires a non-root, non-PV node that is not in check, has no
/// active singular exclusion, retains at least [`PROBCUT_MIN_DEPTH`] of
/// full-width depth, and carries a `beta` outside the decisive bands. The
/// exclusion guard disables `ProbCut` during singular verification alongside
/// reverse futility and null-move pruning.
///
/// # Arguments
///
/// * `ply` - distance from the search root
/// * `pv_node` - whether this node lies on the principal variation
/// * `in_check` - whether the side to move is in check
/// * `exclusion_active` - whether this node already excludes a move
/// * `depth` - remaining full-width depth at the node
/// * `beta` - upper search bound from the moving side's view
///
/// # Returns
///
/// `true` when the node may attempt a `ProbCut` prune.
pub(super) fn probcut_trigger_allowed(
    ply: usize,
    pv_node: bool,
    in_check: bool,
    exclusion_active: bool,
    depth: i32,
    beta: i32,
) -> bool {
    ply > 0
        && !pv_node
        && !in_check
        && !exclusion_active
        && depth >= PROBCUT_MIN_DEPTH
        && !is_decisive(beta)
}

/// Used for computing the descendant ply at which verification may resume
/// null pruning.
///
/// Three quarters of the reduced search depth is protected. The boundary lies
/// strictly beyond the verification root's ply for every bounded input,
/// including a zero reduced depth. Saturating arithmetic returns
/// [`usize::MAX`] for synthetic inputs at the integer limit, where no strictly
/// greater ply is representable.
///
/// # Arguments
///
/// * `ply` - ply of the verification root
/// * `reduced_depth` - reduced depth of the verified null search
///
/// # Returns
///
/// The earliest ply at which descendants may null-prune again.
pub(super) fn null_move_verification_min_ply(ply: usize, reduced_depth: i32) -> usize {
    let reduced_depth = usize::try_from(reduced_depth.max(0)).unwrap_or(0);
    let protected_plies = reduced_depth.saturating_mul(3) / 4;
    ply.saturating_add(protected_plies)
        .max(ply.saturating_add(1))
}

/// Search-window class used by late-move reduction.
///
/// Principal-variation nodes receive one ply less reduction than cut nodes,
/// so the classification directly shapes the reduction formula.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LmrNode {
    /// Used for indicating a node on the current principal variation, or a
    /// null-window node whose position was once searched as one: its own PV
    /// flag or its probed entry's was-PV bit.
    PrincipalVariation,
    /// Used for indicating a null-window node searching for a beta cutoff,
    /// with no principal-variation provenance.
    Cut,
}

/// Tactical class used by late-move reduction.
///
/// Tactical moves are exempt from reduction so captures and promotions always
/// retain their full search depth.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LmrMove {
    /// Used for indicating a non-capture without promotion.
    Quiet,
    /// Used for indicating a capture or promotion that must retain full
    /// depth.
    Tactical,
}

/// Inputs that determine the reduction of one late, already-ordered move.
///
/// The context bundles the node, move, and history signals consumed by
/// [`late_move_reduction_for`] into a single copyable value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct LateMoveReductionContext {
    /// Used for recording the search-window class of the parent node.
    pub(super) node: LmrNode,
    /// Used for recording whether the side to move at the parent is in
    /// check.
    pub(super) in_check: bool,
    /// Used for recording the tactical class of the candidate move.
    pub(super) move_kind: LmrMove,
    /// Used for recording the remaining full search depth at the parent.
    pub(super) depth: i32,
    /// Used for counting the moves already searched at the parent.
    pub(super) searched: u16,
    /// Used for recording whether static evaluation improved over the
    /// same-side ancestor.
    pub(super) improving: bool,
    /// Used for recording the unreduced depth available to the candidate's
    /// child.
    pub(super) child_depth: i32,
}

/// Reduce only late quiet moves outside check, never beyond the child depth.
/// Fetch butterfly and continuation history lazily. Neither can affect an
/// exempt move, which includes the first three moves of every node.
pub(super) fn late_move_reduction_for(
    context: LateMoveReductionContext,
    history: impl FnOnce() -> (i32, i32),
) -> i32 {
    if context.in_check
        || context.move_kind == LmrMove::Tactical
        || context.depth < 3
        || context.searched < LMR_MIN_SEARCHED
    {
        return 0;
    }
    let (history_score, continuation_score) = history();
    let lmr_depth = u8::try_from(context.depth.min(63)).unwrap_or(0);
    let mut reduction = i32::from(lmr_reduction(lmr_depth, context.searched));
    if context.node == LmrNode::PrincipalVariation {
        reduction -= 1;
    }
    if history_score >= context.depth * context.depth {
        reduction -= 1;
    }
    if !context.improving {
        reduction += 1;
    }
    if continuation_score >= CONTINUATION_GOOD {
        reduction -= 1;
    } else if continuation_score <= CONTINUATION_BAD {
        reduction += 1;
    }
    reduction.clamp(0, context.child_depth.max(0))
}

/// Used for testing whether the side to move has non-pawn material for null
/// pruning.
///
/// # Arguments
///
/// * `position` - position whose side to move is inspected
///
/// # Returns
///
/// `true` when the moving side owns at least one knight, bishop, rook, or
/// queen.
fn has_null_move_material(position: &Position) -> bool {
    let color = position.side_to_move();
    [
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
    ]
    .into_iter()
    .any(|kind| position.piece_bitboard(Piece::new(color, kind)) != 0)
}

/// Used for determining whether a main-search node may discard a proven losing capture.
///
/// The move-specific SEE and checking-move tests remain outside this policy:
/// SEE must inspect the parent, while check status is known only after the
/// legal move is made. Root/PV work, check evasions, the first searched move,
/// deeper nodes, and mate-score windows are deliberately protected.
pub(super) fn main_search_losing_capture_pruning_allowed(
    depth: i32,
    ply: usize,
    pv_node: bool,
    in_check: bool,
    searched: u16,
    alpha: i32,
    beta: i32,
) -> bool {
    depth > 0
        && depth <= FUTILITY_MAX_DEPTH
        && ply > 0
        && allows_selective_move_pruning(pv_node, in_check, alpha)
        && searched > 0
        && !is_decisive(beta)
}

/// A PV node, check evasion or decisive lower bound needs the full move set.
fn allows_selective_move_pruning(pv_node: bool, in_check: bool, alpha: i32) -> bool {
    !pv_node && !in_check && !is_decisive(alpha)
}

/// Inputs fixed when a main-search node starts generating legal moves.
// Check, improving, current PV and inherited PV are independent search facts.
#[allow(clippy::struct_excessive_bools)]
struct MoveSearch {
    /// Remaining full-width depth after the node's depth adjustments.
    depth: i32,
    /// Distance from the root, including the slot for search heuristics.
    ply: usize,
    /// Lower window bound before the move loop raises it.
    alpha: i32,
    /// Cutoff bound for this node.
    beta: i32,
    /// Non-cutting WDL bound retained while a PV node searches for a mate.
    tablebase_bound: Option<(Bound, i32)>,
    /// Whether this is a principal-variation node in the current search.
    pv_node: bool,
    /// Whether this node has principal-variation status for reductions.
    tt_pv: bool,
    /// Whether the moving side must evade a check at this node.
    in_check: bool,
    /// Raw move encoding to skip during singular verification, or `NO_MOVE`.
    excluded: u16,
    /// Rule-50-adjusted key used for this node's transposition record.
    tt_key: u64,
    /// Decoded transposition move used only for ordering and extension.
    tt_move: Option<Move>,
    /// Corrected stand-alone evaluation, or `NO_STATIC_SCORE` in check.
    static_eval: i32,
    /// Position-dependent keys shared by evaluation and correction updates.
    correction_keys: [u64; CORRECTION_TABLES],
    /// Whether the moving side's static score has improved since its last turn.
    improving: bool,
    /// Attack sets traced while scoring this node's moves.
    ordering_threats: Option<LesserThreats>,
    /// Magnitude of the static correction for the optional LMR census.
    #[cfg(janus_search_stats)]
    lmr_correction_cp: u32,
}

/// Geometry computed at most once while pruning one node's quiet moves.
#[derive(Default)]
struct QuietGeometry {
    /// Checking destinations by piece kind.
    checks: Option<CheckSquares>,
    /// All enemy attacks before vacating the move's origin.
    threats: Option<QuietThreats>,
}

/// A skipped quiet can still establish a better fail-low bound.
enum QuietPrune {
    /// Play the move.
    Search,
    /// Skip without changing the best score.
    Skip,
    /// Skip and raise a non-decisive score to at least this estimate.
    Futility(i32),
}

/// Parent state for an ordered move that has passed quiet pruning.
#[derive(Clone, Copy)]
struct Candidate {
    /// Lower bound after any preceding moves.
    alpha: i32,
    /// Number of completed siblings.
    searched: u16,
    /// Whether this move captures material.
    is_capture: bool,
    /// Extra depth for the transposition move if it is singular.
    singular_extension: i32,
}

/// A candidate can still fail the losing-capture check after being played.
enum CandidateResult {
    /// No child search took place.
    Pruned,
    /// The child finished. Carry the history inputs from the move record
    /// so the parent never has to look up the mover or victim again.
    Scored {
        score: i32,
        target: u16,
        victim: Option<PieceKind>,
    },
}

impl<E: SearchEvaluator> SearchContext<'_, E> {
    /// Used for searching a position with negamax alpha-beta and selective
    /// pruning.
    ///
    /// Returns `None` when a hard resource limit interrupts the subtree before
    /// it produces a usable bound. Mate scores are encoded relative to `ply`.
    /// Cancellation is separate from every numeric score, including draw zero.
    /// Child moves and null moves are unmade before propagating `None`; bounds
    /// already stored by completed descendants remain in the table.
    ///
    /// # Arguments
    ///
    /// * `position` - position to search, restored before returning
    /// * `depth` - remaining full-width depth in plies
    /// * `window` - alpha and beta from the moving side's view
    /// * `ply` - distance from the search root
    /// * `pv_node` - whether this node lies on the principal variation
    /// * `null_node` - whether the parent made a null move
    ///
    /// # Returns
    ///
    /// The node's negamax score, or `None` when the search was interrupted.
    ///
    pub(super) fn negamax(
        &mut self,
        position: &mut Position,
        mut depth: i32,
        window: (i32, i32),
        ply: usize,
        pv_node: bool,
        null_node: bool,
    ) -> Option<i32> {
        if !self.enter_node(ply) {
            return None;
        }
        if ply + 2 >= MAX_SEARCH_PLY {
            return Some(self.ply_limit_score(position, ply, null_node));
        }
        self.pv[ply].clear();

        let alpha = window.0.max(-MATE_SCORE + ply_i32(ply));
        let beta = window.1.min(MATE_SCORE - ply_i32(ply) - 1);
        if alpha >= beta {
            return Some(alpha);
        }
        #[cfg(janus_search_stats)]
        search_stats::record_main_node();

        // This node has already been counted and its mate window clipped.
        // Quiescence owns the repetition check and gives mate priority.
        if depth <= 0 {
            return self.quiescence_node(position, alpha, beta, ply, 0, null_node);
        }

        let repetition_key = position.key();
        self.path_keys[ply] = repetition_key;
        // The root itself is never adjudicated. A threefold or fifty-move
        // draw must be claimed, and an engine asked to move from one still
        // owes its best move (JAN-UCI-006); every node below the root keeps
        // the full rule, including repetitions of the game history.
        if ply > 0 && !null_node && self.is_search_draw(position, ply, repetition_key) {
            // Only mate overrides the draw. Outside check even stalemate
            // has the same score, so no move list is needed.
            let mut checks = position.check_info();
            if checks.in_check() && !checks.has_legal_move() {
                return Some(terminal_score(true, ply_u16(ply)));
            }
            return Some(0);
        }

        let tt_key = self.transposition_key(position, repetition_key);
        let NodeProbe {
            tt_hit,
            tt_score,
            tt_pv,
            tablebase_bound,
        } = match self.probe_node(position, depth, (alpha, beta), ply, pv_node, tt_key) {
            ControlFlow::Break(score) => return Some(score),
            ControlFlow::Continue(probe) => probe,
        };
        let excluded = self.excluded_moves[ply];
        let tt_move = tt_hit.and_then(|hit| hit.payload.best_move());
        let in_check = position.in_check_cached();
        // Correction keys are structural, so they are derived once per node
        // and reused by both the static-evaluation read below and the
        // end-of-node update. A checked node has no static evaluation and can
        // neither read nor teach the tables.
        let correction_keys = if in_check {
            [0; CORRECTION_TABLES]
        } else {
            position.structure_keys()
        };
        let evaluation = if in_check {
            (NO_STATIC_SCORE, NO_STATIC_SCORE)
        } else {
            let raw = self.static_score_with_key(position, repetition_key, ply);
            let corrected = self.apply_correction(raw, position.side_to_move(), correction_keys);
            (corrected, raw)
        };
        let static_eval = evaluation.0;
        self.static_evals[ply] = static_eval;
        #[cfg(janus_search_stats)]
        let lmr_correction_cp = static_eval.abs_diff(evaluation.1);
        if ply > 0 && excluded == NO_MOVE {
            depth += hindsight_depth_change(
                self.child_reductions[ply - 1],
                depth,
                static_eval,
                self.static_evals[ply - 1],
            );
        }
        let improving = self.is_improving(ply, static_eval);
        let mut node = MoveSearch {
            depth,
            ply,
            alpha,
            beta,
            tablebase_bound,
            pv_node,
            tt_pv,
            in_check,
            excluded,
            tt_key,
            tt_move,
            static_eval,
            correction_keys,
            ordering_threats: None,
            improving,
            #[cfg(janus_search_stats)]
            lmr_correction_cp,
        };
        match self.prune_before_moves(position, &node, null_node, tt_hit, tt_score) {
            PruneOutcome::Interrupted => return None,
            PruneOutcome::Cutoff(score) => return Some(score),
            PruneOutcome::Continue => {}
        }

        // A restricted root withholds its TT bound. The missing move there
        // says nothing about search depth, which the root driver reports.
        if depth >= IIR_MIN_DEPTH
            && !in_check
            && tt_move.is_none()
            && (ply > 0 || self.root_moves.is_none())
        {
            node.depth -= 1;
        }

        self.generate_and_search_moves(position, &mut node, tt_hit, tt_score)
    }

    /// Check the transposition table and Syzygy before evaluating the position.
    #[inline]
    fn probe_node(
        &mut self,
        position: &mut Position,
        depth: i32,
        window: (i32, i32),
        ply: usize,
        pv_node: bool,
        tt_key: u64,
    ) -> ControlFlow<i32, NodeProbe> {
        let (alpha, beta) = window;
        let mut tablebase_bound = None;
        // A non-sentinel slot marks this node as the root of an active
        // singular verification: the stored move is skipped, and the TT
        // cutoff, Syzygy probe, TT store, and static-pruning shortcuts below
        // stay disabled so the verification measures the remaining moves.
        let exclusion_active = self.excluded_moves[ply] != NO_MOVE;
        let tt_hit = self.table.probe(tt_key);
        let tt_score =
            tt_hit.and_then(|hit| self.transposition_score(position, hit.payload.score(), ply));
        // A node that is, or once was, on the principal variation. Such a node
        // is reduced like a PV node and exempt from reverse futility even when
        // it is searched with a null window.
        let tt_pv = if exclusion_active {
            self.tt_pvs[ply]
        } else {
            pv_node || tt_hit.is_some_and(|hit| hit.payload.was_pv())
        };
        self.tt_pvs[ply] = tt_pv;
        if ply > 0 && !exclusion_active {
            if let Some((hit, score)) = tt_hit
                .zip(tt_score)
                .filter(|(hit, _)| i32::from(hit.payload.depth()) >= depth)
            {
                if cuts_window(hit.payload.bound(), score, alpha, beta) {
                    if score >= beta {
                        if let Some(mv) = hit.payload.best_move() {
                            self.update_tt_cutoff_history(position, mv, depth, ply);
                        }
                    }
                    return ControlFlow::Break(score);
                }
            }

            // Step 6: Syzygy tablebase probe. Runs only away from the root and
            // only outside an active singular verification (the enclosing
            // `!exclusion_active` guard keeps the probe from deciding the
            // verification node), and only when the position is inside the
            // probe gates; with no tablebases configured this is a no-op.
            if let Some((bound, score)) = self.tablebase_bound(position, depth, ply) {
                if cuts_window(bound, score, alpha, beta) {
                    self.store_tablebase_bound(tt_key, depth, ply, bound, score);
                    return ControlFlow::Break(score);
                }
                if pv_node {
                    tablebase_bound = Some((bound, score));
                }
            }
        }

        ControlFlow::Continue(NodeProbe {
            tt_hit,
            tt_score,
            tt_pv,
            tablebase_bound,
        })
    }

    /// Try reverse futility, null move and `ProbCut` before reducing depth.
    #[inline]
    fn prune_before_moves(
        &mut self,
        position: &mut Position,
        node: &MoveSearch,
        null_node: bool,
        tt_hit: Option<TtHit>,
        tt_score: Option<i32>,
    ) -> PruneOutcome {
        let MoveSearch {
            depth,
            ply,
            beta,
            pv_node,
            in_check,
            excluded,
            static_eval,
            tt_pv,
            improving,
            ..
        } = *node;
        let exclusion_active = excluded != NO_MOVE;
        let estimated_eval = tt_hit.zip(tt_score).map_or(static_eval, |(hit, score)| {
            bound_aligned_tt_estimate(static_eval, score, hit.payload.bound())
        });

        if !pv_node && !in_check && !exclusion_active {
            if depth <= REVERSE_FUTILITY_MAX_DEPTH
                && !tt_pv
                && !is_decisive(beta)
                && estimated_eval - REVERSE_FUTILITY_MARGIN * (depth - i32::from(improving)) >= beta
            {
                // This cutoff precedes move generation. A high evaluation
                // cannot distinguish a winning position from stalemate.
                return PruneOutcome::Cutoff(if position.has_legal_move() {
                    estimated_eval
                } else {
                    0
                });
            }

            if !null_node
                && depth >= NULL_MOVE_MIN_DEPTH
                && ply >= self.null_move_pruning_min_ply
                && estimated_eval >= beta
                && has_null_move_material(position)
            {
                // Even a side with a non-pawn piece can be stalemated.
                if !position.has_legal_move() {
                    return PruneOutcome::Cutoff(0);
                }
                let reduction = i32::from(null_move_reduction(
                    u8::try_from(depth.min(63)).unwrap_or(0),
                    estimated_eval,
                    beta,
                ));
                let reduced_depth = (depth - 1 - reduction).max(0);
                #[allow(clippy::expect_used)] // Invariant: A non-check node accepts a null move.
                let undo = position
                    .make_null()
                    .expect("a non-check node accepts a null move");
                if self.incremental_evaluator {
                    self.evaluator.null_move_played(ply + 1);
                }
                self.path_context[ply + 1] = NO_CONTINUATION;
                self.first_quiet_predecessor[ply + 1] = false;
                let previous_repetition_boundary = self.repetition_null_boundary;
                self.repetition_null_boundary = ply + 1;
                let score = self
                    .negamax(
                        position,
                        reduced_depth,
                        (-beta, -beta + 1),
                        ply + 1,
                        false,
                        true,
                    )
                    .map(|value| -value);
                self.repetition_null_boundary = previous_repetition_boundary;
                position.unmake_null(undo);
                let Some(score) = score else {
                    return PruneOutcome::Interrupted;
                };
                if score >= beta && !is_decisive(score) {
                    if !requires_null_move_verification(depth, self.null_move_pruning_min_ply) {
                        return PruneOutcome::Cutoff(score);
                    }
                    match self.verify_null_move(position, reduced_depth, beta, ply) {
                        Some(true) => return PruneOutcome::Cutoff(score),
                        Some(false) => {}
                        None => return PruneOutcome::Interrupted,
                    }
                }
            }
        }

        if probcut_trigger_allowed(ply, pv_node, in_check, exclusion_active, depth, beta) {
            return self.probcut(position, node, tt_score);
        }
        PruneOutcome::Continue
    }

    /// Prepare a scored list only for nodes that survive pruning.
    fn generate_and_search_moves(
        &mut self,
        position: &mut Position,
        node: &mut MoveSearch,
        tt_hit: Option<TtHit>,
        tt_score: Option<i32>,
    ) -> Option<i32> {
        let MoveSearch { ply, tt_move, .. } = *node;
        // Same-ply singular verification may borrow its own row while this
        // node holds its ordered list. Restore the enclosing row on every exit.
        #[cfg(janus_search_stats)]
        search_stats::record_movegen_node();
        let mut moves = std::mem::take(&mut self.move_scratch[ply]);
        let mut checks = position.check_info();
        if ply == 0 {
            if let Some(root_moves) = &self.root_moves {
                moves.clear();
                moves.extend_from_slice(root_moves);
            } else {
                checks.legal_moves_into(&mut moves);
            }
        } else {
            checks.legal_moves_into(&mut moves);
        }
        let mut ordered = std::mem::take(&mut self.order_scratch[ply]);
        node.ordering_threats = self.score_moves(position, &moves, tt_move, ply, &mut ordered);
        self.move_scratch[ply] = moves;
        let result = self.search_generated_moves(position, &mut ordered, node, tt_hit, tt_score);
        self.order_scratch[ply] = ordered;
        result
    }

    /// Runs same-ply singular verification before
    /// borrowing the history buffers for the full move search.
    fn search_generated_moves(
        &mut self,
        position: &mut Position,
        moves: &mut [OrderedMove],
        node: &MoveSearch,
        tt_hit: Option<TtHit>,
        tt_score: Option<i32>,
    ) -> Option<i32> {
        let MoveSearch {
            ply,
            in_check,
            tt_move,
            excluded,
            depth,
            beta,
            pv_node,
            ..
        } = *node;
        let exclusion_active = excluded != NO_MOVE;
        if moves.is_empty() {
            return Some(terminal_score(in_check, ply_u16(ply)));
        }

        let mut singular_extension = 0;
        if let (Some(hit), Some(mv), Some(score)) = (tt_hit, tt_move, tt_score) {
            if singular_trigger_allowed(
                ply,
                exclusion_active,
                depth,
                i32::from(hit.payload.depth()),
                hit.payload.bound(),
                score,
            ) {
                let singular_beta = score - SINGULAR_MARGIN * depth / 64;
                let value =
                    self.singular_verification_value(position, depth, ply, mv, singular_beta)?;
                // Multi-cut: even with the stored move excluded the remaining
                // moves reach beta, so at least two moves fail high and the
                // node fails high immediately, without searching any move and
                // without storing a transposition bound for the full move
                // set. Mate and tablebase values stay excluded because the
                // verification searched a reduced depth.
                // An excluded-move search cannot override the full node's WDL verdict.
                if node.tablebase_bound.is_none() && value >= beta && !is_decisive(value) {
                    return Some(value);
                }
                if value < singular_beta {
                    singular_extension = if pv_node { 1 } else { 2 };
                }
            }
        }

        let mut tried_quiets = std::mem::take(&mut self.quiet_scratch[ply]);
        let mut tried_captures = std::mem::take(&mut self.capture_scratch[ply]);
        tried_quiets.clear();
        tried_captures.clear();
        let result = self.search_ordered_moves(
            position,
            moves,
            node,
            singular_extension,
            &mut tried_quiets,
            &mut tried_captures,
        );
        self.quiet_scratch[ply] = tried_quiets;
        self.capture_scratch[ply] = tried_captures;
        result
    }

    /// After at least one move, try cheaper pruning rules before a quiet exchange.
    #[inline]
    fn quiet_prune_decision(
        &mut self,
        position: &Position,
        node: &MoveSearch,
        mv: Move,
        alpha: i32,
        searched: u16,
        geometry: &mut QuietGeometry,
    ) -> QuietPrune {
        let MoveSearch {
            pv_node,
            in_check,
            ply,
            depth,
            static_eval,
            ..
        } = *node;
        if !allows_selective_move_pruning(pv_node, in_check, alpha) || self.is_killer(ply, mv) {
            return QuietPrune::Search;
        }
        debug_assert!(searched > 0);
        debug_assert_ne!(static_eval, NO_STATIC_SCORE);
        let bound = static_eval + FUTILITY_MARGIN * depth;
        let below_alpha = bound <= alpha;
        let futility_margin_met = below_alpha && depth <= FUTILITY_MAX_DEPTH;
        // A direct check bypasses shallow futility. The remaining rules
        // still apply, including the move-count limit.
        if futility_margin_met
            && !position.piece_at(mv.from()).is_some_and(|moving| {
                geometry
                    .checks
                    .get_or_insert_with(|| CheckSquares::new(position, moving.color))
                    .gives_direct_check(mv, moving.kind)
            })
        {
            return QuietPrune::Futility(bound);
        }
        if below_alpha
            && depth <= LATE_MOVE_PRUNING_MAX_DEPTH
            && searched >= late_move_prune_threshold(u8::try_from(depth.max(0)).unwrap_or(u8::MAX))
            && self.history[history_index(mv)] <= depth * depth
        {
            return QuietPrune::Skip;
        }
        if depth > 0
            && depth <= QUIET_SEE_PRUNE_MAX_DEPTH
            && geometry
                .threats
                .get_or_insert_with(|| QuietThreats::new(position, node.ordering_threats))
                .below(position, mv, -QUIET_SEE_PRUNE_MARGIN * depth * depth)
        {
            return QuietPrune::Skip;
        }
        #[cfg(test)]
        if futility_margin_met {
            self.quiet_check_futility_exemptions =
                self.quiet_check_futility_exemptions.saturating_add(1);
        }
        QuietPrune::Search
    }

    /// Search the surviving moves and commit the completed node's bound.
    fn search_ordered_moves(
        &mut self,
        position: &mut Position,
        moves: &mut [OrderedMove],
        node: &MoveSearch,
        singular_extension: i32,
        tried_quiets: &mut Vec<u16>,
        tried_captures: &mut Vec<usize>,
    ) -> Option<i32> {
        let ply = node.ply;
        let exclusion_active = node.excluded != NO_MOVE;
        let mut alpha = match node.tablebase_bound {
            Some((Bound::Lower, floor)) => node.alpha.max(floor),
            _ => node.alpha,
        };
        let mut best_score = -INFINITY;
        let mut best_move = None;
        let mut best_capture = None;
        let mut searched = 0_u16;
        let mut geometry = QuietGeometry::default();
        for entry in OrderedMove::best_first(moves) {
            let mv = entry.mv;
            if exclusion_active && mv.raw() == node.excluded {
                continue;
            }
            let is_capture = entry.exchange.is_capture(position, mv);
            let tactical = is_capture || mv.promotion().is_some();
            if !tactical && searched > 0 {
                match self.quiet_prune_decision(position, node, mv, alpha, searched, &mut geometry)
                {
                    QuietPrune::Futility(bound) => {
                        if !is_decisive(best_score) {
                            best_score = best_score.max(bound);
                        }
                        continue;
                    }
                    QuietPrune::Skip => continue,
                    QuietPrune::Search => {}
                }
            }
            let candidate = Candidate {
                alpha,
                searched,
                is_capture,
                singular_extension,
            };
            let CandidateResult::Scored {
                score,
                target,
                victim,
            } = self.search_candidate(position, node, entry, candidate)?
            else {
                continue;
            };
            let quiet_target = (!tactical).then_some(target);
            if let Some(target) = quiet_target {
                tried_quiets.push(target);
            }
            let capture_index = victim.map(|kind| capture_bucket(target, kind));
            if let Some(index) = capture_index {
                if tried_captures.len() < MAX_TRIED_CAPTURES && !tried_captures.contains(&index) {
                    tried_captures.push(index);
                }
            }
            searched = searched.saturating_add(1);

            // The previous iteration's move is ordered first and is the only
            // baseline a partial improvement can honestly be measured against,
            // because it is the one alternative searched at this same depth.
            if ply == 0 && self.root_previous_best == Some(mv) {
                self.root_previous_best_score = Some(score);
            }
            if score > best_score {
                best_score = score;
                best_move = Some(mv);
                best_capture = capture_index;
            }
            if score > alpha {
                alpha = score;
                self.update_pv(ply, mv);
                // The root verdict for this move is now proven inside the
                // aspiration window: only a later root move can displace it,
                // and if the budget expires before one does, the driver may
                // keep it instead of discarding the whole iteration.
                if ply == 0 {
                    self.partial_root = Some((mv, score));
                }
            }
            if alpha >= node.beta {
                #[cfg(janus_search_stats)]
                search_stats::record_cutoff(searched, node.tt_move.is_some(), !tactical);
                if !tactical {
                    self.record_killer(ply, mv);
                    self.update_history(mv, node.depth);
                    self.update_continuation(ply, quiet_target, tried_quiets, node.depth);
                }
                break;
            }
        }

        // A verification root whose only candidate was the excluded move has
        // no searched alternative: fail low at alpha so the singular check
        // treats the forced transposition move as clearly best.
        if exclusion_active && searched == 0 {
            return Some(alpha);
        }
        Some(self.finish_moves(
            position,
            node,
            best_move,
            best_score,
            best_capture,
            tried_captures,
        ))
    }

    /// Enforce tablebase bounds before committing history and a search score.
    fn finish_moves(
        &mut self,
        position: &Position,
        node: &MoveSearch,
        best_move: Option<Move>,
        best_score: i32,
        best_capture: Option<usize>,
        tried_captures: &[usize],
    ) -> i32 {
        let MoveSearch { ply, depth, .. } = *node;
        if let Some((bound, score)) = node.tablebase_bound {
            if (bound == Bound::Lower && best_score <= score)
                || (bound == Bound::Upper && best_score >= score)
            {
                // Only WDL establishes this value. A move searched against the
                // raised alpha need not prove a win, even on a fail-low tie.
                self.pv[ply].clear();
                self.store_tablebase_bound(node.tt_key, depth, ply, bound, score);
                return score;
            }
        }
        if best_score > node.alpha {
            self.update_capture_history(best_capture, tried_captures, depth);
        }
        #[allow(clippy::expect_used)] // Invariant: Nonterminal node searched at least one move.
        let best_move = best_move.expect("nonterminal node searched at least one move");
        self.store_completed_node(position, node, best_move, best_score);
        best_score
    }

    /// Apply a candidate, check for a losing non-checking capture, and
    /// restore the board even when the child is interrupted.
    #[inline]
    fn search_candidate(
        &mut self,
        position: &mut Position,
        node: &MoveSearch,
        entry: &OrderedMove,
        candidate: Candidate,
    ) -> Option<CandidateResult> {
        let MoveSearch {
            depth,
            ply,
            pv_node,
            in_check,
            beta,
            ..
        } = *node;
        let Candidate {
            is_capture,
            searched,
            alpha,
            singular_extension,
        } = candidate;
        let mv = entry.mv;
        let tactical = is_capture || mv.promotion().is_some();
        let prune_losing_capture = is_capture
            && main_search_losing_capture_pruning_allowed(
                depth, ply, pv_node, in_check, searched, alpha, beta,
            )
            && entry.exchange.is_losing(position, mv);
        #[allow(clippy::expect_used)] // Invariant: Legal generator emitted an applicable move.
        let undo = position
            .make_move(mv)
            .expect("legal generator emitted an applicable move");
        let gives_check = position.in_check_cached();
        if prune_losing_capture && !gives_check {
            position.unmake_move(mv, undo);
            #[cfg(test)]
            {
                self.losing_capture_prunes = self.losing_capture_prunes.saturating_add(1);
            }
            return Some(CandidateResult::Pruned);
        }
        if self.incremental_evaluator {
            self.evaluator.move_played(position, mv, undo, ply + 1);
        }
        let target = piece_square_target(undo.moved_piece(), mv);
        let victim = undo.captured().map(|(piece, _)| piece.kind);
        debug_assert_eq!(is_capture, victim.is_some());
        self.path_context[ply + 1] = target;
        self.first_quiet_predecessor[ply + 1] = !tactical && searched == 0;
        if ply == 0 {
            self.note_root_move(mv, searched);
        }
        let singular = if Some(mv) == node.tt_move {
            singular_extension
        } else {
            0
        };
        let extension = (i32::from(gives_check) + singular).min(2);
        let child_depth = depth - 1 + extension;
        let reduction = late_move_reduction_for(
            LateMoveReductionContext {
                node: if pv_node || node.tt_pv {
                    LmrNode::PrincipalVariation
                } else {
                    LmrNode::Cut
                },
                in_check,
                move_kind: if tactical {
                    LmrMove::Tactical
                } else {
                    LmrMove::Quiet
                },
                depth,
                searched,
                improving: node.improving,
                child_depth,
            },
            || {
                (
                    self.history[history_index(mv)],
                    self.continuation_score(ply, target),
                )
            },
        );
        let score = self.search_child(position, node, alpha, searched, child_depth, reduction);
        position.unmake_move(mv, undo);
        score.map(|score| CandidateResult::Scored {
            score,
            target,
            victim,
        })
    }

    /// Publishes the bound and any valid correction-history sample only
    /// after the full move loop has produced a usable score.
    fn store_completed_node(
        &mut self,
        position: &Position,
        node: &MoveSearch,
        best_move: Move,
        best_score: i32,
    ) {
        let MoveSearch {
            depth,
            ply,
            alpha: alpha_original,
            beta,
            tt_pv,
            in_check,
            excluded,
            tt_key,
            static_eval,
            correction_keys,
            ..
        } = *node;
        let exclusion_active = excluded != NO_MOVE;
        let bound = if best_score <= alpha_original {
            Bound::Upper
        } else if best_score >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        // A restricted root score is not a valid bound for the unrestricted
        // position, and a verification score under an active exclusion is not
        // a bound for the full move set. Child entries remain reusable because
        // only ply zero is filtered and only this ply excludes a move.
        if !exclusion_active && (ply > 0 || self.root_moves.is_none()) {
            let payload = TtPayload::new(
                depth_u16(depth),
                score_to_tt(best_score, ply_u16(ply)),
                bound,
                best_move.raw(),
            )
            .with_pv(tt_pv);
            self.table.store(tt_key, payload, self.generation);
            // An exact score comes only from a principal-variation node. Its
            // move is what a reported line is continued with, so it is also
            // kept where helpers' stores cannot evict it (`JAN-UCI-035`),
            // together with the moves the node's line went on with, so one
            // surviving entry carries the whole tail (`JAN-UCI-035B`). The
            // best move raised alpha here, so the line starts with it.
            if bound == Bound::Exact {
                let continuation = match self.pv[ply].split_first() {
                    Some((&first, rest)) if first == best_move => rest,
                    _ => &[],
                };
                self.table
                    .store_line(tt_key, payload, continuation, self.generation);
            }
        }
        // Step 15: correction history. The residual between what the search
        // proved and what the evaluator claimed is evidence about this pawn
        // structure rather than about this node, so it is recorded for later
        // static evaluations that share the structure.
        if Self::correction_update_allowed(
            in_check,
            exclusion_active,
            best_move,
            best_score,
            static_eval,
            bound,
            depth,
            position,
        ) {
            self.update_correction_history(
                position.side_to_move(),
                correction_keys,
                depth,
                best_score - static_eval,
            );
        }
    }

    /// Searches the applied child. Later moves start with a reduced null
    /// window and are re-searched only when the existing bounds warrant it.
    /// The caller owns the undo even when this method reports interruption.
    fn search_child(
        &mut self,
        position: &mut Position,
        node: &MoveSearch,
        alpha: i32,
        searched: u16,
        child_depth: i32,
        reduction: i32,
    ) -> Option<i32> {
        let MoveSearch {
            ply,
            beta,
            pv_node,
            #[cfg(janus_search_stats)]
            lmr_correction_cp,
            ..
        } = *node;
        if searched == 0 {
            return self
                .negamax(
                    position,
                    child_depth,
                    (-beta, -alpha),
                    ply + 1,
                    pv_node,
                    false,
                )
                .map(|value| -value);
        }
        // A zero-depth reduced probe enters quiescence.
        let reduced_depth = (child_depth - reduction).max(0);
        #[cfg(janus_search_stats)]
        let actual_reduction = child_depth.saturating_sub(reduced_depth);
        #[cfg(janus_search_stats)]
        let actual_shallower = actual_reduction > 0;
        #[cfg(janus_search_stats)]
        let probe_alpha = alpha;
        #[cfg(janus_search_stats)]
        if actual_shallower {
            search_stats::record_lmr_attempt(lmr_correction_cp);
        }
        self.child_reductions[ply] = child_depth - reduced_depth;
        let mut candidate = self
            .negamax(
                position,
                reduced_depth,
                (-alpha - 1, -alpha),
                ply + 1,
                false,
                false,
            )
            .map(|value| -value);
        self.child_reductions[ply] = 0;
        #[cfg(janus_search_stats)]
        if actual_shallower && candidate.is_none() {
            search_stats::record_lmr_correction(
                lmr_correction_cp,
                search_stats::LmrCorrectionOutcome::InterruptedReduced,
            );
        }
        if let Some(value) = candidate {
            // The floor can swallow a reduction entirely; re-searching
            // an identical subtree would be pure waste, so the guard
            // tests that the probe was actually shallower.
            if reduction > 0 && reduced_depth < child_depth && value > alpha {
                candidate = self
                    .negamax(
                        position,
                        child_depth,
                        (-alpha - 1, -alpha),
                        ply + 1,
                        false,
                        false,
                    )
                    .map(|full| -full);
                #[cfg(janus_search_stats)]
                search_stats::record_lmr_correction(
                    lmr_correction_cp,
                    match candidate {
                        None => search_stats::LmrCorrectionOutcome::InterruptedFull,
                        Some(full) if full > probe_alpha => {
                            search_stats::LmrCorrectionOutcome::Confirmed
                        }
                        Some(_) => search_stats::LmrCorrectionOutcome::Reversed,
                    },
                );
            }
            #[cfg(janus_search_stats)]
            if actual_shallower && value <= probe_alpha {
                search_stats::record_lmr_correction(
                    lmr_correction_cp,
                    search_stats::LmrCorrectionOutcome::Held,
                );
            }
        }
        if let Some(value) = candidate {
            if value > alpha && value < beta {
                candidate = self
                    .negamax(position, child_depth, (-beta, -alpha), ply + 1, true, false)
                    .map(|full| -full);
            }
        }
        candidate
    }

    /// Used for re-searching a deep null fail-high with nearby null pruning
    /// disabled.
    ///
    /// The original position is searched at the same reduced depth and through
    /// the same null window used to establish the cutoff. The guard is restored
    /// before this method propagates cancellation, so a stopped verification
    /// cannot leave later work in a partially disabled state.
    ///
    /// # Arguments
    ///
    /// * `position` - original position whose null fail-high is re-checked
    /// * `reduced_depth` - depth of the null search that produced the cutoff
    /// * `beta` - bound the verification must reach to confirm the cutoff
    /// * `ply` - distance from the search root
    ///
    /// # Returns
    ///
    /// `Some(true)` when the cutoff is confirmed, `Some(false)` when it is
    /// rejected, or `None` when the verification was interrupted.
    pub(super) fn verify_null_move(
        &mut self,
        position: &mut Position,
        reduced_depth: i32,
        beta: i32,
        ply: usize,
    ) -> Option<bool> {
        debug_assert_eq!(self.null_move_pruning_min_ply, 0);
        let previous_min_ply = self.null_move_pruning_min_ply;
        self.null_move_pruning_min_ply = null_move_verification_min_ply(ply, reduced_depth);
        #[cfg(test)]
        {
            self.null_move_verifications = self.null_move_verifications.saturating_add(1);
        }

        let verification =
            self.negamax(position, reduced_depth, (beta - 1, beta), ply, false, false);
        self.null_move_pruning_min_ply = previous_min_ply;
        verification.map(|value| value >= beta)
    }

    /// Used for measuring how the moves other than the transposition move
    /// compare against the singular verification bound at this node.
    ///
    /// The same position is re-searched at the same ply with the stored move
    /// excluded, through the null window `[singular_beta - 1, singular_beta]`
    /// at depth `(depth - 1) / 2`. A value below `singular_beta` proves that
    /// every alternative is clearly worse, so the stored move deserves one
    /// extra ply; a value at or above the caller's beta instead supports a
    /// multi-cut fail high. The exclusion slot is restored before this method
    /// propagates cancellation, so a stopped verification cannot leave later
    /// work at this ply excluded.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose transposition move is tested
    /// * `depth` - remaining full-width depth at the node
    /// * `ply` - distance from the search root
    /// * `tt_move` - stored transposition move to exclude
    /// * `singular_beta` - verification bound
    ///   `tt_score - SINGULAR_MARGIN * depth / 64`
    ///
    /// # Returns
    ///
    /// `Some(value)` with the verification search value, or `None` when the
    /// verification was interrupted.
    pub(super) fn singular_verification_value(
        &mut self,
        position: &mut Position,
        depth: i32,
        ply: usize,
        tt_move: Move,
        singular_beta: i32,
    ) -> Option<i32> {
        debug_assert_eq!(self.excluded_moves[ply], NO_MOVE);
        let verification_depth = (depth - 1) / 2;
        let previous_excluded = self.excluded_moves[ply];
        self.excluded_moves[ply] = tt_move.raw();
        #[cfg(test)]
        {
            self.singular_verifications = self.singular_verifications.saturating_add(1);
        }

        // The parent is still iterating its ordered moves. A deeper ply
        // can verify another exclusion while this one is active.
        std::mem::swap(
            &mut self.order_scratch[ply],
            &mut self.verification_scratch[ply],
        );
        let verification = self.negamax(
            position,
            verification_depth,
            (singular_beta - 1, singular_beta),
            ply,
            false,
            false,
        );
        std::mem::swap(
            &mut self.order_scratch[ply],
            &mut self.verification_scratch[ply],
        );
        self.excluded_moves[ply] = previous_excluded;
        verification
    }

    /// Used for attempting a conservative `ProbCut` prune at one node.
    ///
    /// When a good tactical move (a capture or promotion whose static exchange
    /// evaluation plausibly reaches `probcut_beta = beta + margin(PROBCUT_MARGIN)`,
    /// which is `beta + 135` at the released 75 per cent scale)
    /// survives a reduced zero-window verification at that raised bound, the
    /// node almost certainly fails high and can be pruned without the full-width
    /// move loop. Each candidate is first checked with a quiescence search at the
    /// raised bound; only if that holds is the reduced
    /// `depth - PROBCUT_REDUCTION` search run, exactly as the reference engines
    /// (Stockfish, Reckless, Viridithas) sequence the two searches.
    ///
    /// A confirmed cutoff stores a lower-bound transposition entry keyed to the
    /// verification depth, mirroring the references, and returns the value mapped
    /// back into the caller's window as `value - (probcut_beta - beta)`, which is
    /// a sound lower bound at least `beta`. A cutoff needs an ordinary score because
    /// the reduced search cannot establish a decisive result at full depth.
    ///
    /// The caller guarantees the node is eligible (non-PV, not in check, no
    /// active singular exclusion, deep enough, and a `beta` outside the decisive
    /// bands) via [`probcut_trigger_allowed`]. A transposition score already below
    /// `probcut_beta` suppresses the attempt, since the node is unlikely to reach
    /// the raised bound.
    ///
    /// # Arguments
    ///
    /// * `position` - position to probe, restored before returning
    /// * `node` - full-depth node before internal iterative reduction
    /// * `tt_score` - decoded transposition score, if any
    fn probcut(
        &mut self,
        position: &mut Position,
        node: &MoveSearch,
        tt_score: Option<i32>,
    ) -> PruneOutcome {
        let MoveSearch {
            beta,
            ply,
            static_eval,
            tt_move,
            ..
        } = *node;
        debug_assert_ne!(static_eval, NO_STATIC_SCORE);
        let probcut_beta = beta + PROBCUT_MARGIN;
        // A trusted transposition score below the raised bound means the node is
        // unlikely to reach probcut_beta, so skip the attempt entirely.
        if tt_score.is_some_and(|score| score < probcut_beta) {
            return PruneOutcome::Continue;
        }
        let mut moves = std::mem::take(&mut self.move_scratch[ply]);
        let mut ordered = std::mem::take(&mut self.order_scratch[ply]);
        position.legal_tactical_moves_into(&mut moves);
        self.order_moves(position, &moves, tt_move, ply, &mut ordered);
        self.move_scratch[ply] = moves;
        let outcome = self.search_probcut_candidates(position, node, &ordered);
        self.order_scratch[ply] = ordered;
        outcome
    }

    /// Searches the ordered tactical list to confirm a `ProbCut` bound.
    fn search_probcut_candidates(
        &mut self,
        position: &mut Position,
        node: &MoveSearch,
        candidates: &[OrderedMove],
    ) -> PruneOutcome {
        let MoveSearch {
            depth,
            beta,
            ply,
            static_eval,
            tt_key,
            ..
        } = *node;
        let probcut_beta = beta + PROBCUT_MARGIN;
        let probcut_depth = (depth - PROBCUT_REDUCTION).max(0);
        // A capture must plausibly recover probcut_beta from the static eval.
        let see_threshold = probcut_beta - static_eval;
        for entry in candidates {
            let mv = entry.mv;
            let exchange = entry.exchange.score(position, mv);
            if exchange < see_threshold {
                continue;
            }
            #[allow(clippy::expect_used)] // Invariant: Legal generator emitted an applicable move.
            let undo = position
                .make_move(mv)
                .expect("legal generator emitted an applicable move");
            if self.incremental_evaluator {
                self.evaluator.move_played(position, mv, undo, ply + 1);
            }
            self.path_context[ply + 1] = piece_square_target(undo.moved_piece(), mv);
            self.first_quiet_predecessor[ply + 1] = false;
            #[cfg(test)]
            {
                self.probcut_searches = self.probcut_searches.saturating_add(1);
            }
            position.in_check_cached();
            let mut value = self
                .quiescence(
                    position,
                    -probcut_beta,
                    -probcut_beta + 1,
                    ply + 1,
                    0,
                    false,
                )
                .map(|score| -score);
            if let Some(score) = value {
                if score >= probcut_beta && probcut_depth > 0 {
                    value = self
                        .negamax(
                            position,
                            probcut_depth,
                            (-probcut_beta, -probcut_beta + 1),
                            ply + 1,
                            false,
                            false,
                        )
                        .map(|score| -score);
                }
            }
            position.unmake_move(mv, undo);
            let Some(value) = value else {
                return PruneOutcome::Interrupted;
            };
            if value >= probcut_beta && !is_decisive(value) {
                let store_depth = depth_u16(probcut_depth + 1);
                self.table.store(
                    tt_key,
                    TtPayload::new(
                        store_depth,
                        score_to_tt(value, ply_u16(ply)),
                        Bound::Lower,
                        mv.raw(),
                    )
                    .with_pv(self.tt_pvs[ply]),
                    self.generation,
                );
                #[cfg(test)]
                {
                    self.probcut_cutoffs = self.probcut_cutoffs.saturating_add(1);
                }
                return PruneOutcome::Cutoff(value - (probcut_beta - beta));
            }
        }
        PruneOutcome::Continue
    }

    /// Used for comparing a static score with the nearest valid same-side
    /// ancestor.
    ///
    /// # Arguments
    ///
    /// * `ply` - distance from the root; the ancestor sits two plies above
    /// * `static_eval` - current static evaluation, or [`NO_STATIC_SCORE`]
    ///
    /// # Returns
    ///
    /// `true` when both evaluations exist and the current one is greater.
    fn is_improving(&self, ply: usize, static_eval: i32) -> bool {
        ply >= 2
            && static_eval != NO_STATIC_SCORE
            && self.static_evals[ply - 2] != NO_STATIC_SCORE
            && static_eval > self.static_evals[ply - 2]
    }
}
