//! Quiescence search: the capture-and-check extension that resolves tactical
//! instability at the horizon of the main search, and the table store it
//! performs.

use super::exchange::{captured_piece, evaluator_material_value};
use super::params::DELTA_MARGIN;
use super::{
    history::piece_square_target, ply_i32, ply_u16, score_to_tt, terminal_score, Bound, Move,
    Position, SearchContext, SearchEvaluator, TtPayload, INFINITY, MATE_SCORE, MAX_SEARCH_PLY,
    NO_MOVE,
};
use crate::score::is_decisive;

/// Used for bounding the number of tactical plies searched after entering
/// quiescence.
const QUIESCENCE_MAX_PLY: u8 = 8;
// The deepest iteration plus a full quiescence tail stays below the stack
// guard (`ply + 2 >= MAX_SEARCH_PLY`), so the guard only cuts extended lines.
const _: () =
    assert!(crate::score::MAX_DEPTH as usize + QUIESCENCE_MAX_PLY as usize + 2 <= MAX_SEARCH_PLY);

/// Original bounds and horizon for one tactical node.
struct QuiescenceNode {
    /// Lower bound before stand pat.
    alpha: i32,
    /// Upper bound for the tactical search.
    beta: i32,
    /// Distance from the root.
    ply: usize,
    /// Distance from the first tactical node.
    qply: u8,
}

impl<E: SearchEvaluator> SearchContext<'_, E> {
    /// Used for extending a nominal leaf through forcing captures,
    /// promotions, and checks.
    ///
    /// The search uses stand-pat, delta pruning, and static exchange evaluation.
    /// Checked nodes use the complete legal-evasion list below the
    /// quiescence-ply cap; at that cap a checked nonterminal node returns its
    /// static score. The absolute search-ply guard also returns a static score
    /// before further move generation. Recursive calls and `ProbCut` enter here.
    ///
    /// # Arguments
    ///
    /// * `position` - position to search, restored before returning
    /// * `alpha` - lower search bound from the moving side's view
    /// * `beta` - upper search bound from the moving side's view
    /// * `ply` - distance from the search root
    /// * `qply` - number of quiescence plies already entered
    /// * `null_node` - whether the parent made a null move
    ///
    /// # Returns
    ///
    /// The quiescence score, or `None` when the search was interrupted.
    pub(super) fn quiescence(
        &mut self,
        position: &mut Position,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        qply: u8,
        null_node: bool,
    ) -> Option<i32> {
        if !self.enter_node(ply) {
            return None;
        }
        if ply + 2 >= MAX_SEARCH_PLY {
            return Some(self.ply_limit_score(position, ply, null_node));
        }
        self.pv[ply].clear();
        alpha = alpha.max(-MATE_SCORE + ply_i32(ply));
        beta = beta.min(MATE_SCORE - ply_i32(ply) - 1);
        if alpha >= beta {
            return Some(alpha);
        }
        self.quiescence_node(position, alpha, beta, ply, qply, null_node)
    }

    /// Search an already counted node with a nonempty mate-distance window.
    /// Both the main search and recursive quiescence enter this body once.
    pub(super) fn quiescence_node(
        &mut self,
        position: &mut Position,
        alpha: i32,
        beta: i32,
        ply: usize,
        qply: u8,
        null_node: bool,
    ) -> Option<i32> {
        let key = position.key();
        self.path_keys[ply] = key;
        let mut checks = position.check_info();
        let in_check = checks.in_check();
        if in_check {
            checks.legal_moves_into(&mut self.move_scratch[ply]);
            if self.move_scratch[ply].is_empty() {
                return Some(terminal_score(true, ply_u16(ply)));
            }
        }
        if !null_node && self.is_search_draw(position, ply, key) {
            return Some(0);
        }

        // A deeper tactical node has less horizon left. Only the profiler
        // can opt into sharing these bounds with full-horizon probes.
        let use_table = qply == 0;
        #[cfg(janus_research_tools)]
        let use_table = use_table || self.params.quiescence_tt_all_plies;
        let tt_key = use_table.then(|| self.transposition_key(position, key));
        let tt_hit = tt_key.and_then(|key| self.table.probe(key));
        let tt_pv = tt_hit.is_some_and(|hit| hit.payload.was_pv());
        let tt_move = tt_hit.and_then(|hit| hit.payload.best_move());
        if let Some((hit, score)) = tt_hit.and_then(|hit| {
            self.transposition_score(position, hit.payload.score(), ply)
                .map(|score| (hit, score))
        }) {
            match hit.payload.bound() {
                Bound::Exact => return Some(score),
                Bound::Lower if score >= beta => return Some(score),
                Bound::Upper if score <= alpha => return Some(score),
                _ => {}
            }
        }

        let stand_pat = if in_check {
            -INFINITY
        } else {
            // Quiescence reads the same learned structural residual as the
            // main search but never teaches it: a stand-pat is the evaluator's
            // own claim, so treating it as evidence about the evaluator would
            // let the tables reinforce themselves.
            let raw = self.static_score_with_key(position, key, ply);
            self.apply_correction(raw, position.side_to_move(), position.structure_keys())
        };
        // A beta cutoff takes precedence over the tactical horizon. Both
        // exits must still distinguish a quiet position from stalemate.
        let node = QuiescenceNode {
            alpha,
            beta,
            ply,
            qply,
        };
        let (score, best_move) = if !in_check && stand_pat >= beta {
            if !checks.has_legal_move() {
                return Some(0);
            }
            (stand_pat, None)
        } else if qply >= QUIESCENCE_MAX_PLY {
            return Some(if in_check {
                self.static_score_with_key(position, key, ply)
            } else if checks.has_legal_move() {
                stand_pat
            } else {
                0
            });
        } else {
            if !in_check {
                checks.legal_tactical_moves_into(&mut self.move_scratch[ply]);
            }
            if self.move_scratch[ply].is_empty() {
                (
                    if checks.has_legal_move() {
                        stand_pat
                    } else {
                        0
                    },
                    None,
                )
            } else {
                self.search_quiescence_moves(position, &node, in_check, stand_pat, tt_move)?
            }
        };
        if let Some(key) = tt_key {
            self.store_quiescence(&node, key, score, best_move, tt_pv);
        }
        Some(score)
    }

    /// Search legal evasions or tactical moves and return the best score and move.
    fn search_quiescence_moves(
        &mut self,
        position: &mut Position,
        node: &QuiescenceNode,
        in_check: bool,
        stand_pat: i32,
        tt_move: Option<Move>,
    ) -> Option<(i32, Option<Move>)> {
        let QuiescenceNode {
            alpha,
            beta,
            ply,
            qply,
        } = *node;
        let mut alpha = alpha.max(stand_pat);
        let narrow = beta == alpha + 1;
        // Only nodes that actually search moves need an ordered row.
        // Restore it before recursion so an interrupted child retains
        // the allocation too. Quiescence children use strictly deeper rows.
        let mut ordered = std::mem::take(&mut self.order_scratch[ply]);
        let moves = &self.move_scratch[ply];
        if in_check {
            self.order_moves(position, moves, tt_move, ply, &mut ordered);
        } else {
            // In a null window any improvement cuts off, so the delta
            // threshold cannot change between captures.
            let limit = (narrow && !is_decisive(alpha) && stand_pat + DELTA_MARGIN <= alpha)
                .then(|| alpha - stand_pat - DELTA_MARGIN);
            self.order_quiescence_tactics(position, moves, tt_move, limit, &mut ordered);
        }
        self.order_scratch[ply] = ordered;

        let mut best = stand_pat;
        let mut best_move = None;
        for index in 0..self.order_scratch[ply].len() {
            let mv = self.order_scratch[ply][index].mv;
            if !in_check
                && !narrow
                && !is_decisive(alpha)
                && delta_pruned(position, mv, stand_pat, alpha)
            {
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
            let score = self
                .quiescence(position, -beta, -alpha, ply + 1, qply + 1, false)
                .map(|value| -value);
            position.unmake_move(mv, undo);
            let score = score?;
            if score > best {
                best = score;
                best_move = Some(mv);
            }
            if score > alpha {
                alpha = score;
                self.update_pv(ply, mv);
            }
            if alpha >= beta {
                break;
            }
        }
        Some((best, best_move))
    }

    /// Classify a completed result against the window *before* stand pat.
    fn store_quiescence(
        &mut self,
        node: &QuiescenceNode,
        tt_key: u64,
        score: i32,
        best_move: Option<Move>,
        tt_pv: bool,
    ) {
        let QuiescenceNode {
            alpha: alpha_original,
            beta,
            ply,
            ..
        } = *node;
        let bound = if score <= alpha_original {
            Bound::Upper
        } else if score >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        self.table.store(
            tt_key,
            TtPayload::new(
                0,
                score_to_tt(score, ply_u16(ply)),
                bound,
                best_move.map_or(NO_MOVE, Move::raw),
            )
            .with_pv(tt_pv),
            self.generation,
        );
    }
}

/// A non-promoting capture cannot improve alpha even with the delta margin.
fn delta_pruned(position: &Position, mv: Move, stand_pat: i32, alpha: i32) -> bool {
    mv.promotion().is_none()
        && stand_pat
            + DELTA_MARGIN
            + captured_piece(position, mv).map_or(0, |piece| evaluator_material_value(piece.kind))
            <= alpha
}
