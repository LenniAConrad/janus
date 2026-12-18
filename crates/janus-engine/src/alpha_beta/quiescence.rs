//! Quiescence search: the capture-and-check extension that resolves tactical
//! instability at the horizon of the main search, and the table store it
//! performs.

use super::exchange::{captured_piece, evaluator_material_value};
use super::history::OrderedMove;
use super::params::DELTA_MARGIN;
use super::{
    continuation_target, ply_i32, ply_u16, score_to_tt, terminal_score, Bound, Move, Position,
    SearchContext, SearchEvaluator, TtPayload, INFINITY, MATE_SCORE, MAX_SEARCH_PLY, NO_MOVE,
};
use crate::score::is_decisive;

/// Used for bounding the number of tactical plies searched after entering
/// quiescence.
const QUIESCENCE_MAX_PLY: u8 = 8;
// The deepest iteration plus a full quiescence tail stays below the stack
// guard (`ply + 2 >= MAX_SEARCH_PLY`), so the guard only cuts extended lines.
const _: () =
    assert!(crate::score::MAX_DEPTH as usize + QUIESCENCE_MAX_PLY as usize + 2 <= MAX_SEARCH_PLY);

impl<E: SearchEvaluator> SearchContext<'_, E> {
    /// Used for extending a nominal leaf through forcing captures,
    /// promotions, and checks.
    ///
    /// The search uses stand-pat, delta pruning, and static exchange evaluation.
    /// Checked nodes use the complete legal-evasion list below the
    /// quiescence-ply cap; at that cap a checked nonterminal node returns its
    /// static score. The absolute search-ply guard also returns a static score
    /// before further move generation. `known_repetition_key` avoids
    /// recomputing a key already obtained by the caller.
    ///
    /// # Arguments
    ///
    /// * `position` - position to search, restored before returning
    /// * `alpha` - lower search bound from the moving side's view
    /// * `beta` - upper search bound from the moving side's view
    /// * `ply` - distance from the search root
    /// * `qply` - number of quiescence plies already entered
    /// * `count_node` - whether this call accounts a node on entry
    /// * `null_node` - whether the parent made a null move
    /// * `known_repetition_key` - caller-computed repetition key, if any
    ///
    /// # Returns
    ///
    /// The quiescence score, or `None` when the search was interrupted.
    // Window, ply and flags change at every recursive call, so a struct would be
    // rebuilt per node. The body threads alpha, beta and key through its stages.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn quiescence(
        &mut self,
        position: &mut Position,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        qply: u8,
        count_node: bool,
        null_node: bool,
        known_repetition_key: Option<u64>,
    ) -> Option<i32> {
        if count_node && !self.enter_node(ply) {
            return None;
        }
        if ply + 2 >= MAX_SEARCH_PLY {
            return Some(self.static_score(position, ply));
        }
        self.pv[ply].clear();
        alpha = alpha.max(-MATE_SCORE + ply_i32(ply));
        beta = beta.min(MATE_SCORE - ply_i32(ply) - 1);
        if alpha >= beta {
            return Some(alpha);
        }
        let key = known_repetition_key.unwrap_or_else(|| position.key());
        self.path_keys[ply] = key;
        // Search the next ply using its own row. Restore this row even when a
        // table hit, terminal score or interrupted child ends the search.
        let mut moves = std::mem::take(&mut self.move_scratch[ply]);
        let mut ordered = std::mem::take(&mut self.order_scratch[ply]);
        let result = self.quiescence_node(
            position,
            alpha,
            beta,
            ply,
            qply,
            null_node,
            key,
            &mut moves,
            &mut ordered,
        );
        self.order_scratch[ply] = ordered;
        self.move_scratch[ply] = moves;
        result
    }

    /// Searches a quiescence node after window admission, reusing move scratch.
    // Keep the window, ply and caller-owned row explicit through all exit paths.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn quiescence_node(
        &mut self,
        position: &mut Position,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        qply: u8,
        null_node: bool,
        key: u64,
        moves: &mut Vec<Move>,
        ordered: &mut Vec<OrderedMove>,
    ) -> Option<i32> {
        let alpha_original = alpha;
        let mut checks = position.check_info();
        let in_check = checks.in_check();
        if in_check {
            checks.legal_moves_into(moves);
            if moves.is_empty() {
                return Some(terminal_score(true, ply_u16(ply)));
            }
        }
        if !null_node && self.is_search_draw(position, ply, key) {
            return Some(0);
        }

        let tt_key = self.transposition_key(position, key);
        let tt_hit = (qply == 0 || self.params.quiescence_tt_all_plies)
            .then(|| self.table.probe(tt_key))
            .flatten();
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
        // Stand pat, before a single move is generated. Quiescence generates
        // captures and promotions only, so a quiet mate at the horizon stays
        // invisible until the next iteration deepens onto it, as in every
        // reference engine.
        if !in_check {
            if stand_pat >= beta {
                if !checks.has_legal_move() {
                    return Some(0);
                }
                self.store_quiescence(
                    tt_key,
                    stand_pat,
                    alpha_original,
                    beta,
                    None,
                    ply,
                    qply,
                    tt_pv,
                );
                return Some(stand_pat);
            }
            alpha = alpha.max(stand_pat);
        }
        if qply >= QUIESCENCE_MAX_PLY {
            if !in_check && !checks.has_legal_move() {
                return Some(0);
            }
            return Some(if in_check {
                self.static_score_with_key(position, key, ply)
            } else {
                stand_pat
            });
        }

        if !in_check {
            checks.legal_tactical_moves_into(moves);
        }
        if moves.is_empty() {
            let score = if checks.has_legal_move() {
                stand_pat
            } else {
                0
            };
            self.store_quiescence(tt_key, score, alpha_original, beta, None, ply, qply, tt_pv);
            return Some(score);
        }
        self.order_moves(position, moves, tt_move, ply, ordered);

        let mut best = stand_pat;
        let mut best_move = None;
        for entry in ordered {
            let mv = entry.mv;
            if !in_check {
                if mv.promotion().is_none()
                    && !is_decisive(alpha)
                    && stand_pat
                        + captured_piece(position, mv)
                            .map_or(0, |piece| evaluator_material_value(piece.kind))
                        + DELTA_MARGIN
                        <= alpha
                {
                    continue;
                }
                if entry.exchange.is_losing(position, mv) {
                    continue;
                }
            }
            let move_context = continuation_target(position, mv);
            #[allow(clippy::expect_used)] // Invariant: Legal generator emitted an applicable move.
            let undo = position
                .make_move(mv)
                .expect("legal generator emitted an applicable move");
            if self.incremental_evaluator {
                self.evaluator.move_played(position, mv, undo, ply + 1);
            }
            self.path_context[ply + 1] = move_context;
            self.first_quiet_predecessor[ply + 1] = false;
            let score = self
                .quiescence(
                    position,
                    -beta,
                    -alpha,
                    ply + 1,
                    qply + 1,
                    true,
                    false,
                    None,
                )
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
        self.store_quiescence(
            tt_key,
            best,
            alpha_original,
            beta,
            best_move,
            ply,
            qply,
            tt_pv,
        );
        Some(best)
    }

    /// Used for storing one complete top-level quiescence bound in the shared
    /// TT format.
    ///
    /// Descendant quiescence calls are excluded because their remaining
    /// eight-ply tactical horizon depends on `qply`. The ordinary replacement
    /// policy prevents a depth-zero entry from displacing deeper same-generation
    /// search work.
    ///
    /// # Arguments
    ///
    /// * `tt_key` - full transposition key of the stored position
    /// * `score` - quiescence score to encode relative to the root
    /// * `alpha_original` - lower bound in force before the quiescence search
    /// * `beta` - upper bound in force during the quiescence search
    /// * `best_move` - best tactical move found, if any
    /// * `ply` - distance from the search root
    /// * `qply` - quiescence ply; only zero is stored
    /// * `tt_pv` - PV provenance from this quiescence call's transposition probe
    // Each argument is a local quiescence already holds when it stores its result,
    // so a struct would only be built at the call and unpacked here.
    #[allow(clippy::too_many_arguments)]
    fn store_quiescence(
        &mut self,
        tt_key: u64,
        score: i32,
        alpha_original: i32,
        beta: i32,
        best_move: Option<Move>,
        ply: usize,
        qply: u8,
        tt_pv: bool,
    ) {
        if qply != 0 && !self.params.quiescence_tt_all_plies {
            return;
        }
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
