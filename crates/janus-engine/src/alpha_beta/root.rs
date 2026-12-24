//! One iterative-deepening driver for single-line, ranked and Lazy SMP
//! searches, with root filtering, partial results and worker depth schedules.

use std::time::{Duration, Instant};

use super::{
    find_mate_in_one, terminal_score, AlphaBeta, AtomicBool, Move, Ordering, Position, Prober,
    SearchContext, SearchError, SearchEvaluator, SearchInfo, SearchLimits, SearchResult,
    MATE_SCORE, MAX_SEARCH_PLY,
};
use crate::score::is_decisive;

/// Used for setting the width of the alternating searched and skipped depth
/// bands in each deterministic helper worker's schedule.
///
/// Paired with [`HELPER_SKIP_PHASE`] to give 64 distinct schedules.
/// The schedules repeat for helper indices beyond the table length.
pub(super) const HELPER_SKIP_SIZE: [usize; 64] = [
    1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 8, 8,
    8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11,
    11, 11, 11, 11, 11,
];

/// Used for setting the phase offset paired with [`HELPER_SKIP_SIZE`] for
/// each helper worker.
pub(super) const HELPER_SKIP_PHASE: [usize; 64] = [
    0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 0, 1,
    2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6,
];

/// Used for deciding whether an aborted iteration's proven root move replaces
/// the previous iteration's verdict.
///
/// The single-line and ranked searches apply the same acceptance rules:
///
/// * without a completed iteration there is no verdict to improve on, and the
///   reported depth would claim a search that never finished;
/// * re-confirming the *same* move changes nothing that is played, so the
///   flavour leaves the reported score alone rather than half-updating an
///   iteration that did not finish;
/// * the comparison is against what the previous iteration's move scored *in
///   the aborted iteration*, not against what it scored in the completed one
///   and not against root alpha. Alpha opens a window below the previous
///   score, so raising it proves nothing on its own; and the previous
///   iteration's score belongs to a shallower search, so a deeper move that
///   scores below it may still be the better move at this depth. Only the two
///   scores from the same depth are comparable. When the budget expired before
///   the previous best move's own root search finished there is no baseline at
///   all, and nothing is accepted;
/// * a mate or tablebase verdict requires a completed iteration, since only a
///   prefix of the root moves has been searched at the interrupted depth.
///
/// # Arguments
///
/// * `partial` - root move and score recorded by the aborted iteration
/// * `previous_best_score` - what the previous iteration's move scored in the
///   aborted iteration
/// * `completed_depth` - depth of the last iteration that finished
/// * `best_move` - move the last finished iteration selected
///
/// # Returns
///
/// The accepted root move and score, or `None` to keep the previous verdict.
pub(super) fn accepted_partial_root(
    partial: Option<(Move, i32)>,
    previous_best_score: Option<i32>,
    completed_depth: u8,
    best_move: Move,
) -> Option<(Move, i32)> {
    let (mv, score) = partial?;
    if completed_depth == 0 || mv == best_move || score <= previous_best_score? {
        return None;
    }
    if is_decisive(score) {
        return None;
    }
    Some((mv, score))
}

/// Used for recovering the principal variation behind an accepted partial root
/// move.
///
/// The root PV slot still holds the line written by the last root alpha raise,
/// which is the accepted move by construction. The head is re-checked anyway
/// so that a future change to the PV bookkeeping degrades into a one-move
/// variation instead of reporting a line that disagrees with the played move.
///
/// # Arguments
///
/// * `root_pv` - principal variation left in the root slot by the abort
/// * `accepted` - root move the driver decided to keep
///
/// # Returns
///
/// The root principal variation, or the bare accepted move.
fn partial_root_pv(root_pv: Vec<Move>, accepted: Move) -> Vec<Move> {
    if root_pv.first() == Some(&accepted) {
        root_pv
    } else {
        vec![accepted]
    }
}

/// Used for applying an optional whitelist while retaining canonical
/// legal-move order.
///
/// # Arguments
///
/// * `legal_moves` - canonical legal moves generated for the root
/// * `requested` - optional whitelist restricting the root moves
///
/// # Returns
///
/// The legal moves, filtered to the whitelist when one is present.
///
/// # Errors
///
/// Returns [`SearchError::EmptyRootMoves`] for an empty whitelist and
/// [`SearchError::IllegalRootMove`] when a listed move is not legal.
fn select_root_moves(
    mut legal_moves: Vec<Move>,
    requested: Option<&[Move]>,
) -> Result<Vec<Move>, SearchError> {
    let Some(requested) = requested else {
        return Ok(legal_moves);
    };
    if requested.is_empty() {
        return Err(SearchError::EmptyRootMoves);
    }
    if let Some(illegal) = requested
        .iter()
        .copied()
        .find(|mv| !legal_moves.contains(mv))
    {
        return Err(SearchError::IllegalRootMove(illegal));
    }
    legal_moves.retain(|mv| requested.contains(mv));
    Ok(legal_moves)
}

/// Used for deciding whether a diversified helper omits the given iterative
/// depth.
///
/// The decision follows the deterministic [`HELPER_SKIP_SIZE`] and
/// [`HELPER_SKIP_PHASE`] schedules, cycling over helper indices.
///
/// # Arguments
///
/// * `worker_index` - one-based helper index
/// * `depth` - iterative-deepening depth under consideration
///
/// # Returns
///
/// `true` when the helper skips this depth.
pub(super) fn helper_skips_iteration(worker_index: usize, depth: u8) -> bool {
    debug_assert!(worker_index > 0);
    let index = (worker_index - 1) % HELPER_SKIP_SIZE.len();
    ((usize::from(depth) + HELPER_SKIP_PHASE[index]) / HELPER_SKIP_SIZE[index]) % 2 == 1
}

/// Inputs to one alpha-beta worker's root search.
pub struct SearchRequest<'a> {
    /// Position borrowed throughout the search.
    pub position: &'a Position,
    /// Chronological repetition keys preceding the root.
    pub history: &'a [u64],
    /// Depth, node and clock budgets for this worker.
    pub limits: SearchLimits,
    /// Shared cancellation flag, which the search polls at safe boundaries.
    pub stop: &'a AtomicBool,
    /// Zero for the main worker, or a one-based helper schedule index.
    pub worker_index: usize,
    /// Optional whitelist, applied to the canonical legal-move list.
    pub root_moves: Option<&'a [Move]>,
    /// Requested line count. One enables the single-line root shortcuts.
    pub multi_pv: usize,
}

impl<'a> SearchRequest<'a> {
    fn validate(&self) -> Result<(), SearchError> {
        if self.multi_pv == 0 {
            return Err(SearchError::InvalidMultiPv);
        }
        if !self.limits.is_valid() {
            return Err(SearchError::InvalidLimits);
        }
        Ok(())
    }

    /// Starts an unrestricted single-line request for the main worker,
    /// without prior repetition history.
    pub fn new(position: &'a Position, limits: SearchLimits, stop: &'a AtomicBool) -> Self {
        Self {
            position,
            history: &[],
            limits,
            stop,
            worker_index: 0,
            root_moves: None,
            multi_pv: 1,
        }
    }
}

/// A shared Syzygy search boundary and any single-line ranking computed by the leader.
pub struct PreparedSyzygyRoot {
    registry: std::sync::Weak<crate::syzygy::Tablebases>,
    ranking: Option<PreparedRanking>,
}

/// Keep the exact inputs only for roots where the leader attempted ranking.
/// A board key alone omits the halfmove clock and prior repetitions.
struct PreparedRanking {
    position: Position,
    history: Box<[u64]>,
    legal: Vec<Move>,
    cardinality: usize,
    rule50: bool,
    probe_depth: i32,
    filter: Option<crate::syzygy::RootFilter>,
    hits: u64,
}

impl PreparedSyzygyRoot {
    fn matches(
        &self,
        prober: &Prober,
        position: &Position,
        history: &[u64],
        legal: &[Move],
        single_line: bool,
    ) -> bool {
        if !self.registry.ptr_eq(&prober.registry()) {
            return false;
        }
        let Some(ranking) = &self.ranking else {
            return !single_line || !prober.can_probe(position);
        };
        single_line
            && ranking.cardinality == prober.cardinality()
            && ranking.rule50 == prober.rule50()
            && ranking.probe_depth == prober.probe_depth()
            && ranking.position == *position
            && ranking.legal == legal
            && ranking.history.as_ref() == Prober::root_history(position, history)
    }
}

/// Used for one ranked root line as the drivers carry it between iterations:
/// the move, its score, and the principal variation behind it.
type RootLine = (Move, i32, Vec<Move>);

/// Used for the two time-management signals a root driver carries from one
/// completed iteration to the next.
///
/// Both feed [`SearchContext::should_stop_before_iteration`], so the single-line
/// and `MultiPV` drivers fold an iteration into them through one rule.
#[derive(Default)]
struct IterationTrend {
    /// Used for counting consecutive completed iterations whose best move
    /// repeated the one before; reset by a change of best move.
    stable_iterations: u8,
    /// Used for recording how far the last completed iteration scored BELOW the
    /// one before it. Zero while the score holds or improves, and zero for the
    /// first iteration, which has nothing to compare against.
    score_drop: i32,
}

impl IterationTrend {
    /// Used for folding one completed iteration into the trend.
    ///
    /// Stability and the score trend are independent signals: the best move
    /// can repeat while the score under it collapses.
    ///
    /// # Arguments
    ///
    /// * `repeated_best` - the iteration chose the move the previous verdict
    ///   already held
    /// * `previous_score` - the previous completed iteration's score, or `None`
    ///   before the first iteration has finished
    /// * `score` - the score this iteration reached
    fn record(&mut self, repeated_best: bool, previous_score: Option<i32>, score: i32) {
        self.stable_iterations = if repeated_best {
            self.stable_iterations.saturating_add(1)
        } else {
            0
        };
        self.score_drop = previous_score.map_or(0, |previous| (previous - score).max(0));
    }
}

/// Used for the counters one root report reads from the search context at a
/// single instant, so every line of an iteration batch, and the final result,
/// agree on the clock and the table occupancy.
struct RootSnapshot {
    /// Used for recording the deepest ply any line of the search reached.
    selective_depth: u16,
    /// Used for counting the nodes the search has visited.
    nodes: u64,
    /// Used for measuring the time since the search's budgets started running.
    elapsed: Duration,
    /// Used for reporting the transposition-table occupancy for the search's
    /// generation, in `0..=1000`.
    hashfull_per_mille: u16,
    /// Used for counting tablebase probes that hit during this search.
    tb_hits: u64,
    /// Used for recording whether the stop flag or a budget ended the search
    /// early.
    stopped: bool,
}

impl RootSnapshot {
    /// Used for building one completed-iteration report line.
    ///
    /// # Arguments
    ///
    /// * `depth` - depth of the completed iteration
    /// * `score` - the line's score
    /// * `principal_variation` - the line's moves
    ///
    /// # Returns
    ///
    /// A report line with no current root move.
    fn info(&self, depth: u8, score: i32, principal_variation: Vec<Move>) -> SearchInfo {
        SearchInfo {
            depth,
            selective_depth: self.selective_depth,
            score,
            nodes: self.nodes,
            elapsed: self.elapsed,
            hashfull_per_mille: self.hashfull_per_mille,
            tb_hits: self.tb_hits,
            principal_variation,
            current_move: None,
        }
    }

    /// Used for building the final result of one ranked line.
    ///
    /// # Arguments
    ///
    /// * `depth` - completed depth carried by this line, zero for a fallback
    /// * `line` - the move, score and principal variation to report
    ///
    /// # Returns
    ///
    /// A completed result carrying the snapshot's counters.
    fn result(&self, depth: u8, line: RootLine) -> SearchResult {
        let (best_move, score, principal_variation) = line;
        SearchResult {
            best_move: Some(best_move),
            score,
            depth,
            selective_depth: self.selective_depth,
            nodes: self.nodes,
            elapsed: self.elapsed,
            hashfull_per_mille: self.hashfull_per_mille,
            stopped: self.stopped,
            tb_hits: self.tb_hits,
            principal_variation,
        }
    }
}

impl<E: SearchEvaluator> SearchContext<'_, E> {
    /// Used for searching one root iteration and naming the move and line it
    /// settled on.
    ///
    /// Waives the clock for the first iteration and cancellation at depth one (see
    /// `SearchContext::guaranteed_depth`), then runs the aspiration loop of
    /// [`Self::search_root_aspirated`]. The caller sets the root move list and
    /// the previous best move beforehand, because those differ between the
    /// single-line and `MultiPV` drivers.
    ///
    /// # Arguments
    ///
    /// * `position` - root position of the search
    /// * `depth` - depth of the iteration being searched
    /// * `completed_depth` - depth of the last finished iteration, zero before
    ///   the first
    /// * `center` - score the aspiration window is centred on
    /// * `fallback` - move reported when the root principal variation is empty
    ///
    /// # Returns
    ///
    /// The iteration's move, score and principal variation, or `None` when the
    /// search was stopped before the root finished.
    fn search_iteration(
        &mut self,
        position: &Position,
        depth: u8,
        completed_depth: u8,
        center: i32,
        fallback: Move,
    ) -> Option<RootLine> {
        self.guaranteed_depth = if completed_depth == 0 { depth } else { 0 };
        self.search_root_aspirated(position, depth, completed_depth, center)
            .map(|score| {
                let pv = self.reported_root_pv(position, depth);
                let iteration_move = pv.first().copied().unwrap_or(fallback);
                (iteration_move, score, pv)
            })
    }

    /// Used for deciding whether an aborted iteration's root improvement
    /// replaces the previous verdict, and with which line.
    ///
    /// # Arguments
    ///
    /// * `position` - root position of the search
    /// * `depth` - depth of the aborted iteration
    /// * `completed_depth` - depth of the last finished iteration
    /// * `best_move` - move the last finished iteration selected
    ///
    /// # Returns
    ///
    /// The accepted move, its score and principal variation, or `None` to keep
    /// the previous verdict.
    fn adopt_partial_root(
        &self,
        position: &Position,
        depth: u8,
        completed_depth: u8,
        best_move: Move,
    ) -> Option<RootLine> {
        #[cfg(test)]
        if self.params.ignore_partial_root {
            return None;
        }
        let (accepted, score) = accepted_partial_root(
            self.partial_root_improvement(),
            self.root_previous_best_score(),
            completed_depth,
            best_move,
        )?;
        let pv = partial_root_pv(self.reported_root_pv(position, depth), accepted);
        Some((accepted, score, pv))
    }

    /// Used for searching every ranked line of one `MultiPV` iteration from
    /// the same root.
    ///
    /// Each rank searches the root moves the better ranks left over, centred
    /// on that rank's previous score. On interruption the finished prefix
    /// takes precedence and previous lines fill the remaining ranks in order.
    /// If the first rank itself is interrupted, it can still carry an accepted
    /// partial-root improvement at the previous depth.
    ///
    /// # Arguments
    ///
    /// * `position` - root position of the search
    /// * `depth` - depth of the iteration being searched
    /// * `completed_depth` - depth of the last finished iteration, zero before
    ///   the first
    /// * `legal_moves` - root moves every rank starts from, in canonical order
    /// * `completed_lines` - previous lines, updated with the new verdicts
    ///
    /// # Returns
    ///
    /// The number of ranks that finished at this depth.
    fn search_ranked_iteration(
        &mut self,
        position: &Position,
        depth: u8,
        completed_depth: u8,
        legal_moves: &[Move],
        completed_lines: &mut Vec<RootLine>,
    ) -> usize {
        let line_count = completed_lines.len();
        let mut remaining = legal_moves.to_vec();
        let mut iteration_lines = Vec::with_capacity(line_count);
        for (rank, &(previous_move, previous_score, _)) in completed_lines.iter().enumerate() {
            self.set_progress_rank(rank);
            self.root_moves = Some(remaining.clone().into_boxed_slice());
            self.root_previous_best = Some(previous_move);
            let Some((iteration_move, score, pv)) = self.search_iteration(
                position,
                depth,
                completed_depth,
                previous_score,
                remaining[0],
            ) else {
                if rank == 0 {
                    if let Some(accepted_line) = self.adopt_partial_root(
                        position,
                        depth,
                        completed_depth,
                        completed_lines[0].0,
                    ) {
                        // The promoted move may already hold a lower rank;
                        // swapping keeps every reported line distinct.
                        if let Some(index) = completed_lines
                            .iter()
                            .position(|(mv, _, _)| *mv == accepted_line.0)
                        {
                            completed_lines.swap(0, index);
                        }
                        completed_lines[0] = accepted_line;
                    }
                    return 0;
                }
                break;
            };
            debug_assert!(remaining.contains(&iteration_move));
            iteration_lines.push((iteration_move, score, pv));
            remaining.retain(|mv| *mv != iteration_move);
            debug_assert_eq!(iteration_lines.len(), rank + 1);
        }
        let finished_ranks = iteration_lines.len();
        if finished_ranks < line_count {
            completed_lines.retain(|(mv, _, _)| {
                !iteration_lines
                    .iter()
                    .any(|(new_move, _, _)| new_move == mv)
            });
            iteration_lines.extend(completed_lines.drain(..).take(line_count - finished_ranks));
        }
        *completed_lines = iteration_lines;
        finished_ranks
    }

    /// Try a complete short mate proof before selective search can prune a
    /// quiet key. The root mate-in-one pass already covered the first ply.
    /// Search only on the main worker and only at the corresponding depth.
    fn short_mate(&mut self, position: &Position, depth: u8) -> Option<RootLine> {
        let target = self.limits.mate_moves()?;
        if !matches!(depth, 3 | 5) || target <= depth / 2 {
            return None;
        }
        self.guaranteed_depth = 0;
        let mut line = self.mate_continuation(&mut position.clone(), 0, usize::from(depth))?;
        // Build from the leaf so each parent can append its move.
        line.reverse();
        let mv = *line.first()?;
        let plies = i32::try_from(line.len()).ok()?;
        Some((mv, MATE_SCORE - plies, line))
    }

    /// The attacker needs one winning move. The defender can refute the
    /// proof with any escape, including a draw, and otherwise chooses the
    /// longest line. None also propagates an interrupted proof.
    fn mate_continuation(
        &mut self,
        position: &mut Position,
        ply: usize,
        remaining: usize,
    ) -> Option<Vec<Move>> {
        if !self.enter_node(ply) {
            return None;
        }
        let attacking = ply % 2 == 0;
        let key = position.key();
        self.path_keys[ply] = key;
        let mut moves = position.legal_moves();
        if moves.is_empty() {
            return (!attacking && position.in_check(position.side_to_move())).then(Vec::new);
        }
        if ply > 0 && self.is_search_draw(position, ply, key) {
            return None;
        }
        if remaining == 1 {
            let mating = find_mate_in_one(position, &moves)?;
            return self.enter_node(ply + 1).then(|| vec![mating]);
        }
        if ply == 0 {
            if let Some(allowed) = &self.root_moves {
                moves.retain(|mv| allowed.contains(mv));
            }
        }
        let mut longest = Vec::new();
        for mv in moves {
            let undo = position.make_move(mv).ok()?;
            let reply = self.mate_continuation(position, ply + 1, remaining - 1);
            position.unmake_move(mv, undo);
            if self.stopped {
                return None;
            }
            if let Some(mut line) = reply {
                line.push(mv);
                if attacking {
                    return Some(line);
                }
                if line.len() > longest.len() {
                    longest = line;
                }
            } else if !attacking {
                return None;
            }
        }
        (!attacking).then_some(longest)
    }

    /// Runs the common depth schedule and returns the last accepted verdict.
    /// A ranked search removes higher-ranked moves before searching each rank.
    fn run_root_iterations(
        &mut self,
        position: &Position,
        worker_index: usize,
        ranked_moves: Option<&[Move]>,
        mut completed_lines: Vec<RootLine>,
    ) -> Vec<SearchResult> {
        let mut completed_depth = 0;
        let mut interrupted_ranks = 0;
        let mut trend = IterationTrend::default();
        for depth in 1..=self.limits.depth {
            if self.should_stop_before_iteration(
                completed_depth,
                trend.stable_iterations,
                trend.score_drop,
            ) {
                break;
            }
            if worker_index > 0 && helper_skips_iteration(worker_index, depth) {
                continue;
            }
            self.begin_progress_iteration(depth);

            let (previous_move, previous_score, _) = completed_lines[0];
            if let Some(legal_moves) = ranked_moves {
                let finished_ranks = self.search_ranked_iteration(
                    position,
                    depth,
                    completed_depth,
                    legal_moves,
                    &mut completed_lines,
                );
                if finished_ranks < completed_lines.len() {
                    interrupted_ranks = finished_ranks;
                    break;
                }
            } else {
                if worker_index == 0 && self.limits.mate_moves().is_some() {
                    if let Some(line) = self.short_mate(position, depth) {
                        completed_lines[0] = line;
                        completed_depth = depth;
                        self.report_root_iteration(depth, &completed_lines);
                        break;
                    }
                    if self.stopped {
                        break;
                    }
                }
                self.root_previous_best = Some(previous_move);
                let Some(line) = self.search_iteration(
                    position,
                    depth,
                    completed_depth,
                    previous_score,
                    previous_move,
                ) else {
                    if let Some(line) =
                        self.adopt_partial_root(position, depth, completed_depth, previous_move)
                    {
                        completed_lines[0] = line;
                    }
                    break;
                };
                completed_lines[0] = line;
            }
            trend.record(
                completed_lines[0].0 == previous_move,
                (completed_depth > 0).then_some(previous_score),
                completed_lines[0].1,
            );
            completed_depth = depth;
            self.report_root_iteration(depth, &completed_lines);
            if self.limits.mate_target_reached(completed_lines[0].1) {
                break;
            }
        }

        let snapshot = self.root_snapshot();
        completed_lines
            .into_iter()
            .enumerate()
            .map(|(rank, line)| {
                let depth = completed_depth + u8::from(rank < interrupted_ranks);
                snapshot.result(depth, line)
            })
            .collect()
    }

    /// Reports a completed depth with one telemetry snapshot shared by
    /// every rank. The common single-line case needs no batch allocation.
    fn report_root_iteration(&mut self, depth: u8, lines: &[RootLine]) {
        let snapshot = self.root_snapshot();
        if let [(_, score, pv)] = lines {
            self.report_iteration(std::slice::from_ref(&snapshot.info(
                depth,
                *score,
                pv.clone(),
            )));
        } else {
            let infos: Vec<_> = lines
                .iter()
                .map(|(_, score, pv)| snapshot.info(depth, *score, pv.clone()))
                .collect();
            self.report_iteration(&infos);
        }
    }

    /// Used for reading the counters a root report carries in one pass.
    ///
    /// # Returns
    ///
    /// The counters, the clock and the table occupancy as of this call.
    fn root_snapshot(&self) -> RootSnapshot {
        RootSnapshot {
            selective_depth: self.selective_depth,
            nodes: self.nodes,
            elapsed: self.started.elapsed(),
            hashfull_per_mille: self.table.hashfull_per_mille(self.generation),
            tb_hits: self.tb_hits(),
            stopped: self.stopped,
        }
    }
}

impl<E: SearchEvaluator> AlphaBeta<E> {
    /// Used for answering a root whose side to move has no legal move to
    /// search.
    ///
    /// # Arguments
    ///
    /// * `position` - root position, checkmate or stalemate for its side
    /// * `started` - instant the search's budgets run from
    ///
    /// # Returns
    ///
    /// A zero-depth result with the terminal score and no best move.
    fn no_legal_move_result(&self, position: &Position, started: Instant) -> SearchResult {
        SearchResult {
            best_move: None,
            score: terminal_score(position.in_check(position.side_to_move()), 0),
            depth: 0,
            selective_depth: 0,
            nodes: 0,
            elapsed: started.elapsed(),
            hashfull_per_mille: self.table.hashfull_per_mille(self.generation),
            stopped: false,
            tb_hits: 0,
            principal_variation: Vec::new(),
        }
    }

    /// Used for starting a search's tablebase accounting.
    ///
    /// # Returns
    ///
    /// The prober's piece-count gate for interior probes before any root
    /// ranking, or zero when no tablebases are configured.
    fn begin_tablebase_search(&mut self) -> usize {
        self.syzygy.as_mut().map_or(0, |prober| {
            prober.reset_hits();
            prober.cardinality()
        })
    }

    /// Used for answering a root that has a mate in one without searching.
    ///
    /// Only `stop` withholds the answer: a clock that ran out before the
    /// search began (a `go` that waited behind slow work, measured from its
    /// origin) still deserves the mate.
    ///
    /// # Arguments
    ///
    /// * `position` - root position of the search
    /// * `legal_moves` - root moves to look for a mating move among
    /// * `stop` - cancellation flag; a raised flag withholds the answer
    /// * `started` - instant the search's budgets run from
    ///
    /// # Returns
    ///
    /// The one-node mate result, or `None` when the root has no mate in one or
    /// `stop` is raised.
    fn mate_in_one_result(
        &self,
        position: &Position,
        legal_moves: &[Move],
        stop: &AtomicBool,
        started: Instant,
    ) -> Option<SearchResult> {
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        let mating_move = find_mate_in_one(position, legal_moves)?;
        Some(SearchResult {
            best_move: Some(mating_move),
            score: MATE_SCORE - 1,
            depth: 1,
            selective_depth: 1,
            // The root it answered from: a GUI shows `nodes 0 nps 0` as a
            // search that never ran, and one node stays within any node
            // budget, which is at least one.
            nodes: 1,
            elapsed: started.elapsed(),
            hashfull_per_mille: self.table.hashfull_per_mille(self.generation),
            stopped: false,
            tb_hits: self.syzygy.as_ref().map_or(0, Prober::hits),
            principal_variation: vec![mating_move],
        })
    }

    /// Used for admitting the persistent tables and building the root
    /// [`SearchContext`] over the searcher's retained state.
    ///
    /// Root preparation has already reset tablebase accounting and initialized
    /// the evaluator. Admission sizes correction history and the evaluation cache
    /// before borrowing them. Existing evaluation and correction tables keep
    /// their contents. The context clears move-ordering history for this root.
    ///
    /// # Arguments
    ///
    /// * `history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `started` - instant the budgets run from
    /// * `tb_cardinality` - piece-count gate for interior probes, already
    ///   adjusted by any root ranking; zero disables probing
    ///
    /// # Returns
    ///
    /// A context that borrows the searcher until the search ends.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::ResourceExhausted`] when a persistent table or a
    /// per-search workspace cannot be admitted.
    fn root_context<'a>(
        &'a mut self,
        history: &'a [u64],
        limits: SearchLimits,
        stop: &'a AtomicBool,
        started: Instant,
        tb_cardinality: usize,
    ) -> Result<SearchContext<'a, E>, SearchError> {
        self.prepare_search_memory()?;
        #[allow(clippy::expect_used)] // Invariant: prepare_search_memory installed the cache.
        let eval_cache = self
            .eval_cache
            .as_mut()
            .expect("prepare_search_memory installed the cache");
        SearchContext::try_new(
            &mut self.evaluator,
            &mut self.table,
            self.generation,
            history,
            limits,
            stop,
            started,
            self.syzygy.as_mut(),
            tb_cardinality,
            self.params,
            &mut self.correction_history,
            eval_cache,
            &mut self.ordering_history,
        )
    }

    /// Starts one Syzygy retry generation before dispatching parallel workers.
    ///
    /// Call once per search and share the preparation with its workers. Use
    /// the same position, history, move whitelist, line count and Syzygy
    /// configuration for every consumer. A configured prober returns a
    /// preparation even when root ranking is skipped or fails. The leader
    /// owns the successful probes from any ranking attempt.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid limits, line count or move whitelist.
    pub fn prepare_syzygy_root(
        &mut self,
        request: &SearchRequest<'_>,
    ) -> Result<Option<PreparedSyzygyRoot>, SearchError> {
        request.validate()?;
        let Some(prober) = self.syzygy.as_mut() else {
            return Ok(None);
        };
        let rank = request.multi_pv == 1 && prober.can_probe(request.position);
        let legal = (rank || request.root_moves.is_some())
            .then(|| select_root_moves(request.position.legal_moves(), request.root_moves))
            .transpose()?;
        prober.begin_search_generation();
        let ranking = legal
            .filter(|moves| rank && !moves.is_empty())
            .map(|legal| {
                prober.reset_hits();
                let filter = prober.filter_root_moves_with_history(
                    request.position,
                    &legal,
                    request.history,
                );
                PreparedRanking {
                    position: request.position.clone(),
                    history: Prober::root_history(request.position, request.history).into(),
                    legal,
                    cardinality: prober.cardinality(),
                    rule50: prober.rule50(),
                    probe_depth: prober.probe_depth(),
                    filter,
                    hits: prober.hits(),
                }
            });
        Ok(Some(PreparedSyzygyRoot {
            registry: prober.registry(),
            ranking,
        }))
    }

    /// Runs one worker's iterative-deepening search. Every completed ranked
    /// iteration is delivered as one batch. A reporting worker may also emit
    /// current-move progress according to its limits. A terminal root or the
    /// single-line mate-in-one shortcut returns directly without a callback.
    ///
    /// # Errors
    /// Returns [`SearchError::InvalidMultiPv`] for a zero line count,
    /// [`SearchError::InvalidLimits`] for inconsistent limits,
    /// [`SearchError::EmptyRootMoves`] or [`SearchError::IllegalRootMove`]
    /// for an invalid whitelist, and [`SearchError::ResourceExhausted`]
    /// if the evaluator or search workspace cannot be admitted.
    pub fn search_request(
        &mut self,
        request: SearchRequest<'_>,
        observer: impl FnMut(&[SearchInfo]),
    ) -> Result<Vec<SearchResult>, SearchError> {
        self.search_request_with_syzygy_root(request, None, observer)
    }

    /// Runs a worker with optional Syzygy preparation from the leader.
    ///
    /// The preparation must come from [`Self::prepare_syzygy_root`] for this
    /// search. Only worker zero includes the leader's root probes in its hit
    /// count. A worker with different ranking inputs probes its own validated
    /// moves. Without matching preparation, worker zero advances the shared
    /// retry generation before probing.
    ///
    /// # Errors
    ///
    /// Returns the same validation and workspace errors as [`Self::search_request`].
    pub fn search_request_with_syzygy_root(
        &mut self,
        request: SearchRequest<'_>,
        prepared: Option<&PreparedSyzygyRoot>,
        mut observer: impl FnMut(&[SearchInfo]),
    ) -> Result<Vec<SearchResult>, SearchError> {
        request.validate()?;
        let SearchRequest {
            position,
            history,
            limits,
            stop,
            worker_index,
            root_moves,
            multi_pv,
        } = request;
        let started = limits.started_at();
        let legal_moves = position.legal_moves();
        // Only the board can force a reply. Neither a GUI searchmoves
        // request nor tablebase filtering should shorten the soft clock.
        let single_reply_root = legal_moves.len() == 1;
        let mut legal_moves = select_root_moves(legal_moves, root_moves)?;
        self.begin_search_generation();
        let prepared = prepared.filter(|root| {
            self.syzygy.as_ref().is_some_and(|prober| {
                root.matches(prober, position, history, &legal_moves, multi_pv == 1)
            })
        });
        if worker_index == 0 && prepared.is_none() {
            if let Some(prober) = self.syzygy.as_ref() {
                prober.begin_search_generation();
            }
        }
        if legal_moves.is_empty() {
            return Ok(vec![self.no_legal_move_result(position, started)]);
        }

        let ranked = multi_pv > 1;
        let mut tb_cardinality = 0;
        let mut restrict_root = root_moves.is_some();
        if !ranked {
            tb_cardinality = self.begin_tablebase_search();
            let filter = match (prepared, self.syzygy.as_mut()) {
                (Some(root), Some(prober)) => root.ranking.as_ref().and_then(|ranking| {
                    if worker_index == 0 {
                        prober.record_root_hits(ranking.hits);
                    }
                    ranking
                        .filter
                        .as_ref()
                        .map(|filter| (filter.moves.clone(), filter.search_cardinality))
                }),
                (None, Some(prober)) => prober
                    .filter_root_moves_with_history(position, &legal_moves, history)
                    .map(|filter| (filter.moves, filter.search_cardinality)),
                (_, None) => None,
            };
            if let Some((moves, cardinality)) = filter {
                legal_moves = moves;
                tb_cardinality = cardinality;
                restrict_root = true;
            }
            if let Some(result) = self.mate_in_one_result(position, &legal_moves, stop, started) {
                return Ok(vec![result]);
            }
        }
        let line_count = multi_pv.min(legal_moves.len());
        let completed_lines: Vec<RootLine> = legal_moves
            .iter()
            .copied()
            .take(line_count)
            .map(|mv| (mv, 0, vec![mv]))
            .collect();
        self.evaluator
            .begin_search(position, MAX_SEARCH_PLY)
            .map_err(|_| SearchError::ResourceExhausted)?;
        if ranked {
            // Keep every requested line searchable and allow interior probes.
            tb_cardinality = self.begin_tablebase_search();
        }
        let mut context = self.root_context(history, limits, stop, started, tb_cardinality)?;
        context.single_reply_root = single_reply_root;
        context.attach_observer(&mut observer, worker_index == 0);
        if !ranked && restrict_root {
            context.root_moves = Some(std::mem::take(&mut legal_moves).into_boxed_slice());
        }

        Ok(context.run_root_iterations(
            position,
            worker_index,
            ranked.then_some(legal_moves.as_slice()),
            completed_lines,
        ))
    }
}
