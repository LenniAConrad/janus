//! Search limits resolved from `go` options and the clock.
//!
//! Turns a parsed `go` command and the configured `Move Overhead` into the
//! limits each search mode runs under: depth, node, movetime and clock
//! budgets, and the soft and hard ponder deadlines that are armed when a
//! `ponderhit` converts a pondering search into a timed one. The
//! overhead-capped soft target itself, `soft_target_after_overhead`, stays
//! in `main.rs` because the release export rewrites its documentation and one
//! attribute in place.

use super::protocol::GoOptions;
use super::{soft_target_after_overhead, SearchMode};
use janus_core::Position;
#[cfg(feature = "mcts")]
use janus_engine::MctsLimits;
use janus_engine::{clock_budgets, SearchClock, SearchLimits, MAX_DEPTH};
use std::sync::Arc;
use std::time::Duration;

/// UCI treats a zero node field as an omitted budget, including for queue and CLI admission.
fn node_limit(options: &GoOptions) -> Option<u64> {
    options.nodes.filter(|&nodes| nodes != 0)
}

/// Coordinator-owned transition state for one accepted ponder search.
///
/// Built by [`ponder_state`] and consumed in place by
/// [`transition_ponderhit`](super::coordinator::transition_ponderhit) when the matching `ponderhit` arrives.
pub(super) struct PonderState {
    /// Used for publishing an optional clock budget without replacing the
    /// search job.
    pub(super) deadline: Option<PonderDeadline>,
    /// Used for deciding whether ordinary finite-search completion is legal
    /// after `ponderhit`.
    pub(super) bounded_after_hit: bool,
}

/// One pending activation of the engine's shared live search clock.
///
/// Budgets start at the first `ponderhit`, not at search start. A hit already
/// received before admission leaves only the unspent budgets here, because the
/// live clock cannot represent an activation before its own construction.
pub(super) struct PonderDeadline {
    /// Used for activating the clock shared by every worker participating
    /// in the ponder search.
    pub(super) clock: Arc<SearchClock>,
    /// Used for publishing the optional alpha-beta soft target measured
    /// from `ponderhit`.
    pub(super) soft_time: Option<Duration>,
    /// Used for publishing the binding deadline measured from `ponderhit`.
    pub(super) hard_time: Duration,
}

/// Used for checking whether UCI requires an explicit `stop` before
/// releasing a move.
///
/// A bare `go` has no resource field and is therefore equivalent to
/// `go infinite`. Root filtering and clock increments alone do not bound work.
///
/// # Arguments
///
/// * `options` - parsed `go` fields
///
/// # Returns
///
/// `true` for `go infinite` or a `go` without any bounding resource field.
pub(super) fn is_unbounded_uci_search(options: &GoOptions) -> bool {
    options.infinite || (!has_bound_besides_mate(options) && options.mate.is_none())
}

/// Used for finding a `go` that ends by itself only where a mate exists.
///
/// `go mate N` with `N > 0` deepens until a completed iteration proves a
/// mate in at most `N` moves ([`alpha_beta_limits`]). In a position without
/// one, only `stop` or another bounding field ends it, so a caller that can
/// never send `stop`, such as the command-line form, must refuse it.
/// `mate 0` alone searches one ply and so ends by itself.
///
/// # Arguments
///
/// * `options` - parsed `go` fields
///
/// # Returns
///
/// `true` for a `go` whose only bounding field is a nonzero `mate`.
pub(super) fn is_bounded_only_by_mate(options: &GoOptions) -> bool {
    options.mate.is_some_and(|moves| moves > 0) && !has_bound_besides_mate(options)
}

/// Used for the bounding fields a `go` has apart from `mate`.
///
/// # Arguments
///
/// * `options` - parsed `go` fields
///
/// # Returns
///
/// `true` when a depth, node count, move time or either side's clock is set.
fn has_bound_besides_mate(options: &GoOptions) -> bool {
    options.depth.is_some()
        || node_limit(options).is_some()
        || options.move_time_ms.is_some()
        || options.white_time_ms.is_some()
        || options.black_time_ms.is_some()
}

/// Used for the side to move's remaining clock and increment from a `go`.
///
/// A `go` that gives either side's clock is a timed search for
/// [`is_unbounded_uci_search`], so the coordinator releases its move when the
/// search ends. A missing clock for the side to move therefore reads as a
/// spent one, zero milliseconds, which is also what a negative clock means.
/// Reading it as no clock at all, as the limit builders once did, gave
/// `go wtime 1000` with Black to move no time limit while the coordinator
/// still waited for the search to end by itself: it ran to the depth cap and
/// answered only on `stop` (`JAN-TM-04`).
///
/// # Arguments
///
/// * `options` - parsed `go` fields
/// * `position` - the root, whose side to move owns the clock
///
/// # Returns
///
/// The remaining milliseconds, `None` only when `go` named neither clock,
/// and the side to move's increment.
fn side_to_move_clock(options: &GoOptions, position: &Position) -> (Option<u64>, Option<u64>) {
    let (remaining, increment) = match position.side_to_move() {
        janus_core::Color::White => (options.white_time_ms, options.white_increment_ms),
        janus_core::Color::Black => (options.black_time_ms, options.black_increment_ms),
    };
    let timed = options.white_time_ms.is_some() || options.black_time_ms.is_some();
    (remaining.or(timed.then_some(0)), increment)
}

/// Used for building the coordinator half of one accepted `go ponder`
/// transition.
///
/// Resource fields decide whether the search remains bounded after `ponderhit`;
/// [`is_unbounded_uci_search`] ignores the `ponder` flag. Clock budgets become a
/// pending [`PonderDeadline`] when the fields provide one, without changing or
/// copying the accepted command's root-move list and diagnostics. When the hit
/// arrived before admission, its queue delay is deducted before activation;
/// time spent pondering before that hit never reduces the live budget.
///
/// # Arguments
///
/// * `options` - parsed `go` fields including the ponder flag
/// * `position` - search root deciding whose clock applies
/// * `move_overhead_ms` - configured clock overhead in milliseconds
/// * `clock_moves_to_go` - alpha-beta fallback when `go` omits `movestogo` or
///   sends `movestogo 0`
/// * `mode` - algorithm the ponder search runs
///
/// # Returns
///
/// Transition state consumed by the first matching `ponderhit`.
pub(super) fn ponder_state(
    options: &GoOptions,
    position: &Position,
    move_overhead_ms: u64,
    clock_moves_to_go: u32,
    mode: SearchMode,
) -> PonderState {
    let bounded_after_hit = !is_unbounded_uci_search(options);
    let deadline = deadline_budgets(options, position, move_overhead_ms, clock_moves_to_go, mode)
        .map(|(soft_time, hard_time)| {
            let clock = Arc::new(SearchClock::new());
            // A queued hit precedes this clock's epoch. activate_from clamps
            // such an origin to construction, so deduct the already spent
            // budget here rather than granting a fresh clock at admission.
            let spent = options
                .ponder_hit_at
                .map_or(Duration::ZERO, |hit| hit.elapsed());
            PonderDeadline {
                clock,
                soft_time: soft_time.map(|soft| soft.saturating_sub(spent)),
                hard_time: hard_time.saturating_sub(spent),
            }
        });
    PonderState {
        deadline,
        bounded_after_hit,
    }
}

/// Used for resolving the shared deadline policy for ordinary and ponder
/// searches.
///
/// Alpha-beta retains its paired soft/hard allocation and configured planning
/// horizon. MCTS keeps the default planning horizon and preserves the
/// existing conservative contract that treats the ordinary soft allocation as
/// its hard admission deadline between complete neural predictions. That
/// target pays at most a quarter of itself in `Move Overhead`
/// ([`soft_target_after_overhead`]), so it is also capped by the hard budget
/// less the whole overhead: uncapped, `go wtime 1000 movestogo 1` under a
/// 500 ms overhead kept 600 ms, and with the latency the overhead stands for
/// the move arrived after the flag. The cap binds only where the hard budget
/// exceeds the soft one by less than the overhead, and then lowers the
/// deadline by less than the overhead; at the default 10 ms and thirty-move
/// horizon that is a clock already below about 120 ms.
/// `movestogo 0` counts as no `movestogo`, as Stockfish reads it, so both
/// modes fall back to their planning horizon; read as one move, as the
/// allocator reads a zero, `go wtime 60000 movestogo 0` planned 48 s.
/// `movetime` takes precedence over either side's clock; `infinite` disables
/// all deadlines. The `ponder` flag is deliberately ignored so [`ponder_state`]
/// can prepare budgets for activation on ponderhit. Ordinary limit builders
/// leave pondering searches without a time limit.
///
/// # Arguments
///
/// * `options` - parsed `go` fields
/// * `position` - search root deciding whose clock applies
/// * `move_overhead_ms` - configured clock overhead in milliseconds
/// * `clock_moves_to_go` - alpha-beta fallback when `go` omits `movestogo` or
///   sends `movestogo 0`
/// * `mode` - algorithm whose clock policy applies
///
/// # Returns
///
/// `(soft, hard)` budget pair, or [`None`] when no deadline applies. The soft
/// target is present only for clocked alpha-beta and never exceeds its hard
/// deadline. This calculation does not start a clock or mutate the options.
pub(super) fn deadline_budgets(
    options: &GoOptions,
    position: &Position,
    move_overhead_ms: u64,
    clock_moves_to_go: u32,
    mode: SearchMode,
) -> Option<(Option<Duration>, Duration)> {
    if options.infinite {
        return None;
    }
    if let Some(milliseconds) = options.move_time_ms {
        return Some((None, movetime_deadline(milliseconds, move_overhead_ms)));
    }
    let (remaining, increment) = side_to_move_clock(options, position);
    let remaining = remaining?;
    let fallback = match mode {
        SearchMode::AlphaBeta => clock_moves_to_go,
        #[cfg(feature = "mcts")]
        SearchMode::Mcts => janus_engine::CLOCK_MOVES_TO_GO,
    };
    let moves_to_go = options.moves_to_go.filter(|&moves| moves > 0);
    let (soft, hard) = clock_budgets(
        remaining,
        increment.unwrap_or(0),
        moves_to_go.unwrap_or(fallback),
    );
    let overhead = Duration::from_millis(move_overhead_ms);
    // The hard bound pays the overhead in full. The capped soft target never
    // exceeds it, so neither mode's deadline reaches past the clock less
    // `Move Overhead`; MCTS runs that soft target as its deadline.
    let adjusted_hard = hard.saturating_sub(overhead);
    let adjusted_soft = soft_target_after_overhead(soft, overhead).min(adjusted_hard);
    match mode {
        #[cfg(feature = "mcts")]
        SearchMode::Mcts => Some((None, adjusted_soft)),
        SearchMode::AlphaBeta => Some((Some(adjusted_soft), adjusted_hard)),
    }
}

/// Used for resolving UCI search and clock fields into MCTS resource
/// limits.
///
/// `nodes` takes precedence over `depth`, which maps to `depth * 1024`
/// simulations after clamping to [`MAX_DEPTH`]. Infinite and ponder searches
/// stay unbounded in time. Otherwise [`deadline_budgets`] supplies the hard
/// deadline: overhead-adjusted `movetime` or the side-to-move soft allocation
/// with the overhead deduction capped by [`soft_target_after_overhead`], never
/// above the clock's hard budget less the whole overhead.
///
/// # Arguments
///
/// * `options` - parsed `go` fields
/// * `position` - search root deciding whose clock applies
/// * `move_overhead_ms` - configured clock overhead in milliseconds
///
/// # Returns
///
/// Resolved MCTS limits.
#[cfg(feature = "mcts")]
pub(super) fn mcts_limits(
    options: &GoOptions,
    position: &Position,
    move_overhead_ms: u64,
) -> MctsLimits {
    let max_simulations = node_limit(options).or_else(|| {
        options
            .depth
            .map(|depth| depth.clamp(1, u64::from(MAX_DEPTH)) * 1_024)
    });
    let limits = MctsLimits::simulations(max_simulations.unwrap_or(u64::MAX));

    if options.infinite || options.ponder {
        return limits;
    }
    if let Some((_, hard)) = deadline_budgets(
        options,
        position,
        move_overhead_ms,
        janus_engine::CLOCK_MOVES_TO_GO,
        SearchMode::Mcts,
    ) {
        return limits.with_time(hard);
    }
    limits
}

/// Used for resolving UCI search and clock fields into alpha-beta resource
/// limits.
///
/// `mate N` ends the search once a completed iteration proves a mate in at
/// most `N` moves ([`SearchLimits::with_mate_moves`]); it no longer caps the
/// depth at the `2 * N - 1` plies such a mate takes, which reductions and
/// pruning left blind to most quiet mates (`JAN-UCI-023`). Without an explicit
/// `depth` a mate search deepens to [`MAX_DEPTH`] until the mate, `stop` or
/// another limit ends it, as in Stockfish; `mate 0` alone searches one ply.
/// Infinite and ponder searches carry no time budget;
/// otherwise [`deadline_budgets`] supplies an overhead-adjusted hard deadline
/// for `movetime`, or paired soft/hard budgets for the side-to-move clock.
///
/// # Arguments
///
/// * `options` - parsed `go` fields
/// * `position` - search root deciding whose clock applies
/// * `move_overhead_ms` - configured clock overhead in milliseconds
/// * `clock_moves_to_go` - fallback divisor when `go` carries no `movestogo`
///   or `movestogo 0`
///
/// # Returns
///
/// Resolved alpha-beta limits.
pub(super) fn alpha_beta_limits(
    options: &GoOptions,
    position: &Position,
    move_overhead_ms: u64,
    clock_moves_to_go: u32,
) -> SearchLimits {
    let depth = match (options.depth, options.mate) {
        (Some(depth), _) => u8::try_from(depth.min(u64::from(MAX_DEPTH)))
            .unwrap_or(MAX_DEPTH)
            .max(1),
        // A mate in no moves cannot be proved; one ply still answers a move.
        (None, Some(0)) => 1,
        (None, _) => MAX_DEPTH,
    };
    let mut limits = SearchLimits::depth(depth);
    if let Some(moves) = options.mate {
        limits = limits.with_mate_moves(moves);
    }
    if let Some(nodes) = node_limit(options) {
        limits = limits.with_nodes(nodes);
    }
    if options.infinite || options.ponder {
        return limits;
    }
    if let Some((soft, hard)) = deadline_budgets(
        options,
        position,
        move_overhead_ms,
        clock_moves_to_go,
        SearchMode::AlphaBeta,
    ) {
        return match soft {
            Some(soft) => limits.with_clock(soft, hard),
            None => limits.with_time(hard),
        };
    }

    limits
}

/// Used for turning a `go movetime` request into the hard deadline the search
/// is given.
///
/// `movetime` is how long the GUI waits for `bestmove`, timed on its side of
/// the pipe, so the latency `Move Overhead` stands for is spent inside it just
/// as it is inside a clock. Cute Chess's and fastchess's `st=` controls allow
/// no margin by default, so a deadline at the full `movetime` loses the game on
/// any overshoot (`JAN-TM-01`). The deadline is a hard bound, so it pays the
/// overhead in full, as the clock's hard bound does (`alpha_beta_limits`); the
/// cap [`soft_target_after_overhead`] puts on a clock's deduction applies to
/// the soft target only, which a hard bound backs up and nothing backs up
/// here (`JAN-REVIEW-TM01-ZERO-SLACK`). An overhead that would leave less than
/// a quarter of `movetime` leaves that quarter instead: the first iteration
/// runs past any deadline anyway, and a zero deadline would make every such
/// answer a depth-one move. At the default 10 ms the overhead is paid in full
/// from a 14 ms `movetime` up.
///
/// # Arguments
///
/// * `milliseconds` - requested `movetime`; zero is read as one millisecond
/// * `move_overhead_ms` - configured `Move Overhead` in milliseconds
///
/// # Returns
///
/// The hard deadline: `movetime` less `Move Overhead`, but at least a quarter
/// of `movetime`, so never zero.
pub(super) fn movetime_deadline(milliseconds: u64, move_overhead_ms: u64) -> Duration {
    let movetime = Duration::from_millis(milliseconds.max(1));
    movetime
        .saturating_sub(Duration::from_millis(move_overhead_ms))
        .max(movetime / 4)
}
