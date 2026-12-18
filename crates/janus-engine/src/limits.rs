//! Search resource limits and deterministic clock allocation.
//!
//! [`SearchLimits`] bundles the depth, node, and wall-clock budgets accepted
//! by the searchers, [`SearchClock`] provides a one-shot live deadline shared
//! with a UCI coordinator, and the `clock_*` helpers turn a remaining game
//! clock into per-move soft and hard budgets.

// Parses untrusted input: failures are `Err`, never a panic. Tests keep their
// unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use crate::score::MAX_DEPTH;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Used for supplying the default planning horizon when UCI does not provide
/// `movestogo`.
///
/// Callers hand this thirty-move horizon to the clock allocators when the
/// protocol omits an explicit count.
pub const CLOCK_MOVES_TO_GO: u32 = 30;

/// Used for retaining clock time that tolerates scheduling and protocol
/// overhead.
///
/// The budget allocators avoid planning to spend the final 50 ms of the
/// remaining clock whenever the clock is large enough to preserve them.
/// Above 250 ms the [`CLOCK_SPEND_FIFTHS`] bound is the tighter of the two.
pub const CLOCK_RESERVE_MILLIS: u64 = 50;

/// Used for bounding any one move's budget to this many fifths of the
/// remaining clock.
///
/// The reserve alone let `movestogo 1` plan the whole clock less 50 ms, so the
/// last move before a repeating control (`40/4`) arrived with about 60 ms to
/// spare after `Move Overhead`, and one scheduling stall lost the game
/// (`JAN-TM-02`). Four fifths leaves a fifth of the clock. The bound binds only
/// near a control (`movestogo` of three or less) or when the increment is
/// about three quarters of the clock or more. With the default thirty-move
/// horizon it never binds at 1+0.01 or 10+0.1, at any clock; at 60+0.6 it
/// binds only below about 0.8 s.
pub const CLOCK_SPEND_FIFTHS: u64 = 4;

/// One-shot wall clock that can be activated after a search has started.
///
/// Ponder searches share this clock with their UCI coordinator. Activation
/// publishes the soft and hard budgets atomically from the search's point of
/// view, and elapsed time begins at activation rather than construction. The
/// clock cannot be reset or extended, which prevents repeated protocol events
/// from silently changing an accepted search deadline.
#[derive(Debug)]
pub struct SearchClock {
    /// Used for encoding the activation instant without a lock.
    ///
    /// All atomic timestamps are nanosecond offsets from this monotonic
    /// epoch captured at construction.
    epoch: Instant,
    /// Used for tracking the atomic publication state.
    ///
    /// Zero is inactive, one is publishing, and two is fully active.
    state: AtomicU8,
    /// Used for recording the nanoseconds from `epoch` at which the live
    /// budget became active.
    ///
    /// Meaningful only once `state` has reached the active value.
    activation_nanos: AtomicU64,
    /// Used for storing the soft budget in nanoseconds.
    ///
    /// Holds [`NO_SOFT_BUDGET`] when no soft target was published.
    soft_nanos: AtomicU64,
    /// Used for storing the hard budget in nanoseconds measured from
    /// activation.
    hard_nanos: AtomicU64,
}

/// Used for distinguishing an absent soft target from a zero-duration target.
///
/// [`SearchClock::activate`] saturates a soft target at [`MAX_SOFT_NANOS`],
/// so a published target never collides with this sentinel value.
const NO_SOFT_BUDGET: u64 = u64::MAX;

/// Used for the largest soft target the clock publishes, one nanosecond
/// below [`NO_SOFT_BUDGET`]; about 584 years, so no game reaches it.
const MAX_SOFT_NANOS: u64 = NO_SOFT_BUDGET - 1;

impl SearchClock {
    /// Used for creating an inactive one-shot clock.
    ///
    /// The clock records its monotonic epoch at construction but publishes no
    /// budget until [`Self::activate`] succeeds.
    ///
    /// # Returns
    ///
    /// An inactive clock ready for its single permitted activation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            state: AtomicU8::new(0),
            activation_nanos: AtomicU64::new(0),
            soft_nanos: AtomicU64::new(NO_SOFT_BUDGET),
            hard_nanos: AtomicU64::new(0),
        }
    }

    /// Used for activating the clock with budgets measured from this call.
    ///
    /// Returns `true` only for the caller that performs the one permitted
    /// activation. A soft budget greater than the hard budget is rejected. A
    /// budget beyond the clock's nanosecond range saturates, the hard one at
    /// `u64::MAX` nanoseconds and the soft one just below the absent-target
    /// sentinel, so a huge clock behaves like a very long one. Rejecting it
    /// instead stopped a `go ponder wtime 100000000000000 movestogo 1` search
    /// the moment `ponderhit` arrived. Publication is a two-step atomic
    /// handshake, so readers never observe a partially written budget.
    ///
    /// # Arguments
    ///
    /// * `soft` - optional soft target measured from this call
    /// * `hard` - hard deadline measured from this call
    ///
    /// # Returns
    ///
    /// `true` when this call performed the single permitted activation.
    pub fn activate(&self, soft: Option<Duration>, hard: Duration) -> bool {
        self.activate_from(Instant::now(), soft, hard)
    }

    /// Used for activating the clock with budgets measured from `origin`, the
    /// instant the event that activates it was read, so the time it waited to
    /// be processed counts against the budgets (`JAN-REVIEW-TM03-PONDERHIT`).
    ///
    /// An `origin` before the clock was constructed counts from construction:
    /// the clock cannot measure earlier. Otherwise this is [`Self::activate`].
    ///
    /// # Arguments
    ///
    /// * `origin` - instant the budgets are measured from
    /// * `soft` - optional soft target measured from `origin`
    /// * `hard` - hard deadline measured from `origin`
    ///
    /// # Returns
    ///
    /// `true` when this call performed the single permitted activation.
    pub fn activate_from(&self, origin: Instant, soft: Option<Duration>, hard: Duration) -> bool {
        let hard_nanos = duration_nanos(hard);
        let soft_nanos = match soft {
            Some(value) if value <= hard => duration_nanos(value).min(MAX_SOFT_NANOS),
            Some(_) => return false,
            None => NO_SOFT_BUDGET,
        };
        if self
            .state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        self.activation_nanos.store(
            duration_nanos(origin.saturating_duration_since(self.epoch)),
            Ordering::Relaxed,
        );
        self.soft_nanos.store(soft_nanos, Ordering::Relaxed);
        self.hard_nanos.store(hard_nanos, Ordering::Relaxed);
        self.state.store(2, Ordering::Release);
        true
    }

    /// Used for checking whether a complete budget publication has occurred.
    ///
    /// # Returns
    ///
    /// `true` once [`Self::activate`] has fully published a budget.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.state.load(Ordering::Acquire) == 2
    }

    /// Reconstructs the published origin from its offset within this clock's epoch.
    fn activated_at(&self) -> Option<Instant> {
        if !self.is_active() {
            return None;
        }
        let offset = self.activation_nanos.load(Ordering::Relaxed);
        Some(self.epoch + Duration::from_nanos(offset))
    }

    /// Used for reading the published soft budget together with the live
    /// elapsed time.
    ///
    /// # Returns
    ///
    /// The soft budget paired with elapsed time since activation, or `None`
    /// when the clock is inactive or was activated without a soft target.
    pub(crate) fn soft_state(&self) -> Option<(Duration, Duration)> {
        let elapsed = self.activated_at()?.elapsed();
        let soft = self.soft_nanos.load(Ordering::Relaxed);
        (soft != NO_SOFT_BUDGET).then(|| (Duration::from_nanos(soft), elapsed))
    }

    /// Used for checking whether the active hard budget has elapsed.
    ///
    /// # Returns
    ///
    /// `true` when the clock is active and no hard-deadline room remains.
    pub(crate) fn hard_expired(&self) -> bool {
        self.hard_remaining() == Some(Duration::ZERO)
    }

    /// Returns the published activation instant and hard budget, or `None`
    /// while the clock is inactive. Both are fixed by the first activation.
    #[must_use]
    pub fn hard_budget(&self) -> Option<(Instant, Duration)> {
        let origin = self.activated_at()?;
        let hard = Duration::from_nanos(self.hard_nanos.load(Ordering::Relaxed));
        Some((origin, hard))
    }

    /// Used for measuring the remaining hard-deadline room.
    ///
    /// # Returns
    ///
    /// Time left before the hard deadline, saturating at zero, or `None`
    /// while the clock is inactive.
    pub(crate) fn hard_remaining(&self) -> Option<Duration> {
        let (origin, hard) = self.hard_budget()?;
        Some(hard.saturating_sub(origin.elapsed()))
    }
}

impl Default for SearchClock {
    /// Used for creating an inactive one-shot clock.
    ///
    /// Equivalent to [`SearchClock::new`].
    ///
    /// # Returns
    ///
    /// An inactive clock ready for its single permitted activation.
    fn default() -> Self {
        Self::new()
    }
}

/// Used for converting a duration into the atomic clock's bounded nanosecond
/// domain.
///
/// Durations beyond `u64::MAX` nanoseconds saturate to `u64::MAX`, about 584
/// years, which [`SearchClock::activate`] publishes as a hard budget and
/// lowers by one nanosecond for a soft one.
///
/// # Arguments
///
/// * `duration` - duration to convert
///
/// # Returns
///
/// Whole nanoseconds, saturated to `u64::MAX`.
fn duration_nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Resource limits for one search.
///
/// Fixed depth, node, and wall-clock budgets combine with an optional shared
/// [`SearchClock`] whose deadline may be activated while the search is
/// already running. Every limit that is present binds independently.
#[derive(Clone, Debug)]
pub struct SearchLimits {
    /// Used for bounding the completed iterative-deepening depth.
    ///
    /// Must lie in `1..=`[`MAX_DEPTH`] for [`Self::is_valid`] to accept the
    /// limits.
    pub depth: u8,
    /// Used for capping the number of visited nodes.
    ///
    /// Zero means unlimited.
    pub max_nodes: u64,
    /// Used for enforcing a hard wall-clock limit.
    ///
    /// `None` means unlimited.
    pub hard_time: Option<Duration>,
    /// Used for targeting a soft clock budget consulted between completed
    /// iterations.
    ///
    /// Valid only alongside a hard deadline that is at least as large.
    pub soft_time: Option<Duration>,
    /// Used for holding an optional one-shot deadline activated while the
    /// search is already live.
    ///
    /// Shared with the UCI coordinator through an [`Arc`].
    live_clock: Option<Arc<SearchClock>>,
    /// Used for measuring every time budget from the moment the request
    /// arrived rather than from when the search began.
    ///
    /// `None` starts the clock when the search starts. The UCI shell sets the
    /// instant its reader read the `go` line, so time spent queued behind the
    /// previous search, spawning the job thread and admitting helpers counts
    /// against the budget as it does on the caller's clock (`JAN-TM-03`).
    pub origin: Option<Instant>,
    /// Used for opting the main worker into periodic in-iteration progress
    /// reports through the search observer.
    ///
    /// `None`, the default, reports nothing between completed iterations. With
    /// `Some(interval)` the main worker delivers a progress [`SearchInfo`]
    /// (one whose `current_move` is set) whenever at least `interval` has
    /// passed since the search started or since the previous report of either
    /// kind, so iterations that finish faster than the interval stay silent.
    /// Reports are polled at the search's existing periodic node boundary, so
    /// the effective period can exceed `interval` by up to one polling
    /// interval of nodes. Helper searches never report, and enabling this
    /// changes neither the searched tree, the node count nor the result
    /// (`JAN-UCI-011`).
    ///
    /// [`SearchInfo`]: crate::SearchInfo
    pub progress_interval: Option<Duration>,
    /// Used for publishing a helper's visited nodes while it searches, so the
    /// main worker's reports can count the whole pool rather than only itself.
    ///
    /// `None`, the default, publishes nothing. With a tally attached the search
    /// adds one periodic stop-check interval of nodes to it each time its own
    /// count reaches a multiple of that interval, so the tally never
    /// exceeds the nodes the search has really visited and the exact count
    /// still arrives in the search's result. Publishing reads no clock and
    /// changes neither the searched tree, the node count nor the result
    /// (`JAN-UCI-06`).
    node_tally: Option<Arc<AtomicU64>>,
    /// Used for ending the search once a completed iteration proves a mate
    /// for the side to move in at most this many moves.
    ///
    /// `None`, the default, never ends a search on its score. The check runs
    /// only after an iteration completes, on its best line, so it shortens
    /// the search without changing what any iteration searches; ending this
    /// way is a natural finish, not a cut, and leaves the result's `stopped`
    /// clear. A mate against the side to move, or a longer one, never ends
    /// it. See [`Self::with_mate_moves`].
    mate_moves: Option<u8>,
}

impl PartialEq for SearchLimits {
    /// Used for comparing fixed budgets, the origin, the progress interval and
    /// the identities of an optional live clock and node tally.
    ///
    /// Limits carrying live clocks are equal only when both share the same
    /// [`SearchClock`] allocation via [`Arc::ptr_eq`], and likewise for node
    /// tallies.
    ///
    /// # Arguments
    ///
    /// * `other` - limits to compare against
    ///
    /// # Returns
    ///
    /// `true` when all fixed budgets and origins match and any live clocks and
    /// node tallies are the same allocations.
    fn eq(&self, other: &Self) -> bool {
        self.depth == other.depth
            && self.max_nodes == other.max_nodes
            && self.hard_time == other.hard_time
            && self.soft_time == other.soft_time
            && self.origin == other.origin
            && self.progress_interval == other.progress_interval
            && self.mate_moves == other.mate_moves
            && match (&self.live_clock, &other.live_clock) {
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                (None, None) => true,
                _ => false,
            }
            && match (&self.node_tally, &other.node_tally) {
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for SearchLimits {}

impl SearchLimits {
    /// Used for creating depth-only limits.
    ///
    /// Call [`Self::is_valid`] before passing user-derived values to a
    /// searcher.
    ///
    /// # Arguments
    ///
    /// * `depth` - maximum completed iterative-deepening depth
    ///
    /// # Returns
    ///
    /// Limits with only the depth bound set.
    #[must_use]
    pub const fn depth(depth: u8) -> Self {
        Self {
            depth,
            max_nodes: 0,
            hard_time: None,
            soft_time: None,
            live_clock: None,
            origin: None,
            progress_interval: None,
            node_tally: None,
            mate_moves: None,
        }
    }

    /// Used for measuring the time budgets from an earlier instant than the
    /// search's own start, such as when a `go` command was read.
    ///
    /// # Arguments
    ///
    /// * `origin` - instant the budgets run from
    ///
    /// # Returns
    ///
    /// The limits with [`Self::origin`] set.
    #[must_use]
    pub const fn with_origin(mut self, origin: Instant) -> Self {
        self.origin = Some(origin);
        self
    }

    /// Used for opting the main worker into periodic progress reports while a
    /// long iteration is still running.
    ///
    /// Without this call no report is ever produced between completed
    /// iterations. See [`Self::progress_interval`] for the rate rule; the
    /// searched tree, node counts, best moves and scores are bit-identical
    /// with and without it.
    ///
    /// # Arguments
    ///
    /// * `interval` - minimum time between reports; [`Duration::ZERO`] reports
    ///   at every polling node and is meant for tests
    ///
    /// # Returns
    ///
    /// The limits with [`Self::progress_interval`] set.
    #[must_use]
    pub const fn with_progress_interval(mut self, interval: Duration) -> Self {
        self.progress_interval = Some(interval);
        self
    }

    /// Used for fixing the instant a search measures its budgets and its
    /// reported time from.
    ///
    /// # Returns
    ///
    /// [`Self::origin`] when set, otherwise the current instant.
    #[must_use]
    pub fn started_at(&self) -> Instant {
        self.origin.unwrap_or_else(Instant::now)
    }

    /// Used for adding a visited-node limit.
    ///
    /// Zero disables the limit.
    ///
    /// # Arguments
    ///
    /// * `max_nodes` - node cap, or zero for unlimited
    ///
    /// # Returns
    ///
    /// The limits with the node cap applied.
    #[must_use]
    pub const fn with_nodes(mut self, max_nodes: u64) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Used for adding a hard per-move time limit.
    ///
    /// This clears neither a node cap nor an existing soft target.
    ///
    /// # Arguments
    ///
    /// * `hard_time` - hard wall-clock deadline for the move
    ///
    /// # Returns
    ///
    /// The limits with the hard deadline applied.
    #[must_use]
    pub const fn with_time(mut self, hard_time: Duration) -> Self {
        self.hard_time = Some(hard_time);
        self
    }

    /// Used for adding paired soft and hard clock limits.
    ///
    /// A valid soft target must not exceed the hard deadline;
    /// [`Self::is_valid`] rejects the pair otherwise.
    ///
    /// # Arguments
    ///
    /// * `soft_time` - soft clock target consulted between iterations
    /// * `hard_time` - hard wall-clock deadline for the move
    ///
    /// # Returns
    ///
    /// The limits with both clock budgets applied.
    #[must_use]
    pub const fn with_clock(mut self, soft_time: Duration, hard_time: Duration) -> Self {
        self.soft_time = Some(soft_time);
        self.hard_time = Some(hard_time);
        self
    }

    /// Used for adding a shared one-shot clock for a later live deadline
    /// transition.
    ///
    /// Fixed time limits, when also present, remain independently binding.
    ///
    /// # Arguments
    ///
    /// * `clock` - shared clock that a coordinator may activate later
    ///
    /// # Returns
    ///
    /// The limits with the live clock attached.
    #[must_use]
    pub fn with_live_clock(mut self, clock: Arc<SearchClock>) -> Self {
        self.live_clock = Some(clock);
        self
    }

    /// Used for letting a helper search publish its visited nodes to a tally
    /// the main worker reads while both still run.
    ///
    /// The search adds one periodic stop-check interval of nodes to the tally
    /// each time its own count reaches a multiple of that interval, so the
    /// tally is only ever added to and never exceeds the nodes the search has
    /// visited; its result still carries the exact count. The searched tree,
    /// node count and result are unchanged.
    ///
    /// # Arguments
    ///
    /// * `tally` - shared counter, normally one per pool and search
    ///
    /// # Returns
    ///
    /// The limits with the node tally attached.
    #[must_use]
    pub fn with_node_tally(mut self, tally: Arc<AtomicU64>) -> Self {
        self.node_tally = Some(tally);
        self
    }

    /// Used for ending the search as soon as a completed iteration proves a
    /// mate in at most `moves` moves for the side to move: UCI `go mate N`.
    ///
    /// Reductions and pruning can miss mates at their nominal depth.
    /// Keep deepening until the target is proved or another limit ends the search.
    ///
    /// # Arguments
    ///
    /// * `moves` - longest mate, in moves, that ends the search; `0` is
    ///   accepted and can never be satisfied
    ///
    /// # Returns
    ///
    /// The limits with the mate target set.
    #[must_use]
    pub const fn with_mate_moves(mut self, moves: u8) -> Self {
        self.mate_moves = Some(moves);
        self
    }

    /// Used for the mate target set by [`Self::with_mate_moves`].
    ///
    /// # Returns
    ///
    /// The longest mate, in moves, that ends the search, if one is set.
    #[must_use]
    pub const fn mate_moves(&self) -> Option<u8> {
        self.mate_moves
    }

    /// Used for testing a completed iteration's best score against the mate
    /// target.
    ///
    /// # Arguments
    ///
    /// * `score` - best root score of a completed iteration, in the root
    ///   side's frame
    ///
    /// # Returns
    ///
    /// `true` when a target is set and `score` is a mate for the side to move
    /// in at least one and at most the target's moves.
    #[must_use]
    pub fn mate_target_reached(&self, score: i32) -> bool {
        match (self.mate_moves, crate::score::mate_moves(score)) {
            (Some(target), Some(moves)) => moves >= 1 && moves <= i32::from(target),
            _ => false,
        }
    }

    /// Used for checking whether all invariants required by the searcher
    /// hold.
    ///
    /// Depth must be in `1..=`[`MAX_DEPTH`]. A soft target is valid only when
    /// a hard deadline exists and is at least as large.
    ///
    /// # Returns
    ///
    /// `true` when the limits satisfy every searcher invariant.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        if self.depth == 0 || self.depth > MAX_DEPTH {
            return false;
        }
        match (self.soft_time, self.hard_time) {
            (Some(soft), Some(hard)) => soft <= hard,
            (Some(_), None) => false,
            _ => true,
        }
    }

    /// Used for asking whether any hard deadline governs the search.
    ///
    /// Constant for one search: a live clock is attached before the search
    /// starts, even when it is activated later.
    ///
    /// # Returns
    ///
    /// `true` when a fixed hard limit or a live clock is attached, so
    /// [`Self::hard_expired`] can ever report `true`.
    pub(crate) const fn has_hard_clock(&self) -> bool {
        self.hard_time.is_some() || self.live_clock.is_some()
    }

    /// Used for checking whether either the fixed or the activated hard
    /// deadline has elapsed.
    ///
    /// # Arguments
    ///
    /// * `elapsed` - time since the instant the fixed deadline runs from:
    ///   [`Self::started_at`], the origin when one is set
    ///
    /// # Returns
    ///
    /// `true` when `elapsed` has reached the fixed hard limit or an attached
    /// live clock has expired.
    pub(crate) fn hard_expired(&self, elapsed: Duration) -> bool {
        self.hard_time.is_some_and(|hard| elapsed >= hard)
            || self
                .live_clock
                .as_ref()
                .is_some_and(|clock| clock.hard_expired())
    }

    /// Used for reading the activated clock's optional soft budget and
    /// elapsed time.
    ///
    /// # Returns
    ///
    /// The live clock's soft budget paired with its elapsed time, or `None`
    /// when no clock is attached, the clock is inactive, or no soft target
    /// was published.
    pub(crate) fn live_soft_state(&self) -> Option<(Duration, Duration)> {
        self.live_clock.as_ref()?.soft_state()
    }

    /// Used for adding a block of visited nodes to an attached node tally.
    ///
    /// Does nothing without a tally. The caller passes only nodes it has
    /// already visited, which keeps the tally a lower bound of the search's
    /// own count.
    ///
    /// # Arguments
    ///
    /// * `nodes` - newly visited nodes not yet published
    pub(crate) fn publish_nodes(&self, nodes: u64) {
        if let Some(tally) = &self.node_tally {
            tally.fetch_add(nodes, Ordering::Relaxed);
        }
    }
}

impl Default for SearchLimits {
    /// Used for returning the bounded default limits.
    ///
    /// The default is depth 3, 250,000 nodes, and a five-second hard limit.
    ///
    /// # Returns
    ///
    /// The bounded default limits.
    fn default() -> Self {
        Self::depth(3)
            .with_nodes(250_000)
            .with_time(Duration::from_secs(5))
    }
}

/// Used for computing the increment share spent by both clock allocators.
///
/// The share is three quarters of the increment, computed as
/// `increment * 3 / 4` in integer math with a saturating multiplication so
/// hostile protocol values bound the result instead of overflowing.
///
/// # Arguments
///
/// * `increment_millis` - per-move increment in milliseconds
///
/// # Returns
///
/// The increment share in milliseconds, saturating at `u64::MAX / 4`.
const fn increment_share_millis(increment_millis: u64) -> u64 {
    increment_millis.saturating_mul(3) / 4
}

/// Used for computing the normal per-move target from a remaining game clock.
///
/// The allocator spends one planning-horizon share plus three quarters of the
/// increment (`inc * 3 / 4` in saturating integer math),
/// never more than [`CLOCK_SPEND_FIFTHS`] fifths of the clock and retaining
/// [`CLOCK_RESERVE_MILLIS`] whenever the clock permits. Zero
/// `moves_to_go` means one move rather than division by zero. Arithmetic
/// saturates for hostile protocol values.
///
/// # Arguments
///
/// * `remaining_millis` - remaining clock time in milliseconds
/// * `increment_millis` - per-move increment in milliseconds
/// * `moves_to_go` - moves until the next time control; zero is treated as one
///
/// # Returns
///
/// Soft per-move budget in milliseconds; zero only for an empty clock.
#[must_use]
pub fn clock_budget_millis(remaining_millis: u64, increment_millis: u64, moves_to_go: u32) -> u64 {
    if remaining_millis == 0 {
        return 0;
    }
    let divisor = u64::from(moves_to_go.max(1));
    remaining_millis
        .saturating_div(divisor)
        .saturating_add(increment_share_millis(increment_millis))
        .max(1)
        .min(spendable_millis(remaining_millis))
}

/// Used for bounding any per-move budget by the clock one move may spend.
///
/// That is the smaller of the clock less [`CLOCK_RESERVE_MILLIS`] and
/// [`CLOCK_SPEND_FIFTHS`] fifths of the clock (rounded down, computed without
/// overflow), so neither a final move before a control nor an increment
/// larger than the clock plans to run the clock out.
///
/// # Arguments
///
/// * `remaining_millis` - remaining clock time in milliseconds
///
/// # Returns
///
/// The spendable share, or one millisecond when the clock is no larger than
/// the reserve.
fn spendable_millis(remaining_millis: u64) -> u64 {
    let fifths =
        remaining_millis / 5 * CLOCK_SPEND_FIFTHS + remaining_millis % 5 * CLOCK_SPEND_FIFTHS / 5;
    remaining_millis
        .saturating_sub(CLOCK_RESERVE_MILLIS)
        .min(fifths)
        .max(1)
}

/// Used for computing the hard deadline paired with [`clock_budget_millis`].
///
/// The extension is at most four times the soft target, one quarter of the
/// remaining clock plus three quarters of the increment, and the share one
/// move may spend ([`CLOCK_SPEND_FIFTHS`] fifths of the clock, less
/// [`CLOCK_RESERVE_MILLIS`] where that is smaller); the smallest of the three
/// wins and never falls below the soft target, which obeys the same bound.
///
/// # Arguments
///
/// * `remaining_millis` - remaining clock time in milliseconds
/// * `increment_millis` - per-move increment in milliseconds
/// * `moves_to_go` - moves until the next time control; zero is treated as one
///
/// # Returns
///
/// Hard per-move deadline in milliseconds, at least the soft budget; zero
/// only for an empty clock.
#[must_use]
pub fn clock_hard_budget_millis(
    remaining_millis: u64,
    increment_millis: u64,
    moves_to_go: u32,
) -> u64 {
    let soft = clock_budget_millis(remaining_millis, increment_millis, moves_to_go);
    if soft == 0 {
        return 0;
    }
    let quarter_clock = (remaining_millis / 4)
        .saturating_add(increment_share_millis(increment_millis))
        .max(1);
    let extension = soft
        .saturating_mul(4)
        .min(quarter_clock)
        .min(spendable_millis(remaining_millis));
    soft.max(extension)
}

/// Used for producing `(soft, hard)` durations for a clock-based search.
///
/// Combines [`clock_budget_millis`] and [`clock_hard_budget_millis`] on the
/// same inputs.
///
/// # Arguments
///
/// * `remaining_millis` - remaining clock time in milliseconds
/// * `increment_millis` - per-move increment in milliseconds
/// * `moves_to_go` - moves until the next time control; zero is treated as one
///
/// # Returns
///
/// Soft and hard budgets as durations, in that order.
#[must_use]
pub fn clock_budgets(
    remaining_millis: u64,
    increment_millis: u64,
    moves_to_go: u32,
) -> (Duration, Duration) {
    let soft = clock_budget_millis(remaining_millis, increment_millis, moves_to_go);
    let hard = clock_hard_budget_millis(remaining_millis, increment_millis, moves_to_go);
    (Duration::from_millis(soft), Duration::from_millis(hard))
}

/// Unit tests for the search limits and clock allocation.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
