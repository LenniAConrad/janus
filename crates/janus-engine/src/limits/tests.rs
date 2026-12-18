//! Unit tests for the search limits and clock allocation.

use super::*;

/// Used for proving a search measures its budget from the origin it was
/// given, not from its own start (`JAN-TM-03`): with the request a second
/// old and a 200 ms deadline, the deadline has passed before the search
/// begins, so it stops as soon as the first iteration (which the clock
/// never interrupts) is complete, and it reports the time since the
/// origin.
#[test]
fn a_search_measures_its_deadline_from_the_origin() {
    let origin = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .expect("the monotonic clock is more than a second past its epoch");
    let limits = SearchLimits::depth(MAX_DEPTH)
        .with_time(Duration::from_millis(200))
        .with_origin(origin);
    assert_eq!(limits.started_at(), origin);
    let position = janus_core::Position::start();
    let result = crate::AlphaBeta::new(crate::Classical)
        .search(&position, limits)
        .expect("the limits are valid");
    assert_eq!(result.depth, 1);
    assert!(
        result.elapsed >= Duration::from_secs(1),
        "{:?}",
        result.elapsed
    );
    assert!(SearchLimits::depth(1).origin.is_none());
}

/// Used for verifying that the hard budget never claims the whole remaining clock.
///
/// Flagging is the one time-management failure that cannot be recovered
/// from. This sweeps the
/// short time controls the brief names — 1+0 and anything with a 0.1 s
/// increment — plus the degenerate ends of the range, and requires two
/// properties at every point: the hard budget is at least the soft one,
/// so the search is never told to stop thinking before its own target;
/// and the hard budget leaves [`CLOCK_RESERVE_MILLIS`] of the clock
/// unspent whenever the clock is large enough to hold it, which is the
/// margin the UCI layer then spends on `Move Overhead`.
#[test]
fn hard_clock_budget_always_leaves_the_reserve_unspent() {
    // 1+0 and 0.1 s increments at every stage of burning the clock down,
    // plus a zero clock, a zero increment, and a clock below the reserve.
    let remainings = [
        0, 1, 10, 49, 50, 51, 100, 250, 1_000, 5_000, 10_000, 60_000, 600_000,
    ];
    let increments = [0, 10, 100, 1_000];
    let moves_to_go = [0, 1, 2, 3, 30, 200];
    for &remaining in &remainings {
        for &increment in &increments {
            for &to_go in &moves_to_go {
                let soft = clock_budget_millis(remaining, increment, to_go);
                let hard = clock_hard_budget_millis(remaining, increment, to_go);
                assert!(
                    hard >= soft,
                    "hard {hard} below soft {soft} at {remaining}+{increment} \
                     movestogo {to_go}"
                );
                if remaining > CLOCK_RESERVE_MILLIS {
                    assert!(
                        hard <= remaining - CLOCK_RESERVE_MILLIS,
                        "hard {hard} spends into the {CLOCK_RESERVE_MILLIS} ms \
                         reserve at {remaining}+{increment} movestogo {to_go}"
                    );
                } else {
                    assert!(
                        hard <= remaining,
                        "hard {hard} exceeds the whole {remaining} ms clock \
                         at increment {increment} movestogo {to_go}"
                    );
                }
                let (soft_duration, hard_duration) = clock_budgets(remaining, increment, to_go);
                assert_eq!(soft_duration.as_millis(), u128::from(soft));
                assert_eq!(hard_duration.as_millis(), u128::from(hard));
            }
        }
    }
}

/// Used for proving no move plans more than four fifths of the clock
/// (`JAN-TM-02`).
///
/// The reserve alone let `movestogo 1` plan the whole clock less 50 ms, which
/// left about 60 ms after `Move Overhead` before a repeating control. The
/// sweep covers the last three moves before a control, the default horizon,
/// increments up to ten times the clock, and clocks from empty to ten
/// minutes; one millisecond is the floor a live clock always gets.
#[test]
fn no_move_plans_more_than_four_fifths_of_the_clock() {
    let remainings = [
        0, 1, 49, 50, 100, 249, 250, 251, 333, 1_000, 4_000, 10_000, 60_000, 600_000,
    ];
    for remaining in remainings {
        let bound = (remaining * 4 / 5).max(remaining.min(1));
        for increment in [0, 10, 100, 1_000, 10_000] {
            for to_go in [0, 1, 2, 3, 30, 200] {
                let hard = clock_hard_budget_millis(remaining, increment, to_go);
                let soft = clock_budget_millis(remaining, increment, to_go);
                assert!(
                    soft <= hard && hard <= bound,
                    "soft {soft} hard {hard} above {bound} at {remaining}+{increment} \
                     movestogo {to_go}"
                );
            }
        }
    }
    // The move before a control: a fifth of a one-second clock stays unspent.
    assert_eq!(
        clock_budgets(1_000, 0, 1),
        (Duration::from_millis(800), Duration::from_millis(800))
    );
    // Below 250 ms the reserve is the tighter bound, as before.
    assert_eq!(clock_hard_budget_millis(200, 0, 1), 150);
}

/// Used for proving the four-fifths bound changes nothing at the controls
/// matches are played at.
///
/// At 1+0.01 and 10+0.1 with the default thirty-move horizon, every clock from
/// empty to ten minutes gets exactly the budgets the reserve-only allocator
/// gave, written out here, so the bound cannot have moved a measured result.
#[test]
fn the_default_horizon_at_match_controls_never_reaches_the_bound() {
    let reserve_only = |remaining: u64, increment: u64| {
        if remaining == 0 {
            return (0, 0);
        }
        let spendable = remaining.saturating_sub(CLOCK_RESERVE_MILLIS).max(1);
        let share = increment * 3 / 4;
        let soft = (remaining / u64::from(CLOCK_MOVES_TO_GO) + share)
            .max(1)
            .min(spendable);
        let extension = (soft * 4)
            .min((remaining / 4 + share).max(1))
            .min(spendable);
        (soft, soft.max(extension))
    };
    for increment in [10, 100] {
        for remaining in (0..=600_000).step_by(7) {
            assert_eq!(
                (
                    clock_budget_millis(remaining, increment, CLOCK_MOVES_TO_GO),
                    clock_hard_budget_millis(remaining, increment, CLOCK_MOVES_TO_GO),
                ),
                reserve_only(remaining, increment),
                "{remaining}+{increment}"
            );
        }
    }
}

/// Used for verifying that a clock that is already down to nothing still yields a budget
/// the search can act on rather than a zero that reads as "no limit".
///
/// `SearchLimits::hard_time` of zero would be indistinguishable from an
/// expired deadline, and FIX-530 is what makes an expired deadline still
/// produce a searched move; this pins the allocator's half of that.
#[test]
fn an_exhausted_clock_still_produces_a_bounded_budget() {
    for remaining in [0_u64, 1, 10, 50] {
        let (soft, hard) = clock_budgets(remaining, 0, 30);
        assert!(
            hard.as_millis() <= u128::from(remaining),
            "hard budget {hard:?} exceeds a {remaining} ms clock"
        );
        assert!(soft <= hard, "soft {soft:?} above hard {hard:?}");
    }
}

/// Used for verifying that [`SearchLimits::default`] matches the Java
/// search contract.
///
/// The contract is depth 3, 250,000 nodes, and a five-second hard limit,
/// and the default must validate.
#[test]
fn defaults_match_the_java_search_contract() {
    assert_eq!(SearchLimits::default().depth, 3);
    assert_eq!(SearchLimits::default().max_nodes, 250_000);
    assert_eq!(
        SearchLimits::default().hard_time,
        Some(Duration::from_secs(5))
    );
    assert!(SearchLimits::default().is_valid());
}

/// Used for verifying that the clock allocators preserve the reserve and
/// always grant at least one millisecond on a live clock.
///
/// An empty clock yields a zero budget instead of the minimum move. The
/// pinned values use the 2026-07-24 `increment * 3 / 4` coefficient.
#[test]
fn clock_budget_preserves_reserve_and_a_minimum_move() {
    assert_eq!(clock_budget_millis(10_000, 1_000, 30), 1_083);
    assert_eq!(clock_hard_budget_millis(10_000, 1_000, 30), 3_250);
    assert_eq!(clock_budget_millis(25, 0, 30), 1);
    assert_eq!(clock_hard_budget_millis(25, 0, 30), 1);
    assert_eq!(clock_budget_millis(0, 100, 30), 0);
}

/// Used for pinning the retuned increment coefficient at the 10+0.1 and
/// 60+0.6 development time controls.
///
/// With the default thirty-move horizon, 10s+100ms allocates a 408 ms
/// soft target under a 1,632 ms hard deadline, and 60s+600ms allocates
/// 2,450 ms under 9,800 ms.
#[test]
fn development_time_controls_match_the_retuned_increment_share() {
    assert_eq!(clock_budget_millis(10_000, 100, CLOCK_MOVES_TO_GO), 408);
    assert_eq!(
        clock_hard_budget_millis(10_000, 100, CLOCK_MOVES_TO_GO),
        1_632
    );
    assert_eq!(clock_budget_millis(60_000, 600, CLOCK_MOVES_TO_GO), 2_450);
    assert_eq!(
        clock_hard_budget_millis(60_000, 600, CLOCK_MOVES_TO_GO),
        9_800
    );
}

/// Used for verifying that budget arithmetic saturates instead of
/// overflowing for hostile protocol values.
///
/// Maximum clock and increment values must still produce bounded,
/// non-zero budgets.
#[test]
fn arithmetic_saturates_for_hostile_protocol_values() {
    assert_eq!(clock_budget_millis(u64::MAX, u64::MAX, 1), u64::MAX / 5 * 4);
    assert!(clock_hard_budget_millis(u64::MAX, u64::MAX, 1) >= 1);
}

/// Used for verifying that [`SearchLimits::is_valid`] rejects invalid
/// depth and soft-target combinations.
///
/// Zero depth, depth beyond [`MAX_DEPTH`], and a soft target above the
/// hard deadline must all fail validation.
#[test]
fn invalid_soft_and_depth_limits_are_rejected() {
    assert!(!SearchLimits::depth(0).is_valid());
    assert!(!SearchLimits::depth(MAX_DEPTH + 1).is_valid());
    assert!(!SearchLimits::depth(1)
        .with_clock(Duration::from_millis(2), Duration::from_millis(1))
        .is_valid());
}

/// Used for verifying one-shot activation and elapsed-time origins without
/// imposing a scheduler-dependent wall-time limit on the test process.
///
/// An aged test epoch distinguishes construction from activation without
/// sleeping. Monotonic observations bracket every live clock reading, so
/// preemption may widen the bounds but cannot invalidate a correct clock.
#[test]
fn live_clock_activates_once_and_starts_at_activation() {
    let mut clock = SearchClock::new();
    clock.epoch = clock
        .epoch
        .checked_sub(Duration::from_secs(1))
        .expect("the test epoch can be moved back one second");
    assert!(!clock.is_active());
    assert!(clock.soft_state().is_none());
    assert!(clock.hard_remaining().is_none());
    let before_activation = Instant::now();
    assert!(clock.activate(Some(Duration::from_millis(20)), Duration::from_millis(40)));
    let after_activation = Instant::now();
    assert!(clock.is_active());
    let activation_nanos = clock.activation_nanos.load(Ordering::Relaxed);
    let activated = clock.epoch + Duration::from_nanos(activation_nanos);
    assert!(before_activation <= activated && activated <= after_activation);
    assert!(!clock.activate(None, Duration::from_secs(1)));
    assert_eq!(
        clock.activation_nanos.load(Ordering::Relaxed),
        activation_nanos
    );
    assert_eq!(clock.hard_nanos.load(Ordering::Relaxed), 40_000_000);
    let before_elapsed = activated.elapsed();
    let (soft, elapsed) = clock.soft_state().expect("soft budget was published");
    let after_elapsed = activated.elapsed();
    assert_eq!(soft, Duration::from_millis(20));
    assert!(before_elapsed <= elapsed && elapsed <= after_elapsed);
    let before_remaining = activated.elapsed();
    let remaining = clock.hard_remaining().expect("hard budget was published");
    let after_remaining = activated.elapsed();
    let hard = Duration::from_millis(40);
    assert!(hard.saturating_sub(after_remaining) <= remaining);
    assert!(remaining <= hard.saturating_sub(before_remaining));
}

/// Used for verifying that [`SearchClock::activate`] rejects a soft budget
/// above the hard one.
///
/// A rejected activation must leave the clock inactive so a later valid
/// activation remains possible.
#[test]
fn live_clock_rejects_an_inverted_budget() {
    let clock = SearchClock::new();
    assert!(!clock.activate(Some(Duration::from_millis(2)), Duration::from_millis(1)));
    assert!(!clock.is_active());
    assert!(clock.activate(Some(Duration::from_millis(1)), Duration::from_millis(2)));
    assert!(clock.is_active());
}

/// Used for verifying that [`SearchClock::activate`] saturates a budget
/// beyond its nanosecond range instead of refusing it, so a huge clock
/// behaves like a very long one. `go ponder wtime 100000000000000 movestogo 1`
/// plans a hard budget of 8e13 ms, past the 1.8e13 ms that `u64` nanoseconds
/// hold; the refused activation stopped that search the moment `ponderhit`
/// arrived.
/// A saturated soft target stays apart from the absent-target sentinel, so
/// it is still published, below the hard budget it may not exceed.
#[test]
fn live_clock_saturates_a_budget_beyond_its_nanosecond_range() {
    let five_centuries = Duration::from_secs(500 * 365 * 24 * 60 * 60);
    for soft in [None, Some(Duration::MAX)] {
        let clock = SearchClock::new();
        assert!(clock.activate(soft, Duration::MAX), "{soft:?}");
        assert!(clock.is_active());
        assert!(!clock.hard_expired());
        assert!(clock.hard_remaining().unwrap() > five_centuries);
        assert_eq!(clock.hard_nanos.load(Ordering::Relaxed), u64::MAX);
        if soft.is_some() {
            let (published, elapsed) = clock.soft_state().expect("soft budget was published");
            assert_eq!(published, Duration::from_nanos(MAX_SOFT_NANOS));
            assert!(elapsed < published);
        } else {
            assert_eq!(clock.soft_state(), None);
        }
    }
    let clock = SearchClock::new();
    assert!(clock.activate(None, Duration::from_nanos(u64::MAX)));
    assert_eq!(clock.hard_nanos.load(Ordering::Relaxed), u64::MAX);
}

/// Used for pinning which completed-iteration scores end a `go mate N`
/// search (`JAN-UCI-023`): only a mate for the side to move, of at least one
/// and at most `N` moves. A mate against the side to move, a longer mate, a
/// tablebase verdict and an ordinary score keep it deepening, and limits
/// without a target never end on a score.
#[test]
fn only_a_short_enough_mate_for_the_side_to_move_reaches_the_target() {
    use crate::score::{MATE_SCORE, TB_WIN_SCORE};
    let mate_in = |moves: i32| MATE_SCORE - (2 * moves - 1);
    let two = SearchLimits::depth(MAX_DEPTH).with_mate_moves(2);
    assert_eq!(two.mate_moves(), Some(2));
    assert!(two.mate_target_reached(mate_in(1)));
    assert!(two.mate_target_reached(mate_in(2)));
    assert!(!two.mate_target_reached(mate_in(3)));
    assert!(!two.mate_target_reached(-(MATE_SCORE - 2)));
    assert!(!two.mate_target_reached(TB_WIN_SCORE - 3));
    assert!(!two.mate_target_reached(900));
    assert!(!two.mate_target_reached(0));

    let none = SearchLimits::depth(MAX_DEPTH);
    assert_eq!(none.mate_moves(), None);
    assert!(!none.mate_target_reached(mate_in(1)));

    let zero = SearchLimits::depth(1).with_mate_moves(0);
    assert!(!zero.mate_target_reached(mate_in(1)));

    // The target is part of the limits' identity.
    assert_ne!(two, none);
    assert_eq!(two, SearchLimits::depth(MAX_DEPTH).with_mate_moves(2));
}
