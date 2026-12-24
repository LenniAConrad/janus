//! Small, testable search formulas kept separate from tree traversal.
//!
//! Keeping these deterministic policies free of search state makes strength
//! changes directly testable and keeps their boundary behavior explicit. All
//! formulas clamp or saturate hostile inputs instead of overflowing.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

/// Used for computing the base log-log late-move reduction in plies.
///
/// Depth or move number zero disables reduction. Inputs above 63 are clamped
/// before the `0.75 + ln(depth) * ln(move_number) / 2.25` term is rounded,
/// and the result never removes the final full-depth ply because it is capped
/// at `depth - 1`. The clamped inputs bound the reduction by eight plies.
///
/// # Arguments
///
/// * `depth` - remaining search depth in plies
/// * `move_number` - index of the move in the ordered move list
///
/// # Returns
///
/// Reduction in plies, at most `depth - 1`.
#[must_use]
pub fn lmr_reduction(depth: u8, move_number: u16) -> u8 {
    LMR_TABLE[usize::from(depth.min(63))][usize::from(move_number.min(63))]
}

/// Rounded and capped log-log reductions, one row per clamped depth.
/// Decimal digits keep each 64-cell row readable. The formula test checks
/// every cell and the FNV test also pins the zero and clamped inputs.
const LMR_TABLE: [[u8; 64]; 64] = decode_lmr_table([
    *b"0000000000000000000000000000000000000000000000000000000000000000",
    *b"0000000000000000000000000000000000000000000000000000000000000000",
    *b"0111111111111111111111111111111111111111111111111111111111111111",
    *b"0111122222222222222222222222222222222222222222222222222222222222",
    *b"0111222222222222223333333333333333333333333333333333333333333333",
    *b"0112222222223333333333333333333333333333333333344444444444444444",
    *b"0112222222333333333333333333333344444444444444444444444444444444",
    *b"0112222233333333333333333444444444444444444444444444444444444444",
    *b"0112222333333333333344444444444444444444444444444444444444555555",
    *b"0112222333333333344444444444444444444444444444455555555555555555",
    *b"0112223333333334444444444444444444444444555555555555555555555555",
    *b"0112223333333344444444444444444444555555555555555555555555555555",
    *b"0122233333333444444444444444445555555555555555555555555555555555",
    *b"0122233333334444444444444445555555555555555555555555555555555555",
    *b"0122233333344444444444444555555555555555555555555555555555666666",
    *b"0122233333444444444444455555555555555555555555555555666666666666",
    *b"0122233333444444444445555555555555555555555555556666666666666666",
    *b"0122233334444444444455555555555555555555555566666666666666666666",
    *b"0122333334444444444555555555555555555555566666666666666666666666",
    *b"0122333334444444445555555555555555555566666666666666666666666666",
    *b"0122333344444444455555555555555555556666666666666666666666666666",
    *b"0122333344444444555555555555555555666666666666666666666666666666",
    *b"0122333344444444555555555555555566666666666666666666666666666666",
    *b"0122333344444445555555555555555666666666666666666666666666666677",
    *b"0122333344444445555555555555566666666666666666666666666666677777",
    *b"0122333444444455555555555555666666666666666666666666666677777777",
    *b"0122333444444455555555555556666666666666666666666666667777777777",
    *b"0122333444444555555555555566666666666666666666666667777777777777",
    *b"0122333444444555555555555666666666666666666666666777777777777777",
    *b"0122333444444555555555556666666666666666666666677777777777777777",
    *b"0122333444445555555555556666666666666666666667777777777777777777",
    *b"0122333444445555555555566666666666666666666677777777777777777777",
    *b"0122334444445555555555666666666666666666667777777777777777777777",
    *b"0122334444445555555555666666666666666666677777777777777777777777",
    *b"0122334444455555555556666666666666666666777777777777777777777777",
    *b"0122334444455555555556666666666666666667777777777777777777777777",
    *b"0122334444455555555566666666666666666777777777777777777777777777",
    *b"0123334444455555555566666666666666667777777777777777777777777777",
    *b"0123334444455555555666666666666666667777777777777777777777777777",
    *b"0123334444455555555666666666666666677777777777777777777777777777",
    *b"0123334444555555555666666666666666777777777777777777777777777788",
    *b"0123334444555555556666666666666667777777777777777777777777778888",
    *b"0123334444555555556666666666666677777777777777777777777777788888",
    *b"0123334444555555556666666666666677777777777777777777777778888888",
    *b"0123334444555555566666666666666777777777777777777777777788888888",
    *b"0123334444555555566666666666667777777777777777777777777888888888",
    *b"0123334444555555566666666666667777777777777777777777788888888888",
    *b"0123344445555555566666666666677777777777777777777777888888888888",
    *b"0123344445555555666666666666677777777777777777777778888888888888",
    *b"0123344445555555666666666666777777777777777777777788888888888888",
    *b"0123344445555555666666666666777777777777777777777888888888888888",
    *b"0123344445555555666666666667777777777777777777778888888888888888",
    *b"0123344445555556666666666667777777777777777777788888888888888888",
    *b"0123344445555556666666666667777777777777777777888888888888888888",
    *b"0123344445555556666666666677777777777777777777888888888888888888",
    *b"0123344445555556666666666677777777777777777778888888888888888888",
    *b"0123344445555556666666666777777777777777777788888888888888888888",
    *b"0123344445555556666666666777777777777777777888888888888888888888",
    *b"0123344455555566666666666777777777777777777888888888888888888888",
    *b"0123344455555566666666667777777777777777778888888888888888888888",
    *b"0123344455555566666666667777777777777777788888888888888888888888",
    *b"0123344455555566666666667777777777777777788888888888888888888888",
    *b"0123344455555566666666677777777777777777888888888888888888888888",
    *b"0123344455555566666666677777777777777777888888888888888888888888",
]);

/// Decodes the checked-in digits at compile time.
const fn decode_lmr_table(mut table: [[u8; 64]; 64]) -> [[u8; 64]; 64] {
    let mut depth = 0;
    while depth < 64 {
        let mut move_number = 0;
        while move_number < 64 {
            table[depth][move_number] -= b'0';
            move_number += 1;
        }
        depth += 1;
    }
    table
}

/// Used for the log-log late-move reduction term before it is rounded.
///
/// The test compares the checked-in cells with this formula and checks the
/// distance to each rounding boundary so the result is independent of the
/// platform's math library.
///
/// # Arguments
///
/// * `depth` - remaining search depth in plies, already clamped to `1..=63`
/// * `move_number` - index of the move, already clamped to `1..=63`
///
/// # Returns
///
/// `0.75 + ln(depth) * ln(move_number) / 2.25`.
#[cfg(test)]
fn lmr_unrounded(depth: u8, move_number: u16) -> f64 {
    0.75 + f64::from(depth).ln() * f64::from(move_number).ln() / 2.25
}

/// Used for computing the released null-move reduction in plies.
///
/// The base of three plies grows by one for every four plies of depth and
/// receives up to three extra plies when `static_eval` exceeds `beta` by large
/// margins, at a rate of one ply per 200 centipawns. Negative margins
/// contribute nothing, and the additions saturate.
///
/// # Arguments
///
/// * `depth` - remaining search depth in plies
/// * `static_eval` - static evaluation of the node in centipawns
/// * `beta` - current beta bound in centipawns
///
/// # Returns
///
/// Null-move depth reduction in plies.
#[must_use]
pub fn null_move_reduction(depth: u8, static_eval: i32, beta: i32) -> u8 {
    let margin_reduction = static_eval.saturating_sub(beta) / NULL_MOVE_MARGIN_STEP;
    let margin_reduction =
        u8::try_from(margin_reduction.clamp(0, NULL_MOVE_MARGIN_LIMIT)).unwrap_or(0);
    NULL_MOVE_BASE
        .saturating_add(depth / NULL_MOVE_DEPTH_DIVISOR)
        .saturating_add(margin_reduction)
}

/// Used for the released null-move reduction's constant base in plies.
const NULL_MOVE_BASE: u8 = 3;
/// Used for the released null-move reduction's depth divisor.
///
/// The reduction grows by one ply for every this-many plies of remaining
/// depth.
const NULL_MOVE_DEPTH_DIVISOR: u8 = 4;
/// Static score surplus in centipawns needed for each extra ply.
const NULL_MOVE_MARGIN_STEP: i32 = 200;
/// Maximum extra plies from that surplus.
const NULL_MOVE_MARGIN_LIMIT: i32 = 3;

/// Used for returning the searched-quiet count after which late-move pruning
/// may begin.
///
/// The quadratic threshold is `3 + depth^2`, so shallow nodes may prune after
/// only a handful of quiet moves while deeper nodes examine many more.
///
/// # Arguments
///
/// * `depth` - remaining search depth in plies
///
/// # Returns
///
/// Number of searched quiet moves after which pruning may begin.
#[must_use]
pub fn late_move_prune_threshold(depth: u8) -> u16 {
    let depth = u16::from(depth);
    3 + depth * depth
}

/// Used for scaling a soft clock budget according to root best-move stability.
///
/// A newly unstable root (zero stable iterations) may spend 170% of its
/// nominal target. One stable iteration leaves the target unchanged, two or
/// three stable iterations reduce it to 75%, and four or more reduce it to
/// 55%. The multiplication saturates before the division is applied.
///
/// # Arguments
///
/// * `soft_millis` - nominal soft budget in milliseconds
/// * `stable_iterations` - completed iterations with an unchanged best move
///
/// # Returns
///
/// Scaled soft budget in milliseconds.
#[must_use]
pub const fn stability_budget_millis(soft_millis: u64, stable_iterations: u8) -> u64 {
    let (numerator, denominator) = if stable_iterations == 0 {
        (17, 10)
    } else if stable_iterations >= 4 {
        (55, 100)
    } else if stable_iterations >= 2 {
        (75, 100)
    } else {
        (1, 1)
    };
    soft_millis
        .saturating_mul(numerator)
        .saturating_div(denominator)
}

/// Used for the largest score drop, in centipawns, that lengthens the budget.
///
/// Beyond this the position is lost or won outright and more thinking does not
/// help, so the extension saturates rather than growing without bound.
#[cfg(janus_research_tools)]
const FALLING_EVAL_CAP_CENTIPAWNS: i32 = 200;

/// Used for lengthening the soft budget when the score is falling.
///
/// A completed iteration that scores *worse* than the one before it is the
/// clearest in-search signal that the position just turned, and it is exactly
/// when the engine most wants another iteration. Janus's budget has until now
/// been scaled only by best-move stability, which is the opposite signal: it
/// measures when the engine is *confident*, not when it is in trouble. Both
/// matter and they are independent -- a move can be stable while the score
/// collapses under it.
///
/// `percent` is thousandths of the soft budget added per centipawn dropped, so
/// `0` is an exact no-op and the released default. The drop is clamped to
/// [`FALLING_EVAL_CAP_CENTIPAWNS`] before scaling.
///
/// # Arguments
///
/// * `soft_millis` - budget already scaled for stability
/// * `dropped_centipawns` - how far this iteration scored below the previous
///   one; zero or negative when the score held or improved
/// * `percent` - thousandths of the budget added per centipawn
///
/// # Returns
///
/// The lengthened budget in milliseconds, unchanged when `percent` is zero or
/// the score did not fall.
///
/// Not `const`: the widening conversions it needs are not const-callable on the
/// minimum supported Rust 1.75, and the function is only ever called at run
/// time.
#[cfg(janus_research_tools)]
pub(crate) fn falling_eval_budget_millis(
    soft_millis: u64,
    dropped_centipawns: i32,
    percent: i32,
) -> u64 {
    if percent <= 0 || dropped_centipawns <= 0 {
        return soft_millis;
    }
    let capped = if dropped_centipawns > FALLING_EVAL_CAP_CENTIPAWNS {
        FALLING_EVAL_CAP_CENTIPAWNS
    } else {
        dropped_centipawns
    };
    // `1000 + capped * percent` thousandths, so percent = 0 is exactly 1x and
    // the arithmetic never leaves integer space.
    // Both are strictly positive here -- the early return covers the rest --
    // so `unsigned_abs` widens exactly and avoids a sign-losing cast.
    let scale = 1000_u64.saturating_add(
        u64::from(capped.unsigned_abs()).saturating_mul(u64::from(percent.unsigned_abs())),
    );
    soft_millis.saturating_mul(scale).saturating_div(1000)
}

/// Unit tests for the deterministic search formulas.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Used for verifying that [`lmr_reduction`] reproduces known cells of
    /// the log-log reduction table.
    ///
    /// Covers the no-reduction floor at depth one, mid-table values, and the
    /// clamped maximum for inputs at or beyond 63.
    #[test]
    fn lmr_matches_known_formula_cells() {
        assert_eq!(lmr_reduction(1, 1), 0);
        assert_eq!(lmr_reduction(3, 3), 1);
        assert_eq!(lmr_reduction(8, 8), 3);
        assert_eq!(lmr_reduction(16, 16), 4);
        assert_eq!(lmr_reduction(64, u16::MAX), 8);
    }

    /// Used for pinning the whole late-move reduction table so every platform
    /// and math library must reproduce it exactly.
    ///
    /// Hashes `lmr_reduction(depth, move)` for depths and move numbers
    /// `0..=64` (the clamp edge included) with FNV-1a; a different `f64::ln`
    /// that rounds one cell differently changes the hash and the classical
    /// bench signature with it.
    #[test]
    fn lmr_table_hash_is_pinned() {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for depth in 0..=64_u8 {
            for move_number in 0..=64_u16 {
                hash ^= u64::from(lmr_reduction(depth, move_number));
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        assert_eq!(hash, 0x872a_8417_6163_0e5d);
    }

    /// Used for verifying that no late-move reduction cell sits near a rounding
    /// boundary.
    ///
    /// Every unrounded value for depths and move numbers `1..=63` must be at
    /// least `1e-6` from a half-integer, orders of magnitude beyond the error
    /// of any conforming `ln`, so the rounded table cannot depend on the
    /// platform's math library.
    #[test]
    fn lmr_cells_are_far_from_rounding_boundaries() {
        for depth in 1..=63_u8 {
            for move_number in 1..=63_u16 {
                let value = lmr_unrounded(depth, move_number);
                // The formula yields finite values in 0..=8.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let expected = (value.round() as u8).min(depth - 1);
                assert_eq!(lmr_reduction(depth, move_number), expected);
                let distance = (value - value.floor() - 0.5).abs();
                assert!(
                    distance > 1e-6,
                    "lmr({depth}, {move_number}) = {value} is within {distance} of a rounding boundary"
                );
            }
        }
    }

    /// Used for verifying that [`null_move_reduction`] scales with both depth
    /// and the eval-versus-beta margin.
    ///
    /// A large positive margin adds the capped three extra plies while a
    /// negative margin adds none.
    #[test]
    fn null_move_reduction_is_depth_and_margin_scaled() {
        assert_eq!(null_move_reduction(3, 0, 0), 3);
        assert_eq!(null_move_reduction(12, 0, 0), 6);
        assert_eq!(null_move_reduction(12, 1_000, 0), 9);
        assert_eq!(null_move_reduction(12, -1_000, 0), 6);
    }

    /// Used for verifying the scaling tiers of [`stability_budget_millis`].
    ///
    /// Checks the 170%, 100%, 75%, and 55% factors against a 1,000 ms target.
    #[test]
    fn stability_factors_match_the_search_contract() {
        assert_eq!(stability_budget_millis(1_000, 0), 1_700);
        assert_eq!(stability_budget_millis(1_000, 1), 1_000);
        assert_eq!(stability_budget_millis(1_000, 2), 750);
        assert_eq!(stability_budget_millis(1_000, 4), 550);
    }

    /// Used for verifying that [`late_move_prune_threshold`] follows the
    /// quadratic `3 + depth^2` contract.
    ///
    /// Checks depths one and five against their expected thresholds.
    #[test]
    fn late_move_threshold_is_quadratic() {
        assert_eq!(late_move_prune_threshold(1), 4);
        assert_eq!(late_move_prune_threshold(5), 28);
    }
}
