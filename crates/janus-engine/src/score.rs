//! Search score conventions shared by all Janus searchers.
//!
//! Scores are from the side to move, in the unit of the evaluator that produced
//! them (see the crate documentation on score units). Forced mates are encoded near
//! [`MATE_SCORE`], tablebase verdicts near [`TB_WIN_SCORE`], and static
//! evaluations are clamped below both reserved bands. Transposition-table
//! storage rebases mate and tablebase distances between the root-relative and
//! position-relative frames without changing the side-to-move perspective.
//!
//! These helpers consume search-domain scores, not arbitrary serialized
//! integers. [`INFINITY`] is a window sentinel, never an evaluator result;
//! [`is_mate_score`] classifies by threshold and does not validate an upper
//! bound. The distance conversions use ordinary `i32` arithmetic, so callers
//! must supply a finite search score and the root-relative ply belonging to it.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

/// Used for bounding the supported search depth in plies.
///
/// Search limits are validated against this bound before a search starts, and
/// iterative deepening stops here. At 64, `go infinite` on a king-and-pawn
/// ending reached the ceiling within seconds and then searched nothing deeper
/// (`JAN-UCI-005`). 118 is the alpha-beta search stack (128 plies, of which a
/// path may use 126) less a full 8-ply quiescence tail, so an unextended line
/// of the deepest iteration still ends in quiescence rather than at the stack
/// guard; `alpha_beta::quiescence` asserts that relation.
pub const MAX_DEPTH: u8 = 118;

/// Used for encoding a forced mate as a base score.
///
/// A mate in `n` plies from the current frame is scored `MATE_SCORE - n` for
/// the winning side and `-(MATE_SCORE - n)` for the side being mated.
pub const MATE_SCORE: i32 = 900_000;

/// Used for classifying scores whose absolute value marks a forced mate.
///
/// The 1,000-point band below [`MATE_SCORE`] leaves room for mate distances
/// while remaining far above [`MAX_STATIC_SCORE`].
pub const MATE_THRESHOLD: i32 = MATE_SCORE - 1_000;

/// Used for initializing search windows as an unattainable bound.
///
/// Static and mate scores remain strictly inside it, so `-INFINITY` and
/// `INFINITY` can serve as fully open alpha-beta window bounds.
pub const INFINITY: i32 = 1_000_000;

/// Used for encoding a proven tablebase win as a base score.
///
/// A tablebase win discovered at ply `n` scores `TB_WIN_SCORE - n`, so
/// nearer conversions order first while every tablebase score stays
/// strictly below [`MATE_THRESHOLD`]: a concrete forced mate found by the
/// search always outranks a tablebase verdict, preserving mate-distance
/// pruning.
pub const TB_WIN_SCORE: i32 = 800_000;

/// Used for classifying scores whose absolute value marks a tablebase
/// verdict or better.
///
/// The 1,000-point band below [`TB_WIN_SCORE`] mirrors the mate band and
/// comfortably covers every reachable search ply, while staying far above
/// [`MAX_STATIC_SCORE`].
pub const TB_WIN_THRESHOLD: i32 = TB_WIN_SCORE - 1_000;

/// Used for bounding the largest accepted static evaluator score.
///
/// [`clamp_static_score`] enforces this bound so no static evaluation can
/// reach either [`TB_WIN_THRESHOLD`] or [`MATE_THRESHOLD`]. The bound is
/// inclusive and expressed in the selected evaluator's unit.
pub const MAX_STATIC_SCORE: i32 = 100_000;

/// Used for testing whether `score` encodes a forced mate.
///
/// A score is classified as a mate when its magnitude reaches
/// [`MATE_THRESHOLD`]. This threshold test also accepts out-of-domain values
/// such as [`INFINITY`]; callers must distinguish window sentinels first.
///
/// # Arguments
///
/// * `score` - finite search score or reserved mate encoding
///
/// # Returns
///
/// `true` when the score lies in the positive or negative mate band.
#[inline]
#[must_use]
pub const fn is_mate_score(score: i32) -> bool {
    score >= MATE_THRESHOLD || score <= -MATE_THRESHOLD
}

/// Returns whether a score reaches the tablebase or mate band on either side.
/// Open window sentinels also reach this threshold and must bypass selective pruning.
#[inline]
pub(crate) const fn is_decisive(score: i32) -> bool {
    score >= TB_WIN_THRESHOLD || score <= -TB_WIN_THRESHOLD
}

/// Used for clamping an evaluator result to the non-mate score range.
///
/// Values outside `[-MAX_STATIC_SCORE, MAX_STATIC_SCORE]` saturate to the
/// nearer bound; values inside the range pass through unchanged.
///
/// # Arguments
///
/// * `score` - raw score in the selected evaluator's unit
///
/// # Returns
///
/// Score clamped into the non-mate range.
#[inline]
#[must_use]
pub const fn clamp_static_score(score: i32) -> i32 {
    if score > MAX_STATIC_SCORE {
        MAX_STATIC_SCORE
    } else if score < -MAX_STATIC_SCORE {
        -MAX_STATIC_SCORE
    } else {
        score
    }
}

/// Used for converting a root-relative mate or tablebase score to a
/// position-relative transposition-table score.
///
/// Ordinary scores are unchanged. Mate and tablebase scores move away from
/// zero by `ply` so their packed value describes distance from the stored
/// position rather than from the root that happened to discover it.
/// No sign flip or evaluator-unit conversion occurs. The classification uses
/// [`TB_WIN_THRESHOLD`], so both reserved distance bands take this path.
///
/// # Arguments
///
/// * `score` - root-relative search score
/// * `ply` - root-relative ply of the position being stored
///
/// # Returns
///
/// Score suitable for transposition-table storage.
#[inline]
#[must_use]
pub const fn score_to_tt(score: i32, ply: u16) -> i32 {
    if score >= TB_WIN_THRESHOLD {
        score + ply as i32
    } else if score <= -TB_WIN_THRESHOLD {
        score - ply as i32
    } else {
        score
    }
}

/// Used for converting a position-relative TT mate or tablebase score to
/// the current root frame.
///
/// This is the inverse of [`score_to_tt`] when called with the same ply:
/// mate and tablebase scores move toward zero by `ply` and ordinary scores
/// are unchanged.
///
/// # Arguments
///
/// * `score` - score loaded from the transposition table
/// * `ply` - root-relative ply of the probing position
///
/// # Returns
///
/// Root-relative search score.
#[inline]
#[must_use]
pub const fn score_from_tt(score: i32, ply: u16) -> i32 {
    if score >= TB_WIN_THRESHOLD {
        score - ply as i32
    } else if score <= -TB_WIN_THRESHOLD {
        score + ply as i32
    } else {
        score
    }
}

/// Used for converting a mate score to a signed mate distance in full moves.
///
/// Positive values mean the side to move can force mate; negative values mean
/// it is being mated. The ply distance encoded relative to [`MATE_SCORE`] is
/// rounded up to full moves. Scores outside the mate band return `None`.
/// Magnitudes at or beyond [`MATE_SCORE`] report distance zero; the
/// magnitude saturates, so even `i32::MIN` cannot overflow into a distance
/// of the wrong sign.
///
/// # Arguments
///
/// * `score` - finite search score in the root frame, not a window sentinel
///
/// # Returns
///
/// `Some` signed mate distance in full moves, or `None` for non-mate scores.
#[must_use]
pub const fn mate_moves(score: i32) -> Option<i32> {
    if !is_mate_score(score) {
        return None;
    }
    let magnitude = score.saturating_abs();
    let plies = if magnitude >= MATE_SCORE {
        0
    } else {
        MATE_SCORE - magnitude
    };
    let moves = (plies + 1) / 2;
    Some(if score < 0 { -moves } else { moves })
}

/// Used for returning the terminal score of a node with no legal moves.
///
/// A checked node is checkmate, and mates delivered sooner (at a smaller ply)
/// score more strongly against the side to move. An unchecked node is
/// stalemate and scores zero.
///
/// # Arguments
///
/// * `in_check` - whether the side to move is in check
/// * `ply` - root-relative ply of the terminal node
///
/// # Returns
///
/// `-MATE_SCORE + ply` for checkmate, or zero for stalemate.
#[inline]
#[must_use]
pub const fn terminal_score(in_check: bool, ply: u16) -> i32 {
    if in_check {
        -MATE_SCORE + ply as i32
    } else {
        0
    }
}

/// Unit tests for the shared score conventions.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Used for verifying that [`score_to_tt`] and [`score_from_tt`] rebase
    /// mate scores between root-relative and position-relative frames.
    ///
    /// Covers both winning and losing mates through a store-then-probe cycle
    /// at differing plies.
    #[test]
    fn mate_scores_are_position_relative_in_the_table() {
        let root_score = MATE_SCORE - 9;
        assert_eq!(score_to_tt(root_score, 4), MATE_SCORE - 5);
        assert_eq!(score_from_tt(MATE_SCORE - 5, 7), MATE_SCORE - 12);

        let losing_root_score = -MATE_SCORE + 9;
        assert_eq!(score_to_tt(losing_root_score, 4), -MATE_SCORE + 5);
        assert_eq!(score_from_tt(-MATE_SCORE + 5, 7), -MATE_SCORE + 12);
    }

    /// Used for verifying that [`mate_moves`] rounds ply distances up to full
    /// moves and rejects non-mate scores.
    ///
    /// One and two plies both report mate in one; a losing mate reports a
    /// negative distance; an ordinary score returns `None`.
    #[test]
    fn mate_distance_rounds_plies_to_full_moves() {
        assert_eq!(mate_moves(MATE_SCORE - 1), Some(1));
        assert_eq!(mate_moves(MATE_SCORE - 2), Some(1));
        assert_eq!(mate_moves(MATE_SCORE - 3), Some(2));
        assert_eq!(mate_moves(-MATE_SCORE + 3), Some(-2));
        assert_eq!(mate_moves(42), None);
    }

    /// Used for verifying that [`mate_moves`] stays total at the `i32`
    /// extremes.
    ///
    /// Negating `i32::MIN` overflowed: a debug build panicked and a release
    /// build wrapped to a large positive distance, announcing a win for the
    /// side being mated. Every magnitude at or beyond [`MATE_SCORE`] now
    /// reports distance zero, and the band edges keep their exact distances.
    #[test]
    fn mate_distance_is_total_at_integer_extremes() {
        assert_eq!(mate_moves(i32::MIN), Some(0));
        assert_eq!(mate_moves(i32::MAX), Some(0));
        assert_eq!(mate_moves(-MATE_SCORE), Some(0));
        assert_eq!(mate_moves(MATE_SCORE), Some(0));
        assert_eq!(mate_moves(MATE_THRESHOLD), Some(500));
        assert_eq!(mate_moves(-MATE_THRESHOLD), Some(-500));
        assert_eq!(mate_moves(MATE_THRESHOLD - 1), None);
    }

    /// Used for verifying that [`clamp_static_score`] saturates extreme
    /// evaluator outputs below the mate band.
    ///
    /// The `i32` extremes clamp to the static bounds while ordinary values
    /// pass through unchanged.
    #[test]
    fn static_scores_cannot_enter_the_mate_band() {
        assert_eq!(clamp_static_score(i32::MAX), MAX_STATIC_SCORE);
        assert_eq!(clamp_static_score(i32::MIN), -MAX_STATIC_SCORE);
        assert_eq!(clamp_static_score(123), 123);
    }
}
