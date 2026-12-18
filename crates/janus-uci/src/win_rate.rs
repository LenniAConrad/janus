//! Win-rate calibration of the scores an alpha-beta `info` line reports
//! (`JAN-UCI-012`).
//!
//! The search reasons in each evaluator's internal unit, which differs by
//! family: a `Classical` score of 131 and an `UpstreamNNUE` score of 326 both
//! mean the side to move wins about half its games at game ply 64. A fitted
//! evaluator therefore reports `cp` as its score over that ply's 50 % point,
//! times 100, and `wdl` from a logistic model of win and loss whose two
//! parameters depend on the game ply. Both conversions apply at the output
//! boundary only: the search, the evaluation, `eval` and the bench signature
//! keep the internal unit.
//!
//! Each table is the output of `scripts/fit_score_scale.py` over Janus's own
//! 10+0.10 paired-opening matches with that evaluator; the idea, a ply-dependent
//! win-rate model normalised at ply 64, is Stockfish 16's, the fit and knots
//! are Janus's. Evaluators without such matches report their internal unit and
//! the earlier `tanh` shaping, unchanged.

use super::evaluator::EvaluatorKind;
use super::report::score_wdl;
use janus_core::{Color, Position};

/// One knot of a fitted win-rate model.
///
/// At game ply `ply` the side to move with internal score `s` wins with
/// probability `1 / (1 + exp((even - s) / spread))` and loses with
/// probability `1 / (1 + exp((even + s) / spread))`; the rest is the draw.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct WinRateKnot {
    /// Used for placing the knot: plies from the initial position.
    pub(super) ply: u16,
    /// Used for the internal score at which the side to move wins half its
    /// games at this ply; positive, so win and loss never overlap.
    pub(super) even: i32,
    /// Used for the logistic's width: internal units per e-fold of the win
    /// odds; positive.
    pub(super) spread: i32,
}

/// Used for the game ply whose 50 % point defines 100 reported centipawns.
pub(super) const REFERENCE_PLY: u16 = 64;

/// Used for reporting `Classical` scores.
pub(super) const CLASSICAL: [WinRateKnot; 7] = [
    knot(32, 110, 96),
    knot(64, 131, 86),
    knot(96, 191, 93),
    knot(128, 289, 113),
    knot(160, 421, 145),
    knot(192, 581, 182),
    knot(224, 763, 210),
];

/// Used for reporting `UpstreamNNUE` scores.
pub(super) const UPSTREAM_NNUE: [WinRateKnot; 7] = [
    knot(32, 316, 134),
    knot(64, 326, 110),
    knot(96, 381, 105),
    knot(128, 488, 126),
    knot(160, 692, 176),
    knot(192, 919, 218),
    knot(224, 1123, 239),
];

/// Used for writing a knot table compactly.
///
/// # Arguments
///
/// * `ply` - game ply of the knot
/// * `even` - internal score of a 50 % win rate there
/// * `spread` - logistic width there
///
/// # Returns
///
/// The knot.
const fn knot(ply: u16, even: i32, spread: i32) -> WinRateKnot {
    WinRateKnot { ply, even, spread }
}

/// How one search job converts its scores into `cp` and `wdl` output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ScoreScale {
    /// Used for evaluators without a fitted model: `cp` is the internal unit
    /// and `wdl` the earlier `tanh(score / 600)` shaping.
    Raw,
    /// Used for a trusted fitted table: nonempty, strictly ascending by ply, with
    /// positive parameters and exactly one knot at [`REFERENCE_PLY`]. The table tests
    /// enforce these invariants; conversion does not validate them per report.
    Fitted(&'static [WinRateKnot]),
}

impl ScoreScale {
    /// Used for choosing the conversion of the evaluator a job searches with.
    ///
    /// # Arguments
    ///
    /// * `kind` - family of the active evaluator
    ///
    /// # Returns
    ///
    /// [`Self::Fitted`] for `Classical` and `UpstreamNNUE`, [`Self::Raw`] for
    /// every family no match data has been fitted for.
    pub(super) const fn for_evaluator(kind: EvaluatorKind) -> Self {
        match kind {
            EvaluatorKind::Classical => Self::Fitted(&CLASSICAL),
            EvaluatorKind::UpstreamNnue => Self::Fitted(&UPSTREAM_NNUE),
            _ => Self::Raw,
        }
    }

    /// Used for converting an ordinary search score into reported centipawns.
    ///
    /// Fitted conversion rounds half away from zero and saturates at the `i32`
    /// bounds, preserving score order. The caller handles mate scores and
    /// tablebase verdicts before this conversion.
    ///
    /// # Arguments
    ///
    /// * `score` - internal score, neither a mate nor a tablebase verdict
    ///
    /// # Returns
    ///
    /// `score` itself for [`Self::Raw`]; otherwise `100 * score` over the
    /// reference ply's 50 % point.
    pub(super) fn centipawns(self, score: i32) -> i32 {
        let Self::Fitted(knots) = self else {
            return score;
        };
        let unit = i64::from(reference_even(knots));
        let doubled = i64::from(score) * 200;
        let rounded = (doubled + doubled.signum() * unit) / (2 * unit);
        i32::try_from(rounded).unwrap_or(if score < 0 { i32::MIN } else { i32::MAX })
    }

    /// Used for converting an ordinary search score into a win/draw/loss
    /// triplet summing to 1000.
    ///
    /// # Arguments
    ///
    /// * `score` - internal score, not a mate
    /// * `ply` - game ply of the position the score belongs to
    ///
    /// # Returns
    ///
    /// `[win, draw, loss]` in per-mille: [`score_wdl`] for [`Self::Raw`],
    /// otherwise the fitted logistic at `ply`, interpolated linearly between
    /// knots and held constant outside them.
    pub(super) fn wdl(self, score: i32, ply: u32) -> [u16; 3] {
        let Self::Fitted(knots) = self else {
            return score_wdl(score);
        };
        let (even, spread) = interpolate(knots, ply);
        let score = f64::from(score);
        let win = logistic((score - even) / spread);
        let loss = logistic((-score - even) / spread);
        per_mille(win, loss)
    }
}

/// Used for reading the internal score defining one reported pawn at the
/// reference ply.
///
/// # Arguments
///
/// * `knots` - a fitted table
///
/// # Returns
///
/// The first reference knot's 50 % point, clamped to at least one to keep the
/// conversion divisor positive; 100 if absent. Trusted tables need neither
/// fallback, as the table tests verify.
fn reference_even(knots: &[WinRateKnot]) -> i32 {
    knots
        .iter()
        .find(|knot| knot.ply == REFERENCE_PLY)
        .map_or(100, |knot| knot.even.max(1))
}

/// Used for interpolating fitted parameters, holding the nearest endpoint
/// outside the table.
///
/// # Arguments
///
/// * `knots` - a trusted fitted table, strictly ascending by ply
/// * `ply` - game ply to evaluate at
///
/// # Returns
///
/// `(even, spread)` as floats, linear between the two knots around `ply` and
/// equal to the nearest knot outside the table; `(100, 100)` for an empty table.
fn interpolate(knots: &[WinRateKnot], ply: u32) -> (f64, f64) {
    let at = |knot: &WinRateKnot| (f64::from(knot.even), f64::from(knot.spread));
    let ply_f = f64::from(ply);
    let Some((mut low, rest)) = knots.split_first() else {
        return (100.0, 100.0);
    };
    if ply <= u32::from(low.ply) {
        return at(low);
    }
    for high in rest {
        if ply <= u32::from(high.ply) {
            let t = (ply_f - f64::from(low.ply)) / (f64::from(high.ply) - f64::from(low.ply));
            let ((e0, s0), (e1, s1)) = (at(low), at(high));
            return (e0 + t * (e1 - e0), s0 + t * (s1 - s0));
        }
        low = high;
    }
    at(low)
}

/// Used for converting a finite logit to a probability, bounding the exponent
/// to avoid overflow.
///
/// # Arguments
///
/// * `x` - logit
///
/// # Returns
///
/// `1 / (1 + exp(-x))` in `[0, 1]`.
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-700.0, 700.0)).exp())
}

/// Used for rounding a win and a loss probability into a per-mille triplet.
///
/// # Arguments
///
/// * `win` - probability in `[0, 1]`
/// * `loss` - probability in `[0, 1]`
///
/// # Returns
///
/// `[win, draw, loss]`, each in `0..=1000` and summing to exactly 1000.
// Both values are clamped into 0..=1000 before the casts, and loss is capped at
// 1000 - win, so nothing truncates, nothing is negative and draw stays >= 0.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn per_mille(win: f64, loss: f64) -> [u16; 3] {
    let win = (win * 1_000.0).round().clamp(0.0, 1_000.0) as i32;
    let loss = ((loss * 1_000.0).round() as i32).clamp(0, 1_000 - win);
    [win as u16, (1_000 - win - loss) as u16, loss as u16]
}

/// Used for the game ply of a root position.
///
/// # Arguments
///
/// * `position` - root of the search
///
/// # Returns
///
/// Plies played since the initial position according to the fullmove number
/// and side to move, which a FEN may set to any value.
pub(super) fn game_ply(position: &Position) -> u32 {
    let full_moves = u32::from(position.fullmove_number()).saturating_sub(1);
    full_moves * 2 + u32::from(position.side_to_move() == Color::Black)
}
