//! Shared value and policy evaluation contracts.
//!
//! Static scores use each evaluator's native unit from the side-to-move
//! perspective; the interfaces do not normalize neural scores to centipawns.
//! MCTS uses [`PolicyValue`] for bounded game-result values and optional policy
//! logits. Its constructors sanitize value/draw fields, but retain raw logits;
//! callers constructing or mutating the public fields must preserve the
//! documented value/draw ranges themselves.

use janus_core::{Color, Move, Piece, PieceKind, Position, Square, Undo};
use std::error::Error;
use std::fmt;
use std::time::Duration;

/// A combined policy/value prediction from the side-to-move perspective.
///
/// Both constructors keep `value` and `draw` finite and inside their documented
/// ranges. The fields are public, so direct construction or later mutation
/// carries the same caller obligation. Policy logits may be non-finite; MCTS
/// filters them while matching the legal move list.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyValue {
    /// Used for reporting the expected game result in `[-1, 1]`.
    ///
    /// A value of `1` is a win for the side to move.
    pub value: f32,
    /// Used for reporting the estimated draw probability in `[0, 1]`.
    pub draw: f32,
    /// Used for supplying optional raw policy logits keyed by legal moves.
    ///
    /// Missing legal moves receive a small floor probability.  An empty list
    /// asks MCTS to construct deterministic handcrafted priors instead.
    pub policy_logits: Vec<(Move, f32)>,
}

impl PolicyValue {
    /// Used for converting a centipawn score to the bounded value convention
    /// used by MCTS.
    ///
    /// Inputs are clamped to `[-2000, 2000]` before a smooth `tanh`
    /// conversion. The heuristic draw estimate decreases as the absolute
    /// value grows, and no policy logits are supplied.
    ///
    /// # Arguments
    ///
    /// * `centipawns` - score in centipawns from the side to move
    ///
    /// # Returns
    ///
    /// A prediction with a `tanh`-bounded value, a heuristic draw estimate,
    /// and an empty logit list.
    #[must_use]
    pub fn from_centipawns(centipawns: i32) -> Self {
        let bounded = centipawns.clamp(-2_000, 2_000);
        let bounded = i16::try_from(bounded).unwrap_or_default();
        let value = (f32::from(bounded) / 600.0).tanh();
        let draw = (0.35_f32 - value.abs() * 0.25).max(0.0);
        Self {
            value,
            draw,
            policy_logits: Vec::new(),
        }
    }

    /// Used for building a prediction with explicit policy logits.
    ///
    /// Value and draw outputs are clamped to their documented ranges.
    /// Non-finite values become zero. Logits remain unmodified because MCTS
    /// filters invalid entries while matching them to the current legal move
    /// list.
    ///
    /// # Arguments
    ///
    /// * `value` - expected game result, sanitized into `[-1, 1]`
    /// * `draw` - draw probability, sanitized into `[0, 1]`
    /// * `policy_logits` - raw policy logits keyed by moves
    ///
    /// # Returns
    ///
    /// A prediction with sanitized value and draw and the given logits.
    #[must_use]
    pub fn with_logits(value: f32, draw: f32, policy_logits: Vec<(Move, f32)>) -> Self {
        Self {
            value: finite_clamp(value, -1.0, 1.0, 0.0),
            draw: finite_clamp(draw, 0.0, 1.0, 0.0),
            policy_logits,
        }
    }
}

/// Position evaluation contract for MCTS and general position scoring.
///
/// Implementations may keep reusable scratch state, hence the mutable
/// receiver. The trait is `Send` so the search coordinator can own one
/// evaluator per worker.
pub trait Evaluator: Send {
    /// Used for scoring a position from the side-to-move perspective.
    ///
    /// The unit is the evaluator's own: the search compares scores only with
    /// other scores from the same evaluator and never converts them. The
    /// result must lie strictly inside the static band the search clamps to,
    /// far below the mate and tablebase bands.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The static score from the side to move, in the evaluator's unit.
    fn evaluate(&mut self, position: &Position) -> i32;

    /// Used for returning an optional move-ordering term consumed by
    /// handcrafted MCTS priors.
    ///
    /// The default contributes no evaluator-specific ordering information.
    ///
    /// # Arguments
    ///
    /// * `_position` - position the move would be played in
    /// * `_mv` - move to score for ordering
    ///
    /// # Returns
    ///
    /// Evaluator-specific ordering term; the full `i32` range is accepted and
    /// converted before addition to tactical priors. The default returns zero.
    fn move_ordering_score(&mut self, _position: &Position, _mv: Move) -> i32 {
        0
    }

    /// Used for resetting evaluator-owned temporal state at the start of one
    /// MCTS path.
    ///
    /// History-aware networks can retain the root's pre-search positions and
    /// rebuild their active eight-position window here. Stateless evaluators
    /// need no work.
    ///
    /// # Arguments
    ///
    /// * `_root` - root position of the simulation about to descend
    fn begin_mcts_path(&mut self, _root: &Position) {}

    /// Used for appending a position reached while descending the current
    /// MCTS path.
    ///
    /// Calls are ordered from the root's first child to the leaf and are
    /// preceded by exactly one [`Self::begin_mcts_path`] per simulation.
    ///
    /// # Arguments
    ///
    /// * `_position` - position just reached on the current path
    fn mcts_path_position(&mut self, _position: &Position) {}

    /// Used for indicating whether MCTS may spend additional evaluator calls
    /// on leaf tactics.
    ///
    /// Cheap handcrafted and compact evaluators normally benefit from the
    /// bounded quiescence extension. Very large policy/value networks can
    /// return `false` so their already-computed leaf value is backed up
    /// directly after terminal and mate-in-one checks. This is a latency
    /// capability, not an evaluation-quality claim.
    ///
    /// # Returns
    ///
    /// `true` when the bounded MCTS quiescence extension is worthwhile; the
    /// default allows it.
    fn allows_mcts_quiescence(&self) -> bool {
        true
    }

    /// Used for returning a combined value and optional neural policy
    /// prediction.
    ///
    /// The default passes [`Self::evaluate`] to
    /// [`PolicyValue::from_centipawns`] and supplies no policy logits. It uses
    /// that fixed heuristic conversion even when the evaluator's native unit
    /// is not a centipawn; this is not a model-specific calibration.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `_legal_moves` - legal moves available in `position`
    ///
    /// # Returns
    ///
    /// A [`PolicyValue`] prediction for the position.
    fn evaluate_policy_value(&mut self, position: &Position, _legal_moves: &[Move]) -> PolicyValue {
        PolicyValue::from_centipawns(self.evaluate(position))
    }

    /// Clears invocation-local state before MCTS begins, even for zero-work searches.
    fn begin_mcts_search(&mut self) {}

    /// Evaluates an MCTS leaf, or returns `None` to stop without backing up this simulation.
    ///
    /// `remaining` returns the live hard budget, with zero also indicating external
    /// cancellation. A backend that blocks on external work can check it during
    /// the call. In-process evaluators keep their usual prediction by default.
    fn evaluate_mcts_leaf(
        &mut self,
        position: &Position,
        legal_moves: &[Move],
        _remaining: &dyn Fn() -> Option<Duration>,
    ) -> Option<PolicyValue> {
        Some(self.evaluate_policy_value(position, legal_moves))
    }
}

/// Failure to initialize evaluator-owned state for one alpha-beta search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SearchStateError {
    /// Used for indicating that bounded evaluator scratch could not be
    /// allocated.
    ResourceExhausted,
}

impl fmt::Display for SearchStateError {
    /// Used for writing the bounded evaluator lifecycle diagnostic.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination for the rendered message
    ///
    /// # Returns
    ///
    /// Propagated formatter success or failure.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResourceExhausted => {
                formatter.write_str("evaluator search-state allocation failed")
            }
        }
    }
}

impl Error for SearchStateError {}

/// Used for validating the per-search ply bound before evaluator-owned allocations.
///
/// Zero cannot provide the root slot required by incremental evaluators, and
/// `usize::MAX` cannot be incremented safely when an implementation allocates
/// one extra sentinel slot. Treating either boundary as resource exhaustion
/// keeps all evaluator implementations on the fallible lifecycle contract.
pub(crate) fn validate_search_plies(max_plies: usize) -> Result<(), SearchStateError> {
    if max_plies == 0 || max_plies == usize::MAX {
        Err(SearchStateError::ResourceExhausted)
    } else {
        Ok(())
    }
}

/// Identity and lifetime admitted for alpha-beta's exact static-score cache.
///
/// The repetition-key variants promise equal scores for equal
/// [`Position::key()`] values, including across different FEN clocks and
/// double-push history. They therefore require an explicit opt-in;
/// wrappers must declare their own policy instead of inheriting a base
/// evaluator's promise. Policies must remain fixed for an evaluator instance.
/// This controls static-score reuse and cross-root learned-state resets, and
/// it also selects alpha-beta's TT key.
///
/// - An opt-in variant is searched under the repetition key bucketed by
///   halfmove clock, with scores withheld near the fifty-move limit.
/// - [`Self::Disabled`] keeps an exact-clock key with double-push history
///   for complete-position evaluators.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EvaluationCachePolicy {
    /// Used for disabling static-score reuse; the evaluator may inspect the complete
    /// position and may change its scoring function in `begin_search`.
    #[default]
    Disabled,
    /// Used for repetition-key reuse within one search only. Scores and ordering may
    /// change when the next search begins, so learned score state is cleared.
    Position,
    /// Used for repetition-key reuse across roots. Scores and ordering are stable for
    /// the evaluator's lifetime, including across `begin_search` calls.
    PersistentPosition,
}

/// Narrow evaluator contract consumed by alpha-beta search.
///
/// Implementations must be position-pure for the duration of a search: calling
/// [`SearchEvaluator::evaluate`] again for the same complete position must
/// return the same score. The mutable receiver may own scratch buffers or
/// internal caches, but [`SearchEvaluator::quiet_move_order_prior`] must not
/// depend on side effects from the most recent evaluation. Alpha-beta relies on
/// this contract when it reuses exact-key static evaluations.
pub trait SearchEvaluator: Send {
    /// Used for declaring the identity and lifetime under which static scores may be
    /// reused. The default admits no static cache and no cross-root learned
    /// score reuse; scratch allocation may still survive between searches.
    /// Search samples the policy when it creates a context after `begin_search`.
    /// The policy must stay fixed while that search is active.
    fn evaluation_cache_policy(&self) -> EvaluationCachePolicy {
        EvaluationCachePolicy::Disabled
    }

    /// Used for scoring a position from the side-to-move perspective.
    ///
    /// The unit is the evaluator's own: the search compares scores only with
    /// other scores from the same evaluator and never converts them. The
    /// result must lie strictly inside the static band the search clamps to,
    /// far below the mate and tablebase bands.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The static score from the side to move, in the evaluator's unit.
    fn evaluate(&mut self, position: &Position) -> i32;

    /// Used for scoring a position when the caller can tolerate an
    /// approximation outside `(alpha, beta)`.
    ///
    /// The default returns the exact evaluation, including for Classical.
    /// A custom implementation may return an approximation outside the
    /// window. Only exact values are safe to reuse across windows. The
    /// search calls the exact methods directly.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `_alpha` - lower bound the caller is searching against
    /// * `_beta` - upper bound the caller is searching against
    ///
    /// # Returns
    ///
    /// The score in this evaluator's native unit and whether it is exact.
    fn evaluate_windowed(&mut self, position: &Position, _alpha: i32, _beta: i32) -> (i32, bool) {
        (self.evaluate(position), true)
    }

    /// Used for initializing optional evaluator-owned state for one root
    /// search.
    ///
    /// Stateless evaluators retain the default no-op implementation.
    ///
    /// # Arguments
    ///
    /// * `_root` - root position of the search
    /// * `_max_plies` - bound on every `ply` later supplied to the lifecycle
    ///   hooks
    ///
    /// # Returns
    ///
    /// Success after any evaluator-owned state is ready.
    ///
    /// # Errors
    ///
    /// Returns [`SearchStateError::ResourceExhausted`] when bounded scratch
    /// cannot be admitted.
    fn begin_search(
        &mut self,
        _root: &Position,
        _max_plies: usize,
    ) -> Result<(), SearchStateError> {
        Ok(())
    }

    /// Used for reporting whether the just-opened search uses move-aligned
    /// evaluator state.
    ///
    /// Alpha-beta still calls [`Self::begin_search`], but skips the per-move
    /// lifecycle hooks and the ply-aware dispatch when this is false, keeping
    /// simple evaluators and sparse low-material NNUE on their minimal
    /// position-only path.
    ///
    /// # Returns
    ///
    /// `true` when the lifecycle hooks must be called; the default is
    /// `false`.
    fn uses_incremental_search_state(&self) -> bool {
        false
    }

    /// Used for advancing optional evaluator-owned state after one normal
    /// move.
    ///
    /// The position is the already-made child and `undo` is the exact record
    /// returned by [`Position::make_move`]. Search calls this for every move,
    /// including nodes whose static score is subsequently served from cache.
    ///
    /// # Arguments
    ///
    /// * `_child` - position after the move has been made
    /// * `_mv` - move that was played
    /// * `_undo` - undo record returned by [`Position::make_move`]
    /// * `_ply` - root-relative ply of the child position
    fn move_played(&mut self, _child: &Position, _mv: Move, _undo: Undo, _ply: usize) {}

    /// Used for advancing optional evaluator-owned state after a search-only
    /// null move.
    ///
    /// # Arguments
    ///
    /// * `_ply` - root-relative ply reached by the null move
    fn null_move_played(&mut self, _ply: usize) {}

    /// Used for evaluating the current search position at an explicit
    /// root-relative ply.
    ///
    /// Incremental evaluators override this method. The default preserves the
    /// original position-only evaluator contract.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `_ply` - root-relative ply of the position
    ///
    /// # Returns
    ///
    /// Static score from the side to move, in this evaluator's native unit.
    fn evaluate_at(&mut self, position: &Position, _ply: usize) -> i32 {
        self.evaluate(position)
    }

    /// Used for returning an evaluator-owned ordering prior for one quiet
    /// move.
    ///
    /// Implementations must return zero for captures and promotions. The
    /// search combines this small positional hint with its
    /// transposition-table, killer, and history scores; evaluators without a
    /// useful prior keep the default.
    ///
    /// # Arguments
    ///
    /// * `_position` - position the quiet move would be played in
    /// * `_mv` - quiet move to score
    ///
    /// # Returns
    ///
    /// Small positional ordering prior; the default returns zero.
    fn quiet_move_order_prior(&self, _position: &Position, _mv: Move) -> i32 {
        0
    }
}

/// A stateless dependency-free material-only evaluator.
///
/// This deliberately simple implementation is useful for tests and as a
/// predictable fallback; [`crate::Classical`] is the normal handcrafted engine
/// evaluator.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaterialEvaluator;

impl Evaluator for MaterialEvaluator {
    /// Used for scoring the position as a plain material count in centipawns.
    ///
    /// Piece counts are weighted by [`piece_value`] and the White-minus-Black
    /// balance is negated when Black is to move. The `expect` calls cannot
    /// fail because a bitboard population never exceeds 64.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Material balance in centipawns from the side to move.
    fn evaluate(&mut self, position: &Position) -> i32 {
        let mut white = 0_i32;
        let mut black = 0_i32;
        for kind in PieceKind::ALL {
            let value = piece_value(kind);
            let white_count = i32::from(Square::count_in(
                position.piece_bitboard(Piece::new(Color::White, kind)),
            ));
            let black_count = i32::from(Square::count_in(
                position.piece_bitboard(Piece::new(Color::Black, kind)),
            ));
            white += value * white_count;
            black += value * black_count;
        }
        let white_score = white - black;
        match position.side_to_move() {
            Color::White => white_score,
            Color::Black => -white_score,
        }
    }
}

/// Used for returning the standard material value consumed by the fallback
/// evaluator and priors.
///
/// Kings have value zero here because they are not capturable. Static
/// exchange code that requires a finite king value defines that search-local
/// convention separately.
///
/// # Arguments
///
/// * `kind` - piece kind to look up
///
/// # Returns
///
/// Material value in centipawns.
#[must_use]
pub const fn piece_value(kind: PieceKind) -> i32 {
    match kind {
        PieceKind::Pawn => 100,
        PieceKind::Knight | PieceKind::Bishop => 300,
        PieceKind::Rook => 500,
        PieceKind::Queen => 900,
        PieceKind::King => 0,
    }
}

/// Used for clamping finite values and substituting `fallback` for NaN or
/// infinity.
///
/// # Arguments
///
/// * `value` - value to sanitize
/// * `minimum` - lower clamp bound
/// * `maximum` - upper clamp bound
/// * `fallback` - replacement for non-finite input
///
/// # Returns
///
/// The clamped value, or `fallback` when the input is not finite.
fn finite_clamp(value: f32, minimum: f32, maximum: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(minimum, maximum)
    } else {
        fallback
    }
}

/// Unit tests for the shared evaluation contracts.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Used for verifying that [`MaterialEvaluator`] reports the material
    /// balance from the side to move.
    ///
    /// The same pawn-up position scores +100 with White to move and -100
    /// with Black to move.
    #[test]
    fn material_is_reported_from_side_to_move() {
        let mut evaluator = MaterialEvaluator;
        let white = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let black = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1").unwrap();
        assert_eq!(evaluator.evaluate(&white), 100);
        assert_eq!(evaluator.evaluate(&black), -100);
    }

    /// Used for verifying that [`PolicyValue::from_centipawns`] stays bounded
    /// and finite for extreme inputs.
    ///
    /// The `i32` extremes must map inside `[-1, 1]` with a draw estimate in
    /// `[0, 1]`.
    #[test]
    fn centipawn_conversion_is_bounded_and_finite() {
        let winning = PolicyValue::from_centipawns(i32::MAX);
        let losing = PolicyValue::from_centipawns(i32::MIN);
        assert!(winning.value > 0.99 && winning.value <= 1.0);
        assert!(losing.value < -0.99 && losing.value >= -1.0);
        assert!((0.0..=1.0).contains(&winning.draw));
    }

    /// Used for verifying that evaluator lifecycle bounds reject both
    /// impossible zero-capacity state and the overflow boundary.
    #[test]
    fn search_ply_bounds_are_fallibly_rejected() {
        assert_eq!(
            validate_search_plies(0),
            Err(SearchStateError::ResourceExhausted)
        );
        assert_eq!(
            validate_search_plies(usize::MAX),
            Err(SearchStateError::ResourceExhausted)
        );
        assert_eq!(validate_search_plies(1), Ok(()));
    }
}
