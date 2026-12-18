//! Move priors: the softmax over policy logits with its missing-mass floor,
//! and the handcrafted tactical prior and ordering used for quiescence
//! candidates and for evaluators that supply no policy.

use super::config::MctsConfig;
use super::count_as_f64;
use crate::alpha_beta::{captured_piece, static_exchange_eval};
use crate::evaluator::piece_value;
use janus_core::{Move, Position};

/// Used for converting handcrafted integer ordering terms into softmax-scale
/// logits.
///
/// Handcrafted move-ordering scores are centipawn-magnitude integers; the
/// combined ordering and tactical terms are divided by this scale before
/// entering the prior softmax.
pub(super) const POLICY_LOGIT_SCALE: f64 = 18_000.0;

/// Used for reserving total prior probability for legal moves missing a
/// supplied logit.
///
/// When at least one legal move lacks a finite supplied logit, this mass is
/// split uniformly across the missing moves and the remainder is distributed
/// over the supplied ones.
pub(super) const MISSING_POLICY_MASS: f64 = 0.05;

/// Used for producing one optional finite policy logit per legal move in stable order.
///
/// The built-in neural evaluators preserve the supplied legal-move order while
/// omitting moves they cannot represent. That common subsequence uses a linear
/// pass. Other policy orders overwrite the same output buffer with a complete
/// scan, retaining the maximum finite logit for duplicates under `total_cmp`
/// (so positive zero wins over negative zero). Moves without a finite logit
/// receive `None`; policy moves outside the legal set are ignored.
pub(super) fn match_policy_logits(legal: &[Move], policy: &[(Move, f32)]) -> Vec<Option<f64>> {
    if policy.is_empty() {
        return vec![None; legal.len()];
    }
    let mut supplied = Vec::with_capacity(legal.len());
    let mut policy_index = 0_usize;
    for mv in legal {
        if policy_index < policy.len() && policy[policy_index].0 == *mv {
            let logit = policy[policy_index].1;
            supplied.push(logit.is_finite().then(|| f64::from(logit)));
            policy_index += 1;
        } else {
            supplied.push(None);
        }
    }
    if policy_index != policy.len() {
        for (mv, logit) in legal.iter().zip(&mut supplied) {
            *logit = policy
                .iter()
                .filter(|(candidate, logit)| candidate == mv && logit.is_finite())
                .map(|(_, logit)| f64::from(*logit))
                .max_by(f64::total_cmp);
        }
    }
    supplied
}

/// Used for providing an independent complete-scan oracle for the production
/// matcher's regression.
///
/// Returns maximum finite logits in legal order for arbitrary policy order,
/// preserving total ordering of signed zero and omitting non-finite entries.
#[cfg(test)]
pub(super) fn match_unordered_policy_logits(
    legal: &[Move],
    policy: &[(Move, f32)],
) -> Vec<Option<f64>> {
    legal
        .iter()
        .map(|mv| {
            policy
                .iter()
                .filter(|(candidate, logit)| candidate == mv && logit.is_finite())
                .map(|(_, logit)| f64::from(*logit))
                .max_by(f64::total_cmp)
        })
        .collect()
}

/// Used for conditioning complete root priors on a unique proper subset of legal moves.
///
/// The caller has intersected the requested moves with the complete legal set,
/// removing duplicates, and streams complete policies without this buffer.
/// The subset keeps legal order and receives a uniform finite fallback if its
/// weights sum to zero, avoiding invalid PUCT arithmetic.
///
/// # Arguments
///
/// * `legal` - complete legal root moves in stable order
/// * `priors` - normalized priors aligned with `legal`
/// * `permitted` - non-empty, duplicate-free proper subset of `legal`
///
/// # Returns
///
/// Permitted moves paired with priors renormalized to unit mass.
pub(super) fn conditioned_root_policy(
    legal: &[Move],
    priors: &[f64],
    permitted: &[Move],
) -> Vec<(Move, f64)> {
    debug_assert_eq!(legal.len(), priors.len());
    debug_assert!(!permitted.is_empty());
    debug_assert!(permitted.len() < legal.len());
    let policy = legal.iter().copied().zip(priors.iter().copied());
    let mut selected: Vec<(Move, f64)> = policy.filter(|(mv, _)| permitted.contains(mv)).collect();
    debug_assert_eq!(selected.len(), permitted.len());
    let mass = selected.iter().map(|(_, prior)| *prior).sum::<f64>();
    if mass.is_finite() && mass > 0.0 {
        for (_, prior) in &mut selected {
            *prior /= mass;
        }
    } else {
        let uniform = 1.0 / count_as_f64(selected.len());
        for (_, prior) in &mut selected {
            *prior = uniform;
        }
    }
    selected
}

/// Used for normalizing optional logits into one owned probability buffer in legal order.
///
/// Missing logits share `MISSING_POLICY_MASS`; supplied logits share the rest.
/// Missingness comes from the input, so an underflowed exponential remains a
/// supplied zero weight. An unusable maximum or sum falls back to uniform
/// probabilities. Empty input returns an empty vector.
///
/// # Arguments
///
/// * `logits` - one optional logit per legal move
///
/// # Returns
///
/// Normalized probabilities aligned with `logits`; empty input yields an
/// empty vector.
pub(super) fn softmax_with_missing_floor(logits: &[Option<f64>]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let maximum = logits
        .iter()
        .flatten()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !maximum.is_finite() {
        return vec![1.0 / count_as_f64(logits.len()); logits.len()];
    }

    let mut weights = Vec::with_capacity(logits.len());
    let mut valid_sum = 0.0;
    let mut missing_count = 0_usize;
    for logit in logits {
        if let Some(logit) = logit {
            let weight = (*logit - maximum).exp();
            weights.push(weight);
            valid_sum += weight;
        } else {
            weights.push(0.0);
            missing_count += 1;
        }
    }
    if !valid_sum.is_finite() || valid_sum <= 0.0 {
        weights.fill(1.0 / count_as_f64(logits.len()));
        return weights;
    }
    let missing_mass = if missing_count == 0 {
        0.0
    } else {
        MISSING_POLICY_MASS
    };
    let supplied_mass = 1.0 - missing_mass;
    for (weight, logit) in weights.iter_mut().zip(logits) {
        *weight = if logit.is_some() {
            supplied_mass * *weight / valid_sum
        } else {
            missing_mass / count_as_f64(missing_count)
        };
    }
    weights
}

/// Used for ordering tactical moves by promotion, victim, attacker, and
/// exchange value.
///
/// Ties fall back to stable UCI-text order for determinism.
///
/// # Arguments
///
/// * `position` - position the moves belong to
/// * `moves` - tactical moves sorted in place, best first
pub(super) fn order_quiescence_moves(position: &Position, moves: &mut [Move]) {
    moves.sort_by(|left, right| {
        quiescence_move_score(position, *right)
            .cmp(&quiescence_move_score(position, *left))
            .then_with(|| left.uci_order_key().cmp(&right.uci_order_key()))
    });
}

/// Used for computing the deterministic tactical ordering score for one legal
/// move.
///
/// Promotions score by piece value; captures combine victim value, attacker
/// value, and a clamped static exchange term.
///
/// # Arguments
///
/// * `position` - position the move belongs to
/// * `mv` - legal tactical move
///
/// # Returns
///
/// A larger score for more promising tactical moves.
///
/// # Panics
///
/// Panics when a capturing move has no piece on its origin square.
pub(super) fn quiescence_move_score(position: &Position, mv: Move) -> i32 {
    let promotion = mv.promotion().map_or(0, |kind| piece_value(kind) * 32);
    let capture = captured_piece(position, mv).map_or(0, |victim| {
        #[allow(clippy::expect_used)] // Invariant: Legal tactical move has a moving piece.
        let attacker = position
            .piece_at(mv.from())
            .expect("legal tactical move has a moving piece");
        piece_value(victim.kind) * 32 - piece_value(attacker.kind)
            + static_exchange_eval::<false>(position, mv).clamp(-2_000, 2_000) * 4
    });
    promotion + capture
}

/// Used for producing a handcrafted policy-logit term for tactical and
/// castling moves.
///
/// Captures gain victim value and lose attacker value, adjusted by static
/// exchange; promotions gain a bonus scaled by the promotion piece value,
/// castling a fixed bonus; a move that gives check earns the configured check
/// bonus. The temporary move on `working` is always unmade before returning.
/// Integer terms are converted before arithmetic. Even at the `i32` limits,
/// the bonus plus evaluator ordering stays below `2^41` in magnitude, so
/// `f64` represents every integer term and their sum exactly.
///
/// # Arguments
///
/// * `position` - immutable position used for capture and castling tests
/// * `working` - scratch clone of `position` used to test for check
/// * `mv` - legal move receiving the prior term
/// * `config` - handcrafted-prior settings
///
/// # Returns
///
/// The combined logit bonus in ordering-score units.
///
/// # Panics
///
/// Panics when `mv` is not legal in `working` or a capture has no victim.
pub(super) fn tactical_prior(
    position: &Position,
    working: &mut Position,
    mv: Move,
    config: MctsConfig,
) -> f64 {
    let mut bonus = 0.0;
    if position.is_capture(mv) {
        #[allow(clippy::expect_used)] // Invariant: Legal move has a moving piece.
        let moving = position
            .piece_at(mv.from())
            .expect("legal move has a moving piece");
        #[allow(clippy::expect_used)] // Invariant: Capture has a direct or en-passant victim.
        let victim =
            captured_piece(position, mv).expect("capture has a direct or en-passant victim");
        bonus += f64::from(piece_value(victim.kind)) * 40.0;
        bonus -= f64::from(piece_value(moving.kind)) * 6.0;
        let exchange = static_exchange_eval::<false>(position, mv);
        if exchange < 0 {
            bonus -= f64::from(config.losing_capture_prior_penalty);
        } else if exchange > 0 {
            bonus += f64::from(exchange.min(900)) * f64::from(config.winning_capture_prior_scale);
        }
    }
    if let Some(promotion) = mv.promotion() {
        bonus += f64::from(piece_value(promotion)) * 35.0;
    }
    if position.is_castling_move(mv) {
        bonus += 12_000.0;
    }

    #[allow(clippy::expect_used)] // Invariant: Prior move was generated as legal.
    let undo = working
        .make_move(mv)
        .expect("prior move was generated as legal");
    if working.in_check(working.side_to_move()) {
        bonus += f64::from(config.check_prior_bonus);
    }
    working.unmake_move(mv, undo);
    bonus
}
