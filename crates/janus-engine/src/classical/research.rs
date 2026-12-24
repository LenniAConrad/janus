//! Classical diagnostic, tuning and retained historical test entry points.
//!
//! Static diagnostics retain the semantics of the v10 tuning trace. Play
//! uses the released evaluator, a supplied tuning vector or the pawnless
//! candidate. The historical playing controls are confined to tests.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::classical_quiet_move_prior;
use super::king::{
    king_danger_features, king_pressure_term, released_king_pressure, KingDangerFeatures,
};
#[cfg(test)]
use super::king::{
    king_line_exposure_term, king_pawn_file_proximity_term, per_king_danger_pressure,
};
#[cfg(test)]
use super::pawns::{backward_pawn_term, passed_pawn_curve_features, PassedPawnCurveFeatures};
use super::pawns::{
    initiative_features, passed_pawn_fast_candidate_delta, passed_pawn_features, pawn_structure,
    pawn_structure_and_passed_candidate_features, InitiativeFeatures, PassedPawnFeatures,
};
#[cfg(test)]
use super::pieces::{absolute_pin_term, bishop_pawn_term};
use super::pieces::{activity_term, compact_threat_term, mobility_term, rich_threat_term};
use super::trace::NoTrace;
use super::weights::Release;
use super::{
    finalize_classical_white_score, game_phase, AttackMaps, Classical, ClassicalBreakdown,
};
#[cfg(test)]
use super::{
    pawn_count_material_adjustment, pawn_count_scaled_score, pawnless_scale_percent,
    promoted_capacity_delta, shuffle_damped_score,
};
use crate::evaluator::{EvaluationCachePolicy, Evaluator, SearchEvaluator};
use janus_core::{Move, Position};

#[cfg(janus_research_tools)]
#[rustfmt::skip]
mod controls;

/// Research-only evaluator whose whole scoring rule is one closure over the
/// arguments of a single experiment flavour.
///
/// Clones share the fixed scoring rule and the released quiet-move prior.
#[derive(Clone)]
struct ResearchFlavor<F> {
    /// Used for the flavour's scoring rule, closed over its experiment
    /// arguments; it holds no cache or history, so clones score identically,
    /// and the `Fn` bound makes a stateful closure a type error.
    score: F,
}

impl<F: Fn(&Position) -> i32 + Send> ResearchFlavor<F> {
    /// Used for wrapping a scoring closure; taking it by value here, rather
    /// than building the struct literally, is what lets the closure's position
    /// parameter be inferred as a borrow of any lifetime.
    ///
    /// # Arguments
    ///
    /// * `score` - side-to-move score of one flavour for a position
    ///
    /// # Returns
    ///
    /// Evaluator that scores with `score`.
    fn new(score: F) -> Self {
        Self { score }
    }
}

impl<F: Fn(&Position) -> i32 + Send> Evaluator for ResearchFlavor<F> {
    /// Used for scoring with the flavour's own rule.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// The flavour's calibrated side-to-move score.
    fn evaluate(&mut self, position: &Position) -> i32 {
        (self.score)(position)
    }
}

impl<F: Fn(&Position) -> i32 + Send> SearchEvaluator for ResearchFlavor<F> {
    /// Used for declaring that the configured board-only terms and quiet ordering are stable
    /// across roots and ignore clocks and ineffective en-passant targets.
    fn evaluation_cache_policy(&self) -> EvaluationCachePolicy {
        EvaluationCachePolicy::PersistentPosition
    }

    /// Used for reusing the release HCE's evaluator-owned quiet ordering prior.
    ///
    /// # Arguments
    ///
    /// * `position` - position the move is played in
    /// * `mv` - move to rank
    ///
    /// # Returns
    ///
    /// Ordering-only prior from `classical_quiet_move_prior`.
    fn quiet_move_order_prior(&self, position: &Position, mv: Move) -> i32 {
        classical_quiet_move_prior(position, mv)
    }
}

#[cfg(test)]
/// Research evaluator for the combined shuffle, king exposure and pawnless terms.
///
/// Created only through [`Classical::research_eval_batch`]; `false` is the
/// exact released baseline.
#[derive(Clone, Copy, Debug)]
struct ResearchEvalBatch {
    /// Used for selecting whether the three batched terms are active.
    enabled: bool,
    /// Used for retaining this percent of the score once the halfmove clock
    /// passes [`HALFMOVE_DAMPING_START`]; `100` is the released no-op.
    shuffle_percent: i32,
    /// Used for the king line-exposure penalty; `(0, 0)` is the released no-op.
    king_exposure: (i32, i32),
    /// Used for scaling a pawnless side's score; `100` is the released no-op.
    pawnless_percent: i32,
}

#[cfg(test)]
impl Evaluator for ResearchEvalBatch {
    /// Used for evaluating with the batch on or off.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Calibrated side-to-move score for the selected flavor.
    fn evaluate(&mut self, position: &Position) -> i32 {
        if self.enabled {
            Classical::research_eval_batch_evaluate_position(
                position,
                self.shuffle_percent,
                self.king_exposure,
                self.pawnless_percent,
            )
        } else {
            Classical::evaluate_position(position)
        }
    }
}

#[cfg(test)]
impl SearchEvaluator for ResearchEvalBatch {
    /// Uses the release policy for the control arm. The enabled arm can reuse
    /// repetition-key scores when its own damper is an identity.
    fn evaluation_cache_policy(&self) -> EvaluationCachePolicy {
        if !self.enabled {
            Classical.evaluation_cache_policy()
        } else if self.shuffle_percent >= 100 {
            EvaluationCachePolicy::PersistentPosition
        } else {
            EvaluationCachePolicy::Disabled
        }
    }

    /// Used for reusing the release HCE's evaluator-owned quiet ordering prior.
    ///
    /// # Arguments
    ///
    /// * `position` - position the move is played in
    /// * `mv` - move to rank
    ///
    /// # Returns
    ///
    /// Ordering-only prior from [`classical_quiet_move_prior`].
    fn quiet_move_order_prior(&self, position: &Position, mv: Move) -> i32 {
        classical_quiet_move_prior(position, mv)
    }
}

impl Classical {
    /// Reconstruct the pre-capacity controls for the frozen trace.
    pub(super) fn breakdown_with_attack_state(
        position: &Position,
        rich_attack_state: bool,
        king_danger_candidate: bool,
        passed_pawn_candidate: bool,
    ) -> ClassicalBreakdown {
        Self::breakdown_with_research::<false, false, false, false>(
            position,
            rich_attack_state,
            king_danger_candidate,
            passed_pawn_candidate,
        )
    }

    /// Reconstruct the fitted trace columns with the historical table selections.
    fn breakdown_with_research<
        const CANDIDATE_MOBILITY: bool,
        const CANDIDATE_THREATS: bool,
        const CANDIDATE_PAWN_STRUCTURE: bool,
        const CANDIDATE_PASSED_CURVE: bool,
    >(
        position: &Position,
        rich_attack_state: bool,
        king_danger_candidate: bool,
        passed_pawn_candidate: bool,
    ) -> ClassicalBreakdown {
        let phase = game_phase(position);
        let (mut result, pawn_files, attacks) = super::breakdown_prefix::<CANDIDATE_MOBILITY, _, _>(
            position,
            phase,
            rich_attack_state,
            &Release,
            &mut NoTrace,
        );
        result.pawns = if passed_pawn_candidate {
            let (released, features) =
                pawn_structure_and_passed_candidate_features(position, pawn_files, &attacks, phase);
            released.saturating_add(passed_pawn_fast_candidate_delta(features))
        } else {
            pawn_structure::<CANDIDATE_PAWN_STRUCTURE, CANDIDATE_PASSED_CURVE>(position, pawn_files)
        };
        result.mobility = mobility_term(&attacks, phase);
        if rich_attack_state {
            result.activity = activity_term(&attacks, phase);
            result.threats = rich_threat_term::<CANDIDATE_THREATS>(position, &attacks, phase);
            result.king_pressure = if king_danger_candidate {
                released_king_pressure(position, &attacks, phase, &mut NoTrace).0
            } else {
                king_pressure_term(position, &attacks, phase)
            };
        } else {
            result.threats = compact_threat_term(position, &attacks, phase);
        }
        result
    }

    /// Used for comparing the released and STR-280 king-danger scorers.
    ///
    /// Both flavors retain the released rich attack state and differ only in
    /// the final king-pressure term. This keeps the static audit and later
    /// search A/B isolated from every other HCE term.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to apply the fitted STR-280 scorer
    ///
    /// # Returns
    ///
    /// White-relative decomposition for the selected king-danger flavor.
    #[doc(hidden)]
    #[must_use]
    pub fn research_king_danger_breakdown(
        position: &Position,
        candidate: bool,
    ) -> ClassicalBreakdown {
        Self::breakdown_with_attack_state(position, true, candidate, false)
    }

    /// Used for evaluating one STR-280 flavor through the exact production
    /// score-calibration path.
    ///
    /// This research entry point exists so a separately built UCI binary can
    /// exercise the fitted candidate without adding a mutable protocol option
    /// or duplicating [`finalize_classical_white_score`] outside this module. Ordinary
    /// builds continue to call [`Self::evaluate_position`].
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to apply the fitted king-danger scorer
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[doc(hidden)]
    #[must_use]
    pub fn research_king_danger_evaluate_position(position: &Position, candidate: bool) -> i32 {
        let white_score = Self::research_king_danger_breakdown(position, candidate).white_score();
        finalize_classical_white_score(position, white_score)
    }

    /// Used for extracting named king-danger inputs without changing play.
    ///
    /// This diagnostic is deliberately computed from the same [`AttackMaps`]
    /// and helper path as the released evaluation. It exists for fitting and
    /// auditing STR-280; production scoring continues to use
    /// [`Self::breakdown`] until a candidate passes its declared gates.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose two kings are inspected
    ///
    /// # Returns
    ///
    /// White-relative feature vector plus the exact release phase.
    #[doc(hidden)]
    #[must_use]
    pub fn research_king_danger_features(position: &Position) -> KingDangerFeatures {
        let phase = game_phase(position);
        let attacks = AttackMaps::build(position);
        king_danger_features(position, &attacks, phase)
    }

    /// Used for extracting named passed-pawn realization inputs without
    /// changing play.
    ///
    /// This diagnostic shares [`is_passed`] and the exact released passer
    /// bonus scan with [`pawn_structure`]. The additional geometry is derived
    /// from the already established rich [`AttackMaps`]; production scoring
    /// remains unchanged while STR-293 is in its static-preparation stage.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose true passed pawns are inspected
    ///
    /// # Returns
    ///
    /// White-relative feature vector plus the exact release phase.
    #[doc(hidden)]
    #[must_use]
    pub fn research_passed_pawn_features(position: &Position) -> PassedPawnFeatures {
        let phase = game_phase(position);
        let attacks = AttackMaps::build(position);
        passed_pawn_features(position, &attacks, phase)
    }

    /// Used for comparing the released and STR-295 passed-pawn state
    /// scorers.
    ///
    /// Both flavours use rich attack state but pass `king_danger_candidate = false`
    /// and omit `promoted_capacity_delta`. Differencing against
    /// [`Self::breakdown`] would mix in the omitted connected-pawn term.
    /// Use this entry point's `candidate = false` arm as the baseline.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to apply the fitted STR-295 passer-state delta
    ///
    /// # Returns
    ///
    /// White-relative decomposition for the selected passed-pawn flavor.
    #[doc(hidden)]
    #[must_use]
    pub fn research_passed_pawn_breakdown(
        position: &Position,
        candidate: bool,
    ) -> ClassicalBreakdown {
        Self::breakdown_with_attack_state(position, true, false, candidate)
    }

    /// Used for comparing STR-280 with and without STR-297's mobility tables.
    ///
    /// Both arms use the fitted STR-280 king-danger scorer. The candidate arm
    /// changes only the compile-time mobility-table selection, leaving every
    /// attack mask, destination count, phase rule, and scoring constant
    /// identical. The existing king-pressure formula deliberately consumes
    /// the MG mobility edge, so its induced downstream delta remains part of
    /// this mobility-family experiment.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to use the trace-calibrated mobility tables
    ///
    /// # Returns
    ///
    /// White-relative decomposition for the selected STR-297 flavor.
    #[doc(hidden)]
    #[must_use]
    pub fn research_mobility_breakdown(position: &Position, candidate: bool) -> ClassicalBreakdown {
        if candidate {
            Self::breakdown_with_research::<true, false, false, false>(position, true, true, false)
        } else {
            Self::breakdown_with_research::<false, false, false, false>(position, true, true, false)
        }
    }

    /// Used for comparing STR-280 with and without STR-298's threat weights.
    ///
    /// Both arms use the fitted STR-280 king-danger scorer and the released
    /// mobility tables. The const-specialized candidate changes only the
    /// baked weights consumed by the existing rich threat traversal.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to use the trace-calibrated threat weights
    ///
    /// # Returns
    ///
    /// White-relative decomposition for the selected STR-298 flavor.
    #[doc(hidden)]
    #[must_use]
    pub fn research_threat_breakdown(position: &Position, candidate: bool) -> ClassicalBreakdown {
        if candidate {
            Self::breakdown_with_research::<false, true, false, false>(position, true, true, false)
        } else {
            Self::breakdown_with_research::<false, false, false, false>(position, true, true, false)
        }
    }

    /// Used for comparing STR-280 with and without STR-299's doubled-pawn weight.
    ///
    /// Both arms use the fitted STR-280 king-danger scorer and released
    /// mobility/threat weights. The compile-time candidate changes only the
    /// immediate multiplied by each existing per-file extra-pawn count.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to use the trace-calibrated doubled-pawn weight
    ///
    /// # Returns
    ///
    /// White-relative decomposition for the selected STR-299 flavor.
    #[doc(hidden)]
    #[must_use]
    pub fn research_pawn_structure_breakdown(
        position: &Position,
        candidate: bool,
    ) -> ClassicalBreakdown {
        if candidate {
            Self::breakdown_with_research::<false, false, true, false>(position, true, true, false)
        } else {
            Self::breakdown_with_research::<false, false, false, false>(position, true, true, false)
        }
    }

    /// Used for extracting STR-296's constant-time endgame-complexity inputs.
    ///
    /// The caller supplies the exact white-relative score being extended so
    /// the emitted sign and capped delta cannot drift from the composed
    /// STR-280 baseline. Missing kings make both king-geometry fields zero;
    /// all material-only fields remain available for bounded diagnostic FENs.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose material and king geometry are inspected
    /// * `pre_initiative_white_score` - white-relative score before STR-296
    ///
    /// # Returns
    ///
    /// Color-invariant raw values plus the exact white-relative candidate
    /// delta and release phase.
    #[doc(hidden)]
    #[must_use]
    pub fn research_initiative_features(
        position: &Position,
        pre_initiative_white_score: i32,
    ) -> InitiativeFeatures {
        initiative_features(position, pre_initiative_white_score, game_phase(position))
    }
}

// Historical controls for the existing term, symmetry, and cache tests.
#[cfg(test)]
impl Classical {
    /// Wrap a historical control for the original search and cache policy tests.
    fn attack_state_flavor(
        rich_attack_state: bool,
        king_danger_candidate: bool,
        passed_pawn_candidate: bool,
    ) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            let breakdown = Self::breakdown_with_attack_state(
                position,
                rich_attack_state,
                king_danger_candidate,
                passed_pawn_candidate,
            );
            finalize_classical_white_score(position, breakdown.white_score())
        })
    }

    /// Used for evaluating either the frozen compact HCE or the released
    /// rich attack state.
    ///
    /// This entry point exists for deterministic engine research. `false`
    /// selects the compact evaluator frozen before the attack-state experiment;
    /// `true` selects the rich path measured by that experiment while keeping
    /// every material, placement, pawn, bishop-pair, rook-file, king-shelter,
    /// mobility, and tempo term identical. Both arms deliberately keep the
    /// pre-STR-280 king-pressure term so the frozen contrast still isolates
    /// the attack state alone; neither arm is production since STR-280 was
    /// promoted. The ordinary engine uses [`Self::breakdown`].
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `rich_attack_state` - `true` for the released rich flavor, `false`
    ///   for the frozen compact flavor
    ///
    /// # Returns
    ///
    /// White-relative decomposition for the selected attack-state flavor.
    #[must_use]
    pub(super) fn research_breakdown(
        position: &Position,
        rich_attack_state: bool,
    ) -> ClassicalBreakdown {
        Self::breakdown_with_attack_state(position, rich_attack_state, false, false)
    }

    /// Used for creating an evaluator for paired baseline/candidate HCE
    /// experiments.
    ///
    /// The returned concrete type is intentionally opaque so research controls
    /// do not become a configurable UCI surface. `false` is the frozen compact
    /// attack term; `true` enables the richer shared attack-state slice.
    ///
    /// # Arguments
    ///
    /// * `rich_attack_state` - attack-state flavor the evaluator uses
    ///
    /// # Returns
    ///
    /// Search evaluator locked to the selected attack-state flavor.
    #[must_use]
    pub(super) fn research_attack_state(rich_attack_state: bool) -> impl SearchEvaluator + Clone {
        Self::attack_state_flavor(rich_attack_state, false, false)
    }

    /// Used for creating a search evaluator for the STR-280 A/B.
    ///
    /// # Arguments
    ///
    /// * `candidate` - whether to apply the fitted king-danger scorer
    ///
    /// # Returns
    ///
    /// Search evaluator locked to the requested king-danger flavor.
    #[must_use]
    pub(super) fn research_king_danger(candidate: bool) -> impl SearchEvaluator + Clone {
        Self::attack_state_flavor(true, candidate, false)
    }

    /// Used for comparing STR-280 with STR-304's pawn-file proximity term.
    ///
    /// Both arms use the fitted STR-280 king-danger scorer. The candidate arm
    /// adds only the bounded, phase-tapered nearest-pawn-file balance to the
    /// king-placement field, leaving every attack map and existing term exact.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to add the fitted proximity correction
    ///
    /// # Returns
    ///
    /// White-relative decomposition for the selected STR-304 flavor.
    #[must_use]
    pub(super) fn research_king_pawn_proximity_breakdown(
        position: &Position,
        candidate: bool,
    ) -> ClassicalBreakdown {
        let mut breakdown = Self::research_king_danger_breakdown(position, true);
        if candidate {
            breakdown.kings = breakdown
                .kings
                .saturating_add(king_pawn_file_proximity_term(
                    position,
                    game_phase(position),
                ));
        }
        breakdown
    }

    /// Used for evaluating one STR-304 flavor through production calibration.
    ///
    /// This research-only entry point composes STR-304 on STR-280 without
    /// changing [`Self::evaluate_position`] or adding a mutable UCI option.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to add the fitted proximity correction
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_king_pawn_proximity_evaluate_position(
        position: &Position,
        candidate: bool,
    ) -> i32 {
        let white_score =
            Self::research_king_pawn_proximity_breakdown(position, candidate).white_score();
        finalize_classical_white_score(position, white_score)
    }

    /// Used for auditing the frozen passed-pawn quadratic coefficient.
    ///
    /// This diagnostic performs no independent passer recognition. It consumes
    /// the color, rank, released bonus, and blocker state emitted by the one
    /// production traversal, then replays the fixed coefficient grid `0..=16`.
    /// Normal evaluation never calls this path.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose true passed pawns are inspected
    ///
    /// # Returns
    ///
    /// Exact released bonus, phase, and White-relative delta for each grid
    /// coefficient.
    #[must_use]
    pub(super) fn research_passed_pawn_curve_features(
        position: &Position,
    ) -> PassedPawnCurveFeatures {
        passed_pawn_curve_features(position, game_phase(position))
    }

    /// Used for creating a search evaluator for the STR-295 A/B.
    ///
    /// # Arguments
    ///
    /// * `candidate` - whether to apply the fitted realization delta
    ///
    /// # Returns
    ///
    /// Search evaluator locked to the requested passed-pawn flavor.
    #[must_use]
    pub(super) fn research_passed_pawns(candidate: bool) -> impl SearchEvaluator + Clone {
        Self::attack_state_flavor(true, false, candidate)
    }

    /// Used for creating a search evaluator for the STR-297 A/B.
    ///
    /// # Arguments
    ///
    /// * `candidate` - whether to use the trace-calibrated mobility tables
    ///
    /// # Returns
    ///
    /// Search evaluator locked to the requested mobility flavor.
    #[must_use]
    pub(super) fn research_mobility(candidate: bool) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_mobility_evaluate_position(position, candidate)
        })
    }

    /// Used for evaluating one STR-297 flavor through production score
    /// calibration.
    ///
    /// This research-only entry point composes STR-297 on STR-280 without
    /// changing [`Self::evaluate_position`] or exposing a mutable UCI option.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to use the trace-calibrated mobility tables
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_mobility_evaluate_position(position: &Position, candidate: bool) -> i32 {
        let white_score = Self::research_mobility_breakdown(position, candidate).white_score();
        finalize_classical_white_score(position, white_score)
    }

    /// Used for creating a search evaluator for the STR-298 A/B.
    ///
    /// # Arguments
    ///
    /// * `candidate` - whether to use the trace-calibrated threat weights
    ///
    /// # Returns
    ///
    /// Search evaluator locked to the requested threat flavor.
    #[must_use]
    pub(super) fn research_threats(candidate: bool) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_threat_evaluate_position(position, candidate)
        })
    }

    /// Used for evaluating one STR-298 flavor through production score
    /// calibration.
    ///
    /// This research-only entry point composes STR-298 on STR-280 without
    /// changing [`Self::evaluate_position`] or adding a mutable UCI option.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to use the trace-calibrated threat weights
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_threat_evaluate_position(position: &Position, candidate: bool) -> i32 {
        let white_score = Self::research_threat_breakdown(position, candidate).white_score();
        finalize_classical_white_score(position, white_score)
    }

    /// Used for creating a search evaluator for the STR-299 A/B.
    ///
    /// # Arguments
    ///
    /// * `candidate` - whether to use the trace-calibrated doubled-pawn weight
    ///
    /// # Returns
    ///
    /// Search evaluator locked to the requested pawn-structure flavor.
    #[must_use]
    pub(super) fn research_pawn_structure(candidate: bool) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_pawn_structure_evaluate_position(position, candidate)
        })
    }

    /// Used for evaluating one STR-299 flavor through production score calibration.
    ///
    /// This research-only entry point composes STR-299 on STR-280 without
    /// changing [`Self::evaluate_position`] or exposing a mutable UCI option.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to use the trace-calibrated doubled-pawn weight
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_pawn_structure_evaluate_position(
        position: &Position,
        candidate: bool,
    ) -> i32 {
        let white_score =
            Self::research_pawn_structure_breakdown(position, candidate).white_score();
        finalize_classical_white_score(position, white_score)
    }

    /// Used for comparing STR-280 with STR-306's passed-pawn rank curve.
    ///
    /// Both arms use the fitted STR-280 king-danger scorer. Const
    /// specialization changes only the quadratic multiplication immediate in
    /// the shared true-passer traversal; every other pawn and evaluation term
    /// is identical.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to use the trace-calibrated quadratic
    ///
    /// # Returns
    ///
    /// White-relative decomposition for the selected STR-306 flavor.
    #[must_use]
    pub(super) fn research_passed_pawn_curve_breakdown(
        position: &Position,
        candidate: bool,
    ) -> ClassicalBreakdown {
        if candidate {
            Self::breakdown_with_research::<false, false, false, true>(position, true, true, false)
        } else {
            Self::breakdown_with_research::<false, false, false, false>(position, true, true, false)
        }
    }

    /// Used for evaluating one STR-306 flavor through production calibration.
    ///
    /// This immutable research entry point composes the candidate on STR-280
    /// without adding a mutable UCI option or changing [`Self::evaluate_position`].
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to use the trace-calibrated quadratic
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_passed_pawn_curve_evaluate_position(
        position: &Position,
        candidate: bool,
    ) -> i32 {
        let white_score =
            Self::research_passed_pawn_curve_breakdown(position, candidate).white_score();
        finalize_classical_white_score(position, white_score)
    }

    /// Used for evaluating a position in the immutable STR-306 UCI build without a
    /// runtime flavor flag.
    ///
    /// The direct const-specialized call ensures optimized candidate play has
    /// the same passer-loop control flow as release evaluation and changes
    /// only the squared-advance multiplication immediate.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score with STR-280 and coefficient two enabled.
    #[must_use]
    pub(super) fn research_passed_pawn_curve_candidate_evaluate_position(
        position: &Position,
    ) -> i32 {
        let white_score =
            Self::breakdown_with_research::<false, false, false, true>(position, true, true, false)
                .white_score();
        finalize_classical_white_score(position, white_score)
    }

    /// Used for creating a const-specialized STR-306 search evaluator.
    ///
    /// # Returns
    ///
    /// Opaque search evaluator with STR-280 and coefficient two enabled.
    #[must_use]
    pub(super) fn research_passed_pawn_curve_candidate() -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(Self::research_passed_pawn_curve_candidate_evaluate_position)
    }

    /// Used for creating a search evaluator for the STR-296 A/B.
    ///
    /// Both arms include STR-280's fitted king-danger scorer. The candidate
    /// arm alone adds the fitted initiative delta, keeping the eventual
    /// composition boundary explicit and leaving the release evaluator
    /// unchanged.
    ///
    /// # Arguments
    ///
    /// * `candidate` - whether to apply the fitted initiative correction
    ///
    /// # Returns
    ///
    /// Search evaluator locked to the requested initiative flavor.
    #[must_use]
    pub(super) fn research_initiative(candidate: bool) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_initiative_evaluate_position(position, candidate)
        })
    }

    /// Used for creating a search evaluator that composes STR-304 with
    /// STR-319.
    ///
    /// # Arguments
    ///
    /// * `backward_penalty` - STR-323 backward penalty as a
    ///   `(middlegame, endgame)` pair; `(0, 0)` disables it
    /// * `pawn_count_material` - whether to add the STR-321 material term
    /// * `per_king_danger` - whether to convert king danger per defender
    /// * `pawnless_scaling` - whether to scale pawnless drawn endings    ///
    /// # Returns
    ///
    /// Search evaluator locked to the requested composition.
    #[must_use]
    pub(super) fn research_extra_features(
        backward_penalty: (i32, i32),
        pawn_count_material: bool,
        per_king_danger: bool,
        pawnless_scaling: bool,
    ) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_extra_features_evaluate_position(
                position,
                backward_penalty,
                pawn_count_material,
                per_king_danger,
                pawnless_scaling,
            )
        })
    }

    /// Used for evaluating one composed-feature flavor through the production
    /// score-calibration path.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `backward_penalty` - STR-323 backward penalty as a
    ///   `(middlegame, endgame)` pair; `(0, 0)` disables it
    /// * `pawn_count_material` - whether to add the STR-321 material term
    /// * `per_king_danger` - whether to convert king danger per defender
    /// * `pawnless_scaling` - whether to scale pawnless drawn endings    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_extra_features_evaluate_position(
        position: &Position,
        backward_penalty: (i32, i32),
        pawn_count_material: bool,
        per_king_danger: bool,
        pawnless_scaling: bool,
    ) -> i32 {
        let mut breakdown = Self::breakdown_with_attack_state(position, true, true, false);
        let phase = game_phase(position);
        if per_king_danger {
            let attacks = AttackMaps::build(position);
            breakdown.king_pressure = per_king_danger_pressure(position, &attacks, phase);
        }
        let (connected_pawns, king_pawn_file) = promoted_capacity_delta(position, phase);
        breakdown.pawns = breakdown.pawns.saturating_add(connected_pawns);
        breakdown.kings = breakdown.kings.saturating_add(king_pawn_file);
        if backward_penalty != (0, 0) {
            breakdown.pawns = breakdown.pawns.saturating_add(backward_pawn_term(
                position,
                phase,
                backward_penalty,
            ));
        }
        if pawn_count_material {
            breakdown.material = breakdown
                .material
                .saturating_add(pawn_count_material_adjustment(position));
        }
        let mut white_score = breakdown.white_score();
        if pawnless_scaling {
            white_score = white_score * pawnless_scale_percent(position, white_score) / 100;
        }
        finalize_classical_white_score(position, white_score)
    }

    /// Used for constructing one `STR-20260807-337` evaluation-scale flavor.
    ///
    /// The flavor multiplies the released white-relative total by
    /// `scale_percent` before calibration and clamping. It changes *only* the
    /// dispersion of the evaluation: the ordering of any two positions is
    /// preserved exactly, up to integer ties, because a positive scale is a
    /// monotone map.
    ///
    /// A whole-score rescale changes how the score compares to the search's
    /// absolute pruning margins and fixed material values.
    ///
    /// # Arguments
    ///
    /// * `scale_percent` - percentage applied to the white-relative total;
    ///   `100` reproduces the release exactly
    ///
    /// # Returns
    ///
    /// A cloneable evaluator over the selected flavor.
    #[must_use]
    pub(super) fn research_eval_scale(scale_percent: i32) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_eval_scale_evaluate_position(position, scale_percent)
        })
    }

    /// Used for evaluating one `STR-20260807-337` flavor through the
    /// production score calibration path.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `scale_percent` - percentage applied to the white-relative total
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_eval_scale_evaluate_position(
        position: &Position,
        scale_percent: i32,
    ) -> i32 {
        let white = Self::breakdown(position).white_score();
        finalize_classical_white_score(position, white * scale_percent / 100)
    }

    /// Used for constructing one `STR-20260807-340` positional-scale flavor.
    ///
    /// Scale the positional terms while holding material and the search's
    /// absolute pruning margins and exchange values fixed.
    ///
    /// # Arguments
    ///
    /// * `scale_percent` - percentage applied to every non-material term;
    ///   `100` reproduces the release exactly
    ///
    /// # Returns
    ///
    /// A cloneable evaluator over the selected flavor.
    #[must_use]
    pub(super) fn research_positional_scale(scale_percent: i32) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_positional_scale_evaluate_position(position, scale_percent)
        })
    }

    /// Used for evaluating one `STR-20260807-340` flavor through the
    /// production score calibration path.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `scale_percent` - percentage applied to every non-material term
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_positional_scale_evaluate_position(
        position: &Position,
        scale_percent: i32,
    ) -> i32 {
        let breakdown = Self::breakdown(position);
        let white = breakdown.white_score();
        let positional = white - breakdown.material;
        finalize_classical_white_score(
            position,
            breakdown.material + positional * scale_percent / 100,
        )
    }

    /// Used for building the `STR-20260806-332` bad-bishop flavour as a
    /// build-only evaluator rather than a mutable option.
    ///
    /// # Arguments
    ///
    /// * `scale_percent` - percentage scaling the bad-bishop penalty; `0`
    ///   selects the baseline
    ///
    /// # Returns
    ///
    /// An evaluator identical to the released Classical one but for that term.
    #[must_use]
    pub(super) fn research_bishop_pawns(scale_percent: i32) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_bishop_pawns_evaluate_position(position, scale_percent)
        })
    }

    /// Used for evaluating one `STR-20260806-332` flavor through the production
    /// score calibration path.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `scale_percent` - ramp percentage; `0` selects the baseline
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_bishop_pawns_evaluate_position(
        position: &Position,
        scale_percent: i32,
    ) -> i32 {
        let mut breakdown = Self::breakdown(position);
        if scale_percent != 0 {
            breakdown.bishops = breakdown.bishops.saturating_add(bishop_pawn_term(
                position,
                game_phase(position),
                scale_percent,
            ));
        }
        finalize_classical_white_score(position, breakdown.white_score())
    }

    /// Evaluate the combined shuffle damper, king exposure and pawnless terms.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `shuffle_percent` - score retained at a full halfmove clock
    /// * `king_exposure` - untapered pair per square the king's queen-reach covers
    /// * `pawnless_percent` - score retained when the stronger side is pawnless
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_eval_batch_evaluate_position(
        position: &Position,
        shuffle_percent: i32,
        king_exposure: (i32, i32),
        pawnless_percent: i32,
    ) -> i32 {
        let mut breakdown = Self::breakdown(position);
        breakdown.kings = breakdown.kings.saturating_add(king_line_exposure_term(
            position,
            game_phase(position),
            king_exposure,
        ));
        let damped = shuffle_damped_score(
            breakdown.white_score(),
            i32::from(position.halfmove_clock()),
            shuffle_percent,
        );
        let scaled = pawn_count_scaled_score(position, damped, pawnless_percent);
        finalize_classical_white_score(position, scaled)
    }

    /// Used for creating the `STR-20260820-438` evaluation-batch flavor.
    ///
    /// # Arguments
    ///
    /// * `enabled` - `false` selects the exact released baseline
    ///
    /// # Returns
    ///
    /// A cloneable evaluator over the selected flavor.
    #[must_use]
    pub(super) fn research_eval_batch(enabled: bool) -> impl SearchEvaluator + Clone {
        ResearchEvalBatch {
            enabled,
            shuffle_percent: 55,
            king_exposure: (2, 1),
            pawnless_percent: 45,
        }
    }

    /// Isolate the shuffling damper by disabling the other research terms.
    ///
    /// # Arguments
    ///
    /// * `percent` - score retained past [`super::HALFMOVE_DAMPING_START`]; `100` is
    ///   the released no-op and must score exactly `0.500000`
    ///
    /// # Returns
    ///
    /// A cloneable evaluator with the damper active and the batch's other two
    /// terms at their released no-ops.
    #[must_use]
    pub(super) fn research_shuffle_damper(percent: i32) -> impl SearchEvaluator + Clone {
        ResearchEvalBatch {
            enabled: true,
            shuffle_percent: percent,
            king_exposure: (0, 0),
            pawnless_percent: 100,
        }
    }

    /// Used for evaluating one `STR-20260819-433` absolute-pin flavor through
    /// the production score calibration path.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `middlegame` - untapered middlegame penalty per pinned piece
    /// * `endgame` - untapered endgame penalty per pinned piece
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_absolute_pins_evaluate_position(
        position: &Position,
        middlegame: i32,
        endgame: i32,
    ) -> i32 {
        let mut breakdown = Self::breakdown(position);
        breakdown.threats = breakdown.threats.saturating_add(absolute_pin_term(
            position,
            game_phase(position),
            (middlegame, endgame),
        ));
        finalize_classical_white_score(position, breakdown.white_score())
    }

    /// Used for creating the `STR-20260819-433` absolute-pin flavor.
    ///
    /// # Arguments
    ///
    /// * `middlegame` - untapered middlegame penalty per pinned piece
    /// * `endgame` - untapered endgame penalty per pinned piece
    ///
    /// # Returns
    ///
    /// A cloneable evaluator over the selected flavor; `(0, 0)` is the exact
    /// released baseline.
    #[must_use]
    pub(super) fn research_absolute_pins(
        middlegame: i32,
        endgame: i32,
    ) -> impl SearchEvaluator + Clone {
        ResearchFlavor::new(move |position| {
            Self::research_absolute_pins_evaluate_position(position, middlegame, endgame)
        })
    }

    /// Used for evaluating one STR-296 flavor through the production score
    /// calibration path.
    ///
    /// Both flavors start from the STR-280 candidate breakdown. This function
    /// is kept separate from [`Self::evaluate_position`] so a research binary
    /// cannot silently enable the candidate in release play.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to apply the fitted initiative correction
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score from the side-to-move perspective.
    #[must_use]
    pub(super) fn research_initiative_evaluate_position(
        position: &Position,
        candidate: bool,
    ) -> i32 {
        finalize_classical_white_score(
            position,
            Self::research_initiative_white_score(position, candidate),
        )
    }

    /// Used for composing STR-280 and STR-296 before score calibration.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `candidate` - whether to add the initiative correction
    ///
    /// # Returns
    ///
    /// White-relative STR-280 score, optionally extended by STR-296.
    fn research_initiative_white_score(position: &Position, candidate: bool) -> i32 {
        let white_score =
            Self::breakdown_with_attack_state(position, true, true, false).white_score();
        if !candidate {
            return white_score;
        }
        let features = initiative_features(position, white_score, game_phase(position));
        white_score.saturating_add(features.candidate_delta)
    }
}
