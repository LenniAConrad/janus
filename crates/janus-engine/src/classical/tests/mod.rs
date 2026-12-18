//! Unit tests for the classical evaluation and its Java-calibrated oracles.
//!
//! Fixtures compare individual breakdown terms, raw attack-map accumulators,
//! and quiet-move priors against values captured from the `ChessRTK` Java
//! implementation, and verify color symmetry throughout.

use super::piece_square::{edge_penalty, folded_placement_index, PLACEMENT_DELTA};
use super::pieces::{mobility_scores, outpost_mask};
use super::*;
use crate::score::INFINITY;
use crate::{AlphaBeta, SearchLimits};

/// Passed-pawn, initiative and tapered-term checks of the released evaluator and its candidates.
mod terms;

/// Mobility, outpost, threat and pawn-structure term checks.
mod mobility_threats;

/// King-danger, safe-check and shelter feature checks.
mod king_danger;

/// Endgame scaling, whole-evaluation symmetry, pawn-term, quiet-prior and research-flavour checks.
mod scaling_priors;

/// Used for exposing the four raw safe-check destination counts in unit
/// fixtures without applying the queen-presence scale.
fn fixture_safe_checks(fen: &str, king_color: Color) -> [i32; 4] {
    let position = Position::from_fen(fen).unwrap();
    let attacks = AttackMaps::build(&position);
    let king = position.king_square(king_color);
    safe_check_destinations(&position, &attacks, king_color, king)
}

/// Used for naming one flavour under test: its label, the evaluator built
/// through the public constructor, and the direct computation it must match.
type ResearchPair = (
    &'static str,
    Box<dyn SearchEvaluator>,
    Box<dyn Fn(&Position) -> i32>,
);

/// Used for pairing a public research evaluator with the direct computation it
/// must reproduce, so [`research_evaluators_match_their_direct_functions`] can
/// walk every flavour through the same positions.
///
/// # Arguments
///
/// * `name` - flavour label reported when the pair disagrees
/// * `evaluator` - evaluator built through the flavour's public constructor
/// * `direct` - the same computation made without the evaluator wrapper
///
/// # Returns
///
/// The label, the boxed evaluator and the boxed direct computation.
fn research_pair<E: SearchEvaluator + 'static>(
    name: &'static str,
    evaluator: E,
    direct: impl Fn(&Position) -> i32 + 'static,
) -> ResearchPair {
    (name, Box::new(evaluator), Box::new(direct))
}

/// Used for building the flavours selected by one boolean, each as a pair with
/// the direct computation it wraps.
///
/// # Returns
///
/// Both settings of the attack-state, king-danger, passed-pawn, mobility,
/// threat, pawn-structure and initiative flavours, plus the const-specialized STR-306
/// passed-pawn curve.
fn research_flag_pairs() -> Vec<ResearchPair> {
    let white_relative = |position: &Position, breakdown: ClassicalBreakdown| {
        finalize_classical_white_score(position, breakdown.white_score())
    };
    vec![
        research_pair(
            "attack_state(false)",
            Classical::research_attack_state(false),
            move |p| white_relative(p, Classical::research_breakdown(p, false)),
        ),
        research_pair(
            "attack_state(true)",
            Classical::research_attack_state(true),
            move |p| white_relative(p, Classical::research_breakdown(p, true)),
        ),
        research_pair(
            "king_danger(false)",
            Classical::research_king_danger(false),
            |p| Classical::research_king_danger_evaluate_position(p, false),
        ),
        research_pair(
            "king_danger(true)",
            Classical::research_king_danger(true),
            |p| Classical::research_king_danger_evaluate_position(p, true),
        ),
        research_pair(
            "passed_pawns(false)",
            Classical::research_passed_pawns(false),
            move |p| white_relative(p, Classical::research_passed_pawn_breakdown(p, false)),
        ),
        research_pair(
            "passed_pawns(true)",
            Classical::research_passed_pawns(true),
            move |p| white_relative(p, Classical::research_passed_pawn_breakdown(p, true)),
        ),
        research_pair(
            "mobility(false)",
            Classical::research_mobility(false),
            |p| Classical::research_mobility_evaluate_position(p, false),
        ),
        research_pair("mobility(true)", Classical::research_mobility(true), |p| {
            Classical::research_mobility_evaluate_position(p, true)
        }),
        research_pair("threats(false)", Classical::research_threats(false), |p| {
            Classical::research_threat_evaluate_position(p, false)
        }),
        research_pair("threats(true)", Classical::research_threats(true), |p| {
            Classical::research_threat_evaluate_position(p, true)
        }),
        research_pair(
            "pawn_structure(false)",
            Classical::research_pawn_structure(false),
            |p| Classical::research_pawn_structure_evaluate_position(p, false),
        ),
        research_pair(
            "pawn_structure(true)",
            Classical::research_pawn_structure(true),
            |p| Classical::research_pawn_structure_evaluate_position(p, true),
        ),
        research_pair(
            "passed_pawn_curve_candidate",
            Classical::research_passed_pawn_curve_candidate(),
            Classical::research_passed_pawn_curve_candidate_evaluate_position,
        ),
        research_pair(
            "initiative(false)",
            Classical::research_initiative(false),
            |p| Classical::research_initiative_evaluate_position(p, false),
        ),
        research_pair(
            "initiative(true)",
            Classical::research_initiative(true),
            |p| Classical::research_initiative_evaluate_position(p, true),
        ),
    ]
}

/// Used for building the composed-feature and explicit-parameter flavours, each
/// as a pair with the direct computation it wraps.
///
/// # Returns
///
/// Four `research_extra_features` compositions with distinct arguments.
fn research_composed_pairs() -> Vec<ResearchPair> {
    vec![
        research_pair(
            "extra_features(off)",
            Classical::research_extra_features((0, 0), false, false, false),
            |p| {
                Classical::research_extra_features_evaluate_position(p, (0, 0), false, false, false)
            },
        ),
        research_pair(
            "extra_features(all)",
            Classical::research_extra_features((7, 11), true, true, true),
            |p| Classical::research_extra_features_evaluate_position(p, (7, 11), true, true, true),
        ),
        research_pair(
            "extra_features(mixed)",
            Classical::research_extra_features((5, 3), false, true, false),
            |p| Classical::research_extra_features_evaluate_position(p, (5, 3), false, true, false),
        ),
        research_pair(
            "extra_features(mixed_flags)",
            Classical::research_extra_features((0, 0), true, false, true),
            |p| Classical::research_extra_features_evaluate_position(p, (0, 0), true, false, true),
        ),
    ]
}

/// Used for building the integer-scaled and per-term flavours, each as a pair
/// with the direct computation it wraps.
///
/// # Returns
///
/// Three settings each of `research_eval_scale`, `research_positional_scale`,
/// `research_bishop_pawns` and `research_absolute_pins`.
fn research_scale_pairs() -> Vec<ResearchPair> {
    vec![
        research_pair(
            "eval_scale(100)",
            Classical::research_eval_scale(100),
            |p| Classical::research_eval_scale_evaluate_position(p, 100),
        ),
        research_pair("eval_scale(63)", Classical::research_eval_scale(63), |p| {
            Classical::research_eval_scale_evaluate_position(p, 63)
        }),
        research_pair(
            "eval_scale(150)",
            Classical::research_eval_scale(150),
            |p| Classical::research_eval_scale_evaluate_position(p, 150),
        ),
        research_pair(
            "positional_scale(100)",
            Classical::research_positional_scale(100),
            |p| Classical::research_positional_scale_evaluate_position(p, 100),
        ),
        research_pair(
            "positional_scale(40)",
            Classical::research_positional_scale(40),
            |p| Classical::research_positional_scale_evaluate_position(p, 40),
        ),
        research_pair(
            "positional_scale(130)",
            Classical::research_positional_scale(130),
            |p| Classical::research_positional_scale_evaluate_position(p, 130),
        ),
        research_pair(
            "bishop_pawns(0)",
            Classical::research_bishop_pawns(0),
            |p| Classical::research_bishop_pawns_evaluate_position(p, 0),
        ),
        research_pair(
            "bishop_pawns(100)",
            Classical::research_bishop_pawns(100),
            |p| Classical::research_bishop_pawns_evaluate_position(p, 100),
        ),
        research_pair(
            "bishop_pawns(250)",
            Classical::research_bishop_pawns(250),
            |p| Classical::research_bishop_pawns_evaluate_position(p, 250),
        ),
        research_pair(
            "absolute_pins(0,0)",
            Classical::research_absolute_pins(0, 0),
            |p| Classical::research_absolute_pins_evaluate_position(p, 0, 0),
        ),
        research_pair(
            "absolute_pins(12,20)",
            Classical::research_absolute_pins(12, 20),
            |p| Classical::research_absolute_pins_evaluate_position(p, 12, 20),
        ),
        research_pair(
            "absolute_pins(-5,7)",
            Classical::research_absolute_pins(-5, 7),
            |p| Classical::research_absolute_pins_evaluate_position(p, -5, 7),
        ),
    ]
}

/// Used for proving that every argument of a research constructor reaches the
/// score, which equality with a direct call alone cannot show.
///
/// A constructor that ignored its flag or argument would still equal a direct
/// call whenever that argument happens not to move the score on the walked
/// positions. Flavours built by one constructor with different arguments must
/// therefore score differently on at least one of them.
///
/// # Arguments
///
/// * `flavours` - the labelled pairs; a label is `family(arguments)`
/// * `walked_scores` - for each flavour, its score at every walked position in
///   walk order
///
/// # Panics
///
/// Panics naming the first two same-family flavours whose scores were equal
/// everywhere.
fn assert_same_family_flavours_differ(flavours: &[ResearchPair], walked_scores: &[Vec<i32>]) {
    let family = |label: &str| label.split('(').next().unwrap().to_owned();
    for first in 0..flavours.len() {
        for second in first + 1..flavours.len() {
            if family(flavours[first].0) != family(flavours[second].0) {
                continue;
            }
            assert_ne!(
                walked_scores[first], walked_scores[second],
                "{} and {} score the same on every walked position, so a dropped argument \
                 would go unnoticed",
                flavours[first].0, flavours[second].0
            );
        }
    }
}

#[cfg(janus_research_tools)]
include!("parameter_pairs.rs");
