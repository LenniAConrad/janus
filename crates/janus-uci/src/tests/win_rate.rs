//! Reported `cp` and `wdl` follow each evaluator's fitted win-rate model
//! (`JAN-UCI-012`): 100 centipawns is the score the side to move wins half its
//! games with at game ply 64, the WDL triplet is the fitted logistic at the
//! root's ply, and an evaluator without a fit prints what it printed before.

use crate::evaluator::EvaluatorKind;
use crate::report::write_search_info;
use crate::win_rate::ScoreScale;
use janus_core::Position;
use janus_engine::SearchInfo;
use std::time::Duration;

use crate::evaluator::{nnue_search_score, NNUE_SEARCH_SCALE_PERCENT};
use crate::report::score_wdl;
use crate::win_rate::{game_ply, WinRateKnot, CLASSICAL, REFERENCE_PLY, UPSTREAM_NNUE};

/// Used for naming both fitted tables in loops.
const FITTED: [(&str, &[WinRateKnot]); 2] =
    [("Classical", &CLASSICAL), ("UpstreamNNUE", &UPSTREAM_NNUE)];

/// Used for reading a table's 50 % point at the reference ply.
///
/// # Arguments
///
/// * `knots` - a fitted table
///
/// # Returns
///
/// The `even` value of the knot at [`REFERENCE_PLY`].
fn reference_even(knots: &[WinRateKnot]) -> i32 {
    knots
        .iter()
        .find(|knot| knot.ply == REFERENCE_PLY)
        .expect("reference knot")
        .even
}

/// Used for verifying that every fitted table ascends by ply, holds exactly
/// one knot at the reference ply, and has positive parameters, the shape
/// [`ScoreScale::wdl`] and [`ScoreScale::centipawns`] rely on.
#[test]
fn fitted_tables_ascend_and_hold_the_reference_ply() {
    for (name, knots) in FITTED {
        assert!(
            knots.windows(2).all(|pair| pair[0].ply < pair[1].ply),
            "{name}"
        );
        assert_eq!(
            knots
                .iter()
                .filter(|knot| knot.ply == REFERENCE_PLY)
                .count(),
            1,
            "{name}"
        );
        assert!(
            knots.iter().all(|knot| knot.even > 0 && knot.spread > 0),
            "{name}"
        );
    }
}

/// Used for verifying that only the families with fitted match data get a
/// fitted scale.
#[test]
fn only_measured_evaluators_are_fitted() {
    assert_eq!(
        ScoreScale::for_evaluator(EvaluatorKind::Classical),
        ScoreScale::Fitted(&CLASSICAL)
    );
    assert_eq!(
        ScoreScale::for_evaluator(EvaluatorKind::UpstreamNnue),
        ScoreScale::Fitted(&UPSTREAM_NNUE)
    );
    for kind in [
        EvaluatorKind::CompactNnue,
        EvaluatorKind::Sf19Nnue,
        EvaluatorKind::SmallNnue,
        #[cfg(feature = "cnn")]
        EvaluatorKind::Cnn,
        #[cfg(feature = "bt4")]
        EvaluatorKind::Bt4,
    ] {
        assert_eq!(ScoreScale::for_evaluator(kind), ScoreScale::Raw, "{kind:?}");
    }
}

/// Used for pinning the scale the `UpstreamNNUE` table was fitted at: its
/// match data searched with NNUE scores at 100 %, so a different
/// [`NNUE_SEARCH_SCALE_PERCENT`] needs a refit with `scripts/fit_score_scale.py`.
/// The 100 % conversion must also preserve extreme model outputs without
/// overflowing an intermediate product or reversing the score's sign.
#[test]
fn the_nnue_table_matches_the_search_scale_it_was_fitted_at() {
    assert_eq!(NNUE_SEARCH_SCALE_PERCENT, 100);
    for raw in [
        i32::MIN,
        i32::MIN / 100 - 1,
        -32_000,
        -1,
        0,
        1,
        32_000,
        i32::MAX / 100 + 1,
        i32::MAX,
    ] {
        assert_eq!(nnue_search_score(raw), raw);
    }
}

/// Used for verifying the definition of the unit: the reference ply's 50 %
/// point reports as exactly one pawn with an even win chance.
#[test]
fn the_reference_score_reports_one_pawn_and_half_the_wins() {
    for (name, knots) in FITTED {
        let scale = ScoreScale::Fitted(knots);
        let even = reference_even(knots);
        assert_eq!(scale.centipawns(even), 100, "{name}");
        assert_eq!(scale.centipawns(-even), -100, "{name}");
        assert_eq!(scale.centipawns(0), 0, "{name}");
        assert_eq!(scale.wdl(even, u32::from(REFERENCE_PLY))[0], 500, "{name}");
        assert_eq!(scale.wdl(-even, u32::from(REFERENCE_PLY))[2], 500, "{name}");
    }
}

/// Used for verifying that conversion rounds half away from zero, is odd and
/// never reorders two scores.
#[test]
fn centipawns_round_half_away_from_zero_and_keep_order() {
    let classical = ScoreScale::Fitted(&CLASSICAL);
    // 131 internal units per pawn: 65 is 49.6 cp, 66 is 50.4 cp.
    assert_eq!(classical.centipawns(65), 50);
    assert_eq!(classical.centipawns(66), 50);
    assert_eq!(classical.centipawns(-65), -50);
    assert_eq!(classical.centipawns(i32::MAX), 1_639_300_494);
    for (name, knots) in FITTED {
        let scale = ScoreScale::Fitted(knots);
        let mut previous = scale.centipawns(-5_001);
        for score in -5_000..=5_000 {
            let reported = scale.centipawns(score);
            assert!(reported >= previous, "{name}: {score}");
            assert_eq!(scale.centipawns(-score), -reported, "{name}: {score}");
            previous = reported;
        }
    }
}

/// Used for verifying that every fitted triplet sums to 1000, mirrors under a
/// negated score and wins more as the score rises, at plies before, between,
/// on and beyond the knots.
#[test]
fn fitted_wdl_sums_mirrors_and_rises_with_the_score() {
    for (name, knots) in FITTED {
        let scale = ScoreScale::Fitted(knots);
        for ply in [0, 17, 32, 64, 80, 150, 224, 600] {
            let mut previous_win = 0;
            for score in (-2_000..=2_000).step_by(7) {
                let [win, draw, loss] = scale.wdl(score, ply);
                assert_eq!(win + draw + loss, 1_000, "{name}: {score} at {ply}");
                assert_eq!(
                    scale.wdl(-score, ply),
                    [loss, draw, win],
                    "{name}: {score} at {ply}"
                );
                assert!(win >= previous_win, "{name}: {score} at {ply}");
                previous_win = win;
            }
        }
    }
}

/// Used for verifying linear interpolation between knots and constant
/// parameters outside them.
#[test]
fn fitted_wdl_interpolates_between_knots_and_holds_outside_them() {
    for (name, knots) in FITTED {
        let scale = ScoreScale::Fitted(knots);
        let first = knots.first().unwrap();
        let last = knots.last().unwrap();
        for score in [-700, -90, 0, 45, 300, 1_200] {
            assert_eq!(
                scale.wdl(score, 0),
                scale.wdl(score, u32::from(first.ply)),
                "{name}"
            );
            assert_eq!(
                scale.wdl(score, 900),
                scale.wdl(score, u32::from(last.ply)),
                "{name}"
            );
        }
        for pair in knots.windows(2) {
            let middle = u32::from(pair[0].ply + pair[1].ply) / 2;
            let even = (pair[0].even + pair[1].even) / 2;
            // Halfway between knots the 50 % point is the knots' average.
            let [win, ..] = scale.wdl(even, middle);
            assert!((499..=501).contains(&win), "{name}: {win} at ply {middle}");
        }
    }
}

/// Used for verifying that an evaluator without a fit prints exactly what it
/// printed before the calibration.
#[test]
fn the_raw_scale_keeps_the_earlier_output() {
    for score in [-3_000, -181, -1, 0, 1, 46, 600, 18_000] {
        assert_eq!(ScoreScale::Raw.centipawns(score), score);
        for ply in [0, 64, 300] {
            assert_eq!(ScoreScale::Raw.wdl(score, ply), score_wdl(score));
        }
    }
}

/// Used for verifying that the model's ply comes from the root's fullmove
/// number and side to move.
#[test]
fn game_ply_counts_from_the_fullmove_number() {
    assert_eq!(game_ply(&Position::start()), 0);
    let after_e4 =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
    assert_eq!(game_ply(&after_e4), 1);
    let move_33 = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 33").unwrap();
    assert_eq!(game_ply(&move_33), 64);
}

/// Used for verifying a formatted line end to end: a Classical score of one
/// fitted pawn at ply 64 prints `cp 100` and an even win chance, while a mate
/// keeps its certain triplet.
#[test]
fn a_fitted_line_prints_one_pawn_and_the_fitted_triplet() {
    let position = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 33").unwrap();
    let scale = ScoreScale::for_evaluator(EvaluatorKind::Classical);
    let mut info = SearchInfo {
        depth: 9,
        selective_depth: 12,
        score: 131,
        nodes: 1,
        elapsed: Duration::ZERO,
        hashfull_per_mille: 0,
        tb_hits: 0,
        principal_variation: Vec::new(),
        current_move: None,
    };
    let mut output = Vec::new();
    write_search_info(&mut output, &info, 1, &position, false, true, scale).unwrap();
    info.score = janus_engine::MATE_SCORE - 3;
    write_search_info(&mut output, &info, 1, &position, false, true, scale).unwrap();
    let text = String::from_utf8(output).unwrap();
    // Loss: 1 / (1 + exp((131 + 131) / 86)) = 0.0454.
    assert!(text.contains(" score cp 100 wdl 500 455 45 "), "{text}");
    assert!(text.contains(" score mate 2 wdl 1000 0 0 "), "{text}");
}
