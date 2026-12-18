//! Readable dependency-free classical chess evaluation.
//!
//! The release evaluator combines compact material/placement/pawn terms with a
//! measured `ChessRTK`-compatible attack-state slice. Terms remain separated so
//! later tuning can be measured and reviewed without hiding behavior in a
//! generated parameter blob.
//!
//! [`Classical`] is the stateless evaluator type. [`Classical::breakdown`]
//! exposes the individual white-relative terms so tests and tuning can inspect
//! each contribution independently.
//!
//! Attack maps supply safe mobility, threats and king pressure, while the
//! breakdown keeps those terms independently inspectable.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use crate::evaluator::{EvaluationCachePolicy, Evaluator, SearchEvaluator};
use crate::score::clamp_static_score;
use attack_maps::AttackMaps;
use geometry::bit_count;
#[cfg(test)]
use geometry::{
    diagonal_attacks, king_ring, orthogonal_attacks, pawn_attack_mask, ray_walk_diagonal_attacks,
    ray_walk_orthogonal_attacks,
};
use janus_core::{Color, Move, Piece, PieceKind, Position, Square};
pub use king::KingDangerFeatures;
use trace::{NoTrace, Trace};
#[cfg(test)]
use weights::DOUBLED_PAWN_PENALTY;
use weights::{slot, Release, Weights};

#[cfg(test)]
use king::{
    is_castled_king_square, king_danger_candidate_pressure, king_danger_features,
    king_danger_promoted_delta, nearest_occupied_file_distance, occupied_pawn_files,
    per_king_danger_pressure, plausible_shelter_pawn, safe_check_destinations, shelter_file_count,
    SHELTER_MASKS,
};
use king::{king_pawn_file_proximity_term, king_term, released_king_pressure};
use pawns::connected_pawn_term;
#[cfg(test)]
use pawns::{
    backward_pawn_term, initiative_candidate_delta, initiative_king_geometry,
    passed_pawn_blocker_mask, passed_pawn_candidate_delta, passed_pawn_fast_candidate_delta,
    passed_pawn_features, passed_pawn_set, pawn_file_counts,
    pawn_structure_and_passed_candidate_features, InitiativeFeatures, PassedPawnFeatures,
    PASSED_PAWN_BLOCKER_MASKS,
};
#[cfg(test)]
use piece_square::tapered_piece_square;
#[cfg(test)]
use pieces::{
    absolute_pin_term, bishop_pawn_term, minor_threat_scores, rich_threat_term, rook_threat_scores,
    side_threats, space_term,
};
use pieces::{activity_term, mobility_term, pair_bonus, rook_files};

/// Base centipawns indexed by piece kind, with kings excluded from material.
const MATERIAL: [i32; 6] = [
    weights::MATERIAL[0],
    weights::MATERIAL[1],
    weights::MATERIAL[2],
    weights::MATERIAL[3],
    weights::MATERIAL[4],
    0,
];
/// Used for capping the tapered-evaluation phase at the opening value
/// produced by the initial non-pawn material.
///
/// [`game_phase`] weighs minors at one, rooks at two, and queens at four, so
/// a full army sums to exactly this value. Middlegame/endgame interpolation
/// divides by it.
const MAX_PHASE: i32 = 24;
/// Used for awarding initiative to the side to move before perspective
/// conversion.
///
/// The bonus enters the white-relative sum as positive when White is to move
/// and negative when Black is to move, so it always favors the mover.
const TEMPO: i32 = 12;
/// Used for calibrating the score after all classical terms have been
/// combined.
///
/// [`finalize_classical_white_score`] multiplies the side-relative total by this
/// percentage before clamping it into the static-score range.
const SEARCH_SCORE_SCALE_PERCENT: i32 = 105;
/// Score retained with balanced pawns in pure opposite-coloured bishop endings.
const OPPOSITE_BISHOP_DRAW_FLOOR_PERCENT: i32 = 10;
/// Percentage points restored per pawn of advantage beyond the first.
const OPPOSITE_BISHOP_PAWN_ADVANTAGE_STEP_PERCENT: i32 = 40;
#[cfg(any(test, janus_research_tools))]
/// Used for the non-pawn material edge below which a pawnless side cannot win.
///
/// A rook's worth of extra material is the classical threshold: below it, a
/// side with no pawns has no winning method against sensible defence.
const PAWNLESS_WINNING_EDGE: i32 = 500;
#[cfg(any(test, janus_research_tools))]
/// Used for the residual score retained in a drawn pawnless ending.
///
/// The remainder is kept rather than zeroed so the search still prefers the
/// better side of a drawish position and does not become indifferent between
/// defending well and defending badly.
const PAWNLESS_DRAW_FLOOR_PERCENT: i32 = 20;
/// Used for selecting the squares of one bishop color, matching the parity
/// convention in [`bad_bishop_penalty`](pieces::bad_bishop_penalty).
///
/// A square with `(file + row)` even lies in this set. Janus's bitboards are
/// top-origin, so index zero is `a8` and this is the light-square set; its
/// complement is the dark one. Two lone bishops stand on opposite colors
/// exactly when one intersects this mask and the other does not, which is how
/// [`opposite_colored_bishop_scale_percent`] detects the opposite-bishop
/// configuration.
const LIGHT_SQUARE_MASK: u64 = 0xaa55_aa55_aa55_aa55;
/// Used for masking the a-file, so a shifted bitboard never wraps off that edge
/// and so the file is the shiftable base of every file mask.
const FILE_A: u64 = 0x0101_0101_0101_0101;
/// Used for masking the h-file, so a shifted bitboard never wraps off that
/// edge.
const FILE_H: u64 = 0x8080_8080_8080_8080;
/// Historical doubled-pawn weight used by the v10 trace.
const PAWN_STRUCTURE_CANDIDATE_DOUBLED_PENALTY: i32 = 3;
/// Full scale used by the released connected-pawn table.
const CONNECTED_PAWN_SCALE_PERCENT: i32 = 100;

/// Connected-pawn middlegame and endgame centipawns indexed by advance.
/// Unreachable pawn ranks have zero weight.
const CONNECTED_PAWN_BONUS: [(i32, i32); 9] = [
    (0, 0),
    (0, 0),
    (6, 3),
    (9, 6),
    (14, 11),
    (24, 20),
    (42, 38),
    (65, 62),
    (0, 0),
];

/// Used for the released connected-pawn bonus already tapered at every phase.
///
/// Phase-major, so the scan of one position reads a single nine-entry row that
/// sits in one cache line, and each connected pawn costs one load instead of
/// two multiplies, two divides and the rounding branch in [`tapered_score`].
///
/// Only valid at [`CONNECTED_PAWN_SCALE_PERCENT`]; [`connected_pawn_term`]
/// falls back to computing the taper whenever the caller passes a different
/// ramp, which the research paths do.
const CONNECTED_PAWN_TAPERED: [[i32; 9]; 25] = build_connected_pawn_tapered();

/// Used for building [`CONNECTED_PAWN_TAPERED`] at compile time.
///
/// Calls [`tapered_score`] rather than restating its rounding, so the table
/// cannot drift from the arithmetic it replaces: the two are the same code.
///
/// # Returns
///
/// The tapered bonus for every phase in `0..=MAX_PHASE` and every
/// color-relative rank in `0..9`.
const fn build_connected_pawn_tapered() -> [[i32; 9]; 25] {
    let mut table = [[0; 9]; 25];
    // The phase is carried alongside the slot rather than cast from it: a
    // `usize` to `i32` cast here would be lint noise for a value that is known
    // to be small, and two counters in lockstep say the same thing without one.
    let mut slot = 0;
    let mut phase = 0;
    while slot < table.len() {
        let mut rank = 0;
        while rank < 9 {
            let (middle, ending) = CONNECTED_PAWN_BONUS[rank];
            table[slot][rank] = tapered_score(
                middle * CONNECTED_PAWN_SCALE_PERCENT / 100,
                ending * CONNECTED_PAWN_SCALE_PERCENT / 100,
                phase,
            );
            rank += 1;
        }
        slot += 1;
        phase += 1;
    }
    table
}

/// Historical knight adjustment per own pawn above five.
#[cfg(test)]
const KNIGHT_PAWN_COUNT_ADJUSTMENT: i32 = 5;

/// Historical rook adjustment per own pawn above five.
#[cfg(test)]
const ROOK_PAWN_COUNT_ADJUSTMENT: i32 = -7;

/// Historical middlegame and endgame weights for the backward-pawn tests.
#[cfg(test)]
const BACKWARD_PAWN_PENALTY: (i32, i32) = (11, 7);

/// Used for the released nonlinear reward per squared passer advance.
const PASSED_PAWN_QUADRATIC: i32 = 5;
/// Used for STR-306's trace-calibrated passed-pawn research flavor.
///
/// This replaces only [`PASSED_PAWN_QUADRATIC`] in one compile-time evaluator
/// instantiation; recognition, rank, flat base, blocker truncation, and scan
/// order remain shared with the release path.
const PASSED_PAWN_CANDIDATE_QUADRATIC: i32 = 2;

/// Used for STR-297's middlegame knight mobility research flavor.
///
/// The table is the frozen affine trace calibration of
/// [`KNIGHT_MOBILITY_MG`](weights::KNIGHT_MOBILITY_MG); its length and destination-count indexing are
/// identical to the release table.
const MOBILITY_CANDIDATE_KNIGHT_MG: [i32; 9] = [-27, -19, -10, -8, -3, 0, -2, 0, 1];
/// Used for STR-297's endgame knight mobility research flavor.
///
/// This is the endgame counterpart of [`MOBILITY_CANDIDATE_KNIGHT_MG`].
const MOBILITY_CANDIDATE_KNIGHT_EG: [i32; 9] = [-34, -30, -23, -18, -12, -10, -4, -10, -10];
/// Used for STR-297's middlegame bishop mobility research flavor.
///
/// Counts beyond index thirteen retain the release scorer's last-entry clamp.
const MOBILITY_CANDIDATE_BISHOP_MG: [i32; 14] =
    [-16, -5, 0, 9, 8, 8, 13, 17, 20, 23, 26, 27, 29, 30];
/// Used for STR-297's endgame bishop mobility research flavor.
///
/// Its values are independently calibrated while preserving the release
/// table's domain and lookup contract.
const MOBILITY_CANDIDATE_BISHOP_EG: [i32; 14] =
    [-30, -24, -16, -11, -5, 2, 5, 7, 14, 15, 16, 16, 18, 18];
/// Used for STR-297's middlegame rook mobility research flavor.
///
/// The fifteen entries correspond exactly to safe destination counts zero
/// through fourteen.
const MOBILITY_CANDIDATE_ROOK_MG: [i32; 15] =
    [-28, -22, -17, -14, -12, -9, -6, -4, -1, -1, 3, 5, 7, 9, 8];
/// Used for STR-297's endgame rook mobility research flavor.
///
/// Counts beyond the table reuse its final entry through
/// [`score_mobility`](pieces::score_mobility).
const MOBILITY_CANDIDATE_ROOK_EG: [i32; 15] =
    [-26, -15, -10, -1, 5, 14, 16, 28, 29, 33, 33, 37, 41, 40, 33];
/// Used for STR-297's middlegame queen mobility research flavor.
///
/// The frozen affine model is materialized here so candidate evaluation adds
/// no arithmetic to the existing table lookup.
const MOBILITY_CANDIDATE_QUEEN_MG: [i32; 28] = [
    -26, -22, -20, -19, -17, -16, -13, -13, -8, -9, -4, -2, -3, -1, -1, -2, 1, 0, 1, 2, 2, 3, 4, 5,
    6, 6, 7, 8,
];
/// Used for STR-297's endgame queen mobility research flavor.
///
/// This table retains all twenty-eight release indices and the same final
/// entry clamp.
const MOBILITY_CANDIDATE_QUEEN_EG: [i32; 28] = [
    -43, -40, -37, -35, -31, -28, -25, -23, -20, -17, -15, -12, -7, -7, -5, -3, -1, 0, 2, 4, 4, 6,
    8, 8, 10, 12, 14, 16,
];

/// Used for weighting king-zone attackers with the Java-calibrated values,
/// indexed by [`PieceKind::index`].
///
/// Each non-king piece that reaches the enemy king zone contributes its
/// kind's weight to [`AttackMaps::king_attacker_weight`].
#[cfg(test)]
const KING_ATTACK_WEIGHT: [i32; 6] = [
    weights::KING_ATTACK_WEIGHT[0],
    weights::KING_ATTACK_WEIGHT[1],
    weights::KING_ATTACK_WEIGHT[2],
    weights::KING_ATTACK_WEIGHT[3],
    weights::KING_ATTACK_WEIGHT[4],
    0,
];
/// Used for assigning king-zone pressure per squared attacker count.
///
/// Raw king pressure multiplies the squared number of distinct king-zone
/// attackers by this factor.
const KING_ATTACKERS_SQUARED: i32 = 3;
/// Used for discounting attack pressure when the attacking army has no queen.
///
/// The same factor is applied to released pressure and research safe-check
/// features so offline fitting cannot accidentally bypass the production gate.
const KING_QUEENLESS_PRESSURE_PERCENT: i32 = 55;
/// Multiplier for base king pressure when a safe check exists.
const KING_DANGER_CURRENT_DELTA_PERCENT: i32 = 191;
/// Used for valuing queen-gated safe-check destinations by checking piece.
///
/// Entries are knight, bishop, rook, and queen in the order returned by
/// [`safe_check_destinations`](king::safe_check_destinations).
const KING_DANGER_SAFE_CHECK: [i32; 4] = [156, 89, 189, 9];
/// Used for penalizing each missing nearby king-shelter file.
const KING_DANGER_MISSING_SHELTER: i32 = 42;
/// Used for penalizing each rank a shelter pawn advances beyond first cover.
const KING_DANGER_ADVANCED_SHELTER: i32 = 16;
/// Used for the fitted concave correction to already nonlinear raw pressure.
const KING_DANGER_PRESSURE_SQUARED: i32 = -2;
/// Absolute centipawn limit on the complete king-pressure correction.
const KING_DANGER_TERM_LIMIT: i32 = 1_500;
/// Middlegame and endgame weights for the nearest-pawn-file balance.
const KING_PAWN_FILE_PROXIMITY: (i32, i32) = (7, 2);
/// Absolute centipawn limit on the white-relative king-to-pawn-file correction.
const KING_PAWN_FILE_PROXIMITY_TERM_LIMIT: i32 = 96;
#[cfg(any(test, janus_research_tools))]
/// Used for the STR-295 low-cost passer feature order shared by both phases.
///
/// Entries are blocked advance, unsafe advance, safe advance, defended
/// advance, and outside-file distance, matching the cheap subset of
/// [`PassedPawnFeatures`](pawns::PassedPawnFeatures).
const PASSED_REALIZATION_MG_X100: [i32; 5] = [-240, -973, -391, -34, 40];
#[cfg(any(test, janus_research_tools))]
/// Used for the endgame half of the STR-295 passer-state vector.
///
/// The entry order is identical to [`PASSED_REALIZATION_MG_X100`].
const PASSED_REALIZATION_EG_X100: [i32; 5] = [-308, -961, -255, -56, 69];
#[cfg(any(test, janus_research_tools))]
/// Used for converting STR-295's integer-hundredth coefficients to
/// centipawns.
const PASSED_REALIZATION_WEIGHT_SCALE: i64 = 100;
#[cfg(any(test, janus_research_tools))]
/// Used for bounding the complete phase-tapered STR-295 passer-state delta.
const PASSED_REALIZATION_TERM_LIMIT: i32 = 1_000;
#[cfg(any(test, janus_research_tools))]
/// Used for the STR-296 endgame-initiative feature order.
///
/// Entries are intercept, total pawn count, king outflanking, king
/// infiltration, pawns on both board flanks, and pure pawn ending. The
/// integer-hundredth values were frozen from the five-fold SF11 Initiative
/// trace fit; its middlegame vector is exactly zero.
const INITIATIVE_EG_X100: [i32; 6] = [-2_392, 224, 255, 540, 1_155, 1_699];
#[cfg(any(test, janus_research_tools))]
/// Used for converting STR-296's integer-hundredth coefficients to
/// centipawns.
const INITIATIVE_WEIGHT_SCALE: i64 = 100;
#[cfg(any(test, janus_research_tools))]
/// Used for bounding the complete phase-tapered STR-296 initiative delta.
///
/// Legal values of the frozen six-feature vector remain below half this
/// limit; the extra range is an overflow and future-drift guard.
const INITIATIVE_TERM_LIMIT: i32 = 128;
#[cfg(any(test, janus_research_tools))]
/// Used for detecting whether any pawn remains on files a through d.
const QUEENSIDE_FLANK_MASK: u64 = 0x0f0f_0f0f_0f0f_0f0f;
#[cfg(any(test, janus_research_tools))]
/// Used for detecting whether any pawn remains on files e through h.
const KINGSIDE_FLANK_MASK: u64 = 0xf0f0_f0f0_f0f0_f0f0;
/// Used for STR-298's hanging-piece research weight.
///
/// The pair is the released value rescaled by the frozen hanging/restricted
/// family coefficients and rounded once before compilation.
const THREAT_CANDIDATE_HANGING: (i32, i32) = (20, 15);
/// Used for STR-298's restricted-square middlegame research weight.
///
/// Restricted squares have no endgame slot in the released evaluator, so the
/// candidate preserves that structural zero.
const THREAT_CANDIDATE_RESTRICTED_MG: i32 = 4;
/// Used for STR-298's safe-pawn-attack research weight.
///
/// The pair materializes the independently fitted pawn-family phase scales.
const THREAT_CANDIDATE_SAFE_PAWN: (i32, i32) = (64, 42);
/// Used for STR-298's safe pawn-push research weight.
///
/// This shares the pawn-family scale with [`THREAT_CANDIDATE_SAFE_PAWN`].
const THREAT_CANDIDATE_PAWN_PUSH: (i32, i32) = (19, 11);
/// Used for STR-298's knight-on-queen research weight.
///
/// The pair materializes the fitted queen-pressure family scale.
const THREAT_CANDIDATE_QUEEN_KNIGHT: (i32, i32) = (6, 3);
/// Used for STR-298's slider-on-queen research weight.
///
/// This shares the queen-pressure scale with
/// [`THREAT_CANDIDATE_QUEEN_KNIGHT`].
const THREAT_CANDIDATE_QUEEN_SLIDER: (i32, i32) = (14, 2);

/// Individual white-relative terms of the classical evaluation.
///
/// Each field is a centipawn contribution from White's perspective; a
/// positive value favors White. [`ClassicalBreakdown::white_score`] sums the
/// terms, and tests compare individual fields to keep every term
/// independently reviewable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ClassicalBreakdown {
    /// Used for holding the material balance.
    pub material: i32,
    /// Used for holding the tapered piece-placement term.
    pub piece_square: i32,
    /// Used for holding the doubled, isolated, and passed-pawn terms.
    pub pawns: i32,
    /// Used for holding the bishop-pair term.
    pub bishops: i32,
    /// Used for holding the open- and semi-open-file rook terms.
    pub rooks: i32,
    /// Used for holding the king placement and shelter term.
    pub kings: i32,
    /// Used for holding the safe piece mobility available to both armies.
    pub mobility: i32,
    /// Used for holding outposts, minor-piece quality, and heavy-piece
    /// activity.
    ///
    /// Zero when the compact attack state is selected.
    pub activity: i32,
    /// Used for holding attacked, weak, hanging, and pawn-threatened
    /// material.
    pub threats: i32,
    /// Used for holding weighted pressure against king rings and flanks.
    ///
    /// Zero when the compact attack state is selected.
    pub king_pressure: i32,
    /// Used for holding the side-to-move initiative.
    pub tempo: i32,
}

impl ClassicalBreakdown {
    /// Used for combining every term into the score from White's
    /// perspective.
    ///
    /// # Returns
    ///
    /// Sum of all breakdown terms in centipawns; positive favors White.
    #[must_use]
    pub const fn white_score(self) -> i32 {
        self.material
            + self.piece_square
            + self.pawns
            + self.bishops
            + self.rooks
            + self.kings
            + self.mobility
            + self.activity
            + self.threats
            + self.king_pressure
            + self.tempo
    }
}

/// Stateless tapered classical evaluator.
///
/// Combines material, placement, pawn-structure, bishop-pair, rook-file,
/// king-shelter, mobility, attack-state, and tempo terms; the placement,
/// king-shelter, mobility, and attack-state terms are tapered between
/// middlegame and endgame weights by the remaining non-pawn material.
/// Implements both [`Evaluator`] and [`SearchEvaluator`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Classical;

/// Used for pricing a piece on the scale the released evaluator's own
/// scores carry.
///
/// Derive the table from `MATERIAL` through the same
/// `SEARCH_SCORE_SCALE_PERCENT` applied to static evaluation, so a
/// material retune cannot leave exchange values on a stale scale.
///
/// Round half up to preserve the exact table.
///
/// # Arguments
///
/// * `kind` - piece kind to price
///
/// # Returns
///
/// The piece's value in calibrated evaluator centipawns; the king keeps a
/// large sentinel because no evaluation prices it.
pub(crate) const fn classical_material_value(kind: PieceKind) -> i32 {
    if matches!(kind, PieceKind::King) {
        return 20_000;
    }
    (MATERIAL[kind.index()] * SEARCH_SCORE_SCALE_PERCENT + 50) / 100
}

impl Classical {
    /// Exact white-relative terms, including the released pawn and king capacity additions.
    #[must_use]
    pub fn breakdown(position: &Position) -> ClassicalBreakdown {
        evaluate_terms(position, game_phase(position), &Release, &mut NoTrace)
    }

    /// Used for evaluating from the side-to-move perspective.
    ///
    /// Applies the shared exact-score scaling, perspective conversion, and
    /// static clamp to the complete white-relative breakdown.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Calibrated centipawn score, positive when the mover stands better.
    #[must_use]
    pub fn evaluate_position(position: &Position) -> i32 {
        let white_score = Self::breakdown(position).white_score();
        finalize_classical_white_score(position, white_score)
    }
}

/// Collect material, placement, file counts and cheap terms before attack-dependent work.
fn breakdown_prefix<W: Weights, T: Trace>(
    position: &Position,
    phase: i32,
    weights: &W,
    trace: &mut T,
) -> (ClassicalBreakdown, [[u8; 8]; 2]) {
    let mut result = ClassicalBreakdown::default();
    let mut file_pawns = [[0_u8; 8]; 2];
    let mut bishops = [0_u8; 2];

    for color in [Color::White, Color::Black] {
        let sign = color_sign(color);
        for kind in [
            PieceKind::Pawn,
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::Queen,
            PieceKind::King,
        ] {
            let piece = Piece::new(color, kind);
            let pieces = position.piece_bitboard(piece);
            let value = if W::RELEASE {
                MATERIAL[kind.index()]
            } else if kind == PieceKind::King {
                0
            } else {
                weights.material()[kind.index()]
            };
            let count = i32::from(Square::count_in(pieces));
            result.material += sign * value * count;
            if T::ENABLED && kind != PieceKind::King {
                trace.flat(slot::MATERIAL + kind.index(), f64::from(sign * count));
            }
            if kind == PieceKind::Bishop {
                bishops[color.index()] = Square::count_in(pieces);
            }
            for square in Square::in_bitboard(pieces) {
                result.piece_square +=
                    sign * piece_square::score_placement(piece, square, phase, weights, trace);
                if kind == PieceKind::Pawn {
                    file_pawns[color.index()][usize::from(square.file())] += 1;
                }
            }
        }
    }

    result.bishops = pair_bonus(weights, trace, bishops);
    result.rooks = rook_files(position, file_pawns, weights, trace);
    result.kings = king_term(position, phase, weights, trace);
    result.tempo = if position.side_to_move() == Color::White {
        TEMPO
    } else {
        -TEMPO
    };
    (result, file_pawns)
}

/// Score the same terms for release, runtime weights, and coefficient extraction.
///
/// The promoted king correction remains tied to the released weights.
fn evaluate_terms<W: Weights, T: Trace>(
    position: &Position,
    phase: i32,
    weights: &W,
    trace: &mut T,
) -> ClassicalBreakdown {
    let (mut result, file_pawns) = breakdown_prefix(position, phase, weights, trace);
    let attacks = AttackMaps::build_with::<false, _, _>(position, true, weights, trace);
    result.pawns = pawns::score_pawns::<false, false, _, _>(
        position,
        file_pawns,
        weights,
        trace,
        |_, _, _, _, _| {},
    );
    result.mobility = mobility_term(&attacks, phase);

    result.activity = activity_term(&attacks, phase);
    result.threats = pieces::rich_threats::<false, _, _>(position, &attacks, phase, weights, trace);
    if W::RELEASE {
        let (pressure, base) = released_king_pressure(position, &attacks, phase, trace);
        result.king_pressure = pressure;
        if T::ENABLED {
            let delta = f64::from(pressure.saturating_sub(base));
            trace.constant(delta, delta);
        }
    } else {
        let released_attacks = AttackMaps::build(position);
        let (pressure, base) =
            released_king_pressure(position, &released_attacks, phase, &mut NoTrace);
        let released_delta = pressure.saturating_sub(base);
        let tuned_pressure = king::base_king_pressure(position, &attacks, phase, weights);
        result.king_pressure = tuned_pressure.saturating_add(released_delta);
    }
    let (connected_pawns, king_pawn_file) = promoted_capacity_delta(position, phase);
    result.pawns = result.pawns.saturating_add(connected_pawns);
    result.kings = result.kings.saturating_add(king_pawn_file);
    if T::ENABLED {
        let capacity = f64::from(connected_pawns) + f64::from(king_pawn_file);
        trace.constant(capacity, capacity);
        let tempo = f64::from(result.tempo);
        trace.constant(tempo, tempo);
    }
    result
}

/// Used for converting and calibrating a white-relative HCE score for the
/// side to move.
///
/// Negates the score when Black is to move, scales by
/// [`SEARCH_SCORE_SCALE_PERCENT`], and clamps the result into the static
/// score range.
///
/// # Arguments
///
/// * `position` - position supplying the side to move
/// * `white_score` - white-relative centipawn total
///
/// # Returns
///
/// Clamped, calibrated score relative to the side to move.
fn finalize_classical_white_score(position: &Position, white_score: i32) -> i32 {
    let scaled = white_score * opposite_colored_bishop_scale_percent(position) / 100;
    let relative = if position.side_to_move() == Color::White {
        scaled
    } else {
        -scaled
    };
    clamp_static_score(relative * SEARCH_SCORE_SCALE_PERCENT / 100)
}

#[cfg(any(test, janus_research_tools))]
/// Used for scaling down a material edge the stronger side has no pawns to
/// convert.
///
/// This is the most elementary drawing rule in chess and Janus's released
/// evaluator does not express it: with no pawns of its own, a side needs
/// roughly a rook's worth of extra material to force a win, so bishop-versus-
/// knight or rook-versus-rook-and-minor endings are drawn however favourable
/// the running total looks. The released scaling handles only opposite-coloured
/// bishops, so every other pawnless ending is scored at full value and the
/// search happily trades into it.
///
/// The rule is applied to the side the score currently favours, because only
/// that side is trying to win.
///
/// # Arguments
///
/// * `position` - position to classify
/// * `white_score` - white-relative running total in centipawns
///
/// # Returns
///
/// Percentage in `0..=100` applied to the white-relative total.
fn pawnless_scale_percent(position: &Position, white_score: i32) -> i32 {
    if white_score == 0 {
        return 100;
    }
    let stronger = if white_score > 0 {
        Color::White
    } else {
        Color::Black
    };
    if position.piece_bitboard(Piece::new(stronger, PieceKind::Pawn)) != 0 {
        return 100;
    }
    let non_pawn_material = |color: Color| -> i32 {
        [
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::Queen,
        ]
        .into_iter()
        .map(|kind| {
            let count = i32::from(Square::count_in(
                position.piece_bitboard(Piece::new(color, kind)),
            ));
            count * MATERIAL[kind.index()]
        })
        .sum()
    };
    let edge = non_pawn_material(stronger) - non_pawn_material(stronger.opposite());
    if edge >= PAWNLESS_WINNING_EDGE {
        return 100;
    }
    PAWNLESS_DRAW_FLOOR_PERCENT
}

/// Used for scaling an opposite-colored bishops endgame toward a draw
/// (HCE-172).
///
/// Returns the percentage by which [`finalize_classical_white_score`] multiplies the
/// white-relative total. The scale drops below `100` only in a pure
/// bishops-and-pawns endgame — no knights, rooks, or queens on the board —
/// where each side has exactly one bishop and the two bishops stand on
/// opposite square colors. Such endings are famously drawish: the defender's
/// bishop guards a fixed color the attacker's bishop can never contest, so a
/// single extra pawn or a placement edge rarely converts.
///
/// The factor starts at [`OPPOSITE_BISHOP_DRAW_FLOOR_PERCENT`] when the pawn
/// count is level (or within one pawn) and climbs by
/// [`OPPOSITE_BISHOP_PAWN_ADVANTAGE_STEP_PERCENT`] for every pawn of advantage
/// beyond the first, reaching a full unscaled `100` once the pawn edge is
/// large enough to win despite the wrong-colored bishop. Because it multiplies
/// the whole score, it is a non-linear scaling that sits outside the linear
/// Texel basis; because it depends only on symmetric material predicates and
/// truncating integer division negates cleanly, army-swap symmetry is
/// preserved.
///
/// # Arguments
///
/// * `position` - position whose material configuration is inspected
///
/// # Returns
///
/// A percentage in `[OPPOSITE_BISHOP_DRAW_FLOOR_PERCENT, 100]`; exactly `100`
/// whenever the opposite-bishop endgame predicate does not hold.
fn opposite_colored_bishop_scale_percent(position: &Position) -> i32 {
    for color in [Color::White, Color::Black] {
        if position.piece_bitboard(Piece::new(color, PieceKind::Knight)) != 0
            || position.piece_bitboard(Piece::new(color, PieceKind::Rook)) != 0
            || position.piece_bitboard(Piece::new(color, PieceKind::Queen)) != 0
        {
            return 100;
        }
    }

    let white_bishops = position.piece_bitboard(Piece::new(Color::White, PieceKind::Bishop));
    let black_bishops = position.piece_bitboard(Piece::new(Color::Black, PieceKind::Bishop));
    if white_bishops.count_ones() != 1 || black_bishops.count_ones() != 1 {
        return 100;
    }
    if (white_bishops & LIGHT_SQUARE_MASK != 0) == (black_bishops & LIGHT_SQUARE_MASK != 0) {
        return 100;
    }

    let white_pawns = bit_count(position.piece_bitboard(Piece::new(Color::White, PieceKind::Pawn)));
    let black_pawns = bit_count(position.piece_bitboard(Piece::new(Color::Black, PieceKind::Pawn)));
    let pawn_advantage = (white_pawns - black_pawns).abs();
    let restored = OPPOSITE_BISHOP_PAWN_ADVANTAGE_STEP_PERCENT * (pawn_advantage - 1).max(0);
    (OPPOSITE_BISHOP_DRAW_FLOOR_PERCENT + restored).min(100)
}

impl SearchEvaluator for Classical {
    /// The released score is a property of the repetition-key position.
    fn evaluation_cache_policy(&self) -> EvaluationCachePolicy {
        EvaluationCachePolicy::PersistentPosition
    }

    /// Used for evaluating the released classical HCE inside the search.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Calibrated side-to-move score from
    /// [`Classical::evaluate_position`].
    fn evaluate(&mut self, position: &Position) -> i32 {
        Self::evaluate_position(position)
    }

    /// Used for supplying the evaluator-owned quiet move ordering prior.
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

impl Evaluator for Classical {
    /// Used for evaluating the released classical HCE as a plain evaluator.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Calibrated side-to-move score from
    /// [`Classical::evaluate_position`].
    fn evaluate(&mut self, position: &Position) -> i32 {
        Self::evaluate_position(position)
    }
}

/// Used for signing a color's contribution in white-relative sums.
///
/// # Arguments
///
/// * `color` - color whose sign is requested
///
/// # Returns
///
/// `1` for White and `-1` for Black.
const fn color_sign(color: Color) -> i32 {
    match color {
        Color::White => 1,
        Color::Black => -1,
    }
}

/// Used for computing the tapered-evaluation phase from remaining non-pawn
/// material.
///
/// Minors count one, rooks two, and queens four for both colors; the sum is
/// capped at [`MAX_PHASE`], so early promotions cannot push the phase past
/// the opening value.
///
/// # Arguments
///
/// * `position` - position whose material is counted
///
/// # Returns
///
/// Phase in `0..=MAX_PHASE`, where `MAX_PHASE` is a full opening army.
fn game_phase(position: &Position) -> i32 {
    let mut phase = 0;
    for color in [Color::White, Color::Black] {
        phase += bit_count(position.piece_bitboard(Piece::new(color, PieceKind::Knight)));
        phase += bit_count(position.piece_bitboard(Piece::new(color, PieceKind::Bishop)));
        phase += 2 * bit_count(position.piece_bitboard(Piece::new(color, PieceKind::Rook)));
        phase += 4 * bit_count(position.piece_bitboard(Piece::new(color, PieceKind::Queen)));
    }
    phase.min(MAX_PHASE)
}

/// Used for computing one pawn's attacks as the INDEPENDENT oracle.
///
/// Deliberately written with explicit file and index arithmetic rather than
/// the shift-and-mask form the bulk scan uses. An oracle that shared the
/// bulk implementation's shifts would agree with it by construction and prove
/// nothing.
///
/// # Arguments
///
/// * `square` - square the pawn stands on
/// * `color` - colour of the pawn
///
/// # Returns
///
/// Bitboard of the squares that pawn attacks.
#[cfg(test)]
fn pawn_attack_reference(square: Square, color: Color) -> u64 {
    let file = i32::from(square.file());
    let index = i32::from(square.index());
    let row_delta = if color == Color::White { -1 } else { 1 };
    let mut mask = 0;
    for file_delta in [-1_i32, 1] {
        let target_file = file + file_delta;
        let target = index + row_delta * 8 + file_delta;
        if (0..8).contains(&target_file) && (0..64).contains(&target) {
            mask |= 1_u64 << target;
        }
    }
    mask
}

/// Used for producing a Java-calibrated ordering hint for non-tactical legal
/// moves.
///
/// The result affects ordering only, never the evaluation. Captures and
/// promotions return zero so their tactical ordering remains authoritative.
/// Castling ranks highest; minors gain from centralization and leaving the
/// back rank, rooks from centralization, and pawns from color-relative
/// advance. Queen and king quiets carry no prior.
///
/// # Arguments
///
/// * `position` - position the move is played in
/// * `mv` - move to rank
///
/// # Returns
///
/// Non-negative prior for castling and pawn advances, signed centralization
/// deltas for minors and rooks, and zero for tactical moves.
fn classical_quiet_move_prior(position: &Position, mv: Move) -> i32 {
    if mv.promotion().is_some() {
        return 0;
    }
    let Some(moving) = position.piece_at(mv.from()) else {
        return 0;
    };
    if position.is_castling_move(mv) {
        return 30_000;
    }
    if position.is_capture(mv) {
        return 0;
    }

    match moving.kind {
        PieceKind::Knight | PieceKind::Bishop => {
            let mut bonus = (move_prior_center(mv.to()) - move_prior_center(mv.from())) * 256;
            if is_back_rank(mv.from(), moving.color) && !is_edge_file(mv.to()) {
                bonus += 8_000;
            }
            bonus
        }
        PieceKind::Rook => (move_prior_center(mv.to()) - move_prior_center(mv.from())) * 96,
        PieceKind::Pawn => {
            let rank = i32::from(mv.to().rank()) - 1;
            let relative_rank = if moving.color == Color::White {
                rank
            } else {
                7 - rank
            };
            let mut bonus = (relative_rank - 2).max(0) * 1_200;
            if relative_rank >= 5 {
                bonus += 3_000;
            }
            bonus
        }
        PieceKind::Queen | PieceKind::King => 0,
    }
}

/// Used for computing a signed centralization coordinate consumed only by
/// quiet-move ordering.
///
/// # Arguments
///
/// * `square` - square to rate
///
/// # Returns
///
/// Centralization value, largest for the four central squares.
fn move_prior_center(square: Square) -> i32 {
    let file = i32::from(square.file());
    let rank = i32::from(square.rank()) - 1;
    14 - 2 * ((2 * file - 7).abs() + (2 * rank - 7).abs())
}

/// Used for testing whether `square` lies on `color`'s home rank.
///
/// # Arguments
///
/// * `square` - square to test
/// * `color` - color whose home rank applies
///
/// # Returns
///
/// `true` on rank 1 for White or rank 8 for Black.
fn is_back_rank(square: Square, color: Color) -> bool {
    match color {
        Color::White => square.rank() == 1,
        Color::Black => square.rank() == 8,
    }
}

/// Used for testing whether `square` lies on the a- or h-file.
///
/// # Arguments
///
/// * `square` - square to test
///
/// # Returns
///
/// `true` for the two outermost files.
fn is_edge_file(square: Square) -> bool {
    matches!(square.file(), 0 | 7)
}

/// Used for converting a bounded signed 64-bit feature sum to saturated i32.
///
/// # Arguments
///
/// * `value` - intermediate value whose sign must be preserved
///
/// # Returns
///
/// Exact value when representable, otherwise the nearest i32 endpoint.
fn saturating_feature_i32(value: i64) -> i32 {
    i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX })
}

/// Used for rounded symmetric division of a signed feature numerator.
///
/// # Arguments
///
/// * `numerator` - signed numerator
/// * `denominator` - strictly positive scale divisor
///
/// # Returns
///
/// Nearest integer with half ties away from zero, saturated to i32.
fn rounded_feature_division(numerator: i64, denominator: i64) -> i32 {
    debug_assert!(denominator > 0);
    let half = denominator / 2;
    let rounded = if numerator >= 0 {
        numerator.saturating_add(half) / denominator
    } else {
        numerator.saturating_sub(half) / denominator
    };
    saturating_feature_i32(rounded)
}

/// Used for the frozen STR-319 and STR-304 additions consumed by the
/// runtime scorer and the sparse linear model.
///
/// Both confirmed terms are built from named constants rather than tunable
/// parameters, so neither belongs in the linear basis. They enter the runtime scorer and
/// the sparse model as frozen `(pawn, king)` centipawn constants exactly as
/// STR-280's non-linear correction does.
///
/// # Arguments
///
/// * `position` - position to evaluate
/// * `phase` - already computed release material phase in `0..=MAX_PHASE`
///
/// # Panics
///
/// Panics only on internal bit-index conversions that cannot fail for a valid
/// position.
///
/// # Returns
///
/// White-relative `(connected-pawn, king-pawn-file)` contributions in
/// centipawns.
fn promoted_capacity_delta(position: &Position, phase: i32) -> (i32, i32) {
    (
        connected_pawn_term(position, phase, CONNECTED_PAWN_SCALE_PERCENT),
        king_pawn_file_proximity_term(position, phase),
    )
}

/// Used for symmetrically tapering a middlegame/endgame pair at the material
/// phase.
///
/// Rounds to the nearest unit with ties away from zero, so negating the
/// inputs exactly negates the result.
///
/// # Arguments
///
/// * `middle` - middlegame component
/// * `ending` - endgame component
/// * `phase` - tapering phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// Phase-weighted blend of the two components.
const fn tapered_score(middle: i32, ending: i32, phase: i32) -> i32 {
    let weighted = middle * phase + ending * (MAX_PHASE - phase);
    if weighted >= 0 {
        (weighted + MAX_PHASE / 2) / MAX_PHASE
    } else {
        (weighted - MAX_PHASE / 2) / MAX_PHASE
    }
}

#[cfg(test)]
/// Used for scaling the pin penalty by what the pinned piece loses.
///
/// Indexed by [`PieceKind::index`]. A pinned knight is the worst case: it moves
/// only by leaving its ray, so an absolute pin freezes it completely. A rook or
/// queen pinned along its own line of travel keeps most of its moves, and a
/// pawn keeps its pushes when pinned vertically. Kings are never pinned.
const ABSOLUTE_PIN_SCALE: [i32; 6] = [40, 100, 90, 55, 35, 0];

#[cfg(test)]
/// Disabled control for the pawn-count scaling retained for AUD-78.
const PAWNLESS_SCALE_PERCENT: i32 = 100;

#[cfg(test)]
/// Used for scaling a winning score by how many pawns the stronger side keeps.
///
/// An extra piece with no pawns is very often a draw; the same piece alongside
/// three pawns is a trivial win. Janus scales only the pure opposite-coloured
/// bishop case and is otherwise blind to this, so it values a pawnless material
/// edge exactly as highly as a pawn-rich one.
///
/// The scale ramps linearly from `retained_percent` at zero pawns to full at
/// four, and only ever *reduces* a score, never inflates one.
///
/// # Arguments
///
/// * `position` - position supplying pawn counts
/// * `score` - White-relative score before scaling
/// * `retained_percent` - percent kept when the stronger side is pawnless;
///   `100` disables the scale exactly
///
/// # Returns
///
/// The scaled White-relative score.
fn pawn_count_scaled_score(position: &Position, score: i32, retained_percent: i32) -> i32 {
    if retained_percent >= 100 || score == 0 {
        return score;
    }
    // The side the score favours is the one whose winning chances the pawn
    // count governs.
    let stronger = if score > 0 {
        Color::White
    } else {
        Color::Black
    };
    let pawns = bit_count(position.piece_bitboard(Piece::new(stronger, PieceKind::Pawn)));
    if pawns >= 4 {
        return score;
    }
    let retained = retained_percent + (100 - retained_percent) * pawns / 4;
    score * retained / 100
}

#[cfg(test)]
/// Used for the halfmove-clock value at which damping reaches full strength.
///
/// The fifty-move rule fires at `100` halfmoves. Damping ramps from zero at
/// `HALFMOVE_DAMPING_START` to full at that limit.
const HALFMOVE_DAMPING_START: i32 = 20;

#[cfg(test)]
/// Used for damping the score as the fifty-move counter winds toward a draw.
///
/// The scale reduces either side's advantage as the number of plies remaining
/// before a fifty-move draw shrinks.
///
/// # Arguments
///
/// * `score` - White-relative score before damping
/// * `halfmove_clock` - halfmoves since the last capture or pawn move
/// * `retained_percent` - percent of the score kept at a full clock; `100`
///   disables the damper exactly
///
/// # Returns
///
/// The damped White-relative score.
fn shuffle_damped_score(score: i32, halfmove_clock: i32, retained_percent: i32) -> i32 {
    if retained_percent >= 100 || halfmove_clock <= HALFMOVE_DAMPING_START {
        return score;
    }
    let span = 100 - HALFMOVE_DAMPING_START;
    let progress = (halfmove_clock - HALFMOVE_DAMPING_START).min(span);
    // Linear ramp from 100% retained at the start to `retained_percent` at a
    // full clock, in integer space to retain the historical integer result.
    let retained = 100 - (100 - retained_percent) * progress / span;
    score * retained / 100
}

#[cfg(test)]
/// Historical pawn-count material term used by the existing contrast tests.
fn pawn_count_material_adjustment(position: &Position) -> i32 {
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let sign = color_sign(color);
        let pawns = i32::from(Square::count_in(
            position.piece_bitboard(Piece::new(color, PieceKind::Pawn)),
        ));
        let knights = i32::from(Square::count_in(
            position.piece_bitboard(Piece::new(color, PieceKind::Knight)),
        ));
        let rooks = i32::from(Square::count_in(
            position.piece_bitboard(Piece::new(color, PieceKind::Rook)),
        ));
        let excess = pawns - 5;
        score += sign
            * (knights * KNIGHT_PAWN_COUNT_ADJUSTMENT + rooks * ROOK_PAWN_COUNT_ADJUSTMENT)
            * excess;
    }
    score
}

/// Runtime Classical parameters and offline coefficient extraction.
///
/// This module exists for offline Texel-style tuning of the linear classical
/// terms. It exposes [`tuning::ClassicalParams`], an exact integer
/// re-evaluation path ([`tuning::params_breakdown`]) whose
/// [`Default`](tuning::ClassicalParams::default) reproduces the released
/// constants bit-for-bit, and a sparse linear-coefficient extractor
/// ([`tuning::linear_model`]) for gradient-based fitting. Nothing here is
/// used by the engine's release evaluation path.
#[doc(hidden)]
#[cfg(janus_research_tools)]
#[rustfmt::skip]
pub mod tuning;

mod trace;
mod weights;

mod attack_maps;

mod geometry;

mod king;

mod pawns;

mod piece_square;

mod pieces;

#[cfg(any(test, janus_research_tools))]
mod research;

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
