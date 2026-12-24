//! Pawn structure, passed-pawn, and endgame-initiative terms of the hand-crafted
//! evaluator.
//!
//! The released doubled, isolated, and passed-pawn traversal
//! ([`score_pawns`]), the connected and backward pawn terms, the
//! offline passed-pawn blocker-mask table and the `STR-293`,
//! `STR-295`, and `STR-296` feature extractors and candidate deltas that research
//! and tuning replay on top of that one traversal. The hidden feature structs
//! (`PassedPawnFeatures`, `PassedPawnCurveFeatures`, `InitiativeFeatures`)
//! live here with them. The weights and limits these functions read stay in
//! [`classical`](super), so the parameter table is still in one place.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::geometry::{
    bit_count, king_distance, passed_file_masks, pawn_attack_mask, square_offset,
};
use super::trace::Trace;
use super::weights::{slot, Weights};
use super::{
    color_sign, tapered_score, CONNECTED_PAWN_BONUS, CONNECTED_PAWN_SCALE_PERCENT,
    CONNECTED_PAWN_TAPERED, FILE_A, FILE_H, MAX_PHASE, PASSED_PAWN_CANDIDATE_QUADRATIC,
    PASSED_PAWN_QUADRATIC, PAWN_STRUCTURE_CANDIDATE_DOUBLED_PENALTY,
};
#[cfg(any(test, janus_research_tools))]
use super::{
    rounded_feature_division, AttackMaps, INITIATIVE_EG_X100, INITIATIVE_TERM_LIMIT,
    INITIATIVE_WEIGHT_SCALE, KINGSIDE_FLANK_MASK, PASSED_REALIZATION_EG_X100,
    PASSED_REALIZATION_MG_X100, PASSED_REALIZATION_TERM_LIMIT, PASSED_REALIZATION_WEIGHT_SCALE,
    QUEENSIDE_FLANK_MASK,
};
#[cfg(any(test, janus_research_tools))]
use super::{trace::NoTrace, weights::Release};
use janus_core::{Color, Piece, PieceKind, Position, Square};

#[cfg(test)]
/// Used for looking up forward own/adjacent-file masks indexed by color and
/// pawn square.
///
/// Built at compile time by [`build_passed_pawn_blocker_masks`]; the first
/// table holds White masks and the second holds Black masks, matching
/// [`Color::index`]. Intersecting a mask with the enemy pawn bitboard answers
/// passed-pawn status in a single operation.
pub(super) const PASSED_PAWN_BLOCKER_MASKS: [[u64; 64]; 2] = build_passed_pawn_blocker_masks();

#[cfg(any(test, janus_research_tools))]
/// Research-only named inputs to Janus's passed-pawn realization experiment.
///
/// Every score-bearing field is White-relative, so reflecting the armies and
/// board vertically negates the field. [`Self::current_bonus`] is the exact
/// released passed-pawn contribution, including immediate-blocker halving.
/// The remaining fields are zero below the color-relative fourth rank and use
/// a rank urgency of one through four, squared where a state is a per-passer
/// event. They describe geometry only and carry no fitted score constants.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PassedPawnFeatures {
    /// Used for carrying the exact released passed-pawn bonus.
    pub current_bonus: i32,
    /// Used for summing squared rank urgency over advanced passers.
    pub rank_pressure: i32,
    /// Used for advanced passers whose immediate front square is occupied.
    pub blocked_advance: i32,
    /// Used for advanced passers whose empty front square is enemy-attacked.
    pub unsafe_advance: i32,
    /// Used for advanced passers whose empty front square is not enemy-attacked.
    pub safe_advance: i32,
    /// Used for advanced passers whose empty front square is defended by their
    /// own army.
    pub defended_advance: i32,
    /// Used for advanced passers with an entirely empty and enemy-unattacked
    /// promotion file ahead.
    pub safe_path: i32,
    /// Used for rank-weighted distance from each passer's king to its front
    /// square.
    pub own_king_distance: i32,
    /// Used for rank-weighted distance from the opposing king to each passer's
    /// front square.
    pub enemy_king_distance: i32,
    /// Used for advanced passers whose first rearward file blocker is an own
    /// rook.
    pub rook_behind: i32,
    /// Used for squared rank urgency multiplied by distance from the central
    /// files.
    pub outside_file: i32,
    /// Used for advanced passers outside the opposing king's promotion-square
    /// catch distance when that army has no non-pawn piece.
    pub square_rule: i32,
    /// Used for reproducing the release material-phase taper in offline fits.
    pub phase: i32,
}

/// Research-only exact score grid for Janus's passed-pawn rank curve.
///
/// The grid reuses the released true-passer traversal and blocker decision.
/// Entry `q` in [`Self::quadratic_deltas`] is the White-relative score change
/// from replacing only `5 * advance^2` with `q * advance^2`, for
/// `q` in `0..=16`. The flat base and integer blocker halving stay exact.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg(test)]
pub(super) struct PassedPawnCurveFeatures {
    /// Used for carrying the exact released passed-pawn contribution.
    pub(super) current_bonus: i32,
    /// Used for reproducing the released material phase in offline audits.
    pub(super) phase: i32,
    /// Used for replaying every predeclared quadratic coefficient in `0..=16`.
    pub(super) quadratic_deltas: [i32; 17],
}

#[cfg(any(test, janus_research_tools))]
/// Research-only named inputs to Janus's endgame-initiative experiment.
///
/// Board-derived fields are color-invariant. [`Self::sign`] records the sign
/// of the white-relative STR-280 candidate score that the correction extends,
/// while [`Self::candidate_delta`] is white-relative and therefore negates
/// under an exact vertical color reflection. The delta is phase tapered,
/// bounded, and capped so it cannot reverse which side the input score favors.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InitiativeFeatures {
    /// Used for carrying the sign of the pre-initiative white score.
    pub sign: i32,
    /// Used for fitting the constant offset of the complexity model.
    pub intercept: i32,
    /// Used for counting all pawns of either color.
    pub total_pawns: i32,
    /// Used for the kings' file distance minus their rank distance.
    pub outflanking: i32,
    /// Used for recording whether either king crossed the central boundary
    /// into the opposing half of the board.
    pub infiltration: i32,
    /// Used for recording pawn presence on both the a--d and e--h flanks.
    pub both_flanks: i32,
    /// Used for recording positions with no knight, bishop, rook, or queen.
    pub pawn_endgame: i32,
    /// Used for reproducing the release material-phase taper in offline fits.
    pub phase: i32,
    /// Used for carrying the exact fitted, bounded, sign-preserving delta.
    pub candidate_delta: i32,
}

#[cfg(any(test, janus_research_tools))]
/// Minimal accumulator used only by STR-295's score-bearing hot path.
///
/// Keeping the rejected research geometry out of this structure prevents its
/// zero-initialization and register pressure from leaking into evaluation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct PassedPawnCandidateFeatures {
    /// Used for advanced passers whose immediate front square is occupied.
    pub(super) blocked_advance: i32,
    /// Used for advanced passers whose empty front square is enemy-attacked.
    pub(super) unsafe_advance: i32,
    /// Used for advanced passers whose empty front square is safe.
    pub(super) safe_advance: i32,
    /// Used for safe or unsafe empty fronts defended by the passer's army.
    pub(super) defended_advance: i32,
    /// Used for rank urgency weighted by distance from the central files.
    pub(super) outside_file: i32,
    /// Used for reproducing the release material-phase taper.
    pub(super) phase: i32,
}

#[cfg(any(test, janus_research_tools))]
/// Position-wide immutable inputs shared by advanced passed pawns.
///
/// Constructed lazily only when the shared passer traversal reaches relative
/// rank four. Keeping the hot geometry in bitboards avoids repeated board
/// lookups while preserving the exact STR-293 feature semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PassedPawnContext {
    /// Used for testing complete forward paths and rear blockers.
    occupancy: u64,
    /// Used for direct per-color attack-union membership tests.
    attacks: [u64; 2],
    /// Used for identifying whether the nearest rear blocker is an own rook.
    rooks: [u64; 2],
    /// Used for the two king-distance realization features.
    kings: [Square; 2],
    /// Used for admitting the pawn-race square-rule feature by color.
    has_non_pawn: [bool; 2],
    /// Used for the tempo adjustment in the square-rule catch distance.
    side_to_move: Color,
}

#[cfg(any(test, janus_research_tools))]
impl PassedPawnContext {
    /// Used for caching the position-wide part of passed-pawn geometry.
    ///
    /// # Arguments
    ///
    /// * `position` - position containing the admitted true passer
    /// * `attacks` - complete rich attack unions already built by evaluation
    ///
    /// # Returns
    ///
    /// Copyable context used by every advanced passer in the position.
    fn build(position: &Position, attacks: &AttackMaps) -> Self {
        let mut rooks = [0_u64; 2];
        let kings = [
            position.king_square(Color::White),
            position.king_square(Color::Black),
        ];
        let mut has_non_pawn = [false; 2];
        for color in [Color::White, Color::Black] {
            let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
            let king = position.piece_bitboard(Piece::new(color, PieceKind::King));
            rooks[color.index()] = position.piece_bitboard(Piece::new(color, PieceKind::Rook));
            has_non_pawn[color.index()] = position.color_occupancy(color) & !(pawns | king) != 0;
        }
        Self {
            occupancy: position.occupancy(),
            attacks: attacks.all,
            rooks,
            kings,
            has_non_pawn,
            side_to_move: position.side_to_move(),
        }
    }
}

/// Used for scoring doubled, isolated, and passed pawns from White's
/// perspective.
///
/// Doubled pawns cost 12 per extra pawn on a file and isolated pawns cost 12
/// per pawn. Passed pawns earn `6 + quadratic * advance^2` by color-relative
/// advance, halved when the square directly in front is occupied.
///
/// # Arguments
///
/// * `position` - position whose pawns are scored
/// * `pawn_files` - occupied pawn files indexed by [`Color::index`]
///
/// # Returns
///
/// White-relative pawn-structure score.
#[cfg(any(test, janus_research_tools))]
pub(super) fn pawn_structure<
    const CANDIDATE_DOUBLED_PAWNS: bool,
    const CANDIDATE_PASSED_CURVE: bool,
>(
    position: &Position,
    pawn_files: [u8; 2],
) -> i32 {
    score_pawns::<CANDIDATE_DOUBLED_PAWNS, CANDIDATE_PASSED_CURVE, _, _>(
        position,
        pawn_files,
        &Release,
        &mut NoTrace,
        |_color, _square, _relative_rank, _realized_bonus, _blocked| {},
    )
}

/// Used for scoring the released pawn structure while observing true passers.
///
/// Release supplies a no-op observer. The research extractors receive the
/// same recognition, rank, blocker and realized-bonus decisions.
///
/// # Arguments
///
/// * `position` - position whose pawns are scored
/// * `pawn_files` - occupied pawn files indexed by [`Color::index`]
/// * `observer` - receives color, square, human-relative rank, realized
///   released bonus, and immediate-blocker state for every true passer
///
/// # Returns
///
/// White-relative released pawn-structure score.
pub(super) fn score_pawns<
    const CANDIDATE_DOUBLED_PAWNS: bool,
    const CANDIDATE_PASSED_CURVE: bool,
    W: Weights,
    T: Trace,
>(
    position: &Position,
    pawn_files: [u8; 2],
    weights: &W,
    trace: &mut T,
    mut observer: impl FnMut(Color, Square, i32, i32, bool),
) -> i32 {
    let passed_quadratic = if CANDIDATE_PASSED_CURVE {
        PASSED_PAWN_CANDIDATE_QUADRATIC
    } else {
        PASSED_PAWN_QUADRATIC
    };
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let sign = color_sign(color);
        let doubled_penalty = if CANDIDATE_DOUBLED_PAWNS {
            PAWN_STRUCTURE_CANDIDATE_DOUBLED_PENALTY
        } else {
            *weights.doubled_pawn_penalty()
        };
        let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
        let (extra, isolated) = pawn_defects(pawns, pawn_files[color.index()]);
        trace.flat(slot::DOUBLED_PAWN_PENALTY, f64::from(-sign * extra));
        trace.flat(slot::ISOLATED_PAWN_PENALTY, f64::from(-sign * isolated));
        score -= sign * doubled_penalty * extra;
        score -= sign * *weights.isolated_pawn_penalty() * isolated;

        let passers = passed_pawns(position, color);
        for square in Square::in_bitboard(passers) {
            let relative_rank = if color == Color::White {
                square.rank()
            } else {
                9 - square.rank()
            };
            let advance = i32::from(relative_rank.saturating_sub(1));
            let bonus = *weights.passed_pawn_base() + passed_quadratic * advance * advance;
            let push_row = if color == Color::White { -1 } else { 1 };
            let front = square_offset(square, 0, push_row);
            let blocked = front.is_some_and(|front| position.piece_at(front).is_some());
            let realized_bonus = if blocked { bonus / 2 } else { bonus };
            observer(
                color,
                square,
                i32::from(relative_rank),
                realized_bonus,
                blocked,
            );
            let factor = f64::from(sign) * if blocked { 0.5 } else { 1.0 };
            trace.flat(slot::PASSED_PAWN_BASE, factor);
            let quadratic =
                factor * f64::from(passed_quadratic) * f64::from(advance) * f64::from(advance);
            trace.constant(quadratic, quadratic);
            score += sign * realized_bonus;
            score += sign
                * passed_pawn_realization(
                    position,
                    color,
                    square,
                    i32::from(relative_rank),
                    front,
                    weights,
                    trace,
                );
        }
    }
    score
}

/// Used for collecting one color's true passers as a bitboard.
///
/// Split out of the pawn-structure scan because *which* pawns are passers is
/// decided by pawn placement alone, while what each passer is worth is not —
/// the released bonus halves when the square in front is occupied, and any
/// piece can occupy it. That is the same line Stockfish 11 draws when it keeps
/// passer identification inside `Pawns::probe` and passer realization outside
/// it, and Ethereal when it stores a `passed` bitboard in its `PKEntry`.
///
/// # Arguments
///
/// * `position` - position whose pawns are examined
/// * `color` - color whose passers are collected
///
/// # Returns
///
/// A bitboard of `color`'s true passers, in ascending square order.
fn passed_pawns(position: &Position, color: Color) -> u64 {
    passed_pawn_set(
        position.piece_bitboard(Piece::new(color, PieceKind::Pawn)),
        position.piece_bitboard(Piece::new(color.opposite(), PieceKind::Pawn)),
        color,
    )
}

/// Used for selecting every passer of one color in a fixed handful of shifts.
///
/// The per-pawn form tested each pawn against
/// the offline pawn-blocker mask table, costing a bit scan, a table load and a test
/// per pawn. This widens the enemy pawns to their own and both adjacent files
/// and smears that backwards along `color`'s advance, building every guarded
/// square at once; the pawns outside the result are exactly the passers.
///
/// The first shift is load-bearing: it is what excludes the pawn's own rank,
/// matching the mask's contract that an enemy pawn abreast does not block.
///
/// Takes bitboards rather than a position so the equivalence can be tested
/// over arbitrary pawn placements, including ones no legal position reaches.
///
/// # Arguments
///
/// * `pawns` - pawns of the color whose passers are wanted
/// * `enemy_pawns` - opposing pawns that may block them
/// * `color` - color owning `pawns`, defining the forward direction
///
/// # Returns
///
/// A bitboard of `color`'s true passers.
pub(super) fn passed_pawn_set(pawns: u64, enemy_pawns: u64, color: Color) -> u64 {
    let widened = enemy_pawns | ((enemy_pawns & !FILE_H) << 1) | ((enemy_pawns & !FILE_A) >> 1);
    // Janus indexes from a8, so White advances toward lower indices and the
    // squares an enemy pawn guards lie at higher ones.
    let mut blocked = widened;
    match color {
        Color::White => {
            blocked <<= 8;
            blocked |= blocked << 8;
            blocked |= blocked << 16;
            blocked |= blocked << 32;
        }
        Color::Black => {
            blocked >>= 8;
            blocked |= blocked >> 8;
            blocked |= blocked >> 16;
            blocked |= blocked >> 32;
        }
    }
    pawns & !blocked
}

/// Used for scoring where an advanced passer stands, not merely how far it has
/// come.
///
/// `urgency` gates the term to the fourth relative rank and beyond, matching
/// `accumulate_passed_pawn_features` exactly so the released scorer and the
/// research feature extractor cannot disagree about which pawns qualify.
///
/// # Arguments
///
/// * `position` - position holding the passer
/// * `color` - color of the passer
/// * `square` - square the passer stands on
/// * `relative_rank` - rank counted from `color`'s own back rank
///
/// # Returns
///
/// Color-relative realization bonus; zero for passers short of the fourth
/// rank.
fn passed_pawn_realization<T: Trace>(
    position: &Position,
    color: Color,
    square: Square,
    relative_rank: i32,
    front: Option<Square>,
    weights: &impl Weights,
    trace: &mut T,
) -> i32 {
    let urgency = (relative_rank - 3).max(0);
    if urgency == 0 {
        return 0;
    }
    let Some(front) = front else {
        return 0;
    };
    let sign = color_sign(color);
    let mut score = 0;
    let own_king = position.king_square(color);
    let distance = king_distance(own_king, front);
    trace.flat(
        slot::PASSED_OWN_KING_DISTANCE,
        f64::from(sign * urgency * distance),
    );
    score += *weights.passed_own_king_distance() * urgency * distance;
    let enemy_king = position.king_square(color.opposite());
    let distance = king_distance(enemy_king, front);
    trace.flat(
        slot::PASSED_ENEMY_KING_DISTANCE,
        f64::from(sign * urgency * distance),
    );
    score += *weights.passed_enemy_king_distance() * urgency * distance;
    if T::ENABLED || *weights.passed_rook_behind() != 0 {
        let (_, rear_path) = passed_file_masks(square, color);
        let rear_blockers = position.occupancy() & rear_path;
        if rear_blockers != 0 {
            let nearest = if color == Color::White {
                rear_blockers.trailing_zeros()
            } else {
                u64::BITS - 1 - rear_blockers.leading_zeros()
            };
            let rooks = position.piece_bitboard(Piece::new(color, PieceKind::Rook));
            if rooks & (1_u64 << nearest) != 0 {
                trace.flat(
                    slot::PASSED_ROOK_BEHIND,
                    f64::from(sign * urgency * urgency),
                );
                score += *weights.passed_rook_behind() * urgency * urgency;
            }
        }
    }
    // An outside passer draws the defending king away from everything else,
    // so distance from the central files is worth a little on its own.
    let file_distance = (2 * i32::from(square.file()) - 7).abs();
    trace.flat(
        slot::PASSED_OUTSIDE_FILE,
        f64::from(sign * urgency * urgency * file_distance),
    );
    score += *weights.passed_outside_file() * urgency * urgency * file_distance;
    score
}

/// Used for collapsing a pawn bitboard into an eight-bit occupied-file mask.
///
/// # Arguments
///
/// * `pawns` - union of both colors' pawn bitboards
///
/// # Returns
///
/// Bit `f` set exactly when file `f` contains at least one pawn.
pub(super) fn occupied_pawn_files(pawns: u64) -> u8 {
    let mut files = pawns | (pawns >> 32);
    files |= files >> 16;
    files |= files >> 8;
    u8::try_from(files & 0xff).unwrap_or(u8::MAX)
}

/// One bit per file occupied by a pawn of each color.
pub(super) fn pawn_file_masks(position: &Position) -> [u8; 2] {
    [Color::White, Color::Black].map(|color| {
        occupied_pawn_files(position.piece_bitboard(Piece::new(color, PieceKind::Pawn)))
    })
}

/// Each occupied file accounts for one pawn before the doubled penalty.
/// Shift within one byte so the a- and h-files cannot wrap into a neighbour.
/// Repeating the byte across all ranks counts every pawn on an isolated file.
pub(super) fn pawn_defects(pawns: u64, files: u8) -> (i32, i32) {
    let extra = bit_count(pawns) - bit_count(u64::from(files));
    let neighbours = (files << 1) | (files >> 1);
    let isolated = bit_count(pawns & !u64::from_ne_bytes([neighbours; 8]));
    (extra, isolated)
}

#[cfg(any(test, janus_research_tools))]
/// Used for extracting STR-293 geometry from the released passer traversal.
///
/// # Arguments
///
/// * `position` - position whose true passers are inspected
/// * `attacks` - complete rich attack maps for both armies
/// * `phase` - release material phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// White-relative named realization features.
pub(super) fn passed_pawn_features(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
) -> PassedPawnFeatures {
    let pawn_files = pawn_file_masks(position);
    let (_, features) = pawn_structure_and_passed_features(position, pawn_files, attacks, phase);
    features
}

/// Used for replaying the predeclared passed-pawn quadratic grid.
///
/// The observer receives every true passer from the released scorer, so this
/// audit cannot drift in recognition, ordering, relative rank, or immediate
/// blocker ownership. Candidate arithmetic changes only the quadratic
/// coefficient and retains Rust's exact positive-integer division semantics.
///
/// # Arguments
///
/// * `position` - position whose true passers are inspected
/// * `phase` - released material phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// Exact released bonus and coefficient-grid deltas.
#[cfg(test)]
pub(super) fn passed_pawn_curve_features(
    position: &Position,
    phase: i32,
) -> PassedPawnCurveFeatures {
    let pawn_files = pawn_file_masks(position);
    let mut features = PassedPawnCurveFeatures {
        phase,
        ..PassedPawnCurveFeatures::default()
    };
    let _ = score_pawns::<false, false, _, _>(
        position,
        pawn_files,
        &Release,
        &mut NoTrace,
        |color, _square, relative_rank, released_bonus, blocked| {
            let sign = color_sign(color);
            features.current_bonus += sign * released_bonus;
            let advance = relative_rank.saturating_sub(1);
            for (quadratic, delta) in features.quadratic_deltas.iter_mut().enumerate() {
                let quadratic = i32::try_from(quadratic).unwrap_or(i32::MAX);
                let bonus = 6 + quadratic * advance * advance;
                let candidate_bonus = if blocked { bonus / 2 } else { bonus };
                *delta += sign * (candidate_bonus - released_bonus);
            }
        },
    );
    features
}

#[cfg(any(test, janus_research_tools))]
/// Used for scoring the released pawn structure and extracting passer geometry
/// in one true-passer scan.
///
/// This is the intended candidate integration boundary: the returned score is
/// exactly [`pawn_structure`], and the observer accumulates no independent
/// passed-pawn recognition state.
///
/// # Arguments
///
/// * `position` - position whose pawns are scored
/// * `pawn_files` - occupied pawn files for each color
/// * `attacks` - complete rich attack maps for both armies
/// * `phase` - release material phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// Exact released pawn score and the named research feature vector.
fn pawn_structure_and_passed_features(
    position: &Position,
    pawn_files: [u8; 2],
    attacks: &AttackMaps,
    phase: i32,
) -> (i32, PassedPawnFeatures) {
    let mut features = PassedPawnFeatures {
        phase,
        ..PassedPawnFeatures::default()
    };
    let mut context = None;
    let score = score_pawns::<false, false, _, _>(
        position,
        pawn_files,
        &Release,
        &mut NoTrace,
        |color, square, relative_rank, realized_bonus, blocked| {
            accumulate_passed_pawn_features(
                position,
                attacks,
                color,
                square,
                relative_rank,
                realized_bonus,
                blocked,
                &mut context,
                &mut features,
            );
        },
    );
    (score, features)
}

#[cfg(any(test, janus_research_tools))]
/// Used for scoring released pawns while collecting only STR-295's cheap
/// candidate columns.
///
/// Unlike the complete research extractor, this production-candidate path
/// performs no path, king, rook, or pawn-race work. True-passer recognition,
/// rank, and blocker state still come from [`score_pawns`].
///
/// # Arguments
///
/// * `position` - position whose pawns are scored
/// * `pawn_files` - occupied pawn files for each color
/// * `attacks` - already-built attack unions for front-square tests
/// * `phase` - release material phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// Exact released pawn score and the five score-bearing candidate features.
pub(super) fn pawn_structure_and_passed_candidate_features(
    position: &Position,
    pawn_files: [u8; 2],
    attacks: &AttackMaps,
    phase: i32,
) -> (i32, PassedPawnCandidateFeatures) {
    let mut features = PassedPawnCandidateFeatures {
        phase,
        ..PassedPawnCandidateFeatures::default()
    };
    let score = score_pawns::<false, false, _, _>(
        position,
        pawn_files,
        &Release,
        &mut NoTrace,
        |color, square, relative_rank, _realized_bonus, blocked| {
            accumulate_passed_pawn_candidate_features(
                attacks,
                color,
                square,
                relative_rank,
                blocked,
                &mut features,
            );
        },
    );
    (score, features)
}

#[cfg(any(test, janus_research_tools))]
/// Used for adding one passer's low-cost STR-295 state without constructing
/// the complete research geometry.
///
/// # Arguments
///
/// * `attacks` - already-built attack unions for both colors
/// * `color` - color owning the passer
/// * `square` - passer square
/// * `relative_rank` - human-relative rank in `1..=7`
/// * `blocked` - whether the immediate front square is occupied
/// * `features` - cheap candidate accumulator updated in place
fn accumulate_passed_pawn_candidate_features(
    attacks: &AttackMaps,
    color: Color,
    square: Square,
    relative_rank: i32,
    blocked: bool,
    features: &mut PassedPawnCandidateFeatures,
) {
    let urgency = (relative_rank - 3).max(0);
    if urgency == 0 {
        return;
    }
    let push_row = if color == Color::White { -1 } else { 1 };
    let Some(front) = square_offset(square, 0, push_row) else {
        return;
    };
    let sign = color_sign(color);
    let rank_weight = urgency * urgency;
    let enemy_attacks = attacks.all[color.opposite().index()] & front.bit() != 0;
    if blocked {
        features.blocked_advance += sign * rank_weight;
    } else if enemy_attacks {
        features.unsafe_advance += sign * rank_weight;
    } else {
        features.safe_advance += sign * rank_weight;
    }
    if !blocked && attacks.all[color.index()] & front.bit() != 0 {
        features.defended_advance += sign * rank_weight;
    }
    let file_from_center = (2 * i32::from(square.file()) - 7).abs();
    features.outside_file += sign * rank_weight * file_from_center;
}

/// Used for adding one true passer to the STR-293 feature vector.
///
/// Relative rank four starts with urgency one; lower ranks contribute only to
/// the exact released bonus. Advance-state columns are mutually exclusive,
/// while defense, path, rook, file, king, and pawn-race columns are independent
/// context for the later fold-stability test.
///
/// # Arguments
///
/// * `position` - position holding the passer and surrounding geometry
/// * `attacks` - complete rich attack maps for both armies
/// * `color` - color owning the passer
/// * `square` - passer square
/// * `relative_rank` - human-relative rank in `1..=7`
/// * `realized_bonus` - exact released bonus after blocker halving
/// * `blocked` - whether the immediate front square is occupied
/// * `context` - lazily initialized position-wide geometry
/// * `features` - accumulator updated in place
// The per-pawn scalars arrive from one closure call in the pawn walk; the rest are
// shared position geometry or the accumulator this function updates in place.
#[cfg(any(test, janus_research_tools))]
#[allow(clippy::too_many_arguments)]
fn accumulate_passed_pawn_features(
    position: &Position,
    attacks: &AttackMaps,
    color: Color,
    square: Square,
    relative_rank: i32,
    realized_bonus: i32,
    blocked: bool,
    context: &mut Option<PassedPawnContext>,
    features: &mut PassedPawnFeatures,
) {
    let sign = color_sign(color);
    features.current_bonus += sign * realized_bonus;

    let urgency = (relative_rank - 3).max(0);
    if urgency == 0 {
        return;
    }
    let rank_weight = urgency * urgency;
    features.rank_pressure += sign * rank_weight;

    let enemy = color.opposite();
    let push_row = if color == Color::White { -1 } else { 1 };
    let Some(front) = square_offset(square, 0, push_row) else {
        return;
    };
    let context = context.get_or_insert_with(|| PassedPawnContext::build(position, attacks));
    let (forward_path, rear_path) = passed_file_masks(square, color);
    let front_empty = !blocked;
    let front_enemy_attacked = context.attacks[enemy.index()] & front.bit() != 0;
    if blocked {
        features.blocked_advance += sign * rank_weight;
    } else if front_enemy_attacked {
        features.unsafe_advance += sign * rank_weight;
    } else {
        features.safe_advance += sign * rank_weight;
    }
    if front_empty && context.attacks[color.index()] & front.bit() != 0 {
        features.defended_advance += sign * rank_weight;
    }

    if front_empty
        && !front_enemy_attacked
        && forward_path & (context.occupancy | context.attacks[enemy.index()]) == 0
    {
        features.safe_path += sign * rank_weight;
    }

    let own_king = context.kings[color.index()];
    features.own_king_distance += sign * urgency * king_distance(own_king, front);
    let enemy_king = context.kings[enemy.index()];
    features.enemy_king_distance += sign * urgency * king_distance(enemy_king, front);

    let rear_blockers = context.occupancy & rear_path;
    if rear_blockers != 0 {
        let rear_index = match color {
            Color::White => rear_blockers.trailing_zeros(),
            Color::Black => u64::BITS - 1 - rear_blockers.leading_zeros(),
        };
        if context.rooks[color.index()] & (1_u64 << rear_index) != 0 {
            features.rook_behind += sign * rank_weight;
        }
    }

    let file_from_center = (2 * i32::from(square.file()) - 7).abs();
    features.outside_file += sign * rank_weight * file_from_center;

    if !context.has_non_pawn[enemy.index()] {
        let promotion_row = match color {
            Color::White => 0,
            Color::Black => 7,
        };
        let promotion = Square::from_file_row(square.file(), promotion_row);
        if let Some(promotion) = promotion {
            let pushes = 8 - relative_rank;
            let enemy_moves = pushes - i32::from(context.side_to_move == color);
            if king_distance(enemy_king, promotion) > enemy_moves {
                features.square_rule += sign * rank_weight;
            }
        }
    }
}

/// Used for applying the five-fold STR-295 low-cost passer-state vector.
///
/// The candidate preserves the released passed-pawn bonus and returns only
/// its additional phase-tapered immediate-state term. Coefficients are integer
/// hundredths from the bounded trace fitter, every intermediate dot product
/// is widened to `i64`, and the final white-relative delta is symmetrically
/// rounded and clamped. Expensive research-only geometry is deliberately
/// absent from the vector.
///
/// # Arguments
///
/// * `features` - named true-passer geometry and release phase
///
/// # Returns
///
/// Bounded white-relative delta added to the released pawn term.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) fn passed_pawn_candidate_delta(features: PassedPawnFeatures) -> i32 {
    passed_pawn_candidate_delta_values(
        [
            features.blocked_advance,
            features.unsafe_advance,
            features.safe_advance,
            features.defended_advance,
            features.outside_file,
        ],
        features.phase,
    )
}

#[cfg(any(test, janus_research_tools))]
/// Used for scoring the minimal STR-295 hot-path accumulator.
///
/// # Arguments
///
/// * `features` - five score-bearing values and release phase
///
/// # Returns
///
/// Bounded white-relative delta added to the released pawn term.
pub(super) fn passed_pawn_fast_candidate_delta(features: PassedPawnCandidateFeatures) -> i32 {
    passed_pawn_candidate_delta_values(
        [
            features.blocked_advance,
            features.unsafe_advance,
            features.safe_advance,
            features.defended_advance,
            features.outside_file,
        ],
        features.phase,
    )
}

#[cfg(any(test, janus_research_tools))]
/// Used for sharing exact integer arithmetic between research and hot-path
/// feature containers.
///
/// # Arguments
///
/// * `values` - blocked, unsafe, safe, defended, and outside-file values
/// * `phase` - release material phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// Symmetrically rounded and bounded phase-tapered delta.
fn passed_pawn_candidate_delta_values(values: [i32; 5], phase: i32) -> i32 {
    let middle_numerator = values
        .iter()
        .zip(PASSED_REALIZATION_MG_X100)
        .map(|(value, weight)| i64::from(*value) * i64::from(weight))
        .sum();
    let ending_numerator = values
        .iter()
        .zip(PASSED_REALIZATION_EG_X100)
        .map(|(value, weight)| i64::from(*value) * i64::from(weight))
        .sum();
    let middle = rounded_feature_division(middle_numerator, PASSED_REALIZATION_WEIGHT_SCALE);
    let ending = rounded_feature_division(ending_numerator, PASSED_REALIZATION_WEIGHT_SCALE);
    tapered_score(middle, ending, phase).clamp(
        -PASSED_REALIZATION_TERM_LIMIT,
        PASSED_REALIZATION_TERM_LIMIT,
    )
}

#[cfg(any(test, janus_research_tools))]
/// Used for extracting the six constant-time STR-296 initiative inputs.
///
/// King geometry is admitted only when both kings exist, which keeps bounded
/// diagnostic positions deterministic without inventing a coordinate for a
/// missing king. Every board-derived value is unchanged by a vertical color
/// reflection with the armies swapped.
///
/// # Arguments
///
/// * `position` - position supplying pawn mass, material, and king squares
/// * `pre_initiative_white_score` - score whose sign and winner are preserved
/// * `phase` - release material phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// Complete raw feature record and exact candidate delta.
pub(super) fn initiative_features(
    position: &Position,
    pre_initiative_white_score: i32,
    phase: i32,
) -> InitiativeFeatures {
    let pawns = position.piece_bitboard(Piece::new(Color::White, PieceKind::Pawn))
        | position.piece_bitboard(Piece::new(Color::Black, PieceKind::Pawn));
    let kings = position.piece_bitboard(Piece::new(Color::White, PieceKind::King))
        | position.piece_bitboard(Piece::new(Color::Black, PieceKind::King));
    let (outflanking, infiltration) = initiative_king_geometry(
        Some(position.king_square(Color::White)),
        Some(position.king_square(Color::Black)),
    );
    let mut features = InitiativeFeatures {
        sign: pre_initiative_white_score.signum(),
        intercept: 1,
        total_pawns: bit_count(pawns),
        outflanking,
        infiltration,
        both_flanks: i32::from(
            pawns & QUEENSIDE_FLANK_MASK != 0 && pawns & KINGSIDE_FLANK_MASK != 0,
        ),
        pawn_endgame: i32::from(position.occupancy() & !(pawns | kings) == 0),
        phase,
        candidate_delta: 0,
    };
    features.candidate_delta = initiative_candidate_delta(features, pre_initiative_white_score);
    features
}

#[cfg(any(test, janus_research_tools))]
/// Used for deriving STR-296's two king-geometry inputs.
///
/// # Arguments
///
/// * `white` - White king square, when available
/// * `black` - Black king square, when available
///
/// # Returns
///
/// File-distance-minus-rank-distance and the symmetric infiltration flag;
/// both zero when either king is absent.
pub(super) fn initiative_king_geometry(white: Option<Square>, black: Option<Square>) -> (i32, i32) {
    match (white, black) {
        (Some(white), Some(black)) => (
            (i32::from(white.file()) - i32::from(black.file())).abs()
                - (i32::from(white.rank()) - i32::from(black.rank())).abs(),
            i32::from(white.rank() > 4 || black.rank() < 5),
        ),
        _ => (0, 0),
    }
}

#[cfg(any(test, janus_research_tools))]
/// Used for applying the frozen STR-296 endgame initiative vector.
///
/// The fitted complexity is first rounded in the endgame domain, signed for
/// the side favored by the input score, and tapered from an exactly zero
/// middlegame component. A symmetric implementation bound is followed by a
/// winner-preserving cap: a negative correction may reach equality, but may
/// never make the previously worse side better.
///
/// # Arguments
///
/// * `features` - raw color-invariant complexity values and material phase
/// * `pre_initiative_white_score` - score whose sign must not be reversed
///
/// # Returns
///
/// Bounded, white-relative centipawn correction.
pub(super) fn initiative_candidate_delta(
    features: InitiativeFeatures,
    pre_initiative_white_score: i32,
) -> i32 {
    if pre_initiative_white_score == 0 {
        return 0;
    }
    let values = [
        features.intercept,
        features.total_pawns,
        features.outflanking,
        features.infiltration,
        features.both_flanks,
        features.pawn_endgame,
    ];
    let ending_numerator: i64 = values
        .iter()
        .zip(INITIATIVE_EG_X100)
        .map(|(value, weight)| i64::from(*value) * i64::from(weight))
        .sum();
    let ending = rounded_feature_division(ending_numerator, INITIATIVE_WEIGHT_SCALE);
    let signed_ending = i64::from(ending) * i64::from(pre_initiative_white_score.signum());
    let ending_weight = i64::from(MAX_PHASE - features.phase.clamp(0, MAX_PHASE));
    let tapered = rounded_feature_division(
        signed_ending.saturating_mul(ending_weight),
        i64::from(MAX_PHASE),
    )
    .clamp(-INITIATIVE_TERM_LIMIT, INITIATIVE_TERM_LIMIT);
    if pre_initiative_white_score > 0 {
        tapered.max(pre_initiative_white_score.saturating_neg())
    } else {
        tapered.min(pre_initiative_white_score.saturating_neg())
    }
}
#[cfg(test)]
/// Used for building every square on the pawn's forward own and adjacent
/// files.
///
/// The mask excludes the pawn's rank and all ranks behind it. Intersecting it
/// with the enemy pawn bitboard therefore answers passed-pawn status without a
/// per-pawn scan of every opposing pawn.
///
/// # Arguments
///
/// * `pawn` - square of the pawn the mask is built for
/// * `color` - color owning the pawn, defining the forward direction
///
/// # Returns
///
/// Bitboard of potential blocker squares ahead of the pawn.
pub(super) const fn passed_pawn_blocker_mask(pawn: Square, color: Color) -> u64 {
    let file = pawn.file();
    let mut files = FILE_A << file;
    if file > 0 {
        files |= FILE_A << (file - 1);
    }
    if file < 7 {
        files |= FILE_A << (file + 1);
    }

    let row = pawn.row() as u32;
    let forward_ranks = match color {
        Color::White => (1_u64 << (row * 8)).wrapping_sub(1),
        Color::Black if row == 7 => 0,
        Color::Black => u64::MAX << ((row + 1) * 8),
    };
    files & forward_ranks
}

#[cfg(test)]
/// Used for building both colors' complete passed-pawn blocker-mask lookup
/// table at compile time.
///
/// Fills [`PASSED_PAWN_BLOCKER_MASKS`] with one
/// [`passed_pawn_blocker_mask`] entry per color and square.
///
/// # Returns
///
/// White and Black mask tables, each indexed by square index.
const fn build_passed_pawn_blocker_masks() -> [[u64; 64]; 2] {
    let mut masks = [[0_u64; 64]; 2];
    let mut square_index = 0_u8;
    let mut table_index = 0_usize;
    while table_index < 64 {
        let Some(pawn) = Square::new(square_index) else {
            return masks;
        };
        masks[0][table_index] = passed_pawn_blocker_mask(pawn, Color::White);
        masks[1][table_index] = passed_pawn_blocker_mask(pawn, Color::Black);
        square_index += 1;
        table_index += 1;
    }
    masks
}

/// Count the set bits in each rank independently. At each step the mask
/// keeps the low half of every group, adding pairs, nibbles, then bytes.
/// No carry or borrow crosses the boundary of a rank.
fn rank_counts(mut bits: u64) -> [u8; 8] {
    bits -= (bits >> 1) & 0x5555_5555_5555_5555;
    bits = (bits & 0x3333_3333_3333_3333) + ((bits >> 2) & 0x3333_3333_3333_3333);
    bits = (bits + (bits >> 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    bits.to_le_bytes()
}

/// Used for scoring pawns that are defended by, or abreast of, a friendly pawn.
///
/// A pawn counts as connected when it stands on a square attacked by one of
/// its own pawns (supported) or has a friendly pawn on an adjacent file of the
/// same rank (phalanx). Both are derived with whole-bitboard algebra from the
/// two pawn sets. Count connected pawns by relative rank and score the
/// difference on each rank. The bonus is read from
/// [`CONNECTED_PAWN_BONUS`] at the pawn's color-relative rank and tapered, so
/// the term negates exactly under vertical color reflection.
///
/// # Arguments
///
/// * `position` - position holding the pawns
/// * `phase` - tapering phase in `0..=MAX_PHASE`
/// * `scale_percent` - percentage applied to the ramp before tapering, so one
///   sweep can locate the ramp's magnitude without changing its shape
///
/// # Returns
///
/// White-relative connected-pawn score in centipawns.
pub(super) fn connected_pawn_term(position: &Position, phase: i32, scale_percent: i32) -> i32 {
    // The released ramp and an in-range phase select the precomputed row; every
    // other caller keeps the general taper. Bounding the phase here rather than
    // trusting `game_phase` keeps a stray value a slow evaluation, not a panic.
    let row = if scale_percent == CONNECTED_PAWN_SCALE_PERCENT && (0..=MAX_PHASE).contains(&phase) {
        usize::try_from(phase)
            .ok()
            .and_then(|index| CONNECTED_PAWN_TAPERED.get(index))
    } else {
        None
    };

    let connected = |color| {
        let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
        let neighbours = ((pawns & !FILE_H) << 1) | ((pawns & !FILE_A) >> 1);
        pawns & (neighbours | pawn_attack_mask(color, pawns))
    };
    // Low byte is rank eight. Reflect White so both arrays start at home.
    let white = rank_counts(connected(Color::White).swap_bytes());
    let black = rank_counts(connected(Color::Black));
    let mut score = 0;
    for rank in 1..=8 {
        let bonus = if let Some(row) = row {
            row[rank]
        } else {
            let (middle, ending) = CONNECTED_PAWN_BONUS[rank];
            tapered_score(
                middle * scale_percent / 100,
                ending * scale_percent / 100,
                phase,
            )
        };
        score += (i32::from(white[rank - 1]) - i32::from(black[rank - 1])) * bonus;
    }
    score
}

/// Used for penalizing pawns that can neither advance safely nor be supported.
///
/// A pawn counts as backward when the square directly ahead of it is attacked
/// by an enemy pawn *and* no friendly pawn on an adjacent file stands at or
/// behind its rank, so no neighbour can ever advance to defend the push. Both
/// conditions are whole-bitboard derivations from the two pawn sets: the
/// forward fill of the sideways-projected own pawns marks every square that
/// has a neighbour at or behind it, and the enemy pawn-attack mask supplies
/// the unsafe stop squares.
///
/// # Arguments
///
/// * `position` - position holding the pawns
/// * `phase` - tapering phase in `0..=MAX_PHASE`
/// * `penalty` - `(middlegame, endgame)` penalty per backward pawn, so one
///   sweep can test the taper's shape rather than only its size
///
/// # Returns
///
/// White-relative backward-pawn score in centipawns, never positive for the
/// side owning the backward pawns.
#[cfg(test)]
pub(super) fn backward_pawn_term(position: &Position, phase: i32, penalty: (i32, i32)) -> i32 {
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let sign = color_sign(color);
        let own = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
        if own == 0 {
            continue;
        }
        let enemy_color = color.opposite();
        let enemy = position.piece_bitboard(Piece::new(enemy_color, PieceKind::Pawn));
        let enemy_attacks = pawn_attack_mask(enemy_color, enemy);
        let neighbours = ((own & !FILE_H) << 1) | ((own & !FILE_A) >> 1);
        let (stops, support_span) = if color == Color::White {
            let mut span = neighbours;
            span |= span >> 8;
            span |= span >> 16;
            span |= span >> 32;
            (own >> 8, span)
        } else {
            let mut span = neighbours;
            span |= span << 8;
            span |= span << 16;
            span |= span << 32;
            (own << 8, span)
        };
        let unsafe_stops = stops & enemy_attacks;
        let blocked = if color == Color::White {
            unsafe_stops << 8
        } else {
            unsafe_stops >> 8
        };
        let backward = own & blocked & !support_span;
        let count = i32::from(Square::count_in(backward));
        score -= sign * count * tapered_score(penalty.0, penalty.1, phase);
    }
    score
}

/// Every byte pattern, surrounded by other ranks with different populations.
#[test]
fn rank_counts_match_individual_byte_populations() {
    for value in 0..=u8::MAX {
        let ranks = [value, !value, 0, value, 255, value, !value, value];
        let counts = rank_counts(u64::from_le_bytes(ranks));
        assert_eq!(counts.map(u32::from), ranks.map(u8::count_ones));
    }
}
