//! Piece-activity, threat, and open-file terms of the hand-crafted evaluator.
//!
//! Safe mobility and the per-piece activity accumulators ([`piece_activity`],
//! with outposts and the bad-bishop and trapped-rook penalties), the compact and
//! rich threat terms, rooks on open files, the bishop pair, the bishop-pawn
//! obstruction penalty, space, and absolute pins. Every term reads the shared
//! [`AttackMaps`] or the position and returns a white-relative pair or total; the
//! weights, limits, and mobility tables they read stay in [`classical`](super),
//! so the parameter table is still in one place.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::geometry::{
    bit_count, file_mask, king_distance, knight_attacks, lone_square, pawn_attack_mask,
    pawn_push_mask, rank_mask, relative_rank, same_flank,
};
#[cfg(test)]
use super::geometry::{diagonal_attacks, orthogonal_attacks};
use super::trace::Trace;
use super::weights::{slot, Weights};
#[cfg(test)]
use super::ABSOLUTE_PIN_SCALE;
use super::{
    color_sign, tapered_score, AttackMaps, LIGHT_SQUARE_MASK, MOBILITY_CANDIDATE_BISHOP_EG,
    MOBILITY_CANDIDATE_BISHOP_MG, MOBILITY_CANDIDATE_KNIGHT_EG, MOBILITY_CANDIDATE_KNIGHT_MG,
    MOBILITY_CANDIDATE_QUEEN_EG, MOBILITY_CANDIDATE_QUEEN_MG, MOBILITY_CANDIDATE_ROOK_EG,
    MOBILITY_CANDIDATE_ROOK_MG, THREAT_CANDIDATE_HANGING, THREAT_CANDIDATE_PAWN_PUSH,
    THREAT_CANDIDATE_QUEEN_KNIGHT, THREAT_CANDIDATE_QUEEN_SLIDER, THREAT_CANDIDATE_RESTRICTED_MG,
    THREAT_CANDIDATE_SAFE_PAWN,
};
#[cfg(any(test, janus_research_tools))]
use super::{geometry::king_ring, MATERIAL, MAX_PHASE};
#[cfg(any(test, janus_research_tools))]
use super::{trace::NoTrace, weights::Release};
use janus_core::{Color, Piece, PieceKind, Position, Square};

/// Used for computing the white-relative bishop-pair bonus.
///
/// Each side owning two or more bishops earns 41 centipawns.
///
/// # Arguments
///
/// * `bishops` - bishop counts indexed by [`Color::index`]
///
/// # Returns
///
/// White's pair bonus minus Black's pair bonus.
pub(super) fn pair_bonus(weights: &impl Weights, trace: &mut impl Trace, bishops: [u8; 2]) -> i32 {
    let white_pair = i32::from(bishops[Color::White.index()] >= 2);
    let black_pair = i32::from(bishops[Color::Black.index()] >= 2);
    trace.flat(slot::BISHOP_PAIR, f64::from(white_pair - black_pair));
    let white = white_pair * *weights.bishop_pair();
    let black = black_pair * *weights.bishop_pair();
    white - black
}

/// Used for scoring the safe territory each army controls behind its own
/// lines, from White's perspective.
///
/// The area is the four central files on the three ranks in front of a
/// colour's home rank, counting squares that the colour's own pawns do not
/// occupy and the enemy's pawns do not attack. Ranks are taken through
/// [`relative_rank`], so the term is orientation-safe by construction rather
/// than by a hand-written row index — the mistake that produced an asymmetric
/// bishop-pawn term once already.
///
/// The count is weighted by how many pieces remain, because territory is worth
/// having only in proportion to the force that can use it, and the weight
/// tapers to nothing in the endgame where space is not a meaningful asset.
///
/// # Arguments
///
/// * `position` - position supplying pawns and piece counts
/// * `phase` - release material phase in `0..=MAX_PHASE`
/// * `weight` - centipawns per weighted safe square, scaled by 1/64
///
/// # Returns
///
/// White-relative space score in centipawns.
#[cfg(test)]
pub(super) fn space_term(position: &Position, phase: i32, weight: i32) -> i32 {
    if weight == 0 {
        return 0;
    }
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let enemy = color.opposite();
        let own_pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
        let enemy_pawns = position.piece_bitboard(Piece::new(enemy, PieceKind::Pawn));
        let enemy_pawn_attacks = pawn_attack_mask(enemy, enemy_pawns);
        let safe = space_area()[color.index()] & !own_pawns & !enemy_pawn_attacks;
        // Territory is worth having in proportion to the force that can use
        // it, so the count is scaled by remaining pieces and by the phase that
        // already measures them.
        let count = i32::from(Square::count_in(safe));
        let pieces = i32::from(
            Square::count_in(position.color_occupancy(color))
                .saturating_sub(1)
                .min(15),
        );
        score += color_sign(color) * count * pieces * weight * phase / (64 * MAX_PHASE.max(1));
    }
    score
}

/// Used for the constant space area of each colour: the four central files on
/// the three ranks ahead of that colour's home rank.
///
/// Built once from [`relative_rank`] rather than written as a hand-made
/// bitboard literal, so the orientation cannot drift from the rest of the
/// evaluator.
#[cfg(test)]
static SPACE_AREA: std::sync::OnceLock<[u64; 2]> = std::sync::OnceLock::new();

/// Used for retrieving the per-colour space area, building it once on first
/// use.
///
/// # Returns
///
/// Reference to the two constant area masks, indexed by colour.
#[cfg(test)]
fn space_area() -> &'static [u64; 2] {
    SPACE_AREA.get_or_init(|| {
        let mut areas = [0_u64; 2];
        for color in [Color::White, Color::Black] {
            for square in Square::in_bitboard(u64::MAX) {
                if (2..=5).contains(&square.file())
                    && (1..=3).contains(&relative_rank(color, square))
                {
                    areas[color.index()] |= square.bit();
                }
            }
        }
        areas
    })
}

/// Used for scoring rooks on semi-open and fully open files from White's
/// perspective.
///
/// A rook on a file without own pawns earns 22 when the file has no enemy
/// pawns either (open) and 11 otherwise (semi-open).
///
/// # Arguments
///
/// * `position` - position holding the rooks
/// * `pawn_files` - occupied pawn files indexed by [`Color::index`]
///
/// # Returns
///
/// White-relative rook-file score.
pub(super) fn rook_files(
    position: &Position,
    pawn_files: [u8; 2],
    weights: &impl Weights,
    trace: &mut impl Trace,
) -> i32 {
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let sign = color_sign(color);
        let own = u64::from_ne_bytes([pawn_files[color.index()]; 8]);
        let enemy = u64::from_ne_bytes([pawn_files[color.opposite().index()]; 8]);
        let rooks = position.piece_bitboard(Piece::new(color, PieceKind::Rook)) & !own;
        let open = sign * bit_count(rooks & !enemy);
        let semi_open = sign * bit_count(rooks & enemy);
        trace.flat(slot::ROOK_OPEN_FILE, f64::from(open));
        trace.flat(slot::ROOK_SEMI_OPEN_FILE, f64::from(semi_open));
        score += open * *weights.rook_open_file() + semi_open * *weights.rook_semi_open_file();
    }
    score
}

/// Used for looking up middlegame and endgame safe-mobility scores.
///
/// Destination counts beyond a table's calibrated range use its final entry.
/// Pawns and kings have no mobility tables and score zero.
///
/// # Arguments
///
/// * `kind` - piece kind selecting the table pair
/// * `mobility` - number of safe destination squares
///
/// # Returns
///
/// Middlegame and endgame mobility score pair.
#[cfg(test)]
pub(super) fn mobility_scores<const CANDIDATE_MOBILITY: bool>(
    kind: PieceKind,
    mobility: usize,
) -> (i32, i32) {
    score_mobility::<CANDIDATE_MOBILITY, _, _>(kind, mobility, &Release, &mut NoTrace, Color::White)
}

/// Read the mobility bin and credit it to the moving piece's side.
pub(super) fn score_mobility<const CANDIDATE_MOBILITY: bool, W: Weights, T: Trace>(
    kind: PieceKind,
    mobility: usize,
    weights: &W,
    trace: &mut T,
    color: Color,
) -> (i32, i32) {
    let (middle, ending, middle_slot, ending_slot): (&[i32], &[i32], usize, usize) =
        match (CANDIDATE_MOBILITY, kind) {
            (false, PieceKind::Knight) => (
                weights.knight_mobility_mg(),
                weights.knight_mobility_eg(),
                slot::KNIGHT_MOBILITY_MG,
                slot::KNIGHT_MOBILITY_EG,
            ),
            (false, PieceKind::Bishop) => (
                weights.bishop_mobility_mg(),
                weights.bishop_mobility_eg(),
                slot::BISHOP_MOBILITY_MG,
                slot::BISHOP_MOBILITY_EG,
            ),
            (false, PieceKind::Rook) => (
                weights.rook_mobility_mg(),
                weights.rook_mobility_eg(),
                slot::ROOK_MOBILITY_MG,
                slot::ROOK_MOBILITY_EG,
            ),
            (false, PieceKind::Queen) => (
                weights.queen_mobility_mg(),
                weights.queen_mobility_eg(),
                slot::QUEEN_MOBILITY_MG,
                slot::QUEEN_MOBILITY_EG,
            ),
            (true, PieceKind::Knight) => (
                &MOBILITY_CANDIDATE_KNIGHT_MG,
                &MOBILITY_CANDIDATE_KNIGHT_EG,
                0,
                0,
            ),
            (true, PieceKind::Bishop) => (
                &MOBILITY_CANDIDATE_BISHOP_MG,
                &MOBILITY_CANDIDATE_BISHOP_EG,
                0,
                0,
            ),
            (true, PieceKind::Rook) => (
                &MOBILITY_CANDIDATE_ROOK_MG,
                &MOBILITY_CANDIDATE_ROOK_EG,
                0,
                0,
            ),
            (true, PieceKind::Queen) => (
                &MOBILITY_CANDIDATE_QUEEN_MG,
                &MOBILITY_CANDIDATE_QUEEN_EG,
                0,
                0,
            ),
            (_, PieceKind::Pawn | PieceKind::King) => return (0, 0),
        };
    let index = mobility.min(middle.len() - 1);
    if T::ENABLED && !CANDIDATE_MOBILITY {
        let sign = f64::from(color_sign(color));
        trace.add(middle_slot + index, sign, 0.0);
        trace.add(ending_slot + index, 0.0, sign);
    }
    (middle[index], ending[index])
}

/// Used for tapering the color-relative safe-mobility totals with symmetric
/// rounding.
///
/// Rounding is symmetric around zero so swapping the armies always negates
/// this term exactly.
///
/// # Arguments
///
/// * `attacks` - attack maps holding both colors' mobility totals
/// * `phase` - tapering phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// White-relative tapered mobility score.
pub(super) fn mobility_term(attacks: &AttackMaps, phase: i32) -> i32 {
    tapered_score(
        attacks.mobility_mg[Color::White.index()] - attacks.mobility_mg[Color::Black.index()],
        attacks.mobility_eg[Color::White.index()] - attacks.mobility_eg[Color::Black.index()],
        phase,
    )
}

#[cfg(any(test, janus_research_tools))]
/// Used for scoring attacked material and pressure around each king in the
/// frozen compact attack flavor.
///
/// Each attacked non-king piece contributes a fraction of its material value
/// — one forty-fifth when defended, one eighteenth when not. Each king then
/// concedes phase-scaled pressure per attacked ring square plus a flat check
/// penalty.
///
/// # Arguments
///
/// * `position` - position whose pieces and kings are inspected
/// * `attacks` - geometric attack maps for both colors
/// * `phase` - tapering phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// White-relative compact threat score.
pub(super) fn compact_threat_term(position: &Position, attacks: &AttackMaps, phase: i32) -> i32 {
    let mut score = 0;
    for target in Square::in_bitboard(u64::MAX) {
        let Some(piece) = position.piece_at(target) else {
            continue;
        };
        if piece.kind == PieceKind::King {
            continue;
        }
        let enemy = piece.color.opposite();
        if !attacks.attacks(target, enemy) {
            continue;
        }
        let defended = attacks.attacks(target, piece.color);
        let base = MATERIAL[piece.kind.index()] / if defended { 45 } else { 18 };
        score += color_sign(enemy) * base;
    }

    for color in [Color::White, Color::Black] {
        let king = position.king_square(color);
        let enemy = color.opposite();
        let attacked_ring = bit_count(king_ring(king) & attacks.all[enemy.index()]);
        let check = i32::from(attacks.attacks(king, enemy)) * 28;
        let pressure = attacked_ring * 5 * phase / MAX_PHASE + check;
        score -= color_sign(color) * pressure;
    }
    score
}

/// Used for blending the per-color Java activity accumulators from White's
/// perspective.
///
/// # Arguments
///
/// * `attacks` - attack maps holding both colors' activity totals
/// * `phase` - tapering phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// White-relative tapered activity score.
pub(super) fn activity_term(attacks: &AttackMaps, phase: i32) -> i32 {
    tapered_score(
        attacks.activity_mg[Color::White.index()] - attacks.activity_mg[Color::Black.index()],
        attacks.activity_eg[Color::White.index()] - attacks.activity_eg[Color::Black.index()],
        phase,
    )
}

/// Used for scoring one non-pawn piece's positional activity in
/// middle/endgame pairs.
///
/// Minors earn outpost and reachable-outpost bonuses, a bonus for standing
/// directly behind an own pawn, and a distance-to-own-king penalty. Bishops
/// additionally take the bad-bishop penalty and earn a long-diagonal bonus;
/// rooks earn queen-file and seventh-rank bonuses and take a trapped-rook
/// penalty; queens earn an advanced-safety bonus.
///
/// # Arguments
///
/// * `position` - position holding the piece
/// * `color` - color owning the piece
/// * `kind` - kind of the scored piece
/// * `square` - square the piece occupies
/// * `mobility` - safe destination count already measured for the piece
/// * `attacks` - attack bitboard of the piece
/// * `maps` - attack maps built so far, supplying both pawn-attack unions
///
/// # Returns
///
/// Middlegame and endgame activity pair for the piece's own color.
// Each activity term scores and credits its coefficient in the same piece visit.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn piece_activity(
    position: &Position,
    color: Color,
    kind: PieceKind,
    square: Square,
    mobility: usize,
    attacks: u64,
    maps: &AttackMaps,
    weights: &impl Weights,
    trace: &mut impl Trace,
) -> (i32, i32) {
    let sign = f64::from(color_sign(color));
    let side = color.index();
    let enemy = color.opposite();
    let own = position.color_occupancy(color);
    let own_pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
    let enemy_pawns = position.piece_bitboard(Piece::new(enemy, PieceKind::Pawn));
    let enemy_pawn_attacks = maps.by_kind[enemy.index()][PieceKind::Pawn.index()];
    let mut middle = 0;
    let mut ending = 0;

    if matches!(kind, PieceKind::Knight | PieceKind::Bishop) {
        if maps.outposts[side] & square.bit() != 0 {
            let bonus = if kind == PieceKind::Knight {
                trace.add(slot::KNIGHT_OUTPOST_MG, sign, 0.0);
                trace.add(slot::KNIGHT_OUTPOST_EG, 0.0, sign);
                (*weights.knight_outpost_mg(), *weights.knight_outpost_eg())
            } else {
                trace.add(slot::BISHOP_OUTPOST_MG, sign, 0.0);
                trace.add(slot::BISHOP_OUTPOST_EG, 0.0, sign);
                (*weights.bishop_outpost_mg(), *weights.bishop_outpost_eg())
            };
            middle += bonus.0;
            ending += bonus.1;
        } else if attacks & maps.outposts[side] & !own != 0 {
            let bonus = if kind == PieceKind::Knight {
                trace.add(slot::KNIGHT_REACHABLE_OUTPOST_MG, sign, 0.0);
                trace.add(slot::KNIGHT_REACHABLE_OUTPOST_EG, 0.0, sign);
                (
                    *weights.knight_reachable_outpost_mg(),
                    *weights.knight_reachable_outpost_eg(),
                )
            } else {
                trace.add(slot::BISHOP_REACHABLE_OUTPOST_MG, sign, 0.0);
                trace.add(slot::BISHOP_REACHABLE_OUTPOST_EG, 0.0, sign);
                (
                    *weights.bishop_reachable_outpost_mg(),
                    *weights.bishop_reachable_outpost_eg(),
                )
            };
            middle += bonus.0;
            ending += bonus.1;
        }
        if pawn_push_blockers(color, own_pawns) & square.bit() != 0 {
            trace.add(slot::MINOR_BEHIND_PAWN_MG, sign, 0.0);
            middle += *weights.minor_behind_pawn_mg();
            trace.add(slot::MINOR_BEHIND_PAWN_EG, 0.0, sign);
            ending += *weights.minor_behind_pawn_eg();
        }
        let king_square = position.king_square(color);
        let distance = (king_distance(king_square, square) - 1).max(0);
        let weight = if kind == PieceKind::Knight {
            trace.add(
                slot::KNIGHT_KING_DISTANCE_MG,
                -sign * f64::from(distance),
                0.0,
            );
            *weights.knight_king_distance_mg()
        } else {
            trace.add(
                slot::BISHOP_KING_DISTANCE_MG,
                -sign * f64::from(distance),
                0.0,
            );
            *weights.bishop_king_distance_mg()
        };
        middle -= distance * weight;
    }

    match kind {
        PieceKind::Bishop => {
            let penalty = bad_bishop_penalty(square, mobility, own_pawns);
            let frozen = -sign * f64::from(penalty);
            trace.constant(frozen, frozen * 0.5);
            middle -= penalty;
            ending -= penalty / 2;
            let pawn_occupancy = own_pawns | enemy_pawns;
            if controls_both_center_squares(square, pawn_occupancy) {
                trace.add(slot::BISHOP_LONG_DIAGONAL_MG, sign, 0.0);
                middle += *weights.bishop_long_diagonal_mg();
                trace.add(slot::BISHOP_LONG_DIAGONAL_EG, 0.0, sign);
                ending += *weights.bishop_long_diagonal_eg();
            }
        }
        PieceKind::Rook => {
            let queens = position.piece_bitboard(Piece::new(Color::White, PieceKind::Queen))
                | position.piece_bitboard(Piece::new(Color::Black, PieceKind::Queen));
            if queens & file_mask(square.file()) != 0 {
                trace.add(slot::ROOK_QUEEN_FILE_MG, sign, 0.0);
                middle += *weights.rook_queen_file_mg();
            }
            let seventh = if color == Color::White { 7 } else { 2 };
            if square.rank() == seventh && position.color_occupancy(enemy) & rank_mask(seventh) != 0
            {
                trace.add(slot::ROOK_SEVENTH_MG, sign, 0.0);
                middle += *weights.rook_seventh_mg();
                trace.add(slot::ROOK_SEVENTH_EG, 0.0, sign);
                ending += *weights.rook_seventh_eg();
            }
            if mobility <= 3 {
                let king_square = position.king_square(color);
                if same_flank(square, king_square) {
                    let penalty = if can_castle_either(position, color) {
                        trace.add(slot::TRAPPED_ROOK_CASTLE, -sign, -sign * 0.5);
                        *weights.trapped_rook_castle()
                    } else {
                        trace.add(slot::TRAPPED_ROOK_NO_CASTLE, -sign, -sign * 0.5);
                        *weights.trapped_rook_no_castle()
                    };
                    middle -= penalty;
                    ending -= penalty / 2;
                }
            }
        }
        PieceKind::Queen => {
            if relative_rank(color, square) >= 4 && square.bit() & enemy_pawn_attacks == 0 {
                trace.add(slot::QUEEN_ADVANCED_MG, sign, 0.0);
                middle += *weights.queen_advanced_mg();
                trace.add(slot::QUEEN_ADVANCED_EG, 0.0, sign);
                ending += *weights.queen_advanced_eg();
            }
        }
        PieceKind::Pawn | PieceKind::Knight | PieceKind::King => {}
    }
    (middle, ending)
}

/// Used for scoring Java-style weak, hanging, pawn-push, and queen-pressure
/// threats.
///
/// Computes [`score_side_threats`] for both colors and tapers the difference.
///
/// # Arguments
///
/// * `position` - position whose threats are scored
/// * `attacks` - rich attack maps for both colors
/// * `phase` - tapering phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// White-relative tapered threat score.
#[cfg(any(test, janus_research_tools))]
pub(super) fn rich_threat_term<const CANDIDATE_THREATS: bool>(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
) -> i32 {
    rich_threats::<CANDIDATE_THREATS, _, _>(position, attacks, phase, &Release, &mut NoTrace)
}

/// Taper the two sides' threat totals from the selected weights.
pub(super) fn rich_threats<const CANDIDATE_THREATS: bool, W: Weights, T: Trace>(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
    weights: &W,
    trace: &mut T,
) -> i32 {
    let (white_middle, white_ending) = score_side_threats::<CANDIDATE_THREATS, _, _>(
        position,
        attacks,
        Color::White,
        weights,
        trace,
    );
    let (black_middle, black_ending) = score_side_threats::<CANDIDATE_THREATS, _, _>(
        position,
        attacks,
        Color::Black,
        weights,
        trace,
    );
    tapered_score(
        white_middle - black_middle,
        white_ending - black_ending,
        phase,
    )
}

#[cfg(test)]
/// Expose the released per-color threat totals to focused tests.
pub(super) fn side_threats<const CANDIDATE_THREATS: bool>(
    position: &Position,
    attacks: &AttackMaps,
    color: Color,
) -> (i32, i32) {
    score_side_threats::<CANDIDATE_THREATS, _, _>(position, attacks, color, &Release, &mut NoTrace)
}

/// Split a single queen's existing attacks into diagonal and straight rays.
/// With promoted queens the per-kind map can mix sources, so callers must
/// first check that the defending side has exactly one queen.
fn queen_slider_rays(queen: Square, attacks: u64) -> (u64, u64) {
    let cross = file_mask(queen.file()) | rank_mask(queen.rank());
    (attacks & !cross, attacks & cross)
}

/// Used for computing the middlegame/endgame threat pair earned by one
/// attacker color.
///
/// Accumulates typed minor attacks on weak enemies and strongly protected
/// non-pawn enemies, typed rook attacks on weak enemies, hanging and
/// restricted squares, safe pawn attacks, threats created by safe pawn
/// pushes, and safe knight or doubly supported slider pressure against the
/// sole enemy queen. An enemy is strongly protected when guarded by a pawn
/// or defended at least twice while not attacked at least twice.
///
/// # Arguments
///
/// * `position` - position whose pieces are inspected
/// * `attacks` - rich attack maps for both colors
/// * `color` - attacking color earning the threats
///
/// # Returns
///
/// Middlegame and endgame threat totals for the attacker.
// One pass over the attack maps: each threat class is one block that adds its
// middlegame and endgame weights, and CANDIDATE_THREATS selects the weight table.
#[allow(clippy::too_many_lines)]
fn score_side_threats<const CANDIDATE_THREATS: bool, W: Weights, T: Trace>(
    position: &Position,
    attacks: &AttackMaps,
    color: Color,
    weights: &W,
    trace: &mut T,
) -> (i32, i32) {
    let sign = f64::from(color_sign(color));
    let side = color.index();
    let enemy = color.opposite();
    let enemy_side = enemy.index();
    let enemies = position.color_occupancy(enemy);
    let enemy_pawns = position.piece_bitboard(Piece::new(enemy, PieceKind::Pawn));
    let non_pawn_enemies = enemies & !enemy_pawns;
    let strongly_protected = attacks.by_kind[enemy_side][PieceKind::Pawn.index()]
        | (attacks.attacked_twice[enemy_side] & !attacks.attacked_twice[side]);
    let weak = enemies & !strongly_protected & attacks.all[side];
    let mut middle = 0;
    let mut ending = 0;

    let minor_targets = (weak | (non_pawn_enemies & strongly_protected))
        & (attacks.by_kind[side][PieceKind::Knight.index()]
            | attacks.by_kind[side][PieceKind::Bishop.index()]);
    for target in Square::in_bitboard(minor_targets) {
        if let Some(piece) = position.piece_at(target) {
            let scores = minor_threat::<CANDIDATE_THREATS, _, _>(piece.kind, weights, trace, sign);
            middle += scores.0;
            ending += scores.1;
        }
    }

    let rook_targets = weak & attacks.by_kind[side][PieceKind::Rook.index()];
    for target in Square::in_bitboard(rook_targets) {
        if let Some(piece) = position.piece_at(target) {
            let scores = rook_threat::<CANDIDATE_THREATS, _, _>(piece.kind, weights, trace, sign);
            middle += scores.0;
            ending += scores.1;
        }
    }

    let hanging = weak & (!attacks.all[enemy_side] | attacks.attacked_twice[side]);
    let hanging_count = bit_count(hanging);
    let hanging_weight = if CANDIDATE_THREATS {
        THREAT_CANDIDATE_HANGING
    } else {
        let count = sign * f64::from(hanging_count);
        trace.add(slot::HANGING_THREAT_MG, count, 0.0);
        trace.add(slot::HANGING_THREAT_EG, 0.0, count);
        (*weights.hanging_threat_mg(), *weights.hanging_threat_eg())
    };
    middle += hanging_count * hanging_weight.0;
    ending += hanging_count * hanging_weight.1;

    let restricted = attacks.all[enemy_side] & !strongly_protected & attacks.all[side];
    let restricted_weight = if CANDIDATE_THREATS {
        THREAT_CANDIDATE_RESTRICTED_MG
    } else {
        trace.add(
            slot::RESTRICTED_THREAT_MG,
            sign * f64::from(bit_count(restricted)),
            0.0,
        );
        *weights.restricted_threat_mg()
    };
    middle += bit_count(restricted) * restricted_weight;

    let safe = !attacks.all[enemy_side] | attacks.all[side];
    let safe_pawn_threats =
        attacks.by_kind[side][PieceKind::Pawn.index()] & non_pawn_enemies & safe;
    let safe_pawn_weight = if CANDIDATE_THREATS {
        THREAT_CANDIDATE_SAFE_PAWN
    } else {
        let count = sign * f64::from(bit_count(safe_pawn_threats));
        trace.add(slot::SAFE_PAWN_THREAT_MG, count, 0.0);
        trace.add(slot::SAFE_PAWN_THREAT_EG, 0.0, count);
        (
            *weights.safe_pawn_threat_mg(),
            *weights.safe_pawn_threat_eg(),
        )
    };
    middle += bit_count(safe_pawn_threats) * safe_pawn_weight.0;
    ending += bit_count(safe_pawn_threats) * safe_pawn_weight.1;

    let own_pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
    let pushed_pawns = pawn_push_mask(color, own_pawns, !position.occupancy());
    let pawn_push_threats = pawn_attack_mask(color, pushed_pawns)
        & non_pawn_enemies
        & !attacks.by_kind[enemy_side][PieceKind::Pawn.index()]
        & safe;
    let pawn_push_weight = if CANDIDATE_THREATS {
        THREAT_CANDIDATE_PAWN_PUSH
    } else {
        let count = sign * f64::from(bit_count(pawn_push_threats));
        trace.add(slot::PAWN_PUSH_THREAT_MG, count, 0.0);
        trace.add(slot::PAWN_PUSH_THREAT_EG, 0.0, count);
        (
            *weights.pawn_push_threat_mg(),
            *weights.pawn_push_threat_eg(),
        )
    };
    middle += bit_count(pawn_push_threats) * pawn_push_weight.0;
    ending += bit_count(pawn_push_threats) * pawn_push_weight.1;

    let enemy_queens = position.piece_bitboard(Piece::new(enemy, PieceKind::Queen));
    // Require one enemy queen. Colour mirroring reverses square order, so
    // choosing the first queen when there are several breaks symmetry.
    if let Some(queen) = lone_square(enemy_queens) {
        let safe_knight_pressure =
            attacks.by_kind[side][PieceKind::Knight.index()] & knight_attacks(queen) & safe;
        let queen_knight_weight = if CANDIDATE_THREATS {
            THREAT_CANDIDATE_QUEEN_KNIGHT
        } else {
            let count = sign * f64::from(bit_count(safe_knight_pressure));
            trace.add(slot::QUEEN_KNIGHT_THREAT_MG, count, 0.0);
            trace.add(slot::QUEEN_KNIGHT_THREAT_EG, 0.0, count);
            (
                *weights.queen_knight_threat_mg(),
                *weights.queen_knight_threat_eg(),
            )
        };
        middle += bit_count(safe_knight_pressure) * queen_knight_weight.0;
        ending += bit_count(safe_knight_pressure) * queen_knight_weight.1;

        let (diagonal, straight) =
            queen_slider_rays(queen, attacks.by_kind[enemy_side][PieceKind::Queen.index()]);
        let slider_pressure = (attacks.by_kind[side][PieceKind::Bishop.index()] & diagonal
            | attacks.by_kind[side][PieceKind::Rook.index()] & straight)
            & attacks.attacked_twice[side]
            & safe;
        let queen_slider_weight = if CANDIDATE_THREATS {
            THREAT_CANDIDATE_QUEEN_SLIDER
        } else {
            let count = sign * f64::from(bit_count(slider_pressure));
            trace.add(slot::QUEEN_SLIDER_THREAT_MG, count, 0.0);
            trace.add(slot::QUEEN_SLIDER_THREAT_EG, 0.0, count);
            (
                *weights.queen_slider_threat_mg(),
                *weights.queen_slider_threat_eg(),
            )
        };
        middle += bit_count(slider_pressure) * queen_slider_weight.0;
        ending += bit_count(slider_pressure) * queen_slider_weight.1;
    }
    (middle, ending)
}

/// Used for looking up Java's typed minor-piece threat pair for one target
/// kind.
///
/// # Arguments
///
/// * `target` - kind of the threatened enemy piece
///
/// # Returns
///
/// Middlegame and endgame threat values; zero for a king target.
#[cfg(test)]
pub(super) fn minor_threat_scores<const CANDIDATE_THREATS: bool>(target: PieceKind) -> (i32, i32) {
    minor_threat::<CANDIDATE_THREATS, _, _>(target, &Release, &mut NoTrace, 0.0)
}

/// Read and trace the typed minor threat selected for one target.
fn minor_threat<const CANDIDATE_THREATS: bool, W: Weights, T: Trace>(
    target: PieceKind,
    weights: &W,
    trace: &mut T,
    sign: f64,
) -> (i32, i32) {
    if CANDIDATE_THREATS {
        match target {
            PieceKind::Pawn => (5, 13),
            PieceKind::Knight | PieceKind::Bishop => (27, 21),
            PieceKind::Rook => (40, 31),
            PieceKind::Queen => (47, 59),
            PieceKind::King => (0, 0),
        }
    } else {
        match target {
            PieceKind::Pawn => {
                trace.add(slot::MINOR_THREAT_PAWN_MG, sign, 0.0);
                trace.add(slot::MINOR_THREAT_PAWN_EG, 0.0, sign);
                (
                    *weights.minor_threat_pawn_mg(),
                    *weights.minor_threat_pawn_eg(),
                )
            }
            PieceKind::Knight | PieceKind::Bishop => {
                trace.add(slot::MINOR_THREAT_MINOR_MG, sign, 0.0);
                trace.add(slot::MINOR_THREAT_MINOR_EG, 0.0, sign);
                (
                    *weights.minor_threat_minor_mg(),
                    *weights.minor_threat_minor_eg(),
                )
            }
            PieceKind::Rook => {
                trace.add(slot::MINOR_THREAT_ROOK_MG, sign, 0.0);
                trace.add(slot::MINOR_THREAT_ROOK_EG, 0.0, sign);
                (
                    *weights.minor_threat_rook_mg(),
                    *weights.minor_threat_rook_eg(),
                )
            }
            PieceKind::Queen => {
                trace.add(slot::MINOR_THREAT_QUEEN_MG, sign, 0.0);
                trace.add(slot::MINOR_THREAT_QUEEN_EG, 0.0, sign);
                (
                    *weights.minor_threat_queen_mg(),
                    *weights.minor_threat_queen_eg(),
                )
            }
            PieceKind::King => (0, 0),
        }
    }
}

/// Used for looking up Java's typed rook threat pair for one target kind.
///
/// # Arguments
///
/// * `target` - kind of the threatened enemy piece
///
/// # Returns
///
/// Middlegame and endgame threat values; zero for a king target.
#[cfg(test)]
pub(super) fn rook_threat_scores<const CANDIDATE_THREATS: bool>(target: PieceKind) -> (i32, i32) {
    rook_threat::<CANDIDATE_THREATS, _, _>(target, &Release, &mut NoTrace, 0.0)
}

/// Read and trace the typed rook threat selected for one target.
fn rook_threat<const CANDIDATE_THREATS: bool, W: Weights, T: Trace>(
    target: PieceKind,
    weights: &W,
    trace: &mut T,
    sign: f64,
) -> (i32, i32) {
    if CANDIDATE_THREATS {
        match target {
            PieceKind::Pawn => (3, 19),
            PieceKind::Knight | PieceKind::Bishop => (19, 24),
            PieceKind::Rook => (0, 12),
            PieceKind::Queen => (33, 24),
            PieceKind::King => (0, 0),
        }
    } else {
        match target {
            PieceKind::Pawn => {
                trace.add(slot::ROOK_THREAT_PAWN_MG, sign, 0.0);
                trace.add(slot::ROOK_THREAT_PAWN_EG, 0.0, sign);
                (
                    *weights.rook_threat_pawn_mg(),
                    *weights.rook_threat_pawn_eg(),
                )
            }
            PieceKind::Knight | PieceKind::Bishop => {
                trace.add(slot::ROOK_THREAT_MINOR_MG, sign, 0.0);
                trace.add(slot::ROOK_THREAT_MINOR_EG, 0.0, sign);
                (
                    *weights.rook_threat_minor_mg(),
                    *weights.rook_threat_minor_eg(),
                )
            }
            PieceKind::Rook => {
                trace.add(slot::ROOK_THREAT_ROOK_MG, sign, 0.0);
                trace.add(slot::ROOK_THREAT_ROOK_EG, 0.0, sign);
                (
                    *weights.rook_threat_rook_mg(),
                    *weights.rook_threat_rook_eg(),
                )
            }
            PieceKind::Queen => {
                trace.add(slot::ROOK_THREAT_QUEEN_MG, sign, 0.0);
                trace.add(slot::ROOK_THREAT_QUEEN_EG, 0.0, sign);
                (
                    *weights.rook_threat_queen_mg(),
                    *weights.rook_threat_queen_eg(),
                )
            }
            PieceKind::King => (0, 0),
        }
    }
}

/// Used for building every pawn-backed outpost square on the color-relative
/// fourth through sixth ranks.
///
/// # Arguments
///
/// * `color` - color the outposts belong to
/// * `own_pawn_attacks` - squares defended by the color's pawns
/// * `enemy_pawn_attacks` - squares attacked by enemy pawns
///
/// # Returns
///
/// Bitboard of pawn-defended, pawn-safe squares in the outpost ranks.
pub(super) fn outpost_mask(color: Color, own_pawn_attacks: u64, enemy_pawn_attacks: u64) -> u64 {
    let ranks = match color {
        Color::White => rank_mask(4) | rank_mask(5) | rank_mask(6),
        Color::Black => rank_mask(5) | rank_mask(4) | rank_mask(3),
    };
    ranks & own_pawn_attacks & !enemy_pawn_attacks
}

/// Only bishops outside the center on a long diagonal can attack two
/// central squares. Walk from each near center square toward its corner.
/// A pawn on the near square blocks the second hit. A pawn on the far
/// square is itself attacked, so it never belongs in the blocker mask.
static CENTER_BLOCKERS: [u64; 64] = {
    let mut masks = [0; 64];
    let mut step = 1;
    while step <= 3 {
        // From d5, e5, d4 and e4 respectively, with a8 at index zero.
        let nw = 27 - 9 * step;
        let ne = 28 - 7 * step;
        let sw = 35 + 7 * step;
        let se = 36 + 9 * step;
        masks[nw] = masks[nw + 9] | (1 << (nw + 9));
        masks[ne] = masks[ne + 7] | (1 << (ne + 7));
        masks[sw] = masks[sw - 7] | (1 << (sw - 7));
        masks[se] = masks[se - 9] | (1 << (se - 9));
        step += 1;
    }
    masks
};

/// The activity term considers only pawns as diagonal blockers.
fn controls_both_center_squares(bishop: Square, pawns: u64) -> bool {
    let blockers = CENTER_BLOCKERS[usize::from(bishop.index())];
    blockers != 0 && blockers & pawns == 0
}

/// Used for penalizing a low-mobility bishop obstructed by same-color
/// friendly pawns.
///
/// Applies only when the bishop has at most four safe destinations and more
/// than four own pawns stand on its square color; the penalty grows with
/// each extra pawn and with each missing point of mobility.
///
/// # Arguments
///
/// * `bishop` - bishop's square, selecting its square-color mask
/// * `mobility` - bishop's safe destination count
/// * `own_pawns` - bitboard of the bishop's own pawns
///
/// # Returns
///
/// Non-negative penalty; zero when the bishop is mobile or unobstructed.
pub(super) fn bad_bishop_penalty(bishop: Square, mobility: usize, own_pawns: u64) -> i32 {
    if mobility > 4 {
        return 0;
    }
    let same_color = if (bishop.file() + bishop.row()) % 2 == 0 {
        LIGHT_SQUARE_MASK
    } else {
        !LIGHT_SQUARE_MASK
    };
    let pawn_count = bit_count(own_pawns & same_color);
    if pawn_count <= 4 {
        0
    } else {
        (pawn_count - 4) * 4 + (4 - i32::try_from(mobility).unwrap_or(4)) * 3
    }
}

/// Used for testing whether `color` retains either castling permission.
///
/// # Arguments
///
/// * `position` - position holding the castling rights
/// * `color` - color whose rights are queried
///
/// # Returns
///
/// `true` when the kingside or queenside right is still available.
pub(super) fn can_castle_either(position: &Position, color: Color) -> bool {
    position.castling_rights().any_for(color)
}

/// Used for penalizing pieces that cannot leave their ray without exposing
/// the king.
///
/// Mobility already counts a pinned piece's destinations as though it could
/// use them, so the evaluator systematically overvalues a pinned knight or
/// bishop. This is the correction, and it is a concept the placement table
/// cannot express at any weighting: whether a piece is pinned depends on the
/// king and the enemy sliders, not on the square it stands on.
///
/// The pin set is the move generator's own, so its geometry is already proven
/// by every perft fixture rather than by a separate oracle.
///
/// # Arguments
///
/// * `position` - position supplying kings, sliders and occupancy
/// * `phase` - tapering phase in `0..=MAX_PHASE`
/// * `penalty` - untapered `(middlegame, endgame)` pair per pinned piece
///
/// # Returns
///
/// White-relative penalty in centipawns, negative for the pinned side.
#[cfg(test)]
pub(super) fn absolute_pin_term(position: &Position, phase: i32, penalty: (i32, i32)) -> i32 {
    if penalty.0 == 0 && penalty.1 == 0 {
        return 0;
    }
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let sign = color_sign(color);
        let pinned = position.absolute_pins(color);
        for square in Square::in_bitboard(pinned) {
            let Some(piece) = position.piece_at(square) else {
                continue;
            };
            let scale = ABSOLUTE_PIN_SCALE[piece.kind.index()];
            score -= sign * tapered_score(penalty.0 * scale / 100, penalty.1 * scale / 100, phase);
        }
    }
    score
}

/// Used for penalizing a bishop obstructed by its owner's own pawns.
///
/// The multiplier grows with the number of the owner's *blocked* center pawns
/// because an obstructed bishop is only genuinely bad when the structure is
/// fixed; the same pawns in a fluid position will move off the bishop's color.
///
/// # Arguments
///
/// * `position` - position holding the bishops and pawns
/// * `phase` - tapering phase in `0..=MAX_PHASE`
/// * `scale_percent` - ramp percentage applied to both tapered ends
///
/// # Returns
///
/// White-relative penalty in centipawns, negative for the obstructed side.
#[cfg(test)]
pub(super) fn bishop_pawn_term(position: &Position, phase: i32, scale_percent: i32) -> i32 {
    /// Used for masking the four center files whose pawns decide whether the
    /// structure is fixed.
    const CENTER_FILES: u64 = 0x3C3C_3C3C_3C3C_3C3C;
    /// Used for the penalty per obstructing pawn before the blocked multiplier.
    const BISHOP_PAWN_PENALTY: (i32, i32) = (2, 3);
    /// Used for the multiplier floor, so an unblocked structure still counts.
    const BISHOP_PAWN_BASE_UNITS: i32 = 2;

    let mut score = 0;
    let occupancy = position.occupancy();
    for color in [Color::White, Color::Black] {
        let bishops = position.piece_bitboard(Piece::new(color, PieceKind::Bishop));
        if bishops == 0 {
            continue;
        }
        let sign = color_sign(color);
        let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
        let blocked = bit_count(pawns & CENTER_FILES & pawn_push_blockers(color, occupancy));
        let multiplier = BISHOP_PAWN_BASE_UNITS + blocked;
        for square in Square::in_bitboard(bishops) {
            let same_color = if (1_u64 << square.index()) & LIGHT_SQUARE_MASK == 0 {
                pawns & !LIGHT_SQUARE_MASK
            } else {
                pawns & LIGHT_SQUARE_MASK
            };
            let units = bit_count(same_color) * multiplier;
            score -= sign
                * tapered_score(
                    units * BISHOP_PAWN_PENALTY.0 * scale_percent / 100,
                    units * BISHOP_PAWN_PENALTY.1 * scale_percent / 100,
                    phase,
                );
        }
    }
    score
}

/// Used for projecting occupancy onto the pawns it obstructs.
///
/// Intersecting the result with a color's pawns marks every pawn whose single
/// push is blocked, without generating a move. Janus's bitboards are
/// top-origin, so White's forward direction subtracts eight from an index and
/// the projection therefore shifts the *occupancy* left by eight.
///
/// # Arguments
///
/// * `color` - color whose pawns are being tested
/// * `squares` - occupancy to project
///
/// # Returns
///
/// `squares` shifted one rank against `color`'s advance.
const fn pawn_push_blockers(color: Color, squares: u64) -> u64 {
    match color {
        Color::White => squares << 8,
        Color::Black => squares >> 8,
    }
}

/// Sweep blockers on each ray family independently, with mixed blockers
/// on the other family. A queen's map includes the first blocker on each ray.
#[test]
fn queen_ray_split_matches_slider_attacks() {
    for queen in Square::in_bitboard(u64::MAX) {
        let diagonal = diagonal_attacks(queen, 0);
        let straight = orthogonal_attacks(queen, 0);
        for rays in [diagonal, straight] {
            let fixed = (diagonal | straight) & !rays & 0x5a3c_9669_3ca5_69c3;
            let mut subset = 0_u64;
            loop {
                let occupied = fixed | subset;
                let bishop = diagonal_attacks(queen, occupied);
                let rook = orthogonal_attacks(queen, occupied);
                assert_eq!(
                    queen_slider_rays(queen, bishop | rook),
                    (bishop, rook),
                    "{queen:?}, blockers {occupied:#018x}"
                );
                subset = subset.wrapping_sub(rays) & rays;
                if subset == 0 {
                    break;
                }
            }
        }
    }
}

/// The c2 bishop and e1 rook both reach e4, on the c6 queen's diagonal.
/// A second black queen must disable this bonus in both weight tables.
#[test]
fn slider_pressure_requires_one_defending_queen() -> Result<(), janus_core::CoreError> {
    for (fen, release, candidate) in [
        ("7k/8/8/8/8/8/2B5/K3R3 w - - 0 1", 0, 0),
        ("7k/8/2q5/8/8/8/2B5/K3R3 w - - 0 1", 5, 2),
        ("q6k/8/2q5/8/8/8/2B5/K3R3 w - - 0 1", 0, 0),
    ] {
        let position = Position::from_fen(fen)?;
        let maps = AttackMaps::build(&position);
        // Restricted squares affect only the middlegame score.
        assert_eq!(
            side_threats::<false>(&position, &maps, Color::White).1,
            release
        );
        assert_eq!(
            side_threats::<true>(&position, &maps, Color::White).1,
            candidate
        );
    }
    Ok(())
}

/// Check every subset of the diagonals, including a blocker on either
/// center square and bishops that already stand in the center.
#[test]
fn bishop_center_coverage_matches_diagonal_attacks() {
    use super::geometry::center_squares;

    for bishop in Square::in_bitboard(u64::MAX) {
        let rays = diagonal_attacks(bishop, 0);
        let mut pawns = 0_u64;
        loop {
            let hits = diagonal_attacks(bishop, pawns) & center_squares();
            assert_eq!(
                controls_both_center_squares(bishop, pawns),
                hits.count_ones() >= 2,
                "{bishop:?}, pawns {pawns:#018x}"
            );
            pawns = pawns.wrapping_sub(rays) & rays;
            if pawns == 0 {
                break;
            }
        }
    }
}

/// Compare both minor-piece geometry lookups with board coordinates.
#[test]
fn minor_geometry_matches_coordinates_on_every_square_pair() {
    use super::geometry::square_offset;

    for square in Square::in_bitboard(u64::MAX) {
        for other in Square::in_bitboard(u64::MAX) {
            let files = square.file().abs_diff(other.file());
            let rows = square.row().abs_diff(other.row());
            assert_eq!(king_distance(square, other), i32::from(files.max(rows)));
            for (color, step) in [(Color::White, -1), (Color::Black, 1)] {
                assert_eq!(
                    pawn_push_blockers(color, other.bit()) & square.bit() != 0,
                    square_offset(square, 0, step) == Some(other)
                );
            }
        }
    }
}
