//! King-safety terms of the hand-crafted evaluator.
//!
//! Castled placement and pawn shelter ([`king_term`]), the endgame
//! king-to-pawn-file proximity term, the released
//! king-zone pressure with safe checks and weak squares, and the king-line
//! exposure term. [`KingDangerFeatures`] is the hidden STR-280 research feature
//! vector, which also reports pawn-storm proximity. The weights and limits these functions read
//! stay in [`classical`](super), so the parameter table is still in one place.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[cfg(test)]
use super::game_phase;
#[cfg(test)]
use super::geometry::file_mask;
use super::geometry::{
    bit_count, camp_mask, diagonal_attacks, king_flank_mask, knight_attacks, orthogonal_attacks,
};
use super::pawns::occupied_pawn_files;
use super::trace::{NoTrace, Trace};
use super::weights::{slot, Release, Weights};
use super::{
    color_sign, rounded_feature_division, saturating_feature_i32, tapered_score, AttackMaps,
    KING_ATTACKERS_SQUARED, KING_DANGER_ADVANCED_SHELTER, KING_DANGER_CURRENT_DELTA_PERCENT,
    KING_DANGER_MISSING_SHELTER, KING_DANGER_PRESSURE_SQUARED, KING_DANGER_SAFE_CHECK,
    KING_DANGER_TERM_LIMIT, KING_PAWN_FILE_PROXIMITY, KING_PAWN_FILE_PROXIMITY_TERM_LIMIT,
    KING_QUEENLESS_PRESSURE_PERCENT, MAX_PHASE,
};
use janus_core::{Color, Piece, PieceKind, Position, Square};

/// Research-only named inputs to Janus's king-danger capacity experiment.
///
/// Every field is White-relative: positive values describe pressure against
/// Black's king or better cover around White's king. Safe-check fields are
/// scaled by 100 with the release evaluator's existing queen-absence discount
/// already applied, so later fitting cannot accidentally omit that gate.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct KingDangerFeatures {
    /// Used for carrying the exact released, phase-tapered king-pressure term.
    pub current_pressure: i32,
    /// Used for counting queen-gated safe knight-check destinations.
    pub safe_knight_checks_x100: i32,
    /// Used for counting queen-gated safe bishop-check destinations.
    pub safe_bishop_checks_x100: i32,
    /// Used for counting queen-gated safe rook-check destinations.
    pub safe_rook_checks_x100: i32,
    /// Used for counting queen-gated safe queen-check destinations.
    pub safe_queen_checks_x100: i32,
    /// Used for counting king-flank files without a nearby shelter pawn.
    pub missing_shelter_files: i32,
    /// Used for summing how far nearby shelter pawns advanced beyond the
    /// closest protective rank.
    pub advanced_shelter_steps: i32,
    /// Used for summing enemy-pawn proximity on the three king-flank files.
    pub pawn_storm_proximity: i32,
    /// Used for the signed convex interaction of each side's existing raw
    /// pressure, normalized by 256 after the queen gate.
    pub pressure_squared_over_256: i32,
    /// Used for reproducing the release material-phase taper in offline fits.
    pub phase: i32,
}

/// Used for scoring how much closer each king is to the nearest occupied pawn
/// file.
///
/// The feature is White-relative: a positive balance means White's king is
/// nearer than Black's king to the union of pawn files. Positions without both
/// kings or without pawns are neutral. The independently fitted MG/EG pair is
/// tapered by the existing material phase and bounded before joining the king
/// placement term.
///
/// # Arguments
///
/// * `position` - position supplying both kings and all pawns
/// * `phase` - release material phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// Bounded white-relative STR-304 correction in centipawns.
pub(super) fn king_pawn_file_proximity_term(position: &Position, phase: i32) -> i32 {
    let white_king = position.king_square(Color::White);
    let black_king = position.king_square(Color::Black);
    let pawns = position.piece_bitboard(Piece::new(Color::White, PieceKind::Pawn))
        | position.piece_bitboard(Piece::new(Color::Black, PieceKind::Pawn));
    let occupied_files = occupied_pawn_files(pawns);
    if occupied_files == 0 {
        return 0;
    }

    let white_distance = nearest_occupied_file_distance(occupied_files, white_king.file());
    let black_distance = nearest_occupied_file_distance(occupied_files, black_king.file());
    let balance = black_distance - white_distance;
    tapered_score(
        balance * KING_PAWN_FILE_PROXIMITY.0,
        balance * KING_PAWN_FILE_PROXIMITY.1,
        phase,
    )
    .clamp(
        -KING_PAWN_FILE_PROXIMITY_TERM_LIMIT,
        KING_PAWN_FILE_PROXIMITY_TERM_LIMIT,
    )
}

/// Minimum file distance for every pawn-file mask and king file. The
/// empty mask retains the original fallback distance of seven.
static PAWN_FILE_DISTANCE: [[u8; 8]; 256] = {
    let mut table = [[7; 8]; 256];
    let mut mask = 1;
    while mask < table.len() {
        let mut king = 0_u8;
        while king < 8 {
            let mut file = 0_u8;
            while file < 8 {
                let distance = king.abs_diff(file);
                if mask & (1 << file) != 0 && distance < table[mask][king as usize] {
                    table[mask][king as usize] = distance;
                }
                file += 1;
            }
            king += 1;
        }
        mask += 1;
    }
    table
};

/// Used for measuring one king file against a nonempty pawn-file mask.
///
/// # Arguments
///
/// * `occupied_files` - mask produced by [`occupied_pawn_files`]
/// * `king_file` - zero-based king file in `0..=7`
///
/// # Returns
///
/// Smallest absolute file distance in `0..=7`; seven is also the defensive
/// fallback for an empty mask supplied by a research caller.
pub(super) fn nearest_occupied_file_distance(occupied_files: u8, king_file: u8) -> i32 {
    i32::from(PAWN_FILE_DISTANCE[usize::from(occupied_files)][usize::from(king_file)])
}

/// Used for scoring castled placement and nearby pawn shelter, tapered out
/// in endings.
///
/// A king on a conventional castling destination earns 29 and each sheltered
/// adjacent file earns 10; both bonuses scale linearly with the phase so they
/// vanish in pure endgames. Sides without a king are skipped.
///
/// # Arguments
///
/// * `position` - position holding the kings and pawns
/// * `phase` - tapering phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// White-relative king placement and shelter score.
pub(super) fn king_term(
    position: &Position,
    phase: i32,
    weights: &impl Weights,
    trace: &mut impl Trace,
) -> i32 {
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let king = position.king_square(color);
        let sign = color_sign(color);
        let castled = is_castled_king_square(color, king);
        let castled_bonus = if castled {
            trace.add(slot::KING_CASTLED_MG, f64::from(sign), 0.0);
            *weights.king_castled_mg() * phase / MAX_PHASE
        } else {
            0
        };
        let shelter_files = shelter_file_count(position, color, king);
        trace.add(slot::KING_SHELTER_MG, f64::from(sign * shelter_files), 0.0);
        let shelter = shelter_files * *weights.king_shelter_mg() * phase / MAX_PHASE;
        score += sign * (castled_bonus + shelter);
    }
    score
}

/// Used for recognizing the conventional king destinations after castling.
///
/// # Arguments
///
/// * `color` - color owning the king
/// * `king` - king's current square
///
/// # Returns
///
/// `true` on the color's home rank at file c or g.
pub(super) fn is_castled_king_square(color: Color, king: Square) -> bool {
    let on_home_rank = match color {
        Color::White => king.rank() == 1,
        Color::Black => king.rank() == 8,
    };
    on_home_rank && matches!(king.file(), 2 | 6)
}

/// Used for counting king-adjacent files containing a plausible forward
/// shelter pawn.
///
/// Considers the king's file and its immediate neighbors; each file counts
/// at most once no matter how many shelter pawns it holds.
///
/// # Arguments
///
/// * `position` - position holding the pawns
/// * `color` - color owning the king and shelter pawns
/// * `king` - king's square
///
/// # Returns
///
/// Number of sheltered files in `0..=3`.
pub(super) fn shelter_file_count(position: &Position, color: Color, king: Square) -> i32 {
    let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
    sheltered_files(pawns, color, king)
}

/// Placement counts files covered within three ranks. King danger also
/// uses the fourth rank, so both scores can read the same forward fill.
pub(super) fn sheltered_files(pawns: u64, color: Color, king: Square) -> i32 {
    let cover = PawnCover::new(pawns, color, king);
    bit_count(cover.filled & 0x00ff_0000)
}

/// Used for testing whether a pawn lies one to three ranks in front of its
/// king.
///
/// Pawns on, behind, or more than three ranks ahead of the king's rank do
/// not shelter it.
///
/// # Arguments
///
/// * `color` - color owning the king and pawn
/// * `king` - king's square
/// * `pawn` - pawn's square
///
/// # Returns
///
/// `true` when the pawn plausibly shelters the king.
#[cfg(test)]
pub(super) fn plausible_shelter_pawn(color: Color, king: Square, pawn: Square) -> bool {
    let distance = match color {
        Color::White if pawn.rank() > king.rank() => pawn.rank() - king.rank(),
        Color::Black if pawn.rank() < king.rank() => king.rank() - pawn.rank(),
        Color::White | Color::Black => return false,
    };
    distance <= 3
}

#[cfg(any(test, janus_research_tools))]
/// Used for scoring weighted attacks into each enemy king zone from White's
/// perspective.
///
/// Each king's raw pressure from [`side_king_pressure`] is reduced to 55%
/// when the attacker has no queen, scaled by the phase, and then increased
/// by a flat bonus when the king is actually in check.
///
/// # Arguments
///
/// * `position` - position holding the kings
/// * `attacks` - rich attack maps for both colors
/// * `phase` - tapering phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// White-relative king-pressure score.
#[cfg(any(test, janus_research_tools))]
pub(super) fn king_pressure_term(position: &Position, attacks: &AttackMaps, phase: i32) -> i32 {
    base_king_pressure(position, attacks, phase, &Release)
}

/// Score the original pressure terms using the selected runtime weights.
pub(super) fn base_king_pressure(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
    weights: &impl Weights,
) -> i32 {
    let mut score = 0;
    for king_color in [Color::White, Color::Black] {
        let king = position.king_square(king_color);
        let queen_scale = queen_pressure_scale(position, king_color.opposite());
        let raw = side_king_pressure(
            position,
            attacks,
            king_color,
            king,
            queen_scale,
            weights,
            &mut NoTrace,
        );
        let discounted = if queen_scale == 100 {
            raw
        } else {
            raw * queen_scale / 100
        };
        let pressure = discounted * phase / MAX_PHASE;
        let checked = i32::from(attacks.attacks(king, king_color.opposite()));
        score -= color_sign(king_color) * (pressure + checked * *weights.king_check_penalty());
    }
    score
}

/// Retain full pressure with a queen and the historical fraction without one.
fn queen_pressure_scale(position: &Position, attacker: Color) -> i32 {
    if position.piece_bitboard(Piece::new(attacker, PieceKind::Queen)) == 0 {
        KING_QUEENLESS_PRESSURE_PERCENT
    } else {
        100
    }
}

/// Used for computing the unphased king-zone pressure against one king.
///
/// Combines the attackers' weight sum, the squared attacker count, ring
/// hits, weak zone squares, quadratic flank attacks, and any positive
/// middlegame mobility edge, minus flank defense; a pawnless flank adds a
/// flat penalty. Pressure is halved when only one piece attacks the zone and
/// is zero with no attackers.
///
/// # Arguments
///
/// * `position` - position supplying the pawn layout
/// * `attacks` - rich attack maps for both colors
/// * `king_color` - color of the defending king
/// * `king` - defending king's square
///
/// # Returns
///
/// Raw pressure total before phase scaling and queen discounts.
fn side_king_pressure<T: Trace>(
    position: &Position,
    attacks: &AttackMaps,
    king_color: Color,
    king: Square,
    queen_scale: i32,
    weights: &impl Weights,
    trace: &mut T,
) -> i32 {
    let defender = king_color.index();
    let attacker = king_color.opposite().index();
    let attackers = attacks.king_attackers[attacker];
    if attackers == 0 {
        return 0;
    }
    let weak = weak_king_squares(attacks, defender, attacker);
    let flank = king_flank_mask(king) & camp_mask(king_color);
    let flank_attack = bit_count(attacks.all[attacker] & flank)
        + bit_count(attacks.attacked_twice[attacker] & flank);
    let flank_defense = bit_count(attacks.all[defender] & flank);
    let weak_count = bit_count(attacks.king_zone[defender] & weak);
    let ring_hits = attacks.king_ring_hits[attacker];
    let mobility_edge = (attacks.mobility_mg[attacker] - attacks.mobility_mg[defender]).max(0);
    let attacker_quadratic = attackers * attackers * KING_ATTACKERS_SQUARED;
    let mut pressure = attacks.king_attacker_weight[attacker]
        + attacker_quadratic
        + *weights.king_ring_attack() * ring_hits
        + *weights.king_weak_square() * weak_count
        + flank_attack * flank_attack / 2
        + mobility_edge / 2
        - flank_defense * *weights.king_flank_defense();
    let pawns = position.piece_bitboard(Piece::new(Color::White, PieceKind::Pawn))
        | position.piece_bitboard(Piece::new(Color::Black, PieceKind::Pawn));
    let pawnless_flank = pawns & flank == 0;
    if pawnless_flank {
        pressure += *weights.king_pawnless_flank();
    }
    if T::ENABLED {
        let mut factor = f64::from(-color_sign(king_color));
        factor *= f64::from(queen_scale) / 100.0;
        if attackers == 1 {
            factor *= 0.5;
        }
        for (kind, count) in trace
            .king_attackers(king_color.opposite())
            .into_iter()
            .enumerate()
        {
            if count > 0 {
                trace.add(
                    slot::KING_ATTACK_WEIGHT + kind,
                    factor * f64::from(count),
                    0.0,
                );
            }
        }
        trace.add(slot::KING_RING_ATTACK, factor * f64::from(ring_hits), 0.0);
        trace.add(slot::KING_WEAK_SQUARE, factor * f64::from(weak_count), 0.0);
        trace.add(
            slot::KING_FLANK_DEFENSE,
            -factor * f64::from(flank_defense),
            0.0,
        );
        if pawnless_flank {
            trace.add(slot::KING_PAWNLESS_FLANK, factor, 0.0);
        }
        let quadratics = f64::from(attacker_quadratic)
            + f64::from(flank_attack) * f64::from(flank_attack) * 0.5
            + f64::from(mobility_edge) * 0.5;
        trace.constant(factor * quadratics, 0.0);
    }
    if attackers == 1 {
        pressure / 2
    } else {
        pressure
    }
}

/// Used for identifying king-area squares the defender cannot hold strongly.
///
/// # Arguments
///
/// * `attacks` - complete rich attack maps
/// * `defender` - index of the king's color
/// * `attacker` - index of the opposing color
///
/// # Returns
///
/// Squares attacked by the opponent and not multiply defended, except for
/// squares whose only available defenders may be the king or queen.
fn weak_king_squares(attacks: &AttackMaps, defender: usize, attacker: usize) -> u64 {
    attacks.all[attacker]
        & !attacks.attacked_twice[defender]
        & (!attacks.all[defender]
            | attacks.by_kind[defender][PieceKind::King.index()]
            | attacks.by_kind[defender][PieceKind::Queen.index()])
}

/// Used for counting relatively safe destinations that would give check.
///
/// A destination must be reachable by an attacking piece of the matching
/// kind, lie on that kind's checking geometry around the king, avoid the
/// attacker's own occupancy, and be either undefended or weak with double
/// attacker support. Counts represent destinations rather than pieces so an
/// overloaded square cannot inflate the feature merely because two sliders
/// share a ray.
///
/// # Arguments
///
/// * `position` - position supplying occupancy and colored pieces
/// * `attacks` - complete rich attack maps
/// * `king_color` - color of the king being threatened
/// * `king` - square occupied by that king
///
/// # Returns
///
/// Counts ordered knight, bishop, rook, queen.
pub(super) fn safe_check_destinations(
    position: &Position,
    attacks: &AttackMaps,
    king_color: Color,
    king: Square,
) -> [i32; 4] {
    let defender = king_color.index();
    let attacker_color = king_color.opposite();
    let attacker = attacker_color.index();
    let weak = weak_king_squares(attacks, defender, attacker);
    let relatively_safe = !position.color_occupancy(attacker_color)
        & (!attacks.all[defender] | (weak & attacks.attacked_twice[attacker]));
    let occupancy = position.occupancy();
    let diagonal = diagonal_attacks(king, occupancy);
    let orthogonal = orthogonal_attacks(king, occupancy);
    [
        bit_count(
            knight_attacks(king)
                & relatively_safe
                & attacks.by_kind[attacker][PieceKind::Knight.index()],
        ),
        bit_count(
            diagonal & relatively_safe & attacks.by_kind[attacker][PieceKind::Bishop.index()],
        ),
        bit_count(
            orthogonal & relatively_safe & attacks.by_kind[attacker][PieceKind::Rook.index()],
        ),
        bit_count(
            (diagonal | orthogonal)
                & relatively_safe
                & attacks.by_kind[attacker][PieceKind::Queen.index()],
        ),
    ]
}

/// Used for finding the nearest forward pawn on one king-flank file.
///
/// # Arguments
///
/// * `pawns` - bitboard containing only the pawn set to inspect
/// * `king_color` - color defining forward from the king
/// * `king` - defending king square
/// * `file` - zero-based file restricted to the king and adjacent files
///
/// # Returns
///
/// Smallest positive rank distance on the file, or `None` when absent.
#[cfg(test)]
fn nearest_forward_pawn_distance(
    pawns: u64,
    king_color: Color,
    king: Square,
    file: u8,
) -> Option<i32> {
    // Bit indices run from rank eight to rank one. Exclude the whole
    // king rank, including the squares on the two neighbouring files.
    let rank_start = 1_u64 << (king.row() * 8);
    let lower = rank_start - 1;
    let forward = match king_color {
        Color::White => lower,
        Color::Black => !(lower | (0xff * rank_start)),
    };
    let candidates = pawns & file_mask(file) & forward;
    if candidates == 0 {
        return None;
    }
    let nearest_index = match king_color {
        Color::White => u64::BITS - 1 - candidates.leading_zeros(),
        Color::Black => candidates.trailing_zeros(),
    };
    i32::try_from((nearest_index / 8).abs_diff(u32::from(king.row()))).ok()
}

/// Pawn cover on the king's file and its neighbours. Byte n of `filled`
/// marks files with a pawn at most n + 1 ranks ahead, for n in 0..4.
struct PawnCover {
    files: u64,
    filled: u64,
}

impl PawnCover {
    fn new(pawns: u64, color: Color, king: Square) -> Self {
        // Orient both sides toward higher bit indices. Discard the king
        // rank separately so even a king on the last rank shifts by < 64.
        let (pawns, row) = match color {
            Color::White => (pawns.swap_bytes(), 7 - king.row()),
            Color::Black => (pawns, king.row()),
        };
        let forward = (pawns >> 8) >> (row * 8);
        let pair = forward | (forward << 8);
        let files = ((0b111_u64 << king.file()) >> 1) & 0xff;
        let filled = (pair | (pair << 16)) & (files * 0x0101_0101);
        Self { files, filled }
    }

    /// A file whose nearest pawn is d ranks ahead has 5 - d bits set.
    /// On each covered file the remaining d - 1 bits count exposed ranks.
    fn exposure(&self) -> (i32, i32) {
        let covered = bit_count(self.filled >> 24);
        (
            bit_count(self.files) - covered,
            4 * covered - bit_count(self.filled),
        )
    }
}

/// Missing files and advanced shelter steps within four ranks of the king.
fn king_pawn_cover_features(position: &Position, king_color: Color, king: Square) -> (i32, i32) {
    let own_pawns = position.piece_bitboard(Piece::new(king_color, PieceKind::Pawn));
    PawnCover::new(own_pawns, king_color, king).exposure()
}

/// Sum the research pawn-storm contribution, `5 - distance` for the nearest
/// enemy pawn within four ranks on each of the king's flank files.
#[cfg(any(test, janus_research_tools))]
fn king_storm_proximity(position: &Position, king_color: Color) -> i32 {
    let king = position.king_square(king_color);
    let enemy_pawns = position.piece_bitboard(Piece::new(king_color.opposite(), PieceKind::Pawn));
    bit_count(PawnCover::new(enemy_pawns, king_color, king).filled)
}

/// Used for scoring king danger with the gate and clamp applied per defender.
///
/// The promoted STR-280 scorer gathers both kings into one signed feature
/// vector, tests the *net* safe-check counts for zero, and clamps the combined
/// White-minus-Black term once. Equal checking chances on both sides therefore
/// cancel before the gate, and a read-only audit of the 104,033-position
/// development cohort found 53,451 positions with a zero aggregate check vector
/// but nonzero suppressed shelter or pressure context. This flavour instead
/// builds one unsigned feature record per defended king, converts and clamps
/// each independently with the same fitted coefficients, and only then
/// subtracts the two results. No coefficient is refitted: the contrast isolates
/// where the gate and clamp are applied.
///
/// # Arguments
///
/// * `position` - position holding the kings
/// * `attacks` - rich attack maps for both colors
/// * `phase` - tapering phase in `0..=MAX_PHASE`
///
/// # Returns
///
/// White-relative king-pressure term in centipawns.
#[cfg(test)]
pub(super) fn per_king_danger_pressure(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
) -> i32 {
    let mut score = 0;
    for king_color in [Color::White, Color::Black] {
        let defender_features = king_danger_features_for(position, attacks, phase, king_color, 1);
        score -= color_sign(king_color) * king_danger_candidate_pressure(defender_features);
    }
    score
}

/// Used for building one king's danger features at a caller-chosen sign.
///
/// Passing `danger_sign = 1` yields the unsigned record the per-king flavour
/// converts independently; the aggregate flavour passes the defender's own
/// `-color_sign` and accumulates.
///
/// # Arguments
///
/// * `position` - position holding the kings
/// * `attacks` - rich attack maps for both colors
/// * `phase` - tapering phase in `0..=MAX_PHASE`
/// * `king_color` - defending king's color
/// * `danger_sign` - sign applied to every extracted feature
///
/// # Returns
///
/// One defended king's contribution to the danger feature vector.
#[cfg(test)]
fn king_danger_features_for(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
    king_color: Color,
    danger_sign: i32,
) -> KingDangerFeatures {
    let mut features = KingDangerFeatures {
        phase,
        ..KingDangerFeatures::default()
    };
    let king = position.king_square(king_color);
    let attacker = king_color.opposite();
    let queen_scale = if position.piece_bitboard(Piece::new(attacker, PieceKind::Queen)) == 0 {
        KING_QUEENLESS_PRESSURE_PERCENT
    } else {
        100
    };
    let checks = safe_check_destinations(position, attacks, king_color, king);
    features.safe_knight_checks_x100 = danger_sign * queen_scale * checks[0];
    features.safe_bishop_checks_x100 = danger_sign * queen_scale * checks[1];
    features.safe_rook_checks_x100 = danger_sign * queen_scale * checks[2];
    features.safe_queen_checks_x100 = danger_sign * queen_scale * checks[3];
    let (missing, advanced) = king_pawn_cover_features(position, king_color, king);
    features.missing_shelter_files = danger_sign * missing;
    features.advanced_shelter_steps = danger_sign * advanced;

    let raw = side_king_pressure(
        position,
        attacks,
        king_color,
        king,
        queen_scale,
        &Release,
        &mut NoTrace,
    );
    let gated_pressure = raw * queen_scale / 100;
    let mut released_pressure = gated_pressure * phase / MAX_PHASE;
    if position.in_check(king_color) {
        released_pressure += *Release.king_check_penalty();
    }
    features.current_pressure = danger_sign * released_pressure;

    let gated = i64::from(gated_pressure.max(0));
    features.pressure_squared_over_256 =
        saturating_feature_i32(i64::from(danger_sign) * gated * gated / 256);
    features
}

/// Inputs consumed by the released STR-280 correction.
#[derive(Default)]
struct KingDangerScore {
    current_pressure: i32,
    safe_checks: [i32; 4],
    missing_shelter_files: i32,
    advanced_shelter_steps: i32,
    pressure_squared_over_256: i32,
}

/// Return the scored and pre-correction king pressure, tracing the linear
/// coefficients for the latter if the caller supplies a tracing sink.
pub(super) fn released_king_pressure(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
    trace: &mut impl Trace,
) -> (i32, i32) {
    let features = collect_king_danger::<false>(position, attacks, phase, trace);
    (
        score_king_danger(&features, phase),
        features.current_pressure,
    )
}

/// Collect signed safe checks and base pressure. The release gate tests the
/// net four-kind safe-check vector across both kings. Keep the base pressure
/// and its trace even when the gate closes. The research extractor always
/// needs the shelter and squared-pressure context to label those positions.
fn collect_king_danger<const INCLUDE_INACTIVE_CONTEXT: bool>(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
    trace: &mut impl Trace,
) -> KingDangerScore {
    let mut features = KingDangerScore::default();
    let mut gated_pressures = [0; 2];
    for king_color in [Color::White, Color::Black] {
        let king = position.king_square(king_color);
        let attacker = king_color.opposite();
        let danger_sign = -color_sign(king_color);
        let queen_scale = queen_pressure_scale(position, attacker);
        let checks = safe_check_destinations(position, attacks, king_color, king);
        for (net, count) in features.safe_checks.iter_mut().zip(checks) {
            *net += danger_sign * queen_scale * count;
        }

        let raw = side_king_pressure(
            position,
            attacks,
            king_color,
            king,
            queen_scale,
            &Release,
            trace,
        );
        let gated_pressure = raw * queen_scale / 100;
        let mut released_pressure = gated_pressure * phase / MAX_PHASE;
        // The enemy attack union includes every piece family that can give
        // check. See `attack_union_agrees_with_in_check`.
        if attacks.attacks(king, attacker) {
            released_pressure += *Release.king_check_penalty();
            trace.flat(slot::KING_CHECK_PENALTY, f64::from(danger_sign));
        }
        features.current_pressure += danger_sign * released_pressure;
        gated_pressures[king_color.index()] = gated_pressure;
    }
    if !INCLUDE_INACTIVE_CONTEXT && features.safe_checks == [0; 4] {
        return features;
    }

    let mut squared = 0_i64;
    for king_color in [Color::White, Color::Black] {
        let danger_sign = -color_sign(king_color);
        let (missing, advanced) =
            king_pawn_cover_features(position, king_color, position.king_square(king_color));
        features.missing_shelter_files += danger_sign * missing;
        features.advanced_shelter_steps += danger_sign * advanced;
        let gated = i64::from(gated_pressures[king_color.index()].max(0));
        squared += i64::from(danger_sign) * gated * gated / 256;
    }
    features.pressure_squared_over_256 = saturating_feature_i32(squared);
    features
}

/// Extract the complete white-relative STR-280 research vector, including
/// storm proximity and the context of positions where safe checks cancel.
#[cfg(any(test, janus_research_tools))]
pub(super) fn king_danger_features(
    position: &Position,
    attacks: &AttackMaps,
    phase: i32,
) -> KingDangerFeatures {
    let features = collect_king_danger::<true>(position, attacks, phase, &mut NoTrace);
    let [knight, bishop, rook, queen] = features.safe_checks;
    KingDangerFeatures {
        current_pressure: features.current_pressure,
        safe_knight_checks_x100: knight,
        safe_bishop_checks_x100: bishop,
        safe_rook_checks_x100: rook,
        safe_queen_checks_x100: queen,
        missing_shelter_files: features.missing_shelter_files,
        advanced_shelter_steps: features.advanced_shelter_steps,
        pawn_storm_proximity: king_storm_proximity(position, Color::Black)
            - king_storm_proximity(position, Color::White),
        pressure_squared_over_256: features.pressure_squared_over_256,
        phase,
    }
}

/// Score a supplied research record for the historical per-king tests.
#[cfg(test)]
pub(super) fn king_danger_candidate_pressure(features: KingDangerFeatures) -> i32 {
    score_king_danger(
        &KingDangerScore {
            current_pressure: features.current_pressure,
            safe_checks: [
                features.safe_knight_checks_x100,
                features.safe_bishop_checks_x100,
                features.safe_rook_checks_x100,
                features.safe_queen_checks_x100,
            ],
            missing_shelter_files: features.missing_shelter_files,
            advanced_shelter_steps: features.advanced_shelter_steps,
            pressure_squared_over_256: features.pressure_squared_over_256,
        },
        features.phase,
    )
}

/// Used for applying the five-fold STR-280 integer king-danger vector.
///
/// The candidate activates only when the signed safe-check feature vector is
/// nonzero. This is the predeclared correction to the first global fit, whose
/// 94% activation violated the experiment's capacity gate. All additions are
/// phase tapered and the complete term is clamped before it rejoins the
/// breakdown.
///
fn score_king_danger(features: &KingDangerScore, phase: i32) -> i32 {
    if features.safe_checks == [0; 4] {
        return features.current_pressure;
    }

    let current_delta = rounded_feature_division(
        i64::from(features.current_pressure) * i64::from(KING_DANGER_CURRENT_DELTA_PERCENT),
        100,
    );
    let safe_numerator = features
        .safe_checks
        .iter()
        .zip(KING_DANGER_SAFE_CHECK)
        .map(|(count, weight)| i64::from(*count) * i64::from(weight))
        .sum::<i64>()
        * i64::from(phase);
    let safe_delta = rounded_feature_division(safe_numerator, 100 * i64::from(MAX_PHASE));
    let context_numerator = (i64::from(features.missing_shelter_files)
        * i64::from(KING_DANGER_MISSING_SHELTER)
        + i64::from(features.advanced_shelter_steps) * i64::from(KING_DANGER_ADVANCED_SHELTER)
        + i64::from(features.pressure_squared_over_256) * i64::from(KING_DANGER_PRESSURE_SQUARED))
        * i64::from(phase);
    let context_delta = rounded_feature_division(context_numerator, i64::from(MAX_PHASE));
    features
        .current_pressure
        .saturating_add(current_delta)
        .saturating_add(safe_delta)
        .saturating_add(context_delta)
        .clamp(-KING_DANGER_TERM_LIMIT, KING_DANGER_TERM_LIMIT)
}

#[cfg(test)]
/// Used for the frozen STR-280 correction over the released linear
/// king-pressure family.
///
/// The promoted scorer is non-linear in the tunable king parameters: it gates
/// on a signed safe-check vector, rescales current pressure by a rounded
/// percentage, adds a squared-pressure interaction, and clamps the sum. The
/// parameterized twin and the sparse linear model therefore keep the released
/// linear pressure family and add this position-local difference as a frozen
/// constant. It is deliberately evaluated at the released attack maps rather
/// than at a caller's perturbed parameters, so the constant stays independent
/// of the tuned vector and cannot be misread as a linear coefficient.
///
/// # Arguments
///
/// * `position` - position to evaluate
///
/// # Panics
///
/// Panics only on internal bit-index conversions that cannot fail for a valid
/// position.
///
/// # Returns
///
/// White-relative `promoted - released` king-pressure difference in
/// centipawns, and exactly zero wherever the promoted gate is inactive.
pub(crate) fn king_danger_promoted_delta(position: &Position) -> i32 {
    let phase = game_phase(position);
    let attacks = AttackMaps::build(position);
    let (pressure, base) = released_king_pressure(position, &attacks, phase, &mut NoTrace);
    pressure.saturating_sub(base)
}

/// Used for penalizing a king that sits on open lines.
///
/// Treating the king as a queen and counting its reach measures how exposed it
/// is to sliders — a king behind an intact pawn shield reaches few squares, a
/// king on an open board reaches many. Janus scores shelter and storm by pawn
/// geometry but has no term for line exposure itself, which is one of the two
/// king-safety inputs the strong references carry and this evaluator lacks.
///
/// # Arguments
///
/// * `position` - position supplying kings and occupancy
/// * `phase` - tapering phase in `0..=MAX_PHASE`
/// * `weight` - untapered `(middlegame, endgame)` centipawns per reached square
///
/// # Returns
///
/// White-relative penalty in centipawns, negative for the exposed side.
#[cfg(test)]
pub(super) fn king_line_exposure_term(position: &Position, phase: i32, weight: (i32, i32)) -> i32 {
    if weight.0 == 0 && weight.1 == 0 {
        return 0;
    }
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let king = position.king_square(color);
        // The king's own reach as though it were a queen: more squares means
        // more slider lines pointing at it.
        let reach = position.attacks_for_piece(king, Piece::new(color, PieceKind::Queen));
        let open = bit_count(reach & !position.color_occupancy(color));
        score -= color_sign(color) * tapered_score(weight.0 * open, weight.1 * open, phase);
    }
    score
}

// Test fixtures fail immediately when a literal FEN is invalid.
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Enumerate every subset of the four ranks on the king's three files,
    /// clipped to the board. Pawns everywhere else must make no difference.
    #[test]
    fn pawn_cover_matches_every_local_pawn_pattern() {
        for king in Square::in_bitboard(u64::MAX) {
            for color in [Color::White, Color::Black] {
                let files = king.file().saturating_sub(1)..=(king.file() + 1).min(7);
                let mut window = 0_u64;
                for square in Square::in_bitboard(u64::MAX) {
                    let distance = if color == Color::White {
                        square.rank().saturating_sub(king.rank())
                    } else {
                        king.rank().saturating_sub(square.rank())
                    };
                    if files.contains(&square.file()) && (1..=4).contains(&distance) {
                        window |= square.bit();
                    }
                }
                let mut subset = window;
                loop {
                    let (mut missing, mut advanced, mut storm, mut sheltered) = (0, 0, 0, 0);
                    for file in files.clone() {
                        if let Some(d) = nearest_forward_pawn_distance(subset, color, king, file) {
                            advanced += d - 1;
                            storm += 5 - d;
                            sheltered += i32::from(d <= 3);
                        } else {
                            missing += 1;
                        }
                    }
                    for pawns in [subset, subset | !window] {
                        let cover = PawnCover::new(pawns, color, king);
                        assert_eq!(
                            (
                                cover.exposure(),
                                bit_count(cover.filled),
                                sheltered_files(pawns, color, king)
                            ),
                            ((missing, advanced), storm, sheltered),
                            "{color:?} {king:?} {pawns:#018x}"
                        );
                    }
                    if subset == 0 {
                        break;
                    }
                    subset = (subset - 1) & window;
                }
            }
        }
    }

    #[test]
    fn forward_pawn_distance_matches_rank_scan() {
        for king in Square::in_bitboard(u64::MAX) {
            for file in 0..8 {
                for occupied_rows in 0_u16..=255 {
                    let mut pawns = 0x2442_2442_2442_2442 & !file_mask(file);
                    for row in 0..8 {
                        if occupied_rows & (1 << row) != 0 {
                            pawns |= 1 << (row * 8 + file);
                        }
                    }

                    for color in [Color::White, Color::Black] {
                        let direction = if color == Color::White { -1 } else { 1 };
                        let expected = (1..8).find(|distance| {
                            let row = i32::from(king.row()) + direction * distance;
                            (0..8).contains(&row) && pawns & (1 << (row * 8 + i32::from(file))) != 0
                        });
                        assert_eq!(
                            nearest_forward_pawn_distance(pawns, color, king, file),
                            expected,
                            "{king:?} {color:?} file {file} pawns {pawns:#018x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cancelling_safe_checks_skip_release_context_and_keep_research_labels() {
        let position = Position::from_fen("6k1/8/8/6n1/6N1/8/5P2/6K1 w - - 0 1").unwrap();
        let phase = game_phase(&position);
        let attacks = AttackMaps::build(&position);
        for color in [Color::White, Color::Black] {
            assert_eq!(
                safe_check_destinations(&position, &attacks, color, position.king_square(color)),
                [2, 0, 0, 0]
            );
        }
        let released = collect_king_danger::<false>(&position, &attacks, phase, &mut NoTrace);
        assert_eq!(released.safe_checks, [0; 4]);
        assert_eq!(released.missing_shelter_files, 0);
        assert_eq!(released.advanced_shelter_steps, 0);
        assert_eq!(released.pressure_squared_over_256, 0);
        let research = king_danger_features(&position, &attacks, phase);
        assert_eq!(research.missing_shelter_files, 1);
        assert_eq!(released.current_pressure, research.current_pressure);
        assert_eq!(
            released_king_pressure(&position, &attacks, phase, &mut NoTrace),
            (research.current_pressure, research.current_pressure)
        );
    }
}
