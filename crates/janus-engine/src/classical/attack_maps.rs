//! The position-wide attack and mobility accumulators of the classical
//! evaluation.
//!
//! [`AttackMaps`] is built once per evaluation and read by the threat, king
//! pressure and activity terms, so the attack sets are computed a single time
//! however many terms consume them.

// Production code in this file has no panicking unwrap or expect; tests keep theirs.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::geometry::bit_count;
use super::pieces::{outpost_mask, piece_activity, score_mobility};
use super::trace::{NoTrace, Trace};
use super::weights::{Release, Weights};
use super::{FILE_A, FILE_H};
use janus_core::{Color, Piece, PieceKind, Position, Square};

/// Position-wide geometric attacks and Java-compatible safe mobility totals.
///
/// Built once per evaluation by [`AttackMaps::build`]. Every per-color array
/// is indexed by [`Color::index`]. The rich attack-state accumulators
/// (attacked-twice, king-zone, and activity slices) are only populated when
/// the rich flavor is requested.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct AttackMaps {
    /// Used for storing the union of attacks for each color and piece kind.
    ///
    /// The inner array is indexed by [`PieceKind::index`].
    pub(super) by_kind: [[u64; 6]; 2],
    /// Used for storing the union of every attacked square for each color.
    pub(super) all: [u64; 2],
    /// Used for storing squares attacked by at least two pieces of each
    /// color.
    ///
    /// Only populated when the rich attack state is enabled.
    pub(super) attacked_twice: [u64; 2],
    /// Used for storing the king square plus adjacent squares for each color.
    ///
    /// Only populated when the rich attack state is enabled; empty when a
    /// color has no king on the board.
    pub(super) king_zone: [u64; 2],
    /// Used for storing every pawn-backed outpost square for each color.
    ///
    /// The set depends only on the two pawn-attack unions, which are complete
    /// before any piece is scanned and cannot change afterwards — the piece
    /// loop scans Knight through King and never touches `by_kind[_][Pawn]`.
    /// [`piece_activity`] therefore reads the square set instead of rebuilding
    /// it for every minor that misses its own outpost test.
    ///
    /// Only populated when the rich attack state is enabled.
    pub(super) outposts: [u64; 2],
    /// Used for counting pieces reaching the enemy king zone for each
    /// attacker color.
    pub(super) king_attackers: [i32; 2],
    /// Used for accumulating piece-weighted pressure reaching the enemy king
    /// zone.
    ///
    /// Each attacker adds its [`Weights::king_attack_weight`] entry.
    pub(super) king_attacker_weight: [i32; 2],
    /// Used for counting distinct per-piece hits into the enemy king zone.
    pub(super) king_ring_hits: [i32; 2],
    /// Used for accumulating the middlegame safe-mobility score for each
    /// color.
    pub(super) mobility_mg: [i32; 2],
    /// Used for accumulating the endgame safe-mobility score for each color.
    pub(super) mobility_eg: [i32; 2],
    /// Used for accumulating the middlegame piece-activity score for each
    /// color.
    ///
    /// Only populated when the rich attack state is enabled.
    pub(super) activity_mg: [i32; 2],
    /// Used for accumulating the endgame piece-activity score for each color.
    ///
    /// Only populated when the rich attack state is enabled.
    pub(super) activity_eg: [i32; 2],
}

impl AttackMaps {
    /// Build both colours' released attack unions, activity and mobility totals.
    pub(super) fn build(position: &Position) -> Self {
        Self::build_with_mobility::<false>(position, true)
    }

    /// Used for building attack maps with one compile-time mobility-table
    /// flavor.
    ///
    /// Keeping the table choice const-generic lets the optimizer produce the
    /// same scan and lookup shape for release and STR-297. The public engine
    /// path uses the released tables. Standalone attack queries have no
    /// piece-placement work to do.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose attacks are collected
    /// * `rich_attack_state` - whether to also fill the rich attack-state
    ///   accumulators
    ///
    /// # Returns
    ///
    /// Fully populated attack maps for the selected table flavor.
    pub(super) fn build_with_mobility<const CANDIDATE_MOBILITY: bool>(
        position: &Position,
        rich_attack_state: bool,
    ) -> Self {
        Self::build_with::<CANDIDATE_MOBILITY, _, _>(
            position,
            rich_attack_state,
            &Release,
            &mut NoTrace,
            |_, _, _| {},
        )
    }

    /// Collect geometric attacks and visit each knight, bishop, rook and
    /// queen for placement, even when it has zero mobility.
    pub(super) fn build_with<const CANDIDATE_MOBILITY: bool, W: Weights, T: Trace>(
        position: &Position,
        rich_attack_state: bool,
        weights: &W,
        trace: &mut T,
        mut place: impl FnMut(Piece, Square, &mut T),
    ) -> Self {
        let mut maps = Self::default();

        // Save both king attack sets before counting pressure on either
        // king. Add each set to the attack union last, in normal scan order.
        let mut king_attacks = [0; 2];
        for color in [Color::White, Color::Black] {
            let king = position.king_square(color);
            let attacks = position.attacks_for_piece(king, Piece::new(color, PieceKind::King));
            king_attacks[color.index()] = attacks;
            if rich_attack_state {
                maps.king_zone[color.index()] = king.bit() | attacks;
            }
        }

        // Both pawn maps must exist before forming either mobility area.
        for color in [Color::White, Color::Black] {
            // Both diagonals of every pawn in a few shifts, proven identical to
            // the per-piece scan by `bulk_pawn_scan_matches_the_per_pawn_scan`.
            let pawns = position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
            maps.scan_pawn_bits(pawns, color, rich_attack_state, weights, trace);
        }

        if rich_attack_state {
            // Both pawn unions are final here and the piece loop below never
            // writes them again, so one fill per color replaces one rebuild per
            // minor that misses its own outpost square.
            for color in [Color::White, Color::Black] {
                maps.outposts[color.index()] = outpost_mask(
                    color,
                    maps.by_kind[color.index()][PieceKind::Pawn.index()],
                    maps.by_kind[color.opposite().index()][PieceKind::Pawn.index()],
                );
            }
        }

        for color in [Color::White, Color::Black] {
            let enemy = color.opposite();
            let enemy_king = position.piece_bitboard(Piece::new(enemy, PieceKind::King));
            let enemy_pawn_attacks = maps.by_kind[enemy.index()][PieceKind::Pawn.index()];
            let mobility_area =
                !(position.color_occupancy(color) | enemy_king | enemy_pawn_attacks);
            // Keep each kind constant through attack generation and scoring.
            let mut scan = |kind| {
                maps.scan_kind::<CANDIDATE_MOBILITY, _, _>(
                    position,
                    color,
                    kind,
                    mobility_area,
                    rich_attack_state,
                    weights,
                    trace,
                    &mut place,
                );
            };
            scan(PieceKind::Knight);
            scan(PieceKind::Bishop);
            scan(PieceKind::Rook);
            scan(PieceKind::Queen);
            maps.add(
                color,
                PieceKind::King,
                king_attacks[color.index()],
                rich_attack_state,
            );
        }
        maps
    }

    /// Used for adding every attack from `kind` and scoring its destinations
    /// in `mobility_area`.
    ///
    /// Each piece of the kind is scanned individually so attacked-twice
    /// tracking, safe-mobility scores, per-piece activity, and king-zone
    /// attacker counts all observe one attack source at a time. Pawns and
    /// kings contribute attacks but no mobility or activity; kings are also
    /// excluded from king-zone attacker accounting.
    ///
    /// # Arguments
    ///
    /// * `position` - position whose pieces are scanned
    /// * `color` - color owning the scanned pieces
    /// * `kind` - piece kind to scan
    /// * `mobility_area` - squares that count toward safe mobility
    /// * `rich_attack_state` - whether to fill the rich attack-state
    ///   accumulators
    /// * `place` - placement visitor sharing the current coefficient trace
    #[allow(clippy::too_many_arguments)]
    // The per-kind scan consumes the precomputed mobility area.
    // With plain inline the release compiler kept one shared loop and
    // dispatched on piece kind for every attack and placement lookup.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn scan_kind<const CANDIDATE_MOBILITY: bool, W: Weights, T: Trace>(
        &mut self,
        position: &Position,
        color: Color,
        kind: PieceKind,
        mobility_area: u64,
        rich_attack_state: bool,
        weights: &W,
        trace: &mut T,
        place: &mut impl FnMut(Piece, Square, &mut T),
    ) {
        let piece = Piece::new(color, kind);
        let pieces = position.piece_bitboard(piece);
        for square in Square::in_bitboard(pieces) {
            place(piece, square, trace);
            let attacks = position.attacks_for_piece(square, piece);
            self.add(color, kind, attacks, rich_attack_state);
            let mobility = usize::from(Square::count_in(attacks & mobility_area));
            let (middle, ending) =
                score_mobility::<CANDIDATE_MOBILITY, _, _>(kind, mobility, weights, trace, color);
            self.mobility_mg[color.index()] += middle;
            self.mobility_eg[color.index()] += ending;
            if rich_attack_state {
                let (middle_activity, ending_activity) = piece_activity(
                    position, color, kind, square, mobility, attacks, self, weights, trace,
                );
                self.activity_mg[color.index()] += middle_activity;
                self.activity_eg[color.index()] += ending_activity;
                let enemy = color.opposite();
                let king_hits = attacks & self.king_zone[enemy.index()];
                // Count this piece once and every square it reaches in the ring.
                let attacker = i32::from(king_hits != 0);
                self.king_attackers[color.index()] += attacker;
                self.king_attacker_weight[color.index()] +=
                    attacker * weights.king_attack_weight()[kind.index()];
                self.king_ring_hits[color.index()] += bit_count(king_hits);
                if T::ENABLED && attacker != 0 {
                    trace.king_attack(color, kind, 1);
                }
            }
        }
    }

    /// Exercise the bulk pawn accumulation with synthetic pawn sets.
    #[cfg(test)]
    pub(super) fn scan_pawns_from(&mut self, pawns: u64, color: Color, rich_attack_state: bool) {
        self.scan_pawn_bits(pawns, color, rich_attack_state, &Release, &mut NoTrace);
    }

    /// Used for adding every pawn attack of one colour in a handful of shifts.
    ///
    /// Both pawn attack diagonals use whole-bitboard shifts, so this work
    /// takes a fixed number of operations regardless of the pawn count.
    ///
    /// EXACTNESS RESTS ON SCAN ORDER. Pawns are scanned before any other kind,
    /// so `all[colour]` is empty on entry and a square is attacked twice
    /// exactly when BOTH diagonals reach it -- which is `left & right`. A pawn
    /// can never attack the same square twice, so no other case exists.
    ///
    /// # Arguments
    ///
    /// * `pawns` - pawn bitboard for `color`
    /// * `color` - colour whose pawns are added
    /// * `rich_attack_state` - whether attacked-twice and king-zone
    ///   accounting are maintained
    fn scan_pawn_bits(
        &mut self,
        pawns: u64,
        color: Color,
        rich_attack_state: bool,
        weights: &impl Weights,
        trace: &mut impl Trace,
    ) {
        // Same shifts the pre-existing `pawn_attack_mask` uses, kept split
        // because attacked-twice needs the two diagonals separately.
        let (left, right) = if color == Color::White {
            ((pawns & !FILE_A) >> 9, (pawns & !FILE_H) >> 7)
        } else {
            ((pawns & !FILE_A) << 7, (pawns & !FILE_H) << 9)
        };
        let attacks = left | right;
        if rich_attack_state {
            self.attacked_twice[color.index()] |=
                (self.all[color.index()] & attacks) | (left & right);
        }
        self.by_kind[color.index()][PieceKind::Pawn.index()] |= attacks;
        self.all[color.index()] |= attacks;

        if rich_attack_state {
            let enemy = color.opposite();
            let zone = self.king_zone[enemy.index()];
            if zone != 0 {
                // Reverse the two diagonals to find which pawns reach the zone,
                // so the per-pawn attacker count survives the bulk rewrite.
                let reverse = if color == Color::White {
                    ((zone & !FILE_H) << 9) | ((zone & !FILE_A) << 7)
                } else {
                    ((zone & !FILE_H) >> 7) | ((zone & !FILE_A) >> 9)
                };
                let attackers = bit_count(pawns & reverse);
                if attackers > 0 {
                    self.king_attackers[color.index()] += attackers;
                    self.king_attacker_weight[color.index()] +=
                        attackers * weights.king_attack_weight()[PieceKind::Pawn.index()];
                    trace.king_attack(color, PieceKind::Pawn, attackers);
                    self.king_ring_hits[color.index()] +=
                        bit_count(left & zone) + bit_count(right & zone);
                }
            }
        }
    }

    /// Used for merging one piece's attack bitboard into its kind and color
    /// unions.
    ///
    /// When the rich attack state is enabled, squares already covered by the
    /// color are first recorded as attacked twice.
    ///
    /// # Arguments
    ///
    /// * `color` - color owning the attacking piece
    /// * `kind` - kind of the attacking piece
    /// * `attacks` - attack bitboard of the single piece
    /// * `rich_attack_state` - whether to track attacked-twice squares
    pub(super) fn add(
        &mut self,
        color: Color,
        kind: PieceKind,
        attacks: u64,
        rich_attack_state: bool,
    ) {
        if rich_attack_state {
            self.attacked_twice[color.index()] |= self.all[color.index()] & attacks;
        }
        self.by_kind[color.index()][kind.index()] |= attacks;
        self.all[color.index()] |= attacks;
    }

    /// Used for querying whether `square` is geometrically attacked by `by`.
    ///
    /// # Arguments
    ///
    /// * `square` - square to test
    /// * `by` - attacking color
    ///
    /// # Returns
    ///
    /// `true` when the color's attack union covers the square.
    pub(super) fn attacks(&self, square: Square, by: Color) -> bool {
        self.all[by.index()] & square.bit() != 0
    }
}
