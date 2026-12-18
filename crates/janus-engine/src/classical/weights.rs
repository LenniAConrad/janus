//! Authoritative release weights and their stable offline vector layout.

/// Emit all tunable weights in flat slot order for a release or tuning consumer.
///
/// The descriptor site strings are stable labels in existing tuner reports.
/// Placement delta data is supplied by the caller for macro hygiene.
macro_rules! classical_parameters {
    ($consumer:ident, $placement_delta:path) => {
        $consumer! {
            /// Used for the base centipawn material values, pawn through queen.
            ///
            /// Shadows the first five entries of `MATERIAL`; the king entry stays a
            /// structural zero.
            pub material: [i32; 5] = [99, 359, 388, 608, 1221], MATERIAL, "const MATERIAL (entry per PieceKind, king stays 0)";
            /// Used for the pawn middlegame advance multiplier (`advance * 4`).
            pub pawn_advance_mg: i32 = 4, PAWN_ADVANCE_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the pawn middlegame centralization multiplier (`center * -2`).
            pub pawn_center_mg: i32 = -2, PAWN_CENTER_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the pawn endgame advance multiplier (`advance * 10`).
            pub pawn_advance_eg: i32 = 10, PAWN_ADVANCE_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the pawn endgame centralization multiplier (`center * -2`).
            pub pawn_center_eg: i32 = -2, PAWN_CENTER_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the knight middlegame centralization multiplier
            /// (`center * 5`).
            pub knight_center_mg: i32 = 5, KNIGHT_CENTER_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the knight endgame centralization multiplier (`center * 3`).
            pub knight_center_eg: i32 = 3, KNIGHT_CENTER_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the single-edge knight placement penalty (`10`).
            pub knight_edge_penalty_mg: i32 = 10, KNIGHT_EDGE_PENALTY_MG, "fn edge_penalty single-edge literal";
            /// Used for the corner knight placement penalty (`24`).
            pub knight_corner_penalty_mg: i32 = 24, KNIGHT_CORNER_PENALTY_MG, "fn edge_penalty corner literal";
            /// Used for the bishop middlegame centralization multiplier
            /// (`center * 4`).
            pub bishop_center_mg: i32 = 4, BISHOP_CENTER_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the bishop middlegame advance multiplier (`advance * -1`).
            pub bishop_advance_mg: i32 = -1, BISHOP_ADVANCE_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the bishop endgame centralization multiplier (`center * 2`).
            pub bishop_center_eg: i32 = 2, BISHOP_CENTER_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the rook middlegame advance multiplier (`advance * 2`).
            pub rook_advance_mg: i32 = 2, ROOK_ADVANCE_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the rook endgame centralization multiplier (`center * 1`).
            pub rook_center_eg: i32 = 1, ROOK_CENTER_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the rook endgame advance multiplier (`advance * 2`).
            pub rook_advance_eg: i32 = 2, ROOK_ADVANCE_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the queen middlegame centralization multiplier
            /// (`center * 5`).
            pub queen_center_mg: i32 = 5, QUEEN_CENTER_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the queen endgame centralization multiplier (`center * 3`).
            pub queen_center_eg: i32 = 3, QUEEN_CENTER_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the king middlegame centralization multiplier, applied
            /// negatively (`-center * 8`).
            pub king_center_mg: i32 = 8, KING_CENTER_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the king middlegame advance multiplier, applied negatively
            /// (`- advance * 1`).
            pub king_advance_mg: i32 = 1, KING_ADVANCE_MG, "fn tapered_piece_square formula multiplier";
            /// Used for the king endgame centralization multiplier (`center * 7`).
            pub king_center_eg: i32 = 7, KING_CENTER_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the king endgame advance multiplier (`advance * 3`).
            pub king_advance_eg: i32 = 3, KING_ADVANCE_EG, "fn tapered_piece_square formula multiplier";
            /// Used for the middlegame knight safe-mobility table.
            pub knight_mobility_mg: [i32; 9] = [-16, -10, 1, 4, 8, 13, 10, 13, 14], KNIGHT_MOBILITY_MG, "const KNIGHT_MOBILITY_MG";
            /// Used for the endgame knight safe-mobility table.
            pub knight_mobility_eg: [i32; 9] = [-23, -18, -7, -2, 6, 10, 18, 9, 9], KNIGHT_MOBILITY_EG, "const KNIGHT_MOBILITY_EG";
            /// Used for the middlegame bishop safe-mobility table.
            pub bishop_mobility_mg: [i32; 14] = [-17, -4, 1, 12, 12, 11, 16, 21, 23, 28, 31, 33, 35, 34], BISHOP_MOBILITY_MG, "const BISHOP_MOBILITY_MG";
            /// Used for the endgame bishop safe-mobility table.
            pub bishop_mobility_eg: [i32; 14] = [-18, -10, 0, 6, 12, 22, 25, 28, 37, 39, 39, 39, 42, 40], BISHOP_MOBILITY_EG, "const BISHOP_MOBILITY_EG";
            /// Used for the middlegame rook safe-mobility table.
            pub rook_mobility_mg: [i32; 15] = [-15, -8, -2, 2, 6, 9, 13, 14, 19, 19, 25, 27, 29, 32, 31], ROOK_MOBILITY_MG, "const ROOK_MOBILITY_MG";
            /// Used for the endgame rook safe-mobility table.
            pub rook_mobility_eg: [i32; 15] = [-23, -9, -4, 7, 14, 26, 28, 41, 44, 49, 47, 53, 59, 57, 49], ROOK_MOBILITY_EG, "const ROOK_MOBILITY_EG";
            /// Used for the middlegame queen safe-mobility table.
            pub queen_mobility_mg: [i32; 28] = [
                -9, -3, 0, -1, 4, 4, 9, 8, 14, 14, 18, 22, 20, 24, 24, 23, 24, 24, 25, 27, 27, 29,
                29, 28, 30, 30, 33, 33,
            ], QUEEN_MOBILITY_MG, "const QUEEN_MOBILITY_MG";
            /// Used for the endgame queen safe-mobility table.
            pub queen_mobility_eg: [i32; 28] = [
                -13, -8, -4, 1, 5, 10, 14, 17, 22, 26, 29, 35, 42, 40, 44, 49, 50, 52, 56, 56, 61,
                62, 64, 68, 64, 67, 74, 75,
            ], QUEEN_MOBILITY_EG, "const QUEEN_MOBILITY_EG";
            /// Used for the per-extra-pawn doubled-pawn penalty (`12`).
            pub doubled_pawn_penalty: i32 = 12, DOUBLED_PAWN_PENALTY, "fn pawn_structure doubled literal 12";
            /// Used for the per-pawn isolated-pawn penalty (`12`).
            pub isolated_pawn_penalty: i32 = 12, ISOLATED_PAWN_PENALTY, "fn pawn_structure isolated literal 10";
            /// Used for the flat passed-pawn base bonus (`6`); the quadratic
            /// `5 * advance^2` interior stays constant in stage 1.
            pub passed_pawn_base: i32 = 6, PASSED_PAWN_BASE, "fn pawn_structure passed base literal 10";
            /// Used for the bishop-pair bonus (`41`).
            pub bishop_pair: i32 = 41, BISHOP_PAIR, "fn pair_bonus literal 35";
            /// Used for the rook-on-open-file bonus (`22`).
            pub rook_open_file: i32 = 22, ROOK_OPEN_FILE, "fn rook_files literal 18";
            /// Used for the rook-on-semi-open-file bonus (`11`).
            pub rook_semi_open_file: i32 = 11, ROOK_SEMI_OPEN_FILE, "fn rook_files literal 10";
            /// Used for the phase-scaled castled-king placement bonus (`29`).
            pub king_castled_mg: i32 = 29, KING_CASTLED_MG, "fn king_term literal 22";
            /// Used for the phase-scaled per-file king shelter bonus (`10`).
            pub king_shelter_mg: i32 = 10, KING_SHELTER_MG, "fn king_term literal 7";
            /// Used for the king-zone attacker weights, pawn through queen.
            ///
            /// Shadows the first five entries of `KING_ATTACK_WEIGHT`; the king entry
            /// stays a structural zero.
            pub king_attack_weight: [i32; 5] = [-1, 11, 6, 12, 20], KING_ATTACK_WEIGHT, "const KING_ATTACK_WEIGHT (entry per PieceKind, king stays 0)";
            /// Used for the per-ring-hit king pressure (`KING_RING_ATTACK`, `12`).
            pub king_ring_attack: i32 = 12, KING_RING_ATTACK, "const KING_RING_ATTACK";
            /// Used for the per-weak-zone-square king pressure (`KING_WEAK_SQUARE`,
            /// `7`).
            pub king_weak_square: i32 = 7, KING_WEAK_SQUARE, "const KING_WEAK_SQUARE";
            /// Used for the per-defended-flank-square relief (`KING_FLANK_DEFENSE`,
            /// `7`).
            pub king_flank_defense: i32 = 7, KING_FLANK_DEFENSE, "const KING_FLANK_DEFENSE";
            /// Used for the pawnless-flank king pressure (`KING_PAWNLESS_FLANK`,
            /// `19`).
            pub king_pawnless_flank: i32 = 19, KING_PAWNLESS_FLANK, "const KING_PAWNLESS_FLANK";
            /// Used for the flat in-check penalty added after phase scaling (`35`).
            pub king_check_penalty: i32 = 35, KING_CHECK_PENALTY, "fn king_pressure_term in-check literal 35";
            /// Used for the knight outpost middlegame bonus (`KNIGHT_OUTPOST.0`).
            pub knight_outpost_mg: i32 = 28, KNIGHT_OUTPOST_MG, "const KNIGHT_OUTPOST.0";
            /// Used for the knight outpost endgame bonus (`KNIGHT_OUTPOST.1`).
            pub knight_outpost_eg: i32 = 13, KNIGHT_OUTPOST_EG, "const KNIGHT_OUTPOST.1";
            /// Used for the bishop outpost middlegame bonus (`BISHOP_OUTPOST.0`).
            pub bishop_outpost_mg: i32 = 15, BISHOP_OUTPOST_MG, "const BISHOP_OUTPOST.0";
            /// Used for the bishop outpost endgame bonus (`BISHOP_OUTPOST.1`).
            pub bishop_outpost_eg: i32 = 8, BISHOP_OUTPOST_EG, "const BISHOP_OUTPOST.1";
            /// Used for the reachable knight outpost middlegame bonus (`13`).
            pub knight_reachable_outpost_mg: i32 = 13, KNIGHT_REACHABLE_OUTPOST_MG, "fn piece_activity reachable-outpost literal";
            /// Used for the reachable knight outpost endgame bonus (`7`).
            pub knight_reachable_outpost_eg: i32 = 7, KNIGHT_REACHABLE_OUTPOST_EG, "fn piece_activity reachable-outpost literal";
            /// Used for the reachable bishop outpost middlegame bonus (`9`).
            pub bishop_reachable_outpost_mg: i32 = 9, BISHOP_REACHABLE_OUTPOST_MG, "fn piece_activity reachable-outpost literal";
            /// Used for the reachable bishop outpost endgame bonus (`3`).
            pub bishop_reachable_outpost_eg: i32 = 3, BISHOP_REACHABLE_OUTPOST_EG, "fn piece_activity reachable-outpost literal";
            /// Used for the minor-behind-own-pawn middlegame bonus (`7`).
            pub minor_behind_pawn_mg: i32 = 7, MINOR_BEHIND_PAWN_MG, "fn piece_activity minor-behind-pawn literal";
            /// Used for the minor-behind-own-pawn endgame bonus (`5`).
            pub minor_behind_pawn_eg: i32 = 5, MINOR_BEHIND_PAWN_EG, "fn piece_activity minor-behind-pawn literal";
            /// Used for the knight distance-to-own-king middlegame weight (`2`).
            pub knight_king_distance_mg: i32 = 2, KNIGHT_KING_DISTANCE_MG, "fn piece_activity king-distance weight literal 3";
            /// Used for the bishop distance-to-own-king middlegame weight (`2`).
            pub bishop_king_distance_mg: i32 = 2, BISHOP_KING_DISTANCE_MG, "fn piece_activity king-distance weight literal 2";
            /// Used for the bishop long-diagonal middlegame bonus (`10`).
            pub bishop_long_diagonal_mg: i32 = 10, BISHOP_LONG_DIAGONAL_MG, "fn piece_activity long-diagonal literal";
            /// Used for the bishop long-diagonal endgame bonus (`4`).
            pub bishop_long_diagonal_eg: i32 = 4, BISHOP_LONG_DIAGONAL_EG, "fn piece_activity long-diagonal literal";
            /// Used for the rook-on-queen-file middlegame bonus (`5`).
            pub rook_queen_file_mg: i32 = 5, ROOK_QUEEN_FILE_MG, "fn piece_activity queen-file literal 6";
            /// Used for the rook-on-seventh middlegame bonus (`19`).
            pub rook_seventh_mg: i32 = 19, ROOK_SEVENTH_MG, "fn piece_activity seventh-rank literal";
            /// Used for the rook-on-seventh endgame bonus (`26`).
            pub rook_seventh_eg: i32 = 26, ROOK_SEVENTH_EG, "fn piece_activity seventh-rank literal";
            /// Used for the trapped-rook penalty while castling stays available
            /// (`10`); the endgame half stays structurally `penalty / 2`.
            pub trapped_rook_castle: i32 = 10, TRAPPED_ROOK_CASTLE, "fn piece_activity trapped-rook literal 10 (castling available)";
            /// Used for the trapped-rook penalty once castling is gone (`16`); the
            /// endgame half stays structurally `penalty / 2`.
            pub trapped_rook_no_castle: i32 = 16, TRAPPED_ROOK_NO_CASTLE, "fn piece_activity trapped-rook literal 22 (castling gone)";
            /// Used for the advanced-safe-queen middlegame bonus (`7`).
            pub queen_advanced_mg: i32 = 7, QUEEN_ADVANCED_MG, "fn piece_activity advanced-queen literal";
            /// Used for the advanced-safe-queen endgame bonus (`11`).
            pub queen_advanced_eg: i32 = 11, QUEEN_ADVANCED_EG, "fn piece_activity advanced-queen literal";
            /// Used for the hanging-piece middlegame threat (`HANGING_THREAT.0`).
            pub hanging_threat_mg: i32 = 22, HANGING_THREAT_MG, "const HANGING_THREAT.0";
            /// Used for the hanging-piece endgame threat (`HANGING_THREAT.1`).
            pub hanging_threat_eg: i32 = 25, HANGING_THREAT_EG, "const HANGING_THREAT.1";
            /// Used for the restricted-square middlegame threat
            /// (`RESTRICTED_THREAT_MG`).
            pub restricted_threat_mg: i32 = 5, RESTRICTED_THREAT_MG, "const RESTRICTED_THREAT_MG";
            /// Used for the safe-pawn-attack middlegame threat
            /// (`SAFE_PAWN_THREAT.0`).
            pub safe_pawn_threat_mg: i32 = 45, SAFE_PAWN_THREAT_MG, "const SAFE_PAWN_THREAT.0";
            /// Used for the safe-pawn-attack endgame threat (`SAFE_PAWN_THREAT.1`).
            pub safe_pawn_threat_eg: i32 = 30, SAFE_PAWN_THREAT_EG, "const SAFE_PAWN_THREAT.1";
            /// Used for the pawn-push-attack middlegame threat
            /// (`PAWN_PUSH_THREAT.0`).
            pub pawn_push_threat_mg: i32 = 13, PAWN_PUSH_THREAT_MG, "const PAWN_PUSH_THREAT.0";
            /// Used for the pawn-push-attack endgame threat (`PAWN_PUSH_THREAT.1`).
            pub pawn_push_threat_eg: i32 = 7, PAWN_PUSH_THREAT_EG, "const PAWN_PUSH_THREAT.1";
            /// Used for the safe knight-on-queen middlegame threat
            /// (`QUEEN_KNIGHT_THREAT.0`).
            pub queen_knight_threat_mg: i32 = 6, QUEEN_KNIGHT_THREAT_MG, "const QUEEN_KNIGHT_THREAT.0";
            /// Used for the safe knight-on-queen endgame threat
            /// (`QUEEN_KNIGHT_THREAT.1`).
            pub queen_knight_threat_eg: i32 = 6, QUEEN_KNIGHT_THREAT_EG, "const QUEEN_KNIGHT_THREAT.1";
            /// Used for the doubly supported slider-on-queen middlegame threat
            /// (`QUEEN_SLIDER_THREAT.0`).
            pub queen_slider_threat_mg: i32 = 17, QUEEN_SLIDER_THREAT_MG, "const QUEEN_SLIDER_THREAT.0";
            /// Used for the doubly supported slider-on-queen endgame threat
            /// (`QUEEN_SLIDER_THREAT.1`).
            pub queen_slider_threat_eg: i32 = 5, QUEEN_SLIDER_THREAT_EG, "const QUEEN_SLIDER_THREAT.1";
            /// Used for the minor-attacks-pawn middlegame threat (`7`).
            pub minor_threat_pawn_mg: i32 = 7, MINOR_THREAT_PAWN_MG, "fn minor_threat_scores typed table";
            /// Used for the minor-attacks-pawn endgame threat (`13`).
            pub minor_threat_pawn_eg: i32 = 13, MINOR_THREAT_PAWN_EG, "fn minor_threat_scores typed table";
            /// Used for the minor-attacks-minor middlegame threat (`33`).
            pub minor_threat_minor_mg: i32 = 33, MINOR_THREAT_MINOR_MG, "fn minor_threat_scores typed table";
            /// Used for the minor-attacks-minor endgame threat (`24`).
            pub minor_threat_minor_eg: i32 = 24, MINOR_THREAT_MINOR_EG, "fn minor_threat_scores typed table";
            /// Used for the minor-attacks-rook middlegame threat (`49`).
            pub minor_threat_rook_mg: i32 = 49, MINOR_THREAT_ROOK_MG, "fn minor_threat_scores typed table";
            /// Used for the minor-attacks-rook endgame threat (`37`).
            pub minor_threat_rook_eg: i32 = 37, MINOR_THREAT_ROOK_EG, "fn minor_threat_scores typed table";
            /// Used for the minor-attacks-queen middlegame threat (`57`).
            pub minor_threat_queen_mg: i32 = 57, MINOR_THREAT_QUEEN_MG, "fn minor_threat_scores typed table";
            /// Used for the minor-attacks-queen endgame threat (`76`).
            pub minor_threat_queen_eg: i32 = 76, MINOR_THREAT_QUEEN_EG, "fn minor_threat_scores typed table";
            /// Used for the rook-attacks-pawn middlegame threat (`2`).
            pub rook_threat_pawn_mg: i32 = 2, ROOK_THREAT_PAWN_MG, "fn rook_threat_scores typed table";
            /// Used for the rook-attacks-pawn endgame threat (`27`).
            pub rook_threat_pawn_eg: i32 = 27, ROOK_THREAT_PAWN_EG, "fn rook_threat_scores typed table";
            /// Used for the rook-attacks-minor middlegame threat (`25`).
            pub rook_threat_minor_mg: i32 = 25, ROOK_THREAT_MINOR_MG, "fn rook_threat_scores typed table";
            /// Used for the rook-attacks-minor endgame threat (`37`).
            pub rook_threat_minor_eg: i32 = 37, ROOK_THREAT_MINOR_EG, "fn rook_threat_scores typed table";
            /// Used for the rook-attacks-rook middlegame threat (`1`).
            pub rook_threat_rook_mg: i32 = 1, ROOK_THREAT_ROOK_MG, "fn rook_threat_scores typed table";
            /// Used for the rook-attacks-rook endgame threat (`19`).
            pub rook_threat_rook_eg: i32 = 19, ROOK_THREAT_ROOK_EG, "fn rook_threat_scores typed table";
            /// Used for the rook-attacks-queen middlegame threat (`40`).
            pub rook_threat_queen_mg: i32 = 40, ROOK_THREAT_QUEEN_MG, "fn rook_threat_scores typed table";
            /// Used for the rook-attacks-queen endgame threat (`34`).
            pub rook_threat_queen_eg: i32 = 34, ROOK_THREAT_QUEEN_EG, "fn rook_threat_scores typed table";
            /// Used for weighting each advanced passer's own king distance to its
            /// front square, multiplied by `urgency` (`-2`).
            ///
            /// Both king distances use the same true-passer traversal as the
            /// release evaluator, so passer recognition agrees.
            ///
            /// The four weights in this group were promoted with their fitted values
            /// (`-2`, `2`, `0`, `1`), so the defaults reproduce the release exactly.
            pub passed_own_king_distance: i32 = -2, PASSED_OWN_KING_DISTANCE, "STR-20260814-405 passed geometry, no released site";
            /// Used for weighting each advanced passer's enemy king distance to its
            /// front square, multiplied by `urgency` (`2`).
            pub passed_enemy_king_distance: i32 = 2, PASSED_ENEMY_KING_DISTANCE, "STR-20260814-405 passed geometry, no released site";
            /// Used for weighting an advanced passer whose first rearward file
            /// blocker is a friendly rook, by `urgency^2` (`0`).
            pub passed_rook_behind: i32 = 0, PASSED_ROOK_BEHIND, "STR-20260814-405 passed geometry, no released site";
            /// Used for weighting an advanced passer's distance from the central
            /// files, by `urgency^2` (`1`).
            pub passed_outside_file: i32 = 1, PASSED_OUTSIDE_FILE, "STR-20260814-405 passed geometry, no released site";
            /// Weights for the fitted piece-placement delta.
            ///
            /// Indexed by piece kind, folded colour-relative square, then `[mg, eg]`.
            /// Defaults to the promoted `PLACEMENT_DELTA`, which is already folded into
            /// the compile-time placement table, so per-square resolution costs nothing
            /// per node; an all-zero delta reproduces the bare placement formula.
            pub piece_square_delta: [[[i32; 2]; 32]; 6] = $placement_delta, PIECE_SQUARE_DELTA, "STR-20260815-417 fitted placement delta, no released site";
        }
    };
}

/// Length fixed by the serialized tuning vector format.
///
/// The generated layout checks this count at compile time.
// The public tuning re-export is feature-gated; release checks the layout too.
#[cfg_attr(not(janus_research_tools), allow(unreachable_pub))]
pub const PARAM_COUNT: usize = 611;

/// Declare a getter for each field in the parameter table.
macro_rules! weight_accessors {
    ($($(#[$doc:meta])* pub $field:ident: $ty:ty = $value:expr, $constant:ident, $site:literal;)*) => {
        $(
            #[doc = concat!("Weights for the ", stringify!($field), " term.")]
            fn $field(&self) -> &$ty;
        )*
    };
}

/// Evaluator weights chosen at compile time for each traversal.
pub(super) trait Weights {
    /// Whether the release placement table and promoted king scorer apply.
    const RELEASE: bool;

    classical_parameters!(weight_accessors, super::piece_square::PLACEMENT_DELTA);
}

/// Release weights are constants and need no per-evaluation storage.
pub(super) struct Release;

/// Emit constants, accessors, and the corresponding trace offsets.
macro_rules! define_weights {
    ($($(#[$doc:meta])* pub $field:ident: $ty:ty = $value:expr, $constant:ident, $site:literal;)*) => {
        $(
            $(#[$doc])*
            pub(super) const $constant: $ty = $value;
        )*

        impl Weights for Release {
            const RELEASE: bool = true;

            $(
                #[inline]
                fn $field(&self) -> &$ty {
                    &$constant
                }
            )*
        }

        /// First serialized slot of each parameter field.
        pub(super) mod slot {
            $(
                #[doc = concat!("First serialized slot of ", stringify!($field), ".")]
                pub(in crate::classical) const $constant: usize = OFFSETS.$field;
            )*

            /// First slot of each field in the shared declaration.
            struct Offsets {
                $(
                    #[doc = concat!("First serialized slot of ", stringify!($field), ".")]
                    $field: usize,
                )*
            }

            /// Accumulate field widths in the stable order of the parameter declaration.
            const OFFSETS: Offsets = {
                let mut offset = 0;
                let offsets = Offsets {
                    $(
                        $field: {
                            let start = offset;
                            offset += <$ty as super::SlotWidth>::WIDTH;
                            start
                        },
                    )*
                };
                assert!(offset == super::PARAM_COUNT);
                offsets
            };
        }
    };
}

/// Count the scalar coefficients contributed by a field type.
pub(super) trait SlotWidth {
    /// Number of serialized scalars, independent of padding.
    const WIDTH: usize;
}

impl SlotWidth for i32 {
    const WIDTH: usize = 1;
}

impl<T: SlotWidth, const N: usize> SlotWidth for [T; N] {
    const WIDTH: usize = N * T::WIDTH;
}

classical_parameters!(define_weights, super::piece_square::PLACEMENT_DELTA);

#[cfg(janus_research_tools)]
pub(super) use classical_parameters;
