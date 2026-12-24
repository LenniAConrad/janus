//! King-danger, safe-check and shelter feature checks.

use super::*;
use crate::classical::geometry::board_square;

/// Used for verifying that king rays and piece rays both stop at their
/// first blocker when identifying a possible slider check.
#[test]
fn safe_slider_checks_do_not_cross_blockers() {
    let open = "k7/8/8/8/r7/8/8/6K1 w - - 0 1";
    let blocked = "k7/8/8/8/r7/8/6P1/1N4K1 w - - 0 1";

    assert_eq!(fixture_safe_checks(open, Color::White), [0, 0, 2, 0]);
    assert_eq!(fixture_safe_checks(blocked, Color::White), [0, 0, 0, 0]);
}

/// Used for verifying that a defended checking square needs both weak
/// defense and a second attacker before it is classified as relatively
/// safe.
#[test]
fn defended_safe_checks_require_double_attacker_support() {
    let singly_attacked = "7k/8/8/6n1/8/8/6Q1/6K1 w - - 0 1";
    let doubly_attacked = "7k/8/8/6n1/4b3/8/6Q1/6K1 w - - 0 1";

    assert_eq!(
        fixture_safe_checks(singly_attacked, Color::White),
        [0, 0, 0, 0]
    );
    assert_eq!(
        fixture_safe_checks(doubly_attacked, Color::White),
        [1, 0, 0, 0]
    );
}

/// Used for locking the exact queen-absence discount independently of
/// any queen safe-check destinations added by the richer fixture.
#[test]
fn king_danger_safe_checks_share_the_release_queen_gate() {
    let queenless = Position::from_fen("k7/8/8/6n1/8/8/8/6K1 w - - 0 1").unwrap();
    let with_queen = Position::from_fen("k7/8/q7/6n1/8/8/8/6K1 w - - 0 1").unwrap();

    let queenless = Classical::research_king_danger_features(&queenless);
    let with_queen = Classical::research_king_danger_features(&with_queen);
    assert_eq!(queenless.safe_knight_checks_x100, -110);
    assert_eq!(with_queen.safe_knight_checks_x100, -200);
}

/// Used for verifying that invalid kingless input is rejected before the
/// extractor and that a legal no-attacker position has no check features.
#[test]
fn king_danger_rejects_missing_kings_and_handles_no_attackers() {
    assert!(Position::from_fen("8/8/8/8/8/8/8/6K1 w - - 0 1").is_err());

    let quiet = Position::from_fen("6k1/8/8/8/8/8/8/6K1 w - - 0 1").unwrap();
    let features = Classical::research_king_danger_features(&quiet);
    assert_eq!(features.safe_knight_checks_x100, 0);
    assert_eq!(features.safe_bishop_checks_x100, 0);
    assert_eq!(features.safe_rook_checks_x100, 0);
    assert_eq!(features.safe_queen_checks_x100, 0);
}

/// Used for verifying that promoted material remains bounded and that
/// Chess960 castling metadata cannot alter purely geometric danger input.
#[test]
fn king_danger_handles_promotions_and_chess960_metadata() {
    let promoted = Position::from_fen("k7/4q3/4q3/8/8/8/8/6K1 w - - 0 1").unwrap();
    let promoted_features = Classical::research_king_danger_features(&promoted);
    assert!(promoted_features.safe_queen_checks_x100 < 0);
    assert!(promoted_features.safe_queen_checks_x100 >= -2_800);

    let chess960 = Position::from_fen("r1k4r/8/8/8/8/8/8/R1K4R w HAha - 0 1").unwrap();
    let rights_free = Position::from_fen("r1k4r/8/8/8/8/8/8/R1K4R w - - 0 1").unwrap();
    assert_eq!(
        Classical::research_king_danger_features(&chess960),
        Classical::research_king_danger_features(&rights_free)
    );
}

/// Used for proving the shelter mask equals the per-pawn shelter loop.
///
/// The cohort checksum is necessary but NOT sufficient here: 8,722 real
/// positions do not place a king on all 64 squares with every pawn
/// configuration, so a mask that is wrong only on, say, the a-file or the
/// back rank could pass it. This walks every king square, both colours and
/// a spread of pawn sets against a direct replay of the released
/// predicate.
#[test]
fn shelter_mask_matches_the_per_pawn_loop() {
    fn oracle(pawns: u64, color: Color, king: Square) -> i32 {
        let king_file = usize::from(king.file());
        let low_file = king_file.saturating_sub(1);
        let high_file = (king_file + 1).min(7);
        let mut sheltered_files = 0_u8;
        for pawn in Square::in_bitboard(pawns) {
            let file = usize::from(pawn.file());
            if (low_file..=high_file).contains(&file) && plausible_shelter_pawn(color, king, pawn) {
                sheltered_files |= 1_u8 << file;
            }
        }
        i32::from(Square::count_in(u64::from(sheltered_files)))
    }

    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut compared = 0;
    for king_index in 0..64_u8 {
        let king = board_square(king_index);
        for color in [Color::White, Color::Black] {
            let mask = Square::in_bitboard(u64::MAX)
                .filter(|&pawn| {
                    pawn.file().abs_diff(king.file()) <= 1
                        && plausible_shelter_pawn(color, king, pawn)
                })
                .fold(0, |mask, pawn| mask | pawn.bit());
            for round in 0..24 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // Mix dense, sparse and mask-aligned sets so the test sees
                // both pawns the mask accepts and pawns it must reject.
                let pawns = match round % 3 {
                    0 => state,
                    1 => state & mask,
                    _ => state & !mask,
                } & 0x00FF_FFFF_FFFF_FF00;
                let expected = oracle(pawns, color, king);
                let actual = sheltered_files(pawns, color, king);
                assert_eq!(
                    actual, expected,
                    "{color:?} king at {king_index} pawns {pawns:#018x}"
                );
                compared += 1;
            }
        }
    }
    assert_eq!(
        compared,
        64 * 2 * 24,
        "coverage is exhaustive over king squares"
    );
}

/// Used for guarding the king-danger in-check test against the attack union.
///
/// The released `+35` in-check bonus now reads `all[enemy]` instead of
/// calling `Position::in_check`. That is exact because being in check IS
/// "an enemy piece geometrically attacks the king square" -- but it makes
/// the bonus depend on `all[]` remaining a RAW, UNMASKED union of every
/// enemy attack. If anyone ever masks that union (to exclude defended
/// squares, say), the bonus would silently stop firing in some checks and
/// no golden would necessarily move. This asserts the equivalence directly.
#[test]
fn attack_union_agrees_with_in_check() {
    let positions = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/ppp1pppp/8/1B1p4/8/4P3/PPPP1PPP/RNBQK1NR b KQkq - 1 2",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 1",
        "8/8/8/3k4/8/3K4/8/7R b - - 0 1",
        "4k3/8/8/8/8/8/6n1/4K3 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/8/8/8/8/8/6k1/4K2q w - - 0 1",
        "3k4/8/8/8/8/8/8/3KQ3 b - - 0 1",
        "2b1k3/8/8/8/8/8/8/4K3 w - - 0 1",
    ];
    let mut checked = 0;
    for fen in positions {
        let position = Position::from_fen(fen).expect("fixture parses");
        let maps = AttackMaps::build(&position);
        for color in [Color::White, Color::Black] {
            let king = position.king_square(color);
            assert_eq!(
                maps.attacks(king, color.opposite()),
                position.in_check(color),
                "{fen} disagrees for {color:?}"
            );
            checked += 1;
        }
    }
    assert!(checked >= 18, "fixtures cover both kings: {checked}");
}

/// Used for proving the bulk pawn scan equals the per-pawn scan exactly.
///
/// The union and the attacked-twice set are easy to get right by accident;
/// the king-zone attacker count is not, because it needs the two diagonals
/// REVERSED to find which pawns reach the zone. A sign or file-mask error
/// there would be invisible in ordinary play and would quietly mis-score
/// king safety, so every pawn placement is replayed against a direct
/// per-pawn computation.
#[test]
fn bulk_pawn_scan_matches_the_per_pawn_scan() {
    let mut compared = 0;
    for color in [Color::White, Color::Black] {
        for anchor in 0..64_u8 {
            for second in 0..64_u8 {
                let pawns = (1_u64 << anchor) | (1_u64 << second);
                // Pawns never occupy the back ranks; skip placements the
                // released traversal could never present.
                if pawns & (0x00FF_0000_0000_00FF) != 0 {
                    continue;
                }
                for zone_square in [0_u8, 27, 63] {
                    let zone =
                        board_square(zone_square).bit() | king_ring(board_square(zone_square));

                    let mut bulk = AttackMaps::default();
                    bulk.king_zone[color.opposite().index()] = zone;
                    let mut bulk_pawns = bulk;
                    bulk_pawns.scan_pawns_from(pawns, color, true);

                    let mut oracle = AttackMaps::default();
                    oracle.king_zone[color.opposite().index()] = zone;
                    for square in Square::in_bitboard(pawns) {
                        let attacks = pawn_attack_reference(square, color);
                        oracle.add(color, PieceKind::Pawn, attacks, true);
                        let hits = attacks & zone;
                        if hits != 0 {
                            oracle.king_attackers[color.index()] += 1;
                            oracle.king_attacker_weight[color.index()] +=
                                KING_ATTACK_WEIGHT[PieceKind::Pawn.index()];
                            oracle.king_ring_hits[color.index()] += bit_count(hits);
                        }
                    }

                    assert_eq!(
                        bulk_pawns.all[color.index()],
                        oracle.all[color.index()],
                        "{color:?} union at {anchor}/{second}"
                    );
                    assert_eq!(
                        bulk_pawns.attacked_twice[color.index()],
                        oracle.attacked_twice[color.index()],
                        "{color:?} attacked-twice at {anchor}/{second}"
                    );
                    assert_eq!(
                        bulk_pawns.king_attackers[color.index()],
                        oracle.king_attackers[color.index()],
                        "{color:?} attacker count at {anchor}/{second}"
                    );
                    assert_eq!(
                        bulk_pawns.king_ring_hits[color.index()],
                        oracle.king_ring_hits[color.index()],
                        "{color:?} ring hits at {anchor}/{second}"
                    );
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 10_000, "coverage is broad: {compared}");
}

/// Used for proving the compile-time placement table reproduces the
/// released formula exactly.
///
/// The formula is held here verbatim as the oracle. A representation
/// change that alters a single centipawn is not a representation change,
/// and this is the only check that can tell the difference -- goldens
/// would move together with the bug.
#[test]
fn piece_square_table_matches_the_released_formula() {
    fn oracle_pair(piece: Piece, square: Square) -> (i32, i32) {
        let file = i32::from(square.file());
        let rank = i32::from(square.rank());
        let relative_rank = if piece.color == Color::White {
            rank
        } else {
            9 - rank
        };
        let center = 14 - ((2 * file - 7).abs() + (2 * (rank - 1) - 7).abs());
        let advance = relative_rank - 1;
        let (middle, ending) = match piece.kind {
            PieceKind::Pawn => (advance * 4 - center * 2, advance * 10 - center * 2),
            PieceKind::Knight => (center * 5 - edge_penalty(file, rank), center * 3),
            PieceKind::Bishop => (center * 4 - advance, center * 2),
            PieceKind::Rook => (advance * 2, center + advance * 2),
            PieceKind::Queen => (center * 5, center * 3),
            PieceKind::King => (-center * 8 - advance, center * 7 + advance * 3),
        };
        (middle, ending)
    }

    let mut compared = 0;
    for color in [Color::White, Color::Black] {
        for kind in [
            PieceKind::Pawn,
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::Queen,
            PieceKind::King,
        ] {
            let piece = Piece::new(color, kind);
            for index in 0..64_u8 {
                let square = board_square(index);
                for phase in 0..=MAX_PHASE {
                    // The table now carries STR-20260815-417's fitted
                    // delta, so the oracle is formula PLUS delta. The
                    // folded slot is taken from the same helper the fit
                    // and the bake both use, so a folding mistake shows
                    // up here rather than as quiet strength loss.
                    let folded = folded_placement_index(color, square);
                    let delta = PLACEMENT_DELTA[kind.index()][folded];
                    let expected = {
                        let (middle, ending) = oracle_pair(piece, square);
                        let middle = middle + delta[0];
                        let ending = ending + delta[1];
                        (middle * phase + ending * (MAX_PHASE - phase)) / MAX_PHASE
                    };
                    assert_eq!(
                        tapered_piece_square(piece, square, phase),
                        expected,
                        "{color:?} {kind:?} at index {index} phase {phase}"
                    );
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 2 * 6 * 64 * 25, "coverage is exhaustive");
}

/// Used for verifying that absent/advanced cover and approaching pawn
/// storms have the documented White-relative signs.
#[test]
fn king_pawn_cover_features_measure_exposure() {
    let exposed = Position::from_fen("6k1/5ppp/8/8/8/5ppp/8/6K1 w - - 0 1").unwrap();
    let features = Classical::research_king_danger_features(&exposed);
    assert_eq!(features.missing_shelter_files, -3);
    assert_eq!(features.advanced_shelter_steps, 0);
    assert_eq!(features.pawn_storm_proximity, -9);

    let advanced = Position::from_fen("6k1/5ppp/8/8/5PPP/8/8/6K1 w - - 0 1").unwrap();
    let features = Classical::research_king_danger_features(&advanced);
    assert_eq!(features.missing_shelter_files, 0);
    assert_eq!(features.advanced_shelter_steps, -6);
    assert_eq!(features.pawn_storm_proximity, 3);
}

/// Used for locking the rounded STR-280 vector to its two predeclared
/// Stockfish-trace fixtures and a quiet no-activation control.
#[test]
fn king_danger_candidate_moves_trace_fixtures_without_global_activation() {
    let first =
        Position::from_fen("r2q1rk1/1b3p2/1pn1p3/2b2n2/2B2Q2/PpB1PN2/3N1P2/R3K2R b KQ - 0 1")
            .unwrap();
    let first_base = Classical::research_king_danger_breakdown(&first, false);
    let first_candidate = Classical::research_king_danger_breakdown(&first, true);
    assert_eq!(first_base.white_score(), -162);
    assert_eq!(first_candidate.white_score(), 395);

    let second =
        Position::from_fen("2kr1b1r/1bpn4/1p1p4/pN3B1p/Pq4pP/4P1N1/1P3PP1/2RQ1K1R b - - 0 1")
            .unwrap();
    let second_base = Classical::research_king_danger_breakdown(&second, false);
    let second_candidate = Classical::research_king_danger_breakdown(&second, true);
    assert_eq!(second_base.white_score(), 6);
    assert_eq!(second_candidate.white_score(), 380);

    let quiet = Position::from_fen("6k1/8/8/8/8/8/8/6K1 w - - 0 1").unwrap();
    assert_eq!(
        Classical::research_king_danger_breakdown(&quiet, false),
        Classical::research_king_danger_breakdown(&quiet, true)
    );
}

/// Used for verifying that the candidate remains symmetric and bounded
/// even when supplied a saturated research feature vector.
#[test]
fn king_danger_candidate_is_symmetric_and_bounded() {
    let positive = KingDangerFeatures {
        current_pressure: 10_000,
        safe_knight_checks_x100: 10_000,
        safe_bishop_checks_x100: 10_000,
        safe_rook_checks_x100: 10_000,
        safe_queen_checks_x100: 10_000,
        missing_shelter_files: 10_000,
        advanced_shelter_steps: 10_000,
        pawn_storm_proximity: 0,
        pressure_squared_over_256: -10_000,
        phase: MAX_PHASE,
    };
    let negative = KingDangerFeatures {
        current_pressure: -positive.current_pressure,
        safe_knight_checks_x100: -positive.safe_knight_checks_x100,
        safe_bishop_checks_x100: -positive.safe_bishop_checks_x100,
        safe_rook_checks_x100: -positive.safe_rook_checks_x100,
        safe_queen_checks_x100: -positive.safe_queen_checks_x100,
        missing_shelter_files: -positive.missing_shelter_files,
        advanced_shelter_steps: -positive.advanced_shelter_steps,
        pawn_storm_proximity: 0,
        pressure_squared_over_256: -positive.pressure_squared_over_256,
        phase: MAX_PHASE,
    };
    assert_eq!(
        king_danger_candidate_pressure(positive),
        KING_DANGER_TERM_LIMIT
    );
    assert_eq!(
        king_danger_candidate_pressure(negative),
        -KING_DANGER_TERM_LIMIT
    );
}

/// Used for locking candidate search determinism to a fixed-work tactical
/// fixture independently of the production evaluator's SIMD signatures.
#[test]
fn king_danger_candidate_has_a_deterministic_fixed_node_signature() {
    let position =
        Position::from_fen("r2q1rk1/1b3p2/1pn1p3/2b2n2/2B2Q2/PpB1PN2/3N1P2/R3K2R b KQ - 0 1")
            .unwrap();
    let first = AlphaBeta::with_tt_entries(Classical::research_king_danger(true), 1 << 14)
        .search(&position, SearchLimits::depth(64).with_nodes(10_000))
        .unwrap();
    let second = AlphaBeta::with_tt_entries(Classical::research_king_danger(true), 1 << 14)
        .search(&position, SearchLimits::depth(64).with_nodes(10_000))
        .unwrap();

    assert_eq!(first.best_move, second.best_move);
    assert_eq!(first.score, second.score);
    assert_eq!(first.depth, second.depth);
    assert_eq!(first.nodes, second.nodes);
    assert_eq!(first.principal_variation, second.principal_variation);
    assert_eq!(
        first.best_move.map(|mv| mv.to_string()).as_deref(),
        Some("c5d4")
    );
    // Score, depth and principal variation re-pinned 2026-08-10 by
    // `STR-20260808-357`'s promotion; the best move is unchanged. Depth
    // re-pinned again 2026-08-12 by `STR-20260811-379`'s promotion, and
    // score and depth again on 2026-08-14 by `STR-20260814-400`: taking
    // the quiescence stand pat before the horizon mate scan changes which
    // nodes the 10,000 are spent on. Score re-pinned once more the same
    // day by `STR-20260814-402`, which drops the horizon scan outright.
    // The move and the whole line are unchanged through all four.
    // Re-pinned twice on 2026-08-18: by `STR-20260818-426`'s reduction
    // floor, then back when that was reverted for failing at depth. The
    // value returned to its pre-floor figure exactly, which is what a clean
    // revert should do. Evaluation was never involved -- cohort checksum
    // has stayed -484184 throughout.
    //
    // Re-pinned 2026-08-21 by `STR-20260821-435`, the root fail-high
    // reduction. The best move `c6d4` is unchanged; evaluation is
    // uninvolved, that promotion edits `alpha_beta.rs` only.
    //
    // Re-pinned by fail-soft futility (`STR-20261021-938`, landed in the
    // second composite `STR-20261021-941`): a failing-low node
    // now reports the futility bound of the quiets it pruned, so the same
    // 10,000 nodes at depth 6 end in `c5d4`, scored -418, where they found
    // `c6d4` at -523. Evaluation is uninvolved; that change edits
    // `negamax.rs` only.
    assert_eq!(first.score, -418);
    assert_eq!(first.depth, 6);
    assert_eq!(first.nodes, 10_000);
    assert_eq!(
        first
            .principal_variation
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        // Re-pinned 2026-08-21 by `STR-20260821-435`: the line is one move
        // longer and diverges only at the sixth ply, the first five being
        // identical to the pre-promotion line.
        ["c5d4", "e3d4", "c6e7", "d2e4", "b7e4", "f4e4"]
    );
}

/// Used for verifying the opposite-colored bishop endgame draw scaling
/// predicate and its pawn-advantage grading (HCE-172).
#[test]
fn opposite_bishop_endgame_scales_toward_draw() {
    // Opposite-colored lone bishops, no other pieces, level pawns: the
    // ending is drawish, so the factor collapses to the draw floor.
    let level = Position::from_fen("2b1k3/3p4/8/8/8/8/3P4/2B1K3 w - - 0 1").unwrap();
    assert_eq!(
        opposite_colored_bishop_scale_percent(&level),
        OPPOSITE_BISHOP_DRAW_FLOOR_PERCENT
    );

    // A two-pawn edge restores exactly one step of winning weight.
    let two_up = Position::from_fen("2b1k3/8/8/8/8/8/3PP3/2B1K3 w - - 0 1").unwrap();
    assert_eq!(
        opposite_colored_bishop_scale_percent(&two_up),
        OPPOSITE_BISHOP_DRAW_FLOOR_PERCENT + OPPOSITE_BISHOP_PAWN_ADVANTAGE_STEP_PERCENT
    );

    // A decisive pawn edge is scored at full, unscaled strength.
    let four_up = Position::from_fen("2b1k3/8/8/8/8/8/1PPPP3/2B1K3 w - - 0 1").unwrap();
    assert_eq!(opposite_colored_bishop_scale_percent(&four_up), 100);

    // Same-colored bishops are not a drawish opposite-bishop ending.
    let same_color = Position::from_fen("3bk3/8/8/8/8/8/3P4/2B1K3 w - - 0 1").unwrap();
    assert_eq!(opposite_colored_bishop_scale_percent(&same_color), 100);

    // Any surviving knight, rook, or queen restores winning chances and
    // disables the scaling entirely.
    let with_rook = Position::from_fen("2b1k3/8/8/8/8/8/3P4/R1B1K3 w - - 0 1").unwrap();
    assert_eq!(opposite_colored_bishop_scale_percent(&with_rook), 100);

    // A non-endgame position is never scaled.
    assert_eq!(
        opposite_colored_bishop_scale_percent(&Position::start()),
        100
    );
}

/// The released scorer includes capacity terms absent from both STR-280 comparators.
#[test]
fn released_king_danger_includes_later_capacity_terms() {
    let position =
        Position::from_fen("r2q1rk1/1b3p2/1pn1p3/2b2n2/2B2Q2/PpB1PN2/3N1P2/R3K2R b KQ - 0 1")
            .unwrap();
    // Since STR-304 and STR-319 were confirmed and promoted, production is no
    // longer equal to either king-danger research flavor: both lack the added
    // connected-pawn and king-to-pawn-file capacity.
    assert_ne!(
        Classical::evaluate_position(&position),
        Classical::research_king_danger_evaluate_position(&position, true)
    );
    assert_ne!(
        Classical::evaluate_position(&position),
        Classical::research_king_danger_evaluate_position(&position, false)
    );
}
