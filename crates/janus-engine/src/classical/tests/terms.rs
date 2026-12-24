//! Passed-pawn, initiative and tapered-term checks of the released evaluator and its candidates.

use super::*;
use crate::classical::geometry::board_square;

#[test]
fn shared_scan_matches_mailbox_material_and_placement() {
    // Include blocked home pieces, promotion captures in both directions,
    // multiple queens, an empty mobility scan and Chess960 castling.
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "1r5k/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/p7/1R5K b - - 0 1",
        "6k1/8/6p1/2Q1QQ2/8/1n6/6P1/6K1 b - - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",
    ] {
        let mut position = Position::from_fen(fen).unwrap();
        let check = |board: &Position| {
            let mut material = 0;
            let mut placement = 0;
            let phase = game_phase(board);
            for index in 0..64 {
                let square = board_square(index);
                if let Some(piece) = board.piece_at(square) {
                    let sign = color_sign(piece.color);
                    material += sign * MATERIAL[piece.kind.index()];
                    placement += sign * tapered_piece_square(piece, square, phase);
                }
            }
            let score = Classical::breakdown(board);
            assert_eq!(score.material, material, "{}", board.to_fen());
            assert_eq!(score.piece_square, placement, "{}", board.to_fen());
        };
        check(&position);
        for mv in position.legal_moves() {
            let undo = position.make_move(mv).unwrap();
            check(&position);
            position.unmake_move(mv, undo);
        }
    }
}

#[test]
fn placement_visits_each_mobile_piece_once_in_both_attack_modes() {
    let position =
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
    for rich in [false, true] {
        let mut seen = 0_u64;
        let maps = AttackMaps::build_with::<false, _, _>(
            &position,
            rich,
            &Release,
            &mut NoTrace,
            |piece, square, _| {
                assert_eq!(position.piece_at(square), Some(piece));
                assert_eq!(seen & square.bit(), 0);
                seen |= square.bit();
            },
        );
        let mut expected = position.occupancy();
        for color in [Color::White, Color::Black] {
            expected &= !position.piece_bitboard(Piece::new(color, PieceKind::Pawn));
            expected &= !position.king_square(color).bit();
        }
        assert_eq!(seen, expected);
        assert_eq!(
            maps,
            AttackMaps::build_with_mobility::<false>(&position, rich)
        );
    }
}

#[test]
fn search_scores_match_full_evaluation_along_legal_walks() {
    let roots = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "1r5k/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",
        "8/5k2/4p3/2Np4/3P4/3K1P2/7b/8 w - - 69 92",
        "8/5pk1/4pr2/8/3Q1P2/7K/8/8 b - - 76 136",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
    ];
    let mut exact_count = 0;
    for (root_index, fen) in roots.iter().enumerate() {
        let mut position = Position::from_fen(fen).unwrap();
        for ply in 0..64 {
            let full = Classical::evaluate_position(&position);
            assert_eq!(Classical.evaluate(&position), full, "{}", position.to_fen());
            assert_eq!(
                Classical.evaluate_at(&position, ply),
                full,
                "ply {ply} on {}",
                position.to_fen()
            );
            exact_count += 1;
            let moves = position.legal_moves();
            if moves.is_empty() {
                break;
            }
            let index = (ply * 17 + root_index * 29) % moves.len();
            position.make_move(moves[index]).unwrap();
        }
    }
    assert!(exact_count > 100);
}

#[test]
fn exact_paths_and_cache_agree_across_halfmove_clocks() {
    let fresh = Position::from_fen("4k2r/8/8/8/8/3N4/8/R3K3 w - - 0 1").unwrap();
    let shuffling = Position::from_fen("4k2r/8/8/8/8/3N4/8/R3K3 w - - 100 51").unwrap();
    assert_eq!(fresh.key(), shuffling.key());

    let full_score = Classical::evaluate_position(&shuffling);
    let expected_policy = if Classical::evaluate_position(&fresh) == full_score {
        EvaluationCachePolicy::PersistentPosition
    } else {
        EvaluationCachePolicy::Disabled
    };
    assert_eq!(
        (
            Classical.evaluate_at(&shuffling, 1),
            Classical.evaluation_cache_policy(),
            Classical::research_eval_batch(false).evaluation_cache_policy(),
        ),
        (full_score, expected_policy, expected_policy),
        "exact search score and release cache policies at a full halfmove clock"
    );
}

#[test]
fn static_cache_policy_is_explicit_for_clock_sensitive_wrappers() {
    assert_eq!(
        Classical.evaluation_cache_policy(),
        EvaluationCachePolicy::PersistentPosition
    );
    assert_eq!(
        Classical::research_eval_batch(false).evaluation_cache_policy(),
        EvaluationCachePolicy::PersistentPosition
    );
    assert_eq!(
        Classical::research_eval_batch(true).evaluation_cache_policy(),
        EvaluationCachePolicy::Disabled
    );
    assert_eq!(
        Classical::research_shuffle_damper(100).evaluation_cache_policy(),
        EvaluationCachePolicy::PersistentPosition
    );
    assert_eq!(
        Classical::research_shuffle_damper(55).evaluation_cache_policy(),
        EvaluationCachePolicy::Disabled
    );
    let fresh = Position::from_fen("4k2r/8/8/8/8/3N4/8/R3K3 w - - 0 1").unwrap();
    let shuffling = Position::from_fen("4k2r/8/8/8/8/3N4/8/R3K3 w - - 100 51").unwrap();
    assert_eq!(
        Classical::evaluate_position(&fresh),
        Classical::evaluate_position(&shuffling)
    );
}

/// Used for verifying that the starting position evaluates to exactly
/// the tempo bonus for either side to move.
///
/// Also verifies that a null move round-trips the position unchanged.
#[test]
fn starting_position_is_balanced_except_for_tempo() {
    let mut position = Position::start();
    assert_eq!(Classical::evaluate_position(&position), TEMPO);
    let undo = position.make_null().unwrap();
    assert_eq!(Classical::evaluate_position(&position), TEMPO);
    position.unmake_null(undo);
    assert_eq!(position, Position::start());
}

/// Used for verifying that a bare extra queen scores as a decisive
/// advantage of more than 800 centipawns.
#[test]
fn extra_queen_is_decisive() {
    let position = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    assert!(Classical::evaluate_position(&position) > 800);
}

/// Used for verifying that the placement heuristic prefers a central
/// knight over a corner knight.
#[test]
fn central_knight_is_preferred_to_a_corner_knight() {
    let center = Position::from_fen("4k3/8/8/3N4/8/8/8/4K3 w - - 0 1").unwrap();
    let corner = Position::from_fen("4k3/8/8/8/8/8/8/N3K3 w - - 0 1").unwrap();
    assert!(Classical::evaluate_position(&center) > Classical::evaluate_position(&corner));
}

/// Used for verifying that an advanced passed pawn outscores the same
/// pawn on its home rank.
///
/// Both sides keep a rook so the comparison stays inside a playable
/// ending. The bare king-and-pawn versions of these two positions are
/// both theoretical draws, and `endgame` now scores them as the exact
/// zeroes they are, which would make the comparison meaningless.
#[test]
fn advanced_passed_pawn_is_rewarded() {
    let advanced = Position::from_fen("r3k3/4P3/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    let home = Position::from_fen("r3k3/8/8/8/8/8/4P3/R3K3 w - - 0 1").unwrap();
    assert!(Classical::evaluate_position(&advanced) > Classical::evaluate_position(&home));
}

/// Used for verifying that every precomputed passed-pawn blocker mask
/// matches the geometric definition.
///
/// Checks all colors, pawn squares, and blocker squares exhaustively
/// against the adjacent-file and forward-rank predicate.
#[test]
fn passed_pawn_masks_match_the_geometric_definition() {
    for color in [Color::White, Color::Black] {
        for pawn_index in 0_u8..64 {
            let pawn = board_square(pawn_index);
            let mask = passed_pawn_blocker_mask(pawn, color);
            for blocker_index in 0_u8..64 {
                let blocker = board_square(blocker_index);
                let adjacent_file = (i32::from(blocker.file()) - i32::from(pawn.file())).abs() <= 1;
                let forward_rank = match color {
                    Color::White => blocker.rank() > pawn.rank(),
                    Color::Black => blocker.rank() < pawn.rank(),
                };
                assert_eq!(
                    mask & blocker.bit() != 0,
                    adjacent_file && forward_rank,
                    "{color:?} pawn {pawn} blocker {blocker}"
                );
            }
        }
    }
}

/// Used for verifying that a blocked passed pawn realizes half its rank
/// bonus and that the pawn term is color symmetric.
#[test]
fn blocked_passed_pawn_realizes_half_its_rank_bonus() {
    let free = Position::from_fen("4k3/n7/4P3/8/8/8/8/4K3 w - - 0 1").unwrap();
    let blocked = Position::from_fen("4k3/4n3/4P3/8/8/8/8/4K3 w - - 0 1").unwrap();
    let black_free = Position::from_fen("4k3/8/8/8/8/4p3/N7/4K3 b - - 0 1").unwrap();
    let black_blocked = Position::from_fen("4k3/8/8/8/8/4p3/4N3/4K3 b - - 0 1").unwrap();

    assert_eq!(
        Classical::breakdown(&free).pawns - Classical::breakdown(&blocked).pawns,
        66
    );
    assert_eq!(
        Classical::breakdown(&free).pawns,
        -Classical::breakdown(&black_free).pawns
    );
    assert_eq!(
        Classical::breakdown(&blocked).pawns,
        -Classical::breakdown(&black_blocked).pawns
    );
}

/// Used for locking the exact STR-306 coefficient grid to the released
/// passer traversal and Rust's blocker-division semantics.
#[test]
fn passed_pawn_curve_grid_replays_release_and_reflection_exactly() {
    let white_free = Position::from_fen("4k3/n7/4P3/8/8/8/8/4K3 w - - 0 1").unwrap();
    let white_blocked = Position::from_fen("4k3/4n3/4P3/8/8/8/8/4K3 w - - 0 1").unwrap();
    let black_free = Position::from_fen("4k3/8/8/8/8/4p3/N7/4K3 b - - 0 1").unwrap();
    let black_blocked = Position::from_fen("4k3/8/8/8/8/4p3/4N3/4K3 b - - 0 1").unwrap();

    let white_free = Classical::research_passed_pawn_curve_features(&white_free);
    let white_blocked = Classical::research_passed_pawn_curve_features(&white_blocked);
    let black_free = Classical::research_passed_pawn_curve_features(&black_free);
    let black_blocked = Classical::research_passed_pawn_curve_features(&black_blocked);

    assert_eq!(white_free.current_bonus, 131);
    assert_eq!(white_blocked.current_bonus, 65);
    assert_eq!(white_free.quadratic_deltas[5], 0);
    assert_eq!(white_blocked.quadratic_deltas[5], 0);
    assert_eq!(white_free.quadratic_deltas[0], -125);
    assert_eq!(white_blocked.quadratic_deltas[0], -62);
    assert_eq!(white_free.quadratic_deltas[7], 50);
    assert_eq!(white_blocked.quadratic_deltas[7], 25);
    assert_eq!(white_free.quadratic_deltas[16], 275);
    assert_eq!(white_blocked.quadratic_deltas[16], 138);
    assert_eq!(white_free.current_bonus, -black_free.current_bonus);
    assert_eq!(white_blocked.current_bonus, -black_blocked.current_bonus);
    for coefficient in 0..=16 {
        assert_eq!(
            white_free.quadratic_deltas[coefficient],
            -black_free.quadratic_deltas[coefficient]
        );
        assert_eq!(
            white_blocked.quadratic_deltas[coefficient],
            -black_blocked.quadratic_deltas[coefficient]
        );
    }
    assert_eq!(white_free.phase, black_free.phase);
    assert_eq!(white_blocked.phase, black_blocked.phase);

    let start = Classical::research_passed_pawn_curve_features(&Position::start());
    assert_eq!(start.current_bonus, 0);
    assert_eq!(start.quadratic_deltas, [0; 17]);
}

/// Used for proving the STR-306 evaluator changes only the released pawn
/// field by its exact Rust-emitted coefficient-two delta.
#[test]
fn passed_pawn_curve_candidate_is_exact_and_term_isolated() {
    assert_eq!(PASSED_PAWN_QUADRATIC, 5);
    assert_eq!(PASSED_PAWN_CANDIDATE_QUADRATIC, 2);
    let positions = [
        Position::from_fen("4k3/n7/4P3/8/8/8/8/4K3 w - - 0 1").unwrap(),
        Position::from_fen("4k3/4n3/4P3/8/8/8/8/4K3 w - - 0 1").unwrap(),
        Position::from_fen("4k3/8/8/8/8/4p3/N7/4K3 b - - 0 1").unwrap(),
        Position::start(),
    ];
    for position in positions {
        let baseline = Classical::research_passed_pawn_curve_breakdown(&position, false);
        let candidate = Classical::research_passed_pawn_curve_breakdown(&position, true);
        let features = Classical::research_passed_pawn_curve_features(&position);
        assert_eq!(
            candidate.pawns - baseline.pawns,
            features.quadratic_deltas[usize::try_from(PASSED_PAWN_CANDIDATE_QUADRATIC).unwrap()]
        );
        let mut expected = baseline;
        expected.pawns = candidate.pawns;
        assert_eq!(candidate, expected);
        assert_eq!(
            baseline,
            Classical::research_king_danger_breakdown(&position, true)
        );
        assert_eq!(
            Classical::research_passed_pawn_curve_candidate_evaluate_position(&position),
            Classical::research_passed_pawn_curve_evaluate_position(&position, true)
        );
    }
}

/// Used for proving the bulk passer fill selects exactly the pawns the
/// per-pawn mask test selected.
///
/// The fill is swept against [`PASSED_PAWN_BLOCKER_MASKS`] over random
/// pawn placements rather than legal positions, because the errors it can
/// make hide in configurations a game rarely reaches: a file widening that
/// wraps `a` into `h`, a smear that starts on the pawn's own rank instead
/// of one ahead of it, or a fill that stops short on the far rank. Legal
/// middlegames would pass all three most of the time.
///
/// Both colors are swept, since the two directions are separate code.
#[test]
fn bulk_passer_fill_matches_the_per_pawn_mask() {
    // Rank 1 and rank 8 hold no pawns, so excluding them keeps every drawn
    // placement one a real position could contain.
    const PAWN_RANKS: u64 = 0x00FF_FFFF_FFFF_FF00;

    let mut state = 0x2026_0817_0006_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut seen_passers = 0_u32;
    for _ in 0..20_000 {
        // Intersecting draws walks the density from crowded to sparse, so
        // both empty-file and fully-blocked structures appear.
        let pawns = next() & next() & PAWN_RANKS;
        let enemy_pawns = next() & next() & PAWN_RANKS & !pawns;
        for color in [Color::White, Color::Black] {
            let mut expected = 0;
            for square in Square::in_bitboard(pawns) {
                let mask = PASSED_PAWN_BLOCKER_MASKS[color.index()][usize::from(square.index())];
                if enemy_pawns & mask == 0 {
                    expected |= square.bit();
                }
            }
            let actual = passed_pawn_set(pawns, enemy_pawns, color);
            assert_eq!(
                actual, expected,
                "passer mismatch for {color:?}: pawns {pawns:#018x}, \
                     enemy {enemy_pawns:#018x}"
            );
            seen_passers += actual.count_ones();
        }
    }
    // A sweep that found no passers at all would agree trivially.
    assert!(seen_passers > 1000, "too few passers seen: {seen_passers}");
}

/// Used for proving the vectorised pawn-attack mask equals the union of
/// each pawn's own attack set.
///
/// The mask is written as two shifts with file masks, which is exactly the
/// kind of expression that is correct for one board orientation and
/// silently wrong for the other. It is pinned against
/// `Position::attacks_for_piece`, which the rest of the engine already
/// trusts, over every fixture and both colours. The test keeps the name it had
/// when the space term owned a separate copy of this expression.
#[test]
fn pawn_attack_span_matches_the_per_piece_union() {
    const FIXTURES: [&str; 14] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq -",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - -",
        "4k3/n7/4P3/8/8/8/8/4K3 w - -",
        "4k3/4n3/4P3/8/8/8/8/4K3 w - -",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - -",
        "r3k1r1/pp3ppp/2n1b3/q1pp2B1/8/P1Q2NP1/1PP2P1P/2KRR3 w q -",
        "4k3/8/5q2/3N4/8/8/8/4K3 w - -",
        "6k1/5ppp/8/8/8/8/PPP5/1K1R4 b - -",
        "2r3k1/6pp/4pp2/1N2P3/1PP5/1K3P2/8/3q4 w - -",
        "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - -",
        "1Q3b2/2Q5/3P2k1/5pp1/3n4/3q4/KP6/8 b - -",
        "1B1Q1b2/1p2pk2/p1q2pp1/P1Pp3p/3P3P/4P3/5PP1/6K1 b - -",
    ];
    for fen in FIXTURES {
        let position = Position::from_fen(fen).expect("fixture parses");
        for color in [Color::White, Color::Black] {
            let piece = Piece::new(color, PieceKind::Pawn);
            let pawns = position.piece_bitboard(piece);
            let mut expected = 0_u64;
            for square in Square::in_bitboard(pawns) {
                expected |= position.attacks_for_piece(square, piece);
            }
            assert_eq!(
                pawn_attack_mask(color, pawns),
                expected,
                "mask mismatch for {color:?} on {fen}"
            );
        }
    }
}

/// Used for proving the magic-bitboard slider attacks the evaluator now
/// reads are bit-identical to the ray walk they replaced.
///
/// `STR-20260812-386` pointed the evaluator at the move generator's magic
/// tables. That is a throughput change only if the bitboards are exactly
/// the same, and every evaluation term downstream — mobility, threats,
/// king pressure, outposts — consumes them, so a single differing bit
/// would silently change the evaluation rather than fail loudly.
///
/// The sweep is exhaustive over origin squares and, for each, over a
/// deterministic spread of occupancies: empty, full, and a xorshift
/// sequence that fills the board at every density. Sparse and dense
/// occupancies exercise different ray-termination paths, so both matter.
#[test]
fn magic_slider_attacks_match_the_ray_walk() {
    let mut state = 0x2026_0812_0386_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for index in 0..64_u8 {
        let square = board_square(index);
        let mut occupancies = vec![0_u64, u64::MAX];
        for _ in 0..256 {
            let dense = next();
            // Intersecting successive draws walks the density from about
            // half the board down to nearly empty.
            occupancies.push(dense);
            occupancies.push(dense & next());
            occupancies.push(dense | next());
        }
        for occupancy in occupancies {
            assert_eq!(
                diagonal_attacks(square, occupancy),
                ray_walk_diagonal_attacks(square, occupancy),
                "bishop mismatch at square {index} under occupancy {occupancy:#018x}"
            );
            assert_eq!(
                orthogonal_attacks(square, occupancy),
                ray_walk_orthogonal_attacks(square, occupancy),
                "rook mismatch at square {index} under occupancy {occupancy:#018x}"
            );
        }
    }
}

/// Used for proving the `STR-20260811-368` space term is exactly
/// antisymmetric under colour mirroring.
///
/// A space term is built from per-colour rank directions and central
/// files, which is precisely the shape that produced an asymmetric
/// bishop-pawn term once before. The released evaluator's own mirror audit
/// cannot catch a regression here, because the term is inert at the
/// released weight, so the antisymmetry is pinned directly.
#[test]
fn space_term_is_exactly_antisymmetric_under_colour_mirroring() {
    const PAIRS: [(&str, &str); 3] = [
        (
            "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
            "r1bq1rk1/pp3ppp/2nbpn2/3p4/3P4/2N1PN2/PP2BPPP/R1BQ1RK1 b - - 0 9",
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/pppbbppp/2n2q1P/1P2p3/3pn3/BN2PNP1/P1PPQPB1/R3K2R b KQkq - 0 1",
        ),
        (
            "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/3p4/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ),
    ];
    let mut moved = false;
    for (fen, mirror) in PAIRS {
        let position = Position::from_fen(fen).expect("fixture parses");
        let mirrored = Position::from_fen(mirror).expect("mirror fixture parses");
        let direct = space_term(&position, game_phase(&position), 64);
        let reflected = space_term(&mirrored, game_phase(&mirrored), 64);
        assert_eq!(direct, -reflected, "space term is asymmetric on {fen}");
        moved |= direct != 0;
    }
    // A term that is identically zero would satisfy antisymmetry
    // vacuously, so at least one fixture must actually score.
    assert!(moved, "space term never fired on any fixture");
    // The start position is symmetric, so it must score exactly zero.
    let start = Position::start();
    assert_eq!(space_term(&start, game_phase(&start), 64), 0);
}

/// Used for locking STR-306 search determinism to a passer-active root and
/// the 16-MiB-equivalent table used by its UCI preflight.
#[test]
fn passed_pawn_curve_candidate_has_a_deterministic_fixed_node_signature() {
    let position = Position::from_fen("4k3/n7/4P3/8/8/8/8/4K3 w - - 0 1").unwrap();
    let first =
        AlphaBeta::with_tt_entries(Classical::research_passed_pawn_curve_candidate(), 1 << 19)
            .search(&position, SearchLimits::depth(64).with_nodes(10_000))
            .unwrap();
    let second =
        AlphaBeta::with_tt_entries(Classical::research_passed_pawn_curve_candidate(), 1 << 19)
            .search(&position, SearchLimits::depth(64).with_nodes(10_000))
            .unwrap();

    assert_eq!(first.best_move, second.best_move);
    assert_eq!(first.score, second.score);
    assert_eq!(first.depth, second.depth);
    assert_eq!(first.nodes, second.nodes);
    assert_eq!(first.principal_variation, second.principal_variation);
    assert_eq!(
        first.best_move.map(|mv| mv.to_string()).as_deref(),
        Some("e6e7")
    );
    // Score and line re-pinned 2026-08-12 by `STR-20260811-379`'s
    // promotion of the removed quiet ordering prior, then again by
    // `STR-20260812-392`'s fitted evaluator weights, which also cost this
    // sparse endgame one ply at the same node budget.
    // Re-pinned twice on 2026-08-18: by `STR-20260818-426`'s reduction
    // floor, then back when that was reverted for failing at depth. The
    // value returned to its pre-floor figure exactly, which is what a clean
    // revert should do. Evaluation was never involved -- cohort checksum
    // has stayed -484184 throughout.
    //
    // Re-pinned 2026-08-21 by `STR-20260821-435`: reducing the root
    // re-search by a ply per consecutive fail high changes which nodes the
    // 10,000 are spent on, so the score this budget reaches moves. The
    // best move `e6e7` is unchanged. Evaluation is again uninvolved --
    // that promotion edits `alpha_beta.rs` only.
    // Re-pinned 2026-09-20 by the hindsight depth adjustment.
    // Re-pinned 2026-09-21 by the ttPv candidate (queue mechanism 6).
    // Re-pinned 2026-09-22 by the rule-50 bucketed key (queue mechanism 5).
    // Re-pinned 2026-10-20 by lesser-piece threat ordering (`STR-20261020-923`,
    // landed in the composite `STR-20261020-929`); `e6e7` is unchanged.
    // Re-pinned 2026-10-20 by the double singular extension; `e6e7` is
    // unchanged.
    // Re-pinned by the four-ply continuation table in quiet ordering
    // (`STR-20261021-932`, landed in the second composite `STR-20261021-941`);
    // `e6e7` is unchanged.
    assert_eq!(first.score, -176);
    // Depth re-pinned 2026-08-08 by `STR-20260807-348`'s promotion: the
    // 10,000 nodes. Re-pinned again 2026-08-10 by `STR-20260808-357`'s
    // promotion, which reaches one ply *more* for the same budget because
    // a deeper null-move reduction is strictly less work. The best move is
    // unchanged by both.
    //
    // Re-pinned 2026-08-21 by `STR-20260821-435`, which reaches one ply
    // MORE for the same budget. That direction is the mechanism's whole
    // claim: a shortened re-search after a fail high spends fewer nodes
    // per aspiration miss, leaving more of the 10,000 for depth.
    // Re-pinned 2026-10-20 by lesser-piece threat ordering, which spends
    // the same 10,000 nodes reaching two plies less in this sparse ending,
    // then by the double singular extension, which wins one of them back.
    assert_eq!(first.depth, 12);
    assert_eq!(first.nodes, 10_000);
    assert_eq!(
        first
            .principal_variation
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        // Re-pinned 2026-08-21 by `STR-20260821-435`. The line diverges at
        // black's first reply and is a different defensive try at the same
        // length; the engine's move `e6e7` is unchanged, which is the
        // assertion that matters for this fixture.
        // Re-pinned 2026-10-20 by lesser-piece threat ordering, then by the
        // double singular extension, then by the four-ply continuation
        // table in quiet ordering, a line one move shorter.
        [
            "e6e7", "a7b5", "e1d2", "b5d6", "d2d3", "d6f5", "d3e4", "f5g3", "e4f3", "g3h5", "f3e4",
            "h5f6", "e4e5", "f6d7", "e5e6"
        ]
    );
}

/// Used for verifying that every STR-293 feature negates under an exact
/// vertical color reflection while the phase remains unchanged.
#[test]
fn passed_pawn_features_are_color_symmetric() {
    let white = Position::from_fen("k7/8/8/4P3/8/8/8/4K3 w - - 0 1").unwrap();
    let black = Position::from_fen("4k3/8/8/8/4p3/8/8/K7 b - - 0 1").unwrap();
    let white = Classical::research_passed_pawn_features(&white);
    let black = Classical::research_passed_pawn_features(&black);

    assert_eq!(white.current_bonus, 86);
    assert_eq!(white.rank_pressure, 4);
    assert_eq!(white.safe_advance, 4);
    assert_eq!(white.safe_path, 4);
    assert_eq!(white.current_bonus, -black.current_bonus);
    assert_eq!(white.rank_pressure, -black.rank_pressure);
    assert_eq!(white.blocked_advance, -black.blocked_advance);
    assert_eq!(white.unsafe_advance, -black.unsafe_advance);
    assert_eq!(white.safe_advance, -black.safe_advance);
    assert_eq!(white.defended_advance, -black.defended_advance);
    assert_eq!(white.safe_path, -black.safe_path);
    assert_eq!(white.own_king_distance, -black.own_king_distance);
    assert_eq!(white.enemy_king_distance, -black.enemy_king_distance);
    assert_eq!(white.rook_behind, -black.rook_behind);
    assert_eq!(white.outside_file, -black.outside_file);
    assert_eq!(white.square_rule, -black.square_rule);
    assert_eq!(white.phase, black.phase);
}

/// Used for verifying that blocked, unsafe, and safe immediate advances
/// form one mutually exclusive partition of advanced passer mass.
#[test]
fn passed_pawn_advance_states_are_mutually_exclusive() {
    let blocked = Position::from_fen("k7/8/4n3/4P3/8/8/8/4K3 w - - 0 1").unwrap();
    let unsafe_front = Position::from_fen("7k/8/r7/4P3/8/8/8/4K3 w - - 0 1").unwrap();
    let safe = Position::from_fen("k7/8/8/4P3/8/8/8/4K3 w - - 0 1").unwrap();

    let blocked = Classical::research_passed_pawn_features(&blocked);
    let unsafe_front = Classical::research_passed_pawn_features(&unsafe_front);
    let safe = Classical::research_passed_pawn_features(&safe);
    assert_eq!(
        [
            blocked.blocked_advance,
            blocked.unsafe_advance,
            blocked.safe_advance,
        ],
        [4, 0, 0]
    );
    assert_eq!(
        [
            unsafe_front.blocked_advance,
            unsafe_front.unsafe_advance,
            unsafe_front.safe_advance,
        ],
        [0, 4, 0]
    );
    assert_eq!(
        [safe.blocked_advance, safe.unsafe_advance, safe.safe_advance,],
        [0, 0, 4]
    );
    for features in [blocked, unsafe_front, safe] {
        assert_eq!(
            features.blocked_advance + features.unsafe_advance + features.safe_advance,
            features.rank_pressure
        );
    }
}

/// Used for isolating own defense and complete promotion-path safety from
/// the immediate safe-advance classification.
#[test]
fn passed_pawn_defense_and_path_features_are_independent() {
    let position = Position::from_fen("k7/8/8/4P3/8/1B6/8/4K3 w - - 0 1").unwrap();
    let features = Classical::research_passed_pawn_features(&position);
    assert_eq!(features.safe_advance, 4);
    assert_eq!(features.defended_advance, 4);
    assert_eq!(features.safe_path, 4);
    assert_eq!(features.unsafe_advance, 0);
    assert_eq!(features.blocked_advance, 0);
}

/// Used for proving the low-cost scoring traversal reproduces exactly the
/// five corresponding columns from the complete research extractor.
#[test]
fn passed_pawn_candidate_fast_path_matches_research_columns() {
    for fen in [
        "k7/8/4n3/4P3/8/8/8/4K3 w - - 0 1",
        "7k/8/r7/4P3/8/8/8/4K3 w - - 0 1",
        "k7/8/8/4P3/8/1B6/8/4K3 w - - 0 1",
        "r7/8/8/8/1k6/p7/8/7K b - - 0 1",
        "k7/8/3p4/4P3/8/8/8/4K3 w - - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let phase = game_phase(&position);
        let attacks = AttackMaps::build(&position);
        let pawn_files = pawn_file_masks(&position);
        let (_, cheap) =
            pawn_structure_and_passed_candidate_features(&position, pawn_files, &attacks, phase);
        let full = passed_pawn_features(&position, &attacks, phase);
        assert_eq!(cheap.blocked_advance, full.blocked_advance);
        assert_eq!(cheap.unsafe_advance, full.unsafe_advance);
        assert_eq!(cheap.safe_advance, full.safe_advance);
        assert_eq!(cheap.defended_advance, full.defended_advance);
        assert_eq!(cheap.outside_file, full.outside_file);
        assert_eq!(cheap.phase, full.phase);
        assert_eq!(
            passed_pawn_fast_candidate_delta(cheap),
            passed_pawn_candidate_delta(full)
        );
    }
}

/// Used for isolating king distance, rook support, outside-file distance,
/// and the no-piece pawn-race flag on one advanced passer.
#[test]
fn passed_pawn_context_features_have_bounded_named_units() {
    let position = Position::from_fen("7k/8/P7/1K6/8/8/8/R7 w - - 0 1").unwrap();
    let features = Classical::research_passed_pawn_features(&position);
    assert_eq!(features.rank_pressure, 9);
    assert_eq!(features.own_king_distance, 6);
    assert_eq!(features.enemy_king_distance, 21);
    assert_eq!(features.rook_behind, 9);
    assert_eq!(features.outside_file, 63);
    assert_eq!(features.square_rule, 9);
}

/// Used for verifying the rank-four gate and true-passer recognition
/// independently of all fitted scoring.
#[test]
fn passed_pawn_geometry_stays_zero_below_rank_four_and_for_non_passers() {
    let low = Position::from_fen("k7/8/8/8/8/4P3/8/4K3 w - - 0 1").unwrap();
    let low = Classical::research_passed_pawn_features(&low);
    assert_eq!(low.current_bonus, 26);
    assert_eq!(low.rank_pressure, 0);
    assert_eq!(low.blocked_advance, 0);
    assert_eq!(low.unsafe_advance, 0);
    assert_eq!(low.safe_advance, 0);
    assert_eq!(low.safe_path, 0);
    assert_eq!(low.own_king_distance, 0);
    assert_eq!(low.enemy_king_distance, 0);

    let opposed = Position::from_fen("k7/8/3p4/4P3/8/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(
        Classical::research_passed_pawn_features(&opposed),
        PassedPawnFeatures::default()
    );
}

/// Used for locking the rounded STR-295 phase vector to simple one-column
/// inputs independently of board geometry.
#[test]
fn passed_pawn_candidate_uses_the_fitted_integer_vector() {
    let blocked_mg = PassedPawnFeatures {
        blocked_advance: 1,
        phase: MAX_PHASE,
        ..PassedPawnFeatures::default()
    };
    let unsafe_mg = PassedPawnFeatures {
        unsafe_advance: 1,
        phase: MAX_PHASE,
        ..PassedPawnFeatures::default()
    };
    let outside_eg = PassedPawnFeatures {
        outside_file: 1,
        phase: 0,
        ..PassedPawnFeatures::default()
    };
    assert_eq!(passed_pawn_candidate_delta(blocked_mg), -2);
    assert_eq!(passed_pawn_candidate_delta(unsafe_mg), -10);
    assert_eq!(passed_pawn_candidate_delta(outside_eg), 1);
    assert_eq!(
        passed_pawn_candidate_delta(PassedPawnFeatures::default()),
        0
    );
}

/// Used for verifying exact research isolation and color symmetry on a
/// board activating safe advance and outside-file context.
#[test]
fn passed_pawn_candidate_changes_only_the_pawn_term_and_is_symmetric() {
    let white = Position::from_fen("7k/8/P7/1K6/8/8/8/R7 w - - 0 1").unwrap();
    let black = Position::from_fen("r7/8/8/8/1k6/p7/8/7K b - - 0 1").unwrap();

    for (position, sign) in [(&white, 1), (&black, -1)] {
        let features = Classical::research_passed_pawn_features(position);
        let delta = passed_pawn_candidate_delta(features);
        let released = Classical::research_passed_pawn_breakdown(position, false);
        let candidate = Classical::research_passed_pawn_breakdown(position, true);
        assert_eq!(candidate.pawns - released.pawns, delta);
        assert_eq!(candidate.material, released.material);
        assert_eq!(candidate.piece_square, released.piece_square);
        assert_eq!(candidate.bishops, released.bishops);
        assert_eq!(candidate.rooks, released.rooks);
        assert_eq!(candidate.kings, released.kings);
        assert_eq!(candidate.mobility, released.mobility);
        assert_eq!(candidate.activity, released.activity);
        assert_eq!(candidate.threats, released.threats);
        assert_eq!(candidate.king_pressure, released.king_pressure);
        assert_eq!(candidate.tempo, released.tempo);
        assert_eq!(delta.signum(), sign);
    }

    let white_delta = passed_pawn_candidate_delta(Classical::research_passed_pawn_features(&white));
    let black_delta = passed_pawn_candidate_delta(Classical::research_passed_pawn_features(&black));
    assert_eq!(white_delta, -black_delta);
}

/// Used for pinning the one way a research breakdown may differ from the
/// shipped one.
///
/// `Classical::breakdown` applies [`promoted_capacity_delta`] *after*
/// `breakdown_with_attack_state`; the `research_*_breakdown` constructors
/// call the inner path and so do not. The three arms below take the same
/// flags as `breakdown` (`true, true, false`), so that omission is the only
/// difference they are allowed to have.
///
/// The divergence arrived in `bec14e9` on 2026-08-17, thirteen days after
/// `STR-299`'s extractor output was frozen, and nothing noticed: the
/// profile ingestion pins its input's SHA-256, so the emitter is never
/// re-run against its own consumer (`DIAG-20260919-842`).
///
/// This does **not** assert that the divergence is correct; it remains an
/// explicit maintainer decision. The test pins it exactly, so a *second*
/// post-processing step added to `breakdown` fails here instead of
/// silently widening the gap.
#[test]
fn research_breakdowns_differ_from_the_release_only_by_promoted_capacity() {
    let positions = [
        Position::start(),
        Position::from_fen("r1bqkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 7")
            .unwrap(),
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap(),
        Position::from_fen("4rrk1/pp1n1ppp/2p1bn2/q7/3P4/2N1PN1P/PPQ1BPP1/3R1RK1 w - - 0 15")
            .unwrap(),
        Position::from_fen("6k1/5ppp/8/1P6/8/5PPP/6K1/8 w - - 0 1").unwrap(),
        Position::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap(),
        // These two carry a non-zero king-pawn-file term (+5 and -4). The
        // six above do not, and without them dropping `breakdown`'s
        // `kings` step passed this test -- the `TEST-20260918-785` defect,
        // a check that never runs the case it exists for.
        Position::from_fen("1B1k1b1r/1p2p2p/p1p1Pp2/2P3p1/3qN1Q1/7P/P4PP1/n5K1 w - - 0 1").unwrap(),
        Position::from_fen("1B1k4/2p1r1bp/3p4/3B4/P1PP3n/5pNb/5P1P/3R2K1 w - - 0 1").unwrap(),
    ];
    for position in positions {
        let released = Classical::breakdown(&position);
        let (connected, king_file) = promoted_capacity_delta(&position, game_phase(&position));
        let arms = [
            (
                "pawn_structure",
                Classical::research_pawn_structure_breakdown(&position, false),
            ),
            (
                "threats",
                Classical::research_threat_breakdown(&position, false),
            ),
            (
                "king_danger",
                Classical::research_king_danger_breakdown(&position, true),
            ),
        ];
        for (name, arm) in arms {
            assert_eq!(arm.pawns + connected, released.pawns, "{name} pawns");
            assert_eq!(arm.kings + king_file, released.kings, "{name} kings");
            assert_eq!(arm.material, released.material, "{name} material");
            assert_eq!(
                arm.piece_square, released.piece_square,
                "{name} piece_square"
            );
            assert_eq!(arm.bishops, released.bishops, "{name} bishops");
            assert_eq!(arm.rooks, released.rooks, "{name} rooks");
            assert_eq!(arm.mobility, released.mobility, "{name} mobility");
            assert_eq!(arm.activity, released.activity, "{name} activity");
            assert_eq!(arm.threats, released.threats, "{name} threats");
            assert_eq!(
                arm.king_pressure, released.king_pressure,
                "{name} king_pressure"
            );
            assert_eq!(arm.tempo, released.tempo, "{name} tempo");
        }
    }
}

/// Used for verifying that the candidate's symmetric term clamp cannot be
/// exceeded even by synthetic research features outside legal-board bounds.
#[test]
fn passed_pawn_candidate_delta_is_symmetric_and_bounded() {
    let positive = PassedPawnFeatures {
        outside_file: 1_000_000,
        phase: MAX_PHASE,
        ..PassedPawnFeatures::default()
    };
    let negative = PassedPawnFeatures {
        outside_file: -positive.outside_file,
        phase: MAX_PHASE,
        ..PassedPawnFeatures::default()
    };
    assert_eq!(
        passed_pawn_candidate_delta(positive),
        PASSED_REALIZATION_TERM_LIMIT
    );
    assert_eq!(
        passed_pawn_candidate_delta(negative),
        -PASSED_REALIZATION_TERM_LIMIT
    );
}

/// Used for verifying that the low-rank/no-passer gate makes the research
/// candidate exactly equal to the released scorer.
#[test]
fn passed_pawn_candidate_is_inert_without_advanced_true_passers() {
    for fen in [
        "k7/8/8/8/8/4P3/8/4K3 w - - 0 1",
        "k7/8/3p4/4P3/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        assert_eq!(
            Classical::research_passed_pawn_breakdown(&position, false),
            Classical::research_passed_pawn_breakdown(&position, true)
        );
    }
}

/// Used for verifying STR-296's color-invariant inputs and white-relative
/// output under an exact vertical army reflection.
#[test]
fn initiative_features_are_color_symmetric() {
    let white = Position::from_fen("8/2k5/6p1/3P4/8/5K2/P7/8 w - - 0 1").unwrap();
    let black = Position::from_fen("8/p7/5k2/8/3p4/6P1/2K5/8 b - - 0 1").unwrap();
    let white = Classical::research_initiative_features(&white, 200);
    let black = Classical::research_initiative_features(&black, -200);

    assert_eq!(white.sign, 1);
    assert_eq!(black.sign, -1);
    assert_eq!(white.intercept, 1);
    assert_eq!(white.total_pawns, 3);
    assert_eq!(white.outflanking, -1);
    assert_eq!(white.infiltration, 0);
    assert_eq!(white.both_flanks, 1);
    assert_eq!(white.pawn_endgame, 1);
    assert_eq!(white.phase, 0);
    assert_eq!(white.candidate_delta, 9);
    assert_eq!(white.intercept, black.intercept);
    assert_eq!(white.total_pawns, black.total_pawns);
    assert_eq!(white.outflanking, black.outflanking);
    assert_eq!(white.infiltration, black.infiltration);
    assert_eq!(white.both_flanks, black.both_flanks);
    assert_eq!(white.pawn_endgame, black.pawn_endgame);
    assert_eq!(white.phase, black.phase);
    assert_eq!(white.candidate_delta, -black.candidate_delta);
}

/// Used for isolating both-flank, infiltration, and pure-pawn predicates.
#[test]
fn initiative_board_predicates_have_exact_boolean_units() {
    let both = Position::from_fen("4k3/8/8/8/8/8/P6P/4K3 w - - 0 1").unwrap();
    let infiltrated = Position::from_fen("4k3/8/8/4K3/8/8/8/8 w - - 0 1").unwrap();
    let with_rook = Position::from_fen("4k3/8/8/8/8/8/P6P/R3K3 w - - 0 1").unwrap();

    let both = Classical::research_initiative_features(&both, 100);
    assert_eq!(both.both_flanks, 1);
    assert_eq!(both.infiltration, 0);
    assert_eq!(both.pawn_endgame, 1);
    let infiltrated = Classical::research_initiative_features(&infiltrated, 100);
    assert_eq!(infiltrated.infiltration, 1);
    assert_eq!(infiltrated.both_flanks, 0);
    assert_eq!(infiltrated.pawn_endgame, 1);
    let with_rook = Classical::research_initiative_features(&with_rook, 100);
    assert_eq!(with_rook.both_flanks, 1);
    assert_eq!(with_rook.pawn_endgame, 0);
}

/// Used for proving missing king inputs cannot leak a partial geometry.
#[test]
fn initiative_missing_king_geometry_is_zero() {
    let e1 = Square::E1;
    let e8 = Square::E8;
    assert_eq!(initiative_king_geometry(None, Some(e8)), (0, 0));
    assert_eq!(initiative_king_geometry(Some(e1), None), (0, 0));
    assert_eq!(initiative_king_geometry(None, None), (0, 0));
    assert_eq!(initiative_king_geometry(Some(e1), Some(e8)), (-7, 0));
}

/// Used for locking zero-MG tapering and the fitted integer coefficients.
#[test]
fn initiative_candidate_uses_zero_mg_and_fitted_endgame_vector() {
    let ending = InitiativeFeatures {
        intercept: 1,
        phase: 0,
        ..InitiativeFeatures::default()
    };
    let middle = InitiativeFeatures {
        phase: MAX_PHASE,
        ..ending
    };
    let halfway = InitiativeFeatures {
        phase: MAX_PHASE / 2,
        ..ending
    };
    assert_eq!(initiative_candidate_delta(ending, 200), -24);
    assert_eq!(initiative_candidate_delta(halfway, 200), -12);
    assert_eq!(initiative_candidate_delta(middle, 200), 0);
}

/// Used for verifying the zero-score rule and winner-preserving cap.
#[test]
fn initiative_candidate_cannot_reverse_the_preexisting_score() {
    let adverse = InitiativeFeatures {
        intercept: 1,
        phase: 0,
        ..InitiativeFeatures::default()
    };
    assert_eq!(initiative_candidate_delta(adverse, 0), 0);
    assert_eq!(initiative_candidate_delta(adverse, 10), -10);
    assert_eq!(initiative_candidate_delta(adverse, -10), 10);
    assert_eq!(10 + initiative_candidate_delta(adverse, 10), 0);
    assert_eq!(-10 + initiative_candidate_delta(adverse, -10), 0);
}

/// Used for exercising both sides of STR-296's synthetic drift guard.
#[test]
fn initiative_candidate_delta_is_symmetric_and_bounded() {
    let positive = InitiativeFeatures {
        total_pawns: 1_000_000,
        phase: 0,
        ..InitiativeFeatures::default()
    };
    let negative = InitiativeFeatures {
        total_pawns: -1_000_000,
        phase: 0,
        ..InitiativeFeatures::default()
    };
    assert_eq!(
        initiative_candidate_delta(positive, 10_000),
        INITIATIVE_TERM_LIMIT
    );
    assert_eq!(
        initiative_candidate_delta(negative, 10_000),
        -INITIATIVE_TERM_LIMIT
    );
    assert_eq!(
        initiative_candidate_delta(positive, -10_000),
        -INITIATIVE_TERM_LIMIT
    );
}

/// Used for proving the disabled STR-296 arm is the exact STR-280
/// baseline and the production evaluator remains separately selected.
#[test]
fn initiative_research_false_is_exact_composed_baseline() {
    for fen in [
        "4k3/8/8/8/8/8/P6P/4K3 w - - 0 1",
        "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2N1BN2/PPP2PPP/R2Q1RK1 w kq - 4 10",
    ] {
        let position = Position::from_fen(fen).unwrap();
        assert_eq!(
            Classical::research_initiative_evaluate_position(&position, false),
            Classical::research_king_danger_evaluate_position(&position, true)
        );
        assert_eq!(
            Classical::evaluate_position(&position),
            finalize_classical_white_score(
                &position,
                Classical::breakdown(&position).white_score()
            )
        );
    }
}

/// Check every combination of empty, single and stacked files against
/// independent file counts. Include the two edges and stacks up to six deep.
#[test]
fn pawn_file_masks_match_individual_file_penalties() {
    for mut pattern in 0..3_usize.pow(8) {
        let mut counts = [0; 8];
        let mut pawns = 0_u64;
        for (file, count) in counts.iter_mut().enumerate() {
            *count = match pattern % 3 {
                0 => 0,
                1 => 1,
                _ => 2 + file % 5,
            };
            pattern /= 3;
            for rank in 0..*count {
                pawns |= 1_u64 << ((1 + (file + rank) % 6) * 8 + file);
            }
        }
        let mut extra = 0;
        let mut isolated = 0;
        for (file, &count) in counts.iter().enumerate() {
            extra += count.saturating_sub(1);
            if (file == 0 || counts[file - 1] == 0) && (file == 7 || counts[file + 1] == 0) {
                isolated += count;
            }
        }
        let files = occupied_pawn_files(pawns);
        assert_eq!(
            pawns::pawn_defects(pawns, files),
            (
                i32::try_from(extra).unwrap(),
                i32::try_from(isolated).unwrap()
            ),
            "{counts:?}"
        );
    }
}

/// A file can contain multiple promoted rooks. Each rook earns its own bonus.
#[test]
fn rook_file_bonuses_count_pieces_on_shared_files() {
    for fen in [
        "4k3/p7/8/8/R6R/R6R/8/4K3 w - - 0 1",
        "4k3/8/1r4r1/1r4r1/8/8/1P4p1/4K3 b - - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let mut expected = 0;
        for color in [Color::White, Color::Black] {
            for rook in
                Square::in_bitboard(position.piece_bitboard(Piece::new(color, PieceKind::Rook)))
            {
                let on_file = |side| {
                    Square::in_bitboard(position.piece_bitboard(Piece::new(side, PieceKind::Pawn)))
                        .any(|pawn| pawn.file() == rook.file())
                };
                if !on_file(color) {
                    let bonus = if on_file(color.opposite()) {
                        *Release.rook_semi_open_file()
                    } else {
                        *Release.rook_open_file()
                    };
                    expected += color_sign(color) * bonus;
                }
            }
        }
        assert_eq!(Classical::breakdown(&position).rooks, expected);
    }
}

/// The three material classes count both colours, with promoted material
/// capped at the opening phase. Check against the original per-piece sum.
#[test]
fn game_phase_counts_mixed_armies_and_caps_promotions() {
    for fen in [
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/rb6/6n1/8/8/5N2/2BQ4/4K3 b - - 0 1",
        "3qk3/1r5r/8/8/8/8/2RR4/1QQ1KQQ1 w - - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let mut expected = 0;
        for square in Square::in_bitboard(position.occupancy()) {
            expected += match position.piece_at(square).unwrap().kind {
                PieceKind::Knight | PieceKind::Bishop => 1,
                PieceKind::Rook => 2,
                PieceKind::Queen => 4,
                PieceKind::Pawn | PieceKind::King => 0,
            };
        }
        assert_eq!(game_phase(&position), expected.min(MAX_PHASE), "{fen}");
    }
}
