//! Checks against the repository's real networks: incremental state, refresh caches and activation density.

use super::*;
use crate::loader_error::mutation::{sweep, Shape};

/// Used for verifying repository-model predictions against Java golden
/// values on a FEN suite.
#[test]
#[ignore = "loads the large repository Stockfish model; run explicitly in release mode"]
fn fixture_nnue_repository_current_big_model_matches_java_golden() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    assert_eq!(network.info().hash, 0x0256_acdf);
    let cases = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            UpstreamPrediction {
                psqt: 0,
                positional: 9,
            },
        ),
        (
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1",
            UpstreamPrediction {
                psqt: 32,
                positional: 65,
            },
        ),
        (
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R b KQkq - 0 1",
            UpstreamPrediction {
                psqt: -105,
                positional: 108,
            },
        ),
        (
            "r3k2r/pppq1ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            UpstreamPrediction {
                psqt: 0,
                positional: 33,
            },
        ),
        (
            "rnbqkb1r/pp2pppp/3p1n2/2pP4/4P3/8/PPP2PPP/RNBQKBNR w KQkq c6 0 1",
            UpstreamPrediction {
                psqt: 31,
                positional: 214,
            },
        ),
        (
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            UpstreamPrediction {
                psqt: 48,
                positional: -22,
            },
        ),
        (
            "8/8/4k3/8/2pP4/8/B6b/4K3 b - d3 0 1",
            UpstreamPrediction {
                psqt: 68,
                positional: -89,
            },
        ),
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N1P/1PP1QPP1/R4RK1 w - - 0 1",
            UpstreamPrediction {
                psqt: 121,
                positional: 130,
            },
        ),
        (
            "8/5k2/8/8/8/3K4/4P3/8 w - - 0 1",
            UpstreamPrediction {
                psqt: 132,
                positional: 1_019,
            },
        ),
        (
            "2r3k1/5ppp/8/8/8/8/5PPP/2R3K1 w - - 0 1",
            UpstreamPrediction {
                psqt: 0,
                positional: 7,
            },
        ),
    ];
    for (fen, expected) in cases {
        let position = Position::from_fen(fen).unwrap();
        assert_eq!(network.predict(&position), expected, "{fen}");
        let score = network.evaluate_internal_units(&position);
        assert_eq!(score, expected.internal_units(), "{fen}");
        // Check the legacy network API on the same golden positions.
        #[allow(deprecated)]
        let legacy = network.evaluate_centipawns(&position);
        assert_eq!(score, legacy, "{fen}");
    }
}

/// Used for verifying incremental evaluation against full rebuilds
/// across special moves and a null move.
#[test]
#[ignore = "loads the large repository Stockfish model; run explicitly in release mode"]
fn fixture_nnue_repository_incremental_state_matches_full_rebuild_on_special_moves() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    let transitions = [
        ("4k3/8/8/8/8/8/3P4/4K3 w - - 0 1", "e1f2"),
        ("4k3/8/8/8/8/8/3P4/4K3 w - - 0 1", "e1d1"),
        ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
        ("6k1/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7e8q"),
        ("4k3/8/8/8/8/8/8/R1K4R w HA - 0 1", "c1g1"),
        ("4k3/8/8/8/8/8/8/6KR w H - 0 1", "g1h1"),
    ];
    for (fen, move_text) in transitions {
        assert_lazy_special_transition(&network, fen, move_text);
    }

    let mut position = Position::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1").unwrap();
    let mut evaluator = evaluator_with_forced_incremental_state(&network, &position, 4);
    assert_eq!(
        evaluator.evaluate_at(&position, 0),
        network.evaluate_internal_units(&position),
        "null-move root"
    );
    let before_null = {
        let state = evaluator.search.first().unwrap();
        (
            state.counters.threat_parent_materializations,
            state.counters.threat_perspective_refreshes,
            state.counters.threat_changed_rows,
        )
    };
    let _undo = position.make_null().unwrap();
    evaluator.null_move_played(1);
    assert_eq!(
        evaluator.evaluate_at(&position, 1),
        network.evaluate_internal_units(&position),
        "null-move child"
    );
    let after_null = evaluator.search.first().unwrap();
    assert_eq!(
        (
            after_null.counters.threat_parent_materializations,
            after_null.counters.threat_perspective_refreshes,
            after_null.counters.threat_changed_rows,
        ),
        before_null,
        "null move must retain the parent's accurate threat slot"
    );
}

/// Used for verifying that one normal move activates lazy threat
/// materialization exactly once. Used for verifying the incremental search
/// state over a search-shaped walk, not just the nine special transitions
/// pinned above.
///
/// The evaluator keeps `HalfKA` incrementally and materializes
/// `FullThreats` lazily, both indexed by ply, so a defect can need a
/// particular *sequence* — a deep branch, then a shallower one that
/// overwrites the state a deeper ply left behind — rather than a
/// particular move. This walks a deterministic tree of roots, making and
/// unmaking moves the way alpha-beta does, and requires the incremental
/// evaluation to equal a from-scratch one at every node.
#[test]
#[ignore = "loads the large repository model"]
fn fixture_nnue_repository_incremental_state_matches_a_search_shaped_walk() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    let roots = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "6k1/4P3/8/8/8/8/8/4K3 w - - 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = move |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(state >> 33).unwrap_or(0) % bound.max(1)
    };
    let mut nodes = 0_usize;
    let mut nulls = 0_usize;
    for fen in roots {
        let mut position = Position::from_fen(fen).unwrap();
        let mut evaluator = UpstreamNnueEvaluator::new(Arc::clone(&network));
        evaluator
            .begin_search(&position, 8)
            .expect("search state must be admitted");
        assert_eq!(
            evaluator.evaluate_at(&position, 0),
            network.evaluate_internal_units(&position),
            "root {fen}"
        );
        // One walk per root, revisiting shallow plies so that a deeper
        // ply's state is overwritten before it is read again.
        for _ in 0..24 {
            let mut line: Vec<(Move, Undo)> = Vec::new();
            while line.len() < 6 {
                let moves = position.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let mv = moves[draw(moves.len())];
                let undo = position.make_move(mv).expect("a legal move must apply");
                let ply = line.len() + 1;
                evaluator.move_played(&position, mv, undo, ply);
                line.push((mv, undo));
                assert_eq!(
                    evaluator.evaluate_at(&position, ply),
                    network.evaluate_internal_units(&position),
                    "{fen}: after {} at ply {ply}",
                    line.iter()
                        .map(|(mv, _)| mv.to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                );
                nodes += 1;
                // A null move, made and evaluated as the search would.
                if ply < 6 && !position.in_check(position.side_to_move()) && draw(4) == 0 {
                    let null_undo = position.make_null().expect("a null move must apply");
                    evaluator.null_move_played(ply + 1);
                    assert_eq!(
                        evaluator.evaluate_at(&position, ply + 1),
                        network.evaluate_internal_units(&position),
                        "{fen}: after a null move at ply {}",
                        ply + 1
                    );
                    position.unmake_null(null_undo);
                    nulls += 1;
                }
            }
            while let Some((mv, undo)) = line.pop() {
                position.unmake_move(mv, undo);
            }
            assert_eq!(
                evaluator.evaluate_at(&position, 0),
                network.evaluate_internal_units(&position),
                "{fen}: back at the root"
            );
        }
    }
    assert!(nodes >= 600, "only {nodes} nodes were walked");
    assert!(nulls >= 10, "only {nulls} null moves were taken");
}

/// Used for verifying incremental/full-rebuild parity on seeded walks
/// run in independent threads.
#[test]
#[ignore = "loads the large repository model and evaluates threaded seeded walks"]
fn fixture_nnue_repository_incremental_seeded_walks_are_thread_independent() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    let roots = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            0x9e37_79b9_7f4a_7c15,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
            0xd1b5_4a32_d192_ed03,
        ),
        (
            "2r2rk1/1bqnbppp/p2ppn2/1p6/3NP3/P1N1B3/1PQ1BPPP/2RR2K1 w - - 4 17",
            0x94d0_49bb_1331_11eb,
        ),
        (
            "rkr5/ppp2ppp/3pp3/8/8/3PP3/PPP2PPP/RKR5 w CAca - 0 1",
            0x2545_f491_4f6c_dd1d,
        ),
    ];
    let handles: Vec<_> = roots
        .into_iter()
        .map(|(fen, seed)| {
            let network = Arc::clone(&network);
            std::thread::spawn(move || assert_incremental_seeded_walk(&network, fen, seed))
        })
        .collect();
    for handle in handles {
        handle.join().expect("incremental parity worker panicked");
    }
}

#[test]
#[ignore = "loads the large repository Stockfish model; run explicitly in release mode"]
fn fixture_nnue_repository_outside_search_bound_uses_full_prediction() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    let mut evaluator = UpstreamNnueEvaluator::new(Arc::clone(&network));
    let root = Position::start();
    let mut child = root.clone();
    let mv = child.parse_uci_move("e2e4").unwrap();
    let undo = child.make_move(mv).unwrap();
    evaluator.begin_search(&root, 2).unwrap();
    assert!(evaluator.uses_incremental_search_state());
    let expected = network.evaluate_internal_units(&child);
    for ply in [2, usize::MAX] {
        assert_eq!(evaluator.evaluate_at(&child, ply), expected);
        evaluator.move_played(&child, mv, undo, ply);
        evaluator.null_move_played(ply);
    }
    evaluator.null_move_played(0);
    evaluator.move_played(&child, mv, undo, 0);
    assert_eq!(
        evaluator.evaluate_at(&root, 0),
        network.evaluate_internal_units(&root)
    );
    evaluator.move_played(&child, mv, undo, 1);
    assert_eq!(evaluator.evaluate_at(&child, 1), expected);
}

/// Used for verifying that a refused `begin_search` drops the previous
/// root's incremental state.
///
/// The ply bound used to be validated before clearing, so after a refused
/// call root A's `HalfKA` slot stayed installed and `evaluate_at` on root
/// B combined A's accumulator with B's board. A caller that followed the
/// documented fallback got a silently wrong score.
#[test]
#[ignore = "loads the large repository Stockfish model; run explicitly in release mode"]
fn fixture_nnue_repository_refused_begin_search_drops_the_previous_root_state() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    let root_a = Position::from_fen(PROFILE_POSITIONS[1].1).unwrap();
    let root_b = Position::from_fen(PROFILE_POSITIONS[2].1).unwrap();
    assert_ne!(
        network.evaluate_internal_units(&root_a),
        network.evaluate_internal_units(&root_b),
        "the two roots must be distinguishable by score"
    );
    for refused in [0, usize::MAX / 2, usize::MAX] {
        let mut evaluator = UpstreamNnueEvaluator::new(Arc::clone(&network));
        evaluator.begin_search(&root_a, 64).unwrap();
        assert!(evaluator.uses_incremental_search_state());
        assert_eq!(
            evaluator.begin_search(&root_b, refused),
            Err(SearchStateError::ResourceExhausted),
            "max_plies {refused}"
        );
        assert!(
            !evaluator.uses_incremental_search_state(),
            "max_plies {refused} left root A's state installed"
        );
        assert_eq!(
            evaluator.evaluate_at(&root_b, 0),
            network.evaluate_internal_units(&root_b),
            "max_plies {refused}"
        );
    }
}

/// Sparse and refused roots close the workspace. A later dense root can
/// reactivate its allocation with its own root accumulators and cold caches.
#[test]
#[ignore = "loads the large repository Stockfish model; run explicitly in release mode"]
fn fixture_nnue_repository_reuses_slots_after_inactive_roots() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    let mut evaluator = UpstreamNnueEvaluator::new(Arc::clone(&network));
    let root_a = Position::start();
    let root_b = Position::from_fen(PROFILE_POSITIONS[1].1).unwrap();
    let sparse = Position::from_fen("7k/8/8/8/8/8/R7/K7 w - - 0 1").unwrap();
    evaluator.begin_search(&root_a, 64).unwrap();

    let mut child = root_a.clone();
    let mv = child.parse_uci_move("e2e4").unwrap();
    let undo = child.make_move(mv).unwrap();
    evaluator.move_played(&child, mv, undo, 1);
    evaluator.evaluate_at(&child, 1);
    let state = &evaluator.search[0];
    let half_ka = state.slots.as_ptr();
    let threats = state.threat_slots.as_ptr();
    let links = state.links.as_ptr();
    assert_eq!(state.links[1].unwrap().parent, 0);
    let refresh = state.refresh_cache.entries.as_ptr();

    evaluator.begin_search(&sparse, 16).unwrap();
    assert!(!evaluator.uses_incremental_search_state());
    assert_eq!(
        evaluator.evaluate_at(&sparse, 0),
        network.evaluate_internal_units(&sparse)
    );
    assert_eq!(
        evaluator.begin_search(&root_b, 0),
        Err(SearchStateError::ResourceExhausted)
    );
    assert!(!evaluator.uses_incremental_search_state());

    evaluator.begin_search(&root_b, 32).unwrap();
    assert!(evaluator.uses_incremental_search_state());
    let state = &evaluator.search[0];
    assert_eq!(state.slots.as_ptr(), half_ka);
    assert_eq!(state.threat_slots.as_ptr(), threats);
    assert_eq!(state.links.as_ptr(), links);
    assert_eq!(state.links.len(), 32);
    assert!(state.links[0].is_none());
    assert_eq!(state.refresh_cache.entries.as_ptr(), refresh);
    assert_eq!(state.active, vec![0; 32]);
    assert!(state.threat_refresh.iter().all(|entry| !entry.valid));
    assert_eq!(
        evaluator.evaluate_at(&root_b, 0),
        network.evaluate_internal_units(&root_b)
    );
}

/// Used for verifying that king-heavy repository-model walks keep
/// incremental evaluation equal to the full rebuild while the refresh
/// cache fires, and that `begin_search` restarts every root from a cold
/// cache.
#[test]
#[ignore = "loads the large repository Stockfish model; run explicitly in release mode"]
fn fixture_nnue_repository_refresh_cache_king_walks_match_full_rebuild_across_searches() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    let mut evaluator = UpstreamNnueEvaluator::new(Arc::clone(&network));
    let roots = [
        (PROFILE_POSITIONS[1].1, 0x9e37_79b9_7f4a_7c15_u64),
        (PROFILE_POSITIONS[2].1, 0xd1b5_4a32_d192_ed03),
    ];
    for (fen, mut random) in roots {
        let mut position = Position::from_fen(fen).unwrap();
        evaluator.begin_search(&position, 64).unwrap();
        {
            let state = evaluator.search.first().unwrap();
            assert_eq!(
                state.counters.half_ka_cached_refreshes, 2,
                "begin_search must rebuild the refresh cache cold for {fen}"
            );
        }
        assert_eq!(
            evaluator.evaluate_at(&position, 0),
            network.evaluate_internal_units(&position),
            "root {fen}"
        );
        for ply in 1..64 {
            let legal = position.legal_moves();
            if legal.is_empty() {
                break;
            }
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            let king_moves: Vec<Move> = legal
                .iter()
                .copied()
                .filter(|mv| {
                    position
                        .piece_at(mv.from())
                        .is_some_and(|piece| piece.kind == PieceKind::King)
                })
                .collect();
            let pool: &[Move] = if king_moves.is_empty() || random % 4 == 0 {
                &legal
            } else {
                &king_moves
            };
            let mv = pool[(random as usize) % pool.len()];
            let undo = position.make_move(mv).unwrap();
            evaluator.move_played(&position, mv, undo, ply);
            assert_eq!(
                evaluator.evaluate_at(&position, ply),
                network.evaluate_internal_units(&position),
                "king walk {fen}, ply {ply}, move {mv}"
            );
        }
        let state = evaluator.search.first().unwrap();
        assert!(
            state.counters.half_ka_cached_refreshes > 2,
            "the king walk from {fen} must exercise the cached refresh path"
        );
    }
}

/// Used for verifying that sibling king moves crossing a file half
/// rebuild their threat perspective from the `FullThreats` rebuild
/// cache, and that the cached rebuild equals the full one.
///
/// A line walk never reaches the cache: once the king has crossed, an
/// ancestor within the seeding gap shares the new orientation. Alpha-beta
/// reaches it through siblings, so each king move that crosses is made,
/// evaluated and unmade from the same parent, as the search would.
#[test]
#[ignore = "loads the large repository Stockfish model; run explicitly in release mode"]
fn fixture_nnue_repository_threat_rebuild_cache_serves_sibling_king_crossings() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let network = Arc::new(UpstreamNnue::load(path).unwrap());
    let roots = [
        "r3k2r/ppp2ppp/2n1bn2/3pp3/3PP3/2N1BN2/PPP2PPP/R3K2R w - - 0 1",
        "r3k2r/pp3ppp/2nbbn2/q1pp4/3P4/2NBPN2/PP3PPP/R1BQK2R b - - 0 1",
    ];
    for fen in roots {
        let mut position = Position::from_fen(fen).unwrap();
        let mut evaluator = UpstreamNnueEvaluator::new(Arc::clone(&network));
        evaluator.begin_search(&position, 8).unwrap();
        assert_eq!(
            evaluator.evaluate_at(&position, 0),
            network.evaluate_internal_units(&position),
            "root {fen}"
        );
        let mover = position.side_to_move();
        let crossings: Vec<Move> = position
            .legal_moves()
            .iter()
            .copied()
            .filter(|mv| {
                position
                    .piece_at(mv.from())
                    .is_some_and(|piece| piece.kind == PieceKind::King)
                    && (mv.from().file() < 4) != (mv.to().file() < 4)
            })
            .collect();
        assert!(
            crossings.len() >= 2,
            "{fen}: {} crossing king moves",
            crossings.len()
        );
        for mv in crossings {
            let undo = position.make_move(mv).unwrap();
            evaluator.move_played(&position, mv, undo, 1);
            assert_eq!(
                evaluator.evaluate_at(&position, 1),
                network.evaluate_internal_units(&position),
                "{fen}: {mv} by {mover:?}"
            );
            position.unmake_move(mv, undo);
        }
        let state = evaluator.search.first().unwrap();
        assert!(
            state.counters.threat_cached_refreshes > 0,
            "{fen}: the second crossing must rebuild from the cache"
        );
    }
}

/// Used for proving no truncation, trailing byte, flipped byte or overwritten
/// header word of the repository's big network makes the loader panic, exhaust
/// memory or accept a file that stops short or runs long.
///
/// Every case that reaches the body costs a full parse of the 85 MiB file, so
/// the sweep is the sparse [`Shape::LARGE`] one.
#[test]
#[ignore = "parses the large repository Stockfish model hundreds of times; run in release mode"]
fn fixture_slow_repository_model_corruption_is_refused_without_panicking() {
    let Some(path) = repository_model_or_skip() else {
        return;
    };
    let seed = std::fs::read(path).unwrap();
    let report = sweep("Stockfish NNUE", &seed, true, Shape::LARGE, |bytes| {
        UpstreamNnue::from_bytes(bytes).is_ok()
    });
    assert!(report.cases > 100, "the sweep shrank: {report:?}");
}
