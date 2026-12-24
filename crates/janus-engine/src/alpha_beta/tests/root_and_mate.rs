//! Root drivers: warm-state ablations, mate probes, root whitelists, MultiPV and exchange-policy checks.

use super::*;

/// A shallow bound from a real WDL probe must not stand in for a deeper search.
#[test]
#[ignore = "requires KQvK.rtbw via JANUS_SYZYGY_PATH"]
fn shallow_syzygy_tt_bound_does_not_trigger_reverse_futility() {
    let Some(path) = crate::test_fixtures::env_or_skip(
        "JANUS_SYZYGY_PATH",
        "set it to a directory containing KQvK.rtbw",
    ) else {
        return;
    };
    let config = SyzygyConfig {
        tables: std::sync::Arc::new(crate::syzygy::Tablebases::new(&path).unwrap()),
        probe_limit: 3,
        probe_depth: 1,
        rule50: true,
    };
    let mut prober = Prober::new(&config);
    let mut position = Position::from_fen("4k3/8/8/8/8/8/p7/Q3K3 w - - 0 1").unwrap();
    let capture = position.parse_uci_move("a1a2").unwrap();
    let mut evaluator = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let stop = AtomicBool::new(false);
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::new(
        &mut evaluator,
        &mut table,
        1,
        &[],
        shallow_limits(4),
        &stop,
        Instant::now(),
        Some(&mut prober),
        3,
        &mut [],
        &mut ordering_history,
    );

    // The four-piece parent cannot probe. Qxa2 reaches zero-clock KQvK, and
    // the window requires more than any static evaluation to fail high.
    let alpha = crate::MAX_STATIC_SCORE;
    let beta = alpha + 1;
    let expected = TB_WIN_SCORE - 2;
    assert_eq!(
        context.negamax(&mut position, 2, (alpha, beta), 1, false, false),
        Some(expected)
    );
    assert!(context.syzygy.as_ref().unwrap().hits() > 0);
    let key = context.transposition_key(&position, position.key());
    let hit = context.table.probe(key).unwrap().payload;
    assert_eq!(hit.depth(), 2);
    assert_eq!(hit.bound(), Bound::Lower);
    assert_eq!(score_from_tt(hit.score(), 1), expected);
    assert_eq!(hit.best_move(), Some(capture));
    assert!(!hit.was_pv());

    let nodes_before = context.nodes;
    assert_eq!(
        context.negamax(&mut position, 4, (alpha, beta), 1, false, false),
        Some(expected)
    );
    let searched_nodes = context.nodes - nodes_before;
    assert!(
        searched_nodes > 1,
        "the depth-4 search visited only the parent ({searched_nodes} node)"
    );
}

/// Used for verifying each outcome of the hindsight depth rule.
#[test]
fn hindsight_changes_depth_only_after_a_reduction() {
    // No reduction, or no evaluation on either side: nothing to judge.
    assert_eq!(hindsight_depth_change(0, 6, -500, 0), 0);
    assert_eq!(hindsight_depth_change(3, 6, NO_STATIC_SCORE, 0), 0);
    assert_eq!(hindsight_depth_change(3, 6, 0, NO_STATIC_SCORE), 0);
    // A heavy reduction and a position no worse for the side to move.
    assert_eq!(hindsight_depth_change(3, 6, -40, 40), 1);
    assert_eq!(hindsight_depth_change(2, 6, -40, 40), 0);
    // A settled position against the parent's side.
    assert_eq!(hindsight_depth_change(2, 6, 150, 0), -1);
    assert_eq!(hindsight_depth_change(2, 6, 100, 0), 0);
    assert_eq!(hindsight_depth_change(1, 6, 150, 0), 0);
    assert_eq!(hindsight_depth_change(2, 1, 150, 0), 0);
}

/// Used for proving iterative deepening runs past the old 64-ply ceiling to
/// [`MAX_DEPTH`](crate::MAX_DEPTH) (`JAN-UCI-005`): bare kings cost a handful of nodes per
/// iteration, so the ceiling is the only thing that stops the search, and
/// every iteration up to it completes inside the 128-ply stack.
#[test]
fn iterative_deepening_runs_to_the_raised_depth_ceiling() {
    let position = Position::from_fen("8/8/8/8/8/8/8/K6k w - - 0 1").unwrap();
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 12)
        .search(&position, SearchLimits::depth(crate::MAX_DEPTH))
        .unwrap();
    assert_eq!(result.depth, crate::MAX_DEPTH);
    assert!(result.depth > 64, "{}", result.depth);
    assert!(!result.stopped);
    assert!(result.best_move.is_some());
}

/// Used for verifying that a mate in one is found with the exact mate
/// score and a matching principal variation.
#[test]
fn finds_mate_in_one_with_exact_score() {
    let position = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1").unwrap();
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    let result = searcher.search(&position, shallow_limits(2)).unwrap();
    assert_eq!(result.best_move.unwrap().to_string(), "g6g7");
    assert_eq!(result.score, MATE_SCORE - 1);
    assert_eq!(result.principal_variation[0], result.best_move.unwrap());
}

/// Used for verifying that a mate target ends the search on the iteration
/// that proves the mate, in the single-line and the `MultiPV` root driver
/// (`JAN-UCI-023`).
///
/// `8/R7/8/8/8/4K3/8/5k2 w` is row m011 of the frozen mate corpus
/// (`oracle/golden/v1/mate-corpus.tsv`): Ra7-g7 is the only first move that
/// forces mate in two, and it is quiet. A search capped at the three plies
/// that mate takes played Ra7-c7 instead; with no depth bound and a target of
/// two moves, the search must end by itself, short of the ceiling and not cut
/// off, with that move and a mate in at most two, and the proving iteration
/// must be the last one reported.
#[test]
fn a_mate_target_ends_the_search_on_the_proving_iteration() {
    let position = Position::from_fen("8/R7/8/8/8/4K3/8/5k2 w - - 59 159").unwrap();
    let limits = SearchLimits::depth(crate::MAX_DEPTH).with_mate_moves(2);
    let is_short_mate = |score: i32| matches!(crate::score::mate_moves(score), Some(1..=2));

    let result = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search(&position, limits.clone())
        .unwrap();
    assert_eq!(result.best_move.unwrap().to_string(), "a7g7");
    assert!(is_short_mate(result.score), "{}", result.score);
    assert!(result.depth < crate::MAX_DEPTH, "{}", result.depth);
    assert!(!result.stopped);

    let stop = AtomicBool::new(false);
    let mut batches = Vec::new();
    let lines = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_request(
            SearchRequest {
                multi_pv: 2,
                ..SearchRequest::new(&position, limits, &stop)
            },
            |infos| {
                batches.push(infos[0].clone());
            },
        )
        .unwrap();
    assert_eq!(lines[0].best_move.unwrap().to_string(), "a7g7");
    assert!(is_short_mate(lines[0].score), "{}", lines[0].score);
    assert!(lines[0].depth < crate::MAX_DEPTH, "{}", lines[0].depth);
    assert!(!lines[0].stopped);
    let last = batches.last().expect("at least one iteration completed");
    assert_eq!(last.depth, lines[0].depth);
    assert!(is_short_mate(last.score), "{}", last.score);
    assert!(batches[..batches.len() - 1]
        .iter()
        .all(|info| !is_short_mate(info.score)));
}

/// Used for verifying that a mate longer than the target does not end the
/// search: with a target of one move, the mate in two of row m011 above
/// still runs a depth-7 search to its depth bound.
#[test]
fn a_mate_longer_than_the_target_keeps_the_search_deepening() {
    let position = Position::from_fen("8/R7/8/8/8/4K3/8/5k2 w - - 59 159").unwrap();
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search(&position, SearchLimits::depth(7).with_mate_moves(1))
        .unwrap();
    assert_eq!(result.depth, 7);
    assert_eq!(crate::score::mate_moves(result.score), Some(2));
    assert!(!result.stopped);
}

/// Used for verifying that the root mate-in-one probe answers within the
/// smallest node budget and reports the one root node it visited, so a GUI
/// never shows `nodes 0` (`JAN-UCI-022`).
#[test]
fn mate_in_one_fallback_does_not_spend_the_node_budget() {
    let position = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1").unwrap();
    let result = AlphaBeta::default()
        .search(&position, SearchLimits::depth(8).with_nodes(1))
        .unwrap();
    assert_eq!(result.best_move.unwrap().to_string(), "g6g7");
    assert_eq!(result.score, MATE_SCORE - 1);
    assert_eq!(result.nodes, 1);
    assert!(!result.stopped);
}

/// Used for verifying that a root whitelist limits the main search while
/// ignoring whitelist order and duplicates.
#[test]
fn root_move_whitelist_limits_main_search_and_ignores_input_order() {
    let position = Position::start();
    let first = position.parse_uci_move("e2e4").unwrap();
    let second = position.parse_uci_move("d2d4").unwrap();
    let limits = SearchLimits::depth(4).with_nodes(1);

    let forward = AlphaBeta::with_tt_entries(Classical, 1 << 10)
        .search_single(
            SearchRequest {
                root_moves: Some(&[first, second]),
                ..SearchRequest::new(&position, limits.clone(), &AtomicBool::new(false))
            },
            |_| {},
        )
        .unwrap();
    let reversed = AlphaBeta::with_tt_entries(Classical, 1 << 10)
        .search_single(
            SearchRequest {
                root_moves: Some(&[second, first, second]),
                ..SearchRequest::new(&position, limits, &AtomicBool::new(false))
            },
            |_| {},
        )
        .unwrap();

    assert_eq!(forward.best_move, reversed.best_move);
    assert_eq!(
        forward.best_move,
        forward.principal_variation.first().copied()
    );
    assert!([first, second].contains(&forward.best_move.unwrap()));
}

/// Used for verifying that the mate-in-one probe and helper searches both
/// honor a root-move whitelist.
#[test]
fn root_move_whitelist_restricts_mate_probe_and_helper_search() {
    let mating = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1").unwrap();
    let excluded = mating.parse_uci_move("g6g7").unwrap();
    let allowed = mating
        .legal_moves()
        .into_iter()
        .find(|mv| *mv != excluded)
        .expect("fixture has a non-mating alternative");
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 10)
        .search_single(
            SearchRequest {
                root_moves: Some(&[allowed]),
                ..SearchRequest::new(&mating, shallow_limits(2), &AtomicBool::new(false))
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(result.best_move, Some(allowed));

    let position = Position::start();
    let helper_move = position.parse_uci_move("e2e4").unwrap();
    let stop = AtomicBool::new(false);
    let helper = AlphaBeta::with_tt_entries(Classical, 1 << 10)
        .search_single(
            SearchRequest {
                root_moves: Some(&[helper_move]),
                worker_index: 1,
                ..SearchRequest::new(&position, shallow_limits(4), &stop)
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(helper.best_move, Some(helper_move));
    assert_eq!(helper.principal_variation.first(), Some(&helper_move));
}

/// Used for verifying that empty and illegal root whitelists surface the
/// matching [`SearchError`] variants.
#[test]
fn root_move_whitelist_reports_empty_and_illegal_inputs() {
    let position = Position::start();
    let illegal: Move = "e7e5".parse().unwrap();
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 10);

    assert_eq!(
        searcher.search_single(
            SearchRequest {
                root_moves: Some(&[]),
                ..SearchRequest::new(&position, shallow_limits(2), &AtomicBool::new(false))
            },
            |_| {}
        ),
        Err(SearchError::EmptyRootMoves)
    );
    assert_eq!(
        searcher.search_single(
            SearchRequest {
                root_moves: Some(&[illegal]),
                ..SearchRequest::new(&position, shallow_limits(2), &AtomicBool::new(false))
            },
            |_| {}
        ),
        Err(SearchError::IllegalRootMove(illegal))
    );
}

/// Rejecting a request must not age or wipe the last completed search.
#[test]
fn rejected_root_whitelist_preserves_generation_and_table() {
    let position = Position::start();
    let stop = AtomicBool::new(false);
    let illegal: Move = "e7e5".parse().unwrap();
    let mut searcher = AlphaBeta::with_tt_entries(NeutralEvaluator, 128);
    searcher.search(&position, shallow_limits(3)).unwrap();
    let generation = searcher.generation;
    let occupied = searcher.current_hashfull_per_mille();
    assert!(occupied > 0);
    for moves in [&[][..], &[illegal][..]] {
        let mut request = SearchRequest::new(&position, shallow_limits(2), &stop);
        request.root_moves = Some(moves);
        assert!(searcher.search_request(request, |_| {}).is_err());
        assert_eq!(searcher.generation, generation);
        assert_eq!(searcher.current_hashfull_per_mille(), occupied);
    }
}

/// Used for verifying that `MultiPV` reports complete, rank-ordered
/// batches restricted to the requested root moves.
#[test]
fn multi_pv_reports_complete_ranked_batches_with_root_filtering() {
    let position = Position::start();
    let roots = ["e2e4", "d2d4", "g1f3"].map(|text| position.parse_uci_move(text).unwrap());
    let stop = AtomicBool::new(false);
    let mut batches = Vec::new();
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    let lines = searcher
        .search_request(
            SearchRequest {
                root_moves: Some(&roots),
                multi_pv: roots.len(),
                ..SearchRequest::new(&position, shallow_limits(3), &stop)
            },
            |infos| batches.push(infos.to_vec()),
        )
        .unwrap();

    assert_eq!(lines.len(), roots.len());
    assert_eq!(lines[0].depth, 3);
    assert!(lines.windows(2).all(|pair| pair[0].score >= pair[1].score));
    let line_moves: Vec<Move> = lines
        .iter()
        .map(|line| line.best_move.expect("a filtered root line has a move"))
        .collect();
    assert!(line_moves.iter().all(|mv| roots.contains(mv)));
    assert!(line_moves
        .iter()
        .enumerate()
        .all(|(index, mv)| !line_moves[..index].contains(mv)));

    assert_eq!(batches.len(), 3);
    for (index, batch) in batches.iter().enumerate() {
        let depth = u8::try_from(index + 1).unwrap();
        assert_eq!(batch.len(), roots.len());
        assert!(batch.iter().all(|info| info.depth == depth));
        assert!(batch.windows(2).all(|pair| pair[0].score >= pair[1].score));
    }
}

/// Used for verifying that a one-line `MultiPV` search reproduces the
/// single-line search result and observer stream exactly.
#[test]
fn multi_pv_one_preserves_single_line_search_behavior() {
    let position = Position::start();
    let limits = shallow_limits(4);
    let stop = AtomicBool::new(false);
    let mut reference_infos = Vec::new();
    let reference = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_single(
            SearchRequest::new(&position, limits.clone(), &stop),
            |info| {
                reference_infos.push(info.clone());
            },
        )
        .unwrap();

    let mut multi_infos = Vec::new();
    let multi = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_request(SearchRequest::new(&position, limits, &stop), |infos| {
            multi_infos.push(infos[0].clone());
        })
        .unwrap()
        .pop()
        .unwrap();

    assert_eq!(multi.best_move, reference.best_move);
    assert_eq!(multi.score, reference.score);
    assert_eq!(multi.depth, reference.depth);
    assert_eq!(multi.selective_depth, reference.selective_depth);
    assert_eq!(multi.nodes, reference.nodes);
    assert_eq!(multi.hashfull_per_mille, reference.hashfull_per_mille);
    assert_eq!(multi.stopped, reference.stopped);
    assert_eq!(multi.principal_variation, reference.principal_variation);
    assert_eq!(multi_infos.len(), reference_infos.len());
    for (multi, reference) in multi_infos.iter().zip(reference_infos) {
        assert_eq!(multi.depth, reference.depth);
        assert_eq!(multi.selective_depth, reference.selective_depth);
        assert_eq!(multi.score, reference.score);
        assert_eq!(multi.nodes, reference.nodes);
        assert_eq!(multi.hashfull_per_mille, reference.hashfull_per_mille);
        assert_eq!(multi.principal_variation, reference.principal_variation);
    }
}

/// Used for verifying that a terminal position yields exactly one
/// moveless `MultiPV` line regardless of the requested count.
#[test]
fn multi_pv_terminal_position_returns_one_terminal_line() {
    let position = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let stop = AtomicBool::new(false);
    let lines = AlphaBeta::with_tt_entries(Classical, 8)
        .search_request(
            SearchRequest {
                multi_pv: 8,
                ..SearchRequest::new(&position, shallow_limits(2), &stop)
            },
            |_| {},
        )
        .unwrap();

    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].best_move, None);
    assert_eq!(lines[0].score, 0);
    assert_eq!(lines[0].depth, 0);
    assert_eq!(lines[0].nodes, 0);
}

/// Used for verifying that a zero `MultiPV` line count is rejected with
/// [`SearchError::InvalidMultiPv`].
#[test]
fn multi_pv_rejects_zero_lines() {
    let stop = AtomicBool::new(false);
    assert_eq!(
        AlphaBeta::with_tt_entries(Classical, 8).search_request(
            SearchRequest {
                multi_pv: 0,
                ..SearchRequest::new(&Position::start(), shallow_limits(1), &stop)
            },
            |_| {}
        ),
        Err(SearchError::InvalidMultiPv)
    );
}

/// A forced root has the same search depth through the unrestricted,
/// whitelist and ranked drivers.
#[test]
fn restricted_root_searches_the_reported_depth() {
    let position = Position::from_fen("6k1/8/8/8/8/7p/7P/7K w - - 0 1").unwrap();
    let only = position.parse_uci_move("h1g1").unwrap();
    assert_eq!(position.legal_moves().len(), 1);
    let depth = 8;
    let limits = shallow_limits(depth);
    let stop = AtomicBool::new(false);
    let unrestricted = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search(&position, limits.clone())
        .unwrap();
    let whitelist = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_single(
            SearchRequest {
                root_moves: Some(&[only]),
                ..SearchRequest::new(&position, limits.clone(), &AtomicBool::new(false))
            },
            |_| {},
        )
        .unwrap();
    let ranked = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_request(
            SearchRequest {
                multi_pv: 2,
                ..SearchRequest::new(&position, limits, &stop)
            },
            |_| {},
        )
        .unwrap();

    assert_eq!(unrestricted.depth, depth);
    assert_eq!(unrestricted.principal_variation.len(), usize::from(depth));
    assert_eq!(ranked.len(), 1);
    for (driver, result) in [("whitelist", &whitelist), ("ranked", &ranked[0])] {
        assert_eq!(result.depth, depth, "{driver}");
        assert_eq!(result.score, unrestricted.score, "{driver}");
        assert_eq!(
            result.principal_variation, unrestricted.principal_variation,
            "{driver}"
        );
    }
}

/// Used for verifying that a whitelist-restricted root score is never
/// stored as an unrestricted transposition bound.
#[test]
fn restricted_root_score_is_not_stored_as_an_unrestricted_tt_bound() {
    let position = Position::start();
    let root_key = search_tt_key(&position);
    let only = position.parse_uci_move("e2e4").unwrap();
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 12);

    searcher
        .search_single(
            SearchRequest {
                root_moves: Some(&[only]),
                ..SearchRequest::new(&position, shallow_limits(2), &AtomicBool::new(false))
            },
            |_| {},
        )
        .unwrap();
    assert!(searcher.table.probe(root_key).is_none());

    searcher.search(&position, shallow_limits(2)).unwrap();
    assert!(searcher.table.probe(root_key).is_some());
}

/// Used for verifying that static exchange evaluation separates winning
/// from losing captures and orders them accordingly.
#[test]
fn static_exchange_evaluation_separates_winning_and_losing_captures() {
    let winning = Position::from_fen("7k/8/4q3/8/2B5/8/8/4K3 w - - 0 1").unwrap();
    let wins_queen = winning.parse_uci_move("c4e6").unwrap();
    assert_eq!(static_exchange_eval::<false>(&winning, wins_queen), 900);
    assert!(!is_losing_capture(&winning, wins_queen));

    let losing = Position::from_fen("k7/8/2p5/3p4/4Q3/8/8/4K3 w - - 0 1").unwrap();
    let loses_queen = losing.parse_uci_move("e4d5").unwrap();
    assert_eq!(static_exchange_eval::<false>(&losing, loses_queen), -800);
    assert!(is_losing_capture(&losing, loses_queen));
    assert!(move_order_for_test(&winning, wins_queen) > move_order_for_test(&losing, loses_queen));
}

/// Used for verifying that capture-history bucketing distinguishes
/// colored movers and victims and covers en passant for both sides.
#[test]
fn main_search_losing_capture_policy_protects_forcing_contexts() {
    assert!(main_search_losing_capture_pruning_allowed(
        FUTILITY_MAX_DEPTH,
        1,
        false,
        false,
        1,
        -1,
        0,
    ));
    assert!(!main_search_losing_capture_pruning_allowed(
        0, 1, false, false, 1, -1, 0,
    ));
    assert!(!main_search_losing_capture_pruning_allowed(
        FUTILITY_MAX_DEPTH + 1,
        1,
        false,
        false,
        1,
        -1,
        0,
    ));
    assert!(!main_search_losing_capture_pruning_allowed(
        FUTILITY_MAX_DEPTH,
        0,
        false,
        false,
        1,
        -1,
        0,
    ));
    assert!(!main_search_losing_capture_pruning_allowed(
        FUTILITY_MAX_DEPTH,
        1,
        true,
        false,
        1,
        -1,
        0,
    ));
    assert!(!main_search_losing_capture_pruning_allowed(
        FUTILITY_MAX_DEPTH,
        1,
        false,
        true,
        1,
        -1,
        0,
    ));
    assert!(!main_search_losing_capture_pruning_allowed(
        FUTILITY_MAX_DEPTH,
        1,
        false,
        false,
        0,
        -1,
        0,
    ));
    assert!(!main_search_losing_capture_pruning_allowed(
        FUTILITY_MAX_DEPTH,
        1,
        false,
        false,
        1,
        MATE_THRESHOLD,
        MATE_THRESHOLD + 1,
    ));
    assert!(!main_search_losing_capture_pruning_allowed(
        FUTILITY_MAX_DEPTH,
        1,
        false,
        false,
        1,
        -MATE_THRESHOLD - 1,
        -MATE_THRESHOLD,
    ));
}

#[test]
fn main_search_prunes_a_late_losing_capture_before_evaluator_notification() {
    let mut position = Position::from_fen("k7/8/2p5/3p4/4Q3/8/8/4K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let loses_queen = position.parse_uci_move("e4d5").unwrap();
    assert!(is_losing_capture(&position, loses_queen));
    let mut search = OnePlySearch::recording_moves(Some(loses_queen));
    let mut context = search.context();

    context
        .negamax(&mut position, 1, (-100, 100), 1, false, false)
        .expect("bounded activation search completes");

    assert_eq!(context.losing_capture_prunes, 1);
    assert!(!context.evaluator.notifications.contains(&loses_queen));
    assert_eq!(position.to_fen(), original_fen);
}

#[test]
fn short_mate_requests_find_quiet_keys_at_the_mating_depth() {
    for (fen, moves, key) in [
        ("8/R7/8/8/8/4K3/8/5k2 w - - 59 159", 2, "a7g7"),
        (
            "3k4/3b3p/8/p7/PpP1r1n1/1K2P1b1/8/3r1B2 b - - 0 71",
            3,
            "d1d2",
        ),
    ] {
        let mut position = Position::from_fen(fen).unwrap();
        let depth = 2 * moves - 1;
        let limits = SearchLimits::depth(depth)
            .with_mate_moves(moves)
            .with_nodes(50_000);
        let result = AlphaBeta::with_tt_entries(Classical, 1 << 14)
            .search(&position, limits)
            .unwrap();
        assert_eq!(result.best_move.unwrap().to_string(), key);
        assert_eq!(result.score, MATE_SCORE - i32::from(depth));
        assert_eq!(result.principal_variation.len(), usize::from(depth));
        assert!(result.nodes <= 50_000);
        for mv in result.principal_variation {
            assert!(position.is_legal(mv));
            position.make_move(mv).unwrap();
        }
        assert!(position.in_check(position.side_to_move()) && !position.has_legal_move());
    }
}

#[test]
fn short_mate_proofs_respect_root_moves_and_draw_claims() {
    let limits = SearchLimits::depth(3).with_mate_moves(2);
    let position = Position::from_fen("8/R7/8/8/8/4K3/8/5k2 w - - 59 159").unwrap();
    let allowed = position.parse_uci_move("a7c7").unwrap();
    let result = AlphaBeta::default()
        .search_single(
            SearchRequest {
                root_moves: Some(&[allowed]),
                ..SearchRequest::new(&position, limits.clone(), &AtomicBool::new(false))
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(result.best_move, Some(allowed));
    assert_eq!(crate::score::mate_moves(result.score), None);
    let drawn = Position::from_fen("8/R7/8/8/8/4K3/8/5k2 w - - 99 159").unwrap();
    let result = AlphaBeta::default().search(&drawn, limits).unwrap();
    assert_eq!(result.score, 0);
}

#[test]
fn interrupted_mate_proof_keeps_the_last_completed_iteration() {
    let position = Position::from_fen("8/R7/8/8/8/4K3/8/5k2 w - - 59 159").unwrap();
    let previous = AlphaBeta::default()
        .search(&position, SearchLimits::depth(2))
        .unwrap();
    let cap = previous.nodes + 2;
    let result = AlphaBeta::default()
        .search(
            &position,
            SearchLimits::depth(3).with_mate_moves(2).with_nodes(cap),
        )
        .unwrap();
    assert!(result.stopped);
    assert_eq!(result.nodes, cap);
    assert_eq!(result.depth, previous.depth);
    assert_eq!(result.score, previous.score);
    assert_eq!(result.principal_variation, previous.principal_variation);
}

#[test]
fn short_mate_proof_cannot_force_a_third_occurrence() {
    let position = Position::from_fen("8/R7/8/8/8/4K3/8/5k2 w - - 59 159").unwrap();
    let mut child = position.clone();
    child
        .make_move(position.parse_uci_move("a7g7").unwrap())
        .unwrap();
    let history = [child.key(), position.key(), child.key()];
    let result = AlphaBeta::default()
        .search_with_history(
            &position,
            &history,
            SearchLimits::depth(3).with_mate_moves(2),
        )
        .unwrap();
    assert_eq!(crate::score::mate_moves(result.score), None);
}
