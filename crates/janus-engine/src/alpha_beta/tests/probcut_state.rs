//! ProbCut, fallible admission, evaluation cache, null-move repetition boundary and static-cache checks.

use super::*;

/// Used for verifying the `ProbCut` eligibility gate accepts a deep non-PV
/// node and rejects every disqualifying condition.
#[test]
fn probcut_trigger_gating_matches_the_reference_conditions() {
    assert!(probcut_trigger_allowed(
        1,
        false,
        false,
        false,
        PROBCUT_MIN_DEPTH,
        100
    ));
    // Root, PV, in check, active exclusion, shallow depth, and mate-range
    // beta each independently suppress the attempt.
    assert!(!probcut_trigger_allowed(
        0,
        false,
        false,
        false,
        PROBCUT_MIN_DEPTH,
        100
    ));
    assert!(!probcut_trigger_allowed(
        1,
        true,
        false,
        false,
        PROBCUT_MIN_DEPTH,
        100
    ));
    assert!(!probcut_trigger_allowed(
        1,
        false,
        true,
        false,
        PROBCUT_MIN_DEPTH,
        100
    ));
    assert!(!probcut_trigger_allowed(
        1,
        false,
        false,
        true,
        PROBCUT_MIN_DEPTH,
        100
    ));
    assert!(!probcut_trigger_allowed(
        1,
        false,
        false,
        false,
        PROBCUT_MIN_DEPTH - 1,
        100
    ));
    assert!(!probcut_trigger_allowed(
        1,
        false,
        false,
        false,
        PROBCUT_MIN_DEPTH,
        MATE_THRESHOLD
    ));
}

/// `ProbCut` leaves tablebase-range windows to the regular search.
#[test]
fn probcut_trigger_rejects_tablebase_windows_at_both_thresholds() {
    for sign in [1, -1] {
        for (magnitude, allowed) in [
            (TB_WIN_THRESHOLD - 1, true),
            (TB_WIN_THRESHOLD, false),
            (TB_WIN_THRESHOLD + 1, false),
        ] {
            let beta = sign * magnitude;
            assert_eq!(
                probcut_trigger_allowed(1, false, false, false, PROBCUT_MIN_DEPTH, beta),
                allowed,
                "beta={beta}"
            );
        }
    }
}

/// Used for verifying that a good capture surviving the reduced `ProbCut`
/// verification prunes the node and returns a sound fail-high bound.
#[test]
fn probcut_cuts_on_a_verified_winning_capture() {
    let mut position = Position::from_fen("4k3/8/8/3r4/3R4/8/8/4K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let capture = position.parse_uci_move("d4d5").unwrap();
    assert!(position.is_capture(capture));
    let stop = AtomicBool::new(false);
    let mut evaluator = WhiteAdvantageEvaluator(300);
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 14));
    table.store(
        position.tt_key(),
        TtPayload::new(0, 300, Bound::Lower, capture.raw()).with_pv(true),
        1,
    );
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(32),
        &stop,
        &mut ordering_history,
    );

    // `null_node` isolates the ProbCut path from null-move pruning, which
    // would otherwise cut this flat White-advantage node first.
    let score = context
        .negamax(&mut position, PROBCUT_MIN_DEPTH, (99, 100), 1, false, true)
        .expect("bounded ProbCut search completes");

    assert_eq!(context.probcut_cutoffs, 1);
    assert!(context.probcut_searches >= 1);
    // `STR-20260816-424` scaled every static margin to 75%, so the
    // ProbCut margin is 180 * 75 / 100 = 135: probcut_beta = 100 + 135 =
    // 235, and the verified value 300 maps back to the caller window as
    // 300 - (235 - 100) = 165, still a lower bound >= beta.
    assert_eq!(score, 165);
    assert!(score >= 100);
    assert_eq!(position.to_fen(), original_fen);
    let hit = context
        .table
        .probe(position.tt_key())
        .expect("a ProbCut cutoff stores a lower-bound entry");
    assert!(hit.payload.was_pv());
    assert_eq!(hit.payload.bound(), Bound::Lower);
    assert_eq!(hit.payload.best_move(), Some(capture));
    assert_eq!(
        i32::from(hit.payload.depth()),
        PROBCUT_MIN_DEPTH - PROBCUT_REDUCTION + 1,
    );
}

/// Used for verifying that an active singular exclusion disables `ProbCut` at
/// that node exactly as it disables reverse futility and null-move pruning.
#[test]
fn probcut_is_disabled_under_an_active_exclusion() {
    let mut position = Position::from_fen("4k3/8/8/3r4/3R4/8/8/4K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let capture = position.parse_uci_move("d4d5").unwrap();
    let stop = AtomicBool::new(false);
    let mut evaluator = WhiteAdvantageEvaluator(300);
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 14));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(32),
        &stop,
        &mut ordering_history,
    );
    context.excluded_moves[1] = capture.raw();

    let score = context
        .negamax(&mut position, PROBCUT_MIN_DEPTH, (99, 100), 1, false, true)
        .expect("bounded excluded-node search completes");

    assert_eq!(context.probcut_searches, 0);
    assert_eq!(context.probcut_cutoffs, 0);
    assert!(score.abs() < MATE_THRESHOLD);
    assert_eq!(context.excluded_moves[1], capture.raw());
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that the losing-capture gate never discards en
/// passant or capture promotions.
#[test]
fn losing_capture_gate_preserves_en_passant_and_capture_promotions() {
    let en_passant = Position::from_fen("k7/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
    let ep = en_passant.parse_uci_move("e5d6").unwrap();
    assert!(en_passant.is_capture(ep));
    assert!(!is_losing_capture(&en_passant, ep));

    let promotion = Position::from_fen("k6r/6P1/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let promotes = promotion.parse_uci_move("g7h8q").unwrap();
    assert!(promotion.is_capture(promotes));
    assert!(promotes.promotion().is_some());
    assert!(!is_losing_capture(&promotion, promotes));
}

/// Used for verifying that impossible workspace capacity is reported
/// without reaching an infallible initialization path.
#[test]
fn fallible_workspace_allocation_refuses_capacity_overflow() {
    assert_eq!(
        try_filled_vec::<u64>(usize::MAX, 0),
        Err(SearchError::ResourceExhausted)
    );
}

/// Used for verifying that both levels of a scratch table report impossible capacity
/// rather than panic through `with_capacity` or an infallible `collect`.
#[test]
fn fallible_scratch_rows_refuse_outer_and_inner_capacity_overflow() {
    assert_eq!(
        try_empty_rows::<Move>(usize::MAX, 1),
        Err(SearchError::ResourceExhausted)
    );
    assert_eq!(
        try_empty_rows::<Move>(1, usize::MAX),
        Err(SearchError::ResourceExhausted)
    );
}

/// Used for verifying that evaluator-owned state refusal propagates as a
/// bounded search error before alpha-beta evaluates a position.
#[test]
fn evaluator_search_state_refusal_stops_before_evaluation() {
    let mut searcher =
        AlphaBeta::with_tt_entries(RefusingSearchStateEvaluator { evaluations: 0 }, 16);

    assert_eq!(
        searcher.search(&Position::start(), shallow_limits(1)),
        Err(SearchError::ResourceExhausted)
    );
    assert_eq!(searcher.evaluator.evaluations, 0);
}

/// Used for verifying that preparing a searcher's memory admits the
/// evaluation cache and correction tables, keeps what a search learned, and
/// changes no search (JAN-UCI-017).
#[test]
fn preparing_search_memory_admits_it_and_changes_no_search() {
    let position =
        Position::from_fen("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 8")
            .unwrap();
    let limits = SearchLimits::depth(7);
    let mut prepared = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    let mut unprepared = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    assert_eq!(prepared.eval_cache_entries(), None);
    prepared.prepare_search_memory().unwrap();
    assert!(prepared.eval_cache_entries().is_some());
    assert_eq!(
        prepared.correction_history.len(),
        2 * CORRECTION_TABLES * CORRECTION_ENTRIES
    );

    let summary = |result: &SearchResult| {
        (
            result.best_move,
            result.score,
            result.depth,
            result.nodes,
            result.principal_variation.clone(),
        )
    };
    let with = prepared.search(&position, limits.clone()).unwrap();
    let without = unprepared.search(&position, limits).unwrap();
    assert_eq!(summary(&with), summary(&without));

    let learned: Vec<i16> = prepared
        .correction_history
        .iter()
        .map(|entry| entry.0)
        .collect();
    assert!(learned.iter().any(|&value| value != 0));
    let cached = |searcher: &AlphaBeta<Classical>| {
        searcher
            .eval_cache
            .as_ref()
            .map(EvaluationCache::occupied_count)
    };
    let occupied = cached(&prepared);
    assert!(occupied.is_some_and(|count| count > 0));
    prepared.prepare_search_memory().unwrap();
    let kept: Vec<i16> = prepared
        .correction_history
        .iter()
        .map(|entry| entry.0)
        .collect();
    assert_eq!(kept, learned);
    assert_eq!(cached(&prepared), occupied);

    let entries = prepared.eval_cache_entries();
    prepared.clear();
    assert_eq!(prepared.eval_cache_entries(), entries);
    assert_eq!(cached(&prepared), Some(0));
    prepared.prepare_search_memory().unwrap();
    assert_eq!(prepared.eval_cache_entries(), entries);
    assert_eq!(cached(&prepared), Some(0));
    prepared.clear_eval_cache();
    assert_eq!(prepared.eval_cache_entries(), None);
}

/// Context admission reuses dirty ordering storage and starts every table
/// at its historical size and cleared state.
#[test]
fn fallible_search_context_admission_is_complete_and_zeroed() {
    let stop = AtomicBool::new(false);
    let mut evaluator = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut eval_cache = EvaluationCache::try_new(16).expect("test cache allocates");
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    ordering_history.butterfly.fill(7);
    ordering_history.captures.fill(1);
    for row in 0..u16::try_from(CONTINUATION_BUCKETS).unwrap() {
        ordering_history.one.row_mut(row).fill(-2);
        ordering_history.two.row_mut(row).fill(3);
        ordering_history.four.row_mut(row).fill(-4);
    }
    let butterfly = ordering_history.butterfly.as_ptr();
    let captures = ordering_history.captures.as_ptr();
    let continuations = [
        ordering_history.one.cells().as_ptr(),
        ordering_history.two.cells().as_ptr(),
        ordering_history.four.cells().as_ptr(),
    ];
    let context = SearchContext::try_new(
        &mut evaluator,
        &mut table,
        1,
        &[],
        shallow_limits(1),
        &stop,
        Instant::now(),
        None,
        0,
        SearchParams::default(),
        &mut [],
        &mut eval_cache,
        &mut ordering_history,
    )
    .unwrap();

    assert_eq!(context.history.as_ptr(), butterfly);
    assert_eq!(context.capture_history.as_ptr(), captures);
    assert_eq!(
        [
            context.continuation_one.cells().as_ptr(),
            context.continuation_two.cells().as_ptr(),
            context.continuation_four.cells().as_ptr(),
        ],
        continuations
    );
    assert_eq!(context.history.len(), 64 * 64);
    assert!(context.history.iter().all(|value| *value == 0));
    assert_eq!(context.capture_history.len(), CAPTURE_HISTORY_BUCKETS);
    assert!(context.capture_history.iter().all(|value| *value == 0));
    assert_eq!(
        context.continuation_one.cells().len(),
        CONTINUATION_BUCKETS * history::CONTINUATION_TARGETS
    );
    assert!(context
        .continuation_one
        .cells()
        .iter()
        .all(|value| *value == 0));
    assert_eq!(
        context.continuation_two.cells().len(),
        context.continuation_one.cells().len()
    );
    assert!(context
        .continuation_two
        .cells()
        .iter()
        .all(|value| *value == 0));
    assert_eq!(context.pv.len(), MAX_SEARCH_PLY);
    assert!(context
        .pv
        .iter()
        .all(|row| row.is_empty() && row.capacity() >= 16));
    assert_eq!(context.move_scratch.len(), MAX_SEARCH_PLY + 1);
    assert!(context
        .move_scratch
        .iter()
        .all(|row| row.is_empty() && row.capacity() >= 64));
    assert_eq!(context.quiet_scratch.len(), MAX_SEARCH_PLY + 1);
    assert!(context
        .quiet_scratch
        .iter()
        .all(|row| row.is_empty() && row.capacity() >= 32));
    assert_eq!(context.capture_scratch.len(), MAX_SEARCH_PLY + 1);
    assert!(context
        .capture_scratch
        .iter()
        .all(|row| row.is_empty() && row.capacity() >= 32));
    assert_eq!(
        context.continuation_four.cells().len(),
        context.continuation_one.cells().len()
    );
    assert!(context
        .continuation_four
        .cells()
        .iter()
        .all(|value| *value == 0));
}

#[test]
fn early_negamax_returns_keep_the_admitted_ply_buffers() {
    let mut terminal = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let mut excluded = Position::from_fen("R6k/6p1/8/8/8/8/8/7K b - - 0 1").unwrap();
    let only_move = excluded.parse_uci_move("h8h7").unwrap();
    let stop = AtomicBool::new(false);
    let mut capacities = Vec::new();
    for (position, excluded_move, nodes, expected) in [
        (&mut terminal, NO_MOVE, 64, Some(terminal_score(true, 2))),
        (&mut excluded, only_move.raw(), 64, Some(-75)),
        (&mut Position::start(), NO_MOVE, 1, None),
    ] {
        let original = position.clone();
        let mut evaluator = Classical;
        let mut table = TableStorage::Local(TranspositionTable::new(16));
        let mut ordering_history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(8).with_nodes(nodes),
            &stop,
            &mut ordering_history,
        );
        context.excluded_moves[2] = excluded_move;
        assert_eq!(
            context.negamax(position, 2, (-75, 75), 2, true, false),
            expected
        );
        assert_eq!(*position, original);
        capacities.push((
            context.move_scratch[2].capacity(),
            context.quiet_scratch[2].capacity(),
            context.capture_scratch[2].capacity(),
        ));
    }
    assert_eq!(capacities, vec![(64, 32, 32); 3]);
}

/// Used for verifying that the evaluation cache stores key zero and the
/// extreme `i32` scores without reserved sentinels.
#[test]
fn evaluation_cache_hits_without_reserving_keys_or_scores() {
    let mut cache = EvaluationCache::new(4);
    assert_eq!(cache.entry(0).score(), None);

    cache.entry(0).store(i32::MIN);
    assert_eq!(cache.entry(0).score(), Some(i32::MIN));
    cache.entry(u64::MAX).store(i32::MAX);
    assert_eq!(cache.entry(u64::MAX).score(), Some(i32::MAX));
}

/// Used for verifying that the evaluation cache detects direct-mapped
/// collisions through exact key comparison.
#[test]
fn evaluation_cache_rejects_colliding_keys() {
    let mut cache = EvaluationCache::new(1);
    cache.entry(17).store(123);
    assert_eq!(cache.entry(17).score(), Some(123));

    cache.entry(42).store(-456);
    assert_eq!(cache.entry(17).score(), None);
    assert_eq!(cache.entry(42).score(), Some(-456));
}

/// A horizon node must resolve mate before the fifty-move draw and
/// repetition before an exact table hit. A null child skips the draw.
#[test]
fn horizon_resolves_terminal_scores_and_repetition_once() {
    let repeated = "4k2r/8/8/8/8/8/8/R3K3 w - - 10 6";
    for (fen, null_node, expected) in [
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 100 80", false, -MATE_SCORE + 2),
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 80", false, 0),
        (repeated, false, 0),
        (repeated, true, 500),
    ] {
        let mut position = Position::from_fen(fen).unwrap();
        let key = position.key();
        let stop = AtomicBool::new(false);
        let mut evaluator = Classical;
        let mut table = TableStorage::Local(TranspositionTable::new(1024));
        if fen == repeated {
            table.store(
                search_tt_key(&position),
                TtPayload::new(8, 500, Bound::Exact, NO_MOVE),
                1,
            );
        }
        let mut history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(1).with_nodes(1),
            &stop,
            &mut history,
        );
        context.path_keys[0] = key;
        let score = context.negamax(&mut position, 0, (-INFINITY, INFINITY), 2, false, null_node);
        assert_eq!(score, Some(expected), "{fen}, null={null_node}");
        assert_eq!(context.nodes, 1);
        assert_eq!(context.path_keys[2], key);
        assert_eq!(position.to_fen(), fen);
    }
}

/// A second search gets empty rows and keeps the space its predecessor used.
#[test]
fn worker_reuses_empty_rows_across_searches() {
    let mut evaluator = Classical;
    let stop = AtomicBool::new(false);
    let mut table = TableStorage::Local(TranspositionTable::new(1024));
    let mut history = OrderingHistory::try_new().unwrap();
    for pass in 0..2 {
        let context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(2),
            &stop,
            &mut history,
        );
        if pass == 0 {
            context.pv[3].reserve(256);
            context.move_scratch[1].reserve(256);
            context.order_scratch[1].reserve(256);
            context.quiet_scratch[2].reserve(256);
            context.capture_scratch[2].reserve(256);
            let mv = Position::start().parse_uci_move("e2e4").unwrap();
            context.pv[3].push(mv);
            context.move_scratch[1].push(mv);
            context.quiet_scratch[2].push(1);
            context.capture_scratch[2].push(2);
        } else {
            assert!(context.pv[3].is_empty() && context.pv[3].capacity() >= 256);
            assert!(
                context.move_scratch[1].is_empty() && context.move_scratch[1].capacity() >= 256
            );
            assert!(
                context.order_scratch[1].is_empty() && context.order_scratch[1].capacity() >= 256
            );
            assert!(
                context.quiet_scratch[2].is_empty() && context.quiet_scratch[2].capacity() >= 256
            );
            assert!(
                context.capture_scratch[2].is_empty()
                    && context.capture_scratch[2].capacity() >= 256
            );
        }
    }
}

/// Sparse writes across word boundaries must all disappear before a new root.
#[test]
fn continuation_rows_are_clean_after_sparse_cutoffs_and_penalties() {
    let mut evaluator = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(1024));
    let mut history = OrderingHistory::try_new().unwrap();
    let stop = AtomicBool::new(false);
    {
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(3),
            &stop,
            &mut history,
        );
        context.path_context[1..=4].copy_from_slice(&[767, 255, 64, 63]);
        context.update_continuation(4, Some(99), &[1, 99, 767], 5);
        context.first_quiet_predecessor[4] = true;
        context.penalize_first_quiet_predecessor(3, 4);
        assert!(context.continuation_one.cells()[continuation_index(63, 99)] > 0);
        assert!(context.continuation_two.cells()[continuation_index(255, 63)] < 0);
        assert!(context.continuation_four.cells()[continuation_index(767, 1)] < 0);
    }
    let context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(3),
        &stop,
        &mut history,
    );
    for table in [
        context.continuation_one,
        context.continuation_two,
        context.continuation_four,
    ] {
        assert!(table.cells().iter().all(|value| *value == 0));
    }
}

/// The first evasion must undo its board changes and leave both parent
/// buffers available if its child cannot enter under the node budget.
#[test]
fn interrupted_horizon_evasion_preserves_board_and_move_storage() {
    let fen = "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1";
    let mut position = Position::from_fen(fen).unwrap();
    let key = position.key();
    let stop = AtomicBool::new(false);
    let mut evaluator = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(1024));
    let mut history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1).with_nodes(1),
        &stop,
        &mut history,
    );
    let moves = context.move_scratch[1].as_ptr();
    let ordered = context.order_scratch[1].as_ptr();
    assert_eq!(
        context.negamax(&mut position, -1, (-INFINITY, INFINITY), 1, false, false),
        None
    );
    assert!(context.stopped);
    assert_eq!(context.nodes, 1);
    assert_eq!(position.key(), key);
    assert_eq!(position.to_fen(), fen);
    assert_eq!(context.move_scratch[1].as_ptr(), moves);
    assert_eq!(context.order_scratch[1].as_ptr(), ordered);
}

/// Used for verifying that top-level quiescence stores an exact TT result
/// and reuses it on the next visit.
#[test]
fn top_level_quiescence_reuses_an_exact_tt_result() {
    let mut position = Position::from_fen("4k3/8/4q3/8/2B5/8/8/R3K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let stop = AtomicBool::new(false);
    let mut evaluator = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 12));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut ordering_history,
    );

    let first = context
        .quiescence(&mut position, -INFINITY, INFINITY, 0, 0, false)
        .expect("first bounded quiescence search completes");
    let first_nodes = context.nodes;
    let hit = context
        .table
        .probe(search_tt_key(&position))
        .expect("top-level quiescence stores its exact result");
    assert_eq!(hit.payload.depth(), 0);
    assert_eq!(hit.payload.bound(), Bound::Exact);

    let second = context
        .quiescence(&mut position, -INFINITY, INFINITY, 0, 0, false)
        .expect("TT-backed quiescence search completes");

    assert_eq!(second, first);
    assert!(first_nodes > 1);
    assert_eq!(context.nodes, first_nodes + 1);
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that completing or cancelling a null child restores the outer
/// boundary and board.
#[test]
fn null_child_restores_repetition_boundary_on_completion_and_cancellation() {
    /// Count null callbacks to prove the cancelled path actually entered null.
    struct NullVisitEvaluator {
        /// Used for counting completed null notifications before node admission
        /// stops search.
        null_visits: usize,
    }
    impl Evaluator for NullVisitEvaluator {
        fn evaluate(&mut self, _position: &Position) -> i32 {
            0
        }
    }

    impl SearchEvaluator for NullVisitEvaluator {
        fn uses_incremental_search_state(&self) -> bool {
            true
        }
        fn null_move_played(&mut self, _ply: usize) {
            self.null_visits += 1;
        }
    }
    for (previous_boundary, budget) in [(0, 1), (1, 1), (0, 10_000), (1, 10_000)] {
        let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 10 1").unwrap();
        let before = position.to_fen();
        let stop = AtomicBool::new(false);
        let mut evaluator = NullVisitEvaluator { null_visits: 0 };
        let mut table = TableStorage::Local(TranspositionTable::new(1024));
        let mut ordering_history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            SearchLimits::depth(8).with_nodes(budget),
            &stop,
            &mut ordering_history,
        );
        context.repetition_null_boundary = previous_boundary;
        let result = context.negamax(&mut position, 8, (-1, 0), 2, false, false);
        assert_eq!(result.is_none(), budget == 1);
        assert_eq!(context.evaluator.null_visits, 1);
        assert_eq!(context.repetition_null_boundary, previous_boundary);
        assert_eq!(position.to_fen(), before);
    }
}

/// Used for verifying that a wholly real cycle remains detectable both before and after a null.
#[test]
fn real_search_cycles_survive_null_history_isolation() {
    for after_null in [false, true] {
        let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 10 1").unwrap();
        let stop = AtomicBool::new(false);
        let mut evaluator = NeutralEvaluator;
        let mut table = TableStorage::Local(TranspositionTable::new(1024));
        let mut ordering_history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(8),
            &stop,
            &mut ordering_history,
        );
        let mut ply = 0;
        let black_out = if after_null {
            position.make_null().unwrap();
            let mv = position.parse_uci_move("e8d8").unwrap();
            position.make_move(mv).unwrap();
            context.repetition_null_boundary = 1;
            ply = 2;
            "d8e8"
        } else {
            "e8d8"
        };
        let black_back = if after_null { "e8d8" } else { "d8e8" };
        let cycle_key = position.key();
        context.path_keys[ply] = cycle_key;
        for text in ["e1d1", black_out, "d1e1", black_back] {
            let mv = position.parse_uci_move(text).unwrap();
            position.make_move(mv).unwrap();
            ply += 1;
            context.path_keys[ply] = position.key();
        }
        assert_eq!(position.key(), cycle_key);
        assert!(context.is_search_draw(&position, ply, cycle_key));
    }
}

/// Used for verifying that both search entry points exclude pre-root threefold
/// evidence after null.
#[test]
fn null_boundary_hides_game_history_in_main_and_quiescence() {
    for quiescent in [false, true] {
        for boundary in [0, 1] {
            let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 10 1").unwrap();
            let key = position.key();
            // Two same-side historical occurrences, with no matching search ancestor.
            let history = [key, key ^ 1, key, key ^ 1];
            let stop = AtomicBool::new(false);
            let mut evaluator = NeutralEvaluator;
            let mut table = TableStorage::Local(TranspositionTable::new(1024));
            table.store(
                position.tt_key(),
                TtPayload::new(8, 500, Bound::Exact, NO_MOVE),
                1,
            );
            let mut ordering_history = OrderingHistory::try_new().unwrap();
            let mut context = SearchContext::new(
                &mut evaluator,
                &mut table,
                1,
                &history,
                shallow_limits(8),
                &stop,
                Instant::now(),
                None,
                0,
                &mut [],
                &mut ordering_history,
            );
            context.path_keys[0] = key ^ 1;
            context.repetition_null_boundary = boundary;
            let score = if quiescent {
                context.quiescence(&mut position, -INFINITY, INFINITY, 2, 0, false)
            } else {
                context.negamax(&mut position, 1, (-INFINITY, INFINITY), 2, false, false)
            };
            assert_eq!(
                score,
                Some(if boundary == 0 { 0 } else { 500 }),
                "quiescent={quiescent}, boundary={boundary}"
            );
        }
    }
}

/// Used for verifying that a real cycle can start at the null frame retained by
/// either search entry.
#[test]
fn null_search_frames_retain_keys_for_subsequent_real_cycles() {
    for quiescent in [false, true] {
        let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 10 1").unwrap();
        let original_fen = position.to_fen();
        let root_key = position.key();
        let null_undo = position.make_null().unwrap();
        let null_key = position.key();
        let stop = AtomicBool::new(false);
        let mut evaluator = NeutralEvaluator;
        let mut table = TableStorage::Local(TranspositionTable::new(1024));
        table.store(
            position.tt_key(),
            TtPayload::new(8, 500, Bound::Exact, NO_MOVE),
            1,
        );
        let mut ordering_history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(8),
            &stop,
            &mut ordering_history,
        );
        context.path_keys[0] = root_key;
        context.repetition_null_boundary = 1;
        let score = if quiescent {
            context.quiescence(&mut position, -INFINITY, INFINITY, 1, 0, true)
        } else {
            context.negamax(&mut position, 1, (-INFINITY, INFINITY), 1, false, true)
        };
        assert_eq!(score, Some(500));
        assert_eq!(context.path_keys[1], null_key);
        let mut undos = Vec::new();
        for (index, text) in ["e8d8", "e1d1", "d8e8", "d1e1"].into_iter().enumerate() {
            let mv = position.parse_uci_move(text).unwrap();
            undos.push((mv, position.make_move(mv).unwrap()));
            context.path_keys[index + 2] = position.key();
        }
        assert_eq!(position.key(), null_key);
        assert!(context.is_search_draw(&position, 5, null_key));
        for (mv, undo) in undos.into_iter().rev() {
            position.unmake_move(mv, undo);
        }
        position.unmake_null(null_undo);
        assert_eq!(position.to_fen(), original_fen);
    }
}

/// Used for verifying that a legal king triangle after null cannot repeat a
/// pre-null game position.
#[test]
fn search_repetition_does_not_cross_a_null_boundary() {
    let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 10 1").unwrap();
    let root_key = position.key();
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1024));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(8),
        &stop,
        &mut ordering_history,
    );
    context.path_keys[0] = root_key;
    let null_undo = position.make_null().unwrap();
    context.path_keys[1] = position.key();
    context.repetition_null_boundary = 1;
    let mut undos = Vec::new();
    for (index, text) in ["e8d8", "e1d1", "d8d7", "d1e1", "d7e8"]
        .into_iter()
        .enumerate()
    {
        let mv = position.parse_uci_move(text).unwrap();
        undos.push((mv, position.make_move(mv).unwrap()));
        context.path_keys[index + 2] = position.key();
    }
    assert_eq!(position.key(), root_key);
    assert!(
        !context.is_search_draw(&position, 6, root_key),
        "a null move breaks legal repetition history even when its marker has opposite parity"
    );
    for (mv, undo) in undos.into_iter().rev() {
        position.unmake_move(mv, undo);
    }
    position.unmake_null(null_undo);
    assert_eq!(position.to_fen(), "4k2r/8/8/8/8/8/8/R3K3 w - - 10 1");
}

/// Used for verifying that a search-path repetition draw in quiescence
/// takes precedence over a stored exact TT score.
#[test]
fn quiescence_path_draw_precedes_an_exact_tt_score() {
    let mut position =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 2 2").unwrap();
    let repetition_key = position.key();
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    table.store(
        position.tt_key(),
        TtPayload::new(8, 500, Bound::Exact, NO_MOVE),
        1,
    );
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut ordering_history,
    );
    context.path_keys[0] = repetition_key;

    let score = context
        .quiescence(&mut position, -INFINITY, INFINITY, 2, 0, false)
        .expect("bounded cycle fixture completes");

    assert_eq!(score, 0);
}

/// Used for verifying that the TT key derived from a repetition key
/// matches the full position hash for varied FEN states.
#[test]
fn derived_transposition_key_matches_full_position_hash() {
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "k7/8/8/3pP3/8/8/8/4K3 w - d6 9 27",
        "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 17 42",
        "4k3/8/8/8/8/8/8/R1K4R w HA - 51 99",
    ] {
        let position = Position::from_fen(fen).unwrap();
        assert_eq!(
            position.tt_key_from_repetition_key(position.key()),
            position.tt_key(),
            "{fen}"
        );
    }
}

/// Used for verifying that the static-evaluation cache reuses one result
/// across positions differing only in FEN clocks.
#[test]
fn static_evaluation_cache_reuses_clock_free_position_keys() {
    /// Constant evaluator counting how often inference actually runs.
    struct CountingEvaluator {
        /// Used for counting evaluation calls.
        calls: usize,
        /// Used for counting reads of the static score and TT policy.
        policy_calls: std::cell::Cell<usize>,
    }

    impl Evaluator for CountingEvaluator {
        /// Used for returning a fixed score while counting each call.
        ///
        /// # Arguments
        ///
        /// * `_position` - ignored position
        ///
        /// # Returns
        ///
        /// Always 37 centipawns.
        fn evaluate(&mut self, _position: &Position) -> i32 {
            self.calls += 1;
            37
        }
    }

    impl SearchEvaluator for CountingEvaluator {
        fn evaluation_cache_policy(&self) -> EvaluationCachePolicy {
            self.policy_calls.set(self.policy_calls.get() + 1);
            EvaluationCachePolicy::PersistentPosition
        }
    }

    let low_clock =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let high_clock =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 99 42").unwrap();
    assert_eq!(low_clock.key(), high_clock.key());
    assert_ne!(low_clock.tt_key(), high_clock.tt_key());
    let stop = AtomicBool::new(false);
    let mut evaluator = CountingEvaluator {
        calls: 0,
        policy_calls: std::cell::Cell::new(0),
    };
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    {
        let mut ordering_history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(1),
            &stop,
            &mut ordering_history,
        );
        assert_eq!(context.static_score(&low_clock, 0), 37);
        assert_eq!(context.static_score(&high_clock, 0), 37);
        assert_eq!(context.transposition_score(&low_clock, 37, 0), Some(37));
        assert_eq!(
            context.transposition_key(&low_clock, low_clock.key()),
            bucketed_transposition_key(low_clock.key(), low_clock.halfmove_clock())
        );
    }
    assert_eq!(evaluator.calls, 1);
    assert_eq!(evaluator.policy_calls.get(), 1);
}

/// Used for verifying that the correction bonus keeps its `i32` results and
/// saturates instead of overflowing: a tablebase-range residual at depth 100
/// overflowed the old `i32` product, which wraps to the wrong sign in release
/// builds and panics in checked ones.
#[test]
fn correction_bonus_saturates_a_tablebase_residual_at_depth() {
    assert_eq!(correction_bonus(4, 1), 32);
    assert_eq!(correction_bonus(3, -2), -48);
    assert_eq!(correction_bonus(1, 0), 0);
    let ceiling = correction_bonus(1, i32::MAX);
    // The bonus cap is a quarter of the 1,024 cell limit.
    assert_eq!(ceiling, 256);
    assert_eq!(correction_bonus(100, 799_000), ceiling);
    assert_eq!(correction_bonus(100, -799_000), -ceiling);
}

/// Used for verifying that a private-worker reset invalidates learned scores while
/// retaining resident cache storage and the shared table's entries and generation
/// for its owners.
#[test]
fn clear_worker_state_preserves_the_shared_table() {
    let table = Arc::new(SharedTranspositionTable::new(16));
    let generation = table.advance_generation();
    let payload = TtPayload::new(4, 37, Bound::Exact, NO_MOVE);
    table.store(123, payload, generation);
    let mut worker = AlphaBeta::with_shared_tt(Classical, Arc::clone(&table));
    worker.generation = generation;
    worker.correction_history = vec![CorrectionEntry(17)];
    worker.eval_cache = Some(EvaluationCache::try_new(16).unwrap());
    let cache = worker.eval_cache.as_mut().unwrap();
    for key in 0..16 {
        cache.entry(key).store(37);
    }
    assert_eq!(cache.occupied_count(), 16);
    worker.clear_worker_state();
    assert_eq!(worker.generation, 0);
    assert_eq!(worker.correction_history[0].0, 0);
    let cache = worker
        .eval_cache
        .as_mut()
        .expect("resident storage survives");
    assert_eq!(cache.len(), 16);
    assert_eq!(cache.occupied_count(), 0);
    assert_eq!(cache.entry(0).score(), None);
    assert_eq!(table.generation(), generation);
    assert_eq!(table.probe(123).unwrap().payload, payload);
}

/// Exercise the locked fallback with a strong or weak observer, then the
/// exclusive reset. Every worker must resume on the original allocation.
#[test]
fn pool_clear_keeps_the_allocation_and_resets_every_worker() {
    let table = Arc::new(SharedTranspositionTable::new(32));
    let original = Arc::as_ptr(&table);
    let weak = Arc::downgrade(&table);
    let mut pool: Vec<_> = (0..4)
        .map(|_| AlphaBeta::with_shared_tt(Classical, Arc::clone(&table)))
        .collect();
    let exercise = |pool: &mut [AlphaBeta]| {
        let generation = pool[0].advance_shared_generation().unwrap();
        assert_eq!(generation, 1);
        let payload = TtPayload::new(4, 37, Bound::Exact, NO_MOVE);
        pool[0].table.store(123, payload, generation);
        for worker in &mut *pool {
            assert_eq!(worker.table.probe(123).unwrap().payload, payload);
            worker.generation = generation;
            worker.correction_history = vec![CorrectionEntry(17)];
            let mut cache = EvaluationCache::try_new(16).unwrap();
            cache.entry(7).store(37);
            worker.eval_cache = Some(cache);
        }
        AlphaBeta::clear_pool(pool, 2);
        for worker in pool {
            let TableStorage::Shared(shared) = &worker.table else {
                panic!("worker lost its shared table");
            };
            assert_eq!(Arc::as_ptr(shared), original);
            assert_eq!(shared.generation(), 0);
            assert!(shared.probe(123).is_none());
            assert_eq!(worker.generation, 0);
            assert_eq!(worker.correction_history[0].0, 0);
            assert_eq!(worker.eval_cache.as_ref().unwrap().occupied_count(), 0);
        }
    };
    exercise(&mut pool);
    drop(table);
    exercise(&mut pool);
    assert!(weak.upgrade().is_some());
    drop(weak);
    exercise(&mut pool);
}

/// Independent table owners in one slice must never be merged or skipped.
#[test]
fn pool_clear_accepts_empty_local_and_mixed_tables() {
    AlphaBeta::<Classical>::clear_pool(&mut [], 0);
    let mut pool = [
        AlphaBeta::with_shared_tt(Classical, Arc::new(SharedTranspositionTable::new(8))),
        AlphaBeta::with_tt_entries(Classical, 16),
        AlphaBeta::with_shared_tt(Classical, Arc::new(SharedTranspositionTable::new(32))),
    ];
    for worker in &mut pool {
        worker
            .table
            .store(1, TtPayload::new(1, 0, Bound::Exact, NO_MOVE), 1);
    }
    AlphaBeta::clear_pool(&mut pool, 1);
    for (worker, entries) in pool.iter().zip([8, 16, 32]) {
        assert_eq!(worker.transposition_entries(), entries);
        assert!(worker.table.probe(1).is_none());
    }
}

/// Checks that conservative cache identity preserves clocks and double-push history.
#[test]
fn default_cache_does_not_alias_clocks_or_double_push_history() {
    struct CompletePositionEvaluator;
    impl Evaluator for CompletePositionEvaluator {
        fn evaluate(&mut self, position: &Position) -> i32 {
            i32::from(position.halfmove_clock())
                + 100 * i32::from(position.fullmove_number())
                + if position.double_push_history_square().is_some() {
                    7
                } else {
                    0
                }
        }
    }

    impl SearchEvaluator for CompletePositionEvaluator {}
    let mut evaluator = CompletePositionEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let stop = AtomicBool::new(false);
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut ordering_history,
    );
    let fens = [
        ("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1", 107),
        ("4k3/8/8/8/4P3/8/8/4K3 b - - 0 1", 100),
        ("4k3/8/8/8/4P3/8/8/4K3 b - - 41 1", 141),
        ("4k3/8/8/8/4P3/8/8/4K3 b - - 0 23", 2300),
    ];
    let common_key = Position::from_fen(fens[0].0).unwrap().key();
    let mut search_keys = Vec::new();
    for (fen, expected) in fens {
        let position = Position::from_fen(fen).unwrap();
        assert_eq!(position.key(), common_key);
        assert_eq!(position.en_passant_square(), None);
        let search_key = context.transposition_key(&position, common_key);
        assert!(
            !search_keys.contains(&search_key),
            "aliased TT key for {fen}"
        );
        search_keys.push(search_key);
        assert_eq!(context.static_score(&position, 0), expected);
        assert_eq!(
            context.static_score_with_key(&position, common_key, 0),
            expected
        );
    }
    assert_eq!(context.eval_cache.occupied_count(), 0);
}

/// Used for verifying that a reversible cycle repeats the board but changes the clock
/// inside one active search; both full and incremental evaluation must bypass reuse.
#[test]
fn default_static_cache_observes_clock_changes_along_a_cycle() {
    struct ClockEvaluator;
    impl Evaluator for ClockEvaluator {
        fn evaluate(&mut self, position: &Position) -> i32 {
            i32::from(position.halfmove_clock())
        }
    }

    impl SearchEvaluator for ClockEvaluator {}
    for incremental in [false, true] {
        let mut evaluator = ClockEvaluator;
        let mut table = TableStorage::Local(TranspositionTable::new(16));
        let stop = AtomicBool::new(false);
        let mut ordering_history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(1),
            &stop,
            &mut ordering_history,
        );
        context.incremental_evaluator = incremental;
        let mut position = Position::start();
        let root_key = position.key();
        assert_eq!(context.static_score(&position, 0), 0);
        for text in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            let mv = position.parse_uci_move(text).unwrap();
            position.make_move(mv).unwrap();
        }
        assert_eq!(position.key(), root_key);
        assert_eq!(context.static_score(&position, 4), 4);
    }
}

/// Used for verifying that search-scoped scores invalidate the static cache, TT and
/// correction history before a new root can observe an old scoring generation.
/// Local replacement generations still advance and wrap across those resets.
#[test]
fn nonpersistent_evaluator_generations_match_fresh_searchers() {
    struct GenerationEvaluator {
        generation: i32,
        policy: EvaluationCachePolicy,
    }
    impl Evaluator for GenerationEvaluator {
        fn evaluate(&mut self, position: &Position) -> i32 {
            let sign = if position.side_to_move() == Color::White {
                1
            } else {
                -1
            };
            sign * self.generation * 300
        }
    }

    impl SearchEvaluator for GenerationEvaluator {
        fn evaluation_cache_policy(&self) -> EvaluationCachePolicy {
            self.policy
        }
        fn begin_search(
            &mut self,
            _: &Position,
            _: usize,
        ) -> Result<(), crate::evaluator::SearchStateError> {
            self.generation += 1;
            Ok(())
        }
    }
    for policy in [
        EvaluationCachePolicy::Disabled,
        EvaluationCachePolicy::Position,
    ] {
        let root = Position::start();
        let mut reused = AlphaBeta::with_tt_entries(
            GenerationEvaluator {
                generation: 0,
                policy,
            },
            1024,
        );
        let first = reused.search(&root, shallow_limits(3)).unwrap();
        assert_eq!(first.score, 300);
        assert_eq!(reused.generation, 1);
        let capacity = reused.eval_cache.as_ref().unwrap().capacity();
        reused.generation = u16::MAX;
        let second = reused.search(&root, shallow_limits(3)).unwrap();
        assert_eq!(reused.generation, 0);
        let fresh = AlphaBeta::with_tt_entries(
            GenerationEvaluator {
                generation: 1,
                policy,
            },
            1024,
        )
        .search(&root, shallow_limits(3))
        .unwrap();
        assert_eq!(second.score, 600);
        assert_eq!(second.score, fresh.score);
        assert_eq!(second.best_move, fresh.best_move);
        assert_eq!(second.nodes, fresh.nodes);
        assert_eq!(second.principal_variation, fresh.principal_variation);
        assert_eq!(reused.eval_cache.as_ref().unwrap().capacity(), capacity);
        reused.clear();
        let cache = reused.eval_cache.as_ref().unwrap();
        assert_eq!(cache.capacity(), capacity);
        assert_eq!(cache.occupied_count(), 0);
    }
}
