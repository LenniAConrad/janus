//! Transposition-table keys, capture and quiet history, LMR, RFP, null-move verification and singular extensions.

use super::*;

/// Independent pre-move reference for the colored piece-square index.
fn continuation_target(position: &Position, mv: Move) -> u16 {
    let piece = position.piece_at(mv.from()).unwrap();
    u16::try_from(piece.index() * 64 + usize::from(mv.to().index())).unwrap()
}

/// Compute the expected bucket without using ordering or the move record.
fn capture_history_index(position: &Position, mv: Move) -> Option<usize> {
    position.piece_at(mv.from())?;
    let victim = captured_piece(position, mv)?;
    Some(usize::from(continuation_target(position, mv)) * 6 + victim.kind.index())
}

/// With empty history the ordering term is symmetric. Each pair leaves
/// and enters the same threat tier: pawn, minor or rook.
#[test]
fn quiet_ordering_weights_lesser_threats_in_both_directions() {
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut history = OrderingHistory::try_new().unwrap();
    let context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut history,
    );
    let leave = Position::from_fen("7k/r7/4p3/1n1N1B2/3R4/Q7/6P1/1K6 w - - 0 1").unwrap();
    let enter = Position::from_fen("7k/r7/4p3/1n6/4BN2/1Q1R4/6P1/1K6 w - - 0 1").unwrap();
    let score = |position: &Position, uci| {
        let mv = position.parse_uci_move(uci).unwrap();
        context.move_order_score(position, mv, None, 0)
    };
    for (out, into, weight) in [
        ("d5f4", "f4d5", 8192),
        ("f5e4", "e4f5", 8192),
        ("d4d3", "d3d4", 12288),
        ("a3b3", "b3a4", 16384),
    ] {
        assert_eq!(score(&leave, out), weight, "{out}");
        assert_eq!(score(&enter, into), -weight, "{into}");
    }
    // A queen stays threatened on a4. A rook on a4 faces only an equal.
    assert_eq!(score(&leave, "a3a4"), 0);
    assert_eq!(score(&leave, "d4a4"), 12288);
    let exempt = ["g2g3", "b1c1"].map(|uci| enter.parse_uci_move(uci).unwrap());
    assert!(context
        .score_moves(&enter, &exempt, None, 0, &mut Vec::new())
        .is_none());
}

/// Exercise both sides of the delta boundary with a neutral stand pat.
/// The wider window still applies its changing threshold during iteration.
#[test]
fn narrow_quiescence_filters_only_fixed_delta_captures_before_ordering() {
    let pawn = super::super::params::DELTA_MARGIN + evaluator_material_value(PieceKind::Pawn);
    let mixed = "7k/8/8/3p1q2/4P3/8/8/K7 w - - 0 1";
    let ep = "7k/8/8/5pP1/8/8/8/1K6 w - f6 0 25";
    let promotion = "7k/P7/8/8/8/8/8/1K6 w - - 0 1";
    let checked = "7k/8/8/8/8/8/1p6/K7 w - - 0 1";
    for (fen, alpha, width, kept) in [
        (mixed, pawn - 1, 1, 2),
        (mixed, pawn, 1, 1),
        (mixed, pawn, 2, 2),
        (mixed, TB_WIN_THRESHOLD, 1, 2),
        (ep, pawn - 1, 1, 1),
        (ep, pawn, 1, 0),
        (promotion, pawn, 1, 4),
        (checked, pawn, 1, 3),
    ] {
        let mut position = Position::from_fen(fen).unwrap();
        let mut search = OnePlySearch::new(
            NeutralEvaluator,
            TableStorage::Local(TranspositionTable::new(16)),
            AtomicBool::new(false),
        );
        let mut context = search.context();
        let score = context.quiescence(&mut position, alpha, alpha + width, 1, 0, false);
        assert_eq!(score, Some(0), "{fen}");
        let moves = &context.order_scratch[1];
        assert_eq!(moves.len(), kept, "{fen} alpha={alpha} width={width}");
        if fen == mixed && kept == 1 {
            assert_eq!(moves[0].mv.to_string(), "e4f5");
        }
        assert_eq!(position.to_fen(), fen);
    }
}

/// Compare against ordering the full tactical list and then pruning it.
/// A hash move gets priority only if it survives both filters.
#[test]
fn quiescence_keeps_the_same_order_after_filtering() {
    let mut search = OnePlySearch::classical(AtomicBool::new(false));
    let context = search.context();
    for (i, cell) in context.capture_history.iter_mut().enumerate() {
        *cell = i16::try_from(i % 11).unwrap() * 500 - 2500;
    }
    let mut full = Vec::new();
    let mut filtered = Vec::new();
    for fen in [
        "k7/8/2p5/3p4/4Q3/8/8/4K3 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/1P4P1/8/8/8/8/1p4p1/R3K2R w KQkq - 0 1",
        "7k/8/8/5pP1/8/8/8/1K6 w - f6 0 25",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    ] {
        let board = Position::from_fen(fen).unwrap();
        assert!(!board.check_info().in_check());
        let moves = board.legal_tactical_moves();
        for tt in std::iter::once(None).chain(moves.iter().copied().map(Some)) {
            context.order_moves(&board, &moves, tt, 0, &mut full);
            for limit in std::iter::once(None).chain(
                PieceKind::ALL
                    .into_iter()
                    .map(|kind| Some(evaluator_material_value(kind))),
            ) {
                let expected: Vec<_> = full
                    .iter()
                    .map(|e| e.mv)
                    .filter(|&mv| {
                        if mv.promotion().is_some() {
                            return true;
                        }
                        let victim = captured_piece(&board, mv).unwrap();
                        let moving = board.piece_at(mv.from()).unwrap();
                        !limit.is_some_and(|v| evaluator_material_value(victim.kind) <= v)
                            && (material_value(victim.kind) >= material_value(moving.kind)
                                || mailbox_static_exchange_eval::<false>(&board, mv) >= 0)
                    })
                    .collect();
                context.order_quiescence_tactics(&board, &moves, tt, limit, &mut filtered);
                let actual: Vec<_> = filtered.iter().map(|e| e.mv).collect();
                assert_eq!(actual, expected, "{fen}, hash {tt:?}, limit {limit:?}");
            }
        }
    }
}

/// White has a spare bishop, but it is boxed in by two blocked pawns.
/// Both black pawns attack g2, the king's only unoccupied destination.
#[test]
fn stalemate_precedes_reverse_futility() {
    assert_stalemate_cutoff(1);
}

/// Beyond the reverse futility depth a bishop qualifies for null-move
/// pruning. Stalemate must resolve before a pass can spend another node.
#[test]
fn stalemate_precedes_null_move() {
    assert_stalemate_cutoff(5);
}

/// Give a stalemated non-root node just enough budget to enter the search.
fn assert_stalemate_cutoff(depth: i32) {
    let fen = "k7/8/8/8/8/5p1p/5P1P/6BK w - - 0 1";
    let mut position = Position::from_fen(fen).unwrap();
    assert!(!position.in_check(position.side_to_move()));
    assert!(position.legal_moves().is_empty());
    let stop = AtomicBool::new(false);
    let mut evaluator = Classical;
    assert!(evaluator.evaluate(&position) >= 190);
    let mut table = TableStorage::Local(TranspositionTable::new(1024));
    let mut history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(5).with_nodes(1),
        &stop,
        &mut history,
    );
    assert_eq!(
        context.negamax(&mut position, depth, (99, 100), 1, false, false),
        Some(0),
        "depth {depth}"
    );
    assert_eq!(context.nodes, 1);
    assert_eq!(position.to_fen(), fen);
}

/// At the hard ply limit both entry points must still recognize a terminal
/// board or an available draw. A search-only pass skips draw claims.
#[test]
fn ply_limit_keeps_terminal_scores_and_clears_the_line() {
    let ply = MAX_SEARCH_PLY - 2;
    for (fen, null_node, expected) in [
        (
            "7k/6Q1/6K1/8/8/8/8/8 b - - 100 80",
            false,
            -MATE_SCORE + ply_i32(ply),
        ),
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 80", true, 0),
        ("4k2r/8/8/8/8/8/8/R3K3 w - - 100 80", false, 0),
        ("4k2r/8/8/8/8/8/8/R3K3 w - - 100 80", true, 500),
        ("4k2r/8/8/8/8/8/8/R3K3 w - - 0 80", false, 500),
    ] {
        let mut position = Position::from_fen(fen).unwrap();
        let stop = AtomicBool::new(false);
        let mut evaluator = WhiteAdvantageEvaluator(500);
        let mut table = TableStorage::Local(TranspositionTable::new(1024));
        let mut history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(1),
            &stop,
            &mut history,
        );
        for tactical in [false, true] {
            context.pv[ply].push(Position::start().legal_moves()[0]);
            let score = if tactical {
                context.quiescence(&mut position, -INFINITY, INFINITY, ply, 0, null_node)
            } else {
                context.negamax(
                    &mut position,
                    1,
                    (-INFINITY, INFINITY),
                    ply,
                    false,
                    null_node,
                )
            };
            assert_eq!(score, Some(expected), "{fen}, tactical={tactical}");
            assert!(context.pv[ply].is_empty());
        }
    }
}

/// Used for verifying that the rule-50 key ignores low clocks and the
/// fullmove number, changes once per bucket after that, and puts the
/// score guard exactly on a bucket edge.
#[test]
fn transposition_key_buckets_the_halfmove_clock() {
    let key = Position::start().key();
    assert_eq!(bucketed_transposition_key(key, 0), key);
    assert_eq!(bucketed_transposition_key(key, 15), key);
    assert_ne!(bucketed_transposition_key(key, 16), key);
    assert_eq!(
        bucketed_transposition_key(key, 16),
        bucketed_transposition_key(key, 23)
    );
    assert_ne!(
        bucketed_transposition_key(key, 23),
        bucketed_transposition_key(key, 24)
    );
    // The guard's edge: no clock below 88 shares a key with 88..95.
    assert_eq!(
        bucketed_transposition_key(key, 80),
        bucketed_transposition_key(key, 87)
    );
    assert_ne!(
        bucketed_transposition_key(key, 87),
        bucketed_transposition_key(key, TT_SCORE_REUSE_MAX_HALFMOVE)
    );
    assert_eq!(
        bucketed_transposition_key(key, 88),
        bucketed_transposition_key(key, 95)
    );
}

/// Used for verifying the three score rules of the bucketed domain.
///
/// The cases are the ones a clock bucket can otherwise get wrong: a mate
/// found at one clock read where the fifty-move budget no longer covers
/// its distance, any read at the guard, and a tablebase probe verdict
/// (written only at clock zero, without its DTZ) read at a later clock.
#[test]
fn bucketed_scores_respect_the_reader_clock() {
    // Mate in 18 plies stored at clock 80: sound at 81, not at 87.
    let mate = MATE_SCORE - 18;
    assert!(bucketed_score_reusable(mate, 81));
    assert!(bucketed_score_reusable(-mate, 82));
    assert!(!bucketed_score_reusable(mate, 87));
    assert!(!bucketed_score_reusable(-mate, 87));
    // Nothing is reused at or beyond the guard, however ordinary.
    assert!(bucketed_score_reusable(50, 87));
    assert!(!bucketed_score_reusable(50, 88));
    assert!(!bucketed_score_reusable(0, 99));
    // A probe verdict (distance zero, either sign) stays at clock zero.
    for verdict in [TB_WIN_SCORE, -TB_WIN_SCORE] {
        assert!(bucketed_score_reusable(verdict, 0));
        assert!(!bucketed_score_reusable(verdict, 5));
    }
    // An ancestor's tablebase line is covered by the budget check.
    assert!(bucketed_score_reusable(TB_WIN_SCORE - 5, 50));
    assert!(!bucketed_score_reusable(TB_WIN_SCORE - 20, 85));
    // A tablebase draw is an ordinary zero and is always shared.
    assert!(bucketed_score_reusable(0, 5));
}

/// Used for verifying that only evaluators promising equality under
/// [`Position::key`] take the bucketed key, and that a stored mate is
/// withheld from the same placement at a later clock in its bucket.
#[test]
fn only_position_keyed_evaluators_share_entries_across_clocks() {
    let early = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 80 60").unwrap();
    let late = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 87 64").unwrap();
    assert_eq!(early.key(), late.key());
    let stop = AtomicBool::new(false);

    let mut classical = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let context = SearchContext::for_test(
        &mut classical,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut ordering_history,
    );
    assert_eq!(
        context.transposition_key(&early, early.key()),
        context.transposition_key(&late, late.key())
    );
    let stored = score_to_tt(MATE_SCORE - 18, 0);
    assert_eq!(
        context.transposition_score(&early, stored, 0),
        Some(MATE_SCORE - 18)
    );
    assert_eq!(context.transposition_score(&late, stored, 0), None);

    let mut neutral = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let context = SearchContext::for_test(
        &mut neutral,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut ordering_history,
    );
    assert_eq!(
        context.transposition_key(&early, early.key()),
        early.tt_key()
    );
    assert_ne!(
        context.transposition_key(&early, early.key()),
        context.transposition_key(&late, late.key())
    );
    assert_eq!(
        context.transposition_score(&late, stored, 0),
        Some(MATE_SCORE - 18)
    );
}

#[test]
fn main_search_preserves_a_losing_capture_that_gives_check() {
    let mut position = Position::from_fen("4k3/4p3/8/8/4Q3/8/8/4K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let checking_sacrifice = position.parse_uci_move("e4e7").unwrap();
    assert!(is_losing_capture(&position, checking_sacrifice));
    let mut child = position.clone();
    child.make_move(checking_sacrifice).unwrap();
    assert!(child.in_check(child.side_to_move()));
    let mut search = OnePlySearch::recording_moves(None);
    let mut context = search.context();

    context
        .negamax(&mut position, 1, (-100, 100), 1, false, false)
        .expect("bounded checking-capture search completes");

    assert_eq!(context.losing_capture_prunes, 0);
    assert!(context
        .evaluator
        .notifications
        .contains(&checking_sacrifice));
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that a quiet move that checks directly survives shallow
/// futility pruning, while a quiet move that gives no check is still pruned by the
/// same predicate at the same node.
///
/// The direct check is safe from the other release pruners in this fixture.
#[test]
fn a_quiet_checking_move_survives_shallow_futility() {
    // White to move, out of check, with spare quiet moves so the checking
    // knight move is never the node's first move.
    let mut position = Position::from_fen("4k3/p7/8/8/4N3/8/P7/4K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let checking = position.parse_uci_move("e4d6").unwrap();
    let harmless = position.parse_uci_move("e4g5").unwrap();
    let squares = CheckSquares::new(&position, Color::White);
    assert!(!position.is_capture(checking) && checking.promotion().is_none());
    assert!(squares.gives_direct_check(checking, PieceKind::Knight));
    assert!(!squares.gives_direct_check(harmless, PieceKind::Knight));
    let mut search = OnePlySearch::recording_moves(None);
    let mut context = search.context();

    // The zero static evaluation sits 400 below alpha, inside the futility
    // margin for every quiet move of this depth-1 node.
    context
        .negamax(&mut position, 1, (400, 401), 1, false, false)
        .expect("bounded futility search completes");

    assert!(
        context.quiet_check_futility_exemptions > 0,
        "no quiet checking move was exempted from futility"
    );
    assert!(
        context.evaluator.notifications.contains(&checking),
        "the quiet checking move Nd6 was futility-pruned"
    );
    assert!(
        !context.evaluator.notifications.contains(&harmless),
        "futility must still prune a quiet move that gives no check"
    );
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that a single-reply root caps the soft budget at
/// [`SINGLE_REPLY_SOFT_CAP_MILLIS`] while a multi-reply root keeps its
/// nominal soft target.
///
/// One second of elapsed time sits far above the 50 ms cap and far below
/// the nominal 60 s soft budget, so the stop decision flips on the
/// single-reply flag alone. One stable iteration selects the neutral
/// stability factor.
#[test]
fn single_reply_root_caps_the_soft_budget() {
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let limits =
        SearchLimits::depth(8).with_clock(Duration::from_secs(60), Duration::from_secs(60));
    let started = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .expect("the host has been up for more than one second");
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::new(
        &mut evaluator,
        &mut table,
        1,
        &[],
        limits,
        &stop,
        started,
        None,
        0,
        &mut [],
        &mut ordering_history,
    );

    assert!(!context.should_stop_before_iteration(1, 1, 0));
    assert!(!context.stopped);

    context.single_reply_root = true;
    assert!(context.should_stop_before_iteration(1, 1, 0));
    assert!(context.stopped);
}

#[test]
fn capture_history_index_covers_colored_movers_victims_and_en_passant() {
    let ordinary = Position::from_fen("7k/8/4q3/8/2B5/8/8/4K3 w - - 0 1").unwrap();
    let bishop_takes_queen = ordinary.parse_uci_move("c4e6").unwrap();
    let ordinary_index = (Piece::new(Color::White, PieceKind::Bishop).index() * 64
        + usize::from(bishop_takes_queen.to().index()))
        * 6
        + PieceKind::Queen.index();
    assert_eq!(
        capture_history_index(&ordinary, bishop_takes_queen),
        Some(ordinary_index)
    );

    let white = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
    let white_ep = white.parse_uci_move("e5d6").unwrap();
    let white_index = capture_history_index(&white, white_ep).unwrap();
    assert_eq!(
        white_index,
        (Piece::new(Color::White, PieceKind::Pawn).index() * 64
            + usize::from(white_ep.to().index()))
            * 6
            + PieceKind::Pawn.index()
    );

    let black = Position::from_fen("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1").unwrap();
    let black_ep = black.parse_uci_move("e4d3").unwrap();
    let black_index = capture_history_index(&black, black_ep).unwrap();
    assert_eq!(
        black_index,
        (Piece::new(Color::Black, PieceKind::Pawn).index() * 64
            + usize::from(black_ep.to().index()))
            * 6
            + PieceKind::Pawn.index()
    );
    assert_ne!(white_index, black_index);
    assert_eq!(capture_history_index(&Position::start(), white_ep), None);
}

/// Ordering can skip a table move or the only move in a list. All paths
/// must agree with the board and with the move record after playing it.
#[test]
fn played_move_history_matches_pre_move_lookup() {
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut history = OrderingHistory::try_new().unwrap();
    let context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut history,
    );
    let mut row = Vec::new();
    for fen in [
        janus_core::START_FEN,
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "r1k4r/8/8/8/8/8/8/R1K4R w HAha - 0 1",
        // The knight and the pawn can both reach d6. Only the pawn captures.
        "7k/8/8/3pP3/2N5/8/8/K7 w - d6 0 2",
        "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1",
        "1r5k/P7/8/8/8/8/8/K7 w - - 0 1",
    ] {
        let mut position = Position::from_fen(fen).unwrap();
        let moves = position.legal_moves();
        for &mv in &moves {
            let capture = capture_history_index(&position, mv);
            let target = continuation_target(&position, mv);
            for (list, tt) in [
                (moves.as_slice(), None),
                (moves.as_slice(), Some(mv)),
                (std::slice::from_ref(&mv), None),
            ] {
                context.score_moves(&position, list, tt, 0, &mut row);
                let entry = row.iter().find(|entry| entry.mv == mv).unwrap();
                assert_eq!(
                    entry.exchange.is_capture(&position, mv),
                    capture.is_some(),
                    "{fen} {mv:?} TT {tt:?}"
                );
            }
            let undo = position.make_move(mv).unwrap();
            let played = history::piece_square_target(undo.moved_piece(), mv);
            assert_eq!(played, target);
            assert_eq!(
                undo.captured()
                    .map(|(victim, _)| history::capture_bucket(played, victim.kind)),
                capture
            );
            position.unmake_move(mv, undo);
        }
    }
}

/// Used for verifying that a Chess960 castle, encoded as the king landing on
/// its own rook, is a non-capture to every exchange and history helper.
///
/// The capture-history bucket carries no victim colour, so before the fix the
/// kingside castle here mapped to the same cell as a real white king taking a
/// black rook on h1, and the search's reward and malus for the castle leaked
/// into that capture's ordering.
#[test]
fn chess960_castle_is_not_a_capture_to_exchange_or_history_helpers() {
    let position = Position::from_fen("r1k4r/8/8/8/8/8/8/R1K4R w HAha - 0 1").unwrap();
    assert!(position.is_chess960());
    let castles: Vec<Move> = position
        .legal_moves()
        .into_iter()
        .filter(|&mv| position.is_castling_move(mv))
        .collect();
    assert_eq!(castles.len(), 2);
    let white_rook = Piece::new(Color::White, PieceKind::Rook);
    for castle in castles {
        assert_eq!(position.piece_at(castle.to()), Some(white_rook));
        assert!(!position.is_capture(castle));
        assert_eq!(captured_piece(&position, castle), None);
        assert_eq!(capture_history_index(&position, castle), None);
        assert_eq!(quiet_exchange_eval::<false>(&position, castle), 0);
        assert_eq!(quiet_exchange_eval::<true>(&position, castle), 0);
        assert!(!QuietThreats::new(&position, None).below(&position, castle, -10));
    }

    let real = Position::from_fen("2k5/8/8/8/8/8/8/6Kr w - - 0 1").unwrap();
    let king_takes_rook = real.parse_uci_move("g1h1").unwrap();
    let king_takes_rook_cell = (Piece::new(Color::White, PieceKind::King).index() * 64
        + usize::from(Square::H1.index()))
        * 6
        + PieceKind::Rook.index();
    assert_eq!(
        capture_history_index(&real, king_takes_rook),
        Some(king_takes_rook_cell)
    );
}

/// Used for verifying that a Chess960 castle searched as the best root move
/// leaves the king-takes-rook capture-history cell untouched.
///
/// The root is restricted to the kingside castle, so the castle is the best
/// move and beats the original alpha; before the fix the node rewarded the
/// white-king, h1, rook cell with the depth-squared bonus of four. Black has
/// a bare king, so no real capture anywhere in the tree can write that cell.
#[test]
fn searched_chess960_castle_leaves_capture_history_untouched() {
    let mut position = Position::from_fen("1k6/8/8/8/8/8/8/R1K4R w HA - 0 1").unwrap();
    let castle = position.parse_uci_move("c1h1").unwrap();
    assert!(position.is_castling_move(castle));
    let king_takes_rook_cell = (Piece::new(Color::White, PieceKind::King).index() * 64
        + usize::from(Square::H1.index()))
        * 6
        + PieceKind::Rook.index();
    let stop = AtomicBool::new(false);
    let mut evaluator = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(2),
        &stop,
        &mut ordering_history,
    );
    context.root_moves = Some(vec![castle].into_boxed_slice());

    let score = context
        .negamax(&mut position, 2, (-INFINITY, INFINITY), 0, true, false)
        .expect("bounded Chess960 castle search completes");

    assert!(score > -INFINITY);
    assert_eq!(context.capture_history[king_takes_rook_cell], 0);
}

/// Used for verifying that capture-history gravity saturates at its bound
/// and cannot break the fixed capture and killer ordering bands.
#[test]
fn capture_history_saturates_and_preserves_fixed_base_bands() {
    let limit = i16::try_from(CAPTURE_HISTORY_MAX).unwrap();
    assert_eq!(capture_gravity_i16(limit, i32::MAX), limit);
    assert_eq!(capture_gravity_i16(-limit, i32::MIN), -limit);
    assert!(capture_gravity_i16(0, 64) > 0);
    assert!(capture_gravity_i16(0, -64) < 0);

    let minimum_good_capture = 100_000 + material_value(PieceKind::Pawn) * 16
        - material_value(PieceKind::King)
        - CAPTURE_HISTORY_MAX;
    let maximum_losing_capture = -20_000 + material_value(PieceKind::Queen) * 16
        - material_value(PieceKind::Pawn)
        + material_value(PieceKind::Queen)
        + CAPTURE_HISTORY_MAX;
    assert!(minimum_good_capture > 70_000);
    assert!(maximum_losing_capture < 69_000);

    let good = Position::from_fen("k7/8/8/3p4/4K3/8/8/8 w - - 0 1").unwrap();
    let king_takes_pawn = good.parse_uci_move("e4d5").unwrap();
    assert!(!is_losing_capture(&good, king_takes_pawn));
    let bad = Position::from_fen("k7/8/2p5/3p4/4Q3/8/8/4K3 w - - 0 1").unwrap();
    let queen_takes_pawn = bad.parse_uci_move("e4d5").unwrap();
    assert!(is_losing_capture(&bad, queen_takes_pawn));
    let quiets = Position::start();
    let primary_killer = quiets.parse_uci_move("g1f3").unwrap();
    let secondary_killer = quiets.parse_uci_move("b1c3").unwrap();

    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut ordering_history,
    );
    context.capture_history[capture_history_index(&good, king_takes_pawn).unwrap()] = -limit;
    context.capture_history[capture_history_index(&bad, queen_takes_pawn).unwrap()] = limit;
    context.killers[0] = [primary_killer.raw(), secondary_killer.raw()];

    let tt_score = context.move_order_score(&good, king_takes_pawn, Some(king_takes_pawn), 0);
    let good_score = context.move_order_score(&good, king_takes_pawn, None, 0);
    let primary_score = context.move_order_score(&quiets, primary_killer, None, 0);
    let secondary_score = context.move_order_score(&quiets, secondary_killer, None, 0);
    let bad_score = context.move_order_score(&bad, queen_takes_pawn, None, 0);
    assert!(tt_score > good_score);
    assert!(good_score > primary_score);
    assert!(primary_score > secondary_score);
    assert!(secondary_score > bad_score);
}

/// Used for verifying that a searched best capture receives the
/// depth-squared capture-history bonus.
#[test]
fn searched_best_capture_activates_depth_squared_history() {
    let mut position = Position::from_fen("7k/8/4q3/8/2B5/8/8/4K3 w - - 0 1").unwrap();
    let capture = position.parse_uci_move("c4e6").unwrap();
    let index = capture_history_index(&position, capture).unwrap();
    let stop = AtomicBool::new(false);
    let mut evaluator = Classical;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(2),
        &stop,
        &mut ordering_history,
    );
    context.root_moves = Some(vec![capture].into_boxed_slice());

    let score = context
        .negamax(&mut position, 2, (-INFINITY, INFINITY), 0, true, false)
        .expect("bounded capture-history activation search completes");

    assert!(score > -INFINITY);
    assert_eq!(context.capture_history[index], 4);
}

/// Used for verifying that a quiet depth-qualified TT beta cutoff updates
/// butterfly and continuation history.
#[test]
fn quiet_tt_beta_cutoff_teaches_butterfly_and_continuation_history() {
    let mut position = Position::start();
    let cutoff_move = position.parse_uci_move("g1f3").unwrap();
    let prior_move = position.parse_uci_move("e2e4").unwrap();
    let prior_context = continuation_target(&position, prior_move);
    let cutoff_target = continuation_target(&position, cutoff_move);
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    table.store(
        position.tt_key(),
        TtPayload::new(4, score_to_tt(200, 1), Bound::Lower, cutoff_move.raw()),
        1,
    );
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(4),
        &stop,
        &mut ordering_history,
    );
    context.path_context[1] = prior_context;

    let score = context
        .negamax(&mut position, 4, (0, 100), 1, false, false)
        .expect("depth-qualified TT cutoff completes");

    assert_eq!(score, 200);
    assert_eq!(context.nodes, 1);
    assert_eq!(context.history[history_index(cutoff_move)], 16);
    assert_eq!(
        context.continuation_one.cells()[continuation_index(prior_context, cutoff_target)],
        16
    );
    assert_eq!(context.tt_predecessor_penalties, 0);
}

#[test]
fn quiet_tt_beta_cutoff_penalizes_first_quiet_predecessor_contexts() {
    let mut position = Position::start();
    let cutoff_move = position.parse_uci_move("g1f3").unwrap();
    let two_ply_prior = continuation_target(&position, position.parse_uci_move("c2c4").unwrap());
    let one_ply_prior = continuation_target(&position, position.parse_uci_move("d2d4").unwrap());
    let predecessor = continuation_target(&position, position.parse_uci_move("e2e4").unwrap());
    let cutoff_target = continuation_target(&position, cutoff_move);
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    table.store(
        position.tt_key(),
        TtPayload::new(4, score_to_tt(200, 3), Bound::Lower, cutoff_move.raw()),
        1,
    );
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(4),
        &stop,
        &mut ordering_history,
    );
    context.path_context[1] = two_ply_prior;
    context.path_context[2] = one_ply_prior;
    context.path_context[3] = predecessor;
    context.first_quiet_predecessor[3] = true;

    let score = context
        .negamax(&mut position, 4, (0, 100), 3, false, false)
        .expect("depth-qualified TT refutation completes");

    assert_eq!(score, 200);
    assert_eq!(context.nodes, 1);
    assert_eq!(context.tt_predecessor_penalties, 1);
    assert_eq!(
        context.continuation_one.cells()[continuation_index(one_ply_prior, predecessor)],
        -16
    );
    assert_eq!(
        context.continuation_two.cells()[continuation_index(two_ply_prior, predecessor)],
        -16
    );
    assert_eq!(context.history[history_index(cutoff_move)], 16);
    assert_eq!(
        context.continuation_one.cells()[continuation_index(predecessor, cutoff_target)],
        16
    );
    assert_eq!(
        context.continuation_two.cells()[continuation_index(one_ply_prior, cutoff_target)],
        16
    );
}

/// Used for verifying that a TT fail-low leaves butterfly and
/// continuation history untouched.
#[test]
fn tt_fail_low_does_not_reward_quiet_history() {
    let mut position = Position::start();
    let stored_move = position.parse_uci_move("g1f3").unwrap();
    let prior_move = position.parse_uci_move("e2e4").unwrap();
    let prior_context = continuation_target(&position, prior_move);
    let older_move = position.parse_uci_move("d2d4").unwrap();
    let older_context = continuation_target(&position, older_move);
    let stored_target = continuation_target(&position, stored_move);
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    table.store(
        position.tt_key(),
        TtPayload::new(4, score_to_tt(-200, 1), Bound::Upper, stored_move.raw()),
        1,
    );
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(4),
        &stop,
        &mut ordering_history,
    );
    context.path_context[2] = older_context;
    context.path_context[3] = prior_context;
    context.first_quiet_predecessor[3] = true;

    let score = context
        .negamax(&mut position, 4, (-100, 0), 3, false, false)
        .expect("depth-qualified TT fail-low completes");

    assert_eq!(score, -200);
    assert_eq!(context.nodes, 1);
    assert_eq!(context.history[history_index(stored_move)], 0);
    assert_eq!(
        context.continuation_one.cells()[continuation_index(prior_context, stored_target)],
        0
    );
    assert_eq!(
        context.continuation_one.cells()[continuation_index(older_context, prior_context)],
        0
    );
    assert_eq!(context.tt_predecessor_penalties, 0);
}

#[test]
fn tt_refutation_without_move_or_qualified_predecessor_does_not_apply_malus() {
    let mut position = Position::start();
    let predecessor = continuation_target(&position, position.parse_uci_move("e2e4").unwrap());
    let prior = continuation_target(&position, position.parse_uci_move("d2d4").unwrap());
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    table.store(
        position.tt_key(),
        TtPayload::new(4, score_to_tt(200, 2), Bound::Lower, NO_MOVE),
        1,
    );
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(4),
        &stop,
        &mut ordering_history,
    );
    context.path_context[1] = prior;
    context.path_context[2] = predecessor;
    context.first_quiet_predecessor[2] = true;

    let score = context
        .negamax(&mut position, 4, (0, 100), 2, false, false)
        .expect("move-less TT beta cutoff completes");

    assert_eq!(score, 200);
    assert_eq!(context.tt_predecessor_penalties, 0);
    assert_eq!(
        context.continuation_one.cells()[continuation_index(prior, predecessor)],
        0
    );

    context.first_quiet_predecessor[2] = false;
    context.penalize_first_quiet_predecessor(4, 2);
    assert_eq!(context.tt_predecessor_penalties, 0);
    assert_eq!(
        context.continuation_one.cells()[continuation_index(prior, predecessor)],
        0
    );
}

/// Used for verifying that PV nodes reduce one ply less than cut nodes
/// while checks and tactical moves stay unreduced.
#[test]
fn principal_variation_lmr_retains_existing_full_depth_exemptions() {
    let cut_context = LateMoveReductionContext {
        node: LmrNode::Cut,
        in_check: false,
        move_kind: LmrMove::Quiet,
        depth: 8,
        searched: 8,
        improving: true,
        child_depth: 7,
    };
    let cut_reduction = late_move_reduction_for(cut_context, || (0, 0));
    let pv_reduction = late_move_reduction_for(
        LateMoveReductionContext {
            node: LmrNode::PrincipalVariation,
            ..cut_context
        },
        || (0, 0),
    );

    assert!(cut_reduction > 1);
    assert_eq!(pv_reduction, cut_reduction - 1);
    assert_eq!(
        late_move_reduction_for(
            LateMoveReductionContext {
                in_check: true,
                ..cut_context
            },
            || (0, 0)
        ),
        0
    );
    assert_eq!(
        late_move_reduction_for(
            LateMoveReductionContext {
                move_kind: LmrMove::Tactical,
                ..cut_context
            },
            || (0, 0)
        ),
        0
    );
}

/// Used for verifying that every full-depth exemption leaves a late move
/// unreduced.
#[test]
fn lmr_honours_every_full_depth_exemption() {
    let base = LateMoveReductionContext {
        node: LmrNode::Cut,
        in_check: false,
        move_kind: LmrMove::Quiet,
        depth: 8,
        searched: 8,
        improving: true,
        child_depth: 7,
    };
    for exempt in [
        LateMoveReductionContext {
            in_check: true,
            ..base
        },
        LateMoveReductionContext {
            move_kind: LmrMove::Tactical,
            ..base
        },
        LateMoveReductionContext { depth: 2, ..base },
        LateMoveReductionContext {
            searched: 2,
            ..base
        },
    ] {
        assert_eq!(
            late_move_reduction_for(exempt, || unreachable!("exempt move read history")),
            0
        );
    }
}

/// Used for verifying that late-move reduction never extends a late move
/// and stays inside its declared clamp over a bounded input grid.
#[test]
fn released_lmr_never_extends_over_the_input_grid() {
    for depth in 3..24_i32 {
        for searched in [3_u16, 4, 8, 16, 32, 63] {
            for history_score in [-4096_i32, 0, depth * depth, 1 << 14] {
                for continuation_score in [CONTINUATION_BAD, 0, CONTINUATION_GOOD] {
                    for improving in [false, true] {
                        for node in [LmrNode::Cut, LmrNode::PrincipalVariation] {
                            let context = LateMoveReductionContext {
                                node,
                                in_check: false,
                                move_kind: LmrMove::Quiet,
                                depth,
                                searched,
                                improving,
                                child_depth: depth - 1,
                            };
                            let released = late_move_reduction_for(context, || {
                                (history_score, continuation_score)
                            });
                            assert!((0..=depth - 1).contains(&released));
                        }
                    }
                }
            }
        }
    }
}

/// Used for verifying that the bound-aligned TT estimate needs a
/// supporting bound direction and ignores mate-range scores.
#[test]
fn tt_estimate_requires_a_supporting_bound_and_rejects_mates() {
    assert_eq!(bound_aligned_tt_estimate(25, 75, Bound::Exact), 75);
    assert_eq!(bound_aligned_tt_estimate(25, 75, Bound::Lower), 75);
    assert_eq!(bound_aligned_tt_estimate(25, 0, Bound::Lower), 25);
    assert_eq!(bound_aligned_tt_estimate(25, -50, Bound::Upper), -50);
    assert_eq!(bound_aligned_tt_estimate(25, 50, Bound::Upper), 25);
    assert_eq!(
        bound_aligned_tt_estimate(25, MATE_THRESHOLD, Bound::Exact),
        25
    );
    assert_eq!(
        bound_aligned_tt_estimate(25, -MATE_THRESHOLD, Bound::Exact),
        25
    );
    assert_eq!(bound_aligned_tt_estimate(25, i32::MIN, Bound::Lower), 25);
    assert_eq!(bound_aligned_tt_estimate(25, i32::MAX, Bound::Upper), 25);
}

/// Tablebase verdicts cannot substitute for a static pruning estimate.
#[test]
fn tt_estimate_rejects_tablebase_verdicts_at_both_thresholds() {
    assert_eq!(
        bound_aligned_tt_estimate(100, TB_WIN_SCORE - 20, Bound::Lower),
        100
    );
    for (sign, bound) in [(1, Bound::Lower), (-1, Bound::Upper)] {
        let ordinary_score = sign * (TB_WIN_THRESHOLD - 1);
        for bound in [Bound::Exact, bound] {
            assert_eq!(
                bound_aligned_tt_estimate(100, ordinary_score, bound),
                ordinary_score
            );
            for magnitude in [TB_WIN_THRESHOLD, TB_WIN_THRESHOLD + 1, MATE_THRESHOLD - 1] {
                let score = sign * magnitude;
                assert_eq!(
                    bound_aligned_tt_estimate(100, score, bound),
                    100,
                    "score={score}, bound={bound:?}"
                );
            }
        }
    }
}

/// Used for verifying that a shallow TT lower bound tightens reverse
/// futility pruning while the raw static evaluation stays recorded.
#[test]
fn shallow_tt_bound_tightens_rfp_without_replacing_raw_static_eval() {
    /// Zero-score evaluator counting how often it is consulted.
    struct ZeroEvaluator {
        /// Used for counting evaluation calls.
        calls: usize,
    }

    impl Evaluator for ZeroEvaluator {
        /// Used for returning zero while counting each evaluation call.
        ///
        /// # Arguments
        ///
        /// * `_position` - ignored position
        ///
        /// # Returns
        ///
        /// Always zero centipawns.
        fn evaluate(&mut self, _position: &Position) -> i32 {
            self.calls += 1;
            0
        }
    }

    impl SearchEvaluator for ZeroEvaluator {}

    let mut position = Position::start();
    let stop = AtomicBool::new(false);
    let mut evaluator = ZeroEvaluator { calls: 0 };
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    table.store(
        position.tt_key(),
        TtPayload::new(0, 500, Bound::Lower, NO_MOVE),
        1,
    );
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(2),
        &stop,
        &mut ordering_history,
    );

    let score = context
        .negamax(&mut position, 1, (-1_000, 100), 1, false, false)
        .expect("bounded RFP activation search completes");

    assert_eq!(score, 500);
    assert_eq!(context.static_evals[1], 0);
    assert_eq!(context.evaluator.calls, 1);
    assert_eq!(context.nodes, 1);
}

/// A shallow lower bound cannot turn reverse futility into a tablebase win.
#[test]
fn shallow_tt_bound_rejects_tablebase_estimate_and_searches_children() {
    let mut position = Position::start();
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    table.store(
        position.tt_key(),
        TtPayload::new(0, score_to_tt(TB_WIN_SCORE - 20, 1), Bound::Lower, NO_MOVE),
        1,
    );
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(2),
        &stop,
        &mut ordering_history,
    );

    let score = context
        .negamax(&mut position, 1, (-1_000, 100), 1, false, false)
        .expect("bounded search completes");

    assert_eq!(score, 0);
    assert!(context.nodes > 1);
}

/// Used for verifying that the root fail-high reduction is inert at its
/// released setting and never drives the re-search below one ply.
#[test]
fn root_research_depth_is_identity_when_released_and_floors_at_one_ply() {
    // Released setting: no reduction at any fail-high count.
    for failed_high in 0..8 {
        assert_eq!(root_research_depth(12, failed_high, 0), 12);
    }
    // A reduction with no fail high yet is also the full depth, which is
    // what makes the first search of every iteration unchanged.
    assert_eq!(root_research_depth(12, 0, 2), 12);

    // Each consecutive fail high subtracts `reduction` plies.
    assert_eq!(root_research_depth(12, 1, 1), 11);
    assert_eq!(root_research_depth(12, 3, 1), 9);
    assert_eq!(root_research_depth(12, 3, 2), 6);

    // The floor holds even when the reduction would run past zero, and
    // saturating arithmetic keeps extreme inputs from wrapping.
    assert_eq!(root_research_depth(4, 9, 3), 1);
    assert_eq!(root_research_depth(4, i32::MAX, 3), 1);
    assert_eq!(root_research_depth(1, 1, 1), 1);

    // A negative reduction is treated as released, never as an extension.
    assert_eq!(root_research_depth(12, 4, -3), 12);
}

/// Used for verifying the null-verification depth gate and the protected
/// ply boundary computation, including saturated inputs.
#[test]
fn deep_null_fail_high_policy_has_an_explicit_verification_boundary() {
    assert!(!requires_null_move_verification(
        NULL_MOVE_VERIFICATION_MIN_DEPTH - 1,
        0,
    ));
    assert!(requires_null_move_verification(
        NULL_MOVE_VERIFICATION_MIN_DEPTH,
        0,
    ));
    assert!(!requires_null_move_verification(
        NULL_MOVE_VERIFICATION_MIN_DEPTH,
        1,
    ));

    assert_eq!(null_move_verification_min_ply(4, 12), 13);
    assert_eq!(null_move_verification_min_ply(4, 0), 5);
    assert_eq!(
        null_move_verification_min_ply(usize::MAX, i32::MAX),
        usize::MAX,
    );
}

/// Used for verifying that a deep null fail-high runs exactly one
/// verification and leaves the position and guard restored.
#[test]
fn deep_null_fail_high_is_verified_and_restores_the_root_position() {
    let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let stop = AtomicBool::new(false);
    // A strong White advantage so null searches fail high.
    let mut evaluator = WhiteAdvantageEvaluator(1_000);
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 12));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(32),
        &stop,
        &mut ordering_history,
    );

    let score = context
        .negamax(
            &mut position,
            NULL_MOVE_VERIFICATION_MIN_DEPTH,
            (-1, 0),
            0,
            false,
            false,
        )
        .expect("bounded verification search completes");

    assert!(score >= 0);
    assert_eq!(context.null_move_verifications, 1);
    assert_eq!(context.null_move_pruning_min_ply, 0);
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that a rejected null verification falls back to the
/// ordinary move search instead of cutting off.
#[test]
fn rejected_null_verification_resumes_the_ordinary_move_search() {
    /// Evaluator optimistic at the root so the null fail-high is later
    /// rejected by the ordinary search.
    struct RootOptimisticEvaluator {
        /// Used for recognizing the root position by its repetition key.
        root_key: u64,
    }

    impl Evaluator for RootOptimisticEvaluator {
        /// Used for scoring the root and Black-to-move nodes high while
        /// penalizing other White-to-move nodes.
        ///
        /// # Arguments
        ///
        /// * `position` - position compared against the stored root key
        ///
        /// # Returns
        ///
        /// 100 centipawns at the root or with Black to move, otherwise
        /// -100.
        fn evaluate(&mut self, position: &Position) -> i32 {
            if position.key() == self.root_key || position.side_to_move() == Color::Black {
                100
            } else {
                -100
            }
        }
    }

    impl SearchEvaluator for RootOptimisticEvaluator {}

    let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let mut null_position = position.clone();
    null_position.make_null().unwrap();
    let null_key = null_position.tt_key();
    let stop = AtomicBool::new(false);
    let mut evaluator = RootOptimisticEvaluator {
        root_key: position.key(),
    };
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 12));
    table.store(null_key, TtPayload::new(64, -100, Bound::Exact, NO_MOVE), 1);
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(32),
        &stop,
        &mut ordering_history,
    );

    let score = context
        .negamax(
            &mut position,
            NULL_MOVE_VERIFICATION_MIN_DEPTH,
            (-1, 0),
            0,
            false,
            false,
        )
        .expect("bounded rejection search completes");

    assert!(score < 0, "ordinary search must reject the null fail-high");
    assert_eq!(context.null_move_verifications, 1);
    assert_eq!(context.null_move_pruning_min_ply, 0);
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that a cancelled null verification restores the
/// recursion guard and the searched position.
#[test]
fn cancelled_null_verification_restores_its_recursion_guard() {
    let mut position = Position::start();
    let original_fen = position.to_fen();
    let mut search = OnePlySearch::classical(AtomicBool::new(true));
    let mut context = search.context();

    assert_eq!(context.verify_null_move(&mut position, 8, 0, 3), None);
    assert_eq!(context.null_move_verifications, 1);
    assert_eq!(context.null_move_pruning_min_ply, 0);
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that PV provenance initializes from this node or its TT entry,
/// overwrites a stale ply slot, and exempts inherited PV nodes from reverse futility.
#[test]
fn tt_pv_initialization_and_inheritance_exempt_reverse_futility() {
    for (pv_node, prior_pv, expected_pv) in [
        (false, None, false),
        (true, None, true),
        (false, Some(false), false),
        (false, Some(true), true),
    ] {
        let mut position = Position::start();
        let stop = AtomicBool::new(false);
        let mut evaluator = NeutralEvaluator;
        let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
        if let Some(was_pv) = prior_pv {
            // Depth zero cannot satisfy the depth-one main-search cutoff.
            table.store(
                position.tt_key(),
                TtPayload::new(0, 0, Bound::Lower, NO_MOVE).with_pv(was_pv),
                1,
            );
        }
        let mut ordering_history = OrderingHistory::try_new().unwrap();
        let mut context = SearchContext::for_test(
            &mut evaluator,
            &mut table,
            shallow_limits(2),
            &stop,
            &mut ordering_history,
        );
        context.tt_pvs[1] = !expected_pv;
        let score = context.negamax(&mut position, 1, (-101, -100), 1, pv_node, false);
        assert_eq!(score, Some(0));
        assert_eq!(context.tt_pvs[1], expected_pv);
        assert_eq!(context.nodes > 1, expected_pv);
        if expected_pv {
            let hit = context.table.probe(position.tt_key()).unwrap();
            assert_eq!(hit.payload.depth(), 1);
            assert!(hit.payload.was_pv());
        }
    }
}

/// Used for verifying that quiescence replaces a non-cutting upper bound while retaining
/// its own probed PV provenance, including when the reused ply slot disagrees.
#[test]
fn quiescence_replacement_preserves_probed_tt_pv() {
    for was_pv in [false, true] {
        for (alpha, beta, bound) in [
            (1, 2, Bound::Upper),
            (-1, 1, Bound::Exact),
            (-2, -1, Bound::Lower),
        ] {
            for mut position in [
                Position::start(),
                Position::from_fen("4k3/8/8/3r4/3R4/8/8/4K3 w - - 0 1").unwrap(),
            ] {
                let has_tactics = !position.legal_tactical_moves().is_empty();
                let stop = AtomicBool::new(false);
                let mut evaluator = NeutralEvaluator;
                let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
                table.store(
                    position.tt_key(),
                    TtPayload::new(0, 100, Bound::Upper, NO_MOVE).with_pv(was_pv),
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
                context.tt_pvs[1] = !was_pv;
                assert_eq!(
                    context.quiescence(&mut position, alpha, beta, 1, 0, false),
                    Some(0),
                );
                let hit = context.table.probe(position.tt_key()).unwrap();
                assert_eq!(hit.payload.depth(), 0);
                assert_eq!(hit.payload.score(), 0);
                assert_eq!(hit.payload.bound(), bound);
                assert_eq!(hit.payload.was_pv(), was_pv);
                assert_eq!(context.nodes > 1, has_tactics && beta > 0);
            }
        }
    }
}

/// Used for verifying the singular trigger gate across depth, entry
/// trust, bound type, score range, root, and exclusion inputs.
#[test]
fn singular_trigger_gating_requires_a_trusted_lower_bound() {
    let tt_depth = SINGULAR_MIN_DEPTH - SINGULAR_TT_DEPTH_MARGIN;
    assert!(singular_trigger_allowed(
        1,
        false,
        SINGULAR_MIN_DEPTH,
        tt_depth,
        Bound::Lower,
        200,
    ));
    assert!(!singular_trigger_allowed(
        0,
        false,
        SINGULAR_MIN_DEPTH,
        tt_depth,
        Bound::Lower,
        200,
    ));
    assert!(!singular_trigger_allowed(
        1,
        true,
        SINGULAR_MIN_DEPTH,
        tt_depth,
        Bound::Lower,
        200,
    ));
    assert!(!singular_trigger_allowed(
        1,
        false,
        SINGULAR_MIN_DEPTH - 1,
        tt_depth,
        Bound::Lower,
        200,
    ));
    assert!(!singular_trigger_allowed(
        1,
        false,
        SINGULAR_MIN_DEPTH,
        tt_depth - 1,
        Bound::Lower,
        200,
    ));
    assert!(!singular_trigger_allowed(
        1,
        false,
        SINGULAR_MIN_DEPTH,
        tt_depth,
        Bound::Exact,
        200,
    ));
    assert!(!singular_trigger_allowed(
        1,
        false,
        SINGULAR_MIN_DEPTH,
        tt_depth,
        Bound::Upper,
        200,
    ));
    assert!(!singular_trigger_allowed(
        1,
        false,
        SINGULAR_MIN_DEPTH,
        tt_depth,
        Bound::Lower,
        MATE_THRESHOLD,
    ));
    assert!(!singular_trigger_allowed(
        1,
        false,
        SINGULAR_MIN_DEPTH,
        tt_depth,
        Bound::Lower,
        -MATE_THRESHOLD,
    ));
}

/// Singular verification excludes decoded tablebase verdicts of either sign.
#[test]
fn singular_trigger_rejects_tablebase_verdicts_at_both_thresholds() {
    let tt_depth = SINGULAR_MIN_DEPTH - SINGULAR_TT_DEPTH_MARGIN;
    for sign in [1, -1] {
        for (magnitude, allowed) in [
            (TB_WIN_THRESHOLD - 1, true),
            (TB_WIN_THRESHOLD, false),
            (TB_WIN_THRESHOLD + 1, false),
        ] {
            let score = sign * magnitude;
            assert_eq!(
                singular_trigger_allowed(
                    1,
                    false,
                    SINGULAR_MIN_DEPTH,
                    tt_depth,
                    Bound::Lower,
                    score
                ),
                allowed,
                "score={score}"
            );
        }
    }
}

/// Used for verifying that a trusted lower-bound TT move runs exactly one
/// singular verification, restores the exclusion slot, and stores the
/// node's result at the full depth rather than the verification depth.
#[test]
fn singular_verification_runs_once_and_stores_the_full_depth_bound() {
    let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let tt_move = position.parse_uci_move("a1a8").unwrap();
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 14));
    let seeded_depth = u16::try_from(SINGULAR_MIN_DEPTH - SINGULAR_TT_DEPTH_MARGIN).unwrap();
    table.store(
        position.tt_key(),
        TtPayload::new(
            seeded_depth,
            score_to_tt(200, 1),
            Bound::Lower,
            tt_move.raw(),
        ),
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

    let score = context
        .negamax(
            &mut position,
            SINGULAR_MIN_DEPTH,
            (150, 300),
            1,
            false,
            false,
        )
        .expect("bounded singular verification search completes");

    assert!(score < 300);
    assert_eq!(context.singular_verifications, 1);
    assert!(context.verification_scratch[1].capacity() > 0);
    assert!(context.order_scratch[1].capacity() >= 64);
    assert!(context.excluded_moves.iter().all(|slot| *slot == NO_MOVE));
    assert_eq!(position.to_fen(), original_fen);
    let hit = context
        .table
        .probe(position.tt_key())
        .expect("the searched node stores its own full-depth bound");
    assert_eq!(
        i32::from(hit.payload.depth()),
        SINGULAR_MIN_DEPTH,
        "the stored depth must be the full depth, not the verification depth",
    );
}

/// Used for verifying that a cancelled singular verification restores the
/// exclusion slot and the searched position.
#[test]
fn cancelled_singular_verification_restores_its_exclusion_slot() {
    let mut position = Position::start();
    let original_fen = position.to_fen();
    let tt_move = position.parse_uci_move("e2e4").unwrap();
    let mut search = OnePlySearch::classical(AtomicBool::new(true));
    let mut context = search.context();

    let order_row = context.order_scratch[3].as_ptr();
    let singular_beta = 200 - SINGULAR_MARGIN * SINGULAR_MIN_DEPTH / 64;
    assert_eq!(
        context.singular_verification_value(
            &mut position,
            SINGULAR_MIN_DEPTH,
            3,
            tt_move,
            singular_beta,
        ),
        None
    );
    assert_eq!(context.singular_verifications, 1);
    assert_eq!(context.order_scratch[3].as_ptr(), order_row);
    assert!(context.excluded_moves.iter().all(|slot| *slot == NO_MOVE));
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that excluding the only legal move fails low at
/// alpha without panicking or storing a transposition bound.
#[test]
fn excluded_forced_move_fails_low_at_alpha_without_a_tt_store() {
    let mut position = Position::from_fen("R6k/6p1/8/8/8/8/8/7K b - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let only_move = position.parse_uci_move("h8h7").unwrap();
    assert_eq!(position.legal_moves(), vec![only_move]);
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(8),
        &stop,
        &mut ordering_history,
    );
    context.excluded_moves[2] = only_move.raw();
    context.tt_pvs[2] = true;

    let score = context.negamax(
        &mut position,
        SINGULAR_MIN_DEPTH,
        (-75, 75),
        2,
        false,
        false,
    );

    assert_eq!(score, Some(-75));
    assert_eq!(context.nodes, 1);
    assert!(context.table.probe(position.tt_key()).is_none());
    assert_eq!(context.excluded_moves[2], only_move.raw());
    assert!(context.tt_pvs[2]);
    assert_eq!(position.to_fen(), original_fen);
}

/// Used for verifying that an active exclusion suppresses the TT cutoff,
/// the TT store, and any recursive singular verification at that node.
#[test]
fn active_exclusion_suppresses_tt_cutoff_store_and_recursive_singular() {
    let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let tt_move = position.parse_uci_move("a1a8").unwrap();
    let excluded_move = position.parse_uci_move("e1d1").unwrap();
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 14));
    table.store(
        position.tt_key(),
        TtPayload::new(64, score_to_tt(500, 1), Bound::Lower, tt_move.raw()).with_pv(true),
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
    context.excluded_moves[1] = excluded_move.raw();

    let score = context
        .negamax(
            &mut position,
            SINGULAR_MIN_DEPTH,
            (-100, 100),
            1,
            false,
            false,
        )
        .expect("bounded excluded-node search completes");

    assert!(
        score < 500,
        "the depth-qualified lower bound must not cut off under exclusion",
    );
    assert_eq!(context.singular_verifications, 0);
    assert_eq!(context.excluded_moves[1], excluded_move.raw());
    assert!(!context.tt_pvs[1], "exclusion keeps its own non-PV flag");
    assert_eq!(position.to_fen(), original_fen);
    let hit = context
        .table
        .probe(position.tt_key())
        .expect("the seeded entry survives the excluded node");
    assert_eq!(hit.payload.depth(), 64);
    assert!(hit.payload.was_pv());
    assert_eq!(score_from_tt(hit.payload.score(), 1), 500);
}

/// Used for verifying that a verification failing high at beta returns
/// the multi-cut value before the move loop and stores no transposition
/// bound for the node.
#[test]
fn failed_high_singular_verification_returns_the_multi_cut_value() {
    let mut position = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
    let original_fen = position.to_fen();
    let tt_move = position.parse_uci_move("a1a8").unwrap();
    let stop = AtomicBool::new(false);
    let mut evaluator = WhiteAdvantageEvaluator(300);
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 14));
    let seeded_depth = u16::try_from(SINGULAR_MIN_DEPTH - SINGULAR_TT_DEPTH_MARGIN).unwrap();
    table.store(
        position.tt_key(),
        TtPayload::new(
            seeded_depth,
            score_to_tt(500, 1),
            Bound::Lower,
            tt_move.raw(),
        ),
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

    let score = context
        .negamax(
            &mut position,
            SINGULAR_MIN_DEPTH,
            (-100, 100),
            1,
            true,
            false,
        )
        .expect("bounded multi-cut search completes");

    assert_eq!(
        score, 300,
        "the node must return the verification value, not the stored bound",
    );
    assert_eq!(context.singular_verifications, 1);
    assert!(context.excluded_moves.iter().all(|slot| *slot == NO_MOVE));
    assert_eq!(position.to_fen(), original_fen);
    let hit = context
        .table
        .probe(position.tt_key())
        .expect("the seeded entry survives the multi-cut node");
    assert_eq!(
        hit.payload.depth(),
        seeded_depth,
        "a multi-cut return must not store a full-depth bound",
    );
    assert_eq!(score_from_tt(hit.payload.score(), 1), 500);
    assert_eq!(hit.payload.bound(), Bound::Lower);
}

/// Compare both orderers with an independent stable sort of the old
/// per-move scores. Check the exchange attached to each emitted capture.
#[test]
fn full_and_deferred_ordering_match_the_stable_reference() {
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut history = OrderingHistory::try_new().unwrap();
    let context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut history,
    );
    let mut row = Vec::new();
    for fen in [
        janus_core::START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/1P4P1/8/8/8/8/1p4p1/R3K2R w KQkq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let moves = position.legal_moves();
        for tt_move in std::iter::once(None).chain(moves.iter().copied().map(Some)) {
            let mut reference = moves.clone();
            reference.sort_by_key(|&mv| {
                std::cmp::Reverse(context.move_order_score(&position, mv, tt_move, 0))
            });
            context.order_moves(&position, &moves, tt_move, 0, &mut row);
            assert!(row
                .iter()
                .map(|entry| entry.mv)
                .eq(reference.iter().copied()));
            context.score_moves(&position, &moves, tt_move, 0, &mut row);
            let actual: Vec<_> = history::OrderedMove::best_first(&mut row)
                .map(|entry| {
                    assert_eq!(
                        entry.exchange.score(&position, entry.mv),
                        mailbox_static_exchange_eval::<false>(&position, entry.mv)
                    );
                    entry.mv
                })
                .collect();
            assert_eq!(actual, reference, "{fen}, TT {tt_move:?}");
        }
    }
}

/// All four promotions share their source and destination. Only the exact
/// table move should get priority, even for an underpromotion.
#[test]
fn table_priority_distinguishes_promotions_and_missing_moves() {
    let position = Position::from_fen("7k/P7/8/8/8/8/8/K7 w - - 0 1").unwrap();
    let moves = position.legal_tactical_moves();
    assert_eq!(moves.len(), 4);
    let mut search = OnePlySearch::classical(AtomicBool::new(false));
    let context = search.context();
    let mut row = Vec::new();
    let queen = position.parse_uci_move("a7a8q").unwrap();
    let unrelated = position.parse_uci_move("a1b1").unwrap();
    for tt_move in [None, Some(unrelated)] {
        context.order_moves(&position, &moves, tt_move, 1, &mut row);
        assert_eq!(row[0].mv, queen);
    }
    for &mv in &moves {
        context.order_moves(&position, &moves, Some(mv), 1, &mut row);
        assert_eq!(row[0].mv, mv);
        if mv != queen {
            assert_eq!(row[1].mv, queen);
        }
    }
}

/// A null move must contribute no history. The fourth predecessor affects
/// ordering but never the two-row score used for reductions.
#[test]
fn quiet_ordering_uses_the_right_rows_across_null_moves() {
    let position = Position::start();
    let mv = position.parse_uci_move("e2e4").unwrap();
    let target = continuation_target(&position, mv);
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut history,
    );

    let last = u16::try_from(history::CONTINUATION_BUCKETS - 1).unwrap();
    context.path_context[1..=4].copy_from_slice(&[0, NO_CONTINUATION, last, 1]);
    context.continuation_one.row_mut(0)[usize::from(target)] = 23;
    context.continuation_two.row_mut(0)[usize::from(target)] = -31;
    context.continuation_four.row_mut(0)[usize::from(target)] = 87;
    context.continuation_one.row_mut(last)[usize::from(target)] = -11;
    context.continuation_two.row_mut(last)[usize::from(target)] = 22;
    context.history[history_index(mv)] = 9;
    for (ply, reduction, ordering) in [
        (0, 0, 9),
        (1, 23, 32),
        (2, -31, -22),
        (3, -11, -2),
        (4, 22, 118),
    ] {
        assert_eq!(context.continuation_score(ply, target), reduction);
        assert_eq!(context.move_order_score(&position, mv, None, ply), ordering);
    }
}

/// A context fixes the mover's color at each lookback distance, even
/// when a null move lies between the two real moves. Every reachable
/// pair must own a distinct cell in its table.
#[test]
fn continuation_layout_is_bijective_on_alternating_sides() {
    const SIDE: usize = 6 * 64;
    let history = OrderingHistory::try_new().unwrap();
    for (distance, table) in [(1, &history.one), (2, &history.two), (4, &history.four)] {
        assert_eq!(table.cells().len(), 2 * SIDE * SIDE);
        let mut used = vec![false; table.cells().len()];
        for prior in 0..2 * SIDE {
            let color = (prior / SIDE + distance) % 2;
            for local in 0..SIDE {
                let target = color * SIDE + local;
                let index = continuation_index(
                    u16::try_from(prior).unwrap(),
                    u16::try_from(target).unwrap(),
                );
                assert!(!used[index]);
                used[index] = true;
            }
        }
        assert!(used.into_iter().all(|cell| cell));
    }
}

/// A stale or caller-supplied table move must never train the opposite
/// color's history just because the piece type and destination fit.
#[test]
fn opponent_move_at_a_table_cutoff_cannot_train_quiet_history() {
    let board = Position::start();
    let wrong = "e7e5".parse::<Move>().unwrap();
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(3),
        &stop,
        &mut history,
    );
    context.path_context[1] = 400;
    context.update_tt_cutoff_history(&board, wrong, 3, 1);
    assert_eq!(context.history[history_index(wrong)], 0);
    assert!(context.continuation_one.cells().iter().all(|&x| x == 0));
    let right = board.parse_uci_move("e2e4").unwrap();
    context.update_tt_cutoff_history(&board, right, 3, 1);
    assert_eq!(
        context.continuation_score(1, continuation_target(&board, right)),
        9
    );
}

/// Both colors must read the same cells that quiet updates wrote. Check
/// each distance in the middle of a real line, including a black target.
#[test]
fn continuation_updates_reach_ordering_and_reductions_for_both_sides() {
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(6),
        &stop,
        &mut history,
    );
    let mut board = Position::start();
    for (ply, text) in ["d2d4", "d7d5", "g1f3", "g8f6", "c2c4", "e7e6"]
        .into_iter()
        .enumerate()
    {
        let mv = board.parse_uci_move(text).unwrap();
        let target = continuation_target(&board, mv);
        if ply >= 4 {
            let alternative = if ply == 4 { "c2c3" } else { "e7e5" };
            let other = board.parse_uci_move(alternative).unwrap();
            let tried = [target, continuation_target(&board, other)];
            context.update_continuation(ply, Some(target), &tried, 3);
            // Ordering includes all three rows. Reductions omit the fourth ply.
            for (candidate, sign) in [(mv, 1), (other, -1)] {
                let t = continuation_target(&board, candidate);
                assert_eq!(context.continuation_score(ply, t), sign * 18);
                assert_eq!(
                    context.move_order_score(&board, candidate, None, ply),
                    sign * 27
                );
            }
        }
        context.path_context[ply + 1] = target;
        board.make_move(mv).unwrap();
    }
}
