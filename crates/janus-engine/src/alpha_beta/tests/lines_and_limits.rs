//! Tactical generator, exchange parity, principal-variation legality, draw rules, limits and helper schedules.

use super::*;

/// Used for verifying that the dedicated tactical generator agrees with the
/// full legal list filtered, over thousands of positions from random play.
#[test]
fn the_tactical_generator_agrees_with_the_full_list_over_random_play() {
    // Two independent paths to the same list: the dedicated tactical
    // generator, and the full legal generator filtered. Quiescence uses the
    // first and nothing but four hand-picked FENs compared them, so an
    // omission there — an en-passant capture, a promotion under check —
    // would cost tactics in every search and fail no test.
    let mut state = 0x5175_6965_7363_656e_u64;
    let mut next = move |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(state >> 33).unwrap_or(0) % bound.max(1)
    };
    let seeds = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];
    let (mut checked, mut promotions, mut en_passants) = (0_usize, 0_usize, 0_usize);
    for seed in seeds {
        for _ in 0..90 {
            let mut position = Position::from_fen(seed).unwrap();
            for _ in 0..40 {
                let expected = position.legal_tactical_moves();
                let mut filtered = position.legal_moves();
                retain_tactical_moves(&position, &mut filtered);
                assert_eq!(
                    filtered,
                    expected,
                    "tactical generation disagrees at {}",
                    position.to_fen()
                );
                promotions += expected
                    .iter()
                    .filter(|mv| mv.promotion().is_some())
                    .count();
                en_passants += expected
                    .iter()
                    .filter(|mv| position.piece_at(mv.to()).is_none() && position.is_capture(**mv))
                    .count();
                checked += 1;
                let legal = position.legal_moves();
                if legal.is_empty() {
                    break;
                }
                let chosen = legal[next(legal.len())];
                position.make_move(chosen).expect("a legal move must apply");
            }
        }
    }
    assert!(checked > 5_000, "only {checked} positions were compared");
    assert!(
        promotions > 20,
        "only {promotions} promotions were generated"
    );
    assert!(
        en_passants > 10,
        "only {en_passants} en-passant captures were generated"
    );
}

/// Used for verifying that the filtered full legal list equals the
/// tactical generator's list on four shapes chosen by hand: the start
/// position, an en-passant capture, a promotion and a quiet position.
#[test]
fn reused_horizon_moves_preserve_tactical_generation_order() {
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "k6r/6P1/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/3q4/8/2B5/8/8/4K3 w - - 0 1",
    ] {
        let position = Position::from_fen(fen).unwrap();
        let expected = position.legal_tactical_moves();
        let mut reused = position.legal_moves();
        retain_tactical_moves(&position, &mut reused);
        assert_eq!(reused, expected, "{fen}");
    }
}

/// Used for verifying that a persistent table keeps clock-sensitive TT
/// entries separate and still reproduces fresh-search results.
#[test]
fn persistent_table_does_not_reuse_entries_across_clock_states() {
    let low_clock =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let high_clock =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 99 42").unwrap();
    assert_eq!(low_clock.key(), high_clock.key());
    assert_ne!(low_clock.tt_key(), high_clock.tt_key());
    // Clock 0 is clock-free and 99 lies past the score guard: the two
    // states keep separate bucketed entries too.
    assert_ne!(search_tt_key(&low_clock), search_tt_key(&high_clock));

    let mut persistent = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    persistent.search(&low_clock, shallow_limits(2)).unwrap();
    assert!(persistent.table.probe(search_tt_key(&low_clock)).is_some());
    assert!(persistent.table.probe(search_tt_key(&high_clock)).is_none());

    let reused = persistent.search(&high_clock, shallow_limits(2)).unwrap();
    let fresh = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search(&high_clock, shallow_limits(2))
        .unwrap();
    assert_eq!(reused.best_move, fresh.best_move);
    assert_eq!(reused.score, fresh.score);
    assert_eq!(reused.depth, fresh.depth);
    assert_eq!(reused.principal_variation, fresh.principal_variation);
}

/// Used for verifying that the released search ignores an evaluator's
/// quiet move-order prior.
///
/// `STR-20260811-379` removed the prior from the released defaults after a
/// pre-declared pool of 800 clocked pairs put it at `+49.85` Elo
/// `[+37.71, +61.88]` to drop it. The released weight of zero must skip the
/// evaluator call entirely rather than multiply its result away, so this
/// pins the score at zero for a move the evaluator rates highly.
#[test]
fn released_ordering_ignores_the_evaluator_quiet_prior() {
    /// Neutral evaluator that boosts one preferred quiet move's prior.
    struct PreferredQuiet(Move);

    impl Evaluator for PreferredQuiet {
        /// Used for returning a constant zero score for every position.
        ///
        /// # Arguments
        ///
        /// * `_position` - ignored position
        ///
        /// # Returns
        ///
        /// Always zero centipawns.
        fn evaluate(&mut self, _position: &Position) -> i32 {
            0
        }
    }

    impl SearchEvaluator for PreferredQuiet {
        /// Used for granting the preferred move an 8,000-point ordering
        /// prior.
        ///
        /// # Arguments
        ///
        /// * `_position` - ignored position
        /// * `mv` - candidate quiet move
        ///
        /// # Returns
        ///
        /// 8,000 for the preferred move, otherwise zero.
        fn quiet_move_order_prior(&self, _position: &Position, mv: Move) -> i32 {
            i32::from(mv == self.0) * 8_000
        }
    }

    let position = Position::start();
    let preferred = position.parse_uci_move("g1f3").unwrap();
    let other = position.parse_uci_move("b1c3").unwrap();
    let stop = AtomicBool::new(false);
    let mut evaluator = PreferredQuiet(preferred);
    let mut table = TableStorage::Local(TranspositionTable::new(16));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(1),
        &stop,
        &mut ordering_history,
    );

    assert_eq!(
        context
            .evaluator
            .quiet_move_order_prior(&position, preferred),
        8_000
    );
    assert_eq!(
        context.evaluator.quiet_move_order_prior(&position, other),
        0
    );
    assert_eq!(context.move_order_score(&position, preferred, None, 0), 0);
    assert_eq!(context.move_order_score(&position, other, None, 0), 0);
}

/// A player can decline any recapture. Returning to a previous material
/// balance does not settle the trade if another attacker is still present.
#[test]
fn exchange_keeps_stopping_scores_separate_from_material() {
    for (fen, uci, expected) in [
        // Nxd5 Nxd5 Rxd5 wins the pawn if the rook survives.
        ("7k/8/5n2/3p4/5N2/8/8/K2R4 w - - 0 1", "f4d5", 100),
        // With ...Rxd5 available, White should stop after losing the knight.
        ("3r3k/8/5n2/3p4/5N2/8/8/K2R4 w - - 0 1", "f4d5", -200),
        // Nxd5 Rdxd5 exd5 Rxd5 still favors White by two pawns.
        // Black does better by declining the first recapture.
        ("3r3k/8/8/3p3r/4PN2/8/8/K7 w - - 0 1", "f4d5", 100),
        // Multiple recaptures also matter with Black moving first.
        (
            "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P2P/2N2N2/PPQBBPP1/R3K2R b KQkq - 0 1",
            "b6d5",
            -100,
        ),
    ] {
        let position = Position::from_fen(fen).unwrap();
        let mv = position.parse_uci_move(uci).unwrap();
        assert_eq!(
            mailbox_static_exchange_eval::<false>(&position, mv),
            expected
        );
        assert_eq!(static_exchange_eval::<false>(&position, mv), expected);
        assert_eq!(
            static_exchange_eval::<true>(&position, mv),
            mailbox_static_exchange_eval::<true>(&position, mv)
        );
    }
}

/// Used for proving the bitboard static exchange agrees with the mailbox
/// simulation it replaced, move for move.
///
/// `STR-20260812-387` is a throughput change and is only that if the two
/// forms return the same centipawn balance for every move they are asked
/// about. The exchange feeds both capture ordering and the
/// `STR-20260810-362` quiet prune, so a disagreement would change which
/// moves are searched rather than fail visibly.
///
/// The sweep walks a self-play line from each seeded position and compares
/// the two implementations on **every legal move** of every position along
/// it, captures and quiets alike. That reaches the cases hand-written
/// fixtures miss: x-ray discoveries, en-passant victims off the
/// destination square, promotions inside the exchange, and — the reason
/// this test exists — squares contested by a knight and a bishop at once,
/// which are worth the same 300 and so must be tie-broken by square index
/// across both kinds.
#[test]
fn bitboard_exchange_matches_the_mailbox_reference() {
    const SEEDS: [&str; 4] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];
    let mut compared = 0_usize;
    for fen in SEEDS {
        let mut position = Position::from_fen(fen).expect("seed parses");
        let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 14);
        for _ in 0..24 {
            for mv in position.legal_moves() {
                assert_eq!(
                    static_exchange_eval::<false>(&position, mv),
                    mailbox_static_exchange_eval::<false>(&position, mv),
                    "capture exchange mismatch for {mv} in {}",
                    position.to_fen()
                );
                assert_eq!(
                    quiet_exchange_eval::<false>(&position, mv),
                    mailbox_quiet_exchange_eval::<false>(&position, mv),
                    "quiet exchange mismatch for {mv} in {}",
                    position.to_fen()
                );
                compared += 1;
            }
            let Ok(result) = searcher.search(&position, shallow_limits(4)) else {
                break;
            };
            let Some(best) = result.best_move else {
                break;
            };
            if position.make_move(best).is_err() {
                break;
            }
        }
    }
    assert!(compared > 2_000, "sweep covered only {compared} moves");
}

/// Used for pinning the bitboard exchange evaluators to the mailbox
/// reference on the cases a search-driven line rarely reaches.
///
/// The seeds are promotion-rich and en-passant positions; each is walked
/// down many deterministic pseudo-random lines, and **every legal move**
/// along them is compared on both value scales. Counters assert that each
/// hard case was actually exercised, so a seed edit that stops reaching
/// one fails here instead of silently thinning the sweep.
#[test]
fn bitboard_exchange_matches_the_mailbox_reference_on_promotions_and_en_passant() {
    const SEEDS: [&str; 6] = [
        "r3k2r/1P4P1/8/8/8/8/1p4p1/R3K2R w KQkq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "r1bqkb1r/pP1p1ppp/2n2n2/8/8/8/PPPP1PpP/RNBQKB1R w KQkq - 0 1",
        "2kr3r/p1ppqpb1/bn2Qnp1/3PN3/1p2P3/2N4p/PPPBBPPP/R3K2R b KQ - 3 2",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/P1k5/8/8/8/8/1p1K4/8 w - - 0 1",
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let (mut compared, mut captures, mut promotions, mut en_passant) = (0_usize, 0, 0, 0);
    for fen in SEEDS {
        for _line in 0..12 {
            let mut position = Position::from_fen(fen).expect("seed parses");
            for _ply in 0..60 {
                let moves = position.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let ordered = LesserThreats::new(&position, position.side_to_move().opposite());
                let threats = QuietThreats::new(&position, Some(ordered));
                assert_eq!(threats, QuietThreats::new(&position, None));
                for &mv in &moves {
                    let exact = mailbox_static_exchange_eval::<false>(&position, mv);
                    assert_eq!(
                        static_exchange_eval::<false>(&position, mv),
                        exact,
                        "search-unit exchange mismatch for {mv} in {}",
                        position.to_fen()
                    );
                    if let Some(victim) = captured_piece(&position, mv) {
                        let moving = position.piece_at(mv.from()).unwrap();
                        let exchange = exchange::CaptureExchange::classify_capture(
                            &position, mv, moving, victim,
                        );
                        let losing = mv.promotion().is_none()
                            && material_value(victim.kind) < material_value(moving.kind)
                            && exact < 0;
                        assert_eq!(exchange.loses_material(), losing, "{mv} in {fen}");
                        assert_eq!(exchange.score(&position, mv), exact, "{mv} in {fen}");
                    }
                    assert_eq!(
                        static_exchange_eval::<true>(&position, mv),
                        mailbox_static_exchange_eval::<true>(&position, mv),
                        "evaluator-unit exchange mismatch for {mv} in {}",
                        position.to_fen()
                    );
                    let expected = mailbox_quiet_exchange_eval::<false>(&position, mv);
                    assert_eq!(
                        quiet_exchange_eval::<false>(&position, mv),
                        expected,
                        "quiet exchange mismatch for {mv} in {}",
                        position.to_fen()
                    );
                    for depth in 1..=8 {
                        let threshold = -params::QUIET_SEE_PRUNE_MARGIN * depth * depth;
                        assert_eq!(
                            threats.below(&position, mv, threshold),
                            expected < threshold,
                            "quiet prune mismatch for {mv} at {threshold} in {}",
                            position.to_fen()
                        );
                    }
                    compared += 1;
                    captures += usize::from(captured_piece(&position, mv).is_some());
                    promotions += usize::from(mv.promotion().is_some());
                    en_passant += usize::from(
                        position.piece_at(mv.to()).is_none()
                            && captured_piece(&position, mv).is_some(),
                    );
                }
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let pick = moves[usize::try_from(state % moves.len() as u64).unwrap_or(0)];
                if position.make_move(pick).is_err() {
                    break;
                }
            }
        }
    }
    assert!(compared > 20_000, "sweep covered only {compared} moves");
    assert!(captures > 2_000, "only {captures} captures");
    assert!(promotions > 500, "only {promotions} promotions");
    assert!(en_passant > 20, "only {en_passant} en-passant captures");
}

/// Used for verifying that a stalemate returns no move, a zero score, and
/// a fresh-generation hashfull of zero.
#[test]
fn returns_no_move_for_stalemate() {
    let position = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 8);
    let populated = searcher
        .search(&Position::start(), shallow_limits(2))
        .unwrap();
    assert!(populated.hashfull_per_mille > 0);

    let result = searcher.search(&position, shallow_limits(2)).unwrap();
    assert_eq!(result.best_move, None);
    assert_eq!(result.score, 0);
    assert_eq!(result.hashfull_per_mille, 0);
}

/// Used for verifying that identical searches are deterministic and yield
/// a fully legal principal variation.
#[test]
fn deterministic_search_returns_a_legal_pv() {
    let position = Position::start();
    let mut first_searcher = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    let first = first_searcher.search(&position, shallow_limits(4)).unwrap();
    let mut second_searcher = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    let second = second_searcher
        .search(&position, shallow_limits(4))
        .unwrap();
    assert_eq!(first.best_move, second.best_move);
    assert_eq!(first.score, second.score);
    assert_eq!(first.principal_variation, second.principal_variation);

    let mut replay = position;
    for mv in first.principal_variation {
        assert!(replay.legal_moves().contains(&mv));
        replay.make_move(mv).unwrap();
    }
}

/// Used for verifying that the principal variation is a legal sequence
/// from many positions, not only the start.
///
/// The test above checks this property once, from the starting position at
/// depth four. A principal variation is assembled from transposition
/// entries, so the way it goes wrong is a key collision handing back a move
/// that is legal in some *other* position -- which the opening will not
/// show. `TEST-20260914-646` walks random games instead, so the roots carry
/// pins, promotions, castling rights in every state, and Chess960 geometry.
///
/// The board is replayed through the whole variation rather than only its
/// first move, because a collision two plies deep is exactly what a
/// root-only check misses.
#[test]
fn the_principal_variation_is_legal_from_walked_positions() {
    let starts = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // One searcher across all roots, so its table carries entries from
    // earlier positions into later ones -- which is the condition a
    // collision needs and a fresh table per position would remove.
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    let mut roots = 0_usize;
    let mut variation_plies = 0_usize;

    for start in starts {
        let mut position = Position::from_fen(start).unwrap();
        for ply in 0..24 {
            let legal = position.legal_moves();
            if legal.is_empty() {
                break;
            }
            if ply >= 2 {
                let result = searcher
                    .search(&position, SearchLimits::depth(5).with_nodes(20_000))
                    .unwrap();
                let best = result.best_move.expect("a position with moves has a best");
                assert!(
                    legal.contains(&best),
                    "illegal best move {best} at {}",
                    position.to_fen()
                );
                assert_eq!(
                    result.principal_variation.first(),
                    Some(&best),
                    "the variation does not start at the best move at {}",
                    position.to_fen()
                );
                let mut replay = position.clone();
                for mv in &result.principal_variation {
                    assert!(
                        replay.legal_moves().contains(mv),
                        "illegal variation move {mv} at {} in {}",
                        replay.to_fen(),
                        position.to_fen()
                    );
                    replay.make_move(*mv).unwrap();
                    variation_plies += 1;
                }
                roots += 1;
            }
            let index =
                usize::try_from(next() % legal.len() as u64).expect("a move index fits a pointer");
            position.make_move(legal[index]).unwrap();
        }
    }
    // A run that searched nothing, or only returned one-move variations,
    // would satisfy every assertion above.
    assert!(roots >= 60, "too few roots searched: {roots}");
    assert!(
        variation_plies >= roots * 2,
        "variations were too short to test replay: {variation_plies} over {roots}"
    );
}

/// Used for verifying that a table cutoff below the root no longer cuts
/// the reported line short (JAN-UCI-009).
///
/// A deeper earlier search leaves exact entries along its line, so a
/// shallower search with the same table returns from ply one on a table
/// cutoff and collects a one-move line. That is what the helpers' entries
/// do to the main worker under `Threads>1`, made deterministic here.
#[test]
fn a_table_cutoff_below_the_root_does_not_truncate_the_reported_line() {
    let position = Position::start();
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 16);
    searcher.search(&position, shallow_limits(9)).unwrap();
    let stop = AtomicBool::new(false);
    let mut reported = Vec::new();
    let result = searcher
        .search_single(
            SearchRequest::new(&position, shallow_limits(6), &stop),
            |info| {
                reported.push((info.depth, info.principal_variation.clone()));
            },
        )
        .unwrap();
    assert_eq!(reported.len(), 6);
    for (depth, line) in &reported {
        assert_full_legal_line(&position, *depth, line);
    }
    assert_eq!(
        result.principal_variation.first(),
        result.best_move.as_ref()
    );
    assert_eq!(result.principal_variation, reported[5].1);

    let mut lines = Vec::new();
    searcher
        .search_request(
            SearchRequest {
                multi_pv: 2,
                ..SearchRequest::new(&position, shallow_limits(6), &stop)
            },
            |infos| {
                lines.extend(
                    infos
                        .iter()
                        .map(|info| (info.depth, info.principal_variation.clone())),
                );
            },
        )
        .unwrap();
    assert_eq!(lines.len(), 12);
    for (depth, line) in &lines {
        assert_full_legal_line(&position, *depth, line);
    }
}

impl OnePlySearch<NeutralEvaluator> {
    fn reporting_pv(table: TableStorage) -> Self {
        Self::new(NeutralEvaluator, table, AtomicBool::new(false))
    }

    fn context_with_root_move(&mut self, first_move: Move) -> SearchContext<'_, NeutralEvaluator> {
        let context = self.context();
        context.pv[0] = vec![first_move];
        context
    }
}

/// Used for verifying where the table continuation of a reported line
/// stops.
///
/// The table holds a knight shuffle that returns to the root: the
/// continuation stops on the repeated position instead of cycling to the
/// length bound. A stored move that is illegal where it is found ends the
/// line, and the length bound caps it.
#[test]
fn the_reported_line_continuation_stops_at_repetition_illegality_and_depth() {
    let root = Position::start();
    let shuffle = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"];
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut walked = root.clone();
    let mut moves = Vec::new();
    for text in shuffle {
        let mv = walked.parse_uci_move(text).unwrap();
        let key = walked.tt_key_from_repetition_key(walked.key());
        table.store(key, TtPayload::new(4, 0, Bound::Exact, mv.raw()), 1);
        walked.make_move(mv).unwrap();
        moves.push(mv);
    }
    let mut search = OnePlySearch::reporting_pv(table);
    let context = search.context_with_root_move(moves[0]);
    assert_eq!(context.reported_root_pv(&root, 20), moves[..4].to_vec());
    assert_eq!(context.reported_root_pv(&root, 3), moves[..3].to_vec());
    // The collected prefix is never shortened, even past the bound.
    context.pv[0] = moves[..4].to_vec();
    assert_eq!(context.reported_root_pv(&root, 2), moves[..4].to_vec());

    // A rook's path for Black's queen-side knight: `make_move` would
    // carry it out, because it does not check piece geometry.
    let mut after_one = root.clone();
    after_one.make_move(moves[0]).unwrap();
    let illegal = Move::new("b8".parse().unwrap(), "b5".parse().unwrap(), None);
    assert!(!after_one.legal_moves().contains(&illegal));
    assert!(after_one.clone().make_move(illegal).is_ok());
    context.table.store(
        after_one.tt_key_from_repetition_key(after_one.key()),
        TtPayload::new(9, 0, Bound::Exact, illegal.raw()),
        2,
    );
    context.pv[0] = vec![moves[0]];
    assert_eq!(context.reported_root_pv(&root, 20), vec![moves[0]]);
}

/// Used for verifying that a reported line continues through the shared
/// table's line section where a helper has reused a position's main bucket
/// (`JAN-UCI-035`).
///
/// The line is only in the line section, as after every one of its main
/// buckets has been taken by another position: the walk follows it to its
/// end. The line section comes before a main-section move, which continues
/// the line where the line section holds nothing, and a local table keeps no
/// line section, so the one-thread continuation is the table alone.
#[test]
fn a_reused_bucket_continues_the_reported_line_from_the_line_section() {
    let root = Position::start();
    let mut table = TableStorage::Shared(Arc::new(SharedTranspositionTable::new(1 << 10)));
    let mut local = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut walked = root.clone();
    let mut moves = Vec::new();
    for text in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"] {
        let mv = walked.parse_uci_move(text).unwrap();
        let key = walked.tt_key_from_repetition_key(walked.key());
        let payload = TtPayload::new(4, 0, Bound::Exact, mv.raw());
        table.store_line(key, payload, &[], 1);
        local.store_line(key, payload, &[], 1);
        assert!(table.probe(key).is_none());
        assert!(local.probe_line(key).is_none());
        walked.make_move(mv).unwrap();
        moves.push(mv);
    }
    let mut search = OnePlySearch::reporting_pv(table);
    let context = search.context_with_root_move(moves[0]);
    assert_eq!(context.reported_root_pv(&root, 20), moves);

    let mut after_one = root.clone();
    after_one.make_move(moves[0]).unwrap();
    let sicilian = after_one.parse_uci_move("c7c5").unwrap();
    context.table.store(
        after_one.tt_key_from_repetition_key(after_one.key()),
        TtPayload::new(4, 0, Bound::Exact, sicilian.raw()),
        1,
    );
    assert_eq!(context.reported_root_pv(&root, 20), moves);
    let morphy = walked.parse_uci_move("a7a6").unwrap();
    context.table.store(
        walked.tt_key_from_repetition_key(walked.key()),
        TtPayload::new(4, 0, Bound::Exact, morphy.raw()),
        1,
    );
    assert_eq!(
        context.reported_root_pv(&root, 20),
        [&moves[..], &[morphy]].concat()
    );

    let mut search = OnePlySearch::reporting_pv(local);
    let context = search.context_with_root_move(moves[0]);
    assert_eq!(context.reported_root_pv(&root, 20), vec![moves[0]]);
}

/// Used for verifying that one line entry carries a reported line's whole
/// tail (`JAN-UCI-035B`).
///
/// Only the position after the collected first move has an entry, as when a
/// helper has reused the buckets of every later position on the line: its
/// continuation is played on to its end, cut at the iteration depth. A
/// continuation move that is not legal where it is reached ends the
/// continuation there, and the walk asks the table about that position
/// instead.
#[test]
fn one_line_entry_carries_the_whole_reported_tail() {
    let root = Position::start();
    let mut table = TableStorage::Shared(Arc::new(SharedTranspositionTable::new(1 << 10)));
    let mut walked = root.clone();
    let mut moves = Vec::new();
    let mut keys = Vec::new();
    for text in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"] {
        let mv = walked.parse_uci_move(text).unwrap();
        keys.push(walked.tt_key_from_repetition_key(walked.key()));
        walked.make_move(mv).unwrap();
        moves.push(mv);
    }
    let entry = TtPayload::new(5, 0, Bound::Exact, moves[1].raw());
    table.store_line(keys[1], entry, &moves[2..], 1);
    let mut search = OnePlySearch::reporting_pv(table);
    let context = search.context_with_root_move(moves[0]);
    assert_eq!(context.reported_root_pv(&root, 20), moves);
    assert_eq!(context.reported_root_pv(&root, 4), moves[..4]);

    // `e2e4` cannot be played again after `b8c6`; `f1c4` comes from the
    // main section in its place.
    let illegal_tail = [moves[2], moves[3], moves[0]];
    context.table.store_line(keys[1], entry, &illegal_tail, 2);
    let mut before_bishop = root.clone();
    for &mv in &moves[..4] {
        before_bishop.make_move(mv).unwrap();
    }
    let italian = before_bishop.parse_uci_move("f1c4").unwrap();
    context.table.store(
        keys[4],
        TtPayload::new(2, 0, Bound::Exact, italian.raw()),
        2,
    );
    assert_eq!(
        context.reported_root_pv(&root, 20),
        [&moves[..4], &[italian]].concat()
    );
}

/// Used for verifying that a search over a shared table keeps the exact
/// results of its principal-variation nodes in the line section, which is
/// what the reported line is continued with (`JAN-UCI-035`), each with the
/// part of the reported line that follows it (`JAN-UCI-035B`).
///
/// Each position the final line passes through below the root holds the
/// line's next move there, and moves that agree with the rest of the line;
/// the reply to the root move carries at least the move after it. Without the
/// node-exit store the section is empty, and with an empty continuation the
/// reply's entry carries nothing.
#[test]
fn a_shared_table_search_keeps_its_line_in_the_line_section() {
    let position = Position::start();
    let table = Arc::new(SharedTranspositionTable::new(1 << 16));
    let mut searcher = AlphaBeta::with_shared_tt(Classical, Arc::clone(&table));
    let result = searcher.search(&position, shallow_limits(6)).unwrap();
    let line = &result.principal_variation;
    assert!(line.len() >= 4, "line too short to test: {line:?}");
    let mut walked = position.clone();
    walked.make_move(line[0]).unwrap();
    let reply = table.probe_line(search_tt_key(&walked)).unwrap();
    assert_eq!(reply.continuation.first(), Some(&line[2]));
    for (index, mv) in line.iter().enumerate().take(4).skip(1) {
        let found = table
            .probe_line(search_tt_key(&walked))
            .expect("a principal-variation position is in the line section");
        assert_eq!(found.hit.payload.best_move(), Some(*mv));
        assert_eq!(found.hit.payload.bound(), Bound::Exact);
        assert!(
            line[index + 1..].starts_with(&found.continuation),
            "{:?} does not follow {:?}",
            found.continuation,
            &line[..=index]
        );
        walked.make_move(*mv).unwrap();
    }
}

/// Used for verifying that the table continuation of a reported line
/// stops on a position the game before the root already holds twice
/// (JAN-REVIEW-PV-GAMEHIST).
///
/// The search scores that position as a threefold draw and searches no
/// further, so a line running past it would show moves after the game is
/// over. One earlier occurrence is not a draw for the search, and the
/// line continues through it.
#[test]
fn the_reported_line_continuation_stops_at_a_game_history_threefold() {
    let root = Position::start();
    let shuffle = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"];
    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut walked = root.clone();
    let mut moves = Vec::new();
    let mut reached = Vec::new();
    for text in shuffle {
        let mv = walked.parse_uci_move(text).unwrap();
        let key = walked.tt_key_from_repetition_key(walked.key());
        table.store(key, TtPayload::new(4, 0, Bound::Exact, mv.raw()), 1);
        walked.make_move(mv).unwrap();
        moves.push(mv);
        reached.push(walked.key());
    }
    // The position after `g1f3 g8f6`, seen twice before the root.
    let twice = [reached[1], reached[1]];
    for (history, expected) in [(&twice[..], 2), (&twice[..1], 4)] {
        let mut ordering_history = OrderingHistory::try_new().unwrap();
        let context = SearchContext::new(
            &mut evaluator,
            &mut table,
            1,
            history,
            shallow_limits(1),
            &stop,
            Instant::now(),
            None,
            0,
            &mut [],
            &mut ordering_history,
        );
        context.pv[0] = vec![moves[0]];
        assert_eq!(
            context.reported_root_pv(&root, 20),
            moves[..expected].to_vec()
        );
    }
}

/// Used for pinning the evaluator-denominated material table to the exact
/// values `STR-20260807-342` was screened with.
///
/// The table is derived from the evaluator's own `MATERIAL` so the two
/// cannot desynchronise, but a retune of `MATERIAL` would silently move a
/// *measured* candidate. This makes that visible: if the derivation moves,
/// the candidate owes a fresh screen rather than inheriting an old result.
#[test]
fn evaluator_material_table_matches_the_screened_values() {
    // Re-pinned 2026-08-13 by `STR-20260812-392` round two, which refit
    // `MATERIAL`. This tripwire did its job: the quiet SEE prune's margin
    // was screened against the *previous* derivation, so that calibration
    // is now inherited rather than measured and owes a fresh screen.
    assert_eq!(evaluator_material_value(PieceKind::Pawn), 104);
    assert_eq!(evaluator_material_value(PieceKind::Knight), 377);
    assert_eq!(evaluator_material_value(PieceKind::Bishop), 407);
    assert_eq!(evaluator_material_value(PieceKind::Rook), 638);
    assert_eq!(evaluator_material_value(PieceKind::Queen), 1_282);
    assert_eq!(evaluator_material_value(PieceKind::King), 20_000);
}

/// Used for verifying the two material scales stay in the fixed ratio the
/// unit repair assumes.
///
/// `AUDIT-20260807-341`'s finding was that these two tables are compared
/// against each other. They are allowed to differ — one is search
/// denominated, one evaluator denominated — but the evaluator side must
/// remain a calibration of the evaluator's own values, never an
/// independently maintained list.
#[test]
fn evaluator_material_table_is_a_calibration_of_the_evaluator() {
    for kind in [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
    ] {
        assert_eq!(
            evaluator_material_value(kind),
            crate::classical::classical_material_value(kind),
            "{kind:?} diverges from the evaluator's own material scale"
        );
    }
}

/// Used for verifying the fixed-node reference search against its golden
/// best move, score, depth, node count, and PV.
#[test]
fn local_fixed_node_reference_path_has_stable_golden() {
    let position = Position::start();
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 20)
        .search(&position, SearchLimits::depth(64).with_nodes(200_000))
        .unwrap();
    // Compare UCI text so a failed assertion prints a readable line.
    let expected_pv = [
        "b1c3", "g8f6", "d2d4", "d7d5", "g1f3", "c8f5", "c1f4", "e7e6", "c3b5", "b8a6", "c2c3",
        "c7c6",
    ];

    assert_eq!(
        result.best_move.map(|mv| mv.to_string()).as_deref(),
        Some("b1c3")
    );
    assert_eq!(result.score, 23);
    assert_eq!(result.depth, 12);
    assert_eq!(result.nodes, 200_000);
    assert_eq!(
        result
            .principal_variation
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        expected_pv
    );
}

/// Used for verifying that game-history threefold adjudication requires
/// two matching prior occurrences.
///
/// The adjudicated node is the root's only permitted child, since the
/// root itself is never adjudicated (JAN-UCI-006).
#[test]
fn game_history_requires_two_prior_occurrences_for_threefold() {
    let position =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3").unwrap();
    let knight_out = position.parse_uci_move("g1f3").unwrap();
    let mut child = position.clone();
    child.make_move(knight_out).unwrap();
    let key = child.key();
    let other_side = key ^ 0x9e37_79b9_7f4a_7c15;
    let limits = shallow_limits(2);
    let stop = AtomicBool::new(false);
    let search = |history: &[u64]| {
        AlphaBeta::with_tt_entries(Classical, 1 << 12)
            .search_single(
                SearchRequest {
                    history,
                    root_moves: Some(&[knight_out]),
                    ..SearchRequest::new(&position, limits.clone(), &stop)
                },
                |_| {},
            )
            .unwrap()
    };

    let no_history = search(&[]);
    let one_prior = search(&[other_side, key]);
    let two_prior = search(&[key, other_side, key]);

    assert_ne!(no_history.score, 0);
    assert_eq!(one_prior.score, no_history.score);
    assert_eq!(two_prior.score, 0);
}

/// Used for verifying that a root which is already a threefold by game
/// history is searched, not adjudicated (JAN-UCI-006).
///
/// A threefold must be claimed, so an engine asked to move from one still
/// owes its best move. The history repeats only the root, which no node
/// below the root can reach without first repeating on the search path,
/// so the search is the one a root without history receives.
#[test]
fn a_root_threefold_by_history_is_searched_like_a_fresh_root() {
    let position =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3").unwrap();
    let key = position.key();
    let other_side = key ^ 0x9e37_79b9_7f4a_7c15;
    let limits = shallow_limits(3);

    let fresh = AlphaBeta::with_tt_entries(Classical, 1 << 12)
        .search(&position, limits.clone())
        .unwrap();
    let threefold = AlphaBeta::with_tt_entries(Classical, 1 << 12)
        .search_with_history(&position, &[key, other_side, key, other_side], limits)
        .unwrap();

    assert_ne!(fresh.score, 0);
    assert!(!threefold.principal_variation.is_empty());
    assert!(threefold.nodes > 100, "{threefold:?}");
    assert_eq!(threefold.best_move, fresh.best_move);
    assert_eq!(threefold.score, fresh.score);
    assert_eq!(threefold.principal_variation, fresh.principal_variation);
    assert_eq!(threefold.nodes, fresh.nodes);
}

/// Used for verifying that a root whose halfmove clock has already reached
/// one hundred is searched, not adjudicated (JAN-UCI-006).
///
/// Every reply keeps the clock running, so each child is a fifty-move
/// draw and the searched score is zero; the root still returns a move and
/// a principal variation.
#[test]
fn a_fifty_move_root_is_searched_and_returns_a_move() {
    let position = Position::from_fen("8/8/8/4k3/8/8/4K3/4Q3 w - - 100 80").unwrap();
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 12)
        .search(&position, shallow_limits(4))
        .unwrap();

    assert_eq!(result.depth, 4);
    assert_eq!(result.score, 0);
    assert!(result.nodes > 20, "{result:?}");
    let best = result
        .best_move
        .expect("a fifty-move root still has a move");
    assert!(position.legal_moves().contains(&best));
    assert_eq!(result.principal_variation.first(), Some(&best));
}

/// Used for verifying that the first recurrence of a position on the
/// search path adjudicates as a cycle draw.
#[test]
fn in_search_first_recurrence_is_a_deliberate_cycle_draw() {
    let position =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3").unwrap();
    let key = position.key();
    let mut search = OnePlySearch::classical(AtomicBool::new(false));
    let mut context = search.context();
    context.path_keys[0] = key;

    assert!(context.is_search_draw(&position, 2, key));
}

/// Used for verifying that a helper publishes shared-table entries tagged
/// with the coordinator-advanced generation.
#[test]
fn helper_cross_fills_the_shared_table_generation() {
    let position = Position::start();
    let table = Arc::new(SharedTranspositionTable::new(1 << 12));
    let main = AlphaBeta::with_shared_tt(Classical, Arc::clone(&table));
    let mut helper = AlphaBeta::with_shared_tt(Classical, Arc::clone(&table));
    let generation = main.advance_shared_generation().unwrap();
    let stop = AtomicBool::new(false);

    let result = helper
        .search_single(
            SearchRequest {
                worker_index: 1,
                ..SearchRequest::new(&position, shallow_limits(4), &stop)
            },
            |_| {},
        )
        .unwrap();
    assert!(result.nodes > 0);
    let root_hit = table
        .probe(search_tt_key(&position))
        .expect("helper publishes the unrestricted root bound");
    assert_eq!(root_hit.generation, generation);
}

/// Used for pinning the helper node tally (`JAN-UCI-06`): a helper whose
/// limits carry a tally publishes exactly the whole stop-check intervals of
/// the nodes it visited, a lower bound within one interval of its exact count,
/// and searches the same tree to the same result as without a tally.
#[test]
fn helper_node_tally_publishes_whole_intervals_and_changes_nothing() {
    use std::sync::atomic::AtomicU64;

    let position = Position::start();
    let stop = AtomicBool::new(false);
    let search = |limits: SearchLimits| {
        AlphaBeta::new(Classical)
            .search_single(
                SearchRequest {
                    worker_index: 1,
                    ..SearchRequest::new(&position, limits, &stop)
                },
                |_| {},
            )
            .unwrap()
    };
    let tally = Arc::new(AtomicU64::new(0));
    let plain = search(shallow_limits(9));
    let tallied = search(shallow_limits(9).with_node_tally(Arc::clone(&tally)));

    assert!(plain.nodes > STOP_CHECK_INTERVAL * 4, "{}", plain.nodes);
    assert_eq!(tallied.nodes, plain.nodes);
    assert_eq!(tallied.best_move, plain.best_move);
    assert_eq!(tallied.score, plain.score);
    assert_eq!(tallied.principal_variation, plain.principal_variation);
    assert_eq!(
        tally.load(Ordering::Relaxed),
        plain.nodes / STOP_CHECK_INTERVAL * STOP_CHECK_INTERVAL
    );
}

/// Used for pinning FIX-20260914-660: with an evaluator whose scores are
/// search-scoped, a shared table is invalidated once by the coordinator,
/// and a worker starting its search neither clears it nor resets the
/// generation the coordinator assigned.
#[test]
fn search_scoped_shared_table_is_invalidated_once_per_search() {
    /// Evaluator declaring that no score survives its search.
    struct SearchScoped;
    impl Evaluator for SearchScoped {
        /// Used for returning a constant score.
        fn evaluate(&mut self, _: &Position) -> i32 {
            0
        }
    }

    impl SearchEvaluator for SearchScoped {
        /// Used for declaring search-scoped scores.
        fn evaluation_cache_policy(&self) -> EvaluationCachePolicy {
            EvaluationCachePolicy::Disabled
        }
    }
    let position = Position::start();
    let table = Arc::new(SharedTranspositionTable::new(1 << 12));
    let main = AlphaBeta::with_shared_tt(SearchScoped, Arc::clone(&table));
    let mut helper = AlphaBeta::with_shared_tt(SearchScoped, Arc::clone(&table));
    let stop = AtomicBool::new(false);

    let first = main.advance_shared_generation().unwrap();
    assert_ne!(first, 0);
    helper
        .search_single(
            SearchRequest {
                worker_index: 1,
                ..SearchRequest::new(&position, shallow_limits(4), &stop)
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(table.generation(), first);
    let published = table
        .probe(position.tt_key())
        .expect("helper publishes the unrestricted root bound");
    assert_eq!(published.generation, first);

    let second = main.advance_shared_generation().unwrap();
    assert_ne!(second, 0);
    assert!(table.probe(position.tt_key()).is_none());
    assert_eq!(table.generation(), second);
}

/// Used for verifying that an exhausted node budget still returns a legal
/// fallback move and reports the stop.
#[test]
fn node_budget_returns_a_legal_fallback() {
    let position = Position::start();
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 10);
    let result = searcher
        .search(&position, SearchLimits::depth(8).with_nodes(1))
        .unwrap();
    assert!(position.legal_moves().contains(&result.best_move.unwrap()));
    assert!(result.stopped);
    assert!(result.nodes <= 1);
}

/// A pre-set stop completes depth one before halting, returning a searched move.
#[test]
fn external_stop_is_observed_after_depth_one() {
    let position = Position::start();
    let stop = AtomicBool::new(true);
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 10);
    let result = searcher
        .search_with_stop(&position, shallow_limits(8), &stop)
        .unwrap();
    assert!(result.stopped);
    assert_eq!(result.depth, 1);
    assert!(result.nodes > 0);
    assert!(position.legal_moves().contains(&result.best_move.unwrap()));
}

/// A pre-set stop must still select a searched move and publish its completed depth.
#[test]
fn external_stop_completes_one_root_iteration() {
    let position = Position::start();
    let stop = AtomicBool::new(true);
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 10);
    let mut depths = Vec::new();
    let result = searcher
        .search_single(
            SearchRequest::new(&position, shallow_limits(8), &stop),
            |info| {
                depths.push(info.depth);
            },
        )
        .unwrap();
    assert_eq!(depths, [1]);
    assert_eq!(result.depth, 1);
    assert!(result.nodes > 0);
    assert!(result.stopped);
    assert!(position.legal_moves().contains(&result.best_move.unwrap()));
}

/// Used for verifying that observers receive strictly increasing
/// completed depths with consistent hashfull samples.
#[test]
fn observer_receives_monotonic_completed_depths() {
    let position = Position::start();
    let stop = AtomicBool::new(false);
    let mut depths = Vec::new();
    let mut hashfull_samples = Vec::new();
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 8);
    let result = searcher
        .search_single(
            SearchRequest::new(&position, shallow_limits(3), &stop),
            |info| {
                depths.push(info.depth);
                hashfull_samples.push(info.hashfull_per_mille);
            },
        )
        .unwrap();
    assert_eq!(depths, vec![1, 2, 3]);
    assert_eq!(result.depth, 3);
    assert!(hashfull_samples.iter().all(|sample| *sample <= 1_000));
    assert_eq!(result.hashfull_per_mille, hashfull_samples[2]);
    assert_eq!(
        result.hashfull_per_mille,
        searcher.table.hashfull_per_mille(searcher.generation)
    );
    assert!(result.hashfull_per_mille > 0);
}

/// Used for the middlegame fixture of the progress-report tests: Kiwipete has
/// 48 legal moves, and a depth-4 search of it crosses
/// [`STOP_CHECK_INTERVAL`] nodes dozens of times in well under a second even
/// in a debug build.
/// Used for the depth of the progress-report fixture searches.
const PROGRESS_FIXTURE_DEPTH: u8 = 7;

/// Used for the middlegame fixture of the progress-report tests: Kiwipete has
/// 48 legal moves, and a search of it to [`PROGRESS_FIXTURE_DEPTH`] crosses
/// [`STOP_CHECK_INTERVAL`] nodes several times in well under a second of debug
/// build.
const PROGRESS_FIXTURE_FEN: &str =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

/// Used for running the progress fixture search and keeping everything the
/// observer saw.
///
/// # Arguments
///
/// * `limits` - limits for the search, with or without a progress interval
///
/// # Returns
///
/// The final result and every [`SearchInfo`] delivered, in order.
fn collect_progress_fixture_infos(limits: SearchLimits) -> (SearchResult, Vec<SearchInfo>) {
    let position = Position::from_fen(PROGRESS_FIXTURE_FEN).unwrap();
    let stop = AtomicBool::new(false);
    let mut infos = Vec::new();
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_single(SearchRequest::new(&position, limits, &stop), |info| {
            infos.push(info.clone());
        })
        .unwrap();
    (result, infos)
}

/// Used for verifying that an opted-in search delivers well-formed progress
/// reports and that asking for them changes nothing the search computes.
///
/// A zero interval reports at every polling node, so the test needs no clock.
#[test]
fn progress_reports_are_well_formed_and_leave_the_search_unchanged() {
    let legal = Position::from_fen(PROGRESS_FIXTURE_FEN)
        .unwrap()
        .legal_moves();
    let (plain, plain_infos) =
        collect_progress_fixture_infos(SearchLimits::depth(PROGRESS_FIXTURE_DEPTH));
    let (with_progress, infos) = collect_progress_fixture_infos(
        SearchLimits::depth(PROGRESS_FIXTURE_DEPTH).with_progress_interval(Duration::ZERO),
    );
    assert!(plain.nodes > STOP_CHECK_INTERVAL * 8, "{}", plain.nodes);

    // Bit-identical search: tree size, move, score, depth and line.
    assert_eq!(with_progress.best_move, plain.best_move);
    assert_eq!(with_progress.score, plain.score);
    assert_eq!(with_progress.nodes, plain.nodes);
    assert_eq!(with_progress.depth, plain.depth);
    assert_eq!(with_progress.selective_depth, plain.selective_depth);
    assert_eq!(with_progress.principal_variation, plain.principal_variation);

    assert!(
        infos.iter().any(|info| info.current_move.is_some()),
        "no progress report was delivered"
    );
    let mut last_completed: Option<&SearchInfo> = None;
    let mut last_nodes = 0;
    for info in &infos {
        assert!(info.nodes >= last_nodes, "node counts went backwards");
        last_nodes = info.nodes;
        let Some(current) = info.current_move else {
            last_completed = Some(info);
            continue;
        };
        let completed = last_completed.expect("progress before depth one completed");
        assert!(info.depth >= 2);
        assert_eq!(info.depth, completed.depth + 1);
        assert!(current.number >= 1);
        assert!(usize::from(current.number) <= legal.len());
        assert!(legal.contains(&current.mv));
        // The verdict repeated is the last completed iteration's, verbatim.
        assert_eq!(info.score, completed.score);
        assert_eq!(info.principal_variation, completed.principal_variation);
    }

    // Completed iterations keep `current_move: None`, and their reports are
    // exactly the ones an opt-out search delivers.
    let completed: Vec<&SearchInfo> = infos
        .iter()
        .filter(|info| info.current_move.is_none())
        .collect();
    assert_eq!(completed.len(), plain_infos.len());
    for (with, without) in completed.iter().zip(&plain_infos) {
        assert_eq!(with.depth, without.depth);
        assert_eq!(with.score, without.score);
        assert_eq!(with.nodes, without.nodes);
        assert_eq!(with.principal_variation, without.principal_variation);
        assert!(without.current_move.is_none());
    }
}

/// Used for verifying that no progress report is produced unless the limits
/// opt in, and that a long interval keeps a fast search silent.
#[test]
fn progress_reports_require_the_opt_in_and_honour_the_interval() {
    let (_, plain_infos) =
        collect_progress_fixture_infos(SearchLimits::depth(PROGRESS_FIXTURE_DEPTH));
    assert!(!plain_infos.is_empty());
    assert!(plain_infos.iter().all(|info| info.current_move.is_none()));

    // The search is far shorter than an hour, so the rate rule admits nothing.
    let (_, quiet_infos) = collect_progress_fixture_infos(
        SearchLimits::depth(PROGRESS_FIXTURE_DEPTH)
            .with_progress_interval(Duration::from_secs(3_600)),
    );
    assert_eq!(quiet_infos.len(), plain_infos.len());
    assert!(quiet_infos.iter().all(|info| info.current_move.is_none()));
}

/// Used for verifying that the root-whitelist and `MultiPV` entry points
/// report progress too, that only a batch of one carries it, and that the
/// searches they run are the ones the same call without progress runs.
#[test]
fn progress_reports_cover_the_whitelist_and_multi_pv_entry_points() {
    let position = Position::from_fen(PROGRESS_FIXTURE_FEN).unwrap();
    let legal = position.legal_moves();
    let stop = AtomicBool::new(false);
    let with_progress =
        || SearchLimits::depth(PROGRESS_FIXTURE_DEPTH).with_progress_interval(Duration::ZERO);

    // Whitelist: every reported move is on the list, numbered within it.
    let whitelist: Vec<Move> = legal.iter().copied().take(12).collect();
    let mut infos = Vec::new();
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_single(
            SearchRequest {
                history: &[],
                root_moves: Some(&whitelist),
                ..SearchRequest::new(&position, with_progress(), &stop)
            },
            |info| infos.push(info.clone()),
        )
        .unwrap();
    let baseline = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_single(
            SearchRequest {
                root_moves: Some(&whitelist),
                ..SearchRequest::new(
                    &position,
                    SearchLimits::depth(PROGRESS_FIXTURE_DEPTH),
                    &AtomicBool::new(false),
                )
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(result.best_move, baseline.best_move);
    assert_eq!(result.score, baseline.score);
    assert_eq!(result.nodes, baseline.nodes);
    let reports: Vec<CurrentRootMove> = infos.iter().filter_map(|info| info.current_move).collect();
    assert!(!reports.is_empty());
    assert!(reports.iter().all(|report| {
        whitelist.contains(&report.mv) && usize::from(report.number) <= whitelist.len()
    }));

    // MultiPV: progress arrives as one-element batches; iteration batches keep
    // one line per rank and `current_move: None`.
    let mut batches: Vec<Vec<SearchInfo>> = Vec::new();
    let lines = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_request(
            SearchRequest {
                history: &[],
                multi_pv: 3,
                ..SearchRequest::new(&position, with_progress(), &stop)
            },
            |batch| batches.push(batch.to_vec()),
        )
        .unwrap();
    let plain_lines = AlphaBeta::with_tt_entries(Classical, 1 << 14)
        .search_request(
            SearchRequest {
                history: &[],
                multi_pv: 3,
                ..SearchRequest::new(
                    &position,
                    SearchLimits::depth(PROGRESS_FIXTURE_DEPTH),
                    &stop,
                )
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(lines.len(), plain_lines.len());
    for (line, plain) in lines.iter().zip(&plain_lines) {
        assert_eq!(line.best_move, plain.best_move);
        assert_eq!(line.score, plain.score);
        assert_eq!(line.nodes, plain.nodes);
        assert_eq!(line.principal_variation, plain.principal_variation);
    }
    let mut progress_batches = 0;
    for batch in &batches {
        if batch.iter().any(|info| info.current_move.is_some()) {
            progress_batches += 1;
            assert_eq!(batch.len(), 1);
            let current = batch[0].current_move.unwrap();
            assert!(current.number >= 1 && usize::from(current.number) <= legal.len());
            assert!(batch[0].depth >= 2);
        } else {
            assert_eq!(batch.len(), 3);
        }
    }
    assert!(progress_batches > 0, "no MultiPV progress report");
}

/// A GUI can request a single candidate even when the board offers choices.
/// Only a genuinely forced reply should use the shorter soft clock.
#[test]
fn restricting_the_root_does_not_make_a_move_forced() {
    let stop = AtomicBool::new(false);
    let forced = Position::from_fen("r7/8/8/8/8/8/1R6/K1k5 w - - 0 1").unwrap();
    for (position, choice, expected_depth) in [(Position::start(), "e2e4", 2), (forced, "b2a2", 1)]
    {
        let mv = position.parse_uci_move(choice).unwrap();
        assert_eq!(position.legal_moves().len() == 1, expected_depth == 1);
        for multi_pv in [1, 2] {
            // Start beyond the forced-reply cap but well inside the normal
            // soft and hard budgets. Depth one always gets a searched move.
            let budget = Duration::from_secs(60);
            let origin = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
            let limits = SearchLimits::depth(2)
                .with_clock(budget, budget)
                .with_origin(origin);
            let lines = AlphaBeta::with_tt_entries(Classical, 1 << 12)
                .search_request(
                    SearchRequest {
                        root_moves: Some(&[mv]),
                        multi_pv,
                        ..SearchRequest::new(&position, limits, &stop)
                    },
                    |_| {},
                )
                .unwrap();
            assert_eq!(lines.len(), 1);
            assert_eq!(lines[0].best_move, Some(mv));
            assert_eq!(
                lines[0].depth, expected_depth,
                "{choice}, MultiPV {multi_pv}"
            );
            assert_eq!(lines[0].stopped, expected_depth == 1);
        }
    }
}

/// Used for verifying that activating a live clock mid-search stops the
/// same search after its current completed iteration.
#[test]
fn live_clock_stops_the_same_search_after_a_completed_iteration() {
    let position = Position::start();
    let stop = AtomicBool::new(false);
    let clock = Arc::new(crate::SearchClock::new());
    let observer_clock = Arc::clone(&clock);
    let limits = SearchLimits::depth(8).with_live_clock(clock);
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 12)
        .search_single(SearchRequest::new(&position, limits, &stop), move |info| {
            if info.depth == 1 {
                assert!(observer_clock.activate(None, Duration::ZERO));
            }
        })
        .unwrap();

    assert_eq!(result.depth, 1);
    assert!(result.stopped);
    assert!(result.nodes > 0);
}

/// Used for verifying that helper skip schedules cover complementary
/// depths across worker indices.
#[test]
fn helper_iteration_schedules_cover_complementary_depths() {
    assert!(helper_skips_iteration(1, 1));
    assert!(!helper_skips_iteration(1, 2));
    assert!(!helper_skips_iteration(2, 1));
    assert!(helper_skips_iteration(2, 2));
    assert!(!helper_skips_iteration(3, 1));
    assert!(helper_skips_iteration(3, 2));
    assert!(helper_skips_iteration(3, 3));
    assert!(!helper_skips_iteration(3, 4));

    // Every helper index below the table length must get its own schedule:
    // duplicates search identical depths and add no Lazy-SMP diversity.
    let mut seen = std::collections::HashSet::new();
    for worker in 1..=HELPER_SKIP_SIZE.len() {
        let index = worker - 1;
        assert!(
            seen.insert((HELPER_SKIP_SIZE[index], HELPER_SKIP_PHASE[index])),
            "helper {worker} repeats an earlier schedule"
        );
        assert!(
            HELPER_SKIP_SIZE[index] > 0,
            "helper {worker} has a zero band"
        );
    }
    assert_eq!(HELPER_SKIP_SIZE.len(), HELPER_SKIP_PHASE.len());
}

/// Used for verifying that a helper search completes on its skip schedule
/// with a legal move and non-empty PV.
#[test]
fn helper_search_returns_a_legal_completed_result() {
    let position = Position::start();
    let stop = AtomicBool::new(false);
    let result = AlphaBeta::with_tt_entries(Classical, 1 << 12)
        .search_single(
            SearchRequest {
                worker_index: 1,
                ..SearchRequest::new(&position, shallow_limits(4), &stop)
            },
            |_| {},
        )
        .unwrap();
    assert!(position.legal_moves().contains(&result.best_move.unwrap()));
    assert_eq!(result.depth % 2, 0);
    assert!(!result.principal_variation.is_empty());
}

/// Used for verifying that inconsistent limits are rejected with
/// [`SearchError::InvalidLimits`].
#[test]
fn invalid_limits_return_an_error() {
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 10);
    assert_eq!(
        searcher.search(&Position::start(), SearchLimits::depth(0)),
        Err(SearchError::InvalidLimits)
    );
}

/// Fixtures for `STR-20260818-427`, the acceptance of a root improvement
/// proven inside an iteration the budget aborted.
///
/// The mechanism changes no search decision, so every fixture here is an
/// equivalence assertion: the control must reproduce the release exactly, and
/// even the enabled flavour must visit exactly the same nodes, because the
/// only thing it changes is which of the already-searched root moves is
/// reported.
mod partial_root_tests {
    use super::*;

    /// Used for supplying positions with enough root branching that an aborted
    /// iteration can change its mind, spanning opening, tactical middlegame and
    /// endgame.
    const FENS: [&str; 4] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1r3k1/1bqnbp1N/ppn1p1p1/4P1B1/8/2N5/PPB1QPPP/R3R1K1 w - - 3 9",
        "2kr1b1r/pp1qpp2/1np4p/3n1Pp1/3PN2B/2N2Q2/1PP3PP/2KRR3 w - g6 0 12",
    ];

    /// Used for supplying node budgets small enough that nearly every search is
    /// cut mid-iteration, which is the only state this mechanism can act in.
    ///
    /// They are deliberately far below the 25,000-node screening budget: these
    /// fixtures are a wiring guard, the strength lane is the identity proof,
    /// and every node here is paid again on every debug test run.
    const BUDGETS: [u64; 3] = [700, 2_500, 6_000];

    /// Used for supplying the two smallest budgets, for the fixtures that
    /// search four ways per case rather than two.
    const SMALL_BUDGETS: [u64; 2] = [700, 2_500];

    /// Used for building the fixed-node budget the fixtures search under.
    ///
    /// # Arguments
    ///
    /// * `nodes` - node budget for the search
    ///
    /// # Returns
    ///
    /// Limits with an effectively unbounded depth and the given node budget.
    fn budget(nodes: u64) -> SearchLimits {
        SearchLimits::depth(64).with_nodes(nodes)
    }

    /// Runs the same tree while publishing only fully completed iterations.
    fn last_complete_searcher() -> AlphaBeta<Classical> {
        let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 14);
        searcher.params.ignore_partial_root = true;
        searcher
    }

    /// Verifies that partial-root reporting leaves the single-PV tree intact.
    #[test]
    fn reporting_complete_iterations_visits_the_same_single_pv_tree() {
        for fen in FENS {
            let position = Position::from_fen(fen).unwrap();
            for nodes in BUDGETS {
                let released = AlphaBeta::with_tt_entries(Classical, 1 << 14)
                    .search(&position, budget(nodes))
                    .unwrap();
                let control = last_complete_searcher()
                    .search(&position, budget(nodes))
                    .unwrap();
                // The safety property, and the reason this mechanism owes no
                // throughput term: the records are written at the root and read
                // only after `negamax` has returned, so the TREE is identical
                // whichever way the flag is set. Only the reported move moves.
                assert_eq!(control.nodes, released.nodes, "{fen} @ {nodes}");
            }
        }
    }

    /// Used for proving that the disabled flavour also reproduces the released
    /// ranked `MultiPV` search.
    #[test]
    fn control_reproduces_released_multi_pv_search() {
        let stop = AtomicBool::new(false);
        for fen in FENS {
            let position = Position::from_fen(fen).unwrap();
            for nodes in SMALL_BUDGETS {
                let released = AlphaBeta::with_tt_entries(Classical, 1 << 14)
                    .search_request(
                        SearchRequest {
                            multi_pv: 3,
                            ..SearchRequest::new(&position, budget(nodes), &stop)
                        },
                        |_| {},
                    )
                    .unwrap();
                let control = last_complete_searcher()
                    .search_request(
                        SearchRequest {
                            multi_pv: 3,
                            ..SearchRequest::new(&position, budget(nodes), &stop)
                        },
                        |_| {},
                    )
                    .unwrap();
                assert_eq!(control.len(), released.len(), "{fen} @ {nodes}");
                for (control, released) in control.iter().zip(&released) {
                    assert_eq!(control.best_move, released.best_move, "{fen} @ {nodes}");
                    assert_eq!(control.score, released.score, "{fen} @ {nodes}");
                    assert_eq!(control.nodes, released.nodes, "{fen} @ {nodes}");
                    assert_eq!(control.depth, released.depth, "{fen} @ {nodes}");
                    assert_eq!(
                        control.principal_variation, released.principal_variation,
                        "{fen} @ {nodes}"
                    );
                }
            }
        }
    }

    /// Verifies that partial-root reporting leaves the first `MultiPV` line's node count intact.
    ///
    /// The record is written at the root alpha raise and read only after the
    /// root search has already returned `None`, so one search must visit
    /// exactly the released node count whether the flavour is on or off. Only
    /// which root move is reported may differ.
    #[test]
    fn reporting_complete_iterations_visits_the_same_multi_pv_tree() {
        let stop = AtomicBool::new(false);
        for fen in FENS {
            let position = Position::from_fen(fen).unwrap();
            for nodes in SMALL_BUDGETS {
                let released = AlphaBeta::with_tt_entries(Classical, 1 << 14)
                    .search_request(
                        SearchRequest {
                            multi_pv: 3,
                            ..SearchRequest::new(&position, budget(nodes), &stop)
                        },
                        |_| {},
                    )
                    .unwrap();
                let control = last_complete_searcher()
                    .search_request(
                        SearchRequest {
                            multi_pv: 3,
                            ..SearchRequest::new(&position, budget(nodes), &stop)
                        },
                        |_| {},
                    )
                    .unwrap();
                assert_eq!(control[0].nodes, released[0].nodes, "{fen} @ {nodes}");
            }
        }
    }

    /// Used for proving that the reported principal variation always begins
    /// with the reported move, including when a partial root was accepted.
    #[test]
    fn enabled_flavour_reports_a_consistent_principal_variation() {
        for fen in FENS {
            let position = Position::from_fen(fen).unwrap();
            for nodes in SMALL_BUDGETS {
                let result = AlphaBeta::with_tt_entries(Classical, 1 << 14)
                    .search(&position, budget(nodes))
                    .unwrap();
                assert_eq!(
                    result.principal_variation.first().copied(),
                    result.best_move,
                    "{fen} @ {nodes}"
                );
            }
        }
    }

    /// Used for proving the acceptance rule rejects every claim it must.
    #[test]
    fn acceptance_rule_rejects_unproven_claims() {
        let position = Position::start();
        let moves = position.legal_moves();
        let proven = moves[0];
        let previous = moves[1];
        // No recorded improvement at all.
        assert_eq!(accepted_partial_root(None, Some(10), 4, previous), None);
        // No completed iteration to improve on.
        assert_eq!(
            accepted_partial_root(Some((proven, 50)), Some(10), 0, previous),
            None
        );
        // The same move re-confirmed changes nothing that is played.
        assert_eq!(
            accepted_partial_root(Some((previous, 50)), Some(10), 4, previous),
            None
        );
        // The budget expired before the previous best move's own root search
        // finished, so there is nothing to compare against.
        assert_eq!(
            accepted_partial_root(Some((proven, 500)), None, 4, previous),
            None
        );
        // Equalling the baseline is not overtaking it.
        assert_eq!(
            accepted_partial_root(Some((proven, 10)), Some(10), 4, previous),
            None
        );
        // Mate and mated claims from a partial move list are rolled back.
        assert_eq!(
            accepted_partial_root(Some((proven, MATE_THRESHOLD)), Some(10), 4, previous),
            None
        );
        assert_eq!(
            accepted_partial_root(
                Some((proven, -MATE_THRESHOLD)),
                Some(-INFINITY + 1),
                4,
                previous
            ),
            None
        );
        // A different move that beat the previous best at this same depth is
        // accepted even when it scores below the shallower iteration's verdict.
        assert_eq!(
            accepted_partial_root(Some((proven, 11)), Some(10), 4, previous),
            Some((proven, 11))
        );
    }

    /// An incomplete root iteration cannot replace a completed verdict with a
    /// tablebase-range score, even when the new move improves at the same depth.
    #[test]
    fn acceptance_rule_rejects_tablebase_verdicts_at_both_thresholds() {
        let position = Position::start();
        let moves = position.legal_moves();
        let proven = moves[0];
        let previous = moves[1];
        for sign in [1, -1] {
            let ordinary_score = sign * (TB_WIN_THRESHOLD - 1);
            assert_eq!(
                accepted_partial_root(
                    Some((proven, ordinary_score)),
                    Some(ordinary_score - 1),
                    4,
                    previous
                ),
                Some((proven, ordinary_score))
            );
            for magnitude in [TB_WIN_THRESHOLD, TB_WIN_THRESHOLD + 1] {
                let score = sign * magnitude;
                assert_eq!(
                    accepted_partial_root(Some((proven, score)), Some(score - 1), 4, previous),
                    None,
                    "score={score}"
                );
            }
        }
    }

    /// Used for proving the enabled flavour actually reaches its own branch.
    ///
    /// A mechanism that never fires would pass every equivalence fixture above
    /// and then measure null for the wrong reason, so one fixture asserts a
    /// visible difference. Acceptance is rare — traced at `1.16%` of aborted
    /// iterations — so the budgets are the ones a sweep of Kiwipete found it
    /// on rather than a general scan, and the assertion is that at least one
    /// of them still changes the verdict. Any change to the tree may move
    /// which of them fires; a change that leaves *none* of them firing is the
    /// signal this fixture exists to raise.
    #[test]
    fn enabled_flavour_changes_at_least_one_verdict() {
        let position = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let mut differences = 0_usize;
        for nodes in [2_500_u64, 4_500, 6_500, 7_000, 7_500] {
            let released = AlphaBeta::with_tt_entries(Classical, 1 << 14)
                .search(&position, budget(nodes))
                .unwrap();
            // Post-promotion the RELEASED engine accepts partial roots, so it
            // is the disabled control that must diverge. If this never differs,
            // the flag has stopped doing anything and the promotion is inert.
            let control = last_complete_searcher()
                .search(&position, budget(nodes))
                .unwrap();
            assert_eq!(control.nodes, released.nodes, "@ {nodes}");
            if control.best_move != released.best_move {
                differences += 1;
            }
        }
        assert!(
            differences > 0,
            "the released engine never accepted a partial root"
        );
    }
}

/// Used for pinning the hard-clock schedule (`JAN-UCI-NNUE-FIRSTGO`): the
/// first read only anchors the timing, a batch slower than the target halves
/// the next one down to a single node, a batch taking at most half the target
/// doubles it up to [`STOP_CHECK_INTERVAL`], one in between holds it, and a
/// search without a hard clock never reads.
#[test]
fn the_clock_poll_sizes_each_batch_from_the_one_before() {
    use crate::alpha_beta::clock_poll::{
        ClockPoll, CLOCK_POLL_FIRST_INTERVAL, CLOCK_POLL_TARGET_MICROS,
    };

    assert!(!ClockPoll::new(false).due(u64::MAX - 1));
    let target = Duration::from_micros(CLOCK_POLL_TARGET_MICROS);
    let mut poll = ClockPoll::new(true);
    assert!(poll.due(0));
    let mut nodes = 600;
    let mut now = Duration::from_secs(5);
    poll.record(nodes, now);
    assert_eq!(poll.interval(), CLOCK_POLL_FIRST_INTERVAL);
    // Reads the next scheduled node after a batch of the given length and
    // returns the batch the schedule chose after it.
    let mut read_after = |poll: &mut ClockPoll, batch: Duration| {
        assert!(!poll.due(nodes + poll.interval() - 1));
        nodes += poll.interval();
        assert!(poll.due(nodes));
        now += batch;
        poll.record(nodes, now);
        poll.interval()
    };
    let slow = target + Duration::from_micros(1);
    let halving: Vec<u64> = (0..7).map(|_| read_after(&mut poll, slow)).collect();
    assert_eq!(halving, [32, 16, 8, 4, 2, 1, 1]);
    assert_eq!(read_after(&mut poll, target), 1);
    assert_eq!(read_after(&mut poll, target * 3 / 4), 1);
    let doubling: Vec<u64> = (0..11).map(|_| read_after(&mut poll, target / 2)).collect();
    assert_eq!(
        doubling,
        [
            2,
            4,
            8,
            16,
            32,
            64,
            128,
            256,
            512,
            1_024,
            STOP_CHECK_INTERVAL
        ]
    );
    assert_eq!(read_after(&mut poll, Duration::ZERO), STOP_CHECK_INTERVAL);
}

/// Used for verifying that [`SearchContext::enter_node`] reads the hard clock
/// on the schedule's nodes (`JAN-UCI-NNUE-FIRSTGO`).
///
/// An expired deadline is noticed on the first node past the every-node
/// window, where a fixed interval waited for the next multiple of
/// [`STOP_CHECK_INTERVAL`]; a slow batch brings the following read closer;
/// and a search without a hard clock has no read scheduled at all.
#[test]
fn enter_node_reads_the_hard_clock_when_the_schedule_says() {
    use crate::alpha_beta::clock_poll::CLOCK_POLL_FIRST_INTERVAL;

    let stop = AtomicBool::new(false);
    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let expired = SearchLimits::depth(8).with_time(Duration::ZERO);
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        expired,
        &stop,
        &mut ordering_history,
    );
    context.nodes = 10_000;
    assert!(!context.enter_node(1));
    assert!(context.stopped);

    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let distant = SearchLimits::depth(8).with_time(Duration::from_secs(3_600));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let mut context = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        distant,
        &stop,
        &mut ordering_history,
    );
    context.nodes = STOP_CHECK_EVERY_NODE_UNTIL;
    assert!(context.enter_node(1));
    let anchored = STOP_CHECK_EVERY_NODE_UNTIL + 1;
    assert!(!context
        .clock_poll
        .due(anchored + CLOCK_POLL_FIRST_INTERVAL - 1));
    assert!(context.clock_poll.due(anchored + CLOCK_POLL_FIRST_INTERVAL));
    // Three milliseconds pass inside the batch, three times the target.
    std::thread::sleep(Duration::from_millis(3));
    for _ in 0..CLOCK_POLL_FIRST_INTERVAL {
        assert!(context.enter_node(1));
    }
    let halved = CLOCK_POLL_FIRST_INTERVAL / 2;
    assert_eq!(context.clock_poll.interval(), halved);
    let read = anchored + CLOCK_POLL_FIRST_INTERVAL;
    assert!(!context.clock_poll.due(read + halved - 1));
    assert!(context.clock_poll.due(read + halved));

    let mut evaluator = NeutralEvaluator;
    let mut table = TableStorage::Local(TranspositionTable::new(1 << 10));
    let mut ordering_history = OrderingHistory::try_new().unwrap();
    let unclocked = SearchContext::for_test(
        &mut evaluator,
        &mut table,
        shallow_limits(8),
        &stop,
        &mut ordering_history,
    );
    assert!(!unclocked.clock_poll.due(u64::MAX - 1));
}

/// Keeps the finished first rank even when the first batch is interrupted.
#[test]
fn multipv_keeps_completed_first_rank_when_a_lower_rank_is_cut() {
    let position = Position::start();
    let limits = shallow_limits(8).with_nodes(40);
    let mut single = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    let single = single.search(&position, limits.clone()).unwrap();
    let mut ranked = AlphaBeta::with_tt_entries(Classical, 1 << 14);
    let results = ranked
        .search_request(
            SearchRequest {
                multi_pv: 2,
                ..SearchRequest::new(&position, limits, &AtomicBool::new(false))
            },
            |_| panic!("the ranked batch did not finish"),
        )
        .unwrap();

    assert_eq!(results.len(), 2);
    assert_eq!(results[0].best_move, single.best_move);
    assert_eq!(results[0].score, single.score);
    assert_eq!(results[0].depth, 1);
    assert_eq!(results[0].principal_variation, single.principal_variation);
    assert_eq!(results[1].depth, 0);
    assert_ne!(results[1].best_move, results[0].best_move);
    assert!(results.iter().all(|line| line.nodes == 40 && line.stopped));
}

/// Keeps earlier ranks in order and at their original depths after a new
/// first rank finishes, whether it repeats or replaces the old best move.
#[test]
fn multipv_merges_finished_ranks_with_distinct_previous_lines() {
    let position = Position::start();
    let stop = AtomicBool::new(false);
    for (cap, finished_depth, best_move) in [(325, 2, "b1c3"), (3_000, 5, "d2d4")] {
        let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 14);
        let mut batches = Vec::new();
        let results = searcher
            .search_request(
                SearchRequest {
                    multi_pv: 3,
                    ..SearchRequest::new(&position, shallow_limits(8).with_nodes(cap), &stop)
                },
                |infos| batches.push(infos.to_vec()),
            )
            .unwrap();

        assert_eq!(batches.len(), usize::from(finished_depth - 1));
        assert!(batches.iter().all(|batch| batch.len() == 3));
        let previous = batches.last().unwrap();
        let best_move = position.parse_uci_move(best_move).unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].best_move, Some(best_move), "{cap} nodes");
        assert_eq!(results[0].depth, finished_depth, "{cap} nodes");
        assert_eq!(results[0].principal_variation.first(), Some(&best_move));

        let mut retained = previous
            .iter()
            .filter(|old| old.principal_variation.first() != Some(&best_move));
        for line in &results[1..] {
            let old = retained.next().unwrap();
            assert_eq!(line.best_move, old.principal_variation.first().copied());
            assert_eq!(line.score, old.score);
            assert_eq!(line.depth, old.depth);
            assert_eq!(line.principal_variation, old.principal_variation);
        }
        assert!(results.iter().all(|line| line.nodes == cap && line.stopped));
    }
}

/// The stop waiver covers a complete ranked batch, but never exceeds a node cap.
#[test]
fn immediate_stop_keeps_multipv_transactional_and_node_limits_exact() {
    let position = Position::start();
    let stop = AtomicBool::new(true);
    for cap in [0, 1] {
        let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 10);
        let mut batches = Vec::new();
        let results = searcher
            .search_request(
                SearchRequest {
                    multi_pv: 3,
                    ..SearchRequest::new(&position, shallow_limits(8).with_nodes(cap), &stop)
                },
                |infos| batches.push(infos.iter().map(|info| info.depth).collect::<Vec<_>>()),
            )
            .unwrap();
        assert_eq!(results.len(), 3);
        if cap == 0 {
            assert_eq!(batches, [vec![1, 1, 1]]);
            assert!(results
                .iter()
                .all(|result| result.depth == 1 && result.nodes > 0));
        } else {
            assert!(batches.is_empty());
            assert!(results
                .iter()
                .all(|result| result.depth == 0 && result.nodes == cap));
        }
        assert!(results.iter().all(|result| result.stopped));
    }
}

/// A rook can uncover an attacker by leaving its square. A back-rank
/// capture may cost the mover more than the piece that was moved there.
#[test]
fn quiet_pruning_observes_xrays_promotions_and_strict_thresholds() {
    for (fen, text, score) in [
        // Black takes the rook with a pawn and White can recapture.
        ("6k1/8/8/2p5/8/4P3/8/3R2K1 w - - 0 1", "d1d4", -400),
        ("3r2k1/8/8/8/3R4/8/8/6K1 w - - 0 1", "d4d3", -500),
        ("4k3/8/8/8/8/1N6/1p6/4K3 w - - 0 1", "b3c1", -1_100),
    ] {
        let position = Position::from_fen(fen).unwrap();
        let mv = position.parse_uci_move(text).unwrap();
        assert_eq!(mailbox_quiet_exchange_eval::<false>(&position, mv), score);
        let threats = QuietThreats::new(&position, None);
        assert!(threats.below(&position, mv, score + 1));
        assert!(!threats.below(&position, mv, score));
        assert!(!threats.below(&position, mv, score - 1));
    }
}
