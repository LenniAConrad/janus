//! Full-width integer NNUE parity without external weights.

use super::*;

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn synthetic_network() -> Arc<UpstreamNnue> {
    let mut transformer = synthetic_half_ka_transformer(0xA012_2026_1118_0001);
    let mut seed = 0xA012_2026_1118_0002;
    for weight in &mut transformer.psqt_weights {
        *weight = i32::from(*weight as i16);
    }
    transformer.threat_weights = (0..THREAT_DIMENSIONS * TRANSFORMED_DIMENSIONS)
        .map(|_| next_random(&mut seed) as u8)
        .collect();
    transformer.threat_psqt_weights = (0..THREAT_DIMENSIONS * LAYER_STACKS)
        .map(|_| i32::from(next_random(&mut seed) as i16))
        .collect();
    let stacks = (0..LAYER_STACKS)
        .map(|_| {
            let mut bytes = Vec::new();
            for (stride, outputs) in [
                (TRANSFORMED_DIMENSIONS, FC0_OUTPUT_DIMENSIONS),
                (FC1_PADDED_INPUT_DIMENSIONS, L3),
                (L3, 1),
            ] {
                for _ in 0..outputs {
                    let bias = (next_random(&mut seed) % 257) as i32 - 128;
                    bytes.extend_from_slice(&bias.to_le_bytes());
                }
                bytes.extend((0..stride * outputs).map(|_| next_random(&mut seed) as u8));
            }
            Architecture::read(&mut Cursor::new(&bytes)).unwrap()
        })
        .collect();
    Arc::new(UpstreamNnue {
        description: "AUD-12 seeded CURRENT/BIG test model".into(),
        network_hash: current_big_network_hash(),
        transformer,
        stacks,
        threat_tables: ThreatTables::current().unwrap(),
    })
}

// Sum fresh rows in i32, then reduce each family independently to its signed
// 16-bit residue. This avoids the delta, refresh and SIMD accumulation kernels.
fn check_node(
    network: &UpstreamNnue,
    state: &mut UpstreamNnueSearchState,
    position: &Position,
    ply: usize,
) -> bool {
    let incremental = network.evaluate_incremental(state, position, ply);
    let board = stockfish_board(position);
    let material_bucket = bucket(position.occupancy().count_ones() as usize);
    let side = position.side_to_move().index();
    let mut features = SparseTransformedFeatures::new();
    let mut psqt = [0_i64; 2];
    let mut overflowed = false;
    let transformer = &network.transformer;
    let slot_index = state.active[ply];
    for (offset, perspective) in [side, side ^ 1].into_iter().enumerate() {
        let mut half_ka = [0_i32; TRANSFORMED_DIMENSIONS];
        let mut threats = [0_i32; TRANSFORMED_DIMENSIONS];
        for (sum, &bias) in half_ka.iter_mut().zip(&transformer.biases) {
            *sum = i32::from(bias);
        }
        for &row in active_half_ka(&board, perspective).as_slice() {
            let base = row * TRANSFORMED_DIMENSIONS;
            for (sum, &weight) in half_ka.iter_mut().zip(&transformer.psq_weights[base..]) {
                *sum += i32::from(weight);
            }
            psqt[offset] +=
                i64::from(transformer.psqt_weights[row * LAYER_STACKS + material_bucket]);
        }
        for &row in active_threats(&board, perspective, &network.threat_tables).as_slice() {
            let base = row * TRANSFORMED_DIMENSIONS;
            for (sum, &weight) in threats.iter_mut().zip(&transformer.threat_weights[base..]) {
                *sum += i32::from(weight as i8);
            }
            psqt[offset] +=
                i64::from(transformer.threat_psqt_weights[row * LAYER_STACKS + material_bucket]);
        }
        overflowed |= half_ka.iter().any(|&sum| i16::try_from(sum).is_err());
        let half_ka = half_ka.map(|sum| sum as i16);
        let threats = threats.map(|sum| sum as i16);
        assert_eq!(
            state.slots[slot_index].accumulation[perspective], half_ka,
            "HalfKA lane mismatch at ply {ply}, perspective {perspective}"
        );
        assert_eq!(
            state.threat_slots[slot_index].accumulation[perspective], threats,
            "FullThreats lane mismatch at ply {ply}, perspective {perspective}"
        );
        write_combined_perspective_features(
            &mut features,
            offset * HALF_TRANSFORMED_DIMENSIONS,
            &half_ka,
            &threats,
        );
    }
    let expected = UpstreamPrediction::from_raw(
        (psqt[0] - psqt[1]) / 2,
        network.stacks[material_bucket].propagate(&features),
    );
    assert_eq!(incremental, expected, "incremental prediction at ply {ply}");
    assert_eq!(
        network.predict(position),
        expected,
        "full rebuild at ply {ply}"
    );
    overflowed
}

#[test]
fn synthetic_full_network_matches_incremental_search_walks() {
    const PLIES: usize = 32;
    const EN_PASSANT_ROOT: &str = "4k3/ppp5/8/3pP3/8/8/PPP5/R3K2R w KQ d6 0 1";
    let network = synthetic_network();
    let cases = [
        (janus_core::START_FEN, None),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", Some("e1g1")),
        ("4k3/8/8/8/8/8/8/6KR w H - 0 1", Some("g1h1")),
        (EN_PASSANT_ROOT, Some("e5d6")),
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", Some("a7b8n")),
        ("4k3/8/8/8/8/8/3P4/4K3 w - - 0 1", Some("e1d1")),
    ];
    let mut seed = 0xA012_2026_1118_0003;
    let mut nodes = 0;
    let mut nulls = 0;
    let mut unwinds = 0;
    let mut overflowed = false;
    for (fen, first_move) in cases {
        let mut position = Position::from_fen(fen).unwrap();
        // Small positions exercise the cold route in normal search. Install
        // slots directly here to exercise both routes on the same board.
        let mut state = UpstreamNnueSearchState::new(&network, &position, PLIES + 2);
        let mut played = Vec::new();
        for ply in 0..=PLIES {
            overflowed |= check_node(&network, &mut state, &position, ply);
            nodes += 1;
            if ply % 7 == 0 && !position.in_check(position.side_to_move()) {
                let undo = position.make_null().unwrap();
                state.null_move_played(ply + 1);
                assert_eq!(state.active[ply + 1], state.active[ply]);
                overflowed |= check_node(&network, &mut state, &position, ply + 1);
                position.unmake_null(undo);
                nulls += 1;
            }
            if ply == PLIES {
                break;
            }
            let legal = position.legal_moves();
            if legal.is_empty() {
                break;
            }
            let mv = match first_move.filter(|_| ply == 0) {
                Some(uci) => position.parse_uci_move(uci).unwrap(),
                None => legal[(next_random(&mut seed) as usize) % legal.len()],
            };
            let undo = position.make_move(mv).unwrap();
            state.move_played(mv, undo, ply + 1);
            played.push((mv, undo));
        }
        for (ply, (mv, undo)) in played.into_iter().enumerate().rev() {
            position.unmake_move(mv, undo);
            overflowed |= check_node(&network, &mut state, &position, ply);
            unwinds += 1;
        }
    }
    assert!(
        overflowed,
        "the model must produce an out-of-range HalfKA sum"
    );
    assert!(
        nodes >= 150 && nulls >= 12,
        "{nodes} nodes and {nulls} null moves"
    );

    let mut position = Position::from_fen(EN_PASSANT_ROOT).unwrap();
    let mut evaluator = UpstreamNnueEvaluator::new(network);
    assert_eq!(position.occupancy().count_ones(), MIN_INCREMENTAL_PIECES);
    evaluator.begin_search(&position, 2).unwrap();
    assert!(evaluator.uses_incremental_search_state());
    let capture = position.parse_uci_move("e5d6").unwrap();
    let undo = position.make_move(capture).unwrap();
    evaluator.move_played(&position, capture, undo, 1);
    let incremental = evaluator.evaluate_at(&position, 1);
    evaluator.begin_search(&position, 2).unwrap();
    assert!(!evaluator.uses_incremental_search_state());
    assert_eq!(evaluator.evaluate_at(&position, 0), incremental);
    println!("synthetic NNUE parity: {nodes} nodes, {nulls} null moves, {unwinds} unwinds");
}

// A royal move's anchor change should do no HalfKA refresh work until
// the slot supplies an evaluation, including through a null alias.
#[test]
fn half_ka_defers_royal_move_refreshes_until_evaluation() {
    let network = synthetic_network();
    let mut position = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let mut state = UpstreamNnueSearchState::new(&network, &position, 3);
    for (text, expected_refreshes) in [("e1g1", 2), ("e1f1", 1)] {
        let refreshes = state.counters.half_ka_cached_refreshes;
        let mv = position.parse_uci_move(text).unwrap();
        let undo = position.make_move(mv).unwrap();
        state.move_played(mv, undo, 1);
        assert_eq!(
            state.counters.half_ka_cached_refreshes, refreshes,
            "opening {text} refreshed HalfKA before evaluation"
        );

        let null = position.make_null().unwrap();
        state.null_move_played(2);
        assert_eq!(state.active[1], state.active[2]);
        check_node(&network, &mut state, &position, 2);
        position.unmake_null(null);
        check_node(&network, &mut state, &position, 1);
        assert_eq!(
            state.counters.half_ka_cached_refreshes,
            refreshes + expected_refreshes
        );
        position.unmake_move(mv, undo);
        check_node(&network, &mut state, &position, 0);
    }
}

#[test]
fn half_ka_replays_and_keeps_pending_ancestors_across_null_plies() {
    let network = synthetic_network();
    let mut position = Position::from_fen(janus_core::START_FEN).unwrap();
    let mut state = UpstreamNnueSearchState::new(&network, &position, 4);

    let first = position.parse_uci_move("e2e4").unwrap();
    let first_undo = position.make_move(first).unwrap();
    state.move_played(first, first_undo, 1);
    let null = position.make_null().unwrap();
    state.null_move_played(2);
    assert_eq!(state.slots[1].accurate, [false; 2]);

    for reply in ["g1f3", "b1c3"] {
        let mv = position.parse_uci_move(reply).unwrap();
        let undo = position.make_move(mv).unwrap();
        state.move_played(mv, undo, 3);
        assert_eq!(state.slots[3].accurate, [false; 2]);
        check_node(&network, &mut state, &position, 3);
        assert_eq!(state.slots[1].accurate, [true; 2]);
        assert_eq!(state.slots[2].accurate, [false; 2]);
        position.unmake_move(mv, undo);
    }

    position.unmake_null(null);
    check_node(&network, &mut state, &position, 1);
    position.unmake_move(first, first_undo);
    check_node(&network, &mut state, &position, 0);
    assert_eq!(state.counters.half_ka_cached_refreshes, 2);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "incremental NNUE slot disagrees with the board at ply 0")]
fn sampled_debug_rebuild_detects_a_misaligned_slot() {
    let network = synthetic_network();
    let mut state = UpstreamNnueSearchState::new(&network, &Position::default(), 1);
    let position =
        Position::from_fen("rnbqkbnr/ppppp1pp/5p2/8/P7/8/RPPPPPPP/1NBQKBNR b Kkq - 1 2").unwrap();
    assert!(
        position.key().trailing_zeros() >= 8,
        "the position must hit the debug sample"
    );
    network.evaluate_incremental(&mut state, &position, 0);
}
