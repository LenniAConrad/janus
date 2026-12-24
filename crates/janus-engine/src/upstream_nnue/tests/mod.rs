//! Unit and oracle-parity tests for scalar CURRENT/BIG loading
//! and inference.
//!
//! Model-backed cases are `#[ignore]`d because they load the large
//! repository Stockfish network; run them explicitly in release mode.

use super::accumulation::{add_i8_features, apply_feature_delta};
use super::contacts::{
    active_threat_instances, append_threats_from, contact_targets, project_threat_instances,
    stockfish_occupancy_of, visit_threat_contacts_from, Placement, ThreatInstance,
    DIRECTION_TOWARD_HIGHER, KNIGHT_ATTACKS, MAX_ACTIVE_THREATS, PAWN_ATTACKS, RAY_MASKS,
};
use super::half_ka::{
    king_bucket, write_half_ka_accumulator_delta, write_half_ka_psqt_delta, HalfKaRefreshCache,
    HalfKaSlot, HALF_KA_REFRESH_CACHE_ENTRIES,
};
use super::network::{write_combined_perspective_features, write_perspective_features};
use super::reader::LebReader;
use super::threat_delta::StepDelta;
use super::threat_tables::threat_row_support;
use super::threats::ThreatSlot;
use super::*;
#[cfg(janus_research_tools)]
use std::time::Instant;

/// Pin the external encoding independently of the feature and move helpers.
#[test]
fn stockfish_board_packs_piece_codes_in_a1_order() {
    let position = Position::start();
    let board = stockfish_board(&position);
    assert_eq!(std::mem::size_of::<StockfishBoard>(), 64);
    assert_eq!(&board.codes[..8], &[4, 2, 3, 5, 6, 3, 2, 4]);
    assert_eq!(&board.codes[8..16], &[1; 8]);
    assert_eq!(&board.codes[16..48], &[0; 32]);
    assert_eq!(&board.codes[48..56], &[9; 8]);
    assert_eq!(&board.codes[56..], &[12, 10, 11, 13, 14, 11, 10, 12]);
    for (square, code) in board.pieces().enumerate() {
        assert_eq!(board.piece(square), code);
    }
}

/// A wrong identity must fail before an untrusted description can be read.
/// At the exact size limit the next field must remain available.
#[test]
fn shared_preamble_preserves_error_categories_and_cursor_boundaries() {
    use UpstreamNnueErrorKind::{InvalidFormat, ResourceLimit, UnsupportedArchitecture};

    for format in [
        NetworkFormat::CurrentBig,
        NetworkFormat::Small,
        NetworkFormat::Sf19,
    ] {
        let mut bytes = Vec::new();
        let read = |input: &[u8]| Cursor::new(input).read_preamble(format, 7, 11);
        bytes.extend_from_slice(&7_u32.to_le_bytes());
        bytes.extend_from_slice(&11_u32.to_le_bytes());
        bytes.extend_from_slice(&1_048_577_i32.to_le_bytes());
        bytes[0] = 8;
        assert_eq!(read(&bytes).unwrap_err().kind(), InvalidFormat);
        bytes[0] = 7;
        bytes[4] = 12;
        assert_eq!(read(&bytes).unwrap_err().kind(), UnsupportedArchitecture);
        bytes[4] = 11;
        assert_eq!(read(&bytes).unwrap_err().kind(), ResourceLimit);

        bytes[8..].copy_from_slice(&1_048_576_i32.to_le_bytes());
        bytes.resize(12 + 1_048_576, b'x');
        bytes.extend_from_slice(&13_u32.to_le_bytes());
        let mut cursor = Cursor::new(&bytes);
        let text = cursor.read_preamble(format, 7, 11).unwrap();
        assert_eq!(text.len(), 1_048_576);
        assert_eq!(cursor.read_u32("transformer").unwrap(), 13);
        assert!(cursor.is_at_end());
        bytes[12] = 0xff;
        assert_eq!(read(&bytes).unwrap_err().kind(), InvalidFormat);
    }
}

/// HalfKA refresh caches, header detection, sparse and direct first-layer propagation checks.
mod half_ka_sparse;

/// Full-range PSQT coefficients through rebuilds, caches and signed deltas.
mod psqt_bounds;

/// Synthetic full-network parity across rebuilds and incremental search slots.
mod incremental_parity;

/// FullThreats row accumulation, mask enumeration, delta rebuild and origin-table checks.
mod threat_rows;

/// Checks against the repository's real networks: incremental state and refresh caches.
mod repository_models;

/// Trainer arithmetic: snapping, Adam, lane updates, quantization round trips and gradient checks.
#[cfg(janus_research_tools)]
#[rustfmt::skip]
mod trainer_checks;

/// Datagen probes and reachable threat and HalfKA rows.
mod profiles_and_rows;

/// Seeded mutation fuzz of the loader over a cut `CURRENT/BIG` prefix.
mod loader_fuzz;

/// No-parent initialization: what `current-big-integer-grid-v1` draws, its grid and pinned digests, and the drawn network loading and searching.
#[cfg(janus_research_tools)]
#[rustfmt::skip]
mod no_parent_init;

/// The `JNUPCK01` training checkpoint: its length and layout, resuming bit for bit, fail-closed refusals, atomic saving and a mutation sweep.
#[cfg(janus_research_tools)]
#[rustfmt::skip]
mod checkpoint;

/// Named FEN corpus shared by parity tests.
const PROFILE_POSITIONS: [(&str, &str); 5] = [
    (
        "start",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ),
    (
        "kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
    ),
    (
        "quiet_middle",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2P1PN2/PPQN1PPP/R1B1KB1R w KQ - 4 8",
    ),
    (
        "tactical_middle",
        "2r2rk1/1bqnbppp/p2ppn2/1p6/3NP3/P1N1B3/1PQ1BPPP/2RR2K1 w - - 4 17",
    ),
    (
        "pawn_endgame",
        "8/2p5/3p2k1/1p1Pp3/1P2P3/2K5/8/8 w - - 0 40",
    ),
];

/// Used for narrowing a small-valued `i32` test accumulator to the `i16`
/// lanes the incremental slots and the combined FC0 path hold.
///
/// # Panics
///
/// Panics when a lane does not fit `i16`; every fixture value is far
/// inside the range.
fn narrowed(values: &[i32; TRANSFORMED_DIMENSIONS]) -> [i16; TRANSFORMED_DIMENSIONS] {
    values.map(|value| i16::try_from(value).unwrap())
}

/// Used for building a deterministic synthetic transformer whose
/// `HalfKA` tables come from one xorshift stream.
///
/// The `FullThreats` tables stay empty because the refresh cache only
/// touches `HalfKA` rows. PSQT coefficients span `i32`, exercising exact wide
/// sums through cached refreshes and signed deltas.
fn synthetic_half_ka_transformer(mut random: u64) -> FeatureTransformer {
    assert_ne!(random, 0, "xorshift seeds must be nonzero");
    let mut next = move || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random
    };
    let biases = (0..TRANSFORMED_DIMENSIONS).map(|_| next() as i16).collect();
    let psq_weights = (0..HALF_KA_DIMENSIONS * TRANSFORMED_DIMENSIONS)
        .map(|_| next() as i16)
        .collect();
    let psqt_weights = (0..HALF_KA_DIMENSIONS * LAYER_STACKS)
        .map(|_| next() as i32)
        .collect();
    FeatureTransformer {
        biases,
        threat_weights: Vec::new(),
        psq_weights,
        threat_psqt_weights: Vec::new(),
        psqt_weights,
    }
}

/// Used for asserting both perspectives' threat enumerations match the
/// scalar-scan oracle.
///
/// # Arguments
///
/// * `position` - position under test
/// * `tables` - validated `FullThreats` index tables
/// * `context` - assertion label
fn assert_threat_enumeration_matches_scalar(
    position: &Position,
    tables: &ThreatTables,
    context: &str,
) {
    let board = stockfish_board(position);
    let instances = active_threat_instances(&board);
    assert!(instances.len <= MAX_ACTIVE_THREATS, "{context}");
    assert!(
        instances
            .as_slice()
            .windows(2)
            .all(|pair| pair[0] < pair[1]),
        "{context}"
    );
    for perspective in [WHITE, BLACK] {
        let expected = active_threats_scalar_scan(&board, perspective, tables);
        let actual = active_threats(&board, perspective, tables);
        assert_eq!(
            actual.as_slice(),
            expected.as_slice(),
            "{context}, perspective {perspective}"
        );
        let king_square = find_king(&board, perspective);
        let projected =
            project_threat_instances(instances.as_slice(), perspective, king_square, tables);
        let mut expected_sorted = expected.as_slice().to_vec();
        expected_sorted.sort_unstable();
        let mut projected_sorted = projected.as_slice().to_vec();
        projected_sorted.sort_unstable();
        assert_eq!(
            projected_sorted, expected_sorted,
            "canonical {context}, perspective {perspective}"
        );
    }
}

/// Used for enumerating threats with the original scalar board scan as
/// a test oracle.
///
/// # Arguments
///
/// * `board` - Stockfish-coded piece placement
/// * `perspective` - Stockfish color selector of the observing king
/// * `tables` - validated `FullThreats` index tables
///
/// # Returns
///
/// The features in the format's deterministic order.
fn active_threats_scalar_scan(
    board: &StockfishBoard,
    perspective: usize,
    tables: &ThreatTables,
) -> ActiveFeatures<MAX_ACTIVE_THREATS> {
    let king_square = find_king(board, perspective);
    let mut active = ActiveFeatures::new();
    for color_selector in [WHITE, BLACK] {
        let color = perspective ^ color_selector;
        for piece_type in PAWN..KING {
            let attacker = make_piece(color, piece_type);
            for from in 0..64 {
                if board.piece(from) == attacker {
                    append_threats_from(
                        Placement::of(board),
                        perspective,
                        attacker,
                        from,
                        king_square,
                        tables,
                        &mut active,
                    );
                }
            }
        }
    }
    active
}

/// Used for generating a deterministic signed FC0 test weight byte.
///
/// # Arguments
///
/// * `output` - output row index
/// * `input` - input column index
///
/// # Returns
///
/// The signed weight re-encoded as its raw byte.
fn test_fc0_weight(output: usize, input: usize) -> u8 {
    let signed = ((output * 29 + input * 17) % 255) as i32 - 127;
    (signed as i8) as u8
}

/// Open incremental state for fixtures whose sparse roots would normally
/// use full rebuilds.
fn evaluator_with_forced_incremental_state(
    network: &Arc<UpstreamNnue>,
    root: &Position,
    max_plies: usize,
) -> UpstreamNnueEvaluator {
    UpstreamNnueEvaluator {
        network: Arc::clone(network),
        search: vec![UpstreamNnueSearchState::new(network, root, max_plies)],
        search_open: true,
    }
}

fn assert_lazy_special_transition(network: &Arc<UpstreamNnue>, fen: &str, move_text: &str) {
    let mut position = Position::from_fen(fen).unwrap();
    let mv = position.parse_uci_move(move_text).unwrap();
    let mut evaluator = evaluator_with_forced_incremental_state(network, &position, 4);
    assert_eq!(
        evaluator.evaluate_at(&position, 0),
        network.evaluate_internal_units(&position),
        "root {fen}"
    );
    let root_state = evaluator.search.first().unwrap();
    assert_eq!(
        root_state.counters.threat_parent_materializations, 0,
        "root {fen}"
    );
    assert_eq!(
        root_state.counters.threat_perspective_refreshes, 2,
        "root {fen}"
    );
    let before_move = (
        root_state.counters.threat_parent_materializations,
        root_state.counters.threat_perspective_refreshes,
        root_state.counters.threat_changed_rows,
    );

    let undo = position.make_move(mv).unwrap();
    evaluator.move_played(&position, mv, undo, 1);
    let moved_state = evaluator.search.first().unwrap();
    assert_eq!(
        (
            moved_state.counters.threat_parent_materializations,
            moved_state.counters.threat_perspective_refreshes,
            moved_state.counters.threat_changed_rows,
        ),
        before_move,
        "move notification must not materialize threats for {fen} {move_text}"
    );
    assert!(!moved_state.threat_slots[1].accurate);

    assert_eq!(
        evaluator.evaluate_at(&position, 1),
        network.evaluate_internal_units(&position),
        "child {fen} {move_text}"
    );
    let materialized = evaluator.search.first().unwrap();
    // A castle records no step, so a seed chain cannot cross it and both
    // perspectives are rebuilt; every other special move is seeded from the
    // root.
    if undo.was_castle() {
        assert_eq!(
            (
                materialized.counters.threat_parent_materializations,
                materialized.counters.threat_perspective_refreshes,
            ),
            (0, 4),
            "castled child {fen} {move_text}"
        );
    } else {
        assert_eq!(
            materialized.counters.threat_parent_materializations, 1,
            "child {fen} {move_text}"
        );
    }
    assert!(materialized.threat_slots[1].accurate);
    let after_evaluation = (
        materialized.counters.threat_parent_materializations,
        materialized.counters.threat_perspective_refreshes,
        materialized.counters.threat_changed_rows,
    );

    assert_eq!(
        evaluator.evaluate_at(&position, 1),
        network.evaluate_internal_units(&position),
        "repeated child {fen} {move_text}"
    );
    let repeated = evaluator.search.first().unwrap();
    assert_eq!(
        (
            repeated.counters.threat_parent_materializations,
            repeated.counters.threat_perspective_refreshes,
            repeated.counters.threat_changed_rows,
        ),
        after_evaluation,
        "repeated evaluation must reuse threats for {fen} {move_text}"
    );
}

/// Used for comparing incremental and full rebuild scores at every
/// node of one seeded walk.
///
/// # Arguments
///
/// * `network` - loaded repository model
/// * `fen` - walk root
/// * `random` - xorshift seed selecting the moves
fn assert_incremental_seeded_walk(network: &Arc<UpstreamNnue>, fen: &str, mut random: u64) {
    let mut position = Position::from_fen(fen).unwrap();
    let mut evaluator = UpstreamNnueEvaluator::new(Arc::clone(network));
    evaluator.begin_search(&position, 64).unwrap();
    assert!(evaluator.uses_incremental_search_state(), "root {fen}");
    assert_eq!(
        evaluator.evaluate_at(&position, 0),
        network.evaluate_internal_units(&position)
    );
    for ply in 1..64 {
        let legal = position.legal_moves();
        if legal.is_empty() {
            break;
        }
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let mv = legal[(random as usize) % legal.len()];
        let undo = position.make_move(mv).unwrap();
        evaluator.move_played(&position, mv, undo, ply);
        assert_eq!(
            evaluator.evaluate_at(&position, ply),
            network.evaluate_internal_units(&position),
            "seeded walk {fen}, ply {ply}, move {mv}"
        );
    }
}

/// Used for locating the repository Stockfish model via the
/// environment or known relative paths.
///
/// # Returns
///
/// The first existing model path, or `None` when no model is
/// available.
fn repository_model_path() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("JANUS_NNUE_MODEL").map(std::path::PathBuf::from) {
        if path.is_file() {
            return Some(path);
        }
    }
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    ["crtk-halfkp.nnue", "nn-fcf986aea78a.nnue"]
        .into_iter()
        .map(|name| models.join(name))
        .find(|path| path.is_file())
}

/// Reports a missing Stockfish network before a fixture test starts. An
/// explicit path selects one file, even when a different network is present.
#[track_caller]
fn repository_model_or_skip() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("JANUS_NNUE_MODEL") {
        return crate::test_fixtures::fixture_or_skip(path.into(), "set JANUS_NNUE_MODEL");
    }
    repository_model_path().or_else(|| {
        crate::test_fixtures::fixture_or_skip(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/nn-fcf986aea78a.nnue"),
            "set JANUS_NNUE_MODEL or place the pinned CURRENT/BIG model there",
        )
    })
}

/// Used for enumerating every `FullThreats` row the index program can name.
///
/// Walks the oriented frame directly: perspective `WHITE` with a king on
/// a file below `e` leaves the orientation at the identity, so the real
/// [`ThreatTables::threat_index`] is exercised rather than reimplemented.
///
/// # Returns
///
/// One flag per row of [`THREAT_DIMENSIONS`], true when some
/// attacker/attacked/origin/destination tuple addresses it.
fn enumerate_addressable_threat_rows(tables: &ThreatTables) -> Vec<bool> {
    threat_row_support(tables).addressable
}

#[cfg(janus_research_tools)]
include!("training_support.rs");
