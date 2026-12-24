//! Unit and rejection tests for `sf_19` loading.
//!
//! The model-backed cases are `#[ignore]`d because they load the large
//! repository Stockfish network; run them explicitly in release mode, per
//! this repository's convention for model-dependent tests (see the
//! sibling `upstream_nnue` module's own test suite).

use super::threats::{sf19_threat_tables, NUM_VALID_TARGETS, THREAT_MAP};
use super::*;
use crate::evaluator::{SearchEvaluator, SearchStateError};
use crate::loader_error::mutation::{sweep, Shape};
use crate::upstream_nnue::{find_king, type_of, ALL_PIECES, WHITE};

/// Build correctly shaped tensors whose affine outputs initially vanish.
pub(super) fn zero_stack() -> Sf19LayerStack {
    let bytes = vec![0; (1024 + 4) * 32 + (64 + 4) * 32 + 128 + 4];
    Sf19LayerStack::read(&mut Cursor::new(&bytes)).unwrap()
}

/// Check the three on-disk strides independently of the loader constants.
#[test]
fn sf19_stack_layout_matches_affine_layer() {
    let mut image = Vec::new();
    for (width, outputs, tag) in [(1024, 32, 1_i32), (64, 32, 2), (128, 1, 3)] {
        for row in 0..outputs {
            image.extend_from_slice(&(-1000 * tag - row).to_le_bytes());
        }
        for row in 0..outputs {
            image.extend((0..width).map(|column| (tag * 71 + row * 13 + column) as u8));
        }
    }
    let mut cursor = Cursor::new(&image);
    let stack = Sf19LayerStack::read(&mut cursor).unwrap();
    assert!(cursor.is_at_end());
    for (biases, weights, width, outputs, tag) in [
        (&stack.fc0.biases, &stack.fc0.weights, 1024, 32, 1_i32),
        (&stack.fc1.biases, &stack.fc1.weights, 64, 32, 2),
        (&stack.fc2.biases, &stack.fc2.weights, 128, 1, 3),
    ] {
        assert_eq!(biases.len(), outputs);
        assert_eq!(weights.len(), width * outputs);
        for (row, &bias) in biases.iter().enumerate() {
            assert_eq!(bias, -1000 * tag - row as i32);
            for column in 0..width {
                assert_eq!(
                    weights[row * width + column],
                    (tag * 71 + row as i32 * 13 + column as i32) as u8
                );
            }
        }
    }
    for end in [0, 127, 128, 32_895, 33_023, 35_071, 35_075, image.len() - 1] {
        assert!(Sf19LayerStack::read(&mut Cursor::new(&image[..end])).is_err());
    }
}
use std::sync::Arc;

/// Used for locating the real `sf_19` network file the task pinned:
/// `JANUS_SF19_MODEL` when it names a file, otherwise
/// `opponents/stockfish/checkouts/sf_19/src/nn-1a298aa575a0.nnue` under the
/// `JANUS_DUMP_DIR` fixture directory, which the development gate sets.
///
/// The override lets a checkout without that directory read the pinned
/// file in place, the way `JANUS_NNUE_MODEL` serves the `upstream_nnue`
/// tests.
///
/// # Returns
///
/// The absolute path to the pinned `sf_19` network file.
fn repository_sf19_model_path() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("JANUS_SF19_MODEL").map(std::path::PathBuf::from) {
        if path.is_file() {
            return path;
        }
    }
    std::path::PathBuf::from(std::env::var_os("JANUS_DUMP_DIR").unwrap_or_default())
        .join("opponents/stockfish/checkouts/sf_19/src/nn-1a298aa575a0.nnue")
}

/// Reports a missing pinned SF19 network before a model test starts.
#[track_caller]
pub(super) fn sf19_model_or_skip() -> Option<std::path::PathBuf> {
    crate::test_fixtures::fixture_or_skip(
        repository_sf19_model_path(),
        "set JANUS_SF19_MODEL or supply the pinned file under JANUS_DUMP_DIR",
    )
}

/// Used for verifying that a refused `begin_search` drops the previous
/// root's per-ply slots.
///
/// The ply bound used to be validated before clearing, so a refused call
/// left the earlier search's slots installed and reported incremental
/// state as open for a root that never admitted any.
#[test]
#[ignore = "loads the large repository Stockfish 19 model; run explicitly in release mode"]
fn fixture_model_refused_begin_search_drops_the_previous_root_slots() {
    let Some(path) = sf19_model_or_skip() else {
        return;
    };
    let network = Arc::new(Sf19Nnue::load(path).expect("repository sf_19 model must load"));
    let root_a = Position::start();
    let root_b =
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
    for refused in [0, usize::MAX / 2, usize::MAX] {
        let mut evaluator = Sf19NnueEvaluator::new(Arc::clone(&network));
        evaluator.begin_search(&root_a, 64).unwrap();
        assert!(evaluator.uses_incremental_search_state());
        assert_eq!(
            evaluator.begin_search(&root_b, refused),
            Err(SearchStateError::ResourceExhausted),
            "max_plies {refused}"
        );
        assert!(
            !evaluator.uses_incremental_search_state(),
            "max_plies {refused} left root A's slots installed"
        );
        assert_eq!(
            evaluator.evaluate_at(&root_b, 0),
            network.predict(&root_b).internal_units(),
            "max_plies {refused}"
        );
    }
}

/// A smaller search after a warm search has cold slot state and uses its
/// announced bound, including the fallback for plies outside it.
#[test]
#[ignore = "loads the large repository Stockfish 19 model; run explicitly in release mode"]
fn fixture_model_reopens_slots_for_a_different_root_and_bound() {
    let Some(path) = sf19_model_or_skip() else {
        return;
    };
    let network = Arc::new(Sf19Nnue::load(path).unwrap());
    let mut evaluator = Sf19NnueEvaluator::new(Arc::clone(&network));
    let root = Position::start();
    evaluator.begin_search(&root, 64).unwrap();
    evaluator.evaluate_at(&root, 0);
    let mut child = root.clone();
    let mv = child.parse_uci_move("e2e4").unwrap();
    let undo = child.make_move(mv).unwrap();
    evaluator.move_played(&child, mv, undo, 1);
    evaluator.evaluate_at(&child, 1);

    evaluator.begin_search(&child, 1).unwrap();
    assert_eq!(
        evaluator.evaluate_at(&child, 0),
        network.predict(&child).internal_units()
    );
    let rebuilds = evaluator.rebuild_materializations;
    assert_eq!(
        evaluator.evaluate_at(&root, 2),
        network.predict(&root).internal_units()
    );
    assert_eq!(evaluator.rebuild_materializations, rebuilds);
}

#[test]
fn hash_constants_match_the_specification() {
    assert_eq!(SF19_FEATURE_HASH, 0xcb68_5313);
    assert_eq!(SF19_LAYER_STACK_HASH, 0x6333_7116);
    assert_eq!(SF19_NETWORK_HASH, 0xa85b_2205);
    assert_eq!(SF19_NETWORK_HASH, SF19_FEATURE_HASH ^ SF19_LAYER_STACK_HASH);
}

#[test]
fn header_detection_is_exact() {
    assert!(Sf19Nnue::has_sf19_header(&SF19_VERSION.to_le_bytes()));
    let mut flipped = SF19_VERSION.to_le_bytes();
    flipped[0] ^= 0x01;
    assert!(!Sf19Nnue::has_sf19_header(&flipped));
    assert!(!Sf19Nnue::has_sf19_header(&[0; 3]));
    assert!(!Sf19Nnue::has_sf19_header(b"NNUE"));
}

#[test]
fn from_bytes_rejects_empty_and_undersized_input() {
    assert!(Sf19Nnue::from_bytes(&[]).is_err());
    assert!(Sf19Nnue::from_bytes(&[0_u8; 3]).is_err());
}

#[test]
fn from_bytes_rejects_correct_header_with_no_payload() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&SF19_VERSION.to_le_bytes());
    bytes.extend_from_slice(&SF19_NETWORK_HASH.to_le_bytes());
    let error = Sf19Nnue::from_bytes(&bytes).unwrap_err();
    assert_eq!(error.kind(), Sf19NnueErrorKind::InvalidFormat);
}

#[test]
fn from_bytes_rejects_wrong_network_hash() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&SF19_VERSION.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    let error = Sf19Nnue::from_bytes(&bytes).unwrap_err();
    assert_eq!(error.kind(), Sf19NnueErrorKind::UnsupportedArchitecture);
}

#[test]
fn from_bytes_rejects_wrong_feature_hash() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&SF19_VERSION.to_le_bytes());
    bytes.extend_from_slice(&SF19_NETWORK_HASH.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes()); // description length = 0
    bytes.extend_from_slice(&0_u32.to_le_bytes()); // wrong feature-transformer hash
    let error = Sf19Nnue::from_bytes(&bytes).unwrap_err();
    assert_eq!(error.kind(), Sf19NnueErrorKind::InvalidFormat);
}

#[test]
#[ignore = "loads the large repository Stockfish 19 model; run explicitly in release mode"]
fn fixture_model_loads_the_real_sf19_network_and_matches_every_documented_count() {
    let Some(path) = sf19_model_or_skip() else {
        return;
    };
    let network = Sf19Nnue::load(&path).expect("repository sf_19 model must load");
    let info = network.info();

    assert_eq!(info.threat_input_dimensions, THREAT_INPUT_DIMENSIONS);
    assert_eq!(info.pair_input_dimensions, PAIR_INPUT_DIMENSIONS);
    assert_eq!(info.half_ka_input_dimensions, HALF_KA_DIMENSIONS);
    assert_eq!(info.total_input_dimensions, TOTAL_INPUT_DIMENSIONS);
    assert_eq!(info.total_input_dimensions, 86_896);
    assert_eq!(info.transformed_dimensions, TRANSFORMED_DIMENSIONS);
    assert_eq!(info.l2, L2);
    assert_eq!(info.l3, L3);
    assert_eq!(info.bucket_count, BUCKET_COUNT);
    assert_eq!(info.network_hash, SF19_NETWORK_HASH);
    assert_eq!(
        info.description,
        "Network trained with the https://github.com/official-stockfish/nnue-pytorch trainer."
    );

    assert_eq!(network.ft_biases.len(), FT_BIAS_COUNT);
    assert_eq!(network.threat_weights.len(), THREAT_WEIGHT_COUNT);
    assert_eq!(network.threat_psqt_weights.len(), THREAT_PSQT_COUNT);
    assert_eq!(network.pair_weights.len(), PAIR_WEIGHT_COUNT);
    assert_eq!(network.pair_psqt_weights.len(), PAIR_PSQT_COUNT);
    assert_eq!(network.half_ka_weights.len(), HALF_KA_WEIGHT_COUNT);
    assert_eq!(network.half_ka_psqt_weights.len(), HALF_KA_PSQT_COUNT);
    assert_eq!(network.stacks.len(), BUCKET_COUNT);
    for stack in &network.stacks {
        assert_eq!(stack.fc0.biases.len(), FC0_OUTPUTS);
        assert_eq!(
            stack.fc0.weights.len(),
            FC0_OUTPUTS * TRANSFORMED_DIMENSIONS
        );
        assert_eq!(stack.fc1.biases.len(), FC1_OUTPUTS);
        assert_eq!(stack.fc1.weights.len(), FC1_OUTPUTS * FC1_INPUT_DIMENSIONS);
        assert_eq!(stack.fc2.biases.len(), FC2_OUTPUTS);
        assert_eq!(stack.fc2.weights.len(), FC2_OUTPUTS * FC2_INPUT_DIMENSIONS);
    }
}

#[test]
#[ignore = "loads the large repository Stockfish 19 model; run explicitly in release mode"]
fn fixture_model_real_network_bytes_reject_truncation_and_trailing_garbage() {
    let Some(path) = sf19_model_or_skip() else {
        return;
    };
    let bytes = std::fs::read(&path).expect("repository sf_19 model must be readable");

    let truncated = &bytes[..bytes.len() - 1];
    assert!(Sf19Nnue::from_bytes(truncated).is_err());

    let mut extended = bytes.clone();
    extended.push(0);
    assert!(Sf19Nnue::from_bytes(&extended).is_err());
}

/// Used for verifying that the previous architecture's network is
/// refused, by version, and is not claimed by header detection.
///
/// This is the case an operator actually hits: pointing `Eval File` at
/// `nn-fcf986aea78a.nnue`, the network the `UpstreamNNUE` evaluator reads.
/// It carries stream version `0x7af32f20` where `sf_19` carries
/// `0x6a448afa`, so the refusal must come from the version check rather
/// than from a downstream size mismatch — and
/// [`Sf19Nnue::has_sf19_header`] must say no, because that is what routes
/// a loaded file to an evaluator when no evaluator was named.
#[test]
#[ignore = "reads the repository's previous-architecture network"]
fn fixture_model_the_previous_architecture_network_is_refused_by_version() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/nn-fcf986aea78a.nnue");
    let Some(path) =
        crate::test_fixtures::fixture_or_skip(path, "place the pinned CURRENT/BIG model there")
    else {
        return;
    };
    let bytes = std::fs::read(&path).expect("repository CURRENT/BIG model must be readable");

    assert!(
        !Sf19Nnue::has_sf19_header(&bytes),
        "header detection must not claim the previous architecture's network"
    );
    let error = Sf19Nnue::from_bytes(&bytes).expect_err("must be refused");
    assert_eq!(error.kind(), Sf19NnueErrorKind::InvalidFormat);
    assert!(
        error.message().contains("7af32f20"),
        "the refusal must name the version it found, got {:?}",
        error.message()
    );
}

/// Used for bounding the deepest root-relative ply the incremental parity walk explores.
const INCREMENTAL_WALK_PLIES: usize = 12;

/// Running totals for the incremental parity walk.
struct WalkTally {
    /// Used for counting nodes whose incremental score was compared against a rebuild.
    checked: usize,
    /// Used for counting nodes that had an accurate slot describing their own position.
    incremental_used: usize,
    /// Used for counting nodes deliberately left unevaluated, to leave gaps in the chain.
    skipped: usize,
    /// Used for holding the move list leading to the node being visited.
    line: Vec<String>,
}

/// Used for comparing the incremental score against a full rebuild at
/// every node of a depth-first walk.
///
/// Descends into the first few legal moves at each ply and, at each
/// node, also plays a null move. Siblings are tried after unmaking, so a
/// slot is routinely reused for a position it no longer describes -
/// which is exactly the case a parity test has to cover.
///
/// # Arguments
///
/// * `evaluator` - evaluator under test, with an open search
/// * `network` - the same model, used as the rebuild oracle
/// * `position` - node to check and descend from
/// * `ply` - root-relative ply of `position`
/// * `label` - fixture name, for failure messages
/// * `tally` - running totals
///
/// # Panics
///
/// Panics naming the ply and move sequence if an incremental score
/// differs from the rebuild.
fn walk_incremental(
    evaluator: &mut Sf19NnueEvaluator,
    network: &Sf19Nnue,
    position: &Position,
    ply: usize,
    label: &str,
    tally: &mut WalkTally,
) {
    // Skip evaluating some interior nodes. A real search cuts or prunes
    // 37 % of the moves it makes before anything asks for their score,
    // which leaves the accumulator chain full of holes; lazily
    // materialising across those holes is the part most likely to be
    // wrong, so the walk has to create them.
    let skip = ply > 0 && ply < INCREMENTAL_WALK_PLIES && tally.line.len() % 3 == 1;
    if skip {
        tally.skipped += 1;
    } else {
        let expected = network.predict(position).internal_units();
        let actual = evaluator.evaluate_at(position, ply);
        assert_eq!(
            actual,
            expected,
            "{label}: incremental and rebuild disagree at ply {ply} after {}",
            tally.line.join(" ")
        );
        tally.checked += 1;
    }
    if ply >= INCREMENTAL_WALK_PLIES {
        return;
    }

    for mv in position.legal_moves().into_iter().take(3) {
        let mut child = position.clone();
        let Ok(undo) = child.make_move(mv) else {
            continue;
        };
        evaluator.move_played(&child, mv, undo, ply + 1);
        tally.line.push(format!("{mv}"));
        walk_incremental(evaluator, network, &child, ply + 1, label, tally);
        tally.line.pop();
    }

    // A null move changes no `HalfKA` feature, so the child ply must
    // inherit the parent's state and still evaluate exactly.
    let mut passed = position.clone();
    if passed.make_null().is_ok() {
        evaluator.null_move_played(ply + 1);
        let expected = network.predict(&passed).internal_units();
        let actual = evaluator.evaluate_at(&passed, ply + 1);
        assert_eq!(
            actual,
            expected,
            "{label}: null move diverged at ply {} after {}",
            ply + 1,
            tally.line.join(" ")
        );
        tally.checked += 1;
    }
}

/// Used for requiring the incremental `HalfKA` path to agree with the
/// full rebuild on every node of a deep adversarial walk.
///
/// The incremental accumulator is the one place in this evaluator where
/// a score can be wrong without anything failing to compile or load, so
/// it gets the one test that can catch that.
///
/// The fixtures are chosen for the cases that break naive
/// implementations - castling moves two pieces, en passant removes a
/// pawn from a square the move never names, promotion changes a piece's
/// identity, and a king move invalidates every feature of its own
/// perspective.
#[test]
#[ignore = "loads the large repository Stockfish 19 model; run explicitly in release mode"]
fn fixture_slow_incremental_half_ka_agrees_with_the_full_rebuild_everywhere() {
    let Some(path) = sf19_model_or_skip() else {
        return;
    };
    let network = Arc::new(Sf19Nnue::load(&path).expect("repository sf_19 model must load"));

    let fixtures = [
        (
            "startpos",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ),
        (
            "castling-both-sides",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ),
        ("en-passant-available", "8/8/8/3pP3/8/8/8/4K2k w - d6 0 2"),
        ("promotion-imminent", "8/P6k/8/8/8/8/7K/8 w - - 0 1"),
        (
            "king-and-pawns",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ),
    ];

    let mut tally = WalkTally {
        checked: 0,
        incremental_used: 0,
        skipped: 0,
        line: Vec::new(),
    };
    for (label, fen) in fixtures {
        let root = Position::from_fen(fen).expect("fixture fen must parse");
        let mut evaluator = Sf19NnueEvaluator::new(Arc::clone(&network));
        evaluator
            .begin_search(&root, INCREMENTAL_WALK_PLIES)
            .expect("slots must allocate");
        assert!(
            evaluator.uses_incremental_search_state(),
            "{label}: the search must have opened incremental state"
        );
        tally.line.clear();
        walk_incremental(&mut evaluator, &network, &root, 0, label, &mut tally);
        tally.incremental_used += evaluator.forward_materializations as usize;
    }

    assert!(
        tally.checked > 2_000,
        "the walk must visit a lot of nodes, visited {}",
        tally.checked
    );
    // The test would pass vacuously if every slot were rebuilt, which is
    // precisely the failure mode that makes a parity test worthless.
    assert!(
        tally.incremental_used * 2 > tally.checked,
        "most nodes must have been answered by the forward walk, {} of {}",
        tally.incremental_used,
        tally.checked
    );
    // And the chain must actually have had holes to walk across. The
    // floor is absolute rather than a share of `checked`, because the
    // frontier ply is never skipped and holds most of the tree, so the
    // share is small however many interior gaps there are.
    assert!(
        tally.skipped > 100_000,
        "the walk must leave real gaps, skipped {} against {} checked",
        tally.skipped,
        tally.checked
    );
}

/// Checks the threat table layout in debug and release builds without
/// loading a network. The attacker blocks sum to the architecture's
/// [`THREAT_INPUT_DIMENSIONS`].
#[test]
fn threat_tables_cover_every_row_exactly_once() {
    let tables = sf19_threat_tables();
    let dimensions: usize = ALL_PIECES
        .into_iter()
        .map(|piece| NUM_VALID_TARGETS[piece] * tables.helper_piece_offsets[piece])
        .sum();
    assert_eq!(dimensions, THREAT_INPUT_DIMENSIONS);
    // Every valid (attacker, attacked) combination's feature-class
    // base must itself already be a valid row, not the sentinel.
    for attacker in ALL_PIECES {
        for attacked in ALL_PIECES {
            let attacker_type = type_of(attacker);
            let attacked_type = type_of(attacked);
            if THREAT_MAP[attacker_type - 1][attacked_type - 1] < 0 {
                continue;
            }
            assert!(
                tables.index_lut1[attacker][attacked][0] < THREAT_INPUT_DIMENSIONS,
                "valid attacker {attacker} attacked {attacked} must not be the sentinel"
            );
        }
    }
}

/// Used for exercising the pawn-pair enumerator's "exactly once" rule
/// (spec section 5c, trap 4) on a small hand-checkable position, with
/// no dependency on the repository model file.
#[test]
fn pawn_pairs_are_each_emitted_exactly_once() {
    // White pawns on b2, c2 (adjacent files, both eligible); a lone
    // black pawn on c7 is too far away in rank but that never
    // matters for this restriction, only file adjacency does, so it
    // still pairs with both white pawns.
    let position = Position::from_fen("4k3/8/2p5/8/8/8/1PP5/4K3 w - - 0 1").expect("valid FEN");
    let board = stockfish_board(&position);
    let pawns = Pawns::from_board(&board);
    // b2-c2 (white-white), b2-c7 and c2-c7 (white-black): three
    // eligible pairs, each exactly once.
    let active: Vec<_> = pawns.rows(WHITE, find_king(&board, WHITE)).collect();
    assert_eq!(active.len(), 3);
    let mut sorted = active.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        active.len(),
        "no pawn pair row should repeat: {active:?}"
    );
    for &row in &active {
        assert!(row < PAIR_INPUT_DIMENSIONS);
    }
}

/// Used for verifying that predictions match the reference engine's own
/// `eval` output for ten hand-picked positions (spec's "Ten reference
/// values" section), spanning buckets 0, 2, 6, and 7 and both signs.
/// Exact integer equality is required -- there is no tolerance.
#[test]
#[ignore = "loads the large repository Stockfish 19 model; run explicitly in release mode"]
fn fixture_model_predict_matches_the_reference_engine_exactly() {
    let Some(path) = sf19_model_or_skip() else {
        return;
    };
    let network = Sf19Nnue::load(&path).expect("repository sf_19 model must load");

    let cases: [(&str, usize, i32); 10] = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            7,
            -1,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            7,
            -560,
        ),
        (
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2P1PN2/PPQN1PPP/R1B1KB1R w KQ - 4 8",
            7,
            -110,
        ),
        (
            "2r2rk1/1bqnbppp/p2ppn2/1p6/3NP3/P1N1B3/1PQ1BPPP/2RR2K1 w - - 4 17",
            7,
            -374,
        ),
        ("8/2p5/3p2k1/1p1Pp3/1P2P3/2K5/8/8 w - - 0 40", 2, -1270),
        ("8/8/4k3/8/1r6/8/4K3/2R5 w - - 0 1", 0, 1),
        ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", 0, 1476),
        (
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 5 4",
            7,
            77,
        ),
        ("8/5k2/8/8/8/3K4/4P3/8 w - - 0 1", 0, 1417),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            6,
            549,
        ),
    ];

    for (fen, expected_bucket, expected_units) in cases {
        let position = Position::from_fen(fen).expect("reference FEN must parse");
        let predictions = network.predict_all_buckets(&position);
        assert_eq!(
            predictions.selected_bucket, expected_bucket,
            "bucket mismatch for {fen}"
        );
        let prediction = predictions.buckets[predictions.selected_bucket];
        assert_eq!(
            prediction.internal_units(),
            expected_units,
            "internal-units mismatch for {fen}"
        );
        assert_eq!(
            prediction,
            network.predict(&position),
            "predict() must return the selected bucket's own prediction for {fen}"
        );
    }
}

/// Used for proving no truncation, trailing byte, flipped byte or overwritten
/// header word of the real Stockfish 19 network makes the loader panic,
/// exhaust memory or accept a file that stops short or runs long.
///
/// Every case that reaches the body costs a full parse of the 94 MiB file, so
/// the sweep is the sparse [`Shape::LARGE`] one.
#[test]
#[ignore = "parses the large Stockfish 19 network hundreds of times; run in release mode"]
fn fixture_slow_corrupted_real_network_is_refused_without_panicking() {
    let Some(path) = sf19_model_or_skip() else {
        return;
    };
    let seed = std::fs::read(path).expect("the sf19 network must exist");
    let report = sweep("Stockfish 19 NNUE", &seed, true, Shape::LARGE, |bytes| {
        Sf19Nnue::from_bytes(bytes).is_ok()
    });
    assert!(report.cases > 100, "the sweep shrank: {report:?}");
}

/// Used for an `sf_19` prefix seed: the header, the 1,024 feature-transformer
/// biases drawn across the whole `i16` range, so that their LEB128 codes
/// take one to three bytes, and the first 512 bytes of the threat weights,
/// where the file is cut.
///
/// # Returns
///
/// The seed and the offsets of its description and bias-block lengths.
fn fuzz_prefix_seed() -> crate::loader_error::mutation::PrefixSeed {
    let mut stream = crate::split_mix::SplitMix64::new(0x4655_5a5a_5346_3139);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&SF19_VERSION.to_le_bytes());
    bytes.extend_from_slice(&SF19_NETWORK_HASH.to_le_bytes());
    let description = b"JAN-FUZZ-05 sf_19 prefix";
    let mut length_fields = vec![bytes.len()];
    bytes.extend_from_slice(&u32::try_from(description.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(description);
    bytes.extend_from_slice(&SF19_FEATURE_HASH.to_le_bytes());
    length_fields.push(bytes.len() + crate::upstream_nnue::LEB128_MAGIC.len());
    let biases: Vec<i32> = (0..FT_BIAS_COUNT)
        .map(|_| i32::try_from(stream.below(1 << 16)).unwrap() - (1 << 15))
        .collect();
    crate::small_nnue::write_leb128_block(&mut bytes, biases);
    bytes.extend((0..512).map(|_| stream.next_u64().to_le_bytes()[0]));
    crate::loader_error::mutation::PrefixSeed {
        bytes,
        length_fields,
    }
}

/// Used for proving that a damaged `sf_19` file is refused with a diagnostic
/// rather than a panic (`JAN-FUZZ-05`): every cut of the prefix seed, its two
/// length fields forced to boundary values, and ten thousand random edits.
#[test]
fn mutated_prefixes_are_refused_without_a_panic() {
    let tally = crate::loader_error::mutation::sweep_prefix(
        &fuzz_prefix_seed(),
        0x5346_3139_5354_524d,
        |bytes| {
            Sf19Nnue::from_bytes(bytes)
                .map(drop)
                .map_err(|error| format!("{:?}: {}", error.kind(), error.message()))
        },
    );
    assert_eq!(
        tally.cut,
        "InvalidFormat: Stockfish NNUE ended while reading threat weights"
    );
    assert!(tally.at_cut >= 1_000 && tally.earlier >= 1_000, "{tally:?}");
}
