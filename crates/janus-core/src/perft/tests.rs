//! Unit tests covering perft counting, detailed leaf classification, divide
//! aggregation, overflow reporting, and cancellation behavior.

use super::*;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

/// Used for verifying that the starting position produces the published
/// perft node counts through depth four.
///
/// Depths one through four must yield 20, 400, 8,902, and 197,281 legal
/// leaves respectively.
#[test]
fn starting_position_depth_four() {
    let mut position = Position::start();
    assert_eq!(perft(&mut position, 1), 20);
    assert_eq!(perft(&mut position, 2), 400);
    assert_eq!(perft(&mut position, 3), 8_902);
    assert_eq!(perft(&mut position, 4), 197_281);
}

/// Used for verifying that the clone-free castle destination-safety scan
/// agrees with an independent make/unmake legality ground truth.
///
/// The direct-legal generator's castle acceptance is checked against
/// pseudo-legal moves filtered by an actual [`Position::make_move`] plus a
/// post-move king-safety test, so a divergence in the occupancy-adjusted
/// destination scan cannot hide behind the shared count/emit path. Every
/// castle case keeps the transit squares safe so the make/unmake oracle
/// (which models the final king square, not the passed-through squares)
/// isolates exactly the replaced destination test: orthodox kingside and
/// queenside castles whose destination square is attacked while transit
/// stays safe, fully legal castles, and Chess960 castles. The bulk count
/// must also equal the materialized length.
#[test]
fn castle_destination_safety_matches_make_unmake_ground_truth() {
    let fens = [
        // Kingside destination g1 attacked (rook g8); transit f1 safe.
        "6r1/8/8/8/4k3/8/8/4K2R w K - 0 1",
        // Kingside fully legal (rook h8 blocked at h1, attacks nothing).
        "7r/8/8/8/4k3/8/8/4K2R w K - 0 1",
        // Queenside destination c1 attacked (rook c8); transit d1 safe.
        "2r5/8/8/8/4k3/8/8/R3K3 w Q - 0 1",
        // Queenside fully legal (rook b8 attacks only the b-file).
        "1r6/8/8/8/4k3/8/8/R3K3 w Q - 0 1",
        // Chess960 castles from a stationary/short-shift king.
        "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",
    ];
    let mut scratch = MoveBuffer::default();
    for fen in fens {
        let position = Position::from_fen(fen).unwrap();
        let mover = position.side_to_move();
        let mut truth: Vec<String> = movegen::pseudo_legal_moves(&position)
            .into_iter()
            .filter(|&mv| {
                let mut probe = position.clone();
                match probe.make_move(mv) {
                    Ok(_undo) => !probe.in_check(mover),
                    Err(_) => false,
                }
            })
            .map(|mv| mv.to_string())
            .collect();
        truth.sort();
        let mut generated: Vec<String> = movegen::legal_moves(&position)
            .into_iter()
            .map(|mv| mv.to_string())
            .collect();
        generated.sort();
        assert_eq!(generated, truth, "legal set diverged for {fen}");
        assert_eq!(
            movegen::count_legal_moves(&position, &mut scratch),
            generated.len(),
            "bulk count diverged for {fen}"
        );
    }
}

/// Used for verifying that the bulk legal-move count matches full legal
/// generation across fast-path and fallback positions.
///
/// Covers the quiet common case, castling rights with attacked transit
/// squares, Chess960 castles, single and double check, absolute pins,
/// legal and pin-excluded en-passant captures, promotions, stalemate,
/// and checkmate. Every case must agree with the materialized legal
/// move list exactly.
#[test]
fn bulk_legal_count_matches_full_generation() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k1Br/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",
        "4r2k/8/8/8/8/8/8/4K3 w - - 0 1",
        "4r2k/8/8/8/4R3/8/8/4K3 w - - 0 1",
        "k7/8/8/3Pp3/8/8/8/7K w - e6 0 1",
        "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "1r5k/P7/8/8/8/8/8/7K w - - 0 1",
        "3r3k/8/8/8/8/8/1n6/R3K3 w Q - 0 1",
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        "7k/5K2/6Q1/8/8/8/8/8 b - - 0 1",
    ];
    let mut count_scratch = MoveBuffer::default();
    let mut full_scratch = MoveBuffer::default();
    for fen in fens {
        let position = Position::from_fen(fen).unwrap();
        movegen::generate_legal_moves(&position, &mut full_scratch);
        assert_eq!(
            movegen::count_legal_moves(&position, &mut count_scratch),
            full_scratch.as_slice().len(),
            "bulk count diverged for {fen}"
        );
    }
}

/// Used for verifying that detailed counters reproduce the reference
/// event totals under leaf-only move-event semantics.
///
/// Checks the starting position at depth four and a castling-heavy
/// middlegame position at depth three, and asserts that the traversed
/// position is restored exactly afterwards.
#[test]
fn detailed_cpw_counters_match_leaf_semantics() {
    let stop = AtomicBool::new(false);
    let cases = [
        (
            Position::start(),
            4,
            PerftStats {
                nodes: 197_281,
                captures: 1_576,
                en_passant: 0,
                castles: 0,
                promotions: 0,
                checks: 469,
                checkmates: 8,
            },
        ),
        (
            Position::from_fen(
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            )
            .unwrap(),
            3,
            PerftStats {
                nodes: 97_862,
                captures: 17_102,
                en_passant: 45,
                castles: 3_162,
                promotions: 0,
                checks: 993,
                checkmates: 1,
            },
        ),
    ];
    for (mut position, depth, expected) in cases {
        let original = position.clone();
        assert_eq!(detailed_perft(&mut position, depth, &stop), Ok(expected));
        assert_eq!(position, original);
    }
}

/// Used for verifying exact detailed counting of special moves and
/// terminal roots at depth one.
///
/// Covers orthodox and Chess960 castles, a legal en-passant capture, an
/// en-passant capture excluded by a pin, all eight promotion choices
/// with their capture split, forced check evasions, and roots without a
/// legal reply, which must report all-zero counters.
#[test]
fn detailed_special_moves_and_terminal_roots_are_exact() {
    let stop = AtomicBool::new(false);
    let mut castles = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    assert_eq!(detailed_perft(&mut castles, 1, &stop).unwrap().castles, 2);

    let mut chess960 = Position::from_fen("4k3/8/8/8/8/8/8/R1K4R w HA - 0 1").unwrap();
    assert_eq!(detailed_perft(&mut chess960, 1, &stop).unwrap().castles, 2);

    let mut en_passant = Position::from_fen("k7/8/8/3Pp3/8/8/8/7K w - e6 0 1").unwrap();
    let ep = detailed_perft(&mut en_passant, 1, &stop).unwrap();
    assert_eq!((ep.captures, ep.en_passant), (1, 1));

    let mut pinned = Position::from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
    assert_eq!(detailed_perft(&mut pinned, 1, &stop).unwrap().en_passant, 0);

    let mut promotions = Position::from_fen("1r5k/P7/8/8/8/8/8/7K w - - 0 1").unwrap();
    let promoted = detailed_perft(&mut promotions, 1, &stop).unwrap();
    assert_eq!((promoted.captures, promoted.promotions), (4, 8));
    let promotion_divide = detailed_divide(&mut promotions, 1, &stop).unwrap();
    let promotion_moves: Vec<String> = promotion_divide
        .entries
        .iter()
        .filter(|entry| entry.root_move.promotion().is_some())
        .map(|entry| entry.root_move.to_string())
        .collect();
    assert_eq!(promotion_moves.len(), 8);
    for suffix in ['n', 'b', 'r', 'q'] {
        assert_eq!(
            promotion_moves
                .iter()
                .filter(|mv| mv.ends_with(suffix))
                .count(),
            2
        );
    }

    let mut evasion = Position::from_fen("4r2k/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert!(evasion.in_check(evasion.side_to_move()));
    assert_eq!(detailed_perft(&mut evasion, 1, &stop).unwrap().nodes, 4);

    for fen in [
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        "7k/5K2/6Q1/8/8/8/8/8 b - - 0 1",
    ] {
        let mut terminal = Position::from_fen(fen).unwrap();
        assert_eq!(
            detailed_perft(&mut terminal, 1, &stop),
            Ok(PerftStats::default())
        );
    }
}

/// Used for verifying that divide row sums equal the reported totals at
/// depth zero and depth three.
///
/// Depth zero must produce no rows and the depth-zero singleton total.
/// At depth three both the detailed and the node-only divide must sum
/// their rows to the aggregate of 8,902 starting-position leaves while
/// restoring the traversed position.
#[test]
fn divide_sums_match_totals_at_depth_zero_and_three() {
    let stop = AtomicBool::new(false);
    let mut zero = Position::start();
    let zero_result = detailed_divide(&mut zero, 0, &stop).unwrap();
    assert!(zero_result.entries.is_empty());
    assert_eq!(zero_result.total, PerftStats::depth_zero());

    let mut position = Position::start();
    let original = position.clone();
    let result = detailed_divide(&mut position, 3, &stop).unwrap();
    let sum = result
        .entries
        .iter()
        .try_fold(PerftStats::default(), |total, entry| {
            total.checked_add(entry.stats)
        })
        .unwrap();
    assert_eq!(sum, result.total);
    assert_eq!(result.total.nodes, 8_902);
    assert_eq!(position, original);

    let node_result = checked_divide(&mut position, 3, &stop).unwrap();
    assert_eq!(node_result.total_nodes, 8_902);
    assert_eq!(
        node_result
            .entries
            .iter()
            .map(|entry| entry.nodes)
            .sum::<u64>(),
        node_result.total_nodes
    );
    assert_eq!(position, original);
}

/// Used for verifying that checked counter aggregation reports overflow
/// instead of wrapping.
///
/// Adding one node to a saturated `nodes` field must produce
/// [`PerftError::CounterOverflow`].
#[test]
fn checked_aggregation_reports_overflow() {
    let left = PerftStats {
        nodes: u64::MAX,
        ..PerftStats::default()
    };
    assert_eq!(
        left.checked_add(PerftStats::depth_zero()),
        Err(PerftError::CounterOverflow)
    );
}

/// Used for verifying that preset cancellation precedes depth-sized scratch allocation
/// in every checked entry point, without changing the root. Linux children
/// have a 128 MiB address-space limit and no core dumps so a regression at
/// maximum depth fails locally rather than exhausting the host's memory.
#[cfg(target_os = "linux")]
#[test]
fn preset_cancellation_precedes_depth_scratch() {
    const CHILD_API: &str = "JANUS_TEST_CANCELLED_PERFT_API";
    if let Ok(api) = std::env::var(CHILD_API) {
        let mut position = Position::start();
        let original = position.clone();
        let stop = AtomicBool::new(true);
        let result = match api.as_str() {
            "nodes" => checked_perft(&mut position, u32::MAX, &stop).map(|_| ()),
            "detailed" => detailed_perft(&mut position, u32::MAX, &stop).map(|_| ()),
            "divide" => checked_divide(&mut position, u32::MAX, &stop).map(|_| ()),
            "detailed-divide" => detailed_divide(&mut position, u32::MAX, &stop).map(|_| ()),
            _ => panic!("unknown perft child API: {api}"),
        };
        assert_eq!(result, Err(PerftError::Cancelled));
        assert_eq!(position, original);
        return;
    }

    for api in ["nodes", "detailed", "divide", "detailed-divide"] {
        let output = std::process::Command::new("sh")
            .args([
                "-ec",
                "ulimit -c 0; ulimit -v 131072; ulimit -t 5; exec \"$@\"",
                "janus-cancelled-perft",
            ])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "perft::tests::preset_cancellation_precedes_depth_scratch",
                "--test-threads=1",
            ])
            .env(CHILD_API, api)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{api} child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// Used for verifying that cancellation restores a partially enumerated
/// position exactly.
///
/// A helper thread sets the shared stop token shortly after each checked
/// entry point starts a deep traversal; every entry point must report
/// [`PerftError::Cancelled`] and leave the position unchanged.
#[test]
fn cancellation_restores_a_partially_enumerated_position() {
    fn assert_cancelled<T>(run: impl FnOnce(&mut Position, &AtomicBool) -> Result<T, PerftError>) {
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let setter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(1));
            worker_stop.store(true, Ordering::Relaxed);
        });
        let mut position = Position::start();
        let original = position.clone();
        assert!(matches!(
            run(&mut position, &stop),
            Err(PerftError::Cancelled)
        ));
        setter.join().unwrap();
        assert_eq!(position, original);
    }

    assert_cancelled(|position, stop| checked_perft(position, 6, stop));
    assert_cancelled(|position, stop| checked_divide(position, 6, stop));
    assert_cancelled(|position, stop| detailed_perft(position, 6, stop));
    assert_cancelled(|position, stop| detailed_divide(position, 6, stop));
}
