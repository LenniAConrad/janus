//! The `d` and `bench` commands and worker stack sizing.

use super::{run_script, uncapped_workers, StagedUci};
use crate::bench;
use crate::evaluator::JanusEvaluator;
use crate::memory::MIN_TT_ENTRIES;
#[cfg(feature = "cnn")]
use crate::state::EngineState;
use crate::workers::{capped_alpha_beta_workers, search_thread_builder};
#[cfg(feature = "cnn")]
use janus_engine::test_fixtures::fixture_or_skip;
#[cfg(feature = "cnn")]
use janus_engine::CnnModel;
use janus_engine::{eval_cache_size_for_threads, AlphaBeta};
use std::io::{self, Write};
#[cfg(feature = "cnn")]
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Used for verifying that `d` prints the installed position, and prints it
/// from `janus-core`'s FEN.
///
/// The layout is asserted line by line because the command's whole purpose is
/// to be read by a human who is checking a board against what the engine
/// thinks -- so a silently reordered or relabelled rank is the one defect it
/// must not have. The FEN line is the same string `janus-core` produced, which
/// is what keeps this crate from growing a second board representation.
#[test]
fn the_display_command_prints_the_installed_position() {
    let script = "position startpos moves e2e4 c7c5\nd\nquit\n";
    let text = run_script(script);

    for expected in [
        "info string d 8 r n b q k b n r",
        "info string d 5 . . p . . . . .",
        "info string d 4 . . . . P . . .",
        "info string d 1 R N B Q K B N R",
        "info string d files a b c d e f g h",
        "info string d side white",
        "info string d castling KQkq",
        "info string d en-passant -",
        "info string d halfmove 0",
        "info string d fullmove 2",
        "info string d fen rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    ] {
        assert!(
            text.contains(expected),
            "missing {expected:?}; got {text:?}"
        );
    }
}

/// Used for verifying that `d` reports an en-passant target rather than
/// dropping it.
///
/// Castling rights and the en-passant square are the two fields a display is
/// most often used to check, and the two a second implementation would be
/// most likely to get wrong -- which is why this reads them out of the FEN
/// `janus-core` wrote.
#[test]
fn the_display_command_reports_en_passant_and_castling() {
    let script = concat!(
        "position fen rnbqkbnr/pp1ppppp/8/1Pp5/4P3/8/P1PP1PPP/RNBQKBNR w KQkq c6 0 2\n",
        "d\n",
        "quit\n",
    );
    let text = run_script(script);

    assert!(text.contains("info string d en-passant c6"), "{text}");
    assert!(text.contains("info string d castling KQkq"), "{text}");
}

/// A refused update leaves the prior board available with an explicit note.
#[test]
fn display_flags_a_rejected_position() {
    let text = run_script(concat!(
        "position startpos moves e2e4\n",
        "position fen r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1 moves e1h1\n",
        "d\n",
        "position startpos\n",
        "d\n",
        "quit\n",
    ));

    let note =
        "info string d note: the last position command was refused. Showing the previous board.\n";
    let previous = "info string d fen rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\n";
    let recovered = "info string d fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n";
    assert!(
        text.contains(&format!(
            "info string invalid position: illegal move in position: e1h1\n{note}info string d 8 "
        )),
        "{text}"
    );
    assert!(text.contains(previous), "{text}");
    assert!(text.ends_with(recovered), "{text}");
    assert_eq!(text.matches(note).count(), 1, "{text}");
}

/// Used for verifying that both developer commands refuse arguments rather than
/// ignoring them.
///
/// A mistyped argument that were silently dropped would report the installed
/// position while appearing to ask about something else, which is the same
/// mistake `eval` already refuses.
#[test]
fn the_developer_commands_take_no_arguments() {
    for command in ["d extra", "bench 1000", "eval now"] {
        let script = format!("{command}\nisready\nquit\n");
        let text = run_script(&script);
        assert!(
            text.contains("info string invalid command:"),
            "{command:?} was accepted; got {text:?}"
        );
        assert!(text.contains("readyok"), "{command:?}; got {text:?}");
    }
}

/// Used for verifying that the depth pass's node total is a build identifier
/// (`JAN-INT-003`): the same on every run, and moved by any change to the
/// search, which a deeper limit stands in for here. The fixed-node pass totals
/// the same nodes in every build and could not do that. The depth is passed in
/// so this runs in a debug build; the command itself always uses `BENCH_DEPTH`.
#[test]
fn the_depth_pass_total_is_reproducible_and_moves_with_the_search() {
    let evaluator = JanusEvaluator::Classical;
    let mut first = Vec::new();
    let report = bench::run_depth_bench(&evaluator, 1, 4, uncapped_workers, &mut first).unwrap();
    let mut second = Vec::new();
    let again = bench::run_depth_bench(&evaluator, 1, 4, uncapped_workers, &mut second).unwrap();
    assert_eq!(first, second);
    assert_eq!(report.total_nodes, again.total_nodes);
    let text = String::from_utf8(first).unwrap();
    assert_eq!(
        text,
        format!(
            "info string bench depth 4 corpus {} positions 12 nodes {} evaluator Classical\n",
            bench::BENCH_CORPUS_VERSION,
            report.total_nodes
        )
    );
    let deeper =
        bench::run_depth_bench(&evaluator, 1, 5, uncapped_workers, &mut Vec::new()).unwrap();
    assert!(deeper.total_nodes > report.total_nodes);
    let refused =
        bench::run_depth_bench(&evaluator, 1, 4, |_, _, _| Vec::new(), &mut Vec::new()).unwrap();
    assert_eq!(refused.total_nodes, 0);
}

/// Used for verifying that `bench` is reproducible and does not disturb the
/// game in progress.
///
/// Both halves are the point of the command. A fingerprint that varies between
/// runs cannot say whether two builds searched the same way, and a benchmark
/// that left its own transposition entries or its last position behind would
/// change the game it was run during. The budget is passed in so this runs in
/// a debug build; the command itself always uses `BENCH_NODES`.
#[test]
fn bench_is_reproducible_and_leaves_no_trace() {
    let evaluator = JanusEvaluator::Classical;
    let mut first = Vec::new();
    let report = bench::run_bench(&evaluator, 1, 200, uncapped_workers, &mut first).unwrap();
    let mut second = Vec::new();
    bench::run_bench(&evaluator, 1, 200, uncapped_workers, &mut second).unwrap();

    let signature = |bytes: &[u8]| {
        String::from_utf8(bytes.to_vec())
            .unwrap()
            .lines()
            .find(|line| line.contains("bench signature"))
            .expect("a signature line")
            .to_owned()
    };
    assert_eq!(
        signature(&first),
        signature(&second),
        "the fingerprint must not vary between runs"
    );
    let text = signature(&first);
    assert!(text.contains("corpus 1"), "{text}");
    assert!(text.contains("evaluator Classical"), "{text}");

    // A constant signature would satisfy every assertion above, so pin that
    // it actually depends on what the search did: a different budget searches
    // differently and must say so.
    let mut wider = Vec::new();
    bench::run_bench(&evaluator, 1, 400, uncapped_workers, &mut wider).unwrap();
    assert_ne!(
        signature(&first),
        signature(&wider),
        "the fingerprint does not depend on the search"
    );

    // Timing lives on its own line, so a fingerprint comparison can never
    // accidentally include a number that is not reproducible.
    let first = String::from_utf8(first).unwrap();
    let fingerprint = first
        .lines()
        .find(|line| line.contains("bench signature"))
        .unwrap();
    assert!(
        !fingerprint.contains("elapsed") && !fingerprint.contains("nps"),
        "timing leaked into the fingerprint: {fingerprint:?}"
    );
    let position_nodes: u64 = first
        .lines()
        .filter(|line| line.starts_with("info string bench position "))
        .map(|line| {
            line.split_whitespace()
                .next_back()
                .unwrap()
                .parse::<u64>()
                .unwrap()
        })
        .sum();
    assert_eq!(report.total_nodes, position_nodes);
    assert!(
        fingerprint.contains(&format!(" nodes {} evaluator ", report.total_nodes)),
        "{fingerprint}"
    );
    let timing = first
        .lines()
        .find(|line| line.starts_with("info string bench timing "))
        .expect("a timing line");
    assert!(
        timing.ends_with(&format!(" nps {}", report.nps)),
        "{timing}"
    );
}

/// Used for verifying that engine worker threads reserve their own stack
/// (JAN-PLAT-006).
///
/// A thread built without a size takes `RUST_MIN_STACK`, or the platform's
/// default, so a caller's environment could shrink every search below what
/// a deep line needs. The child runs with 64 KiB as that minimum and recurses
/// through about half a megabyte on a worker thread; without the explicit size
/// it aborts with a stack overflow.
#[test]
fn engine_worker_threads_reserve_their_own_stack() {
    const CHILD_ENV: &str = "JANUS_WORKER_STACK_TEST_CHILD";
    /// Used for consuming roughly one kibibyte of stack per level.
    ///
    /// # Arguments
    ///
    /// * `depth` - remaining levels
    ///
    /// # Returns
    ///
    /// A value the optimizer cannot fold away.
    fn deep(depth: u32) -> u64 {
        let pad = std::hint::black_box([depth.to_le_bytes()[0]; 1024]);
        if depth == 0 {
            return u64::from(pad[0]);
        }
        deep(depth - 1) + u64::from(pad[depth as usize % 1024])
    }
    if std::env::var_os(CHILD_ENV).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tests::bench_display::engine_worker_threads_reserve_their_own_stack",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .env("RUST_MIN_STACK", "65536")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "worker stack fixture failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("running 1 test"));
        return;
    }

    let worker = search_thread_builder().spawn(|| deep(512)).unwrap();
    assert!(worker.join().is_ok());
}

/// Verifies that both benchmark outcomes preserve an independent worker's cache sizing.
#[test]
fn bench_preserves_thread_scaled_cache_policy_after_success_and_output_error() {
    struct RefusingWriter;
    impl Write for RefusingWriter {
        fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "fixture refusal"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let run = |output: &mut dyn Write| {
        let mut output = output;
        bench::run_bench(
            &JanusEvaluator::Classical,
            1,
            1,
            capped_alpha_beta_workers,
            &mut output,
        )
        .map(|_| ())
    };
    for threads in [32, 1024] {
        let mut worker = AlphaBeta::with_tt_entries(JanusEvaluator::Classical, MIN_TT_ENTRIES);
        let entries = eval_cache_size_for_threads(threads);
        worker.set_eval_cache_size(entries);
        worker.prepare_search_memory().unwrap();
        for fail_output in [false, true] {
            if fail_output {
                let error = run(&mut RefusingWriter).unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
            } else {
                let mut output = Vec::new();
                run(&mut output).unwrap();
                let text = String::from_utf8(output).unwrap();
                assert!(text.contains("bench signature"), "{text}");
                assert!(text.contains("positions 12"), "{text}");
            }
            worker.prepare_search_memory().unwrap();
            assert_eq!(
                worker.eval_cache_entries(),
                Some(entries),
                "{threads}, {fail_output}"
            );
        }
    }
}

/// Verifies the CNN pool uses its effective single-worker count despite the
/// configured Threads value. The benchmark keeps that policy intact.
#[cfg(feature = "cnn")]
#[test]
#[ignore = "requires JANUS_CNN_MODEL or the repository LC0J fixture"]
fn fixture_model_cnn_bench_preserves_the_effective_one_worker_cache_policy() {
    let model = std::env::var_os("JANUS_CNN_MODEL").map_or_else(
        || {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
                "../../models/leela_112planes-10blocksx128-policyhead80-valuehead32-policy4672-wdl3.bin",
            )
        },
        std::path::PathBuf::from,
    );
    let Some(model) = fixture_or_skip(
        model,
        "set JANUS_CNN_MODEL to the 10x128 LC0J model or place it there",
    ) else {
        return;
    };
    let mut state = EngineState::new();
    state.hash_mb = 1;
    state.search_threads = 32;
    state.active_evaluator = JanusEvaluator::Cnn(Arc::new(Mutex::new(
        CnnModel::load(&model).expect("CNN test model must load"),
    )));
    assert_eq!(state.alpha_beta_threads(), 1);
    let effective = eval_cache_size_for_threads(1);
    let configured = eval_cache_size_for_threads(32);
    assert_ne!(
        effective, configured,
        "the fixture must separate the two counts"
    );
    let mut output = Vec::new();
    state.ensure_alpha_beta(&mut output).unwrap();
    assert_eq!(state.alpha_beta.len(), 1);
    bench::run_bench(
        &state.active_evaluator,
        state.hash_mb,
        1,
        capped_alpha_beta_workers,
        &mut output,
    )
    .unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains("bench signature"), "{text}");
    state.alpha_beta[0].prepare_search_memory().unwrap();
    assert_eq!(state.alpha_beta[0].eval_cache_entries(), Some(effective));
}

/// Used for verifying that refused configuration cannot produce a usable timing
/// or signature from the previous evaluator or search algorithm, even when both
/// comparison arms would otherwise fall back identically.
#[test]
fn bench_refuses_unsatisfied_configuration_without_a_signature() {
    for options in [
        "setoption name Eval value UpstreamNNUE\n",
        "setoption name Eval File value /path/that/does/not/exist.nnue\n",
        "setoption name Eval File value /path/that/does/not/exist.nnue\nsetoption name Eval value UpstreamNNUE\n",
        "setoption name Search value AlphaBet\n",
    ] {
        let script = format!("{options}bench\nisready\nquit\n");
        let text = run_script(&script);
        assert!(text.contains("info string bench refused:"), "{text}");
        assert!(!text.contains("bench signature"), "{text}");
        assert!(!text.contains("bench timing"), "{text}");
        assert!(text.contains("readyok"), "{text}");
    }
}

/// Used for verifying that explicit Classical replacement cancels a failed file
/// request. A rejected game position does not block the benchmark's independent
/// fixed corpus.
#[test]
fn bench_accepts_corrected_configuration_with_a_rejected_game_position() {
    let script = concat!(
        "setoption name Eval File value /path/that/does/not/exist.nnue\n",
        "setoption name Eval value Classical\n",
        "setoption name Hash value 1\n",
        "position invalid\n",
        "bench\n",
    );
    let text = run_script(script);
    assert!(text.contains("invalid command"), "{text}");
    assert!(!text.contains("bench refused:"), "{text}");
    assert_eq!(text.matches("bench signature").count(), 1, "{text}");
    assert_eq!(text.matches("bench timing").count(), 1, "{text}");
    assert!(text.contains("evaluator Classical"), "{text}");
}

/// Used for verifying that the benchmark does not inherit transposition entries
/// from the game.
///
/// Each position gets a freshly built worker, so a `bench` run during a game
/// reports the same numbers it would report at startup. Without that the
/// command would measure the game it was interrupting.
#[test]
fn bench_does_not_change_the_installed_position() {
    let staged = StagedUci::start();
    staged.send(concat!("position startpos moves e2e4 c7c5\n", "bench\n",));
    staged.wait_until(Duration::from_secs(120), |text| {
        text.lines()
            .any(|line| line.starts_with("info string bench timing elapsed_ms "))
    });
    staged.send("d\n");
    let text = staged.finish();

    assert_eq!(text.matches("bench signature").count(), 1, "{text}");
    assert!(
        text.contains(
            "info string d fen rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        ),
        "bench moved the game on; got {text:?}"
    );
}
