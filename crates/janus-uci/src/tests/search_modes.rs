//! Search modes end to end: threads, `searchmoves`, MultiPV, draw rules, MCTS and infinite searches.

#[cfg(feature = "bt4")]
use super::option_admission_model_bytes;
use super::{
    assert_root_was_searched, complete_best_moves, count_bestmoves, final_info_and_bestmove,
    info_nodes, run_script, StagedUci, COMPILED_SEARCH_MODES, EVENT_WAIT,
};
use crate::backend::sanitize_uci_text;
#[cfg(feature = "bt4")]
use crate::backend::write_bt4_gpu_threading_note;
#[cfg(feature = "mcts")]
use crate::backend::write_mcts_threading_note;
use crate::bench;
#[cfg(feature = "bt4")]
use crate::cli::run;
#[cfg(feature = "bt4")]
use crate::commands::unsatisfied_option_request;
use crate::commands::{replay_position, resolve_search_moves, SearchMoveRestriction};
#[cfg(feature = "bt4")]
use crate::evaluator::load_evaluator;
#[cfg(any(feature = "bt4", feature = "cnn"))]
use crate::evaluator::EvaluatorKind;
use crate::evaluator::JanusEvaluator;
#[cfg(feature = "mcts")]
use crate::limits::mcts_limits;
use crate::limits::{alpha_beta_limits, deadline_budgets, ponder_state};
use crate::memory::TT_ENTRIES_PER_MB;
#[cfg(any(feature = "bt4", feature = "cnn"))]
use crate::options::handle_set_option;
use crate::parallel::{
    per_worker_limits, search_alpha_beta_parallel, search_alpha_beta_parallel_multi, HelperThreads,
};
#[cfg(feature = "mcts")]
use crate::protocol::Command;
use crate::protocol::{GoOptions, PositionSource, PositionSpec};
#[cfg(any(feature = "bt4", feature = "cnn"))]
use crate::state::EngineState;
use crate::state::SearchMode;
use crate::workers::{alpha_beta_workers, clear_alpha_beta_workers};
#[cfg(feature = "mcts")]
use crate::{protocol, DEFAULT_MOVE_OVERHEAD_MS};
use janus_core::{Move, Position};
#[cfg(feature = "bt4")]
use janus_engine::test_fixtures::env_or_skip;
#[cfg(feature = "cnn")]
use janus_engine::test_fixtures::fixture_or_skip;
#[cfg(feature = "bt4")]
use janus_engine::Bt4Backend;
#[cfg(feature = "mcts")]
use janus_engine::MctsLimits;
use janus_engine::{AlphaBeta, SearchLimits, SearchRequest};
#[cfg(feature = "bt4")]
use std::borrow::Cow;
#[cfg(feature = "bt4")]
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "bt4")]
use std::sync::Arc;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

#[cfg(feature = "bt4")]
use crate::backend::bt4_backend_status;

/// Used for verifying that diagnostic text preserves printable Unicode and
/// replaces ASCII and Unicode controls so external messages cannot inject
/// protocol lines or terminal codes.
#[test]
fn uci_diagnostic_text_cannot_inject_protocol_lines() {
    for (input, expected) in [
        ("", ""),
        ("CPU café 棋", "CPU café 棋"),
        ("GPU\r\nreadyok\tX", "GPU  readyok X"),
        ("\0\u{1b}[31m\u{85}\u{9b}", "  [31m  "),
    ] {
        assert_eq!(sanitize_uci_text(input), expected);
    }
}

/// Used for verifying that loading the pinned BT4 model with the CPU
/// backend reports resolved status only when the selection changes.
///
/// Ignored by default; requires `JANUS_BT4_MODEL` to point at the pinned
/// BT4J v2 model.
#[cfg(feature = "bt4")]
#[test]
#[ignore = "requires JANUS_BT4_MODEL and the pinned BT4J v2 model"]
fn fixture_model_bt4_cpu_backend_reports_resolved_status_with_repository_model() {
    let Some(path) = env_or_skip("JANUS_BT4_MODEL", "set it to the pinned BT4J v2 model") else {
        return;
    };
    let input = format!(
        "uci\nsetoption name Eval File value {path}\nsetoption name BT4 Device value 1\nsetoption name BT4 Backend value cpu\nsetoption name BT4 Device value 01\nquit\n"
    );
    let text = run_script(&input);
    assert!(
        text.contains("info string BT4 backend requested CPU active CPU device 0 name "),
        "{text}"
    );
    assert_eq!(
        text.matches("info string BT4 backend requested CPU active CPU device 1 name ")
            .count(),
        1,
        "{text}"
    );
    assert!(!text.contains("info string failed to set BT4"), "{text}");
    assert!(!text.contains("info string BT4 backend fallback"), "{text}");
}

/// Used for verifying that with a broken `OpenCL` helper the Auto backend
/// falls back to CPU with an observable fallback diagnostic, and that a
/// failed explicit switch to Nvidia reports the failure while retaining the
/// previous BT4 selection.
///
/// Ignored by default; requires `JANUS_BT4_MODEL` to point at the pinned
/// BT4J v2 model. Temporarily overrides `JANUS_BT4_OPENCL_HELPER` and
/// restores it before asserting.
#[cfg(feature = "bt4")]
#[test]
#[ignore = "requires JANUS_BT4_MODEL and the pinned BT4J v2 model"]
fn fixture_model_bt4_auto_fallback_and_failed_explicit_reload_are_observable() {
    let Some(path) = env_or_skip("JANUS_BT4_MODEL", "set it to the pinned BT4J v2 model") else {
        return;
    };
    let previous_helper = std::env::var_os("JANUS_BT4_OPENCL_HELPER");
    std::env::set_var(
        "JANUS_BT4_OPENCL_HELPER",
        "/path/that/cannot/be/a/janus-bt4-opencl-helper",
    );
    let input = format!(
        "uci\nsetoption name BT4 Backend value Auto\nsetoption name BT4 Device value 0\nsetoption name Eval File value {path}\nsetoption name BT4 Backend value Nvidia\nsetoption name Eval value Classical\nsetoption name Eval value BT4\nquit\n"
    );
    let mut output = Vec::new();
    let result = run(Cursor::new(input.into_bytes()), &mut output);
    if let Some(previous_helper) = previous_helper {
        std::env::set_var("JANUS_BT4_OPENCL_HELPER", previous_helper);
    } else {
        std::env::remove_var("JANUS_BT4_OPENCL_HELPER");
    }
    result.unwrap();

    let text = String::from_utf8(output).unwrap();
    let retained_status =
        "info string BT4 backend requested Auto active CPU device 0 name <none>\n";
    assert!(text.matches(retained_status).count() >= 2, "{text}");
    assert!(text.contains("info string BT4 backend fallback "), "{text}");
    assert!(
        text.contains("info string failed to set BT4 Backend to Nvidia:")
            && text.contains("previous BT4 selection retained"),
        "{text}"
    );
}

/// Repeated CPU selections and changes to the recorded CPU device preserve
/// the cached network, even if the file has since been replaced by another
/// model family. The supplied fixture itself stays untouched.
#[cfg(feature = "bt4")]
#[test]
#[ignore = "requires JANUS_BT4_MODEL and the pinned BT4J v2 model"]
fn fixture_model_bt4_cpu_options_keep_resident_model_when_source_is_replaced() {
    let Some(source) = env_or_skip("JANUS_BT4_MODEL", "set it to the pinned BT4J v2 model") else {
        return;
    };
    let path = std::env::temp_dir().join(format!(
        "janus-bt4-reload-family-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::copy(source, &path).unwrap();
    let evaluator = load_evaluator(path.to_str().unwrap(), Bt4Backend::Cpu, 0, 1)
        .unwrap()
        .evaluator;
    std::fs::write(&path, option_admission_model_bytes()).unwrap();

    let mut failures = Vec::new();
    for active in [false, true] {
        let mut state = EngineState::new();
        let mut output = Vec::new();
        handle_set_option(&mut state, "Hash", "1", &mut output).unwrap();
        state.loaded_evaluator = Some(evaluator.clone());
        state.loaded_evaluator_path = Some(path.to_str().unwrap().to_owned());
        handle_set_option(
            &mut state,
            "Eval",
            if active { "BT4" } else { "Classical" },
            &mut output,
        )
        .unwrap();
        let previous_kind = state.active_evaluator.kind();
        let previous_mode = state.search_mode;
        let previous_selection = state.requested_evaluator;
        let previous_refusal = unsatisfied_option_request(&state).map(Cow::into_owned);
        for (option, value, device, changed) in [
            ("BT4 Backend", "cpu", 0, false),
            ("BT4 Device", "1", 1, true),
            ("BT4 Device", "01", 1, false),
            ("BT4 Device", "0", 0, true),
        ] {
            output.clear();
            handle_set_option(&mut state, option, value, &mut output).unwrap();
            let text = std::str::from_utf8(&output).unwrap();
            let retained = matches!(
                (&state.loaded_evaluator, &evaluator),
                (Some(JanusEvaluator::Bt4(cached)), JanusEvaluator::Bt4(original))
                    if Arc::ptr_eq(cached, original)
            );
            let status_matches = if changed {
                text.contains(&format!(
                    "BT4 backend requested CPU active CPU device {device}"
                ))
            } else {
                text.is_empty()
            };
            let preserved = retained
                && state.bt4_backend == Bt4Backend::Cpu
                && state.bt4_device == device
                && state.active_evaluator.kind() == previous_kind
                && state.search_mode == previous_mode
                && state.requested_evaluator == previous_selection
                && bt4_backend_status(&evaluator).unwrap().device_index() == device
                && state.loaded_evaluator_path.as_deref() == path.to_str()
                && unsatisfied_option_request(&state).map(Cow::into_owned) == previous_refusal
                && status_matches;
            if !preserved {
                failures.push(format!("active={active}, {option}={value}: {text}"));
            }
        }
    }
    std::fs::remove_file(path).unwrap();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Used for verifying that `write_mcts_threading_note` and
/// `write_bt4_gpu_threading_note` emit family-specific diagnostics: plain
/// single-threaded MCTS, CNN and BT4 inference thread counts, and the
/// device-managed `OpenCL` wording with the CPU fallback thread count.
#[cfg(feature = "mcts")]
#[test]
fn mcts_threads_diagnostic_distinguishes_neural_inference_families() {
    let mut output = Vec::new();
    write_mcts_threading_note(None, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "info string Threads applies to AlphaBeta; MCTS is single-threaded\n"
    );

    #[cfg(feature = "cnn")]
    {
        let mut output = Vec::new();
        write_mcts_threading_note(
            Some((EvaluatorKind::Cnn, janus_engine::MAX_CNN_INFERENCE_THREADS)),
            &mut output,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            format!(
                "info string MCTS tree search is single-threaded; CNN uses {} inference threads\n",
                janus_engine::MAX_CNN_INFERENCE_THREADS
            )
        );
    }

    #[cfg(feature = "bt4")]
    {
        let mut output = Vec::new();
        write_mcts_threading_note(
            Some((EvaluatorKind::Bt4, janus_engine::MAX_BT4_INFERENCE_THREADS)),
            &mut output,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            format!(
                "info string MCTS tree search is single-threaded; BT4 uses {} inference threads\n",
                janus_engine::MAX_BT4_INFERENCE_THREADS
            )
        );
    }

    #[cfg(feature = "bt4")]
    {
        let mut output = Vec::new();
        write_bt4_gpu_threading_note(Bt4Backend::Intel, 4, &mut output).unwrap();
        assert_eq!(
        String::from_utf8(output).unwrap(),
        "info string MCTS tree search is single-threaded; Intel OpenCL inference is device-managed; Threads 4 configures CPU fallback\n"
    );
    }
}

/// The two policy/value families accept only MCTS.
#[cfg(any(feature = "bt4", feature = "cnn"))]
#[test]
fn policy_value_evaluators_are_explicitly_mcts_only() {
    let assert_mcts_only = |kind: EvaluatorKind| {
        assert!(kind.supports_search(SearchMode::Mcts));
        assert!(!kind.supports_search(SearchMode::AlphaBeta));
    };
    #[cfg(feature = "bt4")]
    assert_mcts_only(EvaluatorKind::Bt4);
    #[cfg(feature = "cnn")]
    assert_mcts_only(EvaluatorKind::Cnn);
}

/// Used for verifying that setting `Threads` while MCTS is the selected
/// search mode reports the single-threaded MCTS diagnostic instead of an
/// `AlphaBeta` thread-cap message.
#[cfg(feature = "mcts")]
#[test]
fn threads_option_reports_the_selected_mcts_mode() {
    let text =
        run_script("setoption name Search value MCTS\nsetoption name Threads value 4\nquit\n");
    assert!(text.contains("info string Threads applies to AlphaBeta; MCTS is single-threaded"));
    assert!(!text.contains("AlphaBeta search is capped"));
}

/// Used for verifying transposition-table sharing across alpha-beta
/// workers: a single worker owns a private full-size table, multiple
/// workers share one full-size table with a common generation counter, and
/// clearing the workers resets that shared generation.
#[test]
fn threads_share_one_full_hash_allocation_and_generation() {
    let evaluator = JanusEvaluator::Classical;
    let local = alpha_beta_workers(&evaluator, 1, 1, None);
    assert_eq!(local.len(), 1);
    assert!(!local[0].uses_shared_transposition_table());
    assert_eq!(local[0].transposition_entries(), TT_ENTRIES_PER_MB);

    let mut shared = alpha_beta_workers(&evaluator, 2, 1, None);
    assert!(shared
        .iter()
        .all(AlphaBeta::uses_shared_transposition_table));
    assert!(shared
        .iter()
        .all(|worker| worker.transposition_entries() == TT_ENTRIES_PER_MB));
    assert_eq!(shared[0].advance_shared_generation(), Some(1));
    assert_eq!(shared[1].advance_shared_generation(), Some(2));
    clear_alpha_beta_workers(&mut shared, 2);
    assert_eq!(shared[1].advance_shared_generation(), Some(1));
}

/// Used for proving a shared-table pool reset also forgets the helper's
/// private learned state, matching an unused helper on its next search.
#[test]
fn clearing_a_shared_pool_resets_helper_search_state() {
    let position = Position::start();
    let limits = SearchLimits::depth(4);
    let mut used = alpha_beta_workers(&JanusEvaluator::Classical, 2, 1, None);
    used[1].search(&position, limits.clone()).unwrap();
    clear_alpha_beta_workers(&mut used, 2);
    let actual = used[1].search(&position, limits.clone()).unwrap();
    let mut fresh = alpha_beta_workers(&JanusEvaluator::Classical, 2, 1, None);
    let expected = fresh[1].search(&position, limits).unwrap();
    assert_eq!(actual.score, expected.score);
    assert_eq!(actual.best_move, expected.best_move);
    assert_eq!(actual.depth, expected.depth);
    assert_eq!(actual.principal_variation, expected.principal_variation);
    assert_eq!(actual.nodes, expected.nodes);
}

/// Used for verifying that `go searchmoves` restricts a two-thread
/// alpha-beta search to the requested root move, including when the move is
/// listed more than once.
#[test]
fn searchmoves_restricts_parallel_alpha_beta_to_requested_roots() {
    let text = run_script("setoption name Threads value 2\nposition startpos\ngo searchmoves e2e4 e2e4 nodes 512\nquit\n");
    assert!(text.contains("bestmove e2e4"), "{text}");
}

/// Used for verifying that castle aliases deduplicate to one root move, and
/// that a castle with a promotion suffix is not a legal move: it is ignored
/// beside a legal entry and refused when it is the only one (JAN-UCI-029).
#[test]
fn chess960_searchmoves_ignores_promotion_suffixed_castles() {
    let position = Position::from_fen_in_variant("4k3/8/8/8/8/8/8/R1K4R w HA - 0 1", true).unwrap();
    let canonical: Move = "c1h1".parse().unwrap();
    for requested in [["c1g1", "c1h1"], ["c1h1", "c1g1"]] {
        assert_eq!(
            resolve_search_moves(&position, &requested.map(str::to_owned)).unwrap(),
            SearchMoveRestriction {
                moves: Some(vec![canonical]),
                ignored: Vec::new(),
            }
        );
    }
    for malformed in ["c1g1q", "c1g1n", "c1h1q", "c1h1n"] {
        let requested = ["c1h1".to_owned(), malformed.to_owned()];
        assert_eq!(
            resolve_search_moves(&position, &requested).unwrap(),
            SearchMoveRestriction {
                moves: Some(vec![canonical]),
                ignored: vec![malformed],
            }
        );
        assert_eq!(
            resolve_search_moves(&position, &[malformed.to_owned()]),
            Err(format!("no legal move in this position among {malformed}"))
        );
    }
}

/// Used for pinning JAN-UCI-029: entries that are not legal at the root are
/// named once and left out, and the search runs on the legal ones instead of
/// answering `bestmove 0000`.
#[test]
fn searchmoves_ignores_illegal_entries_and_searches_the_legal_ones() {
    let (info, best) =
        final_info_and_bestmove("position startpos\ngo depth 3 searchmoves e2e5 d2d4 zz99 d2d4\n");
    assert!(best.starts_with("d2d4"), "{best}");
    assert!(info.contains(" pv d2d4"), "{info}");
    let staged = StagedUci::start();
    staged.send("position startpos\ngo depth 1 searchmoves e2e5 g1f3 zz99\n");
    let text = staged.wait_until(Duration::from_secs(120), |text| {
        complete_best_moves(text).count() == 1
    });
    staged.finish();
    let notes: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("info string searchmoves"))
        .collect();
    assert_eq!(
        notes,
        ["info string searchmoves ignores moves not legal in this position: e2e5 zz99"],
        "{text}"
    );
    assert!(!text.contains("invalid searchmoves"), "{text}");
    assert_eq!(
        complete_best_moves(&text).collect::<Vec<_>>(),
        ["g1f3"],
        "{text}"
    );
}

/// Used for pinning JAN-UCI-029: `MultiPV` above the number of `searchmoves`
/// reports one line per whitelisted move, numbered from 1, and no more.
#[test]
fn multi_pv_above_the_searchmoves_count_reports_each_move_once() {
    let staged = StagedUci::start();
    staged.send(
        "setoption name MultiPV value 5\nposition startpos\ngo depth 4 searchmoves e2e4 d2d4\n",
    );
    let text = staged.wait_until(Duration::from_secs(120), |text| {
        complete_best_moves(text).count() == 1
    });
    staged.finish();
    let final_depth: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("info depth 4 ") && line.contains(" pv "))
        .collect();
    assert_eq!(final_depth.len(), 2, "{text}");
    let mut roots = Vec::new();
    for (index, line) in final_depth.iter().enumerate() {
        assert!(line.contains(&format!(" multipv {} ", index + 1)), "{text}");
        let root = line
            .split_once(" pv ")
            .and_then(|(_, pv)| pv.split_whitespace().next())
            .expect("each MultiPV line has a PV");
        roots.push(root);
    }
    roots.sort_unstable();
    assert_eq!(roots, ["d2d4", "e2e4"], "{text}");
}

/// Used for verifying that MCTS honors `go searchmoves`, emits exactly one
/// bestmove, and does not claim searchmoves is AlphaBeta-only.
///
/// This also required `MultiPV > 1` to be **declined** with an "MCTS uses 1"
/// diagnostic. `INFRA-20260914-640` implemented it instead: `MctsResult`
/// carries root moves ranked by proof, visits, value and prior, which is what
/// `MultiPV` needs, and declining an option the engine advertises is a wart
/// rather than a design. The diagnostic is gone and its absence is asserted
/// here so it cannot come back silently; the ranked lines themselves are
/// checked in `scripts/uci_process_smoke.py`, which drives a real process and
/// so can let a search finish.
#[cfg(feature = "mcts")]
#[test]
fn searchmoves_restricts_mcts_and_keeps_single_pv_semantics() {
    let text = run_script("setoption name Search value MCTS\nsetoption name MultiPV value 3\nposition startpos\ngo searchmoves e2e4 e2e4 nodes 8\nquit\n");
    assert!(!text.contains("MCTS uses 1"), "{text}");
    assert!(text.contains("bestmove e2e4"), "{text}");
    assert!(
        !text.contains("searchmoves is currently supported only by AlphaBeta"),
        "{text}"
    );
    assert_eq!(count_bestmoves(&text), 1);
}

/// Used for pinning `JAN-UCI-06`: at `Threads` 4 every report counts the
/// helpers' nodes, not only the main worker's, for one line and for ranked
/// `MultiPV` batches, which the pool relays through separate observers.
///
/// Reported nodes never decrease, and the main worker's last completed batch,
/// printed just before the pool's final aggregate, already carries at least
/// half of the final total. Counting the main worker alone it carried roughly
/// a quarter, so a GUI showed about a quarter of the pool's speed.
#[test]
fn threaded_reports_count_the_helpers_nodes() {
    for multi_pv in [1, 2] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Threads value 4\nsetoption name MultiPV value {multi_pv}\nposition startpos\ngo depth 9\n"
        ));
        let text = staged.wait_until(Duration::from_secs(120), |text| count_bestmoves(text) == 1);
        staged.finish();
        let every_report: Vec<u64> = text.lines().filter_map(info_nodes).collect();
        assert!(
            every_report.windows(2).all(|pair| pair[0] <= pair[1]),
            "{text}"
        );
        // One line per completed batch: progress lines carry no `multipv`.
        let batches: Vec<u64> = text
            .lines()
            .filter(|line| line.contains(" multipv 1 "))
            .filter_map(info_nodes)
            .collect();
        assert!(batches.len() >= 3, "{text}");
        let final_nodes = batches[batches.len() - 1];
        let last_depth = batches[batches.len() - 2];
        assert!(last_depth.saturating_mul(2) >= final_nodes, "{text}");
    }
}

/// Used for verifying that `MultiPV` 3 composes with two threads and a
/// three-move `searchmoves` whitelist: the final info batch numbers
/// `multipv` 1..3 with distinct whitelisted roots and the single bestmove
/// matches the `multipv 1` line.
#[test]
fn multi_pv_composes_with_threads_and_searchmoves() {
    let staged = StagedUci::start();
    staged.send("setoption name Threads value 2\nsetoption name MultiPV value 3\nposition startpos\ngo searchmoves e2e4 d2d4 g1f3 nodes 512\n");
    let text = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("bestmove ") && text.ends_with('\n')
    });
    staged.finish();
    let lines: Vec<&str> = text.lines().collect();
    let best_index = lines
        .iter()
        .position(|line| line.starts_with("bestmove "))
        .expect("search emits a bestmove");
    let final_batch = &lines[best_index - 3..best_index];
    let allowed = ["e2e4", "d2d4", "g1f3"];
    let mut roots = Vec::new();
    for (index, line) in final_batch.iter().enumerate() {
        assert!(line.contains(&format!(" multipv {} ", index + 1)), "{text}");
        let root = line
            .split_once(" pv ")
            .and_then(|(_, pv)| pv.split_whitespace().next())
            .expect("each final MultiPV line has a PV");
        assert!(allowed.contains(&root), "{text}");
        assert!(!roots.contains(&root), "{text}");
        roots.push(root);
    }
    // The line now carries a `ponder` token (`FIX-20260914-649`), so the
    // move is compared rather than the whole line.
    assert!(
        lines[best_index].starts_with(&format!("bestmove {}", roots[0])),
        "{text}"
    );
    assert_eq!(count_bestmoves(&text), 1);
}

/// Used for verifying what immediately precedes the single bestmove of
/// one-node and terminal-position searches.
///
/// A terminal position's verdict is real, so it ends on a final `info depth`
/// line with `multipv 1`. One node cannot finish depth 1, so that search ends
/// on the `info string` naming its move unsearched, and prints no `info
/// depth` line with a placeholder score (JAN-UCI-007).
#[test]
fn tiny_node_and_terminal_searches_emit_final_info_before_bestmove() {
    for (input, final_info) in [
        (
            "position startpos\ngo nodes 1\nquit\n",
            "info string search stopped before depth 1 completed",
        ),
        (
            "position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\ngo nodes 1\nquit\n",
            "info depth ",
        ),
    ] {
        let text = run_script(input);
        let lines: Vec<&str> = text.lines().collect();
        let best_index = lines
            .iter()
            .position(|line| line.starts_with("bestmove "))
            .unwrap();
        assert!(best_index > 0, "{text}");
        assert!(lines[best_index - 1].starts_with(final_info), "{text}");
        if final_info == "info depth " {
            assert!(lines[best_index - 1].contains(" multipv 1 "), "{text}");
        } else {
            assert!(!text.contains("info depth "), "{text}");
        }
        assert_eq!(count_bestmoves(&text), 1, "{text}");
    }
}

/// Used for verifying that a `searchmoves` list with no legal entry fails
/// with a diagnostic and a `bestmove 0000` reply instead of silently starting
/// an unrestricted search.
#[test]
fn invalid_searchmoves_fails_without_starting_an_unrestricted_search() {
    let text = run_script("position startpos\ngo searchmoves e7e5 nodes 32\nquit\n");
    assert!(text.contains("info string invalid searchmoves:"), "{text}");
    assert_eq!(
        text.lines()
            .filter(|line| line.starts_with("bestmove "))
            .collect::<Vec<_>>(),
        ["bestmove 0000"]
    );
}

/// Used for verifying that a `position` command with an illegal move in its
/// history emits a diagnostic and leaves the current position usable, so a
/// following `go` still produces a bestmove.
#[test]
fn invalid_position_does_not_replace_the_current_one() {
    let text = run_script("position startpos moves e2e5\ngo nodes 1\nquit\n");
    assert!(text.contains("info string invalid position:"));
    assert!(text.contains("bestmove "));
}

/// Used for proving non-ASCII move text is rejected without unwinding the UCI
/// process and that later synchronization and valid commands remain usable.
#[test]
fn non_ascii_move_text_is_a_recoverable_protocol_error() {
    let text = run_script(
        "position startpos moves aé4\nisready\nposition startpos moves e2e4\ngo nodes 1\nquit\n"
            .as_bytes(),
    );
    assert!(text.contains("info string invalid position: invalid UCI move: aé4"));
    assert_eq!(text.lines().filter(|line| *line == "readyok").count(), 1);
    assert!(text.contains("bestmove "));
}

/// Used for verifying that unreachable promoted material is rejected before
/// it can overflow fixed move scratch and that the shell remains usable.
#[test]
fn oversized_fen_army_is_rejected_without_aborting_the_shell() {
    let text = run_script("position fen krQQQQQQ/rrQ4Q/QQ5Q/Q6Q/Q3Q2Q/Q6Q/Q6Q/1QQQQQQK w - - 0 1\nisready\ngo nodes 1\nquit\n");
    assert!(text.contains("info string invalid position:"), "{text}");
    assert!(text.contains("27 white pieces; limit is 16"), "{text}");
    assert!(text.contains("readyok"), "{text}");
    assert!(text.contains("bestmove "), "{text}");
}

/// An occupied en-passant origin stays a strict error, but UCI clears the target
/// and searches the requested board for either side.
#[test]
fn occupied_en_passant_source_is_repaired_without_replacing_pieces() {
    for fen in [
        "k7/4r3/8/3Pp3/8/8/8/7K w - e6 0 1",
        "7k/8/8/8/4P3/8/4R3/K7 b - e3 0 1",
    ] {
        assert_eq!(
            Position::from_fen(fen).unwrap_err().to_string(),
            "en-passant pawn source is occupied"
        );
        let expected = fen.replace(" e6 ", " - ").replace(" e3 ", " - ");
        let staged = StagedUci::start();
        staged.send(format!("position fen {fen}\nd\nisready\ngo nodes 1\n"));
        staged.wait_until(Duration::from_secs(60), |text| count_bestmoves(text) == 1);
        let text = staged.finish();
        assert_eq!(
            text.matches("info string repaired FEN: uncapturable en-passant square ")
                .count(),
            1,
            "{text}"
        );
        assert_eq!(text.lines().filter(|line| *line == "readyok").count(), 1);
        let bestmove = text
            .lines()
            .find_map(|line| line.strip_prefix("bestmove "))
            .expect("the go must still be answered");
        assert!(
            text.contains(&format!("info string d fen {expected}\n")),
            "{text}"
        );
        assert!(
            Position::from_fen(&expected)
                .unwrap()
                .parse_uci_move(bestmove)
                .is_ok(),
            "{text}"
        );
        assert!(!text.contains("invalid position"), "{text}");
    }
}

/// Used for verifying that `replay_position` returns every intermediate
/// position from the start position through the final one, with repetition
/// keys matching `Position::key` for all positions before the last.
#[test]
fn replay_retains_real_positions_for_temporal_evaluation() {
    let spec = PositionSpec {
        source: PositionSource::StartPos,
        moves: vec!["e2e4".to_owned(), "e7e5".to_owned()],
    };
    let (current, keys, positions) = replay_position(&spec, false, &mut Vec::new()).unwrap();

    assert_eq!(positions.len(), 3);
    assert_eq!(positions.first(), Some(&Position::start()));
    assert_eq!(positions.last(), Some(&current));
    assert_eq!(
        keys,
        positions[..positions.len() - 1]
            .iter()
            .map(Position::key)
            .collect::<Vec<_>>()
    );
}

/// Used for verifying that alpha-beta consults the `position` move history
/// for threefold repetition: without history the knight sortie scores
/// nonzero, while after a knight shuffle it repeats a position for the third
/// time and collapses the final score to the zero draw score.
///
/// The repetition is one ply below the root, restricted to that move by
/// `searchmoves`, because the root itself is never adjudicated (JAN-UCI-006).
#[test]
fn alpha_beta_uses_position_move_history_for_threefold() {
    let staged = StagedUci::start();
    staged.send("setoption name Threads value 2\nposition fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 8 5\ngo depth 2 searchmoves g1f3\n");
    staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 1);
    staged.send("position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8\ngo depth 2 searchmoves g1f3\n");
    let text = staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 2);
    staged.finish();

    let lines: Vec<&str> = text.lines().collect();
    let best_indices: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| line.starts_with("bestmove ").then_some(index))
        .collect();
    let final_score = |best_index: usize| {
        lines[best_index - 1]
            .split_once(" score cp ")
            .and_then(|(_, suffix)| suffix.split_whitespace().next())
            .and_then(|score| score.parse::<i32>().ok())
            .expect("final info contains a centipawn score")
    };
    assert_ne!(final_score(best_indices[0]), 0, "{text}");
    assert_eq!(final_score(best_indices[1]), 0, "{text}");
}

/// Used for pinning JAN-UCI-006: a root that is already a threefold is
/// searched in both search modes.
///
/// A threefold must be claimed, so a bot that keeps playing still needs the
/// engine's best move. Before the fix this transcript answered `bestmove
/// a2a3` with one alpha-beta node per iteration and no `pv`, and MCTS spent
/// no simulation at all.
#[test]
fn a_root_already_drawn_by_threefold_is_searched() {
    let moves = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8";
    for &mode in COMPILED_SEARCH_MODES {
        let (go, min_nodes) = if mode == "AlphaBeta" {
            ("go depth 8", 1_000)
        } else {
            ("go nodes 400", 400)
        };
        let (info, best) = final_info_and_bestmove(&format!(
            "setoption name Search value {mode}\nposition startpos moves {moves}\n{go}\n"
        ));
        assert_root_was_searched(mode, &info, &best, min_nodes);
        if mode == "AlphaBeta" {
            assert!(info.starts_with("info depth 8 "), "{info}");
        }
    }
}

/// Used for pinning JAN-UCI-006: a root whose halfmove clock has already
/// reached one hundred is searched in both search modes.
///
/// A fifty-move draw must be claimed too. Every reply keeps the clock
/// running, so each child is a draw and the score is zero, but the root
/// still has to be searched and answer with its own line.
#[test]
fn a_root_already_drawn_by_the_fifty_move_rule_is_searched() {
    let fen = "8/8/8/4k3/8/8/4K3/4Q3 w - - 100 80";
    for &mode in COMPILED_SEARCH_MODES {
        let (go, min_nodes) = if mode == "AlphaBeta" {
            ("go depth 6", 20)
        } else {
            ("go nodes 400", 1)
        };
        let (info, best) = final_info_and_bestmove(&format!(
            "setoption name Search value {mode}\nposition fen {fen}\n{go}\n"
        ));
        assert_root_was_searched(mode, &info, &best, min_nodes);
        assert!(info.contains(" score cp 0 "), "{mode}: {info}");
        if mode == "AlphaBeta" {
            assert!(info.starts_with("info depth 6 "), "{info}");
        }
    }
}

/// Used for pinning JAN-UCI-006 for dead material: a root that no sequence of
/// moves can ever mate is searched in both search modes and scored as a draw.
///
/// Bare kings, a lone knight or bishop, and bishops that all stand on one
/// square colour are dead. A queen against a bare king is the control: the
/// same transcript there must not report a draw.
#[test]
fn a_root_with_insufficient_material_is_searched_and_scored_as_a_draw() {
    let dead = [
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/3BK3 w - - 0 1",
        "4k3/8/8/8/8/8/8/3NK3 w - - 0 1",
        "4k3/8/8/8/8/8/8/2B1K1b1 w - - 0 1",
    ];
    for &mode in COMPILED_SEARCH_MODES {
        let go = if mode == "AlphaBeta" {
            "go depth 6"
        } else {
            "go nodes 400"
        };
        for fen in dead {
            let (info, best) = final_info_and_bestmove(&format!(
                "setoption name Search value {mode}\nsetoption name Eval value Classical\nposition fen {fen}\n{go}\n"
            ));
            assert_root_was_searched(&format!("{mode} {fen}"), &info, &best, 1);
            assert!(info.contains(" score cp 0 "), "{mode} {fen}: {info}");
        }
        let (info, _) = final_info_and_bestmove(&format!(
            "setoption name Search value {mode}\nsetoption name Eval value Classical\nposition fen 4k3/8/8/8/8/8/8/Q3K3 w - - 0 1\n{go}\n"
        ));
        assert!(!info.contains(" score cp 0 "), "{mode} control: {info}");
    }
}

/// Used for pinning that the `moves` list, not just the FEN, decides whether
/// the root is drawn: the halfmove clock and the material are those of the
/// position after the last move.
///
/// Two quiet moves carry a clock of 97 to 99 and of 98 to 100, which draw the
/// root (at 99 every reply reaches one hundred), while the same moves from a
/// clock of 80 leave a won queen ending. A pawn move
/// resets the clock, so a clock of 99 followed by `e7e6` is not a draw, and
/// the same clock followed by a king move is. A capture that leaves bare
/// kings is a dead root.
#[test]
fn the_move_list_decides_whether_the_root_is_drawn() {
    let cases = [
        (
            "4k3/8/8/8/8/8/8/Q3K3 w - - 97 80",
            "a1a2 e8d8",
            "the clock reaches ninety-nine, so every reply makes one hundred",
            true,
        ),
        (
            "4k3/8/8/8/8/8/8/Q3K3 w - - 98 80",
            "a1a2 e8d8",
            "the clock reaches one hundred",
            true,
        ),
        (
            "4k3/8/8/8/8/8/8/Q3K3 w - - 80 80",
            "a1a2 e8d8",
            "the clock stays far from one hundred",
            false,
        ),
        (
            "4k3/4p3/8/8/8/8/8/Q3K3 b - - 99 80",
            "e7e6 a1a2",
            "a pawn move resets the clock",
            false,
        ),
        (
            "4k3/4p3/8/8/8/8/8/Q3K3 b - - 99 80",
            "e8d8 a1a2",
            "king moves run the clock past one hundred",
            true,
        ),
        (
            "4k3/8/8/8/8/5N2/3r4/4K3 w - - 0 1",
            "f3d2",
            "the capture leaves bare kings",
            true,
        ),
    ];
    for (fen, moves, why, drawn) in cases {
        let (info, best) = final_info_and_bestmove(&format!(
            "setoption name Eval value Classical\nposition fen {fen} moves {moves}\ngo depth 6\n"
        ));
        assert_root_was_searched(why, &info, &best, 1);
        assert_eq!(info.contains(" score cp 0 "), drawn, "{why}: {info}");
    }
}

/// Used for pinning that a draw reached inside the search is scored as a
/// draw: white is a rook down, but capturing the rook leaves a lone knight
/// against a bare king, and the score must be exactly zero.
///
/// The capture can be made with the knight or the king; both end the game as
/// dead material. A positive score here would mean the search kept playing
/// the knight ending as if it could win.
#[test]
fn a_capture_into_dead_material_inside_the_search_scores_zero() {
    let (info, best) = final_info_and_bestmove(
        "setoption name Eval value Classical\nposition fen 4k3/8/8/8/8/5N2/3r4/4K3 w - - 0 1\ngo depth 8\n",
    );
    assert_root_was_searched("capture the rook", &info, &best, 1);
    assert!(info.contains(" score cp 0 "), "{info}");
    let best_move = best.split_whitespace().next().unwrap_or_default();
    assert!(["f3d2", "e1d2"].contains(&best_move), "{best}");
}

/// Used for pinning that checkmate outranks the fifty-move rule: a mate
/// delivered by the move that makes the halfmove clock one hundred, and one
/// from a root whose clock already reads one hundred, are still reported as
/// mates in one.
///
/// A draw verdict that ran before the mate test would answer `score cp 0`
/// for the queen move that ends the game.
#[test]
fn a_mate_on_the_hundredth_ply_is_still_a_win() {
    for clock in [99, 100] {
        let (info, best) = final_info_and_bestmove(&format!(
            "setoption name Eval value Classical\nposition fen 7k/8/5K2/8/8/8/8/6Q1 w - - {clock} 80\ngo depth 6\n"
        ));
        assert!(info.contains(" score mate 1 "), "clock {clock}: {info}");
        assert!(best.starts_with("g1g7"), "clock {clock}: {best}");
    }
}

/// Used for verifying that MCTS mode emits `info depth` output and returns
/// a legal bestmove for a small node-limited search.
#[cfg(feature = "mcts")]
#[test]
fn mcts_mode_returns_a_legal_move_and_info() {
    let staged = StagedUci::start();
    staged.send("setoption name Search value MCTS\nposition startpos\ngo nodes 8\n");
    staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 1);
    let text = staged.finish();
    assert!(text.contains("info depth "));
    assert!(text.contains(" nodes 8 "), "{text}");
    let best = text
        .lines()
        .find_map(|line| line.strip_prefix("bestmove "))
        .unwrap();
    // Since FIX-20260914-649 a completed search may append `ponder <move>`;
    // whether it does depends on how far the search got before `quit`, which
    // varies with load, so only the move itself is parsed.
    let best = best.split_whitespace().next().unwrap();
    let best = best.split(' ').next().unwrap();
    assert!(Position::start().parse_uci_move(best).is_ok(), "{text}");
}

/// Used for verifying the `mcts_limits` mapping: a zero movetime becomes a
/// one-millisecond floor, of which the overhead leaves a quarter, node caps and
/// movetime combine with the overhead taken out, a zero clock with
/// overhead already deducted yields a zero time budget, and a bare `go`
/// leaves simulations effectively unbounded.
#[cfg(feature = "mcts")]
#[test]
fn mcts_limit_mapping_combines_caps_and_time_controls() {
    let position = Position::start();

    let timed = GoOptions {
        move_time_ms: Some(0),
        ..GoOptions::default()
    };
    assert_eq!(
        mcts_limits(&timed, &position, DEFAULT_MOVE_OVERHEAD_MS),
        MctsLimits::simulations(u64::MAX).with_time(Duration::from_micros(250))
    );

    let combined = GoOptions {
        depth: Some(9),
        nodes: Some(37),
        move_time_ms: Some(25),
        ..GoOptions::default()
    };
    assert_eq!(
        mcts_limits(&combined, &position, DEFAULT_MOVE_OVERHEAD_MS),
        MctsLimits::simulations(37).with_time(Duration::from_millis(15))
    );

    let clocked = GoOptions {
        white_time_ms: Some(0),
        white_increment_ms: Some(500),
        ..GoOptions::default()
    };
    assert_eq!(
        mcts_limits(&clocked, &position, 0),
        MctsLimits::simulations(u64::MAX).with_time(Duration::ZERO)
    );
    assert_eq!(
        mcts_limits(&GoOptions::default(), &position, DEFAULT_MOVE_OVERHEAD_MS),
        MctsLimits::simulations(u64::MAX)
    );
}

/// Used for verifying that `deadline_budgets` derives soft and hard
/// budgets from the clock for `AlphaBeta`, omits the soft budget for MCTS,
/// and yields no deadline at all for an infinite ponder.
///
/// The soft figure is **24.75 ms, not 23**, and the difference is the point of
/// `STR-20260918-802`. A 1,000 ms clock over the default moves-to-go gives a
/// 33 ms soft target, and the `Move Overhead` taken out of it is capped at a
/// quarter of that target — `min(10, 8.25)` — so the search keeps 24.75 ms
/// rather than 23. The **hard** budget is unchanged at 122 ms, because the cap
/// deliberately does not apply there: the hard deadline is what prevents a
/// flag and still pays the overhead in full.
#[test]
fn ponder_deadlines_preserve_each_search_modes_clock_contract() {
    let position = Position::start();
    let options = GoOptions {
        ponder: true,
        white_time_ms: Some(1_000),
        white_increment_ms: Some(0),
        ..GoOptions::default()
    };
    assert_eq!(
        deadline_budgets(
            &options,
            &position,
            10,
            janus_engine::CLOCK_MOVES_TO_GO,
            SearchMode::AlphaBeta,
        ),
        Some((
            Some(Duration::from_micros(24_750)),
            Duration::from_millis(122)
        ))
    );
    #[cfg(feature = "mcts")]
    assert_eq!(
        deadline_budgets(
            &options,
            &position,
            10,
            janus_engine::CLOCK_MOVES_TO_GO,
            SearchMode::Mcts,
        ),
        Some((None, Duration::from_micros(24_750)))
    );

    let infinite = GoOptions {
        infinite: true,
        move_time_ms: Some(1),
        ..options
    };
    assert_eq!(
        deadline_budgets(
            &infinite,
            &position,
            0,
            janus_engine::CLOCK_MOVES_TO_GO,
            SearchMode::AlphaBeta,
        ),
        None
    );
}

/// Used for verifying that no clocked deadline, in either search mode,
/// reaches past the remaining clock less `Move Overhead`.
///
/// MCTS runs its soft allocation as its deadline, and since `STR-20260918-802`
/// that target pays at most a quarter of itself in overhead. On the last move
/// before a control, `go wtime 1000 movestogo 1` plans 800 ms; a 500 ms
/// overhead took only 200 ms of it, so the deadline kept 600 ms and the move,
/// with the latency the overhead stands for, arrived 100 ms after the flag. A
/// 600 ms clock with a one-second increment kept 360 ms under a 300 ms
/// overhead the same way. Both are now capped at the hard budget less the
/// whole overhead, 300 ms and 180 ms, as alpha-beta's hard deadline is, while
/// the default 10 ms on a one-second clock keeps the 24.75 ms the quarter cap
/// gives. The sweep checks the bound for both modes, and that the MCTS ponder
/// deadline inherits it, over clocks, increments, control distances and
/// overheads.
#[cfg(feature = "mcts")]
#[test]
fn clocked_deadlines_stay_inside_the_clock_less_move_overhead() {
    let position = Position::start();
    let clock = |remaining: u64, increment: u64, moves_to_go: Option<u32>| GoOptions {
        white_time_ms: Some(remaining),
        black_time_ms: Some(remaining),
        white_increment_ms: Some(increment),
        black_increment_ms: Some(increment),
        moves_to_go,
        ..GoOptions::default()
    };
    for (remaining, increment, moves_to_go, overhead, deadline_micros) in [
        (1_000, 0, Some(1), 500, 300_000),
        (600, 1_000, None, 300, 180_000),
        (1_000, 0, None, 10, 24_750),
    ] {
        let options = clock(remaining, increment, moves_to_go);
        assert_eq!(
            mcts_limits(&options, &position, overhead).hard_time,
            Some(Duration::from_micros(deadline_micros)),
            "{remaining}+{increment} movestogo {moves_to_go:?} overhead {overhead}"
        );
    }
    for remaining in [0, 1, 49, 50, 51, 100, 250, 600, 1_000, 10_000, 60_000] {
        for increment in [0, 10, 100, 1_000, 10_000] {
            for moves_to_go in [None, Some(1), Some(2), Some(3)] {
                for overhead in [0, 10, 100, 300, 500, 1_000, 5_000] {
                    let label = format!(
                        "{remaining}+{increment} movestogo {moves_to_go:?} overhead {overhead}"
                    );
                    let options = clock(remaining, increment, moves_to_go);
                    let bound = Duration::from_millis(remaining.saturating_sub(overhead));
                    let mcts = mcts_limits(&options, &position, overhead).hard_time;
                    let hard = alpha_beta_limits(
                        &options,
                        &position,
                        overhead,
                        janus_engine::CLOCK_MOVES_TO_GO,
                    )
                    .hard_time;
                    assert!(mcts.is_some(), "{label}");
                    assert!(mcts <= hard, "{label}: MCTS {mcts:?} above {hard:?}");
                    assert!(hard <= Some(bound), "{label}: {hard:?} above {bound:?}");
                    let ponder = ponder_state(
                        &GoOptions {
                            ponder: true,
                            ..options
                        },
                        &position,
                        overhead,
                        janus_engine::CLOCK_MOVES_TO_GO,
                        SearchMode::Mcts,
                    );
                    assert_eq!(
                        ponder.deadline.map(|deadline| deadline.hard_time),
                        mcts,
                        "{label}"
                    );
                }
            }
        }
    }
}

/// Used for verifying that an MCTS `go` whose whole clock `Move Overhead`
/// already consumes still answers exactly one legal move.
///
/// The deadline is the hard budget less the whole overhead, and the hard budget
/// never exceeds the clock, so at the default 10 ms overhead a 5 ms or 10 ms
/// clock leaves a deadline of exactly zero, an increment included. A zero
/// deadline stops the search before its first simulation, so the reply is the
/// zero-simulation fallback, which must still be a legal root move rather than
/// the null move. The test first pins the zero deadline on the limit mapping,
/// then sends the same `go` through the session.
#[cfg(feature = "mcts")]
#[test]
fn an_mcts_clock_within_move_overhead_still_answers_a_legal_move() {
    for command in [
        "go wtime 5 btime 5",
        "go wtime 10 btime 10",
        "go wtime 5 btime 5 winc 1000 binc 1000",
    ] {
        let Some(Command::Go(options)) = protocol::parse(command).unwrap() else {
            panic!("{command:?} must parse as a go");
        };
        assert_eq!(
            mcts_limits(&options, &Position::start(), DEFAULT_MOVE_OVERHEAD_MS).hard_time,
            Some(Duration::ZERO),
            "{command:?}"
        );

        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Search value MCTS\nposition startpos\n{command}\n"
        ));
        staged.wait_until(EVENT_WAIT, |text| {
            complete_best_moves(text).next().is_some()
        });
        let text = staged.finish();

        assert!(
            !text.contains("info string invalid command"),
            "{command:?} was refused; got {text:?}"
        );
        assert_eq!(count_bestmoves(&text), 1, "{command:?}; got {text:?}");
        let best = complete_best_moves(&text)
            .next()
            .and_then(|reply| reply.split_whitespace().next())
            .unwrap();
        assert_ne!(
            best, "0000",
            "{command:?} answered with the null move; got {text:?}"
        );
        let position = Position::start();
        let played = position.parse_uci_move(best).unwrap();
        assert!(
            position.legal_moves().contains(&played),
            "{command:?}; got {text:?}"
        );
    }
}

/// Used for verifying that the configured alpha-beta planning horizon must
/// survive the ponder transition, with an explicit `movestogo` still taking
/// precedence. MCTS retains its own ordinary clock convention regardless of
/// this option.
#[test]
fn ponder_clock_budgets_match_ordinary_search_for_configured_horizons() {
    for black_to_move in [false, true] {
        let mut position = Position::start();
        if black_to_move {
            let mv = position.parse_uci_move("e2e4").unwrap();
            position.make_move(mv).unwrap();
        }
        for fallback in [5, 30, 200] {
            for moves_to_go in [None, Some(12)] {
                let mut options = GoOptions {
                    white_time_ms: Some(30_000),
                    black_time_ms: Some(45_000),
                    white_increment_ms: Some(0),
                    black_increment_ms: Some(130),
                    moves_to_go,
                    ..GoOptions::default()
                };
                let ordinary = alpha_beta_limits(&options, &position, 10, fallback);
                #[cfg(feature = "mcts")]
                let ordinary_mcts = mcts_limits(&options, &position, 10);
                options.ponder = true;
                let ponder = ponder_state(&options, &position, 10, fallback, SearchMode::AlphaBeta);
                let deadline = ponder.deadline.unwrap();
                assert_eq!(
                    (deadline.soft_time, Some(deadline.hard_time)),
                    (ordinary.soft_time, ordinary.hard_time),
                    "black={black_to_move}, fallback={fallback}, movestogo={moves_to_go:?}"
                );
                assert!(ponder.bounded_after_hit);
                assert!(!deadline.clock.is_active());
                #[cfg(feature = "mcts")]
                {
                    let ponder = ponder_state(&options, &position, 10, fallback, SearchMode::Mcts);
                    let deadline = ponder.deadline.unwrap();
                    assert_eq!(deadline.soft_time, None);
                    assert_eq!(Some(deadline.hard_time), ordinary_mcts.hard_time);
                }
            }
        }
    }
}

/// Used for verifying that `movestogo 0` is read as no `movestogo`, as
/// Stockfish reads it: alpha-beta plans on the configured `Clock Moves To Go`
/// horizon and MCTS on its own, for ordinary and ponder searches alike. Read
/// as one move, `go wtime 60000 movestogo 0` planned 48 s, four fifths of the
/// clock, for a single move; at the default horizon it now plans 8 s less
/// `Move Overhead`.
#[test]
fn movestogo_zero_plans_on_the_configured_horizon() {
    let position = Position::start();
    let clock = |moves_to_go: Option<u32>| GoOptions {
        white_time_ms: Some(60_000),
        black_time_ms: Some(60_000),
        moves_to_go,
        ..GoOptions::default()
    };
    for fallback in [5, 30, 200] {
        let absent = alpha_beta_limits(&clock(None), &position, 10, fallback);
        let zero = alpha_beta_limits(&clock(Some(0)), &position, 10, fallback);
        assert_eq!(
            (zero.soft_time, zero.hard_time),
            (absent.soft_time, absent.hard_time),
            "fallback {fallback}"
        );
        let ponder = ponder_state(
            &GoOptions {
                ponder: true,
                ..clock(Some(0))
            },
            &position,
            10,
            fallback,
            SearchMode::AlphaBeta,
        );
        let deadline = ponder.deadline.unwrap();
        assert_eq!(
            (deadline.soft_time, Some(deadline.hard_time)),
            (absent.soft_time, absent.hard_time),
            "fallback {fallback}"
        );
    }
    let horizon = janus_engine::CLOCK_MOVES_TO_GO;
    let one_move = alpha_beta_limits(&clock(Some(1)), &position, 10, horizon);
    let zero = alpha_beta_limits(&clock(Some(0)), &position, 10, horizon);
    assert_eq!(one_move.hard_time, Some(Duration::from_millis(47_990)));
    assert_eq!(zero.hard_time, Some(Duration::from_millis(7_990)));
    #[cfg(feature = "mcts")]
    {
        let absent = mcts_limits(&clock(None), &position, 10).hard_time;
        let zero = mcts_limits(&clock(Some(0)), &position, 10).hard_time;
        assert_eq!(zero, absent);
        let ponder = ponder_state(
            &GoOptions {
                ponder: true,
                ..clock(Some(0))
            },
            &position,
            10,
            horizon,
            SearchMode::Mcts,
        );
        assert_eq!(ponder.deadline.map(|deadline| deadline.hard_time), absent);
    }
}

/// Used for verifying that `per_worker_limits` splits a node budget across
/// workers with the remainder on the first worker, leaves an absent budget
/// at zero, and that a parallel search under the split stays within the
/// total node budget while returning a legal move.
#[test]
fn node_limits_are_partitioned_across_search_workers() {
    let limits = SearchLimits::depth(8).with_nodes(101);
    assert_eq!(per_worker_limits(limits.clone(), 0, 1).max_nodes, 101);
    assert_eq!(per_worker_limits(limits.clone(), 0, 4).max_nodes, 26);
    assert_eq!(per_worker_limits(limits.clone(), 1, 4).max_nodes, 25);
    assert_eq!(per_worker_limits(limits.clone(), 3, 4).max_nodes, 25);
    assert_eq!(per_worker_limits(SearchLimits::depth(8), 0, 4).max_nodes, 0);

    let position = Position::start();
    let stop = AtomicBool::new(false);
    let mut workers = alpha_beta_workers(&JanusEvaluator::Classical, 4, 1, None);
    let mut helpers = HelperThreads::default();
    assert!(helpers.admit(workers.len()).is_none());
    let request = SearchRequest::new(&position, limits, &stop);
    let outcome = search_alpha_beta_parallel(&mut workers, &helpers, &request, |_| {});
    assert_eq!(outcome.helper_workspace_refusals, 0);
    let result = outcome.result.unwrap();
    assert!(result.nodes <= 101);
    assert!(position.legal_moves().contains(&result.best_move.unwrap()));
}

/// A tiny explicit budget may leave a legal move without a searched score.
#[test]
fn tiny_node_budget_with_several_workers_reports_no_depth_zero_line() {
    for multi_pv in [1, 2] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Eval value Classical\nsetoption name Threads value 4\nsetoption name MultiPV value {multi_pv}\nposition startpos\ngo nodes 2\n"
        ));
        staged.wait_until(EVENT_WAIT, |text| complete_best_moves(text).count() == 1);
        let text = staged.finish();
        assert!(!text.contains("info depth 0 "), "{text}");
        assert!(text.contains("the move is unsearched"), "{text}");
        let best = complete_best_moves(&text)
            .next()
            .and_then(|line| line.split_whitespace().next())
            .unwrap();
        assert!(Position::start().parse_uci_move(best).is_ok(), "{text}");
    }
}

/// Configuring helpers preserves enough leader nodes for the first iteration.
#[test]
fn small_node_budget_keeps_a_searched_move_at_four_threads() {
    for (threads, nodes) in [(4, 76), (8, 100)] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Eval value Classical\nsetoption name Threads value {threads}\nposition startpos\ngo nodes {nodes}\n"
        ));
        staged.wait_until(EVENT_WAIT, |text| complete_best_moves(text).count() == 1);
        let text = staged.finish();
        let info = text
            .lines()
            .rev()
            .find(|line| line.starts_with("info depth "))
            .unwrap_or_else(|| panic!("no searched line: {text}"));
        assert!(info.starts_with("info depth 1 "), "{text}");
        assert!(info_nodes(info).unwrap() <= nodes, "{text}");
        let best = complete_best_moves(&text)
            .next()
            .and_then(|line| line.split_whitespace().next())
            .unwrap();
        assert!(Position::start().parse_uci_move(best).is_ok(), "{text}");
        assert!(!text.contains("the move is unsearched"), "{text}");
    }
}

/// Both aggregate observers suppress fallbacks when helpers actually run.
#[test]
fn parallel_search_stopped_before_depth_one_does_not_report_a_score() {
    // This root has 48 legal moves, more than the leader's 32 nodes can search.
    let position = Position::from_fen(bench::BENCH_POSITIONS[1]).unwrap();
    let stop = AtomicBool::new(false);
    let mut workers = alpha_beta_workers(&JanusEvaluator::Classical, 2, 1, None);
    assert_eq!(workers.len(), 2);
    let mut helpers = HelperThreads::default();
    assert!(helpers.admit(workers.len()).is_none());
    let limits = SearchLimits::depth(2).with_nodes(64);
    let mut request = SearchRequest::new(&position, limits, &stop);

    // The budget keeps both workers active. Exercise both observation paths
    // before the final wire emission.
    request.multi_pv = 2;
    let outcome = search_alpha_beta_parallel_multi(&mut workers, &helpers, &request, |info| {
        panic!("unsearched MultiPV report: {info:?}")
    });
    assert_eq!(outcome.helper_workspace_refusals, 0);
    assert_eq!(outcome.result.unwrap()[0].depth, 0);

    request.multi_pv = 1;
    let outcome = search_alpha_beta_parallel(&mut workers, &helpers, &request, |info| {
        panic!("unsearched single-PV report: {info:?}")
    });
    assert_eq!(outcome.helper_workspace_refusals, 0);
    assert_eq!(outcome.result.unwrap().depth, 0);
}

/// Used for verifying the stop race of the shared-table search: a coordinator
/// `stop` raised at an arbitrary moment, including before the first node, must
/// still return a legal best move (none only in the corpus's stalemate) from
/// every worker count, and the join of the main worker and its helpers must
/// complete promptly afterwards.
///
/// The race is seeded rather than random so a failure replays: each of 100
/// iterations per worker count takes the next bench position and a stop delay
/// of 0-15 ms from a fixed xorshift stream. One pool per worker count is
/// reused across iterations, as a game reuses its pool, so a stop that leaves
/// stale shared-table or helper state would surface on a later iteration.
#[test]
fn parallel_search_answers_legally_and_joins_promptly_after_a_stop_at_any_moment() {
    const ITERATIONS: usize = 100;
    const JOIN_BUDGET: Duration = Duration::from_secs(2);
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_delay_micros = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % 15_000
    };
    let positions: Vec<Position> = bench::BENCH_POSITIONS
        .iter()
        .map(|fen| Position::from_fen(fen).unwrap())
        .collect();
    let limits = SearchLimits::depth(40);
    for threads in [2, 4, 8] {
        let mut workers = alpha_beta_workers(&JanusEvaluator::Classical, threads, 8, None);
        assert_eq!(workers.len(), threads, "the pool must not be memory-capped");
        let mut helpers = HelperThreads::default();
        assert!(helpers.admit(threads).is_none());
        for iteration in 0..ITERATIONS {
            let position = &positions[iteration % positions.len()];
            let delay = Duration::from_micros(next_delay_micros());
            let stop = AtomicBool::new(false);
            let raised_at = Mutex::new(None);
            let (outcome, returned_at) = thread::scope(|scope| {
                scope.spawn(|| {
                    thread::sleep(delay);
                    *raised_at.lock().unwrap() = Some(Instant::now());
                    stop.store(true, Ordering::SeqCst);
                });
                let request = SearchRequest::new(position, limits.clone(), &stop);
                let outcome = search_alpha_beta_parallel(&mut workers, &helpers, &request, |_| {});
                (outcome, Instant::now())
            });
            let context = format!(
                "threads={threads}, iteration={iteration}, delay={delay:?}, fen={}",
                position.to_fen()
            );
            assert_eq!(outcome.helper_workspace_refusals, 0, "{context}");
            let result = outcome
                .result
                .unwrap_or_else(|error| panic!("{error:?}: {context}"));
            // The corpus holds one stalemate, whose only correct answer is none.
            let legal = position.legal_moves();
            match result.best_move {
                Some(best) => assert!(legal.contains(&best), "{context}"),
                None => assert!(legal.is_empty(), "no best move: {context}"),
            }
            let raised = raised_at.lock().unwrap().expect("the stop was raised");
            // A search that finished before the stop was raised joined in no time.
            let join = returned_at.saturating_duration_since(raised);
            assert!(
                join < JOIN_BUDGET,
                "joined {join:?} after the stop: {context}"
            );
        }
    }
}

/// Used for verifying that MCTS with an exhausted clock labels an unsearched
/// move and still answers with the legal `searchmoves` root instead of stalling
/// or returning a null move.
#[cfg(feature = "mcts")]
#[test]
fn mcts_zero_clock_returns_a_legal_move_without_simulations() {
    let text = run_script("setoption name Search value MCTS\nposition startpos\ngo searchmoves e2e4 wtime 0 btime 1000\nquit\n");
    assert!(text.contains("the move is unsearched"), "{text}");
    assert!(
        !text.lines().any(|line| line.starts_with("info depth ")),
        "{text}"
    );
    let best = text
        .lines()
        .find_map(|line| line.strip_prefix("bestmove "))
        .unwrap();
    assert_eq!(best, "e2e4");
}

/// Used for verifying that an infinite alpha-beta search keeps answering
/// `isready` with `readyok`, honors `stop`, and emits exactly one bestmove
/// before `quit`.
#[test]
fn infinite_alpha_beta_accepts_ready_stop_and_quit() {
    let text = run_script("position startpos\ngo infinite\nisready\nstop\nquit\n");
    assert!(text.contains("readyok\n"));
    assert_eq!(count_bestmoves(&text), 1);
}

fn has_search_progress(text: &str) -> bool {
    text.lines()
        .any(|line| info_nodes(line).is_some_and(|nodes| nodes > 0))
}

/// Used for verifying that a bare `go` runs alpha-beta without any limit,
/// producing progress info but no bestmove until `stop` releases exactly
/// one bestmove.
#[test]
fn bare_go_is_unbounded_for_alpha_beta_until_stop() {
    let staged = StagedUci::start();
    staged.send("position startpos\ngo\nisready\n");
    let before_stop = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("readyok\n") && has_search_progress(text)
    });
    assert!(!before_stop.contains("bestmove "), "{before_stop}");

    staged.send("stop\n");
    staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove "));
    assert_eq!(count_bestmoves(&staged.finish()), 1);
}

/// Used for verifying that a bare `go` runs MCTS without a work or time limit,
/// producing progress info but no bestmove until `stop` releases exactly one
/// bestmove.
#[cfg(feature = "mcts")]
#[test]
fn bare_go_is_unbounded_for_mcts_until_stop() {
    let staged = StagedUci::start();
    staged.send("setoption name Search value MCTS\nposition startpos\ngo\nisready\n");
    let before_stop = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("readyok\n") && has_search_progress(text)
    });
    assert!(!before_stop.contains("bestmove "), "{before_stop}");

    staged.send("stop\n");
    staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove "));
    assert_eq!(count_bestmoves(&staged.finish()), 1);
}

/// Used for verifying that an infinite MCTS search restricted by
/// `searchmoves` reports progress, withholds its bestmove until `stop`, and
/// then answers exactly once with the whitelisted root.
#[cfg(feature = "mcts")]
#[test]
fn mcts_searchmoves_composes_with_infinite_stop() {
    let staged = StagedUci::start();
    staged.send("setoption name Search value MCTS\nposition startpos\ngo searchmoves e2e4 infinite\nisready\n");
    let before_stop = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("readyok\n") && has_search_progress(text)
    });
    assert!(!before_stop.contains("bestmove "), "{before_stop}");

    staged.send("stop\n");
    let after_stop = staged.wait_until(EVENT_WAIT, |text| {
        text.contains("bestmove e2e4") && count_bestmoves(text) == 1
    });
    assert_eq!(count_bestmoves(&after_stop), 1, "{after_stop}");
    staged.finish();
}

/// Used for verifying that `isready` behind a queued option change,
/// position, and second `go` waits until the first search has released its
/// bestmove, while the newly started search keeps running uncancelled.
#[test]
fn isready_waits_for_queued_state_but_does_not_cancel_the_new_search() {
    let staged = StagedUci::start();
    staged.send("position startpos\ngo infinite\nsetoption name Threads value 2\nposition startpos moves e2e4\ngo infinite\nisready\n");
    let text = staged.wait_until(Duration::from_secs(3), |text| text.contains("readyok\n"));
    let lines: Vec<&str> = text.lines().collect();
    let ready = lines.iter().position(|line| *line == "readyok").unwrap();
    let best: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| line.starts_with("bestmove ").then_some(index))
        .collect();
    assert_eq!(best.len(), 1, "{text}");
    assert!(best[0] < ready, "{text}");

    staged.send("stop\n");
    staged.wait_until(EVENT_WAIT, |text| count_bestmoves(text) == 2);
    staged.finish();
}

/// Used for verifying that an infinite MCTS search terminates cleanly on
/// `stop` followed by `quit`, emitting exactly one bestmove.
#[cfg(feature = "mcts")]
#[test]
fn infinite_mcts_accepts_stop_and_quit() {
    let text = run_script(
        "setoption name Search value MCTS\nposition startpos\ngo infinite\nstop\nquit\n",
    );
    assert_eq!(count_bestmoves(&text), 1);
}

/// Used for verifying that an infinite MCTS search reports nonzero node
/// progress before `stop` while withholding its bestmove, then emits it
/// exactly once.
#[cfg(feature = "mcts")]
#[test]
fn infinite_mcts_reports_progress_before_stop() {
    let staged = StagedUci::start();
    staged.send("setoption name Search value MCTS\nposition startpos\ngo infinite\n");
    let before_stop = staged.wait_until(EVENT_WAIT, has_search_progress);
    assert!(!before_stop.contains("bestmove "), "{before_stop}");

    staged.send("stop\nquit\n");
    staged.handle.join().unwrap().unwrap();
    let text = staged.output.text();
    assert_eq!(count_bestmoves(&text), 1, "{text}");
}

/// Used for verifying that an infinite alpha-beta search finding a forced
/// mate still withholds its bestmove until `stop`, honoring the UCI
/// infinite contract, and then releases it exactly once.
#[test]
fn naturally_completed_infinite_mate_waits_for_stop() {
    let staged = StagedUci::start();
    staged.send("position fen 7k/8/5KQ1/8/8/8/8/8 w - - 0 1\ngo infinite\n");
    let before_stop = staged.wait_until(EVENT_WAIT, |text| {
        text.lines().any(|line| line.starts_with("info depth 1 "))
    });
    assert!(!before_stop.contains("bestmove "), "{before_stop}");

    staged.send("stop\n");
    staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove "));
    let text = staged.finish();
    assert_eq!(count_bestmoves(&text), 1, "{text}");
}

/// Used for verifying that an infinite MCTS search on an already-terminal
/// position completes its work but withholds the bestmove until `stop`,
/// then releases it exactly once.
#[cfg(feature = "mcts")]
#[test]
fn naturally_completed_infinite_mcts_terminal_waits_for_stop() {
    let staged = StagedUci::start();
    staged.send("setoption name Search value MCTS\nposition fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\ngo infinite\n");
    let before_stop = staged.wait_until(EVENT_WAIT, |text| {
        text.lines().any(|line| line.starts_with("info depth 0 "))
    });
    assert!(!before_stop.contains("bestmove "), "{before_stop}");

    staged.send("stop\nquit\n");
    staged.handle.join().unwrap().unwrap();
    let text = staged.output.text();
    assert_eq!(count_bestmoves(&text), 1, "{text}");
}

/// Used for verifying that bare `go` searches which finish naturally — an
/// alpha-beta forced mate and an MCTS terminal position — hold their
/// bestmove until `stop` and release it exactly once.
#[test]
fn naturally_completed_bare_go_roots_release_once_on_stop() {
    for &mode in COMPILED_SEARCH_MODES {
        let (fen, expected_depth) = if mode == "AlphaBeta" {
            ("7k/8/5KQ1/8/8/8/8/8 w - - 0 1", "info depth 1 ")
        } else {
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "info depth 0 ")
        };
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Search value {mode}\nposition fen {fen}\ngo\n"
        ));
        let before_stop = staged.wait_until(EVENT_WAIT, |text| {
            text.lines().any(|line| line.starts_with(expected_depth))
        });
        assert!(!before_stop.contains("bestmove "), "{before_stop}");

        staged.send("stop\n");
        staged.wait_until(EVENT_WAIT, |text| text.contains("bestmove "));
        let text = staged.finish();
        assert_eq!(count_bestmoves(&text), 1, "{text}");
    }
}

/// Loading a CNN through UCI installs MCTS and refuses an alpha-beta bench.
#[cfg(feature = "cnn")]
#[test]
#[ignore = "requires JANUS_CNN_MODEL or the repository LC0J fixture"]
fn fixture_model_cnn_installs_mcts_and_refuses_alpha_beta() {
    let model = std::env::var_os("JANUS_CNN_MODEL").map_or_else(
        || {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
                "../../models/leela_112planes-10blocksx128-policyhead80-valuehead32-policy4672-wdl3.bin",
            )
        },
        std::path::PathBuf::from,
    );
    let Some(model) = fixture_or_skip(model, "set JANUS_CNN_MODEL to the 10x128 LC0J fixture")
    else {
        return;
    };
    let mut state = EngineState::new();
    let mut output = Vec::new();
    handle_set_option(
        &mut state,
        "Eval File",
        model.to_str().unwrap(),
        &mut output,
    )
    .unwrap();
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::Cnn);
    assert_eq!(state.search_mode, SearchMode::Mcts);
    handle_set_option(&mut state, "Search", "AlphaBeta", &mut output).unwrap();
    assert_eq!(state.search_mode, SearchMode::Mcts);
    let text = run_script(format!(
        "setoption name Eval File value {}\nbench\nisready\nquit\n",
        model.display()
    ));
    assert!(
        text.contains("bench refused: CNN evaluation requires MCTS"),
        "{text}"
    );
    assert!(text.contains("readyok"), "{text}");
    assert!(!text.contains("bench signature"), "{text}");
}
