//! Regression coverage for the contained AUD-04 UCI repairs.

use super::run_script;
use crate::bench;
use crate::commands::handle_idle_command_with_spawner;
use crate::evaluator::JanusEvaluator;
use crate::options::handle_set_option;
use crate::state::{CoordinatorEvent, EngineState};
use crate::workers::alpha_beta_workers;
use janus_engine::eval_cache_size_for_threads;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[test]
fn worker_pools_admit_their_own_eval_cache_sizes() {
    let mut many = alpha_beta_workers(&JanusEvaluator::Classical, 32, 1, None);
    let mut single = alpha_beta_workers(&JanusEvaluator::Classical, 1, 1, None);
    many[0].prepare_search_memory().unwrap();
    single[0].prepare_search_memory().unwrap();
    assert_eq!(
        many[0].eval_cache_entries(),
        Some(janus_engine::eval_cache_size_for_threads(32))
    );
    assert_eq!(
        single[0].eval_cache_entries(),
        Some(janus_engine::eval_cache_size_for_threads(1))
    );
}

#[test]
fn audit04_syzygy_paths_report_missing_directories_and_empty_registries() {
    let directory = std::env::temp_dir().join(format!("janus-audit04-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let missing = directory.join("missing directory");
    assert!(!missing.exists());
    let mut state = EngineState::new();
    let mut output = Vec::new();
    handle_set_option(
        &mut state,
        "SyzygyPath",
        directory.to_str().unwrap(),
        &mut output,
    )
    .unwrap();
    let installed = state.syzygy.as_ref().unwrap().clone();
    let warning = String::from_utf8(output.clone()).unwrap();
    assert!(
        warning.contains("warning") && warning.contains("no usable WDL"),
        "{warning}"
    );
    output.clear();
    let separator = if cfg!(windows) { ';' } else { ':' };
    for path in [
        missing.display().to_string(),
        format!("{}{separator}{}", directory.display(), missing.display()),
    ] {
        handle_set_option(&mut state, "SyzygyPath", &path, &mut output).unwrap();
        assert!(Arc::ptr_eq(state.syzygy.as_ref().unwrap(), &installed));
    }
    let text = String::from_utf8(output).unwrap();
    assert_eq!(
        text.matches("failed to set SyzygyPath").count(),
        2,
        "{text}"
    );
    assert!(!text.contains("found 0"), "{text}");
    std::fs::remove_dir(&directory).unwrap();
}

#[test]
fn audit04_stalemate_wdl_is_a_certain_draw() {
    let text = run_script("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\ngo depth 5\n");
    assert!(text.contains("score cp 0 wdl 0 1000 0"), "{text}");
    assert!(text.contains("bestmove 0000"), "{text}");
    let live = run_script("position startpos\ngo nodes 1\n");
    assert!(!live.contains("wdl 0 1000 0"), "{live}");
}

#[test]
fn audit04_option_dispatch_requires_every_variant_to_be_named() {
    let source = include_str!("../options.rs");
    let handlers = source
        .split("fn set_spin_option")
        .nth(1)
        .unwrap()
        .split("/// Used for parsing documented evaluator names")
        .next()
        .unwrap();
    assert!(
        !handlers.contains("_ =>"),
        "spin and check dispatch must be exhaustive"
    );
}

#[test]
fn audit04_bench_uses_the_fallible_background_job_boundary() {
    fn refuse(_: &str, _: Box<dyn FnOnce() + Send>) -> io::Result<std::thread::JoinHandle<()>> {
        Err(io::Error::other("audit04 injected refusal"))
    }
    let (sender, _receiver) = std::sync::mpsc::sync_channel(8);
    let mut state = EngineState::new();
    let mut output = Vec::new();
    let job = handle_idle_command_with_spawner(
        crate::protocol::Command::Bench,
        &mut state,
        &sender,
        &mut 1,
        &mut output,
        refuse,
    )
    .unwrap();
    assert!(job.is_none());
    let text = String::from_utf8(output).unwrap();
    assert!(
        text.contains("bench worker could not start: audit04 injected refusal"),
        "{text}"
    );
    assert!(!text.contains("bench signature"), "{text}");
}

#[test]
fn audit04_state_contract_names_the_coordinator_module() {
    let source = include_str!("../state.rs");
    let contract = source.split("use super::").next().unwrap();
    assert!(contract.contains("`coordinator.rs`"), "{contract}");
    assert!(!contract.contains("`main.rs`"), "{contract}");
}

#[test]
fn audit04_cancelled_bench_never_searches_or_fingerprints_partial_work() {
    let stop = AtomicBool::new(true);
    let mut output = Vec::new();
    let result = bench::run_bench_with_stop(
        &JanusEvaluator::Classical,
        1,
        10,
        |_, _, _| panic!("a cancelled bench must not allocate workers"),
        &stop,
        &mut output,
    );
    assert!(matches!(result, Err(ref error) if error.kind() == io::ErrorKind::Interrupted));
    assert!(output.is_empty());
    stop.store(false, Ordering::Relaxed);
    let result = bench::run_bench_with_stop(
        &JanusEvaluator::Classical,
        1,
        10,
        |_, _, _| {
            stop.store(true, Ordering::Relaxed);
            Vec::new()
        },
        &stop,
        &mut output,
    );
    assert!(matches!(result, Err(ref error) if error.kind() == io::ErrorKind::Interrupted));
    assert!(!String::from_utf8(output)
        .unwrap()
        .contains("bench signature"));
}

#[test]
fn audit04_background_bench_preserves_cache_policy_and_live_state() {
    let mut state = EngineState::new();
    state.hash_mb = 1;
    state.search_threads = 32;
    let position = state.position.clone();
    let entries = eval_cache_size_for_threads(32);
    let mut pool = alpha_beta_workers(&state.active_evaluator, 32, 1, None);
    let (sender, receiver) = std::sync::mpsc::sync_channel(8);
    let job = bench::start_bench(&state, sender, 91).unwrap();
    let event = receiver.recv_timeout(Duration::from_secs(120)).unwrap();
    job.handle.join().unwrap();
    let CoordinatorEvent::BenchFinished { job_id, result, .. } = event else {
        panic!("wrong completion")
    };
    assert_eq!(job_id, 91);
    let text = String::from_utf8(result.unwrap()).unwrap();
    assert!(
        text.contains("bench signature") && text.contains("positions 12"),
        "{text}"
    );
    pool[0].prepare_search_memory().unwrap();
    assert_eq!(pool[0].eval_cache_entries(), Some(entries));
    assert_eq!(state.position, position);
    assert!(state.alpha_beta.is_empty());
}
