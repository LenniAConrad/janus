//! `setoption` refusals and the `Eval` and `Eval File` request matrix.

#[cfg(not(feature = "mcts"))]
use super::count_bestmoves;
use super::{
    apply_position, assert_eval_auto_load_orders, complete_best_moves,
    option_admission_model_bytes, repository_network, run_script, write_option_admission_model,
    StagedUci,
};
use crate::backend::install_evaluator;
use crate::commands::{handle_idle_command, unsatisfied_option_request};
use crate::coordinator::coordinator_channel;
use crate::evaluator::{EvaluatorKind, EvaluatorSelection, JanusEvaluator};
use crate::options::{handle_set_option, parse_evaluator_selection};
use crate::protocol::{Command, PositionSource, PositionSpec};
use crate::report::write_uci_identity;
use crate::state::{EngineState, SearchMode};
use crate::workers::alpha_beta_workers;
use crate::{COORDINATOR_QUEUE_CAPACITY, MAX_HASH_MB, MAX_MULTI_PV, MAX_SEARCH_THREADS};
use janus_core::Position;
use janus_engine::test_fixtures::{env_or_skip, fixture_or_skip};
#[cfg(feature = "bt4")]
use janus_engine::Bt4Backend;
#[cfg(feature = "mcts")]
use janus_engine::DEFAULT_MCTS_TREE_NODE_LIMIT;
use janus_engine::{CompactNnue, SearchLimits};
use std::sync::Arc;
use std::time::Duration;

#[cfg(janus_uci_tuning)]
include!("../tuning/tests.rs");

/// The shipped UCI surface keeps the experimental controls out of both
/// discovery and option dispatch.
#[cfg(not(janus_uci_tuning))]
#[test]
fn tuning_options_require_an_opt_in_build() {
    let text = run_script(
        "uci\nsetoption name Clock Moves To Go value 41\n\
         setoption name Falling Eval Percent value 25\n\
         setoption name Root Fail High Reduction value 4\nquit\n",
    );
    for name in [
        "Clock Moves To Go",
        "Falling Eval Percent",
        "Root Fail High Reduction",
    ] {
        assert!(
            !text.contains(&format!("option name {name} type ")),
            "{text}"
        );
        assert!(
            text.contains(&format!("info string unknown option: {name}\n")),
            "{text}"
        );
    }
}

/// Existing controllers may use the compatibility spellings in direct UCI
/// commands. Those requests retain the same meaning as their canonical values.
#[test]
fn documented_option_aliases_keep_their_meaning() {
    for (alias, canonical) in [
        ("compact-nnue", "CompactNNUE"),
        ("upstream-nnue", "UpstreamNNUE"),
        ("sf19-nnue", "SF19NNUE"),
        ("sF19", "SF19NNUE"),
        ("small-nnue", "SMALLNNUE"),
        ("sMaLl", "SMALLNNUE"),
    ] {
        assert_eq!(
            parse_evaluator_selection(alias),
            Some(parse_evaluator_selection(canonical).unwrap())
        );
    }
    let mut state = EngineState::new();
    let mut output = Vec::new();
    for alias in ["aB", "Alpha-Beta"] {
        handle_set_option(&mut state, "Search", "invalid", &mut output).unwrap();
        assert!(state.option_failures.search.is_some());
        handle_set_option(&mut state, "Search", alias, &mut output).unwrap();
        assert!(state.option_failures.search.is_none());
        assert_eq!(state.search_mode, SearchMode::AlphaBeta);
    }
    #[cfg(feature = "mcts")]
    {
        handle_set_option(&mut state, "Search", "pUcT", &mut output).unwrap();
        assert!(state.option_failures.search.is_none());
        assert_eq!(state.search_mode, SearchMode::Mcts);
    }
}

/// Used for exercising bounded reader backpressure over a burst larger than
/// the channel while retaining the final `quit` command and clean shutdown.
#[test]
fn coordinator_burst_backpressure_preserves_quit() {
    let mut script = String::new();
    for _ in 0..COORDINATOR_QUEUE_CAPACITY * 4 {
        script.push_str("debug off\n");
    }
    script.push_str("quit\n");
    assert_eq!(
        run_script(&script).matches("info string debug off").count(),
        COORDINATOR_QUEUE_CAPACITY * 4
    );
}

/// Used for verifying the full UCI handshake: engine identification, the
/// advertised option list, `uciok`/`readyok` ordering, `MultiPV` info output,
/// and a legal bestmove for the played position.
#[test]
fn shell_handshakes_and_returns_a_legal_move() {
    let text = run_script("uci\nisready\nposition startpos moves e2e4 e7e5\ngo nodes 1\nquit\n");
    assert!(text.contains("id name Janus\n"));
    let eval = text
        .lines()
        .find(|line| line.starts_with("option name Eval type"))
        .unwrap();
    let mut expected = String::from(
        "option name Eval type combo default Auto var Auto var Classical var CompactNNUE \
         var UpstreamNNUE var SF19NNUE var SMALLNNUE",
    );
    if cfg!(feature = "cnn") {
        expected.push_str(" var CNN");
    }
    if cfg!(feature = "bt4") {
        expected.push_str(" var BT4");
    }
    assert_eq!(eval, expected);
    assert_eq!(
        text.contains("option name BT4 Backend type combo default CPU var Auto var CPU var Nvidia var AMD var Intel\n"),
        cfg!(feature = "bt4"),
    );
    assert_eq!(
        text.contains("option name BT4 Device type spin default 0 min 0 max 15\n"),
        cfg!(feature = "bt4"),
    );
    assert!(text.contains(&format!(
        "option name Threads type spin default 1 min 1 max {MAX_SEARCH_THREADS}\n"
    )));
    #[cfg(feature = "mcts")]
    assert!(text.contains(&format!(
        "option name MCTS Tree Nodes type spin default {DEFAULT_MCTS_TREE_NODE_LIMIT} min 219 max {DEFAULT_MCTS_TREE_NODE_LIMIT}\n"
    )));
    assert!(text.contains(&format!(
        "option name MultiPV type spin default 1 min 1 max {MAX_MULTI_PV}\n"
    )));
    assert!(text.contains("option name Ponder type check default false\n"));
    assert!(text.contains("uciok\nreadyok\n"));
    // One node cannot finish depth 1, so the reply is the unsearched move
    // and is labelled as such (JAN-UCI-007).
    assert!(text.contains("info string search stopped before depth 1 completed"));
    let best = text
        .lines()
        .find_map(|line| line.strip_prefix("bestmove "))
        .unwrap();
    let position = apply_position(&PositionSpec {
        source: PositionSource::StartPos,
        moves: vec!["e2e4".to_owned(), "e7e5".to_owned()],
    })
    .unwrap();
    assert!(position.parse_uci_move(best).is_ok());
}

/// Used for verifying that `Threads 2` is accepted without a diagnostic and
/// that the parallel alpha-beta search still returns a legal bestmove.
#[test]
fn threads_option_runs_parallel_alpha_beta_and_returns_a_legal_move() {
    let text =
        run_script("uci\nsetoption name Threads value 2\nposition startpos\ngo nodes 512\nquit\n");
    assert!(!text.contains("invalid Threads"));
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

/// Used for verifying that an out-of-range `Threads` value is rejected with
/// an `info string` diagnostic naming the accepted 1..16 range.
#[test]
fn threads_option_rejects_out_of_range_values() {
    let text = run_script("setoption name Threads value 0\nquit\n");
    assert!(text.contains(&format!(
        "info string invalid Threads value: 0 (expected 1..={MAX_SEARCH_THREADS})"
    )));
}

/// Used for reading every advertised option of one `type` back out of the
/// `uci` handshake, so a test can probe exactly what the engine claims.
///
/// # Arguments
///
/// * `kind` - the option type word, `spin` or `check`
///
/// # Returns
///
/// One `(name, fields)` pair per advertised option, where `fields` is the text
/// after `type <kind> default `.
fn advertised_options(kind: &str) -> Vec<(String, String)> {
    let mut handshake = Vec::new();
    write_uci_identity(&mut handshake, true).unwrap();
    let handshake = String::from_utf8(handshake).unwrap();
    let marker = format!(" type {kind} default ");
    handshake
        .lines()
        .filter_map(|line| line.strip_prefix("option name "))
        .filter_map(|rest| rest.split_once(&marker))
        .map(|(name, fields)| (name.to_owned(), fields.to_owned()))
        .collect()
}

/// Used for verifying that every advertised spin option enforces exactly the
/// `min` and `max` the handshake states: both bounds are accepted silently, one
/// step below `min` and one step above `max` are refused with the diagnostic
/// that quotes the advertised range.
///
/// `Hash` and `Threads` are only probed for acceptance at their minimum,
/// because accepting their maximum would build a pool of that size.
#[test]
fn advertised_spin_ranges_are_the_ranges_setoption_enforces() {
    let options = advertised_options("spin");
    let expected = 7 + usize::from(cfg!(feature = "mcts")) + usize::from(cfg!(feature = "bt4"));
    #[cfg(janus_uci_tuning)]
    let expected = expected + 3;
    assert_eq!(options.len(), expected, "{options:?}");
    let mut state = EngineState::new();
    for (name, fields) in options {
        let tokens: Vec<&str> = fields.split_whitespace().collect();
        let [_default, "min", min, "max", max] = tokens[..] else {
            panic!("{name}: unexpected spin fields {fields:?}");
        };
        let (min, max): (u64, u64) = (min.parse().unwrap(), max.parse().unwrap());
        let sized = name == "Hash" || name == "Threads";
        let mut accepted = vec![min];
        if !sized {
            accepted.push(max);
        }
        for value in accepted {
            let mut output = Vec::new();
            handle_set_option(&mut state, &name, &value.to_string(), &mut output).unwrap();
            let text = String::from_utf8(output).unwrap();
            assert!(!text.contains("invalid"), "{name}={value}: {text}");
        }
        let mut refused = vec![max + 1];
        if min > 0 {
            refused.push(min - 1);
        }
        for value in refused {
            let mut output = Vec::new();
            handle_set_option(&mut state, &name, &value.to_string(), &mut output).unwrap();
            let text = String::from_utf8(output).unwrap();
            assert!(
                text.contains(&format!(
                    "info string invalid {name} value: {value} (expected {min}..={max})"
                )),
                "{name}={value}: {text}"
            );
        }
    }
}

/// Used for verifying that every advertised check option accepts the six
/// spellings of a boolean silently and refuses anything else by naming the
/// option and the value.
#[test]
fn advertised_check_options_accept_booleans_and_refuse_the_rest() {
    let options = advertised_options("check");
    assert!(options.len() >= 5, "{options:?}");
    let mut state = EngineState::new();
    for (name, _fields) in options {
        for value in ["true", "false", "on", "OFF", "1", "0"] {
            let mut output = Vec::new();
            handle_set_option(&mut state, &name, value, &mut output).unwrap();
            assert!(output.is_empty(), "{name}={value}");
        }
        let mut output = Vec::new();
        handle_set_option(&mut state, &name, "maybe", &mut output).unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            format!("info string invalid {name} value: maybe\n"),
            "{name}"
        );
    }
}

/// Used for verifying that every option the handshake advertises is one
/// `setoption` recognises: its own default is accepted without an
/// `unknown option` refusal, which is what separates a new row in the option
/// table from a handler that was never written.
#[test]
fn every_advertised_option_is_recognised_by_setoption() {
    let mut handshake = Vec::new();
    write_uci_identity(&mut handshake, true).unwrap();
    let handshake = String::from_utf8(handshake).unwrap();
    let mut state = EngineState::new();
    let mut advertised = 0;
    for line in handshake.lines() {
        let Some(rest) = line.strip_prefix("option name ") else {
            continue;
        };
        let (name, fields) = rest.split_once(" type ").unwrap();
        // `combo default A var A var B` and `string default <empty>` carry the
        // default as the text between `default ` and the next `var `; a
        // button has none.
        let default = fields
            .split_once(" default ")
            .map_or("", |(_, tail)| tail.split(" var ").next().unwrap());
        let default = default.split(" min ").next().unwrap();
        let mut output = Vec::new();
        handle_set_option(&mut state, name, default, &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(!text.contains("unknown option"), "{name}: {text}");
        advertised += 1;
    }
    let expected =
        18 + usize::from(cfg!(feature = "mcts")) + 2 * usize::from(cfg!(feature = "bt4"));
    #[cfg(janus_uci_tuning)]
    let expected = expected + 3;
    assert_eq!(advertised, expected);
}

/// Used for verifying that invalid numeric resource options retain the last
/// accepted configuration, including non-default settings, without creating a
/// search refusal.
#[test]
fn invalid_resource_options_preserve_the_previous_configuration() {
    let mut state = EngineState::new();
    let mut output = Vec::new();
    for (option, value) in [("Hash", "2"), ("Threads", "2"), ("MultiPV", "2")] {
        handle_set_option(&mut state, option, value, &mut output).unwrap();
    }
    for (option, max) in [
        ("Threads", MAX_SEARCH_THREADS),
        ("Hash", MAX_HASH_MB),
        ("MultiPV", MAX_MULTI_PV),
    ] {
        for value in [
            "0".to_owned(),
            "-1".to_owned(),
            "notanumber".to_owned(),
            (max + 1).to_string(),
            "999999999999999999999999999999".to_owned(),
        ] {
            output.clear();
            handle_set_option(&mut state, option, &value, &mut output).unwrap();
            assert_eq!(state.search_threads, 2);
            assert_eq!(state.hash_mb, 2);
            assert_eq!(state.multi_pv, 2);
            assert!(
                unsatisfied_option_request(&state).is_none(),
                "{option}={value}"
            );
            let text = String::from_utf8(output.clone()).unwrap();
            assert!(
                text.contains(&format!("invalid {option} value: {value}")),
                "{text}"
            );
            assert!(text.contains("keeping previous value 2"), "{text}");
        }
    }
}

/// Used for verifying that a GUI can continue through invalid resource settings
/// without another setoption: readiness and a fully completed search remain
/// usable.
#[test]
fn invalid_resource_options_allow_a_completed_search() {
    for (option, value) in [("Threads", "0"), ("Hash", "0"), ("MultiPV", "99")] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Hash value 1\nsetoption name {option} value {value}\n\
             isready\nposition startpos\ngo depth 2\n"
        ));
        let text = staged.wait_until(Duration::from_secs(5), |text| {
            complete_best_moves(text).next().is_some()
        });
        staged.finish();
        assert!(text.contains("readyok\n"), "{text}");
        assert!(text.contains("info depth 2 "), "{text}");
        assert!(!text.contains("Refusing to search"), "{text}");
        let best = complete_best_moves(&text).next().unwrap();
        assert!(
            Position::start()
                .parse_uci_move(best.split_whitespace().next().unwrap())
                .is_ok(),
            "{text}"
        );
    }
}

/// Used for proving an over-limit tablebase directory list fails as one
/// bounded option transaction while readiness and later search remain usable.
#[test]
fn syzygy_path_rejects_excess_directories_without_disabling_the_shell() {
    let separator = if cfg!(windows) { ';' } else { ':' };
    let paths = (0..65)
        .map(|index| format!("missing-{index}"))
        .collect::<Vec<_>>()
        .join(&separator.to_string());
    let text = run_script(format!(
        "setoption name SyzygyPath value {paths}\nisready\nposition startpos\ngo nodes 1\nquit\n"
    ));
    assert_eq!(
        text.lines()
            .filter(|line| line.contains("failed to set SyzygyPath"))
            .count(),
        1,
        "{text}"
    );
    assert!(text.contains("more than 64 unique directories"), "{text}");
    assert!(text.lines().any(|line| line == "readyok"), "{text}");
    assert!(
        text.lines().any(|line| line.starts_with("bestmove ")),
        "{text}"
    );
}

/// Used for verifying that a `searchmoves` whitelist outranks the tablebase
/// root filter, even when every move on it throws the game away.
///
/// These are two restrictions of the same list, applied in this order: the
/// whitelist replaces the legal moves, then the filter ranks what is left
/// (`crates/janus-engine/src/alpha_beta.rs`). The order is the whole contract.
/// Reversed, an operator analysing "what if I blunder here" would get the
/// engine's preferred move back instead, and nothing in the output would say
/// so — the restriction would fail silently and only inside the tables.
///
/// `real_set_root_filter_stays_inside_the_moves_it_was_given` pins the filter
/// itself; this pins the chain from the `go` line to `bestmove`. Qc2-g6+ is
/// check, and the only reply is `Kxg6`: it turns a won KQ v K into a draw, so
/// no ranking would ever choose it. Run without `JANUS_SYZYGY_PATH`, it reports
/// a `fixture skipped:` line and returns.
#[test]
#[ignore = "requires a downloaded Syzygy set via JANUS_SYZYGY_PATH"]
fn a_searchmoves_whitelist_outranks_the_tablebase_root_filter() {
    let Some(path) = env_or_skip(
        "JANUS_SYZYGY_PATH",
        "set it to a directory of three- to five-man Syzygy .rtbw and .rtbz files",
    ) else {
        return;
    };
    let position = "8/5k2/8/8/8/8/2Q5/4K3 w - - 0 1";
    let search = |go: &str| {
        let script = format!(
            "setoption name SyzygyPath value {path}\nposition fen {position}\n{go}\nquit\n"
        );
        let text = run_script(&script);
        let best = text
            .lines()
            .find(|line| line.starts_with("bestmove "))
            .unwrap_or_else(|| panic!("no bestmove for {go}: {text}"))
            .split_whitespace()
            .nth(1)
            .unwrap()
            .to_owned();
        (best, text)
    };

    // Unrestricted, the filter keeps only winning moves, and c2g6 is not one.
    let (unrestricted, text) = search("go depth 10");
    assert_ne!(unrestricted, "c2g6", "{text}");

    // Named alone, the losing move must be played anyway.
    let (forced, text) = search("go searchmoves c2g6 depth 10");
    assert_eq!(forced, "c2g6", "{text}");

    // Offered beside a winning move, the filter picks the winner from the
    // whitelist -- restriction, not override.
    let (chosen, text) = search("go searchmoves c2g6 c2c7 depth 10");
    assert_eq!(chosen, "c2c7", "{text}");
}

/// Used for verifying failed tablebase path admission leaves the previously
/// installed registry shared by all alpha-beta workers unchanged.
#[test]
fn syzygy_path_rejection_preserves_the_installed_registry() {
    let mut state = EngineState::new();
    let mut output = Vec::new();
    let directory = std::env::temp_dir().join(format!("janus-registry-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    handle_set_option(
        &mut state,
        "SyzygyPath",
        directory.to_str().unwrap(),
        &mut output,
    )
    .unwrap();
    std::fs::remove_dir(&directory).unwrap();
    let installed = state.syzygy.as_ref().unwrap().clone();

    let separator = if cfg!(windows) { ';' } else { ':' };
    let paths = (0..65)
        .map(|index| format!("missing-{index}"))
        .collect::<Vec<_>>()
        .join(&separator.to_string());
    handle_set_option(&mut state, "SyzygyPath", &paths, &mut output).unwrap();

    assert!(Arc::ptr_eq(state.syzygy.as_ref().unwrap(), &installed));
    let text = String::from_utf8(output).unwrap();
    assert_eq!(
        text.matches("failed to set SyzygyPath").count(),
        1,
        "{text}"
    );
}

/// Used for verifying that a refused `Eval` selection must stop the engine from
/// playing at all, even when a working evaluator is already installed.
///
/// This is the invariant that protects every measurement this repository makes.
/// A match is configured by option lines — `option.Eval=UpstreamNNUE` beside an
/// `Eval File` — and if one of them fails while another evaluator is loaded, the
/// quiet outcome is a campaign that runs to completion measuring the **wrong
/// evaluator** and reports it as the right one. Days of games, all of them
/// answering a question nobody asked; `TODO.md` carries a standing instruction
/// to check `option.Eval` in `command.txt` by hand for exactly this reason.
///
/// Refusing to search is loud instead: every game is lost at once, and no result
/// can be mistaken for a measurement. The three shapes below are the ways a
/// harness gets it wrong, and the assertion that matters in each is that **no
/// search ran** — the refusal message alone would not stop a fallback.
///
/// The family-mismatch shape needs a model on disk and is covered by
/// `evaluator_selection_never_relabels_a_loaded_model_family`; these need none.
#[test]
fn a_refused_evaluator_selection_refuses_to_search() {
    for (label, options, expected) in [
        (
            "no model at all",
            "setoption name Eval value UpstreamNNUE",
            "neural evaluation requires",
        ),
        (
            // The dangerous order: a working evaluator first, then a selection
            // that cannot be honoured.
            "Classical installed first",
            "setoption name Eval value Classical\nsetoption name Eval value SF19NNUE",
            "neural evaluation requires",
        ),
        (
            "a model path that does not exist",
            "setoption name Eval File value /nonexistent-janus-model.nnue\n\
             setoption name Eval value UpstreamNNUE",
            "failed to load Eval File",
        ),
    ] {
        let script = format!("{options}\nposition startpos\ngo nodes 20000\nisready\nquit\n");
        let text = run_script(&script);

        assert!(text.contains(expected), "{label}: {text}");
        assert!(
            text.contains("bestmove 0000"),
            "{label} left the caller with no answer: {text}"
        );
        assert!(
            !text.contains("info depth"),
            "{label} searched with an evaluator the operator did not ask for: {text}"
        );
        assert!(
            text.contains("readyok"),
            "{label} stopped answering: {text}"
        );
    }
}

/// Used for verifying that `parse_evaluator_selection` keeps model families
/// distinct: explicit selections accept only their own evaluator kind while
/// the generic `nnue` selection accepts both NNUE families but never CNN or
/// BT4.
#[test]
fn evaluator_selection_never_relabels_a_loaded_model_family() {
    let compact = parse_evaluator_selection("CompactNNUE").unwrap();
    let upstream = parse_evaluator_selection("UpstreamNNUE").unwrap();
    let generic = parse_evaluator_selection("nnue").unwrap();

    assert!(compact.accepts(EvaluatorKind::CompactNnue));
    assert!(!compact.accepts(EvaluatorKind::UpstreamNnue));
    assert!(upstream.accepts(EvaluatorKind::UpstreamNnue));
    assert!(!upstream.accepts(EvaluatorKind::CompactNnue));
    assert!(generic.accepts(EvaluatorKind::CompactNnue));
    assert!(generic.accepts(EvaluatorKind::UpstreamNnue));
    #[cfg(feature = "cnn")]
    {
        let cnn = parse_evaluator_selection("CNN").unwrap();
        assert!(!generic.accepts(EvaluatorKind::Cnn));
        assert!(cnn.accepts(EvaluatorKind::Cnn));
        assert!(!cnn.accepts(EvaluatorKind::CompactNnue));
    }
    #[cfg(not(feature = "cnn"))]
    assert!(parse_evaluator_selection("CNN").is_none());
    #[cfg(feature = "bt4")]
    {
        let bt4 = parse_evaluator_selection("BT4").unwrap();
        assert!(!generic.accepts(EvaluatorKind::Bt4));
        assert!(bt4.accepts(EvaluatorKind::Bt4));
        assert!(!bt4.accepts(EvaluatorKind::CompactNnue));
        #[cfg(feature = "cnn")]
        assert!(!bt4.accepts(EvaluatorKind::Cnn));
    }
    #[cfg(not(feature = "bt4"))]
    assert!(parse_evaluator_selection("BT4").is_none());
}

/// Used for verifying that `Bt4Backend` parsing accepts only the documented
/// vendor names (Auto, CPU, Nvidia, AMD, Intel) case-insensitively and
/// rejects runtime names such as `Vulkan`, `CUDA`, `HIP`, `ROCm`, and `oneAPI`.
#[cfg(feature = "bt4")]
#[test]
fn bt4_backend_parser_accepts_only_documented_opencl_vendor_names() {
    let cases = [
        ("Auto", Bt4Backend::Auto),
        ("cpu", Bt4Backend::Cpu),
        ("NVIDIA", Bt4Backend::Nvidia),
        ("AMD", Bt4Backend::Amd),
        ("Intel", Bt4Backend::Intel),
    ];
    for (value, expected) in cases {
        assert_eq!(value.parse::<Bt4Backend>().ok(), Some(expected), "{value}");
    }
    assert_eq!("Vulkan".parse::<Bt4Backend>().ok(), None);
    for runtime_name in ["CUDA", "HIP", "ROCm", "oneAPI"] {
        assert_eq!(
            runtime_name.parse::<Bt4Backend>().ok(),
            None,
            "{runtime_name}"
        );
    }
}

/// Used for verifying that invalid `BT4 Backend` and `BT4 Device` values
/// emit diagnostics while the previously accepted backend and device
/// configuration is retained unchanged.
#[cfg(feature = "bt4")]
#[test]
fn bt4_options_validate_and_retain_previous_configuration_on_error() {
    let mut state = EngineState::new();
    let mut output = Vec::new();

    handle_set_option(&mut state, "BT4 Backend", "AMD", &mut output).unwrap();
    handle_set_option(&mut state, "BT4 Device", "15", &mut output).unwrap();
    assert_eq!(state.bt4_backend, Bt4Backend::Amd);
    assert_eq!(state.bt4_device, 15);

    handle_set_option(&mut state, "BT4 Backend", "Vulkan", &mut output).unwrap();
    handle_set_option(&mut state, "BT4 Device", "16", &mut output).unwrap();
    assert_eq!(state.bt4_backend, Bt4Backend::Amd);
    assert_eq!(state.bt4_device, 15);

    let text = String::from_utf8(output).unwrap();
    assert!(text.contains(
        "info string BT4 backend configured requested AMD device 0; applies on next BT4 load\n"
    ));
    assert!(text.contains(
        "info string BT4 backend configured requested AMD device 15; applies on next BT4 load\n"
    ));
    assert!(text.contains(
        "info string invalid BT4 Backend value: Vulkan (expected Auto, CPU, Nvidia, AMD, or Intel)\n"
    ));
    assert!(text.contains("info string invalid BT4 Device value: 16 (expected 0..=15)\n"));
}

/// Used for verifying that `setoption name BT4 Device` and
/// `setoption name BT4 Backend` reach the BT4 handlers through the full UCI
/// shell and report each accepted configuration.
#[cfg(feature = "bt4")]
#[test]
fn bt4_options_are_reachable_through_the_uci_parser() {
    let text = run_script(
        "setoption name BT4 Device value 3\nsetoption name BT4 Backend value Intel\nquit\n",
    );
    assert!(text.contains(
        "info string BT4 backend configured requested CPU device 3; applies on next BT4 load\n"
    ));
    assert!(text.contains(
        "info string BT4 backend configured requested Intel device 3; applies on next BT4 load\n"
    ));
}

/// Used for verifying that a failed `Eval File` load emits a diagnostic and
/// preserves the previously cached evaluator, its recorded path, and the
/// active evaluator.
#[test]
fn failed_eval_file_load_preserves_cached_evaluator_and_path() {
    let mut state = EngineState::new();
    state.loaded_evaluator = Some(JanusEvaluator::Classical);
    state.loaded_evaluator_path = Some("previous.model".to_owned());
    let mut output = Vec::new();

    handle_set_option(
        &mut state,
        "Eval File",
        "/path/that/does/not/exist.model",
        &mut output,
    )
    .unwrap();

    assert!(matches!(
        &state.loaded_evaluator,
        Some(JanusEvaluator::Classical)
    ));
    assert_eq!(
        state.loaded_evaluator_path.as_deref(),
        Some("previous.model")
    );
    assert!(matches!(&state.active_evaluator, JanusEvaluator::Classical));
    assert!(String::from_utf8(output)
        .unwrap()
        .contains("info string failed to load Eval File:"));
}

/// Used for verifying that a search refuses to run under the wrong evaluator.
///
/// `FIX-20260913-586`: a relative `Eval File` does not resolve in the working
/// directory Cute Chess gives an engine, so the load failed, the engine kept
/// Classical, and a day of match results measured a baseline nobody had asked
/// for. The failure was reported as `info string` both times and read neither
/// time. A search that would not be the one requested must not happen.
#[test]
fn a_search_refuses_to_run_under_an_evaluator_nobody_requested() {
    let mut state = EngineState::new();
    let mut output = Vec::new();

    // No file at all: the request names an evaluator the active one is not.
    handle_set_option(&mut state, "Eval", "UpstreamNNUE", &mut output).unwrap();

    let refusal = unsatisfied_option_request(&state).expect("the request is unsatisfied");
    assert!(refusal.contains("UpstreamNNUE"), "{refusal}");
    assert!(refusal.contains("Classical"), "{refusal}");
    assert!(refusal.contains("working directory"), "{refusal}");
}

/// Used for verifying a mistyped `Eval` value stops the search too.
///
/// `parse_evaluator_selection` returning `None` leaves `requested_evaluator`
/// holding whatever it held before, so the kind comparison sees nothing wrong
/// and the engine plays on with an evaluator the operator did not name. That
/// is `FIX-20260913-586` reached by a different first step: a harness with a
/// typo in one engine's configuration measures the wrong engine.
#[test]
fn a_mistyped_eval_value_also_refuses_the_search() {
    let mut state = EngineState::new();
    let mut output = Vec::new();

    handle_set_option(&mut state, "Eval", "SMALLNNU", &mut output).unwrap();

    let refusal = unsatisfied_option_request(&state).expect("a typo is not satisfiable");
    assert!(refusal.contains("SMALLNNU"), "{refusal}");
    assert!(refusal.contains("Refusing to search"), "{refusal}");

    // And naming a real evaluator afterwards clears it.
    handle_set_option(&mut state, "Eval", "Classical", &mut output).unwrap();
    assert!(
        unsatisfied_option_request(&state).is_none(),
        "a good value must clear the failure"
    );
}

/// Used for verifying a failed `Eval File` refuses even with no `Eval` named.
///
/// The operator who sets only a file has still asked for a network, and the
/// engine that silently keeps Classical is still answering a question nobody
/// asked.
#[test]
fn a_failed_eval_file_refuses_even_when_no_eval_was_named() {
    let mut state = EngineState::new();
    let mut output = Vec::new();

    handle_set_option(
        &mut state,
        "Eval File",
        "/path/that/does/not/exist.nnue",
        &mut output,
    )
    .unwrap();

    let refusal = unsatisfied_option_request(&state).expect("a failed load is not satisfiable");
    assert!(refusal.contains("did not load"), "{refusal}");
    assert!(refusal.contains("exist.nnue"), "{refusal}");
    assert!(refusal.contains("working directory"), "{refusal}");
}

/// Used for verifying that explicit `Eval=Classical` plays in either option
/// order when the file fails.
///
/// A successful load leaves explicit Classical active, so a failed one must
/// not decide the outcome either. Before this was pinned, `Eval` first then a
/// bad `Eval File` refused with a false "active evaluator is not the one
/// configured" and `bestmove 0000`, while the reverse order played: a GUI
/// sending options in advertised order forfeited.
#[test]
fn explicit_classical_plays_in_either_order_with_a_failed_eval_file() {
    let bad = "/path/that/does/not/exist.nnue";
    for script in [
        format!("setoption name Eval value Classical\nsetoption name Eval File value {bad}\n"),
        format!("setoption name Eval File value {bad}\nsetoption name Eval value Classical\n"),
    ] {
        let mut state = EngineState::new();
        let mut output = Vec::new();
        for line in script.lines() {
            let (name, value) = line
                .trim_start_matches("setoption name ")
                .split_once(" value ")
                .unwrap();
            handle_set_option(&mut state, name, value, &mut output).unwrap();
        }
        assert!(
            unsatisfied_option_request(&state).is_none(),
            "{script}: {:?}",
            unsatisfied_option_request(&state)
        );
        assert!(matches!(state.active_evaluator, JanusEvaluator::Classical));
    }
}

/// Used for verifying that a failed `Eval File` cannot be bypassed through
/// Classical to reach an older cached model.
///
/// `Eval File good`, `Eval File typo`, `Eval=Classical`, then a neural `Eval`
/// used to install the stale good model and search with it, because Classical
/// had discarded the file refusal. The refusal is now dormant under explicit
/// Classical and returns with the neural selection. Needs the repository
/// network; reports a `fixture skipped:` line and returns early without it.
#[test]
#[ignore = "requires the repository Stockfish UpstreamNNUE network"]
fn fixture_model_upstream_neural_reselection_cannot_revive_a_stale_model() {
    let Some(model) = repository_network() else {
        return;
    };
    let mut state = EngineState::new();
    let mut output = Vec::new();
    let good = model.display().to_string();
    handle_set_option(&mut state, "Eval File", &good, &mut output).unwrap();
    assert!(unsatisfied_option_request(&state).is_none());
    handle_set_option(&mut state, "Eval File", "/typo/nn.nnue", &mut output).unwrap();
    assert!(unsatisfied_option_request(&state).is_some());
    handle_set_option(&mut state, "Eval", "Classical", &mut output).unwrap();
    assert!(unsatisfied_option_request(&state).is_none());
    handle_set_option(&mut state, "Eval", "UpstreamNNUE", &mut output).unwrap();
    let refusal = unsatisfied_option_request(&state).expect("the failed file must refuse again");
    assert!(refusal.contains("typo"), "{refusal}");
    // A successful load clears it.
    handle_set_option(&mut state, "Eval File", &good, &mut output).unwrap();
    assert!(unsatisfied_option_request(&state).is_none());
}

/// Used for verifying that search-algorithm and evaluator typos still refuse to
/// play under a different implementation from the one requested by the
/// operator.
#[test]
fn a_refused_option_value_also_refuses_the_search() {
    for (option, value, expected) in [
        ("Search", "AlphaBet", "Search value AlphaBet"),
        ("Eval", "ClassicalTypo", "Eval value ClassicalTypo"),
    ] {
        let mut state = EngineState::new();
        let mut output = Vec::new();
        handle_set_option(&mut state, option, value, &mut output).unwrap();
        let refusal = unsatisfied_option_request(&state)
            .unwrap_or_else(|| panic!("{option}={value} must be refused"));
        assert!(refusal.contains(expected), "{refusal}");
        assert!(refusal.contains("Refusing to search"), "{refusal}");
    }
}

/// Used for verifying that MCTS aliases clear a search typo only when that
/// algorithm was compiled in. A supported alpha-beta selection repairs only the
/// search refusal.
#[test]
fn mcts_selection_matches_the_compiled_search_capability() {
    for value in ["MCTS", "mcts", "pUcT"] {
        let mut state = EngineState::new();
        let mut output = Vec::new();
        handle_set_option(&mut state, "Search", "AlphaBet", &mut output).unwrap();
        handle_set_option(&mut state, "Search", value, &mut output).unwrap();
        #[cfg(feature = "mcts")]
        {
            assert_eq!(state.search_mode, SearchMode::Mcts);
            assert!(state.option_failures.search.is_none());
        }
        #[cfg(not(feature = "mcts"))]
        {
            assert_eq!(state.search_mode, SearchMode::AlphaBeta);
            let refusal = unsatisfied_option_request(&state)
                .unwrap_or_else(|| panic!("unavailable {value} must refuse the search"));
            assert!(
                refusal.contains("MCTS search was not compiled"),
                "{refusal}"
            );
            assert!(refusal.contains("Refusing to search"), "{refusal}");
        }
        handle_set_option(&mut state, "Eval", "ClassicalTypo", &mut output).unwrap();
        for supported in ["AlphaBeta", "alpha-beta", "ab"] {
            handle_set_option(&mut state, "Search", supported, &mut output).unwrap();
            assert_eq!(state.search_mode, SearchMode::AlphaBeta);
            assert!(state.option_failures.search.is_none());
            assert!(state.option_failures.eval.is_some());
        }
    }
}

/// Used for verifying that an unavailable algorithm never starts a fallback
/// search or benchmark. Readiness, static evaluation and perft survive;
/// correcting Search resumes play.
#[cfg(not(feature = "mcts"))]
#[test]
fn unavailable_mcts_requests_do_not_run_fallback_jobs() {
    for value in ["MCTS", "pUcT"] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Hash value 1\nsetoption name Search value {value}\n\
             position startpos\ngo nodes 64\nisready\nbench\neval\n\
             ucinewgame\ngo nodes 64\ngo perft 0 detail\n"
        ));
        let refused = staged.wait_until(Duration::from_secs(10), |text| {
            text.contains("info string perft complete")
        });
        assert_eq!(count_bestmoves(&refused), 2, "{refused}");
        assert_eq!(refused.matches("bestmove 0000\n").count(), 2, "{refused}");
        assert!(refused.contains("info string bench refused:"), "{refused}");
        assert!(!refused.contains("info string bench position"), "{refused}");
        assert!(
            !refused.contains("info string bench signature"),
            "{refused}"
        );
        assert!(!refused.contains("info depth"), "{refused}");
        assert!(refused.contains("readyok"), "{refused}");
        assert!(
            refused
                .lines()
                .any(|line| line.starts_with("info string eval ")
                    && line.ends_with(" evaluator Classical")),
            "{refused}"
        );
        staged.send("setoption name Search value ab\ngo searchmoves e2e4 nodes 64\n");
        let recovered =
            staged.wait_until(Duration::from_secs(10), |text| count_bestmoves(text) == 3);
        assert!(recovered.contains("bestmove e2e4"), "{recovered}");
        staged.finish();
    }
}

/// Used for verifying a good value afterwards clears the refusal.
///
/// A refusal that outlives the mistake it reports would turn one typo into a
/// dead engine, which is worse than the silence it replaces.
#[test]
fn a_good_option_value_clears_the_refusal() {
    for (option, bad, good) in [
        ("Search", "AlphaBet", "AlphaBeta"),
        ("Eval", "ClassicalTypo", "Classical"),
    ] {
        let mut state = EngineState::new();
        let mut output = Vec::new();
        handle_set_option(&mut state, option, bad, &mut output).unwrap();
        assert!(
            unsatisfied_option_request(&state).is_some(),
            "{option}={bad} must be refused first"
        );
        handle_set_option(&mut state, option, good, &mut output).unwrap();
        assert!(
            unsatisfied_option_request(&state).is_none(),
            "{option}={good} must clear the refusal"
        );
    }
}

/// Used for verifying that a GUI's remaining setup options cannot forgive a
/// failed model load or a mistyped evaluator selection. The full shell must
/// refuse without searching.
#[test]
fn option_failures_survive_unrelated_resource_settings() {
    for failed in [
        "setoption name Eval File value /nonexistent-janus-admission-model.nnue",
        "setoption name Eval value UpstreamNNU",
    ] {
        for setting in [
            "setoption name Threads value 1",
            "setoption name Hash value 1",
            "setoption name MultiPV value 1",
            "setoption name Search value AlphaBeta",
            "setoption name Threads value 0",
            "setoption name Hash value 0",
            "setoption name MultiPV value 0",
        ] {
            let script =
                format!("{failed}\n{setting}\nposition startpos\ngo depth 1\nisready\nquit\n");
            let text = run_script(&script);
            assert_eq!(text.matches("bestmove 0000\n").count(), 1, "{text}");
            assert!(!text.contains("info depth"), "{text}");
            assert!(text.contains("Refusing to search."), "{text}");
            assert!(text.contains("readyok\n"), "{text}");
        }
    }
}

/// Used for verifying that fixing one of several failed options must leave
/// every other failure active; after the final correction the same session can
/// search normally again.
#[test]
fn option_failures_require_each_outstanding_request_to_be_corrected() {
    let script = concat!(
        "setoption name Search value AlphaBet\n",
        "setoption name Eval value ClassicalTypo\n",
        "setoption name Eval File value /nonexistent-janus-admission-model.nnue\n",
        "go nodes 1\n",
        "setoption name Search value AlphaBeta\n",
        "go nodes 1\n",
        "setoption name Eval value UpstreamNNUE\n",
        "go nodes 1\n",
        "setoption name Eval File value <empty>\n",
        "setoption name Eval value Classical\n",
        "go nodes 1\n",
        "quit\n",
    );
    let text = run_script(script);
    let answers: Vec<_> = text
        .lines()
        .filter_map(|line| line.strip_prefix("bestmove "))
        .collect();
    assert_eq!(answers.len(), 4, "{text}");
    assert_eq!(&answers[..3], &["0000", "0000", "0000"], "{text}");
    assert_ne!(answers[3], "0000", "{text}");
    assert!(
        text.contains("Search value AlphaBet names no search"),
        "{text}"
    );
    assert!(
        text.contains("Eval File /nonexistent-janus-admission-model.nnue"),
        "{text}"
    );
    assert_eq!(
        text.matches("Eval value ClassicalTypo names no evaluator")
            .count(),
        1,
        "{text}"
    );
}

/// Used for verifying that explicitly replacing the evaluator with Classical
/// abandons a failed file request, while unrelated failures still require their
/// own corrections.
#[test]
fn option_failures_allow_classical_to_replace_only_the_failed_network_request() {
    let script = concat!(
        "setoption name Eval File value /nonexistent-janus-admission-model.nnue\n",
        "setoption name Search value AlphaBet\n",
        "setoption name Eval value Classical\n",
        "go nodes 1\n",
        "setoption name Search value AlphaBeta\n",
        "go nodes 1\n",
        "quit\n",
    );
    let text = run_script(script);
    let answers: Vec<_> = text
        .lines()
        .filter_map(|line| line.strip_prefix("bestmove "))
        .collect();
    assert_eq!(answers.len(), 2, "{text}");
    assert_eq!(answers[0], "0000", "{text}");
    assert_ne!(answers[1], "0000", "{text}");
    assert!(
        text.contains("Search value AlphaBet names no search"),
        "{text}"
    );
}

/// Used for verifying real file detection without depending on external model
/// weights.
#[test]
fn eval_auto_selects_a_loaded_compact_file_in_both_orders() {
    let path = std::env::temp_dir().join(format!("janus-eval-auto-{}.nnue", std::process::id()));
    write_option_admission_model(&path);
    assert_eval_auto_load_orders(path.to_str().unwrap(), "CompactNNUE");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn compact_digest_covers_validated_bytes_only() {
    let path =
        std::env::temp_dir().join(format!("janus-compact-digest-{}.nnue", std::process::id()));
    write_option_admission_model(&path);
    let script = format!(
        "setoption name Eval File value {}\nisready\nquit\n",
        path.display()
    );
    let bytes = option_admission_model_bytes();
    let digest = janus_engine::sha256::hex(&janus_engine::sha256::digest(&bytes));
    let loaded = run_script(&script);
    assert_eq!(
        loaded
            .matches(&format!("info string Eval File sha256 {digest}\n"))
            .count(),
        1,
        "{loaded}"
    );

    std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    let refused = run_script(script);
    std::fs::remove_file(path).unwrap();
    assert!(refused.contains("failed to load Eval File"), "{refused}");
    assert!(!refused.contains("Eval File sha256"), "{refused}");
}

/// Used for verifying the optional CURRENT/BIG integration; an explicit
/// override must name a real file.
///
/// Without `JANUS_TEST_UPSTREAM_MODEL` it reads the repository network, and
/// reports a `fixture skipped:` line and returns when that is absent.
#[test]
#[ignore = "requires JANUS_TEST_UPSTREAM_MODEL or the repository Stockfish UpstreamNNUE network"]
fn fixture_model_upstream_eval_auto_selects_a_loaded_file_in_both_orders() {
    // The override is used unchecked, so one that names no file fails.
    let model = std::env::var_os("JANUS_TEST_UPSTREAM_MODEL").map_or_else(
        || {
            fixture_or_skip(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models/nn-fcf986aea78a.nnue"),
                "set JANUS_TEST_UPSTREAM_MODEL to the network, or place it there, for example \
                 with `bash scripts/fetch_network.sh nn-fcf986aea78a.nnue models`",
            )
        },
        |model| Some(std::path::PathBuf::from(model)),
    );
    let Some(model) = model else {
        return;
    };
    assert_eval_auto_load_orders(model.to_str().unwrap(), "UpstreamNNUE");
}

/// Used for verifying that Auto can restore a cached network after Classical or
/// a mismatched request, but cannot forgive a failed file load or reuse stale
/// weights after clearing.
#[test]
fn eval_auto_switches_cached_models_without_clearing_file_refusals() {
    let mut state = EngineState::new();
    let mut output = Vec::new();
    handle_set_option(&mut state, "Hash", "1", &mut output).unwrap();
    handle_set_option(&mut state, "Eval", "Auto", &mut output).unwrap();
    assert!(unsatisfied_option_request(&state).is_none());
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::Classical);
    let model = Arc::new(CompactNnue::from_bytes(&option_admission_model_bytes()).unwrap());
    state.loaded_evaluator = Some(JanusEvaluator::CompactNnue(model));
    for selection in ["Classical", "UpstreamNNUE", "ClassicalTypo"] {
        handle_set_option(&mut state, "Eval", selection, &mut output).unwrap();
        handle_set_option(&mut state, "Eval", "Auto", &mut output).unwrap();
        assert_eq!(state.active_evaluator.kind(), EvaluatorKind::CompactNnue);
        assert!(unsatisfied_option_request(&state).is_none());
    }
    handle_set_option(
        &mut state,
        "Eval File",
        "/nonexistent-janus-auto.nnue",
        &mut output,
    )
    .unwrap();
    handle_set_option(&mut state, "Eval", "Classical", &mut output).unwrap();
    assert!(unsatisfied_option_request(&state).is_none());
    handle_set_option(&mut state, "Eval", "Auto", &mut output).unwrap();
    assert!(unsatisfied_option_request(&state)
        .unwrap()
        .contains("did not load"));
    handle_set_option(&mut state, "Eval File", "<empty>", &mut output).unwrap();
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::Classical);
    assert!(unsatisfied_option_request(&state).is_none());
    handle_set_option(&mut state, "Eval", "Auto", &mut output).unwrap();
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::Classical);
    assert!(unsatisfied_option_request(&state).is_none());
}

/// Used for verifying that empty string options, including the advertised
/// placeholder, undo a failed file request through the actual command parser
/// without requiring an Eval.
#[test]
fn empty_eval_file_syntaxes_clear_failed_loads() {
    for name in ["Eval File", "EvalFile"] {
        for suffix in [
            "",
            " value",
            " value   ",
            " value <empty>",
            " value <EmPtY>",
        ] {
            let script = format!(
                "setoption name Hash value 1\n\
                 setoption name Eval File value /nonexistent-janus-empty-model.nnue\n\
                 setoption name {name}{suffix}\nisready\neval\nposition startpos\ngo depth 2\n"
            );
            let staged = StagedUci::start();
            staged.send(script);
            let text = staged.wait_until(Duration::from_secs(5), |text| {
                complete_best_moves(text).next().is_some()
            });
            staged.finish();
            assert_eq!(
                text.matches("failed to load Eval File:").count(),
                1,
                "{text}"
            );
            assert!(
                text.lines()
                    .any(|line| line.starts_with("info string eval ")
                        && line.ends_with(" evaluator Classical")),
                "{name}{suffix}: {text}"
            );
            assert!(!text.contains("eval refused:"), "{text}");
            assert!(text.contains("readyok\n"), "{text}");
            assert!(text.contains("info depth 2 "), "{text}");
            let bestmove = complete_best_moves(&text)
                .next()
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap();
            assert!(
                Position::start().parse_uci_move(bestmove).is_ok(),
                "{name}{suffix}: {text}"
            );
        }
    }
}

/// Used for verifying that clearing discards both cached and installed model
/// ownership, including the searchers' clones, and preserves unrelated option
/// refusals.
#[test]
fn empty_eval_file_discards_loaded_model_and_searcher_copies() {
    let model = Arc::new(CompactNnue::from_bytes(&option_admission_model_bytes()).unwrap());
    let mut state = EngineState::new();
    let mut output = Vec::new();
    handle_set_option(&mut state, "Hash", "1", &mut output).unwrap();
    let evaluator = JanusEvaluator::CompactNnue(Arc::clone(&model));
    state.loaded_evaluator = Some(evaluator.clone());
    state.loaded_evaluator_path = Some("previous.nnue".to_owned());
    install_evaluator(&mut state, evaluator, &mut output).unwrap();
    assert!(Arc::strong_count(&model) > 2);
    handle_set_option(&mut state, "Eval", "CompactNNU", &mut output).unwrap();
    handle_set_option(&mut state, "Eval File", "<empty>", &mut output).unwrap();

    assert!(state.loaded_evaluator.is_none());
    assert!(state.loaded_evaluator_path.is_none());
    assert!(state.option_failures.eval_file.is_none());
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::Classical);
    assert_eq!(
        Arc::strong_count(&model),
        1,
        "searchers must release stale models"
    );
    assert!(unsatisfied_option_request(&state)
        .unwrap()
        .contains("CompactNNU"));
    handle_set_option(&mut state, "Eval", "CompactNNUE", &mut output).unwrap();
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::Classical);
    assert!(unsatisfied_option_request(&state).is_some());
}

/// Used for verifying that repeating an empty file option must not erase
/// Classical's warm table, either for a local worker or a worker using the
/// shared table.
#[test]
fn empty_eval_file_preserves_classical_search_state() {
    for threads in [1, 2] {
        for cached in [false, true] {
            let mut state = EngineState::new();
            let mut output = Vec::new();
            handle_set_option(&mut state, "Hash", "1", &mut output).unwrap();
            handle_set_option(&mut state, "Threads", &threads.to_string(), &mut output).unwrap();
            state.ensure_alpha_beta(&mut output).unwrap();
            let position = Position::start();
            let limits = SearchLimits::depth(4);
            let cold = state.alpha_beta[0]
                .search(&position, limits.clone())
                .unwrap();
            let mut control = alpha_beta_workers(&JanusEvaluator::Classical, threads, 1, None);
            control[0].search(&position, limits.clone()).unwrap();
            let expected = control[0].search(&position, limits.clone()).unwrap();
            assert_ne!(
                cold.nodes, expected.nodes,
                "fixture must detect a table reset"
            );
            if cached {
                // A model cached under explicit Classical must be dropped
                // without replacing the already-Classical searchers.
                state.requested_evaluator = EvaluatorSelection::Exact(EvaluatorKind::Classical);
                state.loaded_evaluator = Some(JanusEvaluator::CompactNnue(Arc::new(
                    CompactNnue::from_bytes(&option_admission_model_bytes()).unwrap(),
                )));
            }
            handle_set_option(&mut state, "Eval File", "<empty>", &mut output).unwrap();
            assert!(state.loaded_evaluator.is_none());
            let actual = state.alpha_beta[0].search(&position, limits).unwrap();
            assert_eq!(
                actual.nodes, expected.nodes,
                "threads={threads}, cached={cached}"
            );
            assert_eq!(actual.score, expected.score);
            assert_eq!(actual.principal_variation, expected.principal_variation);
        }
    }
}

/// Used for verifying that a GUI clearing its file option learns the active
/// evaluator without needing to issue Janus's developer-only `eval` command.
#[test]
fn empty_eval_file_reports_the_active_evaluator() {
    let text = run_script("setoption name Eval File value <empty>\nquit\n");
    assert!(
        text.contains("info string cleared Eval File; active evaluator Classical\n"),
        "{text}"
    );
}

/// Used for verifying that clearing a network cannot turn an explicit neural
/// request into implicit Classical scoring, regardless of the order the GUI
/// sends its options.
#[test]
fn empty_eval_file_keeps_explicit_neural_scoring_refused() {
    for options in [
        "setoption name Eval value CompactNNUE\nsetoption name EvalFile value <empty>\n",
        "setoption name Eval File\nsetoption name Eval value CompactNNUE\n",
    ] {
        let script =
            format!("setoption name Hash value 1\n{options}eval\nbench\ngo nodes 1\nquit\n");
        let text = run_script(&script);
        assert!(!text.contains("failed to load Eval File:"), "{text}");
        assert!(text.contains("eval refused:"), "{text}");
        assert!(text.contains("bench refused:"), "{text}");
        assert!(text.contains("bestmove 0000\n"), "{text}");
        assert!(!text.contains(" raw "), "{text}");
        assert!(!text.contains("score cp"), "{text}");
    }
}

/// Used for verifying that a cached neural model cannot satisfy a replacement
/// file that failed to load. Loading a good file repairs that request alone,
/// preserving an invalid Eval selection until the operator corrects it as well.
#[test]
fn option_failures_distinguish_evaluator_selection_from_model_file_recovery() {
    let path = std::env::temp_dir().join(format!(
        "janus-option-admission-{}.nnue",
        std::process::id()
    ));
    write_option_admission_model(&path);
    let path_text = path.to_str().unwrap();
    let mut state = EngineState::new();
    let mut output = Vec::new();
    handle_set_option(&mut state, "Hash", "1", &mut output).unwrap();
    handle_set_option(&mut state, "Eval File", path_text, &mut output).unwrap();
    assert!(unsatisfied_option_request(&state).is_none());

    handle_set_option(
        &mut state,
        "Eval File",
        "/nonexistent-janus-admission-model.nnue",
        &mut output,
    )
    .unwrap();
    handle_set_option(&mut state, "Eval", "CompactNNUE", &mut output).unwrap();
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::CompactNnue);
    let refusal = unsatisfied_option_request(&state).unwrap();
    assert!(refusal.contains("Eval File"), "{refusal}");
    assert!(refusal.contains("did not load"), "{refusal}");

    handle_set_option(&mut state, "Eval", "CompactNNU", &mut output).unwrap();
    handle_set_option(&mut state, "EvalFile", path_text, &mut output).unwrap();
    let refusal = unsatisfied_option_request(&state).unwrap();
    assert!(refusal.contains("Eval value CompactNNU"), "{refusal}");
    handle_set_option(&mut state, "Eval", "CompactNNUE", &mut output).unwrap();
    assert!(unsatisfied_option_request(&state).is_none());
    std::fs::remove_file(path).unwrap();
}

#[cfg(not(janus_embedded_nnue))]
#[test]
fn unconfigured_binary_starts_on_classical() {
    if !crate::options::DEFAULT_EVAL_FILE.is_empty() {
        return;
    }
    let mut output = Vec::new();
    crate::cli::run(std::io::Cursor::new(b"isready\neval\nquit\n"), &mut output).unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.starts_with("readyok\ninfo string eval "), "{text}");
    assert!(text.ends_with("evaluator Classical\n"), "{text}");
}

#[cfg(janus_embedded_nnue)]
#[test]
fn embedded_network_is_lazy_and_can_be_cleared_and_restored() {
    let bytes = include_bytes!(env!("JANUS_EMBEDDED_PATH"));
    let digest = janus_engine::sha256::hex(&janus_engine::sha256::digest(bytes));
    let script = "uci\nsetoption name Eval value Classical\nisready\neval\n\
         setoption name Eval value Auto\nisready\neval\nucinewgame\neval\n\
         setoption name Eval File value <empty>\neval\n\
         setoption name Eval File value <embedded>\neval\nquit\n";
    let mut output = Vec::new();
    crate::cli::run(std::io::Cursor::new(script.as_bytes()), &mut output).unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains("option name Eval File type string default <embedded>\n"));
    let first = text.split_once("evaluator Classical\n").unwrap().0;
    assert!(!first.contains("Eval File sha256"), "{text}");
    assert_eq!(
        text.matches(&format!("info string Eval File sha256 {digest}\n"))
            .count(),
        2,
        "{text}"
    );
    let evaluators: Vec<_> = text
        .lines()
        .filter_map(|line| line.strip_prefix("info string eval "))
        .map(|line| line.split_whitespace().next_back().unwrap())
        .collect();
    assert_eq!(
        evaluators,
        [
            "Classical",
            "SMALLNNUE",
            "SMALLNNUE",
            "Classical",
            "SMALLNNUE"
        ],
        "{text}"
    );
}

#[test]
fn default_eval_file_is_loaded_once_and_explicit_options_take_precedence() {
    let path =
        std::env::temp_dir().join(format!("janus default model {}.nnue", std::process::id()));
    write_option_admission_model(&path);
    let mut state = EngineState::new();
    state.pending_default_eval_file = Some(path.to_str().unwrap().to_owned());
    let (sender, _receiver) = coordinator_channel();
    let eval = |state: &mut EngineState| {
        let mut output = Vec::new();
        handle_idle_command(Command::Eval, state, &sender, &mut 1, &mut output).unwrap();
        String::from_utf8(output).unwrap()
    };
    let mut output = Vec::new();
    handle_set_option(&mut state, "Eval", "Classical", &mut output).unwrap();
    assert!(eval(&mut state).contains("evaluator Classical"));
    assert!(state.pending_default_eval_file.is_some());

    handle_set_option(&mut state, "Eval", "CompactNNUE", &mut output).unwrap();
    assert_eq!(state.active_evaluator.kind(), EvaluatorKind::CompactNnue);
    assert!(state.pending_default_eval_file.is_none());
    std::fs::remove_file(&path).unwrap();
    assert!(eval(&mut state).contains("evaluator CompactNNUE"));

    let mut state = EngineState::new();
    state.pending_default_eval_file = Some(path.to_str().unwrap().to_owned());
    assert!(eval(&mut state).contains("info string eval refused:"));
    assert!(unsatisfied_option_request(&state).is_some());

    let mut state = EngineState::new();
    state.pending_default_eval_file = Some(path.to_str().unwrap().to_owned());
    handle_set_option(&mut state, "EvalFile", "<empty>", &mut output).unwrap();
    assert!(eval(&mut state).contains("evaluator Classical"));
    assert!(state.pending_default_eval_file.is_none());
    assert!(unsatisfied_option_request(&state).is_none());
}

/// Used for verifying the refusal does not fire on the states that are fine.
///
/// Three of them: nothing requested at all, Classical requested and active,
/// and a request satisfied by the loaded model. A refusal that fires on any of
/// these is worse than the defect it replaces, because it stops an engine that
/// is doing what it was told.
#[test]
fn the_evaluator_refusal_stays_quiet_when_the_request_is_met() {
    let quiet = EngineState::new();
    assert!(
        unsatisfied_option_request(&quiet).is_none(),
        "no request means nothing to be unsatisfied about"
    );

    let mut classical = EngineState::new();
    let mut output = Vec::new();
    handle_set_option(&mut classical, "Eval", "Classical", &mut output).unwrap();
    assert!(
        unsatisfied_option_request(&classical).is_none(),
        "Classical is both requested and active"
    );

    let mut loaded = EngineState::new();
    handle_set_option(&mut loaded, "Eval", "Classical", &mut output).unwrap();
    loaded.loaded_evaluator = Some(JanusEvaluator::Classical);
    assert!(
        unsatisfied_option_request(&loaded).is_none(),
        "a satisfied request must not refuse"
    );
}

/// An opt-in model header reports the build feature and refuses to score.
#[cfg(not(all(feature = "bt4", feature = "cnn")))]
#[test]
fn disabled_model_formats_name_the_required_build_feature() {
    let path = std::env::temp_dir().join(format!("janus-disabled-model-{}", std::process::id()));
    let cases = [
        #[cfg(not(feature = "cnn"))]
        (b"LC0J\x01\0\0\0", "cnn"),
        #[cfg(not(feature = "bt4"))]
        (b"BT4J\x02\0\0\0", "bt4"),
    ];
    // Iterate a slice so the same test covers one or both absent formats.
    for (header, feature) in &cases {
        std::fs::write(&path, header).unwrap();
        let text = run_script(format!(
            "uci\nsetoption name Eval File value {}\nbench\nisready\nquit\n",
            path.display()
        ));
        assert!(
            text.contains(&format!("requires the {feature} Cargo feature")),
            "{text}"
        );
        assert!(text.contains("info string bench refused:"), "{text}");
        assert!(!text.contains("bench signature"), "{text}");
        assert!(text.contains("readyok"), "{text}");
    }
    std::fs::remove_file(path).unwrap();
}

/// Shared compact weights must produce the engine's integer score even when
/// adding 0.5 in single precision would round across an integer boundary.
#[test]
fn compact_uci_scores_match_the_model_at_rounding_boundaries() {
    let position = Position::default();
    let mut bytes = option_admission_model_bytes();
    let bias = bytes.len() - 4;
    for (raw, expected) in [
        (f32::from_bits(0.5_f32.to_bits() - 1), 0),
        (0.5, 1),
        (-0.5, 0),
        (8_388_609.0, 8_388_609),
        (-8_388_609.0, -8_388_609),
    ] {
        // All weights are zero and the scale is one, so only the bias contributes.
        bytes[bias..].copy_from_slice(&raw.to_le_bytes());
        let mut model = CompactNnue::from_bytes(&bytes).unwrap();
        assert_eq!(
            janus_engine::Evaluator::evaluate(&mut model, &position),
            expected
        );
        let mut evaluator = JanusEvaluator::CompactNnue(Arc::new(model));
        assert_eq!(
            evaluator.evaluate_with_raw(&position),
            (expected, expected),
            "{raw}"
        );
    }
}
