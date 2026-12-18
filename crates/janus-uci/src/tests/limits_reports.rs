//! Limit mapping, the `eval` command, small and SF19 selection, syzygy resets and final-info reports.

use super::{
    complete_best_moves, count_bestmoves, repository_network, run_script, without_timing,
    StagedUci, COMPILED_SEARCH_MODES,
};
use crate::evaluator::{EvaluatorKind, JanusEvaluator};
#[cfg(feature = "mcts")]
use crate::limits::mcts_limits;
use crate::limits::{alpha_beta_limits, deadline_budgets, movetime_deadline};
use crate::memory::{floor_power_of_two, TT_ENTRIES_PER_MB};
use crate::options::{handle_set_option, parse_check_option};
use crate::parallel::{
    search_info_from_result, send_alpha_beta_infos, send_final_alpha_beta_infos, PROGRESS_INTERVAL,
};
use crate::protocol::GoOptions;
#[cfg(feature = "mcts")]
use crate::report::write_mcts_info;
use crate::report::{write_bestmove, write_progress_info, write_pv, write_search_info};
use crate::state::{CoordinatorEvent, EngineState, SearchMode};
use crate::win_rate::ScoreScale;
use crate::workers::alpha_beta_workers;
use crate::DEFAULT_MOVE_OVERHEAD_MS;
use janus_core::{Move, Position};
use janus_engine::test_fixtures::{env_or_skip, fixture_or_skip};
use janus_engine::{CurrentRootMove, SearchInfo, SearchLimits, SearchResult, MAX_DEPTH};
#[cfg(feature = "mcts")]
use janus_engine::{GameOutcome, MctsResult, RootMove};
use std::sync::{mpsc, Arc};
use std::time::Duration;

#[test]
fn syzygy_lazy_load_failure_is_reported_once_across_searches() {
    // Discovery accepts the WDL magic. Loading rejects the invalid length.
    check_syzygy_warning(&[0x71, 0xE8, 0x23, 0x5D], "load", "table length");
}

#[test]
fn syzygy_probe_failure_is_reported_once_across_searches() {
    // The KQvK header parses, but neither side's constant is a WDL outcome.
    let bytes = [
        0x71, 0xE8, 0x23, 0x5D, 1, 0, 0x55, 0x66, 0xEE, 0, 0x80, 5, 0x80, 5, 0, 0,
    ];
    check_syzygy_warning(&bytes, "probe", "WDL value out of range");
}

fn check_syzygy_warning(bytes: &[u8], operation: &str, detail: &str) {
    let directory = std::env::temp_dir().join(format!(
        "janus-uci-syzygy-{operation}-{}",
        std::process::id()
    ));
    std::fs::create_dir(&directory).unwrap();
    std::fs::write(directory.join("KQvK.rtbw"), bytes).unwrap();
    let staged = StagedUci::start();
    staged.send(format!(
        "setoption name SyzygyPath value {}\nposition fen 4k3/8/8/8/8/8/8/Q3K3 w - - 0 1\ngo depth 1\n",
        directory.display()
    ));
    staged.wait_until(Duration::from_secs(30), |text| {
        complete_best_moves(text).count() == 1
    });
    staged.send("go depth 1\n");
    staged.wait_until(Duration::from_secs(30), |text| {
        complete_best_moves(text).count() == 2
    });
    let text = staged.finish();
    std::fs::remove_dir_all(directory).unwrap();

    assert!(text.contains("Syzygy: found 1 WDL"), "{text}");
    assert_eq!(complete_best_moves(&text).count(), 2, "{text}");
    let prefix = format!("info string Syzygy {operation} failed: ");
    let warnings: Vec<_> = text
        .lines()
        .filter(|line| line.starts_with(&prefix))
        .collect();
    assert_eq!(warnings.len(), 1, "{text}");
    assert!(warnings[0].contains("KQvK.rtbw"), "{text}");
    assert!(warnings[0].contains(detail), "{text}");
    assert!(
        text.find(warnings[0]).unwrap() < text.find("bestmove ").unwrap(),
        "{text}"
    );
}

/// Used for pinning the formatter-fragment race from BUG-20260804-292.
#[test]
fn complete_bestmove_iterator_ignores_partial_formatter_fragments() {
    assert_eq!(complete_best_moves("info depth 0\nbestmove ").count(), 0);
    assert_eq!(complete_best_moves("bestmove e2e4").count(), 0);
    assert_eq!(
        complete_best_moves("info depth 0\nbestmove e2e4\n").collect::<Vec<_>>(),
        ["e2e4"]
    );
    assert_eq!(
        complete_best_moves("bestmove 0000\r\n").next(),
        Some("0000")
    );
}

/// Used for verifying that `parse_check_option` accepts case-insensitive
/// boolean spellings and rejects other text, and that `floor_power_of_two`
/// rounds hash entry budgets down to a power of two.
#[test]
fn option_helpers_accept_checks_and_floor_hash_budgets() {
    assert_eq!(parse_check_option("true"), Some(true));
    assert_eq!(parse_check_option("OFF"), Some(false));
    assert_eq!(parse_check_option("maybe"), None);
    assert_eq!(floor_power_of_two(1), 1);
    assert_eq!(floor_power_of_two(3), 2);
    assert_eq!(
        floor_power_of_two(5 * TT_ENTRIES_PER_MB),
        4 * TT_ENTRIES_PER_MB
    );
}

/// Used for verifying that an explicit `depth` request maps to that exact
/// alpha-beta depth without a node cap, and that an explicit `movetime`
/// becomes the same hard time limit, less the overhead, for both alpha-beta
/// and MCTS: 25 ms pays the whole 10 ms and keeps 15 ms, more than its quarter.
#[test]
fn explicit_depth_and_movetime_map_to_their_limits() {
    let position = Position::start();
    let depth = GoOptions {
        depth: Some(7),
        ..GoOptions::default()
    };
    let depth_limits = alpha_beta_limits(
        &depth,
        &position,
        DEFAULT_MOVE_OVERHEAD_MS,
        janus_engine::CLOCK_MOVES_TO_GO,
    );
    assert_eq!(depth_limits.depth, 7);
    assert_eq!(depth_limits.max_nodes, 0);

    let timed = GoOptions {
        move_time_ms: Some(25),
        ..GoOptions::default()
    };
    assert_eq!(
        alpha_beta_limits(
            &timed,
            &position,
            DEFAULT_MOVE_OVERHEAD_MS,
            janus_engine::CLOCK_MOVES_TO_GO,
        )
        .hard_time,
        Some(Duration::from_millis(15))
    );
    #[cfg(feature = "mcts")]
    assert_eq!(
        mcts_limits(&timed, &position, DEFAULT_MOVE_OVERHEAD_MS).hard_time,
        Some(Duration::from_millis(15))
    );
}

/// Used for pinning how `go movetime` pays `Move Overhead` (`JAN-TM-01`,
/// `JAN-REVIEW-TM01-ZERO-SLACK`).
///
/// The GUI times `movetime` on its own side of the pipe, and Cute Chess's and
/// fastchess's `st=` controls give no margin, so a deadline at the full
/// `movetime` forfeited on any overshoot. The deadline is a hard bound and
/// pays the overhead in full, as a clock's hard bound does (a lichess bot's
/// 100 ms overhead takes 100 ms off a 200 ms `movetime`, where the earlier
/// quarter cap took 50), but keeps at least a quarter of `movetime` when the
/// overhead would leave less; a zero overhead leaves `movetime` as it was. A
/// pondering search given a `movetime` gets the same deadline once its ponder
/// is resolved.
#[test]
fn movetime_pays_the_whole_move_overhead_down_to_a_quarter() {
    for (movetime, overhead, deadline_micros) in [
        (200, 10, 190_000),
        (200, 100, 100_000),
        (400, 100, 300_000),
        (50, 10, 40_000),
        (14, 10, 4_000),
        (13, 10, 3_250),
        (10, 10, 2_500),
        (1, 10, 250),
        (0, 10, 250),
        (25, 0, 25_000),
        (100, 1_000, 25_000),
    ] {
        assert_eq!(
            movetime_deadline(movetime, overhead),
            Duration::from_micros(deadline_micros),
            "movetime {movetime} overhead {overhead}"
        );
    }
    let position = Position::start();
    let pondering = GoOptions {
        ponder: true,
        move_time_ms: Some(200),
        ..GoOptions::default()
    };
    assert_eq!(
        deadline_budgets(
            &pondering,
            &position,
            DEFAULT_MOVE_OVERHEAD_MS,
            janus_engine::CLOCK_MOVES_TO_GO,
            SearchMode::AlphaBeta,
        ),
        Some((None, Duration::from_millis(190)))
    );
}

/// Used for verifying that a `go` naming only the opponent's clock is timed
/// as though the side to move's clock were spent (`JAN-TM-04`): every limit
/// builder, for both colours, gives exactly the limits of the same `go` with
/// the missing clock written as zero, and they are bounded in time.
#[test]
fn a_missing_clock_for_the_side_to_move_reads_as_spent() {
    let white = Position::start();
    let mut black = Position::start();
    let reply = black.parse_uci_move("e2e4").unwrap();
    black.make_move(reply).unwrap();
    let only = |white_time_ms, black_time_ms| GoOptions {
        white_time_ms,
        black_time_ms,
        black_increment_ms: Some(30),
        white_increment_ms: Some(30),
        ..GoOptions::default()
    };
    for (position, missing, spent) in [
        (&black, only(Some(1_000), None), only(Some(1_000), Some(0))),
        (&white, only(None, Some(1_000)), only(Some(0), Some(1_000))),
    ] {
        let alpha_beta = |options: &GoOptions| {
            let limits = alpha_beta_limits(
                options,
                position,
                DEFAULT_MOVE_OVERHEAD_MS,
                janus_engine::CLOCK_MOVES_TO_GO,
            );
            (limits.depth, limits.soft_time, limits.hard_time)
        };
        assert_eq!(alpha_beta(&missing), alpha_beta(&spent));
        assert!(alpha_beta(&missing).2.is_some());
        #[cfg(feature = "mcts")]
        {
            let mcts = |options: &GoOptions| {
                mcts_limits(options, position, DEFAULT_MOVE_OVERHEAD_MS).hard_time
            };
            assert_eq!(mcts(&missing), mcts(&spent));
            assert!(mcts(&missing).is_some());
        }
        let ponder = |options: &GoOptions| {
            deadline_budgets(
                options,
                position,
                DEFAULT_MOVE_OVERHEAD_MS,
                janus_engine::CLOCK_MOVES_TO_GO,
                SearchMode::AlphaBeta,
            )
        };
        assert_eq!(ponder(&missing), ponder(&spent));
        assert!(ponder(&missing).is_some());
    }
}

/// Used for verifying that `go mate N` sets a mate target and leaves the
/// depth alone (`JAN-UCI-023`).
///
/// The request once mapped to the `2N - 1` plies a mate in N takes. A nominal
/// depth is not a full-width one: reductions and pruning left that search
/// blind to most quiet mates, and on the frozen mate corpus it found 6 of 40
/// mates in two and 4 of 30 in three. A mate search now deepens until the
/// mate is proven, so only an explicit `depth` bounds it, in either order;
/// `mate 0` alone still searches one ply, a huge `N` is kept as the target,
/// and a node cap still applies.
#[test]
fn a_mate_request_sets_a_target_and_leaves_the_depth_alone() {
    let position = Position::start();
    let limits = |options: &GoOptions| {
        alpha_beta_limits(
            options,
            &position,
            DEFAULT_MOVE_OVERHEAD_MS,
            janus_engine::CLOCK_MOVES_TO_GO,
        )
    };
    let mate = |moves: u8| GoOptions {
        mate: Some(moves),
        ..GoOptions::default()
    };

    for moves in [1, 2, 3, u8::MAX] {
        assert_eq!(limits(&mate(moves)).depth, MAX_DEPTH);
        assert_eq!(limits(&mate(moves)).mate_moves(), Some(moves));
    }
    // `mate 0` asks for a mate no search can prove; one ply still answers.
    assert_eq!(limits(&mate(0)).depth, 1);
    assert_eq!(limits(&mate(0)).mate_moves(), Some(0));

    // An explicit `depth` bounds a mate search whichever is larger.
    for depth in [2, 9] {
        let bounded = GoOptions {
            depth: Some(depth),
            mate: Some(3),
            ..GoOptions::default()
        };
        assert_eq!(u64::from(limits(&bounded).depth), depth);
        assert_eq!(limits(&bounded).mate_moves(), Some(3));
    }

    // And a node cap still applies to a mate search.
    let counted = GoOptions {
        mate: Some(4),
        nodes: Some(1_234),
        ..GoOptions::default()
    };
    assert_eq!(limits(&counted).max_nodes, 1_234);
    assert_eq!(limits(&counted).mate_moves(), Some(4));

    // A search without `mate` has no target.
    let plain = GoOptions {
        depth: Some(4),
        ..GoOptions::default()
    };
    assert_eq!(limits(&plain).mate_moves(), None);
}

/// Used for verifying `go mate N` end to end on rows of the frozen mate
/// corpus (`oracle/golden/v1/mate-corpus.tsv`), whose first moves are proven
/// there by an exhaustive solver: the search must end by itself, without
/// `stop`, report `score mate k` with `1 <= k <= N` for the side to move,
/// White or Black, and play the row's move (`JAN-UCI-023`).
///
/// The ten rows are mates in one, two and three, five with each colour to
/// move. Six of the mates in two and three were missed by the old `2N - 1`
/// depth cap (m011, m013, m019, m039, m063, m073); each is solved in at most
/// 13,317 nodes by a release build, so the suite stays quick in debug.
#[test]
fn a_mate_request_finds_corpus_mates_and_stops_by_itself() {
    const ROWS: [&str; 10] = [
        "m001", "m002", "m011", "m013", "m019", "m039", "m063", "m066", "m071", "m073",
    ];
    let corpus = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../oracle/golden/v1/mate-corpus.tsv"),
    )
    .unwrap();
    let rows: Vec<Vec<&str>> = corpus
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split('\t').collect())
        .filter(|fields: &Vec<&str>| ROWS.contains(&fields[0]))
        .collect();
    assert_eq!(rows.len(), ROWS.len());
    let mut colours = [0_usize; 2];

    for row in rows {
        let [id, moves, key, fen] = row[..] else {
            panic!("malformed corpus row {row:?}");
        };
        let moves: i32 = moves.parse().unwrap();
        colours[usize::from(fen.split(' ').nth(1) == Some("b"))] += 1;
        let staged = StagedUci::start();
        staged.send(format!("position fen {fen}\ngo mate {moves}\n"));
        let text = staged.wait_until(Duration::from_secs(60), |text| {
            text.contains("bestmove ") && text.ends_with('\n')
        });
        staged.finish();

        let last_score = text
            .lines()
            .rev()
            .find(|line| line.starts_with("info depth ") && line.contains(" score "))
            .unwrap_or_else(|| panic!("{id}: no scored info line:\n{text}"));
        let mate: i32 = last_score
            .split_once(" score mate ")
            .and_then(|(_, rest)| rest.split(' ').next())
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| panic!("{id}: no mate score: {last_score}"));
        assert!((1..=moves).contains(&mate), "{id}: {last_score}");
        assert!(
            text.contains(&format!("bestmove {key}")),
            "{id}: expected {key}:\n{text}"
        );
    }
    assert_eq!(colours, [5, 5]);
}

/// Used for verifying that a mate in one is found and reported as one.
///
/// The limit arithmetic above says `go mate 1` searches a single ply; this is
/// the other half, that a single ply is enough to see the mate and to say so.
/// `Ra1-a8` is mate against a king with its own pawns on f7, g7 and h7.
#[test]
fn a_mate_in_one_is_found_by_a_mate_one_request() {
    // Staged rather than a whole script at once: a script's `quit` races the
    // search thread, and the answer is then the fallback move at depth 0.
    let staged = StagedUci::start();
    staged.send("position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\ngo mate 1\n");
    let text = staged.wait_until(Duration::from_secs(5), |text| {
        text.contains("bestmove ") && text.ends_with('\n')
    });
    staged.finish();

    assert!(text.contains("score mate 1"), "{text}");
    assert!(text.contains("bestmove a1a8"), "{text}");
    // The instant answer still names the root it visited (`JAN-UCI-022`).
    assert!(text.contains(" nodes 1 "), "{text}");
}

/// Used for verifying `go mate N` where no mate exists: the start position.
///
/// The search cannot prove its target, so it keeps deepening past the one ply
/// a mate in one takes and answers on `stop`, as Stockfish does, without a
/// mate score. The command-line form has no `stop`, which is why it refuses a
/// `go` bounded only by `mate` (`JAN-REVIEW-UCI35-1012`).
#[test]
fn a_mate_request_without_a_mate_searches_until_stop() {
    let staged = StagedUci::start();
    staged.send("position startpos\ngo mate 1\n");
    let early = staged.wait_until(Duration::from_secs(60), |text| {
        text.contains("info depth 4 ") || text.contains("bestmove ")
    });
    assert!(!early.contains("bestmove "), "{early}");
    staged.send("stop\n");
    let text = staged.wait_until(Duration::from_secs(60), |text| {
        text.contains("bestmove ") && text.ends_with('\n')
    });
    staged.finish();

    assert_eq!(count_bestmoves(&text), 1, "{text}");
    assert!(!text.contains(" score mate "), "{text}");
}

/// Used for verifying that `write_search_info` and `write_bestmove` render
/// castling in Chess960 king-takes-rook notation (`e1h1`) when the
/// `UCI_Chess960` flag is set, and that no `wdl` field is emitted when it
/// is disabled.
#[test]
fn wire_move_format_uses_the_uci_chess960_option_for_pv_and_bestmove() {
    let position = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let castle = position.parse_uci_move("e1g1").unwrap();
    let info = SearchInfo {
        depth: 1,
        selective_depth: 1,
        score: 0,
        nodes: 1,
        elapsed: Duration::ZERO,
        hashfull_per_mille: 0,
        tb_hits: 0,
        principal_variation: vec![castle],
        current_move: None,
    };
    let mut output = Vec::new();
    write_search_info(
        &mut output,
        &info,
        1,
        &position,
        true,
        false,
        ScoreScale::Raw,
    )
    .unwrap();
    write_bestmove(&mut output, Some(castle), &[castle], &position, true).unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains(" pv e1h1\n"));
    assert!(text.contains("bestmove e1h1\n"));
    assert!(!text.contains(" wdl "));
}

/// Table hits can shorten the visited line below the nominal search depth.
#[test]
fn seldepth_is_never_below_depth() {
    let position = Position::start();
    for (selective_depth, expected) in [(1, 3), (3, 3), (5, 5)] {
        let info = SearchInfo {
            depth: 3,
            selective_depth,
            score: 0,
            nodes: 63,
            elapsed: Duration::ZERO,
            hashfull_per_mille: 0,
            tb_hits: 0,
            principal_variation: Vec::new(),
            current_move: None,
        };
        let mut output = Vec::new();
        write_search_info(
            &mut output,
            &info,
            1,
            &position,
            false,
            false,
            ScoreScale::Raw,
        )
        .unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(
            text.starts_with(&format!("info depth 3 seldepth {expected} ")),
            "{text}"
        );
    }
}

/// Used for pinning `JAN-UCI-04`: a tablebase verdict is reported as
/// `cp ±(20000 - distance)` and an ordinary score never beyond `±18999`, so the
/// printed order of any two scores is the search's own.
#[test]
fn reported_centipawns_bound_tablebase_verdicts_and_ordinary_scores() {
    use crate::report::reported_centipawns;
    use janus_engine::{MAX_STATIC_SCORE, TB_WIN_SCORE, TB_WIN_THRESHOLD};

    for ordinary in [0, 35, -1_234, 18_999, -18_999] {
        assert_eq!(reported_centipawns(ordinary, ScoreScale::Raw), ordinary);
    }
    assert_eq!(reported_centipawns(19_000, ScoreScale::Raw), 18_999);
    assert_eq!(
        reported_centipawns(MAX_STATIC_SCORE, ScoreScale::Raw),
        18_999
    );
    assert_eq!(
        reported_centipawns(-MAX_STATIC_SCORE, ScoreScale::Raw),
        -18_999
    );
    assert_eq!(reported_centipawns(TB_WIN_SCORE, ScoreScale::Raw), 20_000);
    assert_eq!(
        reported_centipawns(TB_WIN_SCORE - 7, ScoreScale::Raw),
        19_993
    );
    assert_eq!(
        reported_centipawns(-(TB_WIN_SCORE - 7), ScoreScale::Raw),
        -19_993
    );
    assert_eq!(
        reported_centipawns(TB_WIN_THRESHOLD, ScoreScale::Raw),
        19_000
    );
    assert_eq!(reported_centipawns(i32::MIN, ScoreScale::Raw), -20_000);
    let ladder = [
        -TB_WIN_SCORE,
        -TB_WIN_THRESHOLD,
        -TB_WIN_THRESHOLD + 1,
        -1,
        0,
        TB_WIN_THRESHOLD - 1,
        TB_WIN_THRESHOLD,
        TB_WIN_SCORE - 1,
        TB_WIN_SCORE,
    ];
    let reported: Vec<i32> = ladder
        .iter()
        .map(|&score| reported_centipawns(score, ScoreScale::Raw))
        .collect();
    assert!(
        reported.windows(2).all(|pair| pair[0] < pair[1]),
        "{reported:?}"
    );
}

/// Used for verifying that an `info` line for a tablebase win three plies
/// from the root prints `score cp 19997` with a decided WDL triplet, rather
/// than the internal score of about 800,000.
#[test]
fn search_info_reports_a_tablebase_win_in_the_gui_range() {
    let position = Position::start();
    let info = SearchInfo {
        depth: 5,
        selective_depth: 7,
        score: janus_engine::TB_WIN_SCORE - 3,
        nodes: 1,
        elapsed: Duration::ZERO,
        hashfull_per_mille: 0,
        tb_hits: 1,
        principal_variation: Vec::new(),
        current_move: None,
    };
    let mut output = Vec::new();
    // A fitted scale converts ordinary scores only; the verdict prints the same.
    let scale = ScoreScale::for_evaluator(EvaluatorKind::Classical);
    write_search_info(&mut output, &info, 1, &position, false, true, scale).unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains(" score cp 19997 wdl 1000 0 0 "), "{text}");
}

/// Used for building a progress report for the formatter and routing tests.
///
/// # Arguments
///
/// * `mv` - root move being searched
/// * `number` - its one-based number in the search order
///
/// # Returns
///
/// A depth-23 progress snapshot with a score and line that must never be
/// printed.
fn progress_info(mv: Move, number: u16) -> SearchInfo {
    SearchInfo {
        depth: 23,
        selective_depth: 41,
        score: 77,
        nodes: 81_234_567,
        elapsed: Duration::from_millis(5_012),
        hashfull_per_mille: 412,
        tb_hits: 9,
        principal_variation: vec![mv],
        current_move: Some(CurrentRootMove { mv, number }),
    }
}

/// Used for pinning the exact bytes of a progress line (`JAN-UCI-011`): the
/// depth under search, the root move in the caller's castling notation, its
/// number and the work counters, with no score, line, rank or selective depth
/// that a GUI could take for a new evaluation.
#[test]
fn a_progress_line_names_the_root_move_and_carries_no_evaluation() {
    let position = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let quiet = position.parse_uci_move("a1a8").unwrap();
    let castle = position.parse_uci_move("e1g1").unwrap();

    let mut output = Vec::new();
    write_progress_info(&mut output, &progress_info(quiet, 3), &position, false).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "info depth 23 currmove a1a8 currmovenumber 3 nodes 81234567 nps 16208014 \
         hashfull 412 tbhits 9 time 5012\n"
    );

    // The move uses the same castling notation as `pv`.
    let mut standard = Vec::new();
    write_progress_info(&mut standard, &progress_info(castle, 5), &position, false).unwrap();
    assert!(String::from_utf8(standard)
        .unwrap()
        .contains(" currmove e1g1 currmovenumber 5 "));
    let mut chess960 = Vec::new();
    write_progress_info(&mut chess960, &progress_info(castle, 5), &position, true).unwrap();
    let chess960 = String::from_utf8(chess960).unwrap();
    assert!(
        chess960.contains(" currmove e1h1 currmovenumber 5 "),
        "{chess960}"
    );
    for token in [" score ", " pv ", " multipv ", " seldepth ", " wdl "] {
        assert!(!chess960.contains(token), "{chess960}");
    }

    // An iteration report is not a progress line and writes nothing here.
    let mut none = Vec::new();
    let iteration = SearchInfo {
        current_move: None,
        ..progress_info(quiet, 1)
    };
    write_progress_info(&mut none, &iteration, &position, false).unwrap();
    assert!(none.is_empty());
}

/// Used for verifying that a progress report is forwarded as its own event and
/// leaves the duplicate-batch state, and so the final batch, exactly as the
/// last completed iteration left it (`JAN-UCI-011`).
#[test]
fn a_progress_report_does_not_touch_the_iteration_deduplication_state() {
    let (sender, receiver) = mpsc::sync_channel(16);
    let position = Position::start();
    let best = position.parse_uci_move("e2e4").unwrap();
    let result = SearchResult {
        best_move: Some(best),
        score: 23,
        depth: 6,
        selective_depth: 9,
        nodes: 900,
        elapsed: Duration::from_millis(7),
        stopped: false,
        hashfull_per_mille: 2,
        tb_hits: 0,
        principal_variation: vec![best],
    };
    let iteration = search_info_from_result(&result);
    let mut last = Vec::new();
    send_alpha_beta_infos(&sender, 4, std::slice::from_ref(&iteration), &mut last);
    assert_eq!(receiver.try_iter().count(), 1);
    assert_eq!(last, vec![iteration.clone()]);

    // The report arrives as a progress event with the search's identifier, and
    // the remembered batch does not move.
    send_alpha_beta_infos(&sender, 4, &[progress_info(best, 2)], &mut last);
    let events: Vec<_> = receiver.try_iter().collect();
    assert_eq!(events.len(), 1);
    let CoordinatorEvent::AlphaBetaProgress { search_id, info } = &events[0] else {
        panic!("expected a progress event");
    };
    assert_eq!(*search_id, 4);
    assert_eq!(
        info.current_move,
        Some(CurrentRootMove {
            mv: best,
            number: 2
        })
    );
    assert_eq!(last, vec![iteration.clone()]);

    // The same iteration batch is still a duplicate, and a final batch equal
    // to it up to time is still suppressed.
    send_alpha_beta_infos(&sender, 4, std::slice::from_ref(&iteration), &mut last);
    assert_eq!(receiver.try_iter().count(), 0);
    send_final_alpha_beta_infos(&sender, 4, std::slice::from_ref(&result), &mut last);
    assert_eq!(receiver.try_iter().count(), 0);

    // A progress report ahead of the first iteration leaves the state empty,
    // so the first iteration line is still sent.
    let mut fresh = Vec::new();
    send_alpha_beta_infos(&sender, 5, &[progress_info(best, 1)], &mut fresh);
    assert!(fresh.is_empty());
    assert_eq!(receiver.try_iter().count(), 1);
    send_alpha_beta_infos(&sender, 5, std::slice::from_ref(&iteration), &mut fresh);
    assert_eq!(receiver.try_iter().count(), 1);
    assert_eq!(fresh, vec![iteration]);
}

/// Used for pinning the progress interval at the one second the protocol
/// promised a GUI (`JAN-UCI-011`).
#[test]
fn the_progress_interval_is_one_second() {
    assert_eq!(PROGRESS_INTERVAL, Duration::from_secs(1));
}

/// Used for pinning BUG-20260802-257: a later `Eval File` load must not
/// replace an evaluator the operator selected by name.
///
/// Cute Chess sends `Eval` and `Eval File` together at engine start, so an
/// unconditional install on file load silently ran the network for every match
/// configured as `Eval=Classical`. Both directions are pinned because only one
/// of them regressed. Needs the repository network; reports a
/// `fixture skipped:` line and returns early without it.
#[test]
#[ignore = "requires the repository Stockfish UpstreamNNUE network"]
fn fixture_model_upstream_eval_file_does_not_override_an_explicit_classical_selection() {
    let Some(model) = repository_network() else {
        return;
    };
    let model = model.display().to_string();

    let script = format!(
        "uci\nsetoption name Eval value Classical\nsetoption name Eval File value {model}\nisready\nquit\n"
    );
    let text = run_script(&script);
    assert!(
        text.contains("Eval=Classical remains active"),
        "Eval File must not displace an explicit Classical selection: {text}"
    );

    let script = format!("uci\nsetoption name Eval File value {model}\nisready\nquit\n");
    let text = run_script(&script);
    assert!(
        text.contains("loaded evaluator:"),
        "Eval File alone must still install the network: {text}"
    );
}

/// Used for verifying that accepted algorithms must never answer a playable
/// root with `bestmove 0000`. MCTS coverage pins BUG-20260803-270 and runs only
/// when MCTS is available; alpha-beta retains the same checks in every feature
/// configuration.
///
/// A root drawn by the fifty-move rule or insufficient material was once not
/// searched, so the engine reported no best move; since JAN-UCI-006 it is
/// searched like any other root. Forwarding a missing move as `0000` tells an
/// arbiter the engine has no move, which is read as a forfeit. Checkmate and
/// stalemate must still answer `0000`, since no legal move exists there.
#[test]
fn accepted_search_never_answers_a_playable_position_with_a_null_move() {
    for search in COMPILED_SEARCH_MODES {
        for (fen, terminal) in [
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", false),
            ("4k3/8/8/8/8/8/8/3BK3 w - - 0 1", false),
            ("4k3/5q2/8/8/8/8/5Q2/4K3 w - - 100 80", false),
            ("7k/5Q2/5K2/8/8/8/8/8 b - - 0 1", true),
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", true),
        ] {
            let script = format!(
                "uci\nsetoption name Search value {search}\nsetoption name Eval value Classical\nisready\nposition fen {fen}\ngo nodes 2000\nquit\n"
            );
            let text = run_script(&script);
            assert_eq!(count_bestmoves(&text), 1, "{search}: {fen}\n{text}");
            assert_eq!(
                text.contains("bestmove 0000"),
                terminal,
                "only a terminal root answers with a null move: {search}: {fen}\n{text}"
            );
        }
    }
}

#[test]
fn eval_reports_a_score_and_names_the_evaluator() {
    let text = run_script("position startpos\neval\nquit\n");

    let line = text
        .lines()
        .find(|line| line.starts_with("info string eval "))
        .expect("eval must report a line");
    let mut fields = line.split_whitespace().skip(3);
    let score: i32 = fields
        .next()
        .expect("a score follows the keyword")
        .parse()
        .expect("the score is an integer");
    assert_eq!(fields.next(), Some("raw"));
    let raw: i32 = fields
        .next()
        .expect("a raw score follows the keyword")
        .parse()
        .expect("the raw score is an integer");
    assert_eq!(fields.next(), Some("evaluator"));
    assert_eq!(fields.next(), Some("Classical"));
    // The default evaluator on the start position is near balance. A wide
    // bound is deliberate: this pins the units as centipawn-scale and the
    // field order, not a particular evaluation.
    assert!(
        score.abs() < 1_000,
        "start position scored {score}, which is not a balanced evaluation"
    );
    // Classical is not an NNUE evaluator, so the search scale does not apply
    // to it and the two fields must agree. That is the cheapest guard against
    // the scale leaking into a backend it was never measured on.
    assert_eq!(
        score, raw,
        "Classical must not be rescaled: eval {score}, raw {raw}"
    );
}

#[test]
fn eval_follows_the_installed_position() {
    let text = run_script(
        "position startpos\neval\nposition fen 4k3/8/8/8/8/8/8/QQQQK3 w - - 0 1\neval\nquit\n",
    );

    let scores: Vec<i32> = text
        .lines()
        .filter_map(|line| line.strip_prefix("info string eval "))
        .map(|rest| {
            rest.split_whitespace()
                .next()
                .expect("a score follows the keyword")
                .parse()
                .expect("the score is an integer")
        })
        .collect();

    assert_eq!(scores.len(), 2, "each eval must report once");
    assert!(
        scores[1] > scores[0] + 1_000,
        "four extra queens scored {} against the start position's {}",
        scores[1],
        scores[0]
    );
}

/// Used for verifying that static evaluation must describe an admitted
/// position/evaluator request, and that recovery must not depend on unrelated
/// search-only configuration.
#[test]
fn eval_refuses_unsatisfied_inputs_and_recovers_independently_of_search_options() {
    for refused in [
        "position fen",
        "position startpos moves e2e5",
        "setoption name Eval value UpstreamNNUE",
        "setoption name Eval value unknown-evaluator",
        "setoption name Eval File value /path/that/does/not/exist.nnue",
    ] {
        let script = format!(
            "{refused}\neval\nisready\nposition startpos\n\
             setoption name Eval value Classical\nsetoption name Hash value 0\n\
             eval\nquit\n"
        );
        let text = run_script(&script);
        let (before, after) = text.split_once("readyok\n").unwrap();
        assert!(
            before.contains("info string eval refused:"),
            "{refused}: {text}"
        );
        assert!(!before.contains(" raw "), "{refused}: {text}");
        assert!(!after.contains("eval refused:"), "{refused}: {text}");
        assert!(after.contains(" raw "), "{refused}: {text}");
        assert!(after.contains("evaluator Classical\n"), "{refused}: {text}");
    }
}

#[test]
fn eval_with_an_argument_is_refused_by_name() {
    let text = run_script("position startpos\neval now\nquit\n");

    assert!(
        text.contains("eval takes no arguments"),
        "a mistyped argument must be refused by name, not ignored; got {text:?}"
    );
    assert!(
        !text.contains("info string eval "),
        "a refused eval must not also report a score"
    );
}

#[test]
fn a_refused_eval_leaves_the_position_installed() {
    let text =
        run_script("position startpos moves e2e4 e7e5 g1f3\neval bogus\ngo nodes 200\nquit\n");

    let best = text
        .lines()
        .find_map(|line| line.strip_prefix("bestmove "))
        .expect("the go must still search");
    // Black is to move after 1.e4 e5 2.Nf3, so a black move confirms the
    // refused command did not disturb the installed position.
    let origin_rank = best.as_bytes()[1];
    assert!(
        (b'5'..=b'8').contains(&origin_rank),
        "bestmove {best:?} is not a move for the side to move in the installed position"
    );
}

/// Used for verifying that the Stockfish 19 family must be advertised,
/// selectable by name, and auto-detected from a container's header.
///
/// `STRENGTH.md` item (b) ships it as a **new** `Eval` value with
/// `UpstreamNNUE` left intact for comparison, so the combo has to offer both.
#[test]
fn small_is_advertised_and_selectable_by_name() {
    let script = "uci\nsetoption name Eval value SMALLNNUE\nsetoption name Eval value small\n\
                  setoption name Eval value nosuchnet\nquit\n";
    let text = run_script(script);

    assert!(
        text.contains("var SMALLNNUE"),
        "the combo must advertise the small network: {text:?}"
    );
    // Both spellings are accepted and an unknown one is refused by name, so a
    // typo cannot silently leave the previous evaluator selected.
    assert!(
        !text.contains("invalid Eval value: SMALLNNUE"),
        "SMALLNNUE must be accepted: {text:?}"
    );
    assert!(
        !text.contains("invalid Eval value: small"),
        "the short spelling must be accepted: {text:?}"
    );
    assert!(
        text.contains("nosuchnet"),
        "an unknown evaluator must be refused by name: {text:?}"
    );
}

#[test]
fn sf19_is_advertised_and_selectable_by_name() {
    let text = run_script(
        "uci\nsetoption name Eval value SF19NNUE\nsetoption name Eval value sf19\nquit\n",
    );

    let combo = text
        .lines()
        .find(|line| line.starts_with("option name Eval type combo"))
        .expect("the Eval option must be advertised");
    assert!(combo.contains("var SF19NNUE"), "combo was {combo:?}");
    assert!(
        combo.contains("var UpstreamNNUE"),
        "the previous architecture must remain selectable: {combo:?}"
    );
    assert!(
        !text.contains("invalid"),
        "both spellings must be accepted; got {text:?}"
    );
}

/// Used for verifying that a Stockfish 19 container must load through header
/// detection alone and reproduce the reference engine's own numbers.
///
/// Two of the ten reference values from
/// the Stockfish 19 format specification (`INFRA-20260912-532`) are checked **through the UCI
/// surface**, not the library: the start position at `-1` and the
/// `r3k2r/...` position at `-560`. The library already has exact parity on
/// 5,500 positions (INFRA-20260912-532); this pins that the *engine* reaches
/// the same arithmetic through option handling, header detection and the
/// evaluator dispatch. Needs the network under `JANUS_DUMP_DIR`; reports a
/// `fixture skipped:` line and returns early without it.
#[test]
#[ignore = "requires the Stockfish 19 network under JANUS_DUMP_DIR"]
fn fixture_model_sf19_loads_by_header_and_matches_the_reference() {
    /// Used for describing how the network is supplied, for either way it can be missing.
    const HOW: &str = "set JANUS_DUMP_DIR to the fixture directory holding the Stockfish 19 \
                       checkout's nn-1a298aa575a0.nnue";
    let Some(fixtures) = env_or_skip("JANUS_DUMP_DIR", HOW) else {
        return;
    };
    let Some(model) = fixture_or_skip(
        std::path::PathBuf::from(fixtures)
            .join("opponents/stockfish/checkouts/sf_19/src/nn-1a298aa575a0.nnue"),
        HOW,
    ) else {
        return;
    };
    let model = model.display().to_string();

    let script = format!(
        "uci\nsetoption name Eval File value {model}\nposition startpos\neval\n\
         position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1\n\
         eval\nquit\n"
    );
    let text = run_script(&script);

    let reported: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("info string eval "))
        .collect();

    assert_eq!(reported.len(), 2, "each eval must report once: {text:?}");
    // The `raw` field is the evaluator's own output and is what the reference
    // engine produces; `eval` is that scaled by NNUE_SEARCH_SCALE_PERCENT for
    // the search (STR-20260913-550). Pinning `raw` is what makes this a parity
    // check rather than a check of the scale constant.
    assert_eq!(
        reported[0], "-1 raw -1 evaluator SF19NNUE",
        "the start position's reference value, through the engine"
    );
    assert_eq!(
        reported[1], "-560 raw -560 evaluator SF19NNUE",
        "the reference corpus' second position, through the engine"
    );
}

/// Used for checking that live Syzygy options reset every shared-pool worker.
#[test]
fn syzygy_options_reset_shared_worker_search_state() {
    let mut state = EngineState::new();
    state.active_evaluator = JanusEvaluator::Classical;
    state.hash_mb = 1;
    state.search_threads = 2;
    // An installed registry makes a rule change relevant even when it has no
    // files. With no registry, Syzygy options must preserve the warm table.
    state.syzygy = Some(Arc::new(
        janus_engine::syzygy::Tablebases::new("/missing-janus-syzygy-path").unwrap(),
    ));
    state.rebuild_alpha_beta(&mut Vec::new()).unwrap();
    let position = Position::start();
    let limits = SearchLimits::depth(4);
    state.alpha_beta[1]
        .search(&position, limits.clone())
        .unwrap();
    handle_set_option(&mut state, "Syzygy50MoveRule", "false", &mut Vec::new()).unwrap();
    let actual = state.alpha_beta[1]
        .search(&position, limits.clone())
        .unwrap();
    let mut fresh = alpha_beta_workers(&JanusEvaluator::Classical, 2, 1, None);
    let expected = fresh[1].search(&position, limits).unwrap();
    assert_eq!(actual.score, expected.score);
    assert_eq!(actual.nodes, expected.nodes);
    assert_eq!(actual.principal_variation, expected.principal_variation);
}

/// Used for verifying that duplicate final batches are omitted only when every
/// rendered value agrees.
#[test]
fn final_alpha_beta_info_suppresses_only_wire_identical_batches() {
    let (sender, receiver) = mpsc::sync_channel(16);
    let position = Position::start();
    let best = position.parse_uci_move("e2e4").unwrap();
    let result = SearchResult {
        best_move: Some(best),
        score: 23,
        depth: 3,
        selective_depth: 5,
        nodes: 100,
        elapsed: Duration::from_micros(1200),
        stopped: false,
        hashfull_per_mille: 2,
        tb_hits: 1,
        principal_variation: vec![best],
    };
    let mut last = Vec::new();
    let info = search_info_from_result(&result);
    send_alpha_beta_infos(&sender, 7, &[info], &mut last);
    assert_eq!(receiver.try_iter().count(), 1);
    let mut final_result = result;
    final_result.elapsed = Duration::from_micros(1999);
    let cached = last.clone();
    send_alpha_beta_infos(
        &sender,
        7,
        &[search_info_from_result(&final_result)],
        &mut last,
    );
    assert_eq!(receiver.try_iter().count(), 0);
    assert_eq!(
        last, cached,
        "sub-millisecond duplicates preserve the cache"
    );
    final_result.elapsed = Duration::from_millis(2);
    send_alpha_beta_infos(
        &sender,
        7,
        &[search_info_from_result(&final_result)],
        &mut last,
    );
    assert_eq!(
        receiver.try_iter().count(),
        1,
        "iteration time changes are sent"
    );
    let cached = last.clone();
    final_result.elapsed = Duration::from_millis(3);
    send_final_alpha_beta_infos(&sender, 7, std::slice::from_ref(&final_result), &mut last);
    assert_eq!(receiver.try_iter().count(), 0);
    assert_eq!(last, cached, "time-only final reports preserve the cache");
    final_result.nodes += 1;
    send_final_alpha_beta_infos(&sender, 7, std::slice::from_ref(&final_result), &mut last);
    let events: Vec<_> = receiver.try_iter().collect();
    assert_eq!(events.len(), 1);
    let CoordinatorEvent::AlphaBetaInfo { info, .. } = &events[0] else {
        panic!("expected info");
    };
    assert_eq!(info.nodes, final_result.nodes);
    assert_eq!(info.principal_variation, final_result.principal_variation);
    // A new search always has a fresh cache and emits its first/final line.
    send_final_alpha_beta_infos(&sender, 8, &[final_result], &mut Vec::new());
    assert_eq!(receiver.try_iter().count(), 1);
}

/// Used for verifying that changing any rank emits the complete final `MultiPV`
/// batch in ranked order.
#[test]
fn changed_final_multi_pv_retains_every_rank_and_authoritative_fields() {
    let (sender, receiver) = mpsc::sync_channel(16);
    let position = Position::start();
    let moves = ["e2e4", "d2d4"].map(|text| position.parse_uci_move(text).unwrap());
    let mut results: Vec<_> = moves
        .iter()
        .map(|&best| SearchResult {
            best_move: Some(best),
            score: 23,
            depth: 3,
            selective_depth: 5,
            nodes: 100,
            elapsed: Duration::from_millis(1),
            stopped: false,
            hashfull_per_mille: 2,
            tb_hits: 0,
            principal_variation: vec![best],
        })
        .collect();
    let mut last = Vec::new();
    send_final_alpha_beta_infos(&sender, 9, &results, &mut last);
    assert_eq!(receiver.try_iter().count(), 2);
    send_final_alpha_beta_infos(&sender, 9, &results, &mut last);
    assert_eq!(receiver.try_iter().count(), 0);
    results[1].score -= 1;
    results[1].principal_variation = vec![position.parse_uci_move("g1f3").unwrap()];
    results[1].elapsed = Duration::from_millis(2);
    results[1].hashfull_per_mille = 3;
    results[1].tb_hits = 1;
    results[1].selective_depth = 6;
    send_final_alpha_beta_infos(&sender, 9, &results, &mut last);
    let events: Vec<_> = receiver.try_iter().collect();
    assert_eq!(events.len(), 2);
    for (index, event) in events.iter().enumerate() {
        let CoordinatorEvent::AlphaBetaInfo {
            search_id,
            multipv,
            info,
        } = event
        else {
            panic!("expected info");
        };
        assert_eq!(*search_id, 9);
        assert_eq!(*multipv, index + 1);
        assert_eq!(*info, search_info_from_result(&results[index]));
    }
}

/// Used for verifying that a `MultiPV` above the legal move count is accepted
/// and reports exactly one line per legal root move (`JAN-UCI-07`): 20 from
/// the start position, never a line 21.
#[test]
fn multi_pv_above_the_legal_move_count_reports_every_root_move_once() {
    let staged = StagedUci::start();
    staged.send(
        "setoption name Eval value Classical\nsetoption name MultiPV value 64\nposition startpos\ngo depth 3\n",
    );
    let text = staged.wait_until(Duration::from_secs(20), |text| {
        text.contains("bestmove ") && text.ends_with('\n')
    });
    staged.finish();
    assert!(!text.contains("invalid MultiPV"), "{text}");
    let last_depth: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("info depth 3 "))
        .collect();
    let ranks: Vec<usize> = last_depth
        .iter()
        .filter_map(|line| {
            let mut fields = line.split(' ');
            fields.find(|field| *field == "multipv")?;
            fields.next()?.parse().ok()
        })
        .collect();
    assert_eq!(ranks, (1..=20).collect::<Vec<_>>(), "{text}");
    let mut moves: Vec<&str> = last_depth
        .iter()
        .filter_map(|line| line.split(" pv ").nth(1)?.split(' ').next())
        .collect();
    moves.sort_unstable();
    moves.dedup();
    assert_eq!(moves.len(), 20, "{text}");
}

/// Used for verifying that a reported line stops before its first move that
/// is not legal where it is played (`JAN-UCI-15`): `Rh1-e1` pins the knight on
/// e7, so `Ne7-c6` is pseudo-legal but leaves the black king in check.
#[test]
fn a_reported_line_stops_before_its_first_illegal_move() {
    let root = Position::from_fen("4k3/4n3/8/8/8/8/8/K6R w - - 0 1").unwrap();
    let pin = root.parse_uci_move("h1e1").unwrap();
    let mut pinned = root.clone();
    let _ = pinned.make_move(pin).unwrap();
    let illegal = pinned
        .pseudo_legal_moves()
        .into_iter()
        .find(|mv| mv.to_string() == "e7c6")
        .expect("the pinned knight's move is pseudo-legal");
    assert!(!pinned.legal_moves().contains(&illegal));
    let reply = pinned.parse_uci_move("e8d8").unwrap();

    let mut output = Vec::new();
    write_pv(&mut output, &root, &[pin, illegal, reply], false).unwrap();
    assert_eq!(String::from_utf8(output).unwrap(), " h1e1");
    let mut output = Vec::new();
    write_pv(&mut output, &root, &[pin, reply], false).unwrap();
    assert_eq!(String::from_utf8(output).unwrap(), " h1e1 e8d8");
}

/// Used for verifying that MCTS writes the WDL triplet directly after the
/// score on every line, the best and the runner-ups alike, where alpha-beta
/// writes it (`JAN-UCI-12`).
#[cfg(feature = "mcts")]
#[test]
fn mcts_info_lines_put_wdl_directly_after_the_score() {
    let staged = StagedUci::start();
    staged.send(
        "setoption name Search value MCTS\nsetoption name UCI_ShowWDL value true\nsetoption name MultiPV value 3\nposition startpos\ngo nodes 400\n",
    );
    let text = staged.wait_until(Duration::from_secs(20), |text| {
        text.contains("bestmove ") && text.ends_with('\n')
    });
    staged.finish();
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("info depth "))
        .collect();
    assert!(
        lines.iter().any(|line| line.contains(" multipv 2 ")),
        "{text}"
    );
    for line in lines {
        let fields: Vec<&str> = line.split(' ').collect();
        let wdl = fields
            .iter()
            .position(|field| *field == "wdl")
            .unwrap_or_else(|| panic!("no wdl: {line}"));
        assert_eq!(fields[wdl - 3], "score", "{line}");
        assert!(["cp", "mate"].contains(&fields[wdl - 2]), "{line}");
        assert!(
            fields[wdl + 1..wdl + 4]
                .iter()
                .all(|field| field.parse::<u16>().is_ok()),
            "{line}"
        );
        assert_eq!(fields[wdl + 4], "nodes", "{line}");
    }
}

/// Verifies that proof distance and sign survive the search-to-UCI path.
/// The losing move's PV stops before the opponent delivers mate.
#[cfg(feature = "mcts")]
#[test]
fn mcts_reports_proven_mate_distances() {
    let setup = "setoption name Search value MCTS\nsetoption name Eval value Classical\nsetoption name UCI_ShowWDL value true\n";
    let (info, best) = super::final_info_and_bestmove(&format!(
        "{setup}position fen k7/8/1K6/8/8/8/8/1Q6 w - - 0 1\ngo nodes 100\n"
    ));
    assert!(info.contains(" score mate 2 wdl 1000 0 0 "), "{info}");
    assert!(info.ends_with(" pv b1a1 a8b8 a1h8"), "{info}");
    assert!(best.starts_with("b1a1"), "{best}");

    let (info, best) = super::final_info_and_bestmove(&format!(
        "{setup}position fen 8/8/8/8/8/1qk5/8/K6R w - - 0 1\ngo nodes 100 searchmoves h1h6\n"
    ));
    assert!(info.contains(" score mate -1 wdl 0 0 1000 "), "{info}");
    assert!(info.ends_with(" pv h1h6"), "{info}");
    assert_eq!(best, "h1h6");
}

/// A proven best move and an estimated runner-up keep their own scores.
#[cfg(feature = "mcts")]
#[test]
fn mcts_multipv_keeps_estimates_when_the_best_move_is_proven() {
    let staged = StagedUci::start();
    staged.send(concat!(
        "setoption name Search value MCTS\nsetoption name Eval value Classical\n",
        "setoption name MultiPV value 2\nsetoption name UCI_ShowWDL value true\n",
        "position fen k7/8/1K6/8/8/8/8/1Q6 w - - 0 1\n",
        "go nodes 100 searchmoves b1a1 b1b2\n",
    ));
    let text = staged.wait_until(Duration::from_secs(20), |text| {
        complete_best_moves(text).count() == 1
    });
    staged.finish();
    let lines: Vec<_> = text
        .lines()
        .filter(|line| line.starts_with("info depth "))
        .collect();
    let [.., first, second] = lines.as_slice() else {
        panic!("expected two MultiPV lines: {text}");
    };
    assert!(
        first.contains(" multipv 1 score mate 2 wdl 1000 0 0 "),
        "{text}"
    );
    assert!(first.ends_with(" pv b1a1 a8b8 a1h8"), "{text}");
    assert!(second.contains(" multipv 2 score cp "), "{text}");
    assert!(second.ends_with(" pv b1b2"), "{text}");
}

/// A visited runner-up with a draw proof gets certain-draw WDL.
#[cfg(feature = "mcts")]
#[test]
fn mcts_multipv_reports_a_proven_draw_on_its_own_line() {
    let root = Position::from_fen("k7/8/1K6/8/8/8/8/1Q6 w - - 0 1").unwrap();
    let best = root.parse_uci_move("b1b2").unwrap();
    let stalemate = root.parse_uci_move("b6a6").unwrap();
    let snapshot = MctsResult {
        best_move: Some(best),
        principal_variation: vec![best],
        simulations: 3,
        tree_nodes: 3,
        tree_edges: 2,
        tree_edge_limit: 218,
        tree_capacity_exhausted: false,
        root_visits: 3,
        value: 0.3,
        outcome: None,
        root_moves: vec![
            RootMove {
                mv: best,
                visits: 1,
                value: 0.9,
                proof: None,
                prior: 0.5,
            },
            RootMove {
                mv: stalemate,
                visits: 1,
                value: 0.0,
                proof: Some((GameOutcome::Draw, 1)),
                prior: 0.5,
            },
        ],
    };
    let mut output = Vec::new();
    write_mcts_info(
        &mut output,
        &snapshot,
        Duration::ZERO,
        &root,
        false,
        true,
        2,
    )
    .unwrap();
    let text = String::from_utf8(output).unwrap();
    let lines: Vec<_> = text.lines().collect();
    let [first, second] = lines.as_slice() else {
        panic!("expected two MultiPV lines: {text}");
    };
    assert!(first.contains(" multipv 1 score cp "), "{text}");
    assert!(
        second.contains(" multipv 2 score cp 0 wdl 0 1000 0 "),
        "{text}"
    );
    assert!(second.ends_with(" pv b6a6"), "{text}");
}

/// Used for verifying that real UCI jobs retain final info while omitting an
/// identical final batch.
#[test]
fn completed_uci_searches_do_not_repeat_the_final_info_batch() {
    for (threads, multipv) in [(1, 1), (2, 1), (1, 3), (2, 3)] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Eval value Classical\nsetoption name Threads value {threads}\nsetoption name MultiPV value {multipv}\nposition startpos\ngo depth 2 nodes 2048\n"
        ));
        let text = staged.wait_until(Duration::from_secs(5), |text| {
            text.contains("bestmove ") && text.ends_with('\n')
        });
        staged.finish();
        assert_eq!(text.matches("bestmove ").count(), 1, "{text}");
        let infos: Vec<_> = text
            .lines()
            .filter(|line| line.starts_with("info depth "))
            .collect();
        assert!(infos.len() >= multipv, "{text}");
        let final_batch = &infos[infos.len() - multipv..];
        for (rank, line) in final_batch.iter().enumerate() {
            assert!(line.contains(&format!(" multipv {} ", rank + 1)), "{text}");
        }
        if infos.len() >= 2 * multipv {
            assert_ne!(
                &infos[infos.len() - 2 * multipv..infos.len() - multipv],
                final_batch,
                "{text}"
            );
        }
    }
}

/// Used for verifying that a completed `go depth` never repeats its last report
/// with only the clock advanced (JAN-UCI-FINAL-TIMING).
///
/// The final batch was suppressed only when equal to the last one after
/// rounding `time` to the millisecond, so whenever the millisecond ticked
/// between the last iteration and the result, the same line came twice.
/// Fifty searches give the tick many chances.
#[test]
fn a_final_report_is_not_repeated_for_a_later_time_alone() {
    let staged = StagedUci::start();
    staged.send("setoption name Eval value Classical\nposition startpos\n");
    for search in 1..=50 {
        staged.send("go depth 6\n");
        staged.wait_until(Duration::from_secs(30), |text| {
            count_bestmoves(text) == search && text.ends_with('\n')
        });
    }
    let text = staged.finish();
    for search in text
        .split("bestmove ")
        .filter(|part| part.contains("info depth "))
    {
        let reports: Vec<_> = search
            .lines()
            .filter(|line| line.starts_with("info depth "))
            .map(without_timing)
            .collect();
        assert_eq!(
            reports.last().map(|line| line.contains("depth 6 ")),
            Some(true),
            "{search}"
        );
        for pair in reports.windows(2) {
            assert_ne!(
                pair[0], pair[1],
                "a report repeated with only its timing changed"
            );
        }
    }
}

/// Used for verifying that the timing filter removes exactly the clock-driven
/// fields.
#[test]
fn the_timing_filter_keeps_everything_but_time_and_nps() {
    assert_eq!(
        without_timing("info depth 6 seldepth 9 score cp 20 nodes 900 nps 45000 time 20 pv e2e4"),
        "info depth 6 seldepth 9 score cp 20 nodes 900 pv e2e4"
    );
}

/// Used for verifying that a final batch that moved only in time is not sent,
/// and one that moved in any other field is, deterministically
/// (JAN-UCI-FINAL-TIMING).
///
/// The process test above needs the millisecond to tick inside a window of
/// microseconds, so it catches the old behaviour only sometimes; this pins
/// the rule itself.
#[test]
fn a_final_batch_is_sent_only_when_more_than_its_time_moved() {
    let (sender, receiver) = mpsc::sync_channel(16);
    let position = Position::start();
    let best = position.parse_uci_move("e2e4").unwrap();
    let mut result = SearchResult {
        best_move: Some(best),
        score: 23,
        depth: 6,
        selective_depth: 9,
        nodes: 900,
        elapsed: Duration::from_millis(7),
        stopped: false,
        hashfull_per_mille: 2,
        tb_hits: 0,
        principal_variation: vec![best],
    };
    let mut last = vec![SearchInfo {
        elapsed: Duration::from_millis(5),
        ..search_info_from_result(&result)
    }];
    send_final_alpha_beta_infos(&sender, 9, std::slice::from_ref(&result), &mut last);
    assert_eq!(receiver.try_iter().count(), 0);

    result.nodes += 1;
    send_final_alpha_beta_infos(&sender, 9, std::slice::from_ref(&result), &mut last);
    assert_eq!(receiver.try_iter().count(), 1);
    assert_eq!(last, vec![search_info_from_result(&result)]);
}

/// Used for verifying that a move no completed iteration produced is not
/// reported as a search result, while a position without moves still is
/// (JAN-UCI-007).
///
/// A search stopped before depth 1 completed answers with a legal move it
/// never searched; reporting it printed `info depth 0 … score cp 0 … pv
/// <move>`, a score nothing computed. Stalemate also reports depth zero, but
/// its `cp 0` is the verdict, and it has no move.
#[test]
fn an_unsearched_fallback_move_sends_no_final_report() {
    let (sender, receiver) = mpsc::sync_channel(16);
    let position = Position::start();
    let fallback = position.legal_moves().first().copied().unwrap();
    let result = SearchResult {
        best_move: Some(fallback),
        score: 0,
        depth: 0,
        selective_depth: 0,
        nodes: 0,
        elapsed: Duration::from_millis(1),
        stopped: true,
        hashfull_per_mille: 0,
        tb_hits: 0,
        principal_variation: vec![fallback],
    };
    let mut last = Vec::new();
    send_final_alpha_beta_infos(&sender, 3, std::slice::from_ref(&result), &mut last);
    assert_eq!(receiver.try_iter().count(), 0);
    assert!(last.is_empty());

    let stalemate = SearchResult {
        best_move: None,
        principal_variation: Vec::new(),
        stopped: false,
        ..result
    };
    send_final_alpha_beta_infos(&sender, 3, std::slice::from_ref(&stalemate), &mut last);
    assert_eq!(receiver.try_iter().count(), 1);
}

/// Used for verifying the wire output of a search stopped before depth 1
/// (JAN-UCI-007): no `info depth 0` line, an `info string` saying the move is
/// unsearched, and still exactly one legal `bestmove`.
///
/// `go nodes 1` stops deterministically before the first iteration ends. The
/// scripted `go depth 5` then `quit` is the reported case; there the search
/// may or may not finish an iteration first, and neither outcome may print a
/// depth-0 report.
#[test]
fn a_search_stopped_before_depth_one_reports_no_fabricated_score() {
    let staged = StagedUci::start();
    staged.send("setoption name Eval value Classical\nposition startpos\ngo nodes 1\n");
    staged.wait_until(Duration::from_secs(10), |text| {
        text.contains("bestmove ") && text.ends_with('\n')
    });
    let text = staged.finish();
    assert!(
        !text.lines().any(|line| line.starts_with("info depth ")),
        "{text}"
    );
    assert!(
        text.contains(
            "info string search stopped before depth 1 completed; the move is unsearched\n"
        ),
        "{text}"
    );
    let best = text
        .lines()
        .find_map(|line| line.strip_prefix("bestmove "))
        .unwrap();
    let best = best.split(' ').next().unwrap();
    assert!(Position::start().parse_uci_move(best).is_ok(), "{text}");

    for _ in 0..20 {
        let text = run_script("position startpos\ngo depth 5\nquit\n");
        assert!(
            !text.lines().any(|line| line.starts_with("info depth 0 ")),
            "{text}"
        );
        assert_eq!(count_bestmoves(&text), 1, "{text}");
    }
}

/// Emits the finished first rank without a depth-zero placeholder for rank two.
#[test]
fn interrupted_first_multi_pv_batch_reports_only_the_searched_rank() {
    for (threads, nodes) in [(1, 40), (2, 80)] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Eval value Classical\nsetoption name Threads value {threads}\nsetoption name MultiPV value 2\nposition startpos\ngo nodes {nodes}\n"
        ));
        staged.wait_until(Duration::from_secs(10), |text| {
            text.contains("bestmove ") && text.ends_with('\n')
        });
        let text = staged.finish();
        let infos: Vec<_> = text
            .lines()
            .filter(|line| line.starts_with("info depth "))
            .collect();
        assert_eq!(infos.len(), 1, "{text}");
        assert!(infos[0].starts_with("info depth 1 "), "{text}");
        assert!(infos[0].contains(" multipv 1 "), "{text}");
        assert!(infos[0].ends_with(" pv b1c3"), "{text}");
        assert_eq!(complete_best_moves(&text).collect::<Vec<_>>(), ["b1c3"]);
        assert!(!text.contains("unsearched"), "{text}");
    }
}

/// MCTS must label every legal zero-work fallback and omit its fictitious score.
#[cfg(feature = "mcts")]
#[test]
fn audit06_mcts_zero_work_is_explicitly_unsearched() {
    for command in ["go nodes 1 wtime 0", "go wtime 50 btime 50"] {
        let staged = StagedUci::start();
        staged.send(format!(
            "setoption name Search value MCTS\nsetoption name Eval value Classical\nposition startpos\n{command}\n"
        ));
        staged.wait_until(Duration::from_secs(10), |text| text.contains("bestmove "));
        let text = staged.finish();
        assert!(text.contains("the move is unsearched"), "{command}: {text}");
        assert!(
            !text.lines().any(|line| line.starts_with("info depth ")),
            "{text}"
        );
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("bestmove "))
                .count(),
            1
        );
        let best = text
            .lines()
            .find_map(|line| line.strip_prefix("bestmove "))
            .unwrap();
        assert!(Position::start()
            .parse_uci_move(best.split_whitespace().next().unwrap())
            .is_ok());
    }
}
