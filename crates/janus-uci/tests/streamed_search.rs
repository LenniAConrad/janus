//! Process regressions for pipelined work, input back-pressure and clean EOF.

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Owns the real engine and its output reader, including teardown on assertion failure.
struct Session {
    /// Child whose input remains open until explicit shutdown.
    child: Child,
    /// Complete output records timestamped by the pipe reader.
    lines: Receiver<(Instant, String)>,
    /// Reader reclaimed after the child exits or is killed.
    reader: Option<JoinHandle<()>>,
}

impl Session {
    /// Starts a small Classical session and completes memory admission before testing.
    fn start() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_janus"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (sender, lines) = mpsc::channel();
        let reader = thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if sender.send((Instant::now(), line.unwrap())).is_err() {
                    break;
                }
            }
        });
        let mut session = Self {
            child,
            lines,
            reader: Some(reader),
        };
        session.send("setoption name Hash value 1\nsetoption name Eval value Classical\nisready\n");
        session.through(|line, _| line == "readyok");
        session
    }

    /// Writes the entire supplied batch before consuming any result.
    fn send(&mut self, text: &str) {
        self.child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
    }

    /// Collects complete records through a predicate under one absolute deadline.
    fn through(&self, mut done: impl FnMut(&str, Instant) -> bool) -> Vec<String> {
        let deadline = Instant::now() + Duration::from_secs(120);
        let mut output = Vec::new();
        loop {
            let (received_at, line) = self
                .lines
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|error| panic!("engine failed to answer: {error}; {output:?}"));
            let finished = done(&line, received_at);
            output.push(line);
            if finished {
                return output;
            }
        }
    }

    /// Waits for a declared number of ordered bestmoves.
    fn results(&self, count: usize) -> Vec<String> {
        let mut seen = 0;
        self.through(|line, _| {
            seen += usize::from(line.starts_with("bestmove "));
            seen == count
        })
    }

    /// Requires normal shutdown and no additional search replies.
    fn finish(mut self) {
        self.send("quit\n");
        assert!(self
            .finish_at_eof()
            .iter()
            .all(|line| !line.starts_with("bestmove ")));
    }

    /// Closes stdin and waits under a deadline for the remaining replies and exit.
    fn finish_at_eof(mut self) -> Vec<String> {
        self.child.stdin.take();
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success());
                break;
            }
            assert!(Instant::now() < deadline, "engine did not exit");
            thread::sleep(Duration::from_millis(10));
        }
        self.reader.take().unwrap().join().unwrap();
        self.lines.try_iter().map(|(_, line)| line).collect()
    }
}

impl Drop for Session {
    /// Reaps the child and reader even when a regression assertion fails.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

/// Forty pipelined searches reach depth six, and each diagnostic stays with its answer.
#[test]
fn forty_bounded_searches_finish_in_one_input_batch() {
    let mut session = Session::start();
    let search = "position startpos\ngo depth 6\n";
    let batch = format!(
        "{}go nodes -5\nposition startpos\ngo depth 6 foo bar\n{}",
        search.repeat(20),
        search.repeat(19)
    );
    session.send(&batch);
    let lines = session.results(41);
    let refusal = "info string invalid command: invalid go nodes value";
    let ignored = "info string ignored unsupported go tokens: foo bar";
    for (index, response) in lines
        .split_inclusive(|line| line.starts_with("bestmove "))
        .enumerate()
    {
        if index == 20 {
            assert_eq!(response, [refusal, "bestmove 0000"]);
        } else {
            assert!(
                response
                    .iter()
                    .any(|line| line.starts_with("info depth 6 ")),
                "unsearched or interrupted result: {response:?}"
            );
            assert_ne!(response.last().unwrap(), "bestmove 0000");
            assert!(response.iter().all(|line| line != refusal), "{response:?}");
        }
        if index == 21 {
            assert_eq!(response[0], ignored);
            assert!(response[1].starts_with("info depth "), "{response:?}");
        } else {
            assert!(response.iter().all(|line| line != ignored), "{response:?}");
        }
    }
    session.finish();
}

/// A timed request starts its own budget after the preceding search finishes.
#[test]
fn queued_timed_search_gets_its_own_clock() {
    let mut session = Session::start();
    session.send("position startpos\ngo movetime 300\ngo movetime 300\n");
    let mut bestmoves = Vec::new();
    session.through(|line, received_at| {
        if line.starts_with("bestmove ") {
            bestmoves.push(received_at);
        }
        bestmoves.len() == 2
    });
    let gap = bestmoves[1].duration_since(bestmoves[0]);
    assert!(
        gap >= Duration::from_millis(200),
        "second bestmove arrived only {gap:?} after the first"
    );
    session.finish();
}

/// Ordered root restrictions make misassociated replies visible across queue capacity.
#[test]
fn bounded_searches_keep_their_positions_and_root_restrictions() {
    let mut session = Session::start();
    let cases = [
        ("", "e2e4"),
        (" moves e2e4", "e7e5"),
        (" moves d2d4 d7d5", "c2c4"),
        (" moves g1f3 d7d5 g2g3", "g8f6"),
    ];
    let mut batch = String::new();
    for (history, mv) in cases.iter().cycle().take(40) {
        writeln!(
            batch,
            "position startpos{history}\ngo depth 6 searchmoves {mv}"
        )
        .unwrap();
    }
    session.send(&batch);
    let lines = session.results(40);
    let actual: Vec<_> = lines
        .iter()
        .filter_map(|line| line.strip_prefix("bestmove "))
        .map(|line| line.split_ascii_whitespace().next().unwrap())
        .collect();
    assert_eq!(
        actual,
        cases
            .iter()
            .map(|(_, mv)| *mv)
            .cycle()
            .take(40)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.starts_with("info depth 6 "))
            .count(),
        40
    );
    session.finish();
}

/// A bounded search must see stop even when ordinary commands fill its queue.
#[test]
fn stop_is_honoured_behind_a_flood_during_a_bounded_search() {
    let mut session = Session::start();
    session.send("position startpos\ngo depth 1\n");
    session.results(1);

    session.send("go movetime 3000\n");
    session.through(|line, _| line.starts_with("info depth 1 "));
    let mut commands = "debug off\n".repeat(200);
    commands.push_str("stop\n");
    let sent = Instant::now();
    session.send(&commands);
    let mut bestmove = None;
    session.through(|line, received_at| {
        if line.starts_with("bestmove ") {
            bestmove = Some(received_at);
        }
        bestmove.is_some()
    });
    let elapsed = bestmove
        .unwrap()
        .checked_duration_since(sent)
        .expect("search finished before the flood and stop were sent");
    assert!(
        elapsed < Duration::from_millis(500),
        "bestmove arrived {elapsed:?} after sending the flood and stop"
    );
    session.finish();
}

/// A flood behind an infinite search applies every update without ending the process.
#[test]
fn two_hundred_options_apply_backpressure_without_exiting() {
    let mut session = Session::start();
    let mut batch = String::from("go infinite\n");
    for _ in 0..200 {
        batch.push_str("setoption name Move Overhead value 0\n");
    }
    batch.push_str("isready\n");
    session.send(&batch);
    let lines = session.through(|line, _| line == "readyok");
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.starts_with("bestmove "))
            .count(),
        1
    );
    session.send("position startpos\ngo depth 6\n");
    assert!(session
        .results(1)
        .iter()
        .any(|line| line.starts_with("info depth 6 ")));
    session.finish();
}

/// Immediate cancellation still produces an evaluated root iteration.
#[test]
fn immediate_stop_searches_depth_one_before_answering() {
    let mut session = Session::start();
    session.send("position startpos\ngo infinite\nstop\n");
    let lines = session.results(1);
    assert!(
        lines.iter().any(|line| line.starts_with("info depth 1 ")),
        "{lines:?}"
    );
    session.finish();
}

/// Extracts best moves in protocol order regardless of optional ponder moves.
fn bestmoves(lines: &[String]) -> Vec<&str> {
    lines
        .iter()
        .filter_map(|line| line.strip_prefix("bestmove "))
        .map(|result| result.split_ascii_whitespace().next().unwrap())
        .collect()
}

/// Closing stdin after perft still yields the complete exact total.
#[test]
fn piped_perft_finishes_at_eof() {
    let mut session = Session::start();
    session.send("position startpos\ngo perft 4\n");
    let lines = session.finish_at_eof();
    assert!(
        lines
            .iter()
            .any(|line| line == "info string perft nodes 197281"),
        "{lines:?}"
    );
    assert_eq!(
        lines.last().map(String::as_str),
        Some("info string perft complete")
    );
    assert!(bestmoves(&lines).is_empty(), "{lines:?}");
}

/// A display queued behind perft appears after the exact node total.
#[test]
fn display_waits_for_perft_totals() {
    let mut session = Session::start();
    let fen = format!("info string d fen {}", janus_core::START_FEN);
    session.send("position startpos\ngo perft 4 stockfish\nd\n");
    let lines = session.through(|line, _| line == fen);
    assert!(
        lines.iter().any(|line| line == "Nodes searched: 197281"),
        "{lines:?}"
    );
    session.finish();
}

/// A display queued behind bench appears after the frozen full-corpus signature.
#[test]
fn display_waits_for_bench_signature() {
    let signature = include_str!("../../../oracle/golden/v1/bench-signature.txt")
        .lines()
        .find_map(|line| line.strip_prefix("classical\t"))
        .unwrap();
    let expected = format!("info string bench {signature}");
    let mut session = Session::start();
    let fen = format!("info string d fen {}", janus_core::START_FEN);
    session.send("setoption name Hash value 32\nbench\nd\n");
    let lines = session.through(|line, _| line == fen);
    assert!(lines.contains(&expected), "{lines:?}");
    session.finish();
}

/// EOF drains both bounded searches to their requested depths in script order.
#[test]
fn piped_bounded_go_commands_finish_in_order() {
    let mut session = Session::start();
    session.send(concat!(
        "position startpos\ngo depth 4 searchmoves e2e4\n",
        "position startpos moves e2e4\ngo depth 5 searchmoves e7e5\n",
    ));
    let lines = session.finish_at_eof();
    assert_eq!(bestmoves(&lines), ["e2e4", "e7e5"], "{lines:?}");
    let (first, second) = lines.split_at(
        lines
            .iter()
            .position(|line| line.starts_with("bestmove "))
            .unwrap(),
    );
    assert!(
        first.iter().any(|line| line.starts_with("info depth 4 ")),
        "{lines:?}"
    );
    assert!(
        second.iter().any(|line| line.starts_with("info depth 5 ")),
        "{lines:?}"
    );
}

/// With no further commands, EOF releases an active infinite, ponder or
/// positive mate-only search and emits its one owed terminal reply.
#[test]
fn eof_releases_an_active_infinite_ponder_or_mate_only_search() {
    for mode in ["infinite", "ponder depth 1", "mate 1"] {
        let mut session = Session::start();
        session.send(&format!("go {mode} searchmoves e2e4\n"));
        let lines = session.finish_at_eof();
        assert_eq!(bestmoves(&lines), ["e2e4"], "go {mode}: {lines:?}");
    }
}

/// EOF also releases jobs admitted while draining the queue. Distinct root
/// restrictions expose missing, repeated or reordered replies.
#[test]
fn eof_releases_queued_infinite_ponder_and_mate_only_searches_in_order() {
    for (first, last) in [
        ("infinite", "infinite"),
        ("infinite", "ponder depth 1"),
        ("mate 1", "mate 1"),
    ] {
        let mut session = Session::start();
        session.send(&format!(
            "position startpos\ngo depth 4 searchmoves e2e4\n\
             go {first} searchmoves d2d4\n\
             position startpos moves e2e4\ngo depth 5 searchmoves e7e5\n\
             go {last} searchmoves c7c5\n"
        ));
        let lines = session.finish_at_eof();
        assert_eq!(
            bestmoves(&lines),
            ["e2e4", "d2d4", "e7e5", "c7c5"],
            "{lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|line| { line.starts_with("info depth 4 ") && line.contains(" pv e2e4") }),
            "{lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|line| { line.starts_with("info depth 5 ") && line.contains(" pv e7e5") }),
            "{lines:?}"
        );
    }
}
