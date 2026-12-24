//! Unit tests of the coordinator's own dispatch: what it does with an event
//! before, or instead of, the shared command handlers.
use super::*;
use crate::perft::ActivePerft;
use crate::protocol::GoOptions;
use crate::protocol::PerftFormat;
use crate::search::SearchTask;
use crate::workers::TaskThread;
use janus_core::Position;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;

/// A completed infinite MCTS search with a forced root-only arena withholds
/// its unsearched move and capacity diagnostic until `stop`.
#[cfg(feature = "mcts")]
#[test]
fn mcts_tree_capacity_exhaustion_defers_a_legal_result_until_stop() {
    let (sender, receiver) = coordinator_channel();
    let mut coordinator = Coordinator::new(sender, Vec::new());
    // Force the engine's root-admission fallback below the UCI minimum.
    coordinator.state.mcts_tree_nodes = 1;
    for line in [
        "setoption name Search value MCTS",
        "position startpos",
        "go infinite",
        "isready",
    ] {
        let command = crate::protocol::parse(line).unwrap().unwrap();
        coordinator
            .handle(CoordinatorEvent::Command(command))
            .unwrap();
    }
    assert_eq!(coordinator.output, b"readyok\n");

    // Readiness can arrive before the worker attempts root expansion. Process
    // its completion first so stop cannot cancel the capacity check itself.
    let completion = receiver.recv_timeout(Duration::from_secs(30)).unwrap();
    assert!(matches!(
        completion,
        CoordinatorEvent::SearchFinished { .. }
    ));
    coordinator.handle(completion).unwrap();
    assert_eq!(coordinator.output, b"readyok\n");

    coordinator
        .handle(CoordinatorEvent::Command(Command::Stop))
        .unwrap();
    assert!(coordinator.active.is_none());
    assert_eq!(
        coordinator
            .handle(CoordinatorEvent::Command(Command::Quit))
            .unwrap(),
        Flow::Exit
    );

    let text = String::from_utf8(coordinator.output).unwrap();
    assert_mcts_capacity_notice(&text, 0, 0);
    assert!(text.contains("the move is unsearched"), "{text}");
    assert!(
        !text.lines().any(|line| line.starts_with("info depth ")),
        "{text}"
    );
    let mut moves = text
        .lines()
        .filter_map(|line| line.strip_prefix("bestmove "));
    let best = moves.next().expect("stop releases one best move");
    assert!(moves.next().is_none(), "{text}");
    assert!(Position::start().parse_uci_move(best).is_ok(), "{text}");
}

/// A refused child batch leaves the stored edge count below its ceiling.
#[cfg(feature = "mcts")]
#[test]
fn mcts_tree_capacity_exhaustion_reports_edges_stored_and_edge_ceiling() {
    let (sender, receiver) = coordinator_channel();
    let mut coordinator = Coordinator::new(sender, Vec::new());
    // The test limit is below the UCI minimum. The initial 20-edge policy
    // fits, but the reply after any opening move requires another 20 edges.
    coordinator.state.mcts_tree_nodes = 39;
    for line in [
        "setoption name Search value MCTS",
        "position startpos",
        "go nodes 2",
    ] {
        let command = crate::protocol::parse(line).unwrap().unwrap();
        coordinator
            .handle(CoordinatorEvent::Command(command))
            .unwrap();
    }
    while coordinator.active.is_some() {
        let event = receiver.recv_timeout(Duration::from_secs(30)).unwrap();
        coordinator.handle(event).unwrap();
    }
    let text = String::from_utf8(coordinator.output).unwrap();
    assert_mcts_capacity_notice(&text, 20, 38);
    assert!(text.contains(" nodes 2 "), "{text}");
}

/// Check the single notice emitted for an arena that refused growth.
#[cfg(feature = "mcts")]
fn assert_mcts_capacity_notice(text: &str, edges: usize, ceiling: usize) {
    let notices: Vec<_> = text
        .lines()
        .filter(|line| line.starts_with("info string MCTS tree capacity"))
        .collect();
    assert_eq!(
        notices,
        [format!(
            "info string MCTS tree capacity limited growth ({edges} edges stored, edge ceiling {ceiling})"
        )],
        "{text}"
    );
}

/// Used for verifying that an idle `isready` reached through the
/// coordinator's own dispatch, with no `ucinewgame` before it, admits every
/// worker's search memory before `readyok`, so the first `go` after a
/// `setoption` allocates none of it on its clock (JAN-UCI-017). The shared
/// handler's own test cannot see this: the coordinator answers `isready`
/// before that handler is reached.
#[test]
fn an_idle_isready_through_the_dispatch_admits_every_workers_search_memory() {
    let (sender, _receiver) = coordinator_channel();
    let mut coordinator = Coordinator::new(sender, Vec::new());
    let resident = |coordinator: &Coordinator<Vec<u8>>| {
        coordinator
            .state
            .alpha_beta
            .iter()
            .map(|worker| worker.eval_cache_entries().is_some())
            .collect::<Vec<_>>()
    };

    let threads = Command::SetOption {
        name: "Threads".to_owned(),
        value: "2".to_owned(),
    };
    let flow = coordinator
        .handle(CoordinatorEvent::Command(threads))
        .unwrap();
    assert!(matches!(flow, Flow::Continue));
    assert!(coordinator.state.alpha_beta_dirty);
    assert!(resident(&coordinator).is_empty());

    coordinator.output.clear();
    let flow = coordinator
        .handle(CoordinatorEvent::Command(Command::IsReady))
        .unwrap();
    assert!(matches!(flow, Flow::Continue));
    assert!(coordinator.active.is_none());
    assert_eq!(resident(&coordinator), [true, true]);
    assert_eq!(String::from_utf8(coordinator.output).unwrap(), "readyok\n");
}

/// Used for verifying that deferred position admission follows wire order even
/// before a worker is reclaimed.
#[test]
fn syntax_rejected_position_retains_its_place_in_pending_updates() {
    for (updates, rejected) in [
        ("position startpos moves e2e4\nposition startpos garbage\n", true),
        ("position startpos garbage\nposition startpos moves e2e4\n", false),
        (
            "position startpos moves e2e4\nposition fen\nposition startpos moves e2e4\nposition startpo\n",
            true,
        ),
    ] {
        let (sender, receiver) = coordinator_channel();
        let mut coordinator =
            Coordinator::new(sender, Vec::new());
        coordinator
            .handle(CoordinatorEvent::Command(Command::Go(GoOptions {
                nodes: Some(1),
                ..GoOptions::default()
            })))
            .unwrap();
        assert!(coordinator.active.is_some());

        // Keep the worker owned while every input update is queued. Its actual
        // completion timing cannot change this ordering fixture.
        let (input_sender, input_receiver) = coordinator_channel();
        read_commands(std::io::Cursor::new(updates.as_bytes()), &input_sender, None);
        for _ in updates.lines() {
            let event = input_receiver.recv().unwrap();
            assert!(matches!(event, CoordinatorEvent::Command(_)));
            coordinator.handle(event).unwrap();
        }
        while coordinator.active.is_some() {
            let event = receiver.recv_timeout(Duration::from_secs(30)).unwrap();
            coordinator.handle(event).unwrap();
        }
        assert!(coordinator.pending.is_empty());
        assert_eq!(coordinator.state.rejected_position.is_some(), rejected, "{updates}");
        assert_eq!(coordinator.state.position.side_to_move(), janus_core::Color::Black, "{updates}");
        // A corrected update reaches the parked searcher; a rejected one must
        // refuse before dispatch. Both searches owe exactly one result.
        coordinator.output.clear();
        coordinator.handle(CoordinatorEvent::Command(Command::Go(GoOptions {
            nodes: Some(1),
            ..GoOptions::default()
        }))).unwrap();
        assert_eq!(coordinator.active.is_none(), rejected, "{updates}");
        while coordinator.active.is_some() {
            let event = receiver.recv_timeout(Duration::from_secs(30)).unwrap();
            coordinator.handle(event).unwrap();
        }
        let root = coordinator.state.position;
        let text = String::from_utf8(coordinator.output).unwrap();
        assert_eq!(text.contains("Refusing to search"), rejected, "{text}");
        let mut moves = text.lines().filter_map(|line| line.strip_prefix("bestmove "));
        let best = moves.next().expect("one reply").split_whitespace().next().unwrap();
        assert!(moves.next().is_none(), "{text}");
        if rejected {
            assert_eq!(best, "0000", "{text}");
        } else {
            assert!(root.parse_uci_move(best).is_ok(), "{text}");
        }
    }
}

/// Used for verifying that a hit read behind a queued ponder belongs to that
/// search, even while the previous worker has not returned. A controlled perft
/// handle fixes the event order; bounded searches answer once, and unbounded
/// terminal results still await stop. Both search modes retain the first hit
/// across a duplicate.
#[test]
fn a_hit_behind_a_queued_ponder_releases_that_search() {
    for mode in [
        SearchMode::AlphaBeta,
        #[cfg(feature = "mcts")]
        SearchMode::Mcts,
    ] {
        for bounded in [true, false] {
            let (sender, receiver) = coordinator_channel();
            let mut coordinator = Coordinator::new(sender, Vec::new());
            coordinator.state.search_mode = mode;
            if !bounded {
                coordinator.state.position =
                    Position::from_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1").unwrap();
            }
            coordinator.active = Some(test_job(
                true,
                &mut coordinator.state,
                Arc::new(AtomicBool::new(false)),
                || {},
            ));
            coordinator.next_search_id = 2;
            coordinator
                .handle(CoordinatorEvent::Command(Command::Go(GoOptions {
                    ponder: true,
                    depth: bounded.then_some(1),
                    ..Default::default()
                })))
                .unwrap();
            let hit = Instant::now().checked_sub(Duration::from_secs(5)).unwrap();
            coordinator
                .handle(CoordinatorEvent::PonderHit { received_at: hit })
                .unwrap();
            // The same line repeated later must not grant a fresh budget.
            coordinator
                .handle(CoordinatorEvent::PonderHit {
                    received_at: Instant::now(),
                })
                .unwrap();
            let Some(Command::Go(options)) = coordinator.pending.commands().next_back() else {
                panic!("queued go must survive its hit");
            };
            assert_eq!(options.ponder_hit_at, Some(hit));
            let Some(ActiveJob::Perft(previous)) = coordinator.active.take() else {
                panic!("previous job must remain active until its completion");
            };
            previous.handle.join().unwrap();
            coordinator.start_pending().unwrap();
            loop {
                let event = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
                let finished = matches!(event, CoordinatorEvent::SearchFinished { .. });
                coordinator.handle(event).unwrap();
                if finished {
                    break;
                }
            }
            if !bounded {
                let search = coordinator
                    .active
                    .as_ref()
                    .and_then(ActiveJob::search_ref)
                    .unwrap();
                assert!(search.ponder.is_none());
                assert!(search.completion.is_some());
                assert!(!search.release_requested);
                assert!(!String::from_utf8_lossy(&coordinator.output).contains("bestmove "));
                coordinator
                    .handle(CoordinatorEvent::Command(Command::Stop))
                    .unwrap();
            }
            coordinator
                .handle(CoordinatorEvent::Command(Command::PonderHit))
                .unwrap();
            let output = String::from_utf8(coordinator.output).unwrap();
            assert!(
                coordinator.active.is_none(),
                "queued hit was lost: {output}"
            );
            assert_eq!(
                output
                    .lines()
                    .filter(|line| line.starts_with("bestmove "))
                    .count(),
                1,
                "{output}"
            );
        }
    }
}

/// A queued search charges the time since the later of receipt and natural
/// predecessor completion. A controller stop preserves the receipt time.
#[test]
fn queued_search_clock_uses_natural_completion_or_later_receipt() {
    for (stopped, in_channel, receipt_seconds_ago, expected_seconds_ago) in [
        (false, false, 60, 30),
        (false, false, 15, 15),
        (true, false, 60, 60),
        (false, true, 60, 30),
    ] {
        let (sender, receiver) = coordinator_channel();
        let mut coordinator = Coordinator::new(sender, Vec::new());
        coordinator
            .handle(CoordinatorEvent::Command(Command::Go(GoOptions {
                depth: (!stopped).then_some(1),
                move_time_ms: stopped.then_some(300_000),
                ..GoOptions::default()
            })))
            .unwrap();
        let now = Instant::now();
        let received_at = now
            .checked_sub(Duration::from_secs(receipt_seconds_ago))
            .unwrap();
        let next_go = Command::Go(GoOptions {
            depth: Some(1),
            move_time_ms: Some(300_000),
            received_at: Some(received_at),
            ..GoOptions::default()
        });
        if !in_channel {
            coordinator
                .handle(CoordinatorEvent::Command(next_go.clone()))
                .unwrap();
        }
        if stopped {
            coordinator
                .handle(CoordinatorEvent::Command(Command::Stop))
                .unwrap();
        }

        // Model a delayed dispatch by holding the first completion at the
        // channel boundary and supplying its earlier worker timestamp.
        let before_admission = loop {
            let mut event = receiver.recv_timeout(Duration::from_secs(30)).unwrap();
            if let CoordinatorEvent::SearchFinished { finished_at, .. } = &mut event {
                *finished_at = now.checked_sub(Duration::from_secs(30)).unwrap();
                let before_admission = Instant::now();
                coordinator.handle(event).unwrap();
                break before_admission;
            }
            coordinator.handle(event).unwrap();
        };
        // A stamped command waiting for byte credit can reach dispatch after
        // the completion that freed its credit. The same floor applies.
        if in_channel {
            coordinator
                .handle(CoordinatorEvent::Command(next_go))
                .unwrap();
        }
        let origin = now
            .checked_sub(Duration::from_secs(expected_seconds_ago))
            .unwrap();
        loop {
            let event = receiver.recv_timeout(Duration::from_secs(30)).unwrap();
            if let CoordinatorEvent::SearchFinished {
                search: FinishedSearch::AlphaBeta { result, .. },
                finished_at,
                ..
            } = &event
            {
                let elapsed = result.as_ref().unwrap()[0].elapsed;
                let expected =
                    before_admission.duration_since(origin)..=finished_at.duration_since(origin);
                assert!(
                    expected.contains(&elapsed),
                    "stopped={stopped}, expected {expected:?}, elapsed {elapsed:?}"
                );
                coordinator.handle(event).unwrap();
                break;
            }
            coordinator.handle(event).unwrap();
        }
    }
}

/// Perft and bench use the worker timestamp for natural completion. Errors and
/// a controller stop racing a successful result preserve the original receipt.
#[test]
fn queued_search_clock_after_perft_or_bench() {
    for perft in [false, true] {
        for (stopped, succeeded, receipt_age, expected_age) in [
            (false, true, 60, 30),
            (false, true, 15, 15),
            (true, true, 60, 60),
            (false, false, 60, 60),
        ] {
            let (sender, receiver) = coordinator_channel();
            let mut coordinator = Coordinator::new(sender, Vec::new());
            let stop = Arc::new(AtomicBool::new(false));
            let handle = thread::spawn(|| {});
            coordinator.active = Some(if perft {
                ActiveJob::Perft(Box::new(ActivePerft {
                    id: 1,
                    root: Position::start(),
                    depth: 0,
                    format: PerftFormat::Detail,
                    uci_chess960: false,
                    stop,
                    handle,
                }))
            } else {
                ActiveJob::Bench(Box::new(crate::bench::ActiveBench {
                    id: 1,
                    stop,
                    handle,
                }))
            });
            coordinator.next_search_id = 2;
            let now = Instant::now();
            let received_at = now.checked_sub(Duration::from_secs(receipt_age)).unwrap();
            coordinator
                .handle(CoordinatorEvent::Command(Command::Go(GoOptions {
                    depth: Some(1),
                    move_time_ms: Some(300_000),
                    received_at: Some(received_at),
                    ..GoOptions::default()
                })))
                .unwrap();
            if stopped {
                coordinator
                    .handle(CoordinatorEvent::Command(Command::Stop))
                    .unwrap();
            }

            let finished_at = now.checked_sub(Duration::from_secs(30)).unwrap();
            let event = if perft {
                CoordinatorEvent::PerftFinished {
                    job_id: 1,
                    result: succeeded
                        .then_some(FinishedPerft::Detail(janus_core::PerftStats::depth_zero()))
                        .ok_or(PerftError::CounterOverflow),
                    elapsed: Duration::ZERO,
                    finished_at,
                }
            } else {
                CoordinatorEvent::BenchFinished {
                    job_id: 1,
                    result: succeeded
                        .then(Vec::new)
                        .ok_or_else(|| io::Error::other("test bench failure")),
                    finished_at,
                }
            };
            let before_admission = Instant::now();
            coordinator.handle(event).unwrap();
            let event = next_search_completion(&mut coordinator, &receiver);
            let CoordinatorEvent::SearchFinished {
                search: FinishedSearch::AlphaBeta { result, .. },
                finished_at,
                ..
            } = &event
            else {
                panic!("expected the queued search to complete");
            };
            let origin = now.checked_sub(Duration::from_secs(expected_age)).unwrap();
            let elapsed = result.as_ref().unwrap()[0].elapsed;
            let expected =
                before_admission.duration_since(origin)..=finished_at.duration_since(origin);
            assert!(
                expected.contains(&elapsed),
                "perft={perft}, stopped={stopped}, succeeded={succeeded}, expected {expected:?}, elapsed {elapsed:?}"
            );
            coordinator.handle(event).unwrap();
        }
    }
}

/// A stop behind the queued search releases its result even when a bounded
/// predecessor still owns the worker at the time the command is read.
#[test]
fn stop_behind_bounded_search_releases_the_queued_search() {
    for go in ["go infinite", "go ponder", "go"] {
        let (sender, receiver) = coordinator_channel();
        let mut coordinator = Coordinator::new(sender, Vec::new());
        for line in [
            "go depth 1",
            "position fen 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1",
            go,
            "stop",
        ] {
            let command = crate::protocol::parse(line).unwrap().unwrap();
            coordinator
                .handle(CoordinatorEvent::Command(command))
                .unwrap();
        }

        // Consume worker completions only after dispatching the entire input
        // burst. The terminal second position also finishes without a stop,
        // so a lost stop shows up as a retained result instead of a timeout.
        for _ in 0..2 {
            let event = next_search_completion(&mut coordinator, &receiver);
            coordinator.handle(event).unwrap();
        }
        let output = String::from_utf8_lossy(&coordinator.output);
        let moves: Vec<_> = output
            .lines()
            .filter_map(|line| line.strip_prefix("bestmove "))
            .filter_map(|line| line.split_whitespace().next())
            .collect();
        assert_eq!(moves.len(), 2, "{go}: {output}");
        assert!(
            Position::start().parse_uci_move(moves[0]).is_ok(),
            "{output}"
        );
        assert_eq!(moves[1], "0000", "{output}");
        assert!(coordinator.active.is_none(), "{go}: {output}");
        assert!(coordinator.pending.is_empty(), "{go}: {output}");
    }
}

/// Fetches the next worker completion while still dispatching progress events.
fn next_search_completion<W: Write>(
    coordinator: &mut Coordinator<W>,
    receiver: &mpsc::Receiver<CoordinatorEvent>,
) -> CoordinatorEvent {
    loop {
        let event = receiver.recv_timeout(Duration::from_secs(30)).unwrap();
        if matches!(event, CoordinatorEvent::SearchFinished { .. }) {
            return event;
        }
        assert!(!matches!(event, CoordinatorEvent::SearchPanicked { .. }));
        coordinator.handle(event).unwrap();
    }
}

/// The first search has returned the pool, but the leader cannot take the
/// next job until the client sees the move. A second queued go must still run.
#[test]
fn bestmove_reaches_the_client_before_the_leader_parks() {
    struct Moves {
        pending: Vec<u8>,
        flushed: mpsc::Sender<String>,
    }

    impl Write for Moves {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.pending.write(data)
        }

        fn flush(&mut self) -> io::Result<()> {
            for line in std::str::from_utf8(&self.pending).unwrap().lines() {
                if let Some(reply) = line.strip_prefix("bestmove ") {
                    self.flushed.send(reply.to_owned()).unwrap();
                }
            }
            self.pending.clear();
            Ok(())
        }
    }

    let (sender, receiver) = coordinator_channel();
    let (flushed, moves) = mpsc::channel();
    let (observed, results) = mpsc::channel();
    let mut coordinator = Coordinator::new(
        sender.clone(),
        Moves {
            pending: Vec::new(),
            flushed,
        },
    );
    coordinator.state.search_thread = Some(
        TaskThread::spawn("janus-test-answer", move |task: SearchTask| {
            task.run();
            // Return on timeout too, so a failed ordering check can tear down.
            observed
                .send(moves.recv_timeout(Duration::from_secs(5)))
                .unwrap();
        })
        .unwrap(),
    );
    for _ in 0..2 {
        sender
            .send(CoordinatorEvent::Command(Command::Go(GoOptions {
                depth: Some(1),
                ..GoOptions::default()
            })))
            .unwrap();
    }
    sender.send(CoordinatorEvent::InputClosed(None)).unwrap();
    coordinator.run(receiver).unwrap();
    let replies: Vec<_> = results.iter().collect();
    assert_eq!(replies.len(), 2);
    for reply in replies {
        let line = reply.expect("leader waited for the coordinator to flush bestmove");
        let best = line.split_whitespace().next().unwrap();
        assert!(Position::start().parse_uci_move(best).is_ok(), "{line}");
    }
}

/// A failed flush must prevent the next queued command from acquiring the pool.
#[test]
fn bestmove_flush_failure_precedes_queued_dispatch() {
    let (sender, receiver) = coordinator_channel();
    let mut coordinator = Coordinator::new(
        sender,
        FailingOutput {
            armed: false,
            fail_on_flush: true,
        },
    );
    for _ in 0..2 {
        coordinator
            .handle(CoordinatorEvent::Command(Command::Go(GoOptions {
                depth: Some(1),
                ..GoOptions::default()
            })))
            .unwrap();
    }
    let event = next_search_completion(&mut coordinator, &receiver);
    coordinator.output.armed = true;
    let result = coordinator.handle(event);
    assert!(matches!(result, Err(ref e) if e.to_string() == "flush refused"));
    assert!(coordinator.active.is_none());
    assert_eq!(coordinator.pending.commands().len(), 1);
}

/// A queued ponder's live clock starts at the later of its first hit and
/// the bounded predecessor's natural completion. A duplicate cannot restart it.
#[test]
fn ponderhit_behind_bounded_search_uses_the_admitted_clock_floor() {
    // With a 60s budget, either recent instant permits depth two. When both
    // are old, only the guaranteed first iteration completes.
    for (hit_age, completion_age, depth) in [(180, 5, 2), (5, 180, 2), (180, 120, 1)] {
        let (sender, receiver) = coordinator_channel();
        let mut coordinator = Coordinator::new(sender, Vec::new());
        let (release, released) = mpsc::channel();
        let mut first_job = true;
        coordinator.state.search_thread = Some(
            TaskThread::spawn("janus-test-queued-ponder", move |task: SearchTask| {
                if !std::mem::take(&mut first_job) {
                    // Let the coordinator activate the clock before the worker probes it.
                    released.recv_timeout(Duration::from_secs(30)).unwrap();
                }
                task.run();
            })
            .unwrap(),
        );
        for line in ["go depth 1", "go ponder depth 2 movetime 60000"] {
            let command = crate::protocol::parse(line).unwrap().unwrap();
            coordinator
                .handle(CoordinatorEvent::Command(command))
                .unwrap();
        }
        let now = Instant::now();
        for received_at in [now.checked_sub(Duration::from_secs(hit_age)).unwrap(), now] {
            coordinator
                .handle(CoordinatorEvent::PonderHit { received_at })
                .unwrap();
        }
        let mut first = next_search_completion(&mut coordinator, &receiver);
        if let CoordinatorEvent::SearchFinished { finished_at, .. } = &mut first {
            *finished_at = now
                .checked_sub(Duration::from_secs(completion_age))
                .unwrap();
        }
        coordinator.handle(first).unwrap();
        release.send(()).unwrap();
        let second = next_search_completion(&mut coordinator, &receiver);
        let CoordinatorEvent::SearchFinished {
            search: FinishedSearch::AlphaBeta { result, .. },
            ..
        } = &second
        else {
            panic!("expected the ponder search to complete");
        };
        assert_eq!(result.as_ref().unwrap()[0].depth, depth);
        coordinator.handle(second).unwrap();
        assert!(
            coordinator.active.is_none(),
            "ponder still waiting for its hit"
        );
        assert_eq!(
            crate::tests::count_bestmoves(&String::from_utf8_lossy(&coordinator.output)),
            2
        );
    }
}

/// Used for verifying that a queued hit belongs only to the latest job. An
/// ordinary search or perft shields both active and earlier queued ponders; a
/// newer ponder owns its hit.
#[test]
fn queued_hits_target_only_the_latest_job() {
    for latest in [
        Command::Go(GoOptions::default()),
        Command::Bench,
        Command::Perft(crate::protocol::PerftOptions {
            depth: 1,
            format: PerftFormat::Detail,
        }),
        Command::Go(GoOptions {
            ponder: true,
            ..Default::default()
        }),
    ] {
        let accepts_hit = matches!(&latest, Command::Go(options) if options.ponder);
        let (sender, _receiver) = coordinator_channel();
        let mut coordinator = Coordinator::new(sender, Vec::new());
        let mut active = test_job(
            false,
            &mut coordinator.state,
            Arc::new(AtomicBool::new(false)),
            || {},
        );
        active.search_mut().unwrap().ponder = Some(crate::limits::PonderState {
            deadline: None,
            bounded_after_hit: true,
        });
        coordinator.active = Some(active);
        coordinator
            .pending
            .push(Command::Go(GoOptions {
                ponder: true,
                ..Default::default()
            }))
            .unwrap();
        coordinator.pending.push(latest).unwrap();
        let hit = Instant::now();
        coordinator
            .handle(CoordinatorEvent::PonderHit { received_at: hit })
            .unwrap();
        let Some(Command::Go(earlier)) = coordinator.pending.commands().next() else {
            panic!("earlier ponder retained")
        };
        assert_eq!(earlier.ponder_hit_at, None);
        if let Some(Command::Go(latest)) = coordinator.pending.commands().next_back() {
            assert_eq!(latest.ponder_hit_at, accepts_hit.then_some(hit));
        }
        let Some(ActiveJob::Search(active)) = coordinator.active.take() else {
            panic!("active search retained")
        };
        assert!(active.ponder.is_some());
    }
}

/// Used for verifying that the live clock is constructed at admission, after a
/// queued hit. Both algorithms must charge that delay against soft and hard
/// budgets, including fully spent clocks, without charging the earlier
/// pondering interval.
#[test]
fn queued_ponder_clocks_charge_only_the_time_since_the_first_hit() {
    for mode in [
        SearchMode::AlphaBeta,
        #[cfg(feature = "mcts")]
        SearchMode::Mcts,
    ] {
        for milliseconds in [300_000, 1] {
            let options = GoOptions {
                ponder: true,
                white_time_ms: Some(milliseconds),
                black_time_ms: Some(milliseconds),
                received_at: Instant::now().checked_sub(Duration::from_secs(60)),
                ..Default::default()
            };
            let root = Position::start();
            let before = crate::limits::ponder_state(
                &options,
                &root,
                10,
                janus_engine::CLOCK_MOVES_TO_GO,
                mode,
            )
            .deadline
            .unwrap();
            let hit = Instant::now().checked_sub(Duration::from_secs(5)).unwrap();
            let minimum_spent = hit.elapsed();
            let after = crate::limits::ponder_state(
                &GoOptions {
                    ponder_hit_at: Some(hit),
                    ..options
                },
                &root,
                10,
                janus_engine::CLOCK_MOVES_TO_GO,
                mode,
            )
            .deadline
            .unwrap();
            let maximum_spent = hit.elapsed();
            assert!(after.hard_time <= before.hard_time.saturating_sub(minimum_spent));
            assert!(after.hard_time >= before.hard_time.saturating_sub(maximum_spent));
            if let Some(soft) = after.soft_time {
                let original = before.soft_time.unwrap();
                assert!(soft <= original.saturating_sub(minimum_spent));
                assert!(soft >= original.saturating_sub(maximum_spent));
            }
        }
    }
}

/// A sink armed after construction to refuse either writes or flushes.
struct FailingOutput {
    /// Used for recording whether event handling has started, after the admission line.
    armed: bool,
    /// Used for choosing whether writes succeed until the following flush fails.
    fail_on_flush: bool,
}

impl Write for FailingOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.armed && !self.fail_on_flush {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "write refused"));
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.armed {
            return Err(io::Error::other("flush refused"));
        }
        Ok(())
    }
}

/// Used for giving a controlled worker either supported job's lifecycle
/// metadata. The worker's body comes from the test and performs no chess
/// search.
fn test_job(
    perft: bool,
    state: &mut EngineState,
    stop: Arc<AtomicBool>,
    task: impl FnOnce() + Send + 'static,
) -> ActiveJob {
    if perft {
        ActiveJob::Perft(Box::new(ActivePerft {
            id: 1,
            root: state.position.clone(),
            depth: 10,
            format: PerftFormat::Detail,
            uci_chess960: false,
            stop,
            handle: thread::spawn(task),
        }))
    } else {
        // Use the real admission and mailbox but let the test control
        // the worker body and the cancellation flag it observes.
        let mut task = Some(task);
        state.search_thread = Some(
            TaskThread::spawn("janus-test-controlled", move |_: SearchTask| {
                task.take().unwrap()();
            })
            .unwrap(),
        );
        let (sender, _receiver) = coordinator_channel();
        let options = GoOptions {
            infinite: true,
            ..GoOptions::default()
        };
        let mut active = crate::search::start_search(state, &options, None, sender, 1).unwrap();
        active.stop = stop;
        ActiveJob::Search(Box::new(active))
    }
}

/// Used for verifying that a helper's multiline spawn refusal must remain one
/// diagnostic and cannot impersonate the authoritative main search's terminal
/// reply.
#[test]
fn helper_spawn_diagnostics_cannot_create_protocol_records() {
    let mut state = EngineState::new();
    state.ensure_alpha_beta(&mut Vec::new()).unwrap();
    // The test supplies the terminal event, so reserve the real pool
    // for that event before the controlled job takes ownership.
    let workers = std::mem::take(&mut state.alpha_beta);
    let ActiveJob::Search(active) =
        test_job(false, &mut state, Arc::new(AtomicBool::new(false)), || {})
    else {
        unreachable!();
    };
    let finished = FinishedSearch::AlphaBeta {
        workers,
        helpers: crate::parallel::HelperThreads::default(),
        result: Ok(Vec::new()),
        helper_spawn_failure: Some(crate::parallel::HelperSpawnFailure {
            helper_index: 0,
            admitted_helpers: 0,
            error: io::Error::new(
                io::ErrorKind::WouldBlock,
                "helper refused\nbestmove e2e4\rreadyok\u{1b}",
            ),
        }),
        helper_workspace_refusals: 0,
    };
    let mut output = Vec::new();
    finish_search(&mut state, &active, finished, &mut output).unwrap();
    let text = String::from_utf8(output).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), 2, "{text}");
    assert!(lines[0].starts_with("info string helper 1 could not start ("));
    assert!(lines[0].ends_with("); continuing with 0 helpers"));
    assert!(!lines[0].chars().any(char::is_control));
    assert_eq!(lines[1], "bestmove 0000");
    assert!(!state.alpha_beta.is_empty());
}

/// A caught search panic returns one null move, and the same parked leader
/// can search again after the coordinator rebuilds the lost workers.
#[test]
fn parked_leader_accepts_another_search_after_a_panicked_job() {
    use crate::search::run_search_job;

    let (sender, receiver) = coordinator_channel();
    let mut coordinator = Coordinator::new(sender.clone(), Vec::new());
    let mut first = true;
    coordinator.state.search_thread = Some(
        TaskThread::spawn("janus-test-recovery", move |task: SearchTask| {
            if std::mem::take(&mut first) {
                // Drop the real job with its lent searchers, then exercise
                // the production unwind and terminal-event path.
                drop(task);
                run_search_job(
                    (),
                    &sender,
                    1,
                    SearchMode::AlphaBeta,
                    |()| panic!("injected parked leader search panic"),
                    |(), ()| unreachable!("the panicked search cannot finish"),
                );
            } else {
                task.run();
            }
        })
        .unwrap(),
    );
    for _ in 0..2 {
        coordinator
            .handle(CoordinatorEvent::Command(Command::Go(GoOptions {
                depth: Some(1),
                ..Default::default()
            })))
            .unwrap();
        assert!(coordinator.active.is_some());
        while coordinator.active.is_some() {
            let event = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
            coordinator.handle(event).unwrap();
        }
        assert_eq!(coordinator.state.alpha_beta.len(), 1);
    }
    let text = String::from_utf8(coordinator.output).unwrap();
    assert_eq!(
        text.matches("info string search worker panicked\n").count(),
        1,
        "{text}"
    );
    let mut moves = text
        .lines()
        .filter_map(|line| line.strip_prefix("bestmove "));
    assert_eq!(moves.next(), Some("0000"), "{text}");
    let best = moves.next().unwrap().split_whitespace().next().unwrap();
    assert!(Position::start().parse_uci_move(best).is_ok(), "{text}");
    assert!(moves.next().is_none(), "{text}");
}

/// Used for verifying that a failed transport bypasses clean EOF policy and
/// retains its original error.
#[test]
fn fatal_input_errors_bypass_the_clean_end_of_input_policy() {
    for perft in [false, true] {
        let (sender, _receiver) = coordinator_channel();
        let mut coordinator = Coordinator::new(sender, Vec::new());
        coordinator.active = Some(test_job(
            perft,
            &mut coordinator.state,
            Arc::new(AtomicBool::new(false)),
            || {},
        ));
        let outcome = coordinator.handle(CoordinatorEvent::InputClosed(Some(io::Error::new(
            io::ErrorKind::ConnectionReset,
            "input transport failed",
        ))));
        // Reclaim the controlled handle even if the regression assertion
        // fails. The loop owns cancellation after dispatch returns an error.
        match coordinator.active.take().unwrap() {
            ActiveJob::Search(_) => drop(coordinator.state.search_thread.take()),
            ActiveJob::Perft(perft) => perft.handle.join().unwrap(),
            ActiveJob::Bench(bench) => bench.handle.join().unwrap(),
        }
        let error = outcome.expect_err("a fatal read must not wait for normal completion");
        assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);
        assert_eq!(error.to_string(), "input transport failed");
    }
}

/// Used for enumerating the output failures and queued events that share fatal
/// teardown.
fn fatal_error_cases() -> impl Iterator<Item = (bool, Option<CoordinatorEvent>)> {
    [
        (false, None),
        (true, None),
        (
            false,
            Some(Command::Position(crate::protocol::PositionSpec {
                source: crate::protocol::PositionSource::StartPos,
                moves: vec!["e2e4".to_owned()],
            })),
        ),
        (
            false,
            Some(Command::SetOption {
                name: "Eval".to_owned(),
                value: "Classical".to_owned(),
            }),
        ),
        (
            false,
            Some(Command::Go(GoOptions {
                nodes: Some(1),
                ..GoOptions::default()
            })),
        ),
        (false, Some(Command::IsReady)),
        (false, Some(Command::Stop)),
    ]
    .into_iter()
    .map(|(flush, command)| (flush, command.map(CoordinatorEvent::Command)))
    .chain([(
        false,
        Some(CoordinatorEvent::InputClosed(Some(io::Error::new(
            io::ErrorKind::ConnectionReset,
            "input transport failed",
        )))),
    )])
}

/// Used for verifying that fatal input/output errors and queue overflow cancel
/// and join both job types, even when the worker
/// is blocked sending into the event queue. No displaced command can leave
/// ambiguous search state.
#[test]
fn fatal_errors_cancel_and_join_active_jobs_with_a_full_event_queue() {
    for perft in [false, true] {
        for (fail_on_flush, event) in fatal_error_cases() {
            check_fatal_teardown(perft, fail_on_flush, event);
        }
    }
}

/// Delivers the fault first, then fills every remaining slot so the worker blocks.
fn fill_event_queue(sender: &SyncSender<CoordinatorEvent>, event: Option<CoordinatorEvent>) {
    let queued = event.is_some();
    if let Some(event) = event {
        sender.try_send(event).unwrap();
    }
    for _ in usize::from(queued)..crate::COORDINATOR_QUEUE_CAPACITY {
        sender
            .try_send(CoordinatorEvent::Command(Command::IsReady))
            .unwrap();
    }
}

/// A queued infinite search followed by a row occupying the remaining credit.
fn full_deferred_queue() -> Pending {
    let mut pending = Pending::default();
    pending
        .push(Command::Go(GoOptions {
            infinite: true,
            ..GoOptions::default()
        }))
        .unwrap();
    let spare =
        MAX_PENDING_BYTES - pending.bytes() - crate::pending::command_bytes(&Command::NewGame);
    pending
        .push(Command::Unknown(String::with_capacity(spare)))
        .unwrap();
    assert_eq!(pending.bytes(), MAX_PENDING_BYTES);
    pending
}

/// Used for exercising one failure with a blocked sender and verifying
/// cancellation, disconnection, worker joining and the original diagnostic in
/// that order.
fn check_fatal_teardown(perft: bool, fail_on_flush: bool, event: Option<CoordinatorEvent>) {
    let control = matches!(
        event,
        Some(CoordinatorEvent::Command(Command::IsReady | Command::Stop))
    );
    let fail_on_flush = fail_on_flush || control;
    let (sender, receiver) = coordinator_channel();
    let output = FailingOutput {
        armed: false,
        fail_on_flush,
    };
    let mut coordinator = Coordinator::new(sender.clone(), output);
    let queued = event.is_some();
    let read_failed = matches!(event, Some(CoordinatorEvent::InputClosed(_)));
    let overflowed = queued && !read_failed && !control;
    coordinator.output.armed = !queued || control;
    if overflowed || control {
        // Ordinary commands must still fail defensively at capacity. A
        // credit-free control instead reaches the failing output flush.
        coordinator.pending = full_deferred_queue();
    }
    fill_event_queue(&sender, event);
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let completed = Arc::new(AtomicBool::new(false));
    let worker_completed = Arc::clone(&completed);
    let (ready, started) = mpsc::channel();
    let (disconnected, disconnected_worker) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let task = move || {
        assert!(matches!(
            sender.try_send(CoordinatorEvent::Command(Command::IsReady)),
            Err(mpsc::TrySendError::Full(_))
        ));
        ready.send(()).unwrap();
        while sender
            .send(CoordinatorEvent::Command(Command::IsReady))
            .is_ok()
        {}
        // A disconnected receiver must release the blocked send
        // only after cancellation is visible to the worker.
        disconnected
            .send(worker_stop.load(Ordering::Relaxed))
            .unwrap();
        released.recv_timeout(Duration::from_secs(30)).unwrap();
        worker_completed.store(true, Ordering::Relaxed);
    };
    coordinator.active = Some(test_job(
        perft,
        &mut coordinator.state,
        Arc::clone(&stop),
        task,
    ));
    started.recv_timeout(Duration::from_secs(30)).unwrap();
    let (returned, result) = mpsc::channel();
    let runner = thread::spawn(move || {
        let outcome = coordinator.run(receiver);
        returned.send(outcome).unwrap();
    });
    let cancelled_before_disconnect = disconnected_worker
        .recv_timeout(Duration::from_secs(30))
        .expect("teardown must not join while the worker's send is blocked");
    let early_return = result.recv_timeout(Duration::from_millis(50));
    let returned_before_worker = early_return.is_ok();
    release.send(()).unwrap();
    let error = early_return
        .or_else(|_| result.recv_timeout(Duration::from_secs(30)))
        .expect("teardown must finish after the worker exits")
        .unwrap_err();
    runner.join().unwrap();
    let (kind, message) = if read_failed {
        (io::ErrorKind::ConnectionReset, "input transport failed")
    } else if overflowed {
        (
            io::ErrorKind::InvalidData,
            "pending command queue full; ending session to avoid searching with lost state",
        )
    } else if fail_on_flush {
        (io::ErrorKind::Other, "flush refused")
    } else {
        (io::ErrorKind::BrokenPipe, "write refused")
    };
    assert_eq!(error.kind(), kind);
    assert_eq!(error.to_string(), message);
    assert!(stop.load(Ordering::Relaxed), "worker was not cancelled");
    assert!(
        cancelled_before_disconnect,
        "cancellation came after disconnect"
    );
    assert!(
        !returned_before_worker,
        "coordinator did not wait for the worker"
    );
    assert!(
        completed.load(Ordering::Relaxed),
        "worker outlived coordinator"
    );
}

/// A bounded search keeps its stop token clear across all deferred command kinds;
/// readiness bypasses those commands without consuming or applying them.
#[test]
fn bounded_search_defers_state_changes_but_answers_readiness() {
    let (sender, _receiver) = coordinator_channel();
    let mut coordinator = Coordinator::new(sender, Vec::new());
    let stop = Arc::new(AtomicBool::new(false));
    let mut job = test_job(false, &mut coordinator.state, Arc::clone(&stop), || {});
    job.search_mut().unwrap().defer_until_stop = false;
    coordinator.active = Some(job);
    for command in [
        Command::NewGame,
        Command::Go(GoOptions {
            depth: Some(6),
            ..Default::default()
        }),
        Command::Uci,
        Command::Debug(true),
        Command::Unknown("example".to_owned()),
    ] {
        coordinator
            .handle(CoordinatorEvent::Command(command))
            .unwrap();
    }
    assert!(!stop.load(Ordering::Relaxed));
    assert_eq!(coordinator.pending.commands().len(), 5);
    assert!(coordinator.output.is_empty());
    coordinator
        .handle(CoordinatorEvent::Command(Command::IsReady))
        .unwrap();
    assert_eq!(coordinator.output, b"readyok\n");
    assert_eq!(coordinator.pending.commands().len(), 5);
    assert!(!stop.load(Ordering::Relaxed));
    coordinator
        .handle(CoordinatorEvent::Command(Command::Stop))
        .unwrap();
    assert!(stop.load(Ordering::Relaxed));
    assert_eq!(coordinator.pending.commands().len(), 5);
    assert!(matches!(coordinator.active, Some(ActiveJob::Search(_))));
}

/// At zero credit controls pass, including the final quit or EOF. An ordered
/// command waits in the reader until there are enough bytes or teardown begins.
#[test]
fn reader_at_capacity_forwards_controls_and_waits_only_for_ordered_commands() {
    for quit in [false, true] {
        let (sender, receiver) = coordinator_channel();
        let (_refunds, returned) = mpsc::channel();
        let mut lines = "stop\nisready\nponderhit\n".to_owned();
        if quit {
            lines.push_str("quit\n");
        }
        let reader = thread::spawn(move || {
            read_commands(
                std::io::Cursor::new(lines),
                &sender,
                Some(ReaderCredits::new(0, returned)),
            );
        });
        let next = || receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(next(), CoordinatorEvent::Command(Command::Stop)));
        assert!(matches!(
            next(),
            CoordinatorEvent::Command(Command::IsReady)
        ));
        assert!(matches!(next(), CoordinatorEvent::PonderHit { .. }));
        if quit {
            assert!(matches!(next(), CoordinatorEvent::Command(Command::Quit)));
        } else {
            assert!(matches!(next(), CoordinatorEvent::InputClosed(None)));
        }
        reader.join().unwrap();
    }

    for refund in [false, true] {
        let (sender, receiver) = coordinator_channel();
        let (refunds, returned) = mpsc::channel();
        let charge = crate::pending::command_bytes(&Command::NewGame);
        let reader = thread::spawn(move || {
            read_commands(
                std::io::Cursor::new(b"ucinewgame\nucinewgame\nstop\n"),
                &sender,
                Some(ReaderCredits::new(charge, returned)),
            );
        });
        let next = || receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(
            next(),
            CoordinatorEvent::Command(Command::NewGame)
        ));
        // A partial refund cannot release the second command or overtake it with stop.
        refunds.send(charge - 1).unwrap();
        assert!(matches!(
            receiver.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        if refund {
            refunds.send(1).unwrap();
            assert!(matches!(
                next(),
                CoordinatorEvent::Command(Command::NewGame)
            ));
            assert!(matches!(next(), CoordinatorEvent::Command(Command::Stop)));
            assert!(matches!(next(), CoordinatorEvent::InputClosed(None)));
        }
        drop(refunds);
        reader.join().unwrap();
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
    }
}

/// Benchmarks yield the coordinator immediately and share stop/quit teardown.
#[test]
fn audit04_benchmarks_service_ready_stop_quit_and_discard_stale_completions() {
    for quit in [false, true] {
        let (sender, _receiver) = coordinator_channel();
        let mut coordinator = Coordinator::new(sender, Vec::new());
        let stop = Arc::new(AtomicBool::new(false));
        coordinator.active = Some(ActiveJob::Bench(Box::new(crate::bench::ActiveBench {
            id: 73,
            stop: Arc::clone(&stop),
            handle: thread::spawn(|| {}),
        })));
        coordinator
            .handle(CoordinatorEvent::Command(Command::IsReady))
            .unwrap();
        assert_eq!(coordinator.output, b"readyok\n");
        coordinator
            .handle(CoordinatorEvent::BenchFinished {
                job_id: 72,
                result: Ok(b"stale output".to_vec()),
                finished_at: Instant::now(),
            })
            .unwrap();
        assert!(coordinator.active.is_some());
        assert_eq!(coordinator.output, b"readyok\n");
        let command = if quit { Command::Quit } else { Command::Stop };
        assert_eq!(
            coordinator
                .handle(CoordinatorEvent::Command(command))
                .unwrap(),
            Flow::Continue
        );
        assert!(stop.load(Ordering::Relaxed));
        let flow = coordinator
            .handle(CoordinatorEvent::BenchFinished {
                job_id: 73,
                result: Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "bench cancelled",
                )),
                finished_at: Instant::now(),
            })
            .unwrap();
        assert_eq!(flow, if quit { Flow::Exit } else { Flow::Continue });
        assert!(coordinator.active.is_none());
        let text = String::from_utf8(coordinator.output).unwrap();
        assert!(text.contains("bench cancelled"), "{text}");
        assert!(
            !text.contains("bench signature") && !text.contains("bestmove"),
            "{text}"
        );
    }
}
