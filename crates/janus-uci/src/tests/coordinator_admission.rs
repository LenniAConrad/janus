//! Helper release, spawn refusal, bounded queue admission and search-memory
//! admission checks.

use super::refuse_worker;
use crate::commands::handle_idle_command_with_spawner;
use crate::coordinator::{coordinator_channel, run_with_input_spawner};
use crate::parallel::{HelperRelease, HelperSearchSummary, HelperThreads};
use crate::pending::{command_bytes, Pending, MAX_PENDING_BYTES};
use crate::protocol;
use crate::protocol::{
    Command, GoOptions, PerftFormat, PerftOptions, PositionSource, PositionSpec,
};
use crate::search::run_search_job;
use crate::state::{CoordinatorEvent, EngineState, FinishedSearch, SearchMode};
use crate::COORDINATOR_QUEUE_CAPACITY;
use janus_engine::SearchError;
use std::io::{self, Cursor};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// A ready pool handles successive searches without returning to OS admission.
#[test]
fn ready_search_threads_are_reused_until_the_thread_count_changes() {
    use crate::commands::handle_idle_command;
    use crate::search::finish_search;
    use crate::state::ActiveJob;
    use crate::workers::{with_worker_spawner, WorkerTask};

    thread_local! {
        static STARTS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    fn record(name: &str, task: WorkerTask) -> io::Result<thread::JoinHandle<()>> {
        STARTS.with_borrow_mut(|starts| starts.push(name.to_owned()));
        crate::workers::worker_thread_builder().spawn(task)
    }

    with_worker_spawner(record, || {
        let mut state = EngineState::new();
        let (sender, receiver) = coordinator_channel();
        let mut next_id = 1;
        let mut output = Vec::new();
        let mut run = |text, state: &mut EngineState| {
            let command = protocol::parse(text).unwrap().unwrap();
            let active =
                handle_idle_command(command, state, &sender, &mut next_id, &mut output).unwrap();
            if let Some(ActiveJob::Search(search)) = active {
                loop {
                    match receiver.recv_timeout(Duration::from_secs(10)).unwrap() {
                        CoordinatorEvent::SearchFinished {
                            search_id,
                            search: finished,
                            ..
                        } => {
                            assert_eq!(search.id, search_id);
                            finish_search(state, &search, finished, &mut output).unwrap();
                            break;
                        }
                        CoordinatorEvent::AlphaBetaInfo { .. }
                        | CoordinatorEvent::AlphaBetaProgress { .. } => {}
                        _ => panic!("unexpected search event"),
                    }
                }
            }
        };
        run("setoption name Threads value 3", &mut state);
        run("isready", &mut state);
        for _ in 0..3 {
            run("go nodes 1024", &mut state);
        }
        assert_eq!(
            STARTS.with_borrow(Clone::clone),
            [
                "janus-search",
                "janus-alpha-beta-helper",
                "janus-alpha-beta-helper",
            ]
        );
        run("setoption name Threads value 1", &mut state);
        run("isready", &mut state);
        run("go nodes 1", &mut state);
        run("setoption name Threads value 2", &mut state);
        run("isready", &mut state);
        run("go nodes 1024", &mut state);
        assert_eq!(STARTS.with_borrow(Vec::len), 4);
        let text = String::from_utf8(output).unwrap();
        assert_eq!(text.matches("bestmove ").count(), 5, "{text}");
        assert!(!text.contains("bestmove 0000"), "{text}");
    });
}

/// A helper refusal leaves earlier helpers admitted and is reported in worker order.
#[test]
fn helper_spawn_refusal_is_retained_for_the_coordinator() {
    use crate::workers::{with_worker_spawner, WorkerTask};

    thread_local! {
        static ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    fn refuse_second_helper(_: &str, task: WorkerTask) -> io::Result<thread::JoinHandle<()>> {
        let attempt = ATTEMPTS.get();
        ATTEMPTS.set(attempt + 1);
        if attempt == 1 {
            return Err(io::Error::from(io::ErrorKind::OutOfMemory));
        }
        crate::workers::worker_thread_builder().spawn(task)
    }

    let mut helpers = HelperThreads::default();
    with_worker_spawner(refuse_second_helper, || {
        let failure = helpers.admit(4).unwrap();
        assert_eq!(failure.helper_index, 1);
        assert_eq!(failure.admitted_helpers, 1);
        assert_eq!(failure.error.kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(ATTEMPTS.get(), 2, "stop at the first refusal");
        assert!(helpers.admit(4).is_none(), "retry only the missing threads");
        assert_eq!(ATTEMPTS.get(), 4, "retain the first helper");
    });
}

/// Used for pinning FIX-20260914-659: the helpers' token is raised when the
/// main search returns and when it unwinds, and a helper polling only that
/// token is released by either, so joining it cannot hold `bestmove` or hang
/// the scope after a main-worker panic.
#[test]
fn helper_release_stops_helpers_on_return_and_on_unwind() {
    let token = AtomicBool::new(false);
    {
        let _release = HelperRelease { token: &token };
        assert!(!token.load(Ordering::Relaxed));
    }
    assert!(token.load(Ordering::Relaxed));

    let token = AtomicBool::new(false);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _release = HelperRelease { token: &token };
        panic!("main search unwinds");
    }));
    assert!(unwound.is_err());
    assert!(token.load(Ordering::Relaxed));

    let token = AtomicBool::new(false);
    let polls = thread::scope(|scope| {
        let helper = scope.spawn(|| {
            let mut polls = 0_u64;
            while !token.load(Ordering::Relaxed) {
                polls += 1;
                thread::yield_now();
            }
            polls
        });
        {
            let _release = HelperRelease { token: &token };
        }
        helper.join().unwrap()
    });
    assert!(token.load(Ordering::Relaxed), "{polls} polls");
}

/// Used for pinning BUG-20260804-287: helper-local workspace pressure must be
/// counted and ignored while non-resource helper errors remain fatal.
#[test]
fn helper_workspace_refusal_does_not_discard_the_main_result() {
    for fatal_error in [None, Some(SearchError::InvalidLimits)] {
        let mut summary = HelperSearchSummary::default();
        summary.record(Err(SearchError::ResourceExhausted));
        summary.record(Ok((3, 5)));
        if let Some(error) = fatal_error {
            summary.record(Err(error));
            summary.record(Err(SearchError::InvalidMultiPv));
        }
        assert_eq!(summary.workspace_refusals, 1);
        assert_eq!(summary.fatal_error, fatal_error);
        assert_eq!((summary.nodes, summary.tb_hits), (3, 5));
    }
}

/// Used for proving that the actual coordinator-channel constructor applies
/// a finite backpressure boundary.
#[test]
fn coordinator_event_channel_has_an_exact_capacity() {
    let (sender, _receiver) = coordinator_channel();
    for index in 0..COORDINATOR_QUEUE_CAPACITY {
        sender
            .try_send(CoordinatorEvent::ParseError(index.to_string()))
            .unwrap();
    }
    assert!(matches!(
        sender.try_send(CoordinatorEvent::ParseError("overflow".to_owned())),
        Err(mpsc::TrySendError::Full(_))
    ));
}

/// Payload charges count the retained capacity of each owned buffer.
#[test]
fn pending_payload_charges_count_owned_buffer_capacity() {
    let row = command_bytes(&Command::NewGame);
    let text = |len| {
        let mut value = String::with_capacity(len);
        value.push('x');
        value
    };
    let strings = |capacity, string| {
        let mut entries = Vec::with_capacity(capacity);
        entries.push(string);
        entries
    };
    let bytes = |entries: &Vec<String>| {
        entries.capacity() * std::mem::size_of::<String>() + entries[0].capacity()
    };
    let fen = text(127);
    let moves = strings(13, text(91));
    let expected = row + fen.capacity() + bytes(&moves);
    assert_eq!(
        command_bytes(&Command::Position(PositionSpec {
            source: PositionSource::Fen(fen),
            moves,
        })),
        expected
    );
    let search_moves = strings(11, text(78));
    let ignored = strings(12, text(64));
    let expected = row + bytes(&search_moves) + bytes(&ignored);
    assert_eq!(
        command_bytes(&Command::Go(GoOptions {
            search_moves,
            ignored,
            ..GoOptions::default()
        })),
        expected
    );
    let name = text(47);
    let value = text(29);
    let expected = row + name.capacity() + value.capacity();
    assert_eq!(command_bytes(&Command::SetOption { name, value }), expected);
    let diagnostic = text(100);
    let expected = row + diagnostic.capacity();
    assert_eq!(
        command_bytes(&Command::RejectedPosition(diagnostic)),
        expected
    );
    let diagnostic = text(143);
    let expected = row + diagnostic.capacity();
    assert_eq!(command_bytes(&Command::RefusedGo(diagnostic)), expected);
}

/// Stops and readiness barriers keep their position under a full byte budget.
#[test]
fn pending_controls_coalesce_without_consuming_the_byte_budget() {
    let mut pending = Pending::default();
    let search = Command::Go(GoOptions {
        infinite: true,
        ..GoOptions::default()
    });
    let row = command_bytes(&search);
    pending.push(search.clone()).unwrap();
    pending.mark_ready().unwrap();
    let payload = Command::Unknown(String::with_capacity(MAX_PENDING_BYTES - 2 * row));
    pending.push(payload).unwrap();
    assert_eq!(pending.bytes(), MAX_PENDING_BYTES);
    for _ in 0..2 {
        pending.mark_ready().unwrap();
    }
    pending.mark_stop();
    pending.mark_stop();
    for _ in 0..3 {
        pending.mark_ready().unwrap();
    }
    assert_eq!(pending.bytes(), MAX_PENDING_BYTES);
    for control in [
        Command::IsReady,
        Command::Stop,
        Command::PonderHit,
        Command::Quit,
    ] {
        assert_eq!(command_bytes(&control), 0);
    }
    assert_eq!(pending.pop_front(), Some(search));
    assert_eq!(pending.bytes(), MAX_PENDING_BYTES - row);
    assert!(pending.front_is_ready());
    assert_eq!(pending.pop_front(), Some(Command::IsReady));
    assert!(!pending.front_is_ready());
    assert!(matches!(pending.pop_front(), Some(Command::Unknown(_))));
    assert_eq!(pending.bytes(), 0);
    assert!(!pending.is_empty());
    for _ in 0..2 {
        assert!(pending.front_is_ready());
        assert_eq!(pending.pop_front(), Some(Command::IsReady));
    }
    assert!(!pending.front_is_ready());
    assert_eq!(pending.pop_front(), Some(Command::Stop));
    pending.mark_ready().unwrap();
    for _ in 0..4 {
        assert!(pending.front_is_ready());
        assert_eq!(pending.pop_front(), Some(Command::IsReady));
    }
    assert!(pending.is_empty());
    assert_eq!(pending.pop_front(), None);
}

/// Used for verifying that reader-thread refusal is returned as an I/O error
/// before the coordinator accepts any command.
#[test]
fn input_reader_spawn_refusal_does_not_panic() {
    let mut output = Vec::new();
    let result =
        run_with_input_spawner(Cursor::new(b"quit\n".to_vec()), &mut output, refuse_worker);
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::WouldBlock);
    assert!(output.is_empty());
}

/// A reader that unwinds must release the coordinator even while it has its own sender.
#[test]
fn reader_panic_ends_the_session_with_an_error() {
    struct PanickingInput;

    impl io::Read for PanickingInput {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            unreachable!("the reader uses the buffered interface")
        }
    }

    impl io::BufRead for PanickingInput {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            panic!("injected input reader panic")
        }

        fn consume(&mut self, _amount: usize) {
            unreachable!("no input was buffered")
        }
    }

    let (sender, receiver) = mpsc::channel();
    let session = thread::spawn(move || {
        let outcome = crate::coordinator::run_coordinator(PanickingInput, io::sink());
        sender.send(outcome).unwrap();
    });
    let outcome = receiver
        .recv_timeout(Duration::from_secs(10))
        .expect("coordinator waited after the input reader unwound");
    session.join().unwrap();
    let error = outcome.unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::Other);
    assert_eq!(error.to_string(), "input reader ended unexpectedly");
}

/// Used for verifying that alpha-beta spawn refusal restores the exact worker
/// vector and emits one terminal null move for the accepted search.
#[test]
fn alpha_beta_spawn_refusal_restores_workers_and_returns_one_result() {
    let mut state = EngineState::new();
    state.ensure_alpha_beta(&mut Vec::new()).unwrap();
    let original_pointer = state.alpha_beta.as_ptr();
    let original_len = state.alpha_beta.len();
    let (sender, _receiver) = coordinator_channel();
    let mut next_search_id = 1;
    let mut output = Vec::new();
    let active = handle_idle_command_with_spawner(
        Command::Go(GoOptions {
            nodes: Some(1),
            ..GoOptions::default()
        }),
        &mut state,
        &sender,
        &mut next_search_id,
        &mut output,
        refuse_worker,
    )
    .unwrap();

    assert!(active.is_none());
    assert_eq!(state.alpha_beta.len(), original_len);
    assert_eq!(state.alpha_beta.as_ptr(), original_pointer);
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains("search worker could not start: injected worker refusal"));
    assert_eq!(text.matches("bestmove 0000").count(), 1);
}

/// Used for verifying that a mate-distance target must never reach MCTS's
/// worker: its simulation limits cannot honor one, even when another resource
/// field is present.
#[cfg(feature = "mcts")]
#[test]
fn mcts_mate_targets_are_refused_before_worker_admission() {
    let mut state = EngineState::new();
    state.search_mode = SearchMode::Mcts;
    let (sender, _receiver) = coordinator_channel();
    let mut next_search_id = 1;
    for target in [0, 1, u8::MAX] {
        for suffix in [
            "",
            " nodes 1",
            " depth 1",
            " movetime 1",
            " wtime 1",
            " ponder",
            " infinite",
        ] {
            let request = format!("go mate {target}{suffix}");
            let command = protocol::parse(&request).unwrap().unwrap();
            let mut output = Vec::new();
            let active = handle_idle_command_with_spawner(
                command,
                &mut state,
                &sender,
                &mut next_search_id,
                &mut output,
                refuse_worker,
            )
            .unwrap();
            assert!(active.is_none(), "{request}");
            assert_eq!(next_search_id, 1, "{request} started worker admission");
            assert!(state.mcts.is_some(), "{request} lost the searcher");
            assert_eq!(
                String::from_utf8(output).unwrap(),
                "info string invalid go mate: MCTS cannot honor a mate-distance target; select Search AlphaBeta\nbestmove 0000\n",
                "{request}"
            );
        }
    }
    let mut output = Vec::new();
    handle_idle_command_with_spawner(
        Command::Go(GoOptions {
            nodes: Some(1),
            ..GoOptions::default()
        }),
        &mut state,
        &sender,
        &mut next_search_id,
        &mut output,
        refuse_worker,
    )
    .unwrap();
    assert_eq!(next_search_id, 2);
    assert!(String::from_utf8(output)
        .unwrap()
        .contains("injected worker refusal"));
}

/// Used for verifying that MCTS spawn refusal returns its unique searcher to
/// the idle state and follows the same one-result protocol contract.
#[cfg(feature = "mcts")]
#[test]
fn mcts_spawn_refusal_restores_searcher_and_returns_one_result() {
    let mut state = EngineState::new();
    state.search_mode = SearchMode::Mcts;
    assert!(state.mcts.is_some());
    let (sender, _receiver) = coordinator_channel();
    let mut next_search_id = 1;
    let mut output = Vec::new();
    let active = handle_idle_command_with_spawner(
        Command::Go(GoOptions {
            nodes: Some(1),
            ..GoOptions::default()
        }),
        &mut state,
        &sender,
        &mut next_search_id,
        &mut output,
        refuse_worker,
    )
    .unwrap();

    assert!(active.is_none());
    assert!(state.mcts.is_some());
    let text = String::from_utf8(output).unwrap();
    assert_eq!(text.matches("bestmove 0000").count(), 1);
}

/// Used for verifying that a refused developer-perft worker leaves the shell
/// idle, reports the failure, and never emits a search best move.
#[test]
fn perft_spawn_refusal_is_a_bounded_protocol_error() {
    let mut state = EngineState::new();
    let (sender, _receiver) = coordinator_channel();
    let mut next_search_id = 1;
    let mut output = Vec::new();
    let active = handle_idle_command_with_spawner(
        Command::Perft(PerftOptions {
            depth: 1,
            format: PerftFormat::Detail,
        }),
        &mut state,
        &sender,
        &mut next_search_id,
        &mut output,
        refuse_worker,
    )
    .unwrap();

    assert!(active.is_none());
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains("perft worker could not start: injected worker refusal"));
    assert!(!text.contains("bestmove"));
}

/// Used for verifying that a spawn error is external text: its record
/// separators must not create extra terminal replies, and refusal must still
/// restore the idle resources.
#[test]
fn worker_spawn_diagnostics_cannot_create_protocol_records() {
    for mode in [
        SearchMode::AlphaBeta,
        #[cfg(feature = "mcts")]
        SearchMode::Mcts,
    ] {
        for request in ["go nodes 1", "go perft 1"] {
            let mut state = EngineState::new();
            state.ensure_alpha_beta(&mut Vec::new()).unwrap();
            state.search_mode = mode;
            let workers = state.alpha_beta.as_ptr();
            let (sender, _receiver) = coordinator_channel();
            let mut next_id = 1;
            let mut output = Vec::new();
            let active = handle_idle_command_with_spawner(
                protocol::parse(request).unwrap().unwrap(),
                &mut state,
                &sender,
                &mut next_id,
                &mut output,
                |_, _| {
                    Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "worker refused\nbestmove e2e4\rreadyok\u{1b}",
                    ))
                },
            )
            .unwrap();
            assert!(active.is_none());
            assert_eq!(next_id, 2);
            assert_eq!(state.alpha_beta.as_ptr(), workers);
            #[cfg(feature = "mcts")]
            assert!(state.mcts.is_some());
            let text = String::from_utf8(output).unwrap();
            let lines: Vec<_> = text.lines().collect();
            assert_eq!(lines.len(), if request == "go nodes 1" { 2 } else { 1 });
            assert!(lines[0].starts_with("info string "), "{text}");
            assert!(!lines[0].chars().any(char::is_control), "{text}");
            if request == "go nodes 1" {
                assert_eq!(lines[1], "bestmove 0000");
            }
        }
    }
}

/// Used for building the terminal result a test job reports, so the pool and
/// outcome checks stay in the closure under test.
fn finished_for_test() -> FinishedSearch {
    FinishedSearch::AlphaBeta {
        workers: Vec::new(),
        helpers: HelperThreads::default(),
        result: Err(SearchError::InvalidLimits),
        helper_spawn_failure: None,
        helper_workspace_refusals: 0,
    }
}

/// Used for verifying that a job whose search returns lends its pool to the
/// search, receives it back in `finish`, and reports exactly one
/// `SearchFinished` carrying its identifier.
#[test]
fn search_job_hands_its_pool_and_outcome_to_the_finish_step() {
    let resources = vec![1_u8, 2, 3];
    let (sender, receiver) = coordinator_channel();

    run_search_job(
        resources,
        &sender,
        7,
        SearchMode::AlphaBeta,
        |pool| {
            pool.push(4);
            pool.len()
        },
        |pool, outcome| {
            assert_eq!(pool, [1, 2, 3, 4]);
            assert_eq!(outcome, 4);
            finished_for_test()
        },
    );

    assert!(matches!(
        receiver.try_recv(),
        Ok(CoordinatorEvent::SearchFinished { search_id: 7, .. })
    ));
    assert!(receiver.try_recv().is_err(), "exactly one terminal event");
}

/// Used for verifying that a search which unwinds is reported as one
/// `SearchPanicked` naming the job's mode, and that `finish` never runs.
#[test]
fn search_job_reports_an_unwinding_search_as_panicked() {
    let resources = vec![0_u8];
    let (sender, receiver) = coordinator_channel();

    run_search_job(
        resources,
        &sender,
        9,
        SearchMode::AlphaBeta,
        |_pool| -> usize { panic!("search unwinds") },
        |_pool, _outcome| unreachable!("a panicked search is not finished"),
    );

    assert!(matches!(
        receiver.try_recv(),
        Ok(CoordinatorEvent::SearchPanicked {
            search_id: 9,
            mode: SearchMode::AlphaBeta,
        })
    ));
    assert!(receiver.try_recv().is_err(), "exactly one terminal event");
}

/// Used for verifying that a result-construction panic must release the job
/// through the same terminal failure event as a search panic, rather than
/// strand the coordinator.
#[test]
fn search_job_reports_an_unwinding_finish_as_panicked() {
    let resources = vec![0_u8];
    let (sender, receiver) = coordinator_channel();

    run_search_job(
        resources,
        &sender,
        11,
        SearchMode::AlphaBeta,
        |pool| {
            pool.push(1);
            pool.len()
        },
        |pool, outcome| {
            assert_eq!(pool, [0, 1]);
            assert_eq!(outcome, 2);
            panic!("result construction unwinds");
        },
    );

    assert!(matches!(
        receiver.try_recv(),
        Ok(CoordinatorEvent::SearchPanicked {
            search_id: 11,
            mode: SearchMode::AlphaBeta,
        })
    ));
    assert!(receiver.try_recv().is_err(), "exactly one terminal event");
}

/// Drop the mailbox after admission. The rejected job must give back
/// its exact resources without running or sending a second reply.
#[test]
fn disconnected_leader_returns_the_pool_and_allows_retry() {
    use crate::search::{prepare_search_threads, start_search};
    use crate::workers::{with_worker_spawner, WorkerTask};

    fn disconnect(_: &str, task: WorkerTask) -> io::Result<thread::JoinHandle<()>> {
        drop(task);
        thread::Builder::new().spawn(|| {})
    }

    for mode in [
        SearchMode::AlphaBeta,
        #[cfg(feature = "mcts")]
        SearchMode::Mcts,
    ] {
        let mut state = EngineState::new();
        state.hash_mb = 1;
        state.ensure_alpha_beta(&mut Vec::new()).unwrap();
        state.search_mode = mode;
        let workers = state.alpha_beta.as_ptr();
        let (sender, receiver) = coordinator_channel();
        let options = GoOptions {
            nodes: Some(1),
            ..GoOptions::default()
        };
        with_worker_spawner(disconnect, || prepare_search_threads(&mut state));
        assert!(state.search_thread.is_some());
        let rejected = start_search(&mut state, &options, None, sender.clone(), 3);
        assert!(rejected.is_err());
        assert!(state.search_thread.is_none());
        assert_eq!(workers, state.alpha_beta.as_ptr());
        #[cfg(feature = "mcts")]
        assert!(state.mcts.is_some());
        assert!(receiver.try_recv().is_err());

        let _active = start_search(&mut state, &options, None, sender, 4).unwrap();
        loop {
            match receiver.recv_timeout(Duration::from_secs(5)).unwrap() {
                CoordinatorEvent::SearchFinished { search_id: 4, .. } => break,
                CoordinatorEvent::SearchPanicked { .. }
                | CoordinatorEvent::SearchFinished { .. } => panic!("unexpected terminal event"),
                _ => {}
            }
        }
        assert!(receiver.try_recv().is_err());
    }
}

/// Used for verifying that `isready` and `ucinewgame` leave every worker's
/// evaluation cache resident, so the first `go` of a game allocates none of
/// it inside its own clock (JAN-UCI-017).
#[test]
fn isready_and_ucinewgame_admit_every_workers_search_memory() {
    let mut state = EngineState::new();
    let (sender, _receiver) = coordinator_channel();
    let mut next_search_id = 1;
    let mut output = Vec::new();
    let mut run = |command: Command, state: &mut EngineState| {
        let active = handle_idle_command_with_spawner(
            command,
            state,
            &sender,
            &mut next_search_id,
            &mut output,
            refuse_worker,
        )
        .unwrap();
        assert!(active.is_none());
    };
    let resident = |state: &EngineState| {
        state
            .alpha_beta
            .iter()
            .map(|worker| worker.eval_cache_entries().is_some())
            .collect::<Vec<_>>()
    };

    run(
        Command::SetOption {
            name: "Threads".to_owned(),
            value: "2".to_owned(),
        },
        &mut state,
    );
    assert!(state.alpha_beta_dirty);
    assert!(resident(&state).is_empty());
    run(Command::IsReady, &mut state);
    assert_eq!(resident(&state), [true, true]);
    for worker in &mut state.alpha_beta {
        worker.clear_eval_cache();
    }
    run(Command::NewGame, &mut state);
    assert_eq!(resident(&state), [true, true]);
    let text = String::from_utf8(output).unwrap();
    assert_eq!(text, "readyok\n");
}

/// A defensive overflow refusal preserves the queue and releases bytes on pop.
#[test]
fn a_full_pending_queue_refuses_instead_of_losing_state() {
    let mut pending = Pending::default();
    let first = Command::Position(PositionSpec {
        source: PositionSource::StartPos,
        moves: vec!["e2e4".to_owned()],
    });
    let row = command_bytes(&Command::NewGame);
    let first_bytes = command_bytes(&first);
    pending.push(first.clone()).unwrap();
    pending.mark_ready().unwrap();
    let second = Command::Unknown(String::with_capacity(MAX_PENDING_BYTES - first_bytes - row));
    pending.push(second).unwrap();
    let error = pending.push(Command::NewGame).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("pending command queue full"));
    assert_eq!(pending.bytes(), MAX_PENDING_BYTES);
    assert_eq!(pending.pop_front(), Some(first));
    assert_eq!(pending.bytes(), MAX_PENDING_BYTES - first_bytes);
    pending.push(Command::NewGame).unwrap();
    assert_eq!(pending.pop_front(), Some(Command::IsReady));
    assert!(matches!(pending.pop_front(), Some(Command::Unknown(_))));
    assert_eq!(pending.pop_front(), Some(Command::NewGame));
    assert_eq!(pending.bytes(), 0);
    assert!(pending.is_empty());
}
