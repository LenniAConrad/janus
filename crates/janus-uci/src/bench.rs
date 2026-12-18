//! Fixed-workload developer benchmark.
//!
//! A `bench` exists so two builds can be compared on one host without a
//! harness: the same positions, the same node budget, and a fingerprint of
//! each position index, best move, score and node count. The position rows also
//! report depth, which the fingerprint omits; PV is not emitted. Timing
//! comparisons must validate the complete rows as well as the signature.
//! The report names the evaluator that produced the fingerprint.
//!
//! `janus bench` on the command line adds a second pass, the corpus searched
//! to [`BENCH_DEPTH`](crate::bench::BENCH_DEPTH), whose node total is the
//! `Nodes searched` line that `OpenBench` reads to identify a build.

// Parses untrusted input: failures are `Err`, never a panic. Tests keep their
// unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use crate::workers::{capped_alpha_beta_workers, spawn_named_worker};
use crate::CoordinatorEvent;
use crate::JanusEvaluator;
use janus_core::Position;
use janus_engine::{AlphaBeta, SearchLimits, SearchResult, MAX_DEPTH};
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc::SyncSender, Arc};
use std::thread::JoinHandle;
use std::time::Instant;

/// Owned cancellation and joining state for one interactive benchmark.
pub(super) struct ActiveBench {
    /// Nonzero identifier used to reject stale completion events.
    pub(super) id: u64,
    /// Cooperative stop token observed between positions and inside search.
    pub(super) stop: Arc<AtomicBool>,
    /// Worker reclaimed before any queued command can use engine state.
    pub(super) handle: JoinHandle<()>,
}

/// Starts an isolated benchmark without blocking the coordinator.
///
/// The evaluator is shared immutably; all search workers and output are private.
/// Completion returns a bounded corpus report or a diagnostic, including panic
/// recovery.
///
/// # Arguments
///
/// * `state` - evaluator and hash budget to snapshot
/// * `sender` - completion channel owned by the coordinator
/// * `job_id` - identifier assigned to this benchmark
///
/// # Errors
///
/// Returns the spawn error without starting a workload.
pub(super) fn start_bench(
    state: &crate::EngineState,
    sender: SyncSender<CoordinatorEvent>,
    job_id: u64,
) -> io::Result<ActiveBench> {
    let evaluator = state.active_evaluator.clone();
    let hash_mb = state.hash_mb;
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let handle = spawn_named_worker("janus-bench", move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut output = Vec::new();
            run_bench_with_stop(
                &evaluator,
                hash_mb,
                BENCH_NODES,
                capped_alpha_beta_workers,
                &worker_stop,
                &mut output,
            )?;
            Ok(output)
        }))
        .unwrap_or_else(|_| Err(io::Error::other("bench worker panicked")));
        let _ = sender.send(CoordinatorEvent::BenchFinished {
            job_id,
            result,
            finished_at: Instant::now(),
        });
    })?;
    Ok(ActiveBench {
        id: job_id,
        stop,
        handle,
    })
}

/// Used for identifying the corpus and limits below.
///
/// Bumped whenever a position, its order, the node budget, **or the way the
/// fingerprint is mixed** changes, because a signature only means something
/// against a stated corpus and a stated way of computing it. Two builds are
/// comparable when this number and the evaluator name both match **and they
/// benched at the same `Hash`**: the table size reaches the search, so it
/// reaches the fingerprint too. The caller must fix the hash size because
/// the report line does not carry it.
///
/// The mixing rule is easy to forget: changing `mix`, or what is fed into it,
/// moves every signature without moving the engine. That happened once during
/// this command's own development -- a `clippy` fix replaced a sign-extending
/// cast of the score with a zero-extending one, and the fingerprint changed
/// while the search did not.
pub(crate) const BENCH_CORPUS_VERSION: u32 = 1;

/// Used for budgeting the nodes searched per position.
///
/// A node budget rather than a depth: this engine reproduces a fixed-node
/// search exactly, which is what makes the fingerprint a correctness check
/// rather than a timing artifact, and every position costs the same work, so
/// the timing line compares like with like. The node total is therefore the
/// same for every build; [`BENCH_DEPTH`] supplies the total that is not.
pub(crate) const BENCH_NODES: u64 = 60_000;
/// Used for setting the search depth of the second pass that `janus bench` runs.
///
/// `OpenBench`, and match runners modelled on it, identify a build by the
/// `Nodes searched` total its `bench` prints: a test whose stated bench differs
/// from the built engine's is refused as the wrong build. The fixed-node pass
/// totals [`BENCH_NODES`] per position in every build, so that number could
/// not tell two builds apart. A depth-limited search's node count moves with
/// any change to what the search visits, which is what an identifier needs.
/// Depth 12 takes about 1.2 million nodes with `Classical`, a few seconds on
/// one thread.
pub(crate) const BENCH_DEPTH: u8 = 12;

/// Used for listing the fixed corpus: openings, middlegames, tactics, and endgames.
///
/// Chosen to exercise different shapes of the evaluation and search rather
/// than to be hard. The pawn endgame is included precisely because it takes
/// the non-incremental evaluation path the others do not.
pub(crate) const BENCH_POSITIONS: [&str; 12] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
    "3r1k2/4npp1/1ppr3p/p6P/P2PPPP1/1NR5/5K2/2R5 w - - 0 1",
    "2q1rr1k/3bbnnp/p2p1pp1/2pPp3/PpP1P1P1/1P2BNNP/2BQ1PRK/7R b - - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "8/8/8/8/8/4k3/4p3/4K3 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    "r4rk1/1b2bppp/ppq2n2/2p1p3/2P1P3/1PN1BN2/P3QPPP/2RR2K1 w - - 0 1",
];

/// Numeric totals from the same workload and timing interval as the report.
///
/// Refused positions retain the benchmark's existing skip behavior, so the
/// total includes only successfully searched positions.
pub(crate) struct BenchReport {
    /// Used for counting aggregate nodes from successfully completed position searches.
    pub(crate) total_nodes: u64,
    /// Used for reporting nodes per second over measured search calls, or zero for zero
    /// elapsed time.
    ///
    /// Worker construction and report output are outside this timing interval.
    pub(crate) nps: u128,
}

/// Used for running the fixed benchmark and writing its report.
///
/// Each position is searched by a freshly built single worker, so no
/// transposition entry from the game in progress -- or from the previous
/// benchmark position -- can reach it. That is what makes repeated runs
/// identical, and an identical fingerprint is the whole point.
///
/// # Arguments
///
/// * `evaluator` - the active evaluator, benchmarked as configured
/// * `hash_mb` - transposition budget for each position's fresh worker
/// * `nodes` - per-position node budget; the command always passes
///   [`BENCH_NODES`], and only tests vary it, so the published workload stays
///   fixed while a test can still run in a debug build
/// * `build_workers` - the pool constructor, injected so tests can refuse
/// * `output` - protocol sink
///
/// # Returns
///
/// The node total and throughput written in the report, after all report writes
/// succeed. The caller owns any final flushing of `output`.
///
/// # Errors
///
/// Returns any error the sink reports. A position that cannot be parsed or
/// searched is reported and skipped rather than ending the run, so one bad
/// entry cannot make the command unusable.
pub(crate) fn run_bench<F>(
    evaluator: &JanusEvaluator,
    hash_mb: usize,
    nodes: u64,
    build_workers: F,
    output: &mut impl Write,
) -> io::Result<BenchReport>
where
    F: Fn(&JanusEvaluator, usize, usize) -> Vec<AlphaBeta<JanusEvaluator>>,
{
    run_bench_with_stop(
        evaluator,
        hash_mb,
        nodes,
        build_workers,
        &AtomicBool::new(false),
        output,
    )
}

/// Runs the fixed-node workload with cooperative cancellation.
///
/// Interrupted workloads return an error and never publish a partial signature.
///
/// # Arguments
///
/// * `evaluator` - frozen evaluator for all positions
/// * `hash_mb` - per-position fresh-worker hash budget
/// * `nodes` - per-position node budget
/// * `build_workers` - fallible worker-pool constructor
/// * `stop` - shared cancellation token checked between and within searches
/// * `output` - report sink
///
/// # Errors
///
/// Returns interruption or report-output errors.
pub(crate) fn run_bench_with_stop<F>(
    evaluator: &JanusEvaluator,
    hash_mb: usize,
    nodes: u64,
    build_workers: F,
    stop: &AtomicBool,
    output: &mut impl Write,
) -> io::Result<BenchReport>
where
    F: Fn(&JanusEvaluator, usize, usize) -> Vec<AlphaBeta<JanusEvaluator>>,
{
    let limits = SearchLimits::depth(MAX_DEPTH).with_nodes(nodes);
    let mut signature = 0xcbf2_9ce4_8422_2325_u64;
    let pass = search_corpus(
        evaluator,
        hash_mb,
        &limits,
        &build_workers,
        stop,
        output,
        |output, index, result| {
            let best = result
                .best_move
                .map_or_else(|| "0000".to_owned(), |mv| mv.to_string());
            writeln!(
                output,
                "info string bench position {index} move {best} score {} depth {} nodes {}",
                result.score, result.depth, result.nodes
            )?;
            signature = mix(signature, index as u64);
            for byte in best.as_bytes() {
                signature = mix(signature, u64::from(*byte));
            }
            // The score's bit pattern, not its value: a negative score must
            // still mix, and `as u64` would sign-extend while `cast_unsigned` is
            // newer than this crate's MSRV.
            signature = mix(
                signature,
                u64::from(u32::from_ne_bytes(result.score.to_ne_bytes())),
            );
            signature = mix(signature, result.nodes);
            Ok(())
        },
    )?;
    if stop.load(Ordering::Relaxed) {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "bench cancelled",
        ));
    }
    let CorpusPass {
        nodes: total_nodes,
        searched,
        elapsed_nanos,
    } = pass;

    // The fingerprint first and alone: two builds whose signatures differ did
    // not search the same way, and comparing their timings is meaningless.
    writeln!(
        output,
        "info string bench signature {signature:016x} corpus {BENCH_CORPUS_VERSION} budget {nodes} positions {searched} nodes {total_nodes} evaluator {}",
        evaluator.kind().uci_name()
    )?;
    // Timing second and separately, because it is the part that is not
    // reproducible and must never be read as part of the fingerprint.
    let millis = elapsed_nanos / 1_000_000;
    let nps = nodes_per_second(total_nodes, elapsed_nanos);
    writeln!(
        output,
        "info string bench timing elapsed_ms {millis} nps {nps}"
    )?;
    Ok(BenchReport { total_nodes, nps })
}

/// Used for the command-line benchmark's second pass: the corpus searched to
/// [`BENCH_DEPTH`], whose node total identifies the build.
///
/// Each position gets a fresh single worker, as in [`run_bench`], so the total
/// is the same on every run, platform and tier. One summary line is written;
/// the per-position rows and the timing stay with the fixed-node pass.
///
/// # Arguments
///
/// * `evaluator` - the active evaluator, benchmarked as configured
/// * `hash_mb` - transposition budget for each position's fresh worker
/// * `depth` - search depth of every position; the command always passes
///   [`BENCH_DEPTH`], and only tests vary it
/// * `build_workers` - the pool constructor, injected so tests can refuse
/// * `output` - protocol sink
///
/// # Returns
///
/// The pass's node total and its search-only throughput.
///
/// # Errors
///
/// Returns any error the sink reports. A position that cannot be parsed or
/// searched is reported and skipped, as in [`run_bench`].
pub(crate) fn run_depth_bench<F>(
    evaluator: &JanusEvaluator,
    hash_mb: usize,
    depth: u8,
    build_workers: F,
    output: &mut impl Write,
) -> io::Result<BenchReport>
where
    F: Fn(&JanusEvaluator, usize, usize) -> Vec<AlphaBeta<JanusEvaluator>>,
{
    let limits = SearchLimits::depth(depth);
    let pass = search_corpus(
        evaluator,
        hash_mb,
        &limits,
        &build_workers,
        &AtomicBool::new(false),
        output,
        |_, _, _| Ok(()),
    )?;
    writeln!(
        output,
        "info string bench depth {depth} corpus {BENCH_CORPUS_VERSION} positions {} nodes {} evaluator {}",
        pass.searched,
        pass.nodes,
        evaluator.kind().uci_name()
    )?;
    Ok(BenchReport {
        total_nodes: pass.nodes,
        nps: nodes_per_second(pass.nodes, pass.elapsed_nanos),
    })
}

/// Totals of one search pass over [`BENCH_POSITIONS`].
struct CorpusPass {
    /// Used for counting the nodes of the positions searched successfully.
    nodes: u64,
    /// Used for counting the positions searched successfully.
    searched: usize,
    /// Used for measuring wall time inside the search calls only, in nanoseconds.
    elapsed_nanos: u128,
}

/// Used for searching every corpus position once under `limits`, each with a
/// freshly built single worker, and handing each result to `visit`.
///
/// # Arguments
///
/// * `evaluator` - the evaluator the workers are built with
/// * `hash_mb` - transposition budget for each fresh worker
/// * `limits` - the limits of every search
/// * `build_workers` - the pool constructor
/// * `stop` - cancellation token shared with every position search
/// * `output` - protocol sink, also passed to `visit`
/// * `visit` - called with the sink, the position index and the result of
///   each successful search, in corpus order
///
/// # Returns
///
/// The node total, the count and the search-only time of the successful
/// searches.
///
/// # Errors
///
/// Returns any error the sink or `visit` reports. A position that cannot be
/// parsed, gets no worker or is refused is reported on its own line and
/// skipped.
fn search_corpus<F, W, V>(
    evaluator: &JanusEvaluator,
    hash_mb: usize,
    limits: &SearchLimits,
    build_workers: &F,
    stop: &AtomicBool,
    output: &mut W,
    mut visit: V,
) -> io::Result<CorpusPass>
where
    F: Fn(&JanusEvaluator, usize, usize) -> Vec<AlphaBeta<JanusEvaluator>>,
    W: Write,
    V: FnMut(&mut W, usize, &SearchResult) -> io::Result<()>,
{
    let mut pass = CorpusPass {
        nodes: 0,
        searched: 0,
        elapsed_nanos: 0,
    };
    for (index, fen) in BENCH_POSITIONS.iter().enumerate() {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let Ok(position) = Position::from_fen(fen) else {
            writeln!(output, "info string bench position {index} unparsable")?;
            continue;
        };
        let mut workers = build_workers(evaluator, 1, hash_mb);
        let Some(worker) = workers.first_mut() else {
            writeln!(output, "info string bench position {index} no worker")?;
            continue;
        };
        let started = Instant::now();
        let result = worker.search_with_stop(&position, limits.clone(), stop);
        pass.elapsed_nanos += started.elapsed().as_nanos();
        let Ok(result) = result else {
            writeln!(output, "info string bench position {index} search refused")?;
            continue;
        };
        visit(output, index, &result)?;
        pass.nodes += result.nodes;
        pass.searched += 1;
    }
    Ok(pass)
}

/// Used for a pass's search-only throughput.
///
/// # Arguments
///
/// * `nodes` - nodes searched
/// * `elapsed_nanos` - time spent searching them
///
/// # Returns
///
/// Nodes per second, or zero when no time was measured.
fn nodes_per_second(nodes: u64, elapsed_nanos: u128) -> u128 {
    u128::from(nodes)
        .saturating_mul(1_000_000_000)
        .checked_div(elapsed_nanos)
        .unwrap_or(0)
}

/// Used for mixing one value into the running fingerprint.
///
/// FNV-1a over 64-bit words: order-dependent, dependence on every input bit,
/// and no dependence on anything outside this file -- so a signature printed
/// by one build means the same thing in another.
const fn mix(state: u64, value: u64) -> u64 {
    let mut state = state ^ value;
    state = state.wrapping_mul(0x0000_0100_0000_01b3);
    state
}
