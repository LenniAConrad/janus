# Parallel search (Lazy SMP)

How `Threads > 1` works, what is and is not deterministic, and what it has been
measured to buy. Where the code lives is in [ARCHITECTURE.md](ARCHITECTURE.md).
Every number below is a recorded measurement, with the build, network and
conditions it was taken under; if you cannot reproduce one, treat the claim as
unproven.

## Design

Janus uses Lazy SMP: no work is split explicitly.

- **One pool, one table.** `Threads` workers are built together
  (`alpha_beta_workers_with_allocators` in
  [`janus-uci`](../crates/janus-uci/src/main.rs)). With one thread the worker
  owns a private `TranspositionTable`; with more, all workers share a single
  `SharedTranspositionTable` of the same total `Hash` budget. Every worker has
  its own evaluator state, history, killer and correction tables, Syzygy block
  cache and evaluation cache. When allocating or clearing a large table, Janus
  uses at most the current alpha-beta thread budget and the CPUs available to
  the process. A budget of one keeps the work on the caller.
- **Same root, different schedules.** `search_alpha_beta_parallel` runs worker 0
  on the leader thread. Each active helper gets a searcher through its own
  channel. The threads park between jobs and reuse their searchers on later
  searches. They all start from the same position and game history.
  Helpers desynchronise by
  skipping iterations: helper *i* skips depth *d* when
  `((d + HELPER_SKIP_PHASE[i-1]) / HELPER_SKIP_SIZE[i-1]) % 2 == 1`
  (`helper_skips_iteration`, tables of 64 entries), so at any moment helpers
  are working at different depths and fill the table with bounds the main
  worker then reuses. The main worker skips nothing.
- **Authority.** Only worker 0's result is reported. Helpers contribute nodes
  and tablebase hits to the `info` counters and entries to the table; their
  principal variations are discarded. The final `info` line carries the exact
  totals. Every earlier line (completed depths and the once-a-second progress
  lines) adds the helpers' nodes as a shared tally each helper raises by 1,024
  whenever its own count reaches a multiple of 1,024, so the tally is a lower
  bound, reported nodes never decrease, and the rate a GUI derives counts the
  whole pool (`JAN-UCI-06`). Tablebase hits on those earlier lines are still
  worker 0's alone.
- **Stopping.** The main worker polls the coordinator's stop flag. Helpers
  poll a separate token that `HelperRelease` sets when the main search
  returns or unwinds. The leader collects the helper replies in worker
  order before returning the pool and result. This lets helpers stop
  without spending the rest of their own time budgets.
- **Failure to spawn.** If the host refuses a helper thread, the pool searches
  with the helpers it got and reports it; a refused workspace allocation is
  counted the same way. `Threads` is clamped to 1..1024.
- **Policy/value evaluators.** CNN and BT4 use MCTS with one tree worker.
  `Threads` configures their CPU inference teams.
- **Per-worker memory.** The static evaluation caches share a 128 MiB
  budget, separate from `Hash`. Each worker gets 8 MiB through 16 threads,
  4 MiB at 17–32, 2 MiB at 33–64 and 1 MiB thereafter. Above 128 threads
  the one MiB minimum takes precedence. See `eval_cache_size_for_threads`.

### The shared table

`SharedTranspositionTable` is a direct-mapped array with one entry per bucket.
A writer takes a per-bucket sequence lock with compare-and-exchange, writes
key, payload and generation, and publishes with a release store; a reader
samples the sequence before and after its loads and treats any contention as a
miss. A store gives up after four failed lock attempts. Misses and dropped
stores are cheap by design: this is a cache, so the protocol never blocks a
search. The invariants (no torn key, payload or generation is ever accepted)
are the part that needs sequential-model and torn-read tests before it is
changed.

## Determinism

- `Threads=1` is the reference. With one thread, a node-, depth- or
  simulation-limited search reproduces the same move, score and node count on
  every SIMD backend; the `bench` signature fingerprints this.
- With several threads, node counts and occasionally the move vary from run to
  run, because the order in which helpers publish entries is a race. This is
  accepted and documented rather than hidden.
- A node limit is partitioned across active workers exactly
  (`per_worker_limits`). Helpers participate only when each active worker can
  receive at least 32 nodes. The leader can use smaller budgets alone. The
  reported total is the nodes of the workers that completed, and helpers are
  stopped (`HelperRelease`) as soon as worker 0 returns, so with several threads
  it can fall short of the limit. Compare fixed-node runs by nodes per second,
  not by assuming the total is the limit.
- Wall-clock limits are machine dependent at any thread count.

## What it buys

All figures: `UpstreamNNUE` with `nn-fcf986aea78a`, AVX-512 build.

**Throughput** (400,000 nodes per run, `Hash=64`, three repeats, pinned to four cores):

| Threads | NPS | Speedup |
|---|---:|---:|
| 1 | 418,402 | 1.00 |
| 2 | 791,912 | 1.89 |
| 4 | 1,591,665 | 3.80 |

The repeat of the one-thread run differs by 4.3 %, which is the uncertainty on
the ratios. A fixed-time run on kiwipete (3 s, `Hash=256`, two runs) gave 1.12,
2.11, 4.12 and 6.20 Mnps for 1, 2, 4 and 8 threads (1.0×, 1.9×, 3.7×, 5.5×),
with the main thread's nominal depth at 17, 18, 21 and 20: eight threads reached
no more depth than four.

**Strength** (`FIX-20260914-659`): four threads against one thread, the same
build, 10+0.10, `Hash=64`, one match worker, 100 paired openings, 200 distinct
games.

Result 55-135-10, 61.25 %, **+79.5 Elo [+56.1, +103.7]**. Against an
opponent that also scales (`STR-20260914-662`, Stockfish 10 at 10+0.10, 100
identical openings per arm): **+41.9 [+6.9, +77.7]** at one thread a side and
**+26.1 [−6.9, +57.9]** at four, so Janus gains from threads about as much as
Stockfish 10 does within that sample's noise.

The "about +80 Elo for four threads" headline is the first of these results;
it is one build, one network, one time control and one host, measured while
other jobs ran on the remaining CPUs.

## History worth knowing

Before `FIX-20260914-659` (see `DIAG-20260914-650`) four threads scored 44.8 %
against one thread over 48 games and 28.1 % against Stockfish 8 where one thread
scored 62.5 % (16 games each). The cause was not the search: `bestmove` waited
for every helper after the main worker had stopped on its soft budget, so the
extra throughput was spent on the clock. Every earlier probe had used
`go movetime`, where the soft and hard budgets coincide, which is why the
defect could not show there. `HelperRelease` is that fix; the lesson is to
measure parallel search on a real clock, never on `movetime` alone.

## Open questions

- Eight threads show no depth or measured strength gain over four on the
  recorded runs, and no clocked 2-versus-1 or 8-versus-4 match is cited here.
- Every figure above is `UpstreamNNUE`; no `Classical` scaling run is cited here.
