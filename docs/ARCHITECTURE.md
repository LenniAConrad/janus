# Architecture

A map of Janus for someone who has to change it: the crates and what each one
owns, the path one UCI command takes through them, and the module that holds
each mechanism. The code is the authority; every module documents its own
contract in a `//!` block, and this page only says where to look and how the
pieces meet.
The mechanisms themselves are described
in [SEARCH.md](SEARCH.md) (alpha-beta features and parameters),
[EVALUATION.md](EVALUATION.md) (the classical evaluator) and
[SMP.md](SMP.md) (Lazy SMP and its measured effect). The output of the
developer commands `bench`, `d`, `eval` and `go perft` is specified in
[COMMANDS.md](COMMANDS.md).

## Crates

The engine builds from four Rust crates. Production crate dependencies stay
within the workspace and the standard library. Only the two NNUE SIMD leaves
may use Rust `unsafe` (see [CPU tiers](BUILDING.md#cpu-tiers-and-rustflags)).

| Crate | Owns | Depends on |
|---|---|---|
| [`janus-core`](../crates/janus-core/src/lib.rs) | Position, FEN, move generation, make/unmake, repetition keys, and perft | Standard library |
| [`janus-simd`](../crates/janus-simd/src/lib.rs) | Safe row-kernel interface, scalar reference and compile-time SIMD backends for `UpstreamNNUE` | Standard library |
| [`janus-engine`](../crates/janus-engine/src/lib.rs) | Alpha-beta, MCTS, evaluators, transposition tables, tablebases, limits and scores | `janus-core`, `janus-simd` |
| [`janus-uci`](../crates/janus-uci/src/main.rs) | UCI parsing, option mapping, the coordinator thread, Lazy-SMP worker pool, clock management, and `bench` | `janus-core`, `janus-engine` |
| [`native/opencl`](../native/opencl/README.md) | Optional C++ subprocess for BT4 GPU inference | Engine connection over pipes |

Rules live in `janus-core` and nowhere else: UCI and the searchers never
re-derive legality. Engine algorithms live in `janus-engine`; the UCI crate
composes them into a player and is the only place the pieces are wired together.

## One command, end to end

```text
 stdin ──► janus-uci-input thread ──► CoordinatorEvent channel (bounded)
              read_line_bounded                │
              protocol::parse                  ▼
                                    coordinator loop (`coordinator.rs`)
                                    sole writer of stdout, owns EngineState
                                               │ go
                                               ▼
                                   one background job at a time
                           ┌───────────────────┴────────────────────┐
                           ▼                                        ▼
              alpha-beta pool (Threads = N)                  MCTS (single thread)
              main worker + N-1 Lazy-SMP helpers             PUCT over a policy/value
              share one SharedTranspositionTable             Evaluator (CNN, BT4)
                           │                                        │
                           ▼                                        ▼
                  SearchEvaluator                            Evaluator
        Classical / NNUE families / material           (value + policy logits)
                           │                                        │
                           └──────────────► janus-core ◄────────────┘
                              Position: legal moves, make/unmake, keys
```

- **Input.** [`protocol.rs`](../crates/janus-uci/src/protocol.rs) reads lines
  under a hard length cap and parses them into `Command` values; a line that
  does not parse becomes an event instead of being dropped, so a malformed `go`
  still gets its `bestmove`.
- **Coordinator.** [`coordinator.rs`](../crates/janus-uci/src/coordinator.rs) has one
  coordinator loop that is both the sole consumer of events and the sole writer
  of standard output. It applies idle commands in arrival order and runs at
  most one job (a search or a developer perft) at a time; every accepted `go`
  yields exactly one `bestmove`. The module documentation spells out the
  queueing rules while a job runs and how `Eval` and `Eval File` interact.
- **Search jobs.** [`search.rs`](../crates/janus-uci/src/search.rs) sends the
  parked leader a `SearchTask` through a one-slot channel. The task owns the
  alpha-beta workers and helper handles or the MCTS searcher. A failed send
  returns the task, so the coordinator can restore those resources and start
  a new leader on the next search. On success the leader returns the resources
  with the result. In builds that unwind after a panic, the coordinator
  rebuilds a lost pool.
- **Search pool.** `search_alpha_beta_parallel` in
  [`parallel.rs`](../crates/janus-uci/src/parallel.rs) runs the main worker
  on the leader and lends additional searchers to parked helper threads.
  Each active worker calls `search_request_with_syzygy_root` in
  [`alpha_beta/root.rs`](../crates/janus-engine/src/alpha_beta/root.rs)
  with its own index. With `Threads=1` the leader searches alone.
- **Game reset.** `AlphaBeta::clear_pool` clears each idle worker's private
  history and evaluation cache. For workers sharing a table, the helpers
  temporarily release their handles. If `Arc::get_mut` grants exclusive
  access, the leader invalidates the main table and saved lines without
  locking individual entries. Otherwise the normal bucket locks apply.
- **Result.** The main worker's move is the reported move; helpers only
  populate the shared table and never report. Node counts and occasionally the
  move vary between runs with `Threads>1`, by design.
- **Bench.** [`bench.rs`](../crates/janus-uci/src/bench.rs) runs a fixed
  position set at a fixed node budget single-threaded; its fingerprint (the
  *bench signature*) is how a refactor proves it did not change search.

## `janus-core`: rules

| Module | Contents |
|---|---|
| [`square.rs`](../crates/janus-core/src/square.rs) | `Square`: validated 0..63 index, `a8 = 0` through `h1 = 63` (ChessRTK's layout). |
| [`types.rs`](../crates/janus-core/src/types.rs) | `Color`, `PieceKind`, `Piece` and their stable index ranges. |
| [`mv.rs`](../crates/janus-core/src/mv.rs) | `Move`: a packed `u16` (from, to, promotion), `NO_MOVE`, UCI conversion. |
| [`position.rs`](../crates/janus-core/src/position.rs) | `Position` stores a mailbox, piece bitboards, colour occupancy and cached king squares. Its private placement primitives support reversible transitions. |
| [`position/castling.rs`](../crates/janus-core/src/position/castling.rs) | Typed permissions, rook identity slots and castling paths for orthodox chess and Chess960. |
| [`position/fen.rs`](../crates/janus-core/src/position/fen.rs) | Strict FEN parsing, serialization and cross-field validation. |
| [`position/key.rs`](../crates/janus-core/src/position/key.rs) | Frozen repetition and table keys, with compile-time piece-square words. |
| [`position/uci_moves.rs`](../crates/janus-core/src/position/uci_moves.rs) | Position-aware UCI move parsing and formatting, including Chess960 aliases. |
| [`position/oracle.rs`](../crates/janus-core/src/position/oracle.rs) | Test-only (`#[cfg(test)]`): a second `impl Position` holding the legacy geometric attack scans, the pre-shared-movegen pseudo-legal generators and the slow make/unmake legality oracle that the shared movegen is compared against. Compiled into test builds only. |
| [`position/attack_tests.rs`](../crates/janus-core/src/position/attack_tests.rs) | Test-only (`#[cfg(test)]`): `position::attack_tests`, the parity tests of attack queries, move generation and hashing against `oracle.rs` and the frozen Zobrist words. |
| [`position/castling_rights_tests.rs`](../crates/janus-core/src/position/castling_rights_tests.rs) | Test-only (`#[cfg(test)]`): `position::castling_rights_tests`, the permission-constant and subset tests of the four-bit `CastlingRights` mask. |
| [`position/movegen/mod.rs`](../crates/janus-core/src/position/movegen/mod.rs) | The sole pseudo-legal and legal generator, attack queries, pin classification and reusable move scratch. Translated from the frozen ChessRTK core. The `non_sliding_attacks` module exposes knight and king attacks, pawn origins and bulk pawn attacks to search and evaluation. |
| [`position/movegen/sliding.rs`](../crates/janus-core/src/position/movegen/sliding.rs) | Magic-bitboard slider attack tables, built deterministically at first use from safe reference arithmetic. |
| [`position/transition.rs`](../crates/janus-core/src/position/transition.rs) | `make_move` / `unmake_move` and the null move. Validation completes before any mutation; the returned `Undo` owns exactly what LIFO reversal needs, so search never clones a position per ply. |
| [`position/tolerant_fen.rs`](../crates/janus-core/src/position/tolerant_fen.rs) | GUI metadata repairs through the strict FEN parser, castling validator and legal en-passant test; returns one diagnostic per repair while leaving strict oracle parsing unchanged. |
| [`perft.rs`](../crates/janus-core/src/perft.rs) | Perft, checked and unchecked, with cancellation and overflow-safe counters; the correctness oracle for everything above. |
| [`error.rs`](../crates/janus-core/src/error.rs) | `CoreError`, the one fallible-operation error type. |

## `janus-engine`: search

| Module | Contents |
|---|---|
| [`alpha_beta.rs`](../crates/janus-engine/src/alpha_beta.rs) | `AlphaBeta<E>`: iterative deepening, aspiration windows, quiescence, the pruning, reduction and extension stack, move ordering and history tables, correction history, the evaluation cache. Main-worker, helper and root-move-restricted (`MultiPV`) entry points. Holds its evaluator, its table, an optional Syzygy `Prober` and the tables that persist across moves of a game. The runtime search settings and effective margins live in [`alpha_beta/params.rs`](../crates/janus-engine/src/alpha_beta/params.rs), static exchange evaluation in [`alpha_beta/exchange.rs`](../crates/janus-engine/src/alpha_beta/exchange.rs), the timed schedule of hard-clock reads in [`alpha_beta/clock_poll.rs`](../crates/janus-engine/src/alpha_beta/clock_poll.rs), the evaluation cache and transposition-table storage in [`alpha_beta/storage.rs`](../crates/janus-engine/src/alpha_beta/storage.rs), the shared `SearchRequest` driver and partial-root helpers in [`alpha_beta/root.rs`](../crates/janus-engine/src/alpha_beta/root.rs), single-line convenience methods in [`alpha_beta/root_compat.rs`](../crates/janus-engine/src/alpha_beta/root_compat.rs), quiescence search and its table store in [`alpha_beta/quiescence.rs`](../crates/janus-engine/src/alpha_beta/quiescence.rs), the static-evaluation scoring and correction history with its structure keys in [`alpha_beta/static_eval.rs`](../crates/janus-engine/src/alpha_beta/static_eval.rs), move ordering, the history tables and their updates in [`alpha_beta/history.rs`](../crates/janus-engine/src/alpha_beta/history.rs), the main search node, its pruning and reduction stack and their tuning constants in [`alpha_beta/negamax.rs`](../crates/janus-engine/src/alpha_beta/negamax.rs). |
| [`search_math.rs`](../crates/janus-engine/src/search_math.rs) | Pure formulas (reductions, budget scaling) kept free of tree state so each is unit-testable and saturates on hostile input. |
| [`limits.rs`](../crates/janus-engine/src/limits.rs) | `SearchLimits` (depth, nodes, wall clock), `SearchClock` (a shared live deadline) and the `clock_*` functions that turn a game clock into soft and hard per-move budgets. |
| [`score.rs`](../crates/janus-engine/src/score.rs) | Score conventions: `MATE_SCORE` and `TB_WIN_SCORE` bands, clamping of static evaluations below both. |
| [`tt.rs`](../crates/janus-engine/src/tt.rs) | `TranspositionTable` (exact, single-thread reference) and `SharedTranspositionTable` (per-bucket sequence lock built from std atomics; a contended probe or store is a miss, never a wait). The 64-bit payload packs move, bound, 13-bit depth, was-PV flag and score; entries carry the full 64-bit key. |
| [`threading.rs`](../crates/janus-engine/src/threading.rs) | Fallible scoped-thread admission with a synchronous fallback, used by table clearing and network inference so a refused thread degrades instead of panicking. |
| [`mcts.rs`](../crates/janus-engine/src/mcts.rs) | `Mcts<E: Evaluator>`: deterministic single-thread PUCT over an arena, for policy/value networks. Feature `mcts` (default). The configuration, limits and error types are in [`mcts/config.rs`](../crates/janus-engine/src/mcts/config.rs), the arena nodes, child expansion and PUCT selection in [`mcts/tree.rs`](../crates/janus-engine/src/mcts/tree.rs), exact win/draw/loss proof propagation in [`mcts/proof.rs`](../crates/janus-engine/src/mcts/proof.rs), the softmax and handcrafted priors in [`mcts/priors.rs`](../crates/janus-engine/src/mcts/priors.rs), and the result types with the principal variation in [`mcts/result.rs`](../crates/janus-engine/src/mcts/result.rs). |
| [`syzygy/`](../crates/janus-engine/src/syzygy/mod.rs) | Safe Syzygy probing with bounded positional reads and no memory mapping: [`material.rs`](../crates/janus-engine/src/syzygy/material.rs) (keys and registry), [`table.rs`](../crates/janus-engine/src/syzygy/table.rs) (header parsing), [`encode.rs`](../crates/janus-engine/src/syzygy/encode.rs) (index tables), [`file.rs`](../crates/janus-engine/src/syzygy/file.rs) (bounded reads), [`pairs.rs`](../crates/janus-engine/src/syzygy/pairs.rs) (RE-Pair and Huffman decoding), [`cache.rs`](../crates/janus-engine/src/syzygy/cache.rs) (shared byte-budgeted cache), [`probe.rs`](../crates/janus-engine/src/syzygy/probe.rs) (WDL and DTZ), [`root.rs`](../crates/janus-engine/src/syzygy/root.rs) (root-move ranking). |

Lazy SMP, concretely: all workers search the same root from the same history,
each with its own `AlphaBeta` (evaluator state, history tables, and Syzygy
probe counters). Workers exchange search entries through one
`SharedTranspositionTable` and share the Syzygy storage and leader root
ranking. Changes to TT publication need sequential-model and torn-read
coverage (see the TT contract document).

## `janus-engine`: evaluation

Both searchers use [`Evaluator::evaluate`](../crates/janus-engine/src/evaluator.rs)
for the static score from the side to move, in the evaluator’s own unit.
Each searcher extends that contract with its own operations.

- `SearchEvaluator` adds alpha-beta’s cache policy and incremental state hooks
  (`begin_search`, `move_played`, `null_move_played` and `evaluate_at`).
- `MctsEvaluator` adds path history and policy/value predictions. With the
  defaults, MCTS derives the game outcome estimate from the static score
  and supplies its own move priors.

| Module | Family | Notes |
|---|---|---|
| [`classical.rs`](../crates/janus-engine/src/classical.rs) | Hand-crafted `Classical` | Needs no file. [`classical/research.rs`](../crates/janus-engine/src/classical/research.rs) holds every hidden `research_*` entry point (the A/B flavours and the diagnostic timers), none of which the released evaluator calls. The stateless bitboard and square helpers every evaluation term shares (attack sets, file, rank and flank masks, pawn attack and push masks, king rings) live in [`classical/geometry.rs`](../crates/janus-engine/src/classical/geometry.rs), and the pawn-structure, passed-pawn and endgame-initiative terms, with the hidden feature extractors built on the same traversal, in [`classical/pawns.rs`](../crates/janus-engine/src/classical/pawns.rs); the king-safety terms (castled placement and shelter, king-zone pressure, the king-danger feature extractor) are in [`classical/king.rs`](../crates/janus-engine/src/classical/king.rs); the piece terms (mobility and activity, outposts, threats, rook-file, bishop and space terms, absolute pins) are in [`classical/pieces.rs`](../crates/janus-engine/src/classical/pieces.rs); the position-wide attack and mobility accumulators every term reads are built once by [`classical/attack_maps.rs`](../crates/janus-engine/src/classical/attack_maps.rs), and the compact piece-placement term with its folded delta table is in [`classical/piece_square.rs`](../crates/janus-engine/src/classical/piece_square.rs). |
| [`nnue.rs`](../crates/janus-engine/src/nnue.rs) | `CompactNNUE` | CRTK NNUE v1 float format. Each board pass rebuilds both sums in square order. Widths through 256 use stack storage and wider models share one allocation across perspectives. |
| [`upstream_nnue.rs`](../crates/janus-engine/src/upstream_nnue.rs) | `UpstreamNNUE` | Stockfish `CURRENT/BIG` (`SFNNv13`) integer inference. See the [loader and search modules](#currentbig-modules) below. |
| [`janus-simd`](../crates/janus-simd/src/lib.rs) | Upstream NNUE integer kernels | The `Backend` trait exposes row arithmetic. [`scalar.rs`](../crates/janus-simd/src/scalar.rs) implements the reference. [`vector.rs`](../crates/janus-simd/src/vector.rs) shares one set of chunked kernels over primitives supplied by [`avx2.rs`](../crates/janus-simd/src/avx2.rs) and [`avx512.rs`](../crates/janus-simd/src/avx512.rs). The leaves contain the single-intrinsic wrappers. The gate compares every tier with scalar. |
| [`sf19_nnue.rs`](../crates/janus-engine/src/sf19_nnue.rs) | `SF19NNUE` | Loads Stockfish 19 networks. [`sf19_nnue/threats.rs`](../crates/janus-engine/src/sf19_nnue/threats.rs) supplies the SF19 classes to the shared [`FullThreats` builder](../crates/janus-engine/src/upstream_nnue/threat_tables.rs) and computes `PP_3Wide` rows. [`kernels.rs`](../crates/janus-engine/src/sf19_nnue/kernels.rs) runs fixed-point inference. [`evaluator.rs`](../crates/janus-engine/src/sf19_nnue/evaluator.rs) maintains search state per ply. |
| [`small_nnue.rs`](../crates/janus-engine/src/small_nnue.rs) | `SMALLNNUE` | Stockfish small `HalfKAv2_hm` network. [`cache.rs`](../crates/janus-engine/src/small_nnue/cache.rs) compares piece placements and applies all changed feature rows to local sums. It writes the updated lanes and material buckets back once per king perspective. The first two dense layers use the `janus-simd` byte kernels. |
| [`cnn.rs`](../crates/janus-engine/src/cnn.rs) | `CNN` | ChessRTK `LC0J` residual CNN, MCTS only. The public surface (`CnnModel`, its error and metadata types and the `MctsEvaluator` implementation) is here; the container grammar and its size limits are in [`cnn/parse.rs`](../crates/janus-engine/src/cnn/parse.rs), the layer parameters, inference workspace and per-layer arithmetic in [`cnn/layers.rs`](../crates/janus-engine/src/cnn/layers.rs), and the input encoding, trunk and head passes and output conversion in [`cnn/inference.rs`](../crates/janus-engine/src/cnn/inference.rs). |
| [`bt4.rs`](../crates/janus-engine/src/bt4.rs), [`bt4_encoding.rs`](../crates/janus-engine/src/bt4_encoding.rs), [`bt4_inference.rs`](../crates/janus-engine/src/bt4_inference.rs), [`bt4_gpu.rs`](../crates/janus-engine/src/bt4_gpu.rs) | `BT4` | Lazy loader for the CRTK `BT4J` v2 container, the 112-plane input and 1,858-entry policy encoding, scalar CPU inference, and the safe client of the OpenCL subprocess. MCTS only. `bt4_inference.rs` keeps the public `Bt4Network` surface, backend selection and GPU admission; the typed parameter set and its manifest-order loader are in [`bt4_inference/weights.rs`](../crates/janus-engine/src/bt4_inference/weights.rs), the dense, activation, normalization, smolgen and attention kernels in [`bt4_inference/kernels.rs`](../crates/janus-engine/src/bt4_inference/kernels.rs), and the activation workspace with the body, policy and value passes in [`bt4_inference/forward.rs`](../crates/janus-engine/src/bt4_inference/forward.rs). |
| [`history_window.rs`](../crates/janus-engine/src/history_window.rs) | MCTS position history | `HistoryWindow` is the sliding window of the newest eight real game positions that the `LC0J` CNN and BT4 encoders read along an MCTS descent: set from the UCI game history at the search root, reset at the root of each simulation, one position appended per descendant. One implementation, so the two evaluators cannot disagree on it. |
| [`loader_error.rs`](../crates/janus-engine/src/loader_error.rs) | Shared loader plumbing | `loader_error!` declares the categorized errors for BT4, CNN and the NNUE loaders. BT4 preserves its underlying I/O cause. The shared read and buffer limits bound whole-file loaders. BT4 streams under its own metadata cap. The fallible buffer helper reserves capacity before initialization. |
| [`loader_error/mutation.rs`](../crates/janus-engine/src/loader_error/mutation.rs) | Loader fuzzing | Test-only seeded corruption sweeps for complete model images and cut prefixes. Full images exercise truncation, trailing bytes, header words and payload flips. Prefix sweeps exercise every cut, framing limits and 10,000 seeded edits while checking where each parser rejects the input. |
| [`regular_file.rs`](../crates/janus-engine/src/regular_file.rs) | Opening a named file | `open_regular_file` refuses a path that is not a regular file (a FIFO, device or directory) before opening it, so a mistyped `Eval File` or a stray file in a `SyzygyPath` directory cannot block the coordinator; the model loaders, the Syzygy prober and the `Eval File` load in `janus-uci` open their files through it. |
| [`sha256.rs`](../crates/janus-engine/src/sha256.rs) | Network digests | A streaming SHA-256 (FIPS 180-4); `janus-uci` reports the digest of each Stockfish-format `Eval File` it loads and warns when the `nn-<digits>` name disagrees. |
| [`split_mix.rs`](../crates/janus-engine/src/split_mix.rs) | Seeded streams | `SplitMix64`, the one shared deterministic generator: the `upstream_nnue` parity probe's synthetic weights, the small trainer's from-scratch parameters and the loader fuzz tests' mutants. Its sequence is pinned to the reference values, so a seed names the same stream in every build. |

SF19 PSQT regression fixtures and bounded real-model move checks live in
[`sf19_nnue/evaluator/psqt_bounds.rs`](../crates/janus-engine/src/sf19_nnue/evaluator/psqt_bounds.rs).
They compile only for tests; the real-model case runs when its pinned network
is available.
Dense signed-bias, skip and scale boundaries are covered by
[`sf19_nnue/kernels/tests.rs`](../crates/janus-engine/src/sf19_nnue/kernels/tests.rs).
Dense sums stay in `i64` through activation and scaling; the final
output-scale division brings every admitted dense result into `i32` range.

Which evaluator plays is decided in `janus-uci` (`EvaluatorSelection` and the
`JanusEvaluator` enum), not in the engine crate. Alpha-beta scores are in the
evaluator's native unit and are never converted; see the crate documentation
for why that is safe.

### CURRENT/BIG modules

| Task | Implementation |
|---|---|
| Validate model identity and read bounded tensors | [`hash.rs`](../crates/janus-engine/src/upstream_nnue/hash.rs) derives the architecture hashes. [`reader.rs`](../crates/janus-engine/src/upstream_nnue/reader.rs) validates the version, architecture and UTF-8 description before reading weights. |
| Build and evaluate the network | [`network.rs`](../crates/janus-engine/src/upstream_nnue/network.rs) owns the transformer, sparse output and dense layers. [`accumulation.rs`](../crates/janus-engine/src/upstream_nnue/accumulation.rs) updates feature and material-bucket sums. |
| Follow moves through search | [`evaluator.rs`](../crates/janus-engine/src/upstream_nnue/evaluator.rs) implements the search hooks. [`search_state.rs`](../crates/janus-engine/src/upstream_nnue/search_state.rs) records physical parents for both feature families. Tests measure this work in [`search_counters.rs`](../crates/janus-engine/src/upstream_nnue/search_counters.rs). |
| Locate and update pieces | [`half_ka.rs`](../crates/janus-engine/src/upstream_nnue/half_ka.rs) handles `HalfKAv2_hm` indices, per-ply sums and the king-square refresh cache. |
| Find attacker and victim pairs | [`contacts.rs`](../crates/janus-engine/src/upstream_nnue/contacts.rs) enumerates contacts. [`threat_tables.rs`](../crates/janus-engine/src/upstream_nnue/threat_tables.rs) maps contacts to model rows. |
| Update threat scores | [`threat_delta.rs`](../crates/janus-engine/src/upstream_nnue/threat_delta.rs) reconstructs contact changes. [`threats.rs`](../crates/janus-engine/src/upstream_nnue/threats.rs) decides when to reuse an ancestor, update cached sums or rebuild them. |

All three Stockfish-format loaders use the same header and dense-layer
readers. SF19 retains its own scalar inference and signed 64-bit dense sums.

### The GPU path

BT4 inference may run on a GPU, but never inside the Rust process. `bt4_gpu.rs`
launches the `janus-bt4-opencl` helper from [`native/opencl`](../native/opencl/README.md)
and streams the already-validated weights over protocol 2. The helper
receives the fixed execution tensor layout from
[`bt4_inference/upload.rs`](../crates/janus-engine/src/bt4_inference/upload.rs).
[`bt4_inference/workers.rs`](../crates/janus-engine/src/bt4_inference/workers.rs)
runs one scoped CPU team across the body and both heads of each forward pass.
BT4 starts on CPU. With
`Auto`, a missing, crashed or mismatched helper falls back to the CPU path. The
decision record is [0001-opencl-backend.md](decisions/0001-opencl-backend.md).

## `janus-uci`: modules

| Module | Contents |
|---|---|
| [`main.rs`](../crates/janus-uci/src/main.rs) | Process entry, option bounds and the source anchors used by release export. |
| [`cli.rs`](../crates/janus-uci/src/cli.rs) | Process argument dispatch, version and help, and one-shot command execution. |
| [`input.rs`](../crates/janus-uci/src/input.rs) | Frames input lines, timestamps commands when read, and reserves byte credit before forwarding them. |
| [`pending.rs`](../crates/janus-uci/src/pending.rs) | Accounts for deferred command storage and keeps readiness and stop markers in order behind the commands they follow. |
| [`workers.rs`](../crates/janus-uci/src/workers.rs) | Fallible thread spawning and alpha-beta pool construction, with worker-local evaluation cache sizing. |
| [`cpu_tier.rs`](../crates/janus-uci/src/cpu_tier.rs) | x86-64 CPU and OS feature detection shared by the UCI build-tier advisory and the Windows installer probe. |
| [`windows_cpu_tier.rs`](../crates/janus-uci/src/windows_cpu_tier.rs) | Standalone baseline x86-64 probe compiled by the Windows installer before selecting a Cargo build profile. |
| [`coordinator.rs`](../crates/janus-uci/src/coordinator.rs) | The coordinator loop: command and job events, shared immediate/queued command admission, readiness barriers and queued ponder activation over the owned active job. |
| [`state.rs`](../crates/janus-uci/src/state.rs) | `CoordinatorEvent`, `EngineState` and the active-job types the coordinator owns. |
| [`commands.rs`](../crates/janus-uci/src/commands.rs) | Idle command handling (`position`, `setoption`, `ucinewgame`, `eval`, `d`, `bench`) and position replay. |
| [`options.rs`](../crates/janus-uci/src/options.rs) | The advertised option table (`uci_options!`) that writes the `uci` handshake, and `handle_set_option`: range checks, aliases, refusals and the engine changes a setting triggers. |
| [`backend.rs`](../crates/janus-uci/src/backend.rs) | Evaluator installation into the worker pools, BT4 backend selection and reporting, and the threading notes. |
| [`evaluator.rs`](../crates/janus-uci/src/evaluator.rs) | `JanusEvaluator`, the `Eval` request types and the model loader that recognises a file's family. |
| [`search.rs`](../crates/janus-uci/src/search.rs) | Starting and finishing search jobs for both search modes. |
| [`parallel.rs`](../crates/janus-uci/src/parallel.rs) | Manages parked Lazy-SMP helpers, collects results and relays progress. |
| [`limits.rs`](../crates/janus-uci/src/limits.rs) | `go` limit and clock resolution, ponder state and deadlines. |
| [`lock.rs`](../crates/janus-uci/src/lock.rs) | `lock_unpoisoned` recovers the guard of a shared CNN or BT4 network after a panic in an unwinding build. |
| [`memory.rs`](../crates/janus-uci/src/memory.rs) | Host memory and cgroup budget, `Hash` to table-entry translation and admission reporting. |
| [`perft.rs`](../crates/janus-uci/src/perft.rs) | Developer perft jobs and their result lines. |
| [`report.rs`](../crates/janus-uci/src/report.rs) | UCI identity, board display, and `info` and `bestmove` output for both search modes. |
| [`win_rate.rs`](../crates/janus-uci/src/win_rate.rs) | Per-evaluator fitted win-rate models that turn alpha-beta scores into calibrated `cp` and `wdl` output (`FIX-20261012-894`). |
| [`protocol.rs`](../crates/janus-uci/src/protocol.rs) | Bounded line reader and command parser. |
| [`protocol/fuzz_tests.rs`](../crates/janus-uci/src/protocol/fuzz_tests.rs) | Test-only (`#[cfg(test)]`): seeded property tests that generated `go`, `position` and `setoption` lines parse to their fields, mutants never panic, and the reader returns every line's verdict. |
| [`bench.rs`](../crates/janus-uci/src/bench.rs) | The `bench` workload and its fingerprint. |
| [`tests/`](../crates/janus-uci/src/tests/mod.rs) | Process-level tests of the above, one file per theme (session, bench, Chess960, coordinator, memory, options, search modes, ponder and perft, reports, combined limits, new game, win rate). |

## Outside the crates

| Path | Role |
|---|---|
| [`oracle/golden/v1/`](../oracle/golden/v1) | Golden perft tables and the bench signature; the engine's compatibility fixtures. |
| [`scripts/`](../scripts) | Release, packaging, smoke-test and network-fetch tooling. |

## Invariants worth knowing before you change anything

1. **One rules implementation.** Anything that decides whether a move is legal
   is in `janus-core`. A second copy in a script or the UCI layer is a bug.
2. **`Threads=1` is the reference.** Fixed-node, single-thread results are
   reproducible bit for bit on every SIMD backend; the bench signature pins it.
3. **Bounded input.** Every parser (UCI lines, FEN, network files, Syzygy
   tables, the helper protocol) validates lengths before allocating or reading.
4. **No panics on external data.** Production paths in the files that handle
   untrusted input deny `unwrap` and `expect` outside tests.
5. **Scores carry the evaluator's unit.** Margins in search are tuned against
   the unit of the evaluator they were measured with.
