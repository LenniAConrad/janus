# Changelog

All notable user-visible changes to Janus are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), adapted to dated
releases.

Run `janus --version` to see the release date and build information.
For example, the tag `v2026-09-09` corresponds to Cargo version `2026.9.9`.
The UCI handshake now reports `id name Janus` on all builds so that chess
GUIs can identify the engine across upgrades.

Each entry names its evidence: an experiment-ledger ID or a development commit.
Both live in the development repository from which the public snapshots are
exported. Elo figures are paired-opening match results against the Janus
baseline of the time, at the stated time control, quoted from the ledger with
their 95 % intervals. They are not ratings, and gains measured against
successive baselines do not add up.

## [2026-12-24]

### Added

- Build a single executable with your own compatible SMALLNNUE network
  using `make EMBED_NNUE=path/to/network.nnue` (`f4c1b542`). Set
  `Eval File` to `<embedded>` to restore it after trying another network.

### Changed

- Packages keep the user guides and logo. The old terminal recording,
  banner and social previews are available in the December 18 release
  (`aab9953c`).
- UpstreamNNUE and SF19NNUE share the code that builds their threat
  tables. Building one table avoids 768 temporary allocations. Both
  tables matched their previous contents byte for byte (`6dd3dc0c`).
- Sending a search to the worker thread now takes two fewer heap
  allocations. On the tested Linux build that saved 512 bytes of
  allocation requests per alpha-beta search and 488 per MCTS search
  (`5ec56c5e`).
- Janus does fewer checks on quiet piece moves and double pawn pushes.
  Making and undoing moves used 6.5–7.4% less CPU time in isolated
  tests and 1.8% less when replaying complete games (`b0fa7f74`).
- Classical evaluation reuses each lone queen's attack map to score
  pressure from bishops and rooks. In a repeat benchmark the threat
  calculation used 7.2% less CPU time, with identical scores across
  207,608 position visits. The full evaluation showed no clear speed
  change (`c915b72f`).
- Quiescence search now filters losing captures before sorting. Janus
  also recognizes some pawn recaptures without simulating the full
  trade. Preparing tactical moves used 36.8% less CPU time in an
  isolated benchmark with identical move order (`61a021af`).
- Classical evaluation now checks the pawn shelter around each king
  on up to three files at once. It used 2.7% less CPU time in a direct
  test and returned identical scores in 207,608 position visits (`ba46714f`).
- Alpha-beta search skips unnecessary capture lookups when ranking
  moves. Ranking used 9.6% less CPU time in an isolated test. Both
  builds assigned identical scores to 199,416 replies (`f974a0ae`).
- Classical evaluation now uses precomputed king distances and bishop
  paths. Evaluating 4,096 positions took 8.7% less CPU time, with the
  same scores and tuning coefficients (`beb137d4`).
- Alpha-beta search reuses capture information from move ordering and
  the original piece recorded when a move is played. Fixed-node searches
  returned the same moves and scores across six evaluation setups
  (`5ca6081c`).
- UpstreamNNUE and SF19NNUE now use one byte per square. SF19 reuses
  the same changed squares for both sides (`05ba4b0d`).
- Rust callers can read raw UpstreamNNUE scores with
  `UpstreamPrediction::internal_units()` and
  `UpstreamNnue::evaluate_internal_units()`. The previous names
  `centipawns()` and `evaluate_centipawns()` are deprecated aliases.
  The scores and UCI output are unchanged (`fc207c24`).
- Classical evaluation scores piece placement during the attack scan.
  Direct evaluations used 5.4% less CPU time on 4,096 test positions
  with identical scores (`3709e32f`).
- Janus handles castling separately from ordinary moves. Making and
  undoing moves used 13.2% less CPU time on 4,096 test positions
  (`93cd16e1`). The main search also reuses the position key when
  checking the transposition table (`7bcf88c9`).
- Janus checks both ends of a quiet move against one attack mask and
  encodes the table move once per list. Scoring used 3.9% less CPU
  time on 4,096 test positions with unchanged move order (`e484e6ce`).
- Janus generates knight and king moves from a precomputed list for
  the available squares. Bishops, rooks and queens skip the direction
  scan when only one target remains. Move order is unchanged (`0490647b`).
- CompactNNUE now evaluates both sides in one pass. Widths through 256
  need no heap allocation during inference (`0b4c813e`). A successful
  UCI load reports the file's SHA-256 (`0c66fdf7`).
- The default static evaluation cache uses 8 MiB per worker, down from
  16 MiB, and now scales by allocated bytes above 16 threads
  (`a3f7f7b8`, `2acaff0d`). At 24 threads the caches total 96 MiB.
  The separate `Hash` option still controls the transposition table.
- Search workers reuse move lists between turns and use half the space
  for continuation history (`736bded2`, `cc3ddf92`).
- SF19 evaluation reuses incremental state across cached positions
  (`bab2ba8b`).
- Janus starts the next game faster with multiple threads. When an idle
  pool owns the shared hash table, it usually invalidates the whole
  table by changing one counter (`32c80e2f`, `0963b506`).
- Large single-thread tables also skip most sweeps between games.
  Bucket counts, key checks and score precision stay unchanged
  (`ad62f6b3`).
- Quiescence skips exchange scoring and sorting for captures that already
  fail the fixed delta test in a null window (`485f6cd7`).

### Fixed

- Model loaders now preserve the operating system's error and distinguish
  files that changed size during loading from files over the size limit.
  The training initializer also handles large and negative grid radii
  without overflow or extra zero weights. Current training presets keep
  their seeded outputs (`8cd3dba0`).
- When a GUI requests one candidate with `go searchmoves` and a game
  clock, Janus gives it the usual search budget. The shorter time
  target still applies when the board has only one legal reply
  (`6f15f3c0`).
- Janus sends a completed move before processing queued commands
  such as a network change. It can also report the move as soon
  as the search worker hands back the result (`2c08eb98`).
- Janus checks for stalemate before pruning and preserves terminal
  scores at the search depth limit (`a1cef345`).
- The Rust search API validates a prepared tablebase ranking against
  the current root before using it (`736bded2`).
- A cached move for the wrong side can no longer influence move history
  (`cc3ddf92`).

## [2026-12-18]

### Added

- One installer per system in the repository root (`install-linux.sh`,
  `install-macos.sh`, `install-windows.cmd`) for a computer with nothing set up.
  Each gets the C build tools and the pinned Rust, builds and installs Janus and
  checks it answers UCI, printing the same numbered steps and a closing SUCCESS
  or FAILED block. They replace the former macOS-only setup script.
- Command-line UCI commands, as Stockfish reads its arguments: any words other
  than a mode form one command line, which runs to its own limit before the
  process exits (`janus go depth 12`, `janus go perft 5`). A `go` that only
  `stop` could end, or an unknown command, is refused with status 2 instead of
  hanging (`JAN-UCI-019`).
- `SF19NNUE` evaluator for Stockfish 19 networks of the supported architecture
  (`nn-1a298aa575a0.nnue`). It is also selected automatically from the file
  header. Its raw output matched the reference engine exactly on a
  5,500-position corpus, and its accumulator is updated incrementally
  (`INFRA-20260912-532`, `INFRA-20260912-542`, `PERF-20260913-546`,
  `PERF-20260913-549`).
- `SMALLNNUE` evaluator for Stockfish's small network
  `nn-37f18f62d772-small.nnue`, exact against the reference on the same
  corpus. It runs faster but is much weaker on its own, and it is not a
  default (`INFRA-20260913-561`, `STR-20260913-562`).
- `eval` command: prints the static evaluation of the current position through
  the selected evaluator as one `info string eval <score> raw <raw> evaluator
  <name>` line: `eval` is the score the search uses, `raw` the evaluator's own
  output, which for the NNUE loaders is comparable with the engine that
  produced the network (`INFRA-20260912-541`, `4422331`).
- `bench` command, which searches twelve fixed positions at 60,000 nodes each
  and prints a search signature and a separate timing line, and `d` command,
  which prints the board, side to move, castling rights, en-passant square,
  clocks and FEN (`INFRA-20260914-632`).
- `janus --version` reports the version and the compiled NNUE backend.
  The UCI handshake also reports the backend. Run `janus bench` for the
  fixed Classical benchmark or `janus --help` for usage. The benchmark
  finishes with `Nodes searched` and `Nodes/second` for benchmark harnesses
  (`20e2b81`, `55af5d6`).
- Development builds report `<last release>-dev+<revision>` in
  `janus --version`, for example `2026-09-09-dev+2100911b6c2c`. Release
  builds report their date (`2c6fbd3`, `0a48b84`, `196d95d`).
- `janus --version` names the fastest release tier the running CPU supports,
  so the portable `scalar` build tells you which archive to download. A
  binary built for a tier the CPU lacks still stops at start with an illegal
  instruction: the standard library's start-up code is compiled for the tier
  too, so the binary cannot check first (`0fa4a49`).
- `janus --version` names the commit the binary was built from on its second
  line, `Source commit: <id>`. The release workflow stamps the tagged commit
  into every published binary and its smoke test refuses an archive that does
  not name it; a build from source says `unrecorded` unless
  `JANUS_SOURCE_COMMIT` is set.
- `make` builds the release binary offline for OpenBench and other
  make-based clients (`make EXE=dist/janus-ob`). A nonempty `EVALFILE` fails
  before building, because networks are loaded at runtime with `Eval File`
  and never embedded (`0f41963`, `8b1142a`, `f1b8908`).
- `scripts/fetch_network.sh` downloads a network by name, refuses it unless its
  size and SHA-256 match the recorded values, and prints the absolute path to
  use as `Eval File`. It ships with the public tree (`cc1b871`, `f3a2114`).
- MCTS reports ranked `MultiPV` lines. The first line keeps its full principal
  variation, later lines name one move each, and the list stops before any
  unvisited move (`INFRA-20260914-640`).
- `scripts/build/install.sh` builds the fastest backend tier the CPU runs (AVX-512
  with VNNI, AVX-512, AVX2 or scalar; the portable build on ARM and Apple
  silicon), refuses a binary that does not report the tier it asked for, and
  installs it under `--prefix` with the licence, README and acknowledgements.
  It builds with the pinned toolchain and tier flags even when the caller's
  environment sets `RUSTUP_TOOLCHAIN` or `CARGO_ENCODED_RUSTFLAGS`, honours
  `DESTDIR` for packaging, records what it installed, and `--uninstall`
  removes exactly that (`f4204b9`, `09e9c7a`, `9d1be55`, `DIAG-20260917-741`,
  `4840983`, `ee5ed1a`, `6303c3d`, `495a62d`).

- The source carries the release tooling: `.github/workflows/release.yml`
  builds Linux (glibc 2.28), Windows and macOS binaries, packs them with
  `SHA256SUMS.txt` and smoke-tests each archive on every runner that can
  execute it, using `scripts/build/build_release_linux.sh`,
  `scripts/package_release.py` and `scripts/release_smoke.py`, which anyone
  can run locally. An archive that no runner can execute, such as an AVX-512
  tier on runners without AVX-512, is reported as unchecked, not as passed
  (`b145f34`, `28dd746`, `d3a724c`). Each published file carries a GitHub
  build-provenance attestation, so `gh attestation verify <archive> -R
  LenniAConrad/janus` shows the release workflow built it from the tagged
  source (`efd9158`).
- The source carries its tests: the public tree ships the crates' unit and
  integration tests with the perft and bench fixtures they read, so
  `cargo test --workspace --locked` runs in it (`2426555`).
- `.github/workflows/ci.yml` checks formatting, Clippy and Rustdoc, runs the
  tests and compares the bench signature on Linux (x86-64 and ARM), Windows
  and macOS (Apple silicon and Intel), and runs the clock check on Linux and
  macOS (`f8137c2`, `f7bec31`, `1c98b64`). It also runs every perft count in
  release, checks the tree with the oldest Rust that `Cargo.toml` promises,
  lists the tests that skipped for a missing fixture file, and requires each
  SIMD tier's fixed-node search to match the scalar build line for line,
  under Intel's emulator on runners that lack the tier (`514166e`, `ae7af97`,
  `6585682`, `ddbfbb6`).

- Community files: a code of conduct (Contributor Covenant 2.1), issue forms
  for bugs and feature requests, a pull-request checklist, `CITATION.cff`,
  `ACKNOWLEDGEMENTS.md` and, in `SECURITY.md`, the bound on every untrusted
  input with the tests that enforce it and the known gaps (`b9f288d`).
- The source carries the documentation written for readers of the engine:
  `docs/ARCHITECTURE.md`, `SEARCH.md`, `EVALUATION.md`, `SMP.md` and
  `COMMANDS.md`, linked from the README, and the Lichess bot guide
  `docs/LICHESS.md` with `scripts/uci_lichess_flow.py`, which replays
  lichess-bot's command flow against a build (`b0eceee`, `6eb8771`).
- CI checks the CPU floors under Intel's emulator: the portable build's
  `bench` must print its signature on a Nehalem and fault on the Penryn
  before it, and the `avx2` build likewise on Haswell and Ivy Bridge. The
  binary that `cargo install --path` builds is held to the portable floor
  (`ff1cd5f`, `8cecb61`).
- CI runs the UCI protocol checks of the development gate against the release
  build: the process smoke test, every deep line long enough to give a ponder
  move, every reported line playable to its end with one thread, with four
  and under MCTS, and a seeded fuzz session of well-formed and hostile
  commands whose every `bestmove` a second process judges. The scripts ship
  with the source, so a failure reproduces with the job's own command.
- CI runs ShellCheck 0.11.0, pinned by SHA-256, over every shipped shell
  script, the installer and the release build among them.
- CI runs Ruff 0.17.0, pinned by SHA-256, over every shipped Python script
  with the rules `ruff.toml` names: syntax errors, undefined names, unused
  imports and variables.
- The shipped scripts' unit tests ship with them, and CI runs them on Python
  3.10, the oldest the scripts support, and 3.14.
- UCI: `UCI_AnalyseMode` and the read-only `UCI_EngineAbout` are advertised,
  and `UCI_Opponent` and `UCI_RatingAdv` are accepted, so a GUI that sends
  them no longer gets an `unknown option` line. None of them changes the
  search (`8345796`).
- `janus -h` prints the usage text, as `--help` does.
- `scripts/setup_stockfish_openings.py` ships with the source. It fetches the
  opening book the strength-testing guide names, Stockfish's `8moves_v3.pgn`
  at a fixed commit of its `books` repository, and checks the archive, the
  PGN and the licence against pinned SHA-256 digests, so an outside match can
  play the same openings as the project's own.

### Changed

- Default builds keep MCTS and advertise Classical and the NNUE evaluators.
  Build with `cnn` for CRTK CNN, `bt4` for CPU BT4, or `gpu` for BT4 with
  OpenCL. CNN and BT4 select MCTS on activation. The protocol-2 OpenCL
  worker receives validated tensors from Janus at startup. Source installers
  accept optional features. See [build options](docs/BUILDING.md)
  (`INFRA-20261121-1643`).
- The default UCI handshake drops `Clock Moves To Go`, `Falling Eval Percent`
  and `Root Fail High Reduction`. Their defaults still govern standard builds.
  The user guide lists the accepted compatibility aliases
  (`INFRA-20261120-1636`).
- UCI: with `Classical` and `UpstreamNNUE`, alpha-beta `score cp` is a
  calibrated centipawn: 100 means the side to move wins half its games at game
  ply 64 in Janus's own 10+0.10 games, the convention of Stockfish 16. It
  used to be the evaluator's internal unit, so an `UpstreamNNUE` evaluation
  printed about three times too large (one printed pawn is 131 internal units
  for `Classical` and 326 for `UpstreamNNUE`). `wdl` comes from a model of the
  game result given the score and the game ply, fitted on the same games; on
  held-out games it predicts results far better than the fixed curve it
  replaces. Search, `eval`, `bench` and play are unchanged; other evaluators
  and MCTS print what they printed before (`FIX-20261012-894`).
- UCI: `go searchmoves` leaves out entries that are not legal in the
  position and names them on one `info string`, then searches the legal
  ones, as Stockfish does; it used to refuse the whole `go` with
  `bestmove 0000`. A list with no legal entry is still refused rather than
  searched without a restriction.
- UCI: alpha-beta `score cp` values stay in the range GUIs expect. A
  tablebase verdict `d` plies from the root is written as `cp 20000 - d`
  (negated for a loss) instead of its internal value of about 800,000, and
  any other non-mate score is clamped to ±18999, so the printed order of two
  lines is always the search's own. Current searches never end an iteration
  on a tablebase score, so today's output is unchanged: 2,543 score lines
  from positions near the 3-4-5 tables peaked at 2333.
- UCI: `MultiPV` accepts up to 256 lines instead of 8, more than any position
  has legal moves, so an analysis GUI asking for every line is no longer
  refused; the search reports one line per legal root move.
- Search: hindsight depth adjustment. A node reached through a late-move
  reduction gains or loses one ply, depending on the parent's reduction and
  the two static evaluations. Measured as a candidate against the `main` of
  2026-09-20: +17.4 Elo [+5.6, +29.6] at 10+0.10 over 400 pairs, and +17.0 Elo
  [+3.5, +30.5] at 1+0 (`STR-20260921-882`).
- Search: the transposition table is keyed by a halfmove-clock bucket instead
  of the exact clocks and the fullmove number. No score is reused at a
  halfmove clock of 88 or more, and mate and tablebase scores beyond the
  reader's fifty-move budget are withheld. +28.7 Elo [+13.0, +44.5] at
  10+0.10, an SPRT stopped at 200 pairs, so the estimate is optimistic; −0.4
  Elo [−13.5, +13.0] at 1+0 (`STR-20260922-885`).
- Search: each transposition entry keeps a was-PV bit. A node that is or was
  on the principal variation is reduced as a PV node and skips reverse
  futility pruning. +14.8 Elo [+1.3, +28.3] at 1+0, but +1.3 Elo [−9.6, +12.6]
  at 10+0.10, so it is a bullet-control gain only (`STR-20260922-883`).
- Time management: `Move Overhead` is still deducted in full from the hard
  deadline, but takes at most a quarter of the soft target. +85.04 Elo
  [+56.07, +117.16] over 200 games at 1+0 with no time forfeits; no
  measurable change at 10+0.10 (`STR-20260918-802`, `PERF-20260918-803`).
- Time management: `go movetime` pays `Move Overhead` in full, as a clock's
  hard bound does, but keeps at least a quarter of the `movetime`; the search
  used to run for the whole `movetime` (`e30792e`, `546e47c`). At very short
  `movetime`s on a loaded machine an answer can still arrive a few
  milliseconds late.
- Time management: a search's clock starts when the `go` line is read, not
  when its thread starts, so queuing the search and starting its threads
  count against its time (`7f60c2e`).
- Time management: alpha-beta ponder searches use the `Clock Moves To Go`
  horizon after `ponderhit`, as ordinary searches already did. An explicit
  `movestogo` still takes precedence, and MCTS keeps its 30-move fallback
  (`3c04cf9`, `DIAG-20260918-819`).
- UCI: a refused search or evaluator setting no longer falls back silently.
  While a value for `Search`, `Eval` or `Eval File` stands refused, `go`
  prints the reason and answers `bestmove 0000` without searching. `bench`
  refuses as well, and so does `eval` for an unresolved evaluator or model
  request. Each refusal is tracked separately until its own option is
  corrected. Under an explicit `Eval=Classical`, a failed `Eval File` no
  longer blocks play, whichever order the two options arrive in. An invalid
  `Threads`, `Hash` or `MultiPV` value is not a refusal: the previous value
  stays in force, the diagnostic names it, and play continues
  (`FIX-20260913-586`, `FIX-20260913-593`, `FIX-20260914-624`, `daf6fd6`,
  `5324ed3`, `cb8dbbd`).
- UCI: `Eval` defaults to the new `Auto`, which plays the loaded
  `Eval File`'s family, or `Classical` while no file is loaded, so setting
  `Eval File` alone is enough to play a network. An explicit `Eval=Classical`
  still keeps the built-in evaluator after a file loads (`fa45380`).
  **Upgrading:** a GUI that saved the options of an earlier Janus may store
  `Eval=Classical`, the old default, and send it at start-up, which keeps the
  built-in evaluator even with a network loaded. Re-detect the engine's
  options in the GUI, or set `Eval` to `Auto`.
- `UpstreamNNUE` is faster with identical output. Threat accumulators seed
  from the nearest usable ancestor, fixed per-evaluation work is gone, slider
  contacts take one bit scan per ray, and contact lists are built already
  sorted (`PERF-20260912-524`, `PERF-20260912-525`, `PERF-20260912-526`,
  `PERF-20260914-627`, `PERF-20260914-628`).
- Build: both AVX-512 tiers compile for `x86-64-v4` (1.6 % and 1.7 % faster
  on `bench`). The AVX-512 tier without VNNI is now built and checked for
  identical search output, like the other tiers (`PERF-20260917-750`,
  `PERF-20260917-751`, `TEST-20260918-788`).
- Documentation states that `MultiPV` lines are listed in search order, not
  sorted by score, and that `score cp` is the evaluator's internal unit rather
  than a strict centipawn (`DOC-20260918-796`, `DOC-20260918-798`).
- UCI: a large `Hash` is ready sooner. With one thread the table is a zeroed
  allocation that the operating system supplies on first use, and one write
  per page on every core makes it resident before `readyok`; with several
  threads the shared table's pages are faulted in the same way before its
  buckets are written. A `ucinewgame` right after the `Hash` that built the
  table no longer sweeps it again. `Hash 16384` then `isready`: 4.9 s to
  0.73 s at `Threads 1` and 6.5 s to 2.4 s at `Threads 4`; the `ucinewgame`
  that follows, 0.82 s to 0.001 s (medians of three on a loaded host).
  Searches and `bench` signatures are unchanged.

### Fixed

- Chess960: a castling field mixing `KQkq` letters with rook-file letters,
  as X-FEN writes it when a castling rook stands inside a second rook (for
  example `Gkq`), was refused, and with it every later search of the game.
  Each `KQkq` letter now names the outermost rook on its side (`JAN-UCI-030`).
- UCI: a `go` clock above `i64::MAX`, or a negative one below `i64::MIN`, made
  the whole `go` invalid, so it was answered with `bestmove 0000` instead of a
  search. A nonnegative clock up to `u64::MAX` is now kept as given, as `nodes`
  and `movetime` keep theirs, and any negative integer, whatever its size,
  reads as a spent clock; a value beyond `u64::MAX` is still refused
  (`f25833c7`).
- UCI: a line refused for not being UTF-8, or for exceeding the 128 KiB limit,
  dropped the command it began with. When that command is `uci`, `isready`,
  `ucinewgame`, `stop`, `ponderhit` or `quit`, which no later bytes can change,
  it now runs after the refusal, so an `isready` is answered and a `stop` or
  `quit` is obeyed (`701bd654`). A word the limit cut short no longer names a
  command: an over-long line whose kept prefix ended in the `go` of `gopher`
  or the `quit` of `quite` could have started a search or ended the session
  (`414f94dd`).
- UCI: a refused `go` that arrived while a job was still running got no
  `bestmove 0000` of its own, which left a GUI one answer short when the
  running job's answer was already owed to an earlier `go`, as after `stop`. It
  is now answered in command order, after that job's `bestmove`, and, like an
  accepted `go`, it shields an older queued ponder search from a `ponderhit`
  (`d984e833`, `9b60b559`).
- UCI: a `setoption` line refused for not being UTF-8 or for its length was
  reported and dropped, so after a Windows GUI sent an `Eval File` path in its
  ANSI code page, every later `go` was searched with `Classical` without a
  word. A refused line for `Search`, `Eval` or `Eval File` now refuses to
  search, as an invalid value or a failed load does, until a supported
  `Search`, a valid `Eval`, or an `Eval File` that loads or is cleared is set
  again. A refused line for any other option still changes nothing
  (`9442aa45`).
- UCI: after an unrecognised `Search` value such as `AlphaBet`, setting
  `Search` to `AlphaBeta` with `BT4` or `JRBT` active, which run under MCTS
  only, kept the earlier refusal, so every `go` answered `bestmove 0000` though
  Janus had named the restriction and kept MCTS. `AlphaBeta` now clears the
  refusal, as it does for an evaluator that supports it (`c4e8d7e0`).
- UCI: `go wtime 60000 movestogo 0` planned 48 s of the clock for a single
  move, because a zero count was read as one move to go. `movestogo 0` is now
  read as no `movestogo`, as Stockfish reads it: the clock is planned over
  `Clock Moves To Go` in alpha-beta and over thirty moves in MCTS, in ordinary
  and ponder searches alike (`cf7f5271`).
- Pondering: a `go ponder` clock too large for the engine's nanosecond timers,
  such as `wtime 100000000000000 movestogo 1`, failed to activate on
  `ponderhit`: Janus reported `ponderhit clock activation failed`, stopped the
  search and answered at once. A budget beyond that range now saturates at
  about 584 years, and the search runs as it does under any very long clock
  (`93c15a6b`).
- MCTS: under a large `Move Overhead` the clocked deadline could reach past
  the clock less the overhead: `go wtime 1000 movestogo 1` with a 500 ms
  overhead kept 600 ms, so the move, with the latency the overhead stands for,
  arrived 100 ms after the flag. The deadline is now also held to the hard
  time bound less the whole overhead, as alpha-beta's already was. Alpha-beta
  limits and fixed-depth and fixed-node searches are unchanged (`6122da40`).
- MCTS: with `go searchmoves`, a root not in check still examined every legal
  capture and promotion in its first quiescence step, so a forbidden capture
  could raise the root value from the first simulation and the reported score:
  with a free queen capture forbidden and only a quiet king move permitted,
  one simulation reported +0.91 instead of 0. The root now examines only the
  permitted moves; searches without `searchmoves` are unchanged (`e2b2c714`).
- Search: a tablebase-range score at a very deep node could overflow the
  integer that sizes the correction-history update, which wrapped to a
  wrong-sign maximum bonus in release builds and panicked in checked builds.
  The product is now formed in a wider integer and clamped as before; search
  output at ordinary depths and the `bench` signatures are unchanged
  (`16d25551`).
- Search: in Chess960 a castle, which Janus stores as the king taking its own
  rook, was counted as a capture of that rook, so every searched castle
  rewarded or penalised the capture-history cell a real king-takes-rook capture
  on that square reads. Castles are no longer captures to the exchange and
  history helpers; orthodox search, where a castle lands on an empty square, is
  unchanged (`2f7b7b0c`).
- Syzygy: a file with the wrong magic number in an earlier `SyzygyPath`
  directory hid a valid file of the same name in a later one, so the table was
  dropped: noise named `KQvK.rtbw` removed KQvK, and noise named `KRvK.rtbz`
  removed its DTZ. The magic is now checked in each directory and the first
  file that passes is used (`7aebac8d`).
- Installers: `scripts/build/install.sh` now unsets an exported `CARGO_BUILD_TARGET`
  for the build, which made Cargo write to `<target-dir>/<triple>/release`
  where the tier check and the copy looked for the binary in
  `<target-dir>/release` (`bf42c895`). `install-windows.ps1` resolves a
  relative `CARGO_TARGET_DIR` once, against the checkout where Cargo runs, so
  a finished build is no longer reported missing (`b6d4d20a`). The rerun and
  uninstall commands that `install-linux.sh` and `install-macos.sh` print now
  carry a `JANUS_INSTALL_PREFIX` as a quoted `--prefix`, so typed in a
  terminal without the variable they no longer target `~/.local`
  (`389a70d9`). `install-macos.sh` stops at once, with `xcrun`'s own line and
  the `sudo xcodebuild -license accept` hint, when the Xcode licence has not
  been accepted, instead of asking for the Command Line Tools and waiting out
  its timeout (`0021a275`).
- UCI: the first search of a process, and the first after `ucinewgame`,
  allocated and filled every search thread's evaluation cache, about 13 MiB
  per thread, inside its own clock: from a fresh process `go wtime 300 btime
  300` reached depth 2. Janus now allocates the cache before it answers
  `isready` and after `ucinewgame`, and the same search reaches depth 5.
  Search results are unchanged (`JAN-UCI-017`).
- UCI: with `Threads` above 1, a reported line could stop a few moves short
  when a helper had reused the hash-table slot of a position on it, so a
  depth-10 line could show four moves. Exact principal-variation results are
  now also kept in a small section of the shared table that nothing else
  enters, and the line falls back to it. The search, its
  node counts and the one-thread output are unchanged (`JAN-UCI-035`).
- UCI: `go mate N` searched only to depth 2N-1, where pruning still cut the
  quiet key moves, so on the frozen mate corpus it found 6 of 40 mates in
  two and 4 of 30 in three. It now deepens until it proves a mate in at most
  N moves, or until a depth, node, time or `stop` limit ends it: 38 of 40 and
  27 of 30 within 3,000,000 nodes. Without another limit, a position with no
  such mate is searched until `stop`, as in Stockfish.
- `janus --version` or `--help` into a closed pipe or a full disk, and any
  mode whose standard error was closed too, aborted with SIGABRT and a core
  dump (exit status 134). A failed write to standard output or standard
  error now ends the process with exit status 2.
- UCI: with `Threads` above 1, every `info` line before the last counted
  only the main worker's nodes, so a GUI showed roughly one thread's speed.
  Helpers now publish the nodes they have visited while they search, and
  every line counts them; reported nodes never decrease and the last line
  still carries the exact total.
- UCI: a `go` that gave only the opponent's clock, such as `go wtime 1000`
  with Black to move, searched to the depth limit and answered only on
  `stop`. The missing clock of the side to move now reads as spent, as a
  negative clock already did, so the engine answers after its shortest
  search.
- UCI: a `setoption` value is taken as written after `value`, so a path with
  two spaces or a tab in it reaches the engine unchanged instead of with every
  run of whitespace collapsed to one space; the whitespace around the value
  is still trimmed.
- UCI: unknown tokens before a command are skipped, as the protocol asks, so
  `joho debug on` is `debug on`; a line with no command name is still
  reported as unknown. `register` is accepted silently instead of drawing an
  `unknown command` line.
- UCI: a reported principal variation stops before its first move that is
  not legal where it is played. Replaying the line applied pseudo-legal
  moves without a legality test, so a line that left its own king in check
  would have reached the GUI.
- UCI: MCTS `info` lines put the `wdl` triplet directly after the score, as
  alpha-beta lines do, instead of after `time`.
- UCI: a mate in one at the root, answered before any search, reported
  `nodes 0 nps 0`, which a GUI shows as a search that never ran. It now counts
  the root it answered from, `nodes 1`. One `bench` corpus position is such a
  root, so all three pinned `bench` rows gained exactly one node; no move or
  score changed.
- UCI: the reported principal variation ended wherever a transposition-table
  cutoff had ended the search line, so a GUI often showed one or two moves:
  with `Threads 4`, `go depth 18` from the start position reported
  `pv e2e4 e7e5`. The line is now continued through the table while each
  stored move is legal, up to the iteration depth and stopping at a draw by
  the fifty-move rule, insufficient material or repetition, the game before
  the root included. Moves, scores and node counts are unchanged (`604abf3`,
  `025fc94`).
- UCI: a search stopped before its first iteration completed (by `stop`,
  `quit`, the end of input or a node budget too small for one) printed
  `info depth 0 ... score cp 0 ... pv <move>`, a score nothing computed. It
  now says in an `info string` that the move is unsearched; a position without
  legal moves still reports mate or stalemate (`4fb27c3`).
- UCI: a `go depth` or node-budget search could print its last `info depth`
  line twice, differing only in `time` (`3e94e3a`).
- UCI: a `Hash` near or above the machine's memory was admitted by Linux, which
  accepts any single allocation up to physical memory plus swap, and the table
  was then written page by page: `readyok` came long after GUI timeouts, and
  with several threads the table could exceed physical memory. On Linux the
  first attempt is now halved until three quarters of the available memory
  hold it, counting a container's remaining cgroup v2 limit, and an
  `info string` names the memory that limited it (`10e9417`). File cache the
  kernel lists as inactive, and so reclaims first, no longer counts against
  that limit, so a container whose memory is mostly idle Syzygy cache is not
  refused a table it has room for (`1798d61`). A limit on an enclosing
  cgroup counts too, as far up as the engine can see (inside a container,
  its cgroup namespace): a systemd `MemoryMax=` on the engine's service or
  slice, and cgroup v1, the default on RHEL 8 (`2c031cb`).
- Linux binaries need glibc 2.28 or newer. The 2026-09-09 binaries needed
  glibc 2.39 and did not start on Ubuntu 22.04, Debian 12 or RHEL 9
  (`d3a724c`).
- UCI: `Eval File` set to an empty value or to `<empty>`, the advertised
  default that GUIs send back at start-up, was opened as a file of that name
  and reported as a failed load. It now unloads the network and activates
  `Classical`; an explicitly selected neural `Eval` stays requested, and
  refuses, until a compatible file is loaded (`ba50c7c`, `7277de0`).
- UCI: an alpha-beta search that ended without a move, such as `go nodes 0`,
  answered `bestmove 0000`. It now answers the first legal move, and `0000`
  means the position has none (`b86dfc0`).
- UCI: `go depth` above 255 was rejected as an invalid command, with no
  `bestmove`, and a depth from 65 to 255 was cut to 64 without a word. Any
  depth is now accepted and clamped to 64 with an `info string`; under
  alpha-beta, `go depth 0`, which searches depth 1, now says so too
  (`b594371`).
- UCI: the last `info` report of a search could be printed twice before
  `bestmove`; an identical report is now sent once (`b594371`).
- Search: a root position already drawn by threefold repetition or the
  fifty-move rule was adjudicated instead of searched, so `go` answered its
  first legal move with no principal variation. Such draws must be claimed,
  and a bot that keeps playing needs a real move: the root is now searched
  like any other, in alpha-beta and in MCTS, while every position below it
  keeps the full draw rules (`b716e13`).
- UCI: a `go` whose clock had already expired returned the first legal move
  without searching. Depth 1 now always completes; `stop` and node limits are
  still honoured exactly (`FIX-20260912-530`).
- UCI: after a rejected `position` command, `go` searched the previous board.
  `go`, `go perft` and `eval` now refuse until a valid `position` arrives. A
  malformed `go` is answered with `bestmove 0000` instead of leaving the GUI
  waiting (`FIX-20260914-630`, `059942e`, `122bc0d`, `d3e04f3`).
- UCI: a negative clock value, which a GUI sends for a side that has just
  flagged, made the whole `go` invalid, so no `bestmove` came at all. It is
  now read as a spent clock (`FIX-20260914-647`, `37be913`).
- Pondering: `bestmove` now carries `ponder <move>`, checked for legality, so
  a GUI can start pondering at all. A completed unbounded ponder search keeps
  its result until `stop` (`FIX-20260914-649`, `c721016`).
- Chess960: with `UCI_Chess960` on, `position` is parsed in the Chess960
  dialect, so the engine's own king-to-rook castles are accepted when a GUI
  sends them back after `startpos`. A castle alias with a promotion suffix
  rejects the whole command, and castling-field refusals name the accepted
  Shredder-FEN form (`FIX-20260915-671`, `3b0578e`, `5846f0b`).
- `Threads>1`: helper threads kept searching after the main search had
  returned and delayed `bestmove`; they now stop with it. For evaluators
  without cross-search score reuse, a shared table is cleared once per search
  instead of once per worker. `ucinewgame`, `Clear Hash` and Syzygy changes
  now also reset each helper's private learned state (`FIX-20260914-659`,
  `FIX-20260914-660`, `6e09efd`).
- Syzygy: the block cache could serve one compressed stream's bytes for
  another's and return a wrong WDL or DTZ verdict in play. It is now keyed by
  absolute file offset (`FIX-20260916-701`).
- Syzygy: `SyzygyPath` counted files it could not read; only files with a
  valid header are counted now. Changing the tablebase configuration clears
  cached search scores, and DTZ lookups stay inside their own outcome map
  (`FIX-20260914-653`, `f70ca9b`, `3f24370`).
- Memory: changing `Hash` or `Threads` allocated the new transposition table
  while the old one was still alive, a 748 MB transient at `Hash 1024`. The
  old pool is now released first (`FIX-20260917-724`).
- MCTS: a checkmated root was reported as `cp -4353`. It is now `mate 0`, as
  in alpha-beta (`FIX-20260914-638`).
- Search: repetition draws are no longer inferred across a search-only null
  move. Mate distances saturate at integer extremes instead of wrapping.
  Evaluators that do not declare a compatible cache identity no longer reuse
  static evaluations or scores across searches; `Classical` and the NNUE
  evaluators declare one (`fdb9c2a`, `DIAG-20260911-500`, `8f0138b`,
  `215cfbb`, `FIX-20260910-486`).
- UCI: an input line that was not UTF-8, such as a path a Windows GUI sends
  in its ANSI code page, or that exceeded the line limit, ended the engine
  with exit status 2. It is now refused with `info string invalid command`,
  like a line that does not parse, and the session continues. The limit
  rises from 16 KiB to 128 KiB, room for any legal game as
  `position startpos moves ...` (`0c57243`).
- `scripts/build/install.sh --uninstall` removes only the files and directories an
  install writes, and nothing through a directory that resolves outside the
  prefix (`9e6bb55`).
- Loading a Stockfish small network checks the file's size before reading
  it, as every other loader does, so an oversized file is refused unread
  (`863d20c`).

### Removed

- `RELEASE_NOTES.md`, which the 2026-09-09 tree carried
  ([2026-09-09 release][2026-09-09]): each release's notes are on its GitHub
  release page, and this changelog records the changes.
- Never-enabled and rejected research code paths, among them the quiescence
  horizon mate scan, which never ran, the fractional late-move-reduction
  variant, and the clock-free and fullmove-free transposition-key variants.
  Both `bench` signatures are unchanged (`102a70e`, `c01658f`, `6527e09`,
  `e04ed1a`, `DIAG-20260918-831`).
- The `JRBT` evaluator (`Eval=JRBT`, the relation-biased transformer research
  format). It ran under MCTS only and never played a measured game. A `JRBT`
  file given as `Eval File` is now refused as an unsupported model header. The
  code is kept on the development tag `archive/jrbt-20261111`.

## [2026-09-09]

Source release with prebuilt x86-64 Linux and Windows UCI binaries. The
Windows binary was built with MinGW and checked as a PE32+ executable, but not
run on Windows. The release notes make no new Elo or measured-speed claim
([2026-09-09 release][2026-09-09]).

### Added

- `Clock Moves To Go` option (default 30, range 1–200): the planning horizon
  the remaining clock is divided by when `go` carries no `movestogo`. An
  explicit `movestogo` still takes precedence (`c9feb22`).
- `Falling Eval Percent` option (default 0, which is off; range 0–50): extra
  soft time when the completed score falls between iterations (`dc57099`).
- `Root Fail High Reduction` option (default 1, range 0–8): plies by which the
  root re-search is reduced after a fail high (`fb1b244`,
  `STR-20260821-456`).
- Source and build guide for the optional BT4 OpenCL helper
  `janus-bt4-opencl`, a separately built C++17 subprocess that speaks a
  versioned pipe protocol. The safe Rust CPU path remains the reference and
  the fallback. Only Intel Iris Xe has end-to-end hardware evidence; NVIDIA
  and AMD are unverified ([2026-09-09 release][2026-09-09]).

### Changed

- Search: after a fail high at the root, the aspiration re-search is one ply
  shallower per consecutive fail high; fail lows are never reduced. +24.37 Elo
  [+13.16, +35.57] at 5+0.05 over 1,600 games in a slot-swapped design
  (`dc465f6`, `STR-20260821-456`).
- Search: when the clock or node budget stops an iteration, a root move that
  has already completed a full-window search and beaten the previous best is
  played instead of being discarded (`3119274`).
- Search: learned correction history over pawn and non-pawn structure is on
  by default and persists across the moves of a game (`STR-20260807-348`,
  `STR-20260808-355`).
- Search: the null-move reduction is `3 + depth / 4` plies instead of
  `2 + depth / 6` (`STR-20260808-357`).
- Search: at depth 8 or less, a quiet move whose destination exchange is worse
  than `−10 · depth²` centipawns is pruned (`STR-20260810-362`).
- Search: quiet-move ordering no longer adds the evaluator's quiet-move prior;
  it uses the history tables alone (`STR-20260811-379`).
- Search and `Classical`: static pruning margins are scaled to 75 %, piece
  placement uses a fitted per-square table, and the evaluation cache persists
  across moves (`bec14e9`).
- Faster with identical output: incrementally maintained piece-placement and
  pawn hashes, a compile-time Zobrist table, a precomputed king-shelter mask,
  and hardware population counts (`bec14e9`, `1e6ab17`, `bf0b538`).
- Build: x86-64 builds enable `popcnt` through the checked-in
  `.cargo/config.toml`, so released binaries need an SSE4.2-era CPU (Intel
  Nehalem, AMD Barcelona or newer), not AVX2. A `RUSTFLAGS` environment value
  replaces this setting and must repeat `-C target-feature=+popcnt`
  (`1e6ab17`).

## [2026-08-06]

First public release ([2026-08-06 release][2026-08-06]).

### Added

- A deterministic, dependency-free UCI chess engine in Rust 1.97.1, edition
  2021, using only the standard library. At `Threads=1`, identical inputs and
  identical depth or node limits reproduce the same nodes, scores and
  principal variations ([2026-08-06 release][2026-08-06]).
- Shared rules in `janus-core`: FEN and Chess960 positions, legal move
  generation translated from ChessRTK's move generator, make/unmake, and
  `go perft N [detail|divide|stockfish]` ([2026-08-06 release][2026-08-06],
  `PERF-20260722-121`, `UCI-20260722-105`).
- Alpha-beta search: iterative deepening with aspiration windows, a
  transposition table, null-move pruning with verification, reverse futility,
  futility and late-move pruning, history-driven late-move reductions,
  internal iterative reduction, singular extensions, ProbCut, and quiescence
  with static exchange evaluation ([2026-08-06 release][2026-08-06]).
- `Threads` 1–1024: Lazy SMP helpers sharing one transposition table, with
  `Threads=1` as the deterministic reference ([2026-08-06 release][2026-08-06]).
- Evaluators selected with `Eval`: `Classical` (the default, needing no
  files), `CompactNNUE`, `UpstreamNNUE` (Stockfish network containers), `CNN`
  (the ChessRTK `LC0J` path), `BT4` (the validated `BT4J` v2 family, MCTS
  only) and `JRBT`. Neural models load from `Eval File`; no weights are
  distributed ([2026-08-06 release][2026-08-06], `a41b20c`).
- Compile-time AVX2 and AVX-512 backends for `UpstreamNNUE`, with a scalar
  backend as the reference. `unsafe` is confined to these SIMD leaf files
  (`PERF-20260723-159`, `PERF-20260724-169`).
- `Search=MCTS` (PUCT) with `MCTS Tree Nodes`, and the `BT4 Backend` and
  `BT4 Device` options ([2026-08-06 release][2026-08-06]).
- Syzygy WDL and DTZ probing at the root and in the tree, with `SyzygyPath`,
  `SyzygyProbeDepth`, `SyzygyProbeLimit` and `Syzygy50MoveRule`
  (`TB-20260724-180`).
- UCI options `Hash` (default 32 MiB), `Clear Hash`, `MultiPV` 1–8
  (alpha-beta), `UCI_Chess960`, `UCI_ShowWDL`, `Move Overhead` (default
  10 ms), and `Ponder` with `ponderhit` clock activation
  ([2026-08-06 release][2026-08-06], `UCI-20260720-08`).
- Clock allocation: one 30-move planning-horizon share of the remaining time
  plus three quarters of the increment, keeping a reserve when the clock
  permits (`TIME-20260724-178`).
- Build instructions for Linux and for Windows cross-compilation
  (`x86_64-pc-windows-gnu`), under the GPL-3.0-only licence
  ([2026-08-06 release][2026-08-06]).

[2026-12-24]: https://github.com/LenniAConrad/janus/releases/tag/v2026-12-24
[2026-12-18]: https://github.com/LenniAConrad/janus/releases/tag/v2026-12-18
[2026-09-09]: https://github.com/LenniAConrad/janus/releases/tag/v2026-09-09
[2026-08-06]: https://github.com/LenniAConrad/janus/releases/tag/v2026-08-06

<!-- sources:
Ledger IDs resolve to entry headings in the development repository's ledger
and its archive. Commit hashes resolve in the development history. Citations
to the 2026-08-06 and 2026-09-09 public snapshots link to their release pages.
bec14e9 and 3119274 are cited by commit because their ledger IDs appear only
in the archive's 2026-08-12 to 2026-08-21 bridge table. Elo figures are quoted
only from STR-20260821-456, STR-20260921-882, STR-20260922-883,
STR-20260922-885 and PERF-20260918-803.
-->
