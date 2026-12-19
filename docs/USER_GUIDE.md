# Janus user guide

[Install and run](../README.md) · [UCI quickstart](UCI_QUICKSTART.md)

Janus is a UCI chess engine written in Rust. It plays
inside any UCI graphical interface or match runner, such as
[Cute Chess](https://github.com/cutechess/cutechess),
[En Croissant](https://encroissant.org),
[Nibbler](https://github.com/rooklift/nibbler) or Arena. It has no graphical
interface of its own.

Run `janus --version` to see the release date. The UCI handshake always
identifies the engine as `id name Janus`.

- An iterative-deepening **alpha-beta** search with a shared transposition
  table and Lazy SMP threads, and a PUCT **Monte Carlo tree search** for
  policy/value networks.
- A built-in hand-crafted evaluator (`Classical`, used without a network), and
  loaders for Stockfish's `SFNNv13 CURRENT/BIG` NNUE networks (`UpstreamNNUE`), Stockfish
  19 networks (`SF19NNUE`) and several research network families.
- Chess960, Syzygy tablebases, pondering, MultiPV and win/draw/loss output.
- Four Rust crates with no third-party Rust dependencies. Only two audited
  SIMD files use `unsafe`.

To build from a downloaded copy of the source on a computer with nothing set up,
run `bash install-linux.sh`, `bash install-macos.sh` or `install-windows.cmd`. Each
gets the C build tools and the pinned Rust first. See [install scripts](BUILDING.md#install-scripts-for-a-bare-machine).

## Learn

Read the companion book, [Build a Chess Engine](https://lenniaconrad.github.io/build-a-chess-engine/),
online.

## History

Janus began in July 2026 as a Rust extraction of the Java engine in ChessRTK,
the author's chess toolkit, and its move generator is a direct translation of
ChessRTK's (linked from [ACKNOWLEDGEMENTS.md](../ACKNOWLEDGEMENTS.md)). It has
since grown into a research engine: a search, several evaluators and
network loaders, and a test discipline that judges every change by paired-opening
matches rather than by impression. [CHANGELOG.md](../CHANGELOG.md) lists what each
release changed and the evidence behind it, and the acknowledgements list the
sources Janus learned from.

## Measured playing strength

### Classical without a network

On 19 December 2026, the Linux x86-64 scalar build of
[`7dd598c7`](https://github.com/LenniAConrad/janus/commit/7dd598c7fc08a9d85aadae6d009d13b4cdc73fb8)
played 500 games with `Search=AlphaBeta` and `Eval=Classical`. Each engine
had 3 seconds plus 0.03 seconds per move, one thread, 64 MiB of hash
and pondering off. Stockfish played at skill level 20.

| Opponent | Janus W/D/L | Score | Relative Elo (95% interval) |
| --- | ---: | ---: | ---: |
| Stockfish 4 | 13/34/53 | 30% | −147 (−205 to −96) |
| Stockfish 6 | 6/27/167 | 9.75% | −387 (−456 to −330) |
| Stockfish 8 | 0/18/182 | 4.5% | −531 (−636 to −449) |

Each row compares Janus with that opponent at this time control. The
score is wins plus half the draws, divided by games. For a score fraction
`s`, the Elo difference is `400 × log10(s / (1 − s))`. The experiment
does not establish an absolute, FIDE or CCRL rating.

Cute Chess CLI 1.5.1 ran the matches. Janus played both colours from
the first 100 openings of
Stockfish's [8moves_v3 book](https://github.com/official-stockfish/books/blob/65815ccdbc7727cd4f6aee252ba8f67fb740e92f/8moves_v3.pgn.zip)
against Stockfish 6 and 8. Against Stockfish 4 it played the first 50.
Both engines restarted before each game. Janus and Stockfish 6 and 8
used 10 ms move overhead. Stockfish 4 used its own time management.
The runner allowed no extra time. All 500 games finished without time
forfeits, crashes or illegal moves.

The table below counts how often Janus earned each total across the
two games from one opening. Each row sums to the number of openings.

| Opponent | 0 | ½ | 1 | 1½ | 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stockfish 4 | 12 | 21 | 13 | 3 | 1 |
| Stockfish 6 | 69 | 23 | 8 | 0 | 0 |
| Stockfish 8 | 85 | 12 | 3 | 0 | 0 |

The 95% intervals use 20,000 bootstrap samples of whole opening pairs
per opponent (seed `20261219`). This was a short comparison with up to
six simultaneous games on separate physical cores of an i9-11900K.
The intervals capture variation across openings. They exclude the effects
of machine load and time control. The project uses a separate
[one-game-at-a-time test](STRENGTH_TESTING.md) to judge engine changes.

### Earlier test with an optional network

This experiment used a different build, evaluator and time control.
The difference between the two tables cannot be attributed to the network alone.

On **2026-10-30**, development revision
`54f5f18baef1ddd52e37d4c9b7cba675bc6981cd` played a predeclared 400-game
tournament at **10+0.10**, one concurrent game, **Threads=1 for Janus and
every Stockfish opponent**, equal 64 MiB hash and 10 ms move overhead.
Janus used AlphaBeta / `UpstreamNNUE`, optimized AVX-512 VNNI, and the
`SFNNv13 CURRENT/BIG` network `nn-fcf986aea78a.nnue` (SHA-256
`fcf986aea78a22de420ec0f0d1f4cf5b2b8497896aa678ff1e1bee5922fab113`).
This describes the tested development build; a dated public release may differ.

| Opponent, full strength | Janus W/D/L | Score | Relative Elo [paired 95% interval] |
|---|---|---:|---|
| Stockfish 8 HCE | 51/46/3 | 74.0% | +181.7 [+139.0, +225.0] |
| Stockfish 10 HCE | 46/49/5 | 70.5% | +151.3 [+103.7, +205.0] |
| Stockfish 11 HCE | 36/54/10 | 63.0% | +92.5 [+56.1, +131.0] |
| Stockfish 12 NNUE | 10/66/24 | 43.0% | −49.0 [−85.0, −13.9] |

Each opponent played 100 distinct games, 50 reversed-color pairs, using the
same 50 distinct openings from Stockfish's CC0 `8moves_v3` book. SF12 used
its enabled `nn-82215d0fd0df` NNUE network; SF11 is explicitly pre-NNUE HCE.
All games ended naturally, with no time forfeits, crashes or illegal moves;
actual options and evaluator/network probes were checked. Pair-bootstrap
intervals use 20,000 resamples, seed 20261030, separately per opponent.
The i9-11900K host had intermittent SMT sibling contention (5.47% overall,
12.15% during SF11); intervals do not include scheduling/systematic error.
The tested network build scored above 50% against SF11 HCE and below 50%
against SF12 NNUE. The measurement ID is `DIAG-20261030-1294`.
See [testing strength](STRENGTH_TESTING.md) and [network provenance](NETWORKS.md).

## Quick start

### Download

Check the Assets list for the release you want. Tiered releases use the archive
names below and provide a `SHA256SUMS.txt` file for verification. See the
[releases page](https://github.com/LenniAConrad/janus/releases).

Each tiered archive holds one
directory with the `janus` binary (`janus.exe` on Windows), `LICENSE.txt`,
`README.md`, `CHANGELOG.md` and `ACKNOWLEDGEMENTS.md`. New packages also carry
the reader guides, Janus logo and recorded terminal illustration; older
packages carry the four root documents only. In the names below,
`<date>` is the release date.

| Archive | For |
|---|---|
| `janus-<date>-linux-x86_64-<tier>.tar.gz` | Linux x86-64 with glibc 2.28 or newer (RHEL 8, Debian 10, Ubuntu 20.04 and later) |
| `janus-<date>-linux-aarch64.tar.gz` (when present) | Linux ARM64 with glibc 2.28 or newer; scalar NNUE |
| `janus-<date>-windows-x86_64-<tier>.zip` | 64-bit Windows 10 or newer; no Visual C++ redistributable needed |
| `janus-<date>-macos-aarch64.tar.gz` | Apple-silicon Macs, macOS 11 or newer |
| `janus-<date>-macos-x86_64-<tier>.tar.gz` | Intel Macs, macOS 10.12 or newer; `scalar` and `avx2` only |

`<tier>` is the CPU tier, fastest first:

| Tier | CPU |
|---|---|
| `avx512` | AVX-512 with VNNI: Intel Cascade Lake, Ice Lake and later; AMD Zen 4 and later |
| `avx512-novnni` | AVX-512 without VNNI: Intel Skylake-X and Skylake-SP |
| `avx2` | Intel Haswell (2013), AMD Excavator (2015) and later, including Intel's 12th-generation and later desktop CPUs, which have no AVX-512 |
| `scalar` | any x86-64 CPU with `popcnt` (Intel Nehalem, AMD Barcelona and later) |

Take the fastest tier your CPU has. If you are not sure, download the
`scalar` archive first: its `janus --version` ends with a line such as
`Fastest tier for this CPU: avx512 (NNUE backend: avx512-vnni)`. In that
example, download the `avx512` archive. A binary for a tier your CPU lacks stops at
start with an illegal instruction, which a GUI shows as an engine that crashed
or never answered. The `scalar` and `avx2` floors are checked, not assumed: CI
runs each build's `bench` on an emulated Nehalem and Haswell respectively, and
requires it to fault on the Intel core just before.

Check the download against `SHA256SUMS.txt` before running it:

```sh
sha256sum -c --ignore-missing SHA256SUMS.txt                             # Linux
grep ' janus-<date>-macos-aarch64.tar.gz$' SHA256SUMS.txt | shasum -a 256 -c  # macOS
```

On Windows, `certutil -hashfile janus-<date>-windows-x86_64-avx2.zip SHA256`
prints the digest to compare with that archive's line in `SHA256SUMS.txt`.

Archives from this release on also carry a signed build-provenance
attestation, which shows that a file was built by this repository's release
workflow from the tagged source. With the GitHub CLI:
`gh attestation verify janus-<date>-linux-x86_64-avx2.tar.gz -R LenniAConrad/janus`.

The 2026-08-06 and 2026-09-09 releases shipped one Linux and one
Windows x86-64 binary. Those binaries do not support `--version`; the Linux one
needs glibc 2.39, and 2026-08-06 has no checksum file.

### Supported platforms

What the repository's CI exercises on every push, and what the release
workflow packages:

| Platform | Tested in CI | Release archive |
|---|---|---|
| Linux x86-64 | tests, bench signature, perft, clock safety, UCI protocol checks, SIMD parity for each tier, CPU floors (portable on Nehalem, `avx2` on Haswell) | all four tiers |
| Linux aarch64 | tests and bench signature (scalar) | optional `linux-aarch64` archive; build from source if absent |
| Windows x86-64 | tests, bench signature, clock safety | all four tiers |
| macOS, Apple silicon | tests, bench signature (scalar) and clock safety | `scalar` |
| macOS, Intel | tests and bench signature (scalar) | `scalar` and `avx2` |

The bench signature and node total are the same on every platform and tier,
and CI checks both. There is no NEON backend, so ARM builds use the scalar
evaluator, and any other target can be built from source with the portable
tier.

### Versioning

Releases are dated, not numbered. The git tag is `vYYYY-MM-DD`; `janus
--version` reports `Janus YYYY-MM-DD`; and the Cargo
manifests carry the same date in semantic-version form, `YYYY.M.D` without
zero padding (release 2026-09-09 is `2026.9.9`). `CHANGELOG.md` has one section
per release date. The second line of `janus --version` names the commit a
published binary was built from, `Source commit: <id>`; a build from source
reports `unrecorded` unless `JANUS_SOURCE_COMMIT` is set when it is compiled,
in which case it reports that value as given.

### Build from source

To update a source installation, obtain the intended source revision and rerun
the same build or installer command. Stop your GUI's current engine before
replacing its executable, then re-detect its options in the GUI.

Install Rust with [rustup](https://rustup.rs). The repository pins Rust 1.97.1
in `rust-toolchain.toml`, and rustup installs it automatically. Janus has no
dependencies, so no network access is needed after that. Rust links through
the platform's C toolchain: on Linux a C compiler (`build-essential` on Debian
and Ubuntu), on macOS the Xcode Command Line Tools (`xcode-select --install`),
and on Windows the Visual Studio C++ build tools (the "Desktop development
with C++" workload, which the rustup installer sends you to the Visual Studio
installer for). The CI workflow is configured to build and test on all three.

On Linux and macOS, the [install script](../scripts/build/install.sh) builds the fastest tier this CPU runs,
checks that the binary reports that tier, and installs it as
`~/.local/bin/janus`:

```sh
bash scripts/build/install.sh
janus --version
```

`--prefix PATH` installs under `PATH` instead, `--backend TIER` builds a
tier from the table above rather than the detected one, and `--help` lists
the rest. The licence, README and acknowledgements go to
`share/doc/janus/` under the prefix, and `bash scripts/build/install.sh --uninstall`
with the same prefix removes exactly what was installed. A nonempty `DESTDIR`
stages the install for a package. The tier is detected from `/proc/cpuinfo` on Linux and `sysctl` on Intel
macOS. Other CPU architectures, including Apple silicon, use `scalar`.

On any platform, including Windows, Cargo alone builds the portable tier:

```sh
cargo build --release --locked -p janus-uci
target/release/janus --version
```

That binary is `target/release/janus` (`janus.exe` on Windows). To put it on
your `PATH` the Cargo way instead, run this from the checkout's root:

```sh
cargo install --locked --path crates/janus-uci
```

It installs `janus` into Cargo's `bin` directory (`~/.cargo/bin`). Run it from
a checkout, not as `cargo install --git ...`: Cargo reads the checked-in
`.cargo/config.toml` and `rust-toolchain.toml` only for a local path, and
without them it builds with your default toolchain and without `popcnt`, a
slower binary than any released tier. CI installs the portable build this way
and checks that it carries `popcnt`.

With GNU make and the pinned toolchain already installed, OpenBench-style
clients can use `make EXE=dist/janus-ob` (default output: `./janus`; a Windows
build appends `.exe` unless `EXE` already ends in it). This runs
an offline, locked release build. `dist/janus-ob bench` prints the fixed
Classical signature, searches the same positions to depth 12, and exits after
that pass's `Nodes searched:` / `Nodes/second:` totals. The node total changes
whenever the search does, so it is the bench number OpenBench identifies a
build by; CI checks it on every platform.

`make EXE=dist/janus-ob EVALFILE='models/match net.nnue'` records that path
as the default UCI `Eval File`. The engine opens it at runtime before
readiness or scoring with `Eval=Auto` or a neural selection. Relative paths
resolve against the engine's working directory. The build needs only the path
string and embeds no model bytes. Supply the model on the match worker. A load
failure refuses scoring until you replace or clear `Eval File`, or select
`Eval=Classical`. An empty or omitted `EVALFILE` starts on Classical and
accepts networks through UCI. The command-line `janus bench` always uses its
fixed Classical workload.
The build honours `CARGO_TARGET_DIR` and `RUSTFLAGS`; `TARGET` (or
`CARGO_BUILD_TARGET`) selects an already installed Rust target and linker.
On Windows, run make in a compatible shell; OpenBench's client, which passes
`EXE` without an extension, finds the `.exe` copy directly.
Without a target override, make explicitly selects `rustc`'s host triple.
`TIER=avx2` (or `scalar`, `avx512-novnni`, `avx512`, `auto`) builds that
NNUE backend tier on x86-64; such a binary only runs on CPUs with those
instructions. For a native build on a host that can run the tier, make checks
that the binary reports it before copying it; otherwise it prints a note and
copies the binary unchecked.
`make test`, `make bench` and `make install` (`PREFIX`, `DESTDIR`) are also
available.

On x86-64, the checked-in Cargo configuration enables `popcnt`, so a binary
built with the default configuration requires an SSE4.2-era CPU (Intel
Nehalem/2008, AMD Barcelona/2007, or newer). It does not require the
x86-64-v3/AVX2 tier. For a faster NNUE build on a modern CPU, select a vector
tier through `RUSTFLAGS`:

| Tier | `RUSTFLAGS` | Runs on |
|---|---|---|
| `scalar` (default) | none, or `-C target-feature=+popcnt` | any x86-64 CPU with `popcnt` |
| `avx2` | `-C target-cpu=x86-64-v3 -C target-feature=+popcnt` | Intel Haswell (2013), AMD Excavator (2015) and newer |
| `avx512-novnni` | `-C target-cpu=x86-64-v4 -C target-feature=+popcnt` | x86-64-v4 CPUs (AVX-512 F, BW, CD, DQ, VL), e.g. Intel Skylake-X |
| `avx512` | `-C target-cpu=x86-64-v4 -C target-feature=+avx512vnni,+popcnt` | x86-64-v4 CPUs that also have AVX-512 VNNI, e.g. Intel Ice Lake, AMD Zen 4 |

Setting `RUSTFLAGS` replaces the checked-in target flags, so custom builds
must repeat `-C target-feature=+popcnt` if they intend to preserve the
released profile. A vector binary stops with an illegal instruction on a CPU
without those features; there is no runtime fallback. `janus --version` and
the `uci` response name the compiled backend. The first `uci` response
includes a one-time advisory if the CPU supports a faster NNUE build tier.
`janus --version` reports the fastest supported x86-64 tier. The Windows
source installer detects this tier before building.

### Play it in a GUI

Add the binary's **absolute path** as a UCI engine in your GUI. The default
`Classical` evaluator needs no files, but it is far weaker than a network. For
serious play, download Stockfish's `nn-fcf986aea78a.nnue` network. The script
in this tree fetches it, checks its size and SHA-256, and prints the absolute
path to use:

```sh
bash scripts/fetch_network.sh nn-fcf986aea78a.nnue ~/janus-networks
```

By hand, or on Windows in PowerShell, download it from
`https://tests.stockfishchess.org/api/nn/nn-fcf986aea78a.nnue` and compare its
digest with
`fcf986aea78a22de420ec0f0d1f4cf5b2b8497896aa678ff1e1bee5922fab113`:

```powershell
Invoke-WebRequest https://tests.stockfishchess.org/api/nn/nn-fcf986aea78a.nnue -OutFile nn-fcf986aea78a.nnue
(Get-FileHash nn-fcf986aea78a.nnue -Algorithm SHA256).Hash
```

Then set these engine options in the GUI:

| Option | Value |
|---|---|
| `Eval File` | absolute path to `nn-fcf986aea78a.nnue` |
| `Eval` | `UpstreamNNUE` |
| `Hash` | as much memory as you can spare, in MiB, e.g. `256` |
| `Threads` | the number of cores to use |

Use an absolute `Eval File` path: a relative path resolves against the
engine's working directory, which the GUI chooses.

To run Janus as a Lichess bot through lichess-bot, see
[docs/LICHESS.md](LICHESS.md): the engine options, the time settings,
and a check to run on your build before the bot plays.

Upgrading from an earlier Janus? Re-detect the engine's options in the GUI.
A saved configuration may still send `Eval=Classical`, the old default,
which keeps the built-in evaluator even with a network loaded.

### Try it in a terminal

```text
$ target/release/janus
uci
... option lines, then uciok ...
setoption name Eval File value /path/to/nn-fcf986aea78a.nnue
setoption name Eval value UpstreamNNUE
isready
readyok
position startpos moves e2e4
go movetime 2000
... info lines ...
bestmove ...
quit
```

`go` is asynchronous. Send `stop` to end a search early and wait for
`bestmove`. When standard input reaches EOF, Janus runs the queued commands
in order and lets bounded non-ponder searches, perft and `bench` finish
before it exits. EOF stops searches started with `go infinite`, bare `go`
or `go ponder`. A positive `mate` target on its own also needs a depth, node
or time limit for the search to run to completion at EOF.

For a short mate puzzle, use `go mate 3 nodes 50000` with AlphaBeta and
`MultiPV` set to 1. Janus looks for a forced mate in at most three moves.
At depth three it checks every defense to candidate mates in two. At
depth five it does the same for mates in three. Quiet first moves are
included, and `searchmoves` still limits the root. A smaller mate target
skips the longer checks. If no proof is found, normal search continues
until it finds the target or reaches a limit. A budget can interrupt the
proof, so an ordinary score does not rule out a mate.

For `go ponder`, send `ponderhit` when the predicted move occurs. If a prior
job is still finishing, the hit follows the latest queued search. Its clock
starts at the later of the first hit and the preceding bounded job's natural
completion. Duplicate hits do not reset it. With input open, a ponder search
without a finite limit still needs `stop` before it releases its move.

### Opt-in huge pages (Linux)

On Linux, glibc can back large allocations, such as the transposition table and
a loaded network, with transparent huge pages, which may speed up searches.
Janus does not turn this on itself. Start it with
`GLIBC_TUNABLES=glibc.malloc.hugetlb=1` in its environment, or have a small
wrapper script set the variable and `exec` the binary when a GUI launches it.
It needs glibc 2.35 or newer and transparent huge pages set to `madvise` or
`always` (see `/sys/kernel/mm/transparent_hugepage/enabled`). It changes where
memory is mapped, not what the engine computes. This page gives no speedup
figure, so compare the speed `bench` reports with and without it, with your
network loaded, before relying on it. Janus does not request large pages on
Windows or macOS.

## UCI options

| Option | Default | Meaning |
|---|---|---|
| `Search` | `AlphaBeta` | `AlphaBeta`, or `MCTS` for policy/value networks |
| `Eval` | `Auto` | `Auto` selects the loaded file’s family, otherwise Classical. Other choices: `Classical`, `UpstreamNNUE`, `SF19NNUE`, `SMALLNNUE`, or `CompactNNUE`; optional builds add `CNN` and `BT4`. `SF19NNUE` and `CompactNNUE` use unoptimised scalar implementations. An explicit Classical choice stays active after loading a file |
| `Eval File` | empty | network file; its header identifies the family |
| `Threads` | 1 | `1..1024` alpha-beta workers sharing one transposition table; neural implementations may clamp to their documented worker limits |
| `Hash` | 32 | transposition-table budget in MiB, `1..1048576`; on Linux a table that three quarters of the available memory (or of a container's remaining cgroup limit) cannot hold is halved until it fits, and an `info string` says so |
| `Clear Hash` | button | empty the transposition table |
| `MultiPV` | 1 | `1..256` lines, at most one per legal move; listed in search order, the first is the move played |
| `Move Overhead` | 10 | milliseconds reserved for GUI and transport delay, `0..5000` |
| `Ponder` | false | tells the GUI whether to ponder; Janus answers `go ponder` and `ponderhit` whatever its value |
| `UCI_Chess960` | false | Chess960 castling notation |
| `UCI_ShowWDL` | true | append win/draw/loss estimates to `info` lines |
| `UCI_AnalyseMode` | false | accepted from GUIs that send it; Janus searches the same either way |
| `UCI_EngineAbout` | project name and URL | read-only text for a GUI's engine dialog |
| `SyzygyPath` | empty | Syzygy tablebase directories |
| `SyzygyCache` | 64 MiB | tablebase cache shared across workers, `0..1024` MiB |
| `SyzygyProbeDepth`, `SyzygyProbeLimit`, `Syzygy50MoveRule` | 4, 7, true | tablebase probing controls; depth `1..100`, piece limit `0..7` |

`UCI_Opponent` and `UCI_RatingAdv`, which some GUIs send before a game, are
accepted and do not change the search. See [Advanced options](#advanced-options)
for MCTS and BT4 settings and [Experimental tuning](#experimental-tuning)
for the clock and root re-search controls.

With `Classical` and `UpstreamNNUE` under alpha-beta, `score cp` is
calibrated: 100 means the side to move wins half its games at game ply 64 in
Janus's own 10+0.10 games, and `wdl` is fitted on the same games. Other
evaluators report their internal unit, which can read several times too high;
`eval` and `bench` always do. MCTS converts an unproven line's tree value to
centipawns with `300 * ln((1 + v) / (1 - v))`. When the tree proves a result, that
line reports certain WDL. A draw scores `cp 0`. A mate score gives the
distance in the proof found, which can extend beyond the displayed PV.

Beyond UCI, `bench` searches twelve fixed positions and prints a node-count
signature and speed, `eval` prints the static evaluation, `d` prints the board,
and `go perft N` counts leaf nodes. Each prints on `info string` lines.

### Compatibility aliases

Direct `setoption` commands accept `ab` and `alpha-beta` for `AlphaBeta`,
`puct` for `MCTS`, and `EvalFile` for `Eval File`. `Eval` accepts
`compact-nnue`, `upstream-nnue`, `sf19-nnue` (also `sf19`) and
`small-nnue` (also `small`) for their corresponding families. `nnue`
requires a loaded model in one of the four NNUE families. Option names
and combo values match case-insensitively. Use the advertised spellings
in match controllers that validate against the `uci` response.

### Advanced options

| Option | Default | Meaning |
|---|---|---|
| `MCTS Tree Nodes`, `BT4 Backend`, `BT4 Device` | 1048576, `CPU`, 0 | MCTS root plus legal continuations (`219..1048576`, with leaf evaluation continuing in a full tree), BT4 backend (`Auto`, `CPU`, `Nvidia`, `AMD`, `Intel`) and device (`0..15`) controls |

### Experimental tuning

Standard builds use the values below.

| Setting | Default | Meaning |
|---|---|---|
| `Clock Moves To Go` | 30 | moves the clock is divided by when the GUI sends no `movestogo` (or `movestogo 0`), `1..200`; alpha-beta only, MCTS always uses 30 |
| `Falling Eval Percent` | 0 | extra thinking time when the score falls between iterations, `0..50`: thousandths of the soft time target per centipawn of the fall, which counts up to 200 cp |
| `Root Fail High Reduction` | 1 | plies the root re-search is reduced by after a fail-high, `0..8` |

## Troubleshooting

- **The engine dies at once, or the GUI reports an illegal instruction.** The
  archive's CPU tier is newer than your CPU. Run the `scalar` archive's
  `janus --version`; its last line names the fastest tier your CPU supports.
- **`GLIBC_2.xx not found` on Linux.** Tiered Linux archives need glibc 2.28
  or newer. The 2026-09-09 binary needs glibc 2.39. On an older system, build
  from source.
- **The engine plays weakly, or `eval` names `Classical`.** No network is
  active. Set `Eval File` to the network's absolute path; if your GUI saved
  options from an earlier Janus, re-detect them or set `Eval` to `Auto`.
- **`bestmove 0000` after `go`.** Janus refuses to search while a `Search`,
  `Eval` or `Eval File` setting is unusable or after a rejected `position`;
  the `info string` line before it says why. A `setoption` line for one of
  these that is refused as not UTF-8, such as an `Eval File` path in a
  Windows code page, makes that setting unusable too. `isready` still answers
  `readyok`: it confirms the commands were read, not that a network loaded.
  A relative `Eval File` path resolves against the engine's working
  directory, which the GUI chooses, so use an absolute path.
- **A piped session exits before the search finishes.** An explicit `quit`
  stops the active job and discards queued commands. For a bounded search,
  end the batch after `go`, for example `printf 'position startpos\ngo depth 12\n' | janus`.
- **`info string hash of ... exceeds three quarters of the ... available memory`.**
  On Linux a `Hash` too large for the free memory, or for what a container's
  cgroup memory limit still allows, is halved until it fits, and this line
  gives the size used. On Windows and macOS choose a `Hash` well
  below your physical memory.
- **macOS refuses to open the binary, or Windows shows "Windows protected
  your PC".** The binaries are not code-signed. On macOS run
  `xattr -d com.apple.quarantine janus` once; on Windows choose
  **More info → Run anyway**, after checking the archive against
  `SHA256SUMS.txt`.

## Reproducibility

Send `debug on` followed by `isready` between searches to see the requested
`Hash` and the admitted alpha-beta table size in KiB. The entry count rounds
down to a power of two. The default request of 32 MiB gives a 24 MiB main
table on one thread and a 32 MiB main table with multiple threads, before
any reduction for available memory. The shared table's principal-variation
storage has a separate budget of up to 3 MiB.

`Threads=1` is the deterministic reference. The same binary, model, options,
position transcript, and depth or node budget reproduce the same nodes, score,
principal variation, and best move. Time-limited searches and multi-threaded
searches are intentionally outside that exact fixed-work claim. So is a
`Hash` that Linux had to shrink to fit the available memory: the table size
then depends on the host's load, and an `info string` reports it.

## Evaluation and model scope

Janus distributes no network weights: neither this tree nor the release
archives contain any, and the engine never downloads one. Neural evaluators
read an explicit local `Eval File`; `scripts/fetch_network.sh` downloads a
named network from its publisher only when you run it. `UpstreamNNUE` accepts one
fixed `SFNNv13 CURRENT/BIG` architecture, `SF19NNUE` the Stockfish 19
architecture, and `SMALLNNUE` Stockfish's small network. Architecture checks do
not verify the identity of the weights.

The `cnn` and `bt4` Cargo features add CNN and BT4 respectively.
Activating either switches the UCI search to MCTS. See [build options](BUILDING.md).

CNN inference is Janus's documented CRTK `LC0J` path, not a claim of bit-exact
upstream LC0 compatibility.

BT4 runs only through PUCT MCTS (`Search=MCTS`). BT4 support is limited to the
CRTK `BT4J` v2 conversion of
`BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz`: `CLASSICAL_112` input,
`PE_DENSE` embedding, 1024 channels, 15 encoder blocks, and 32 attention
heads. The retained evidence used a 739,840,557-byte converted model with
SHA-256 `9359815f5ccb56054e640eb32028e687978a6189cf002530a5198882f1ded6ab`.
That digest identifies the validated evidence artifact; runtime admission is
architectural and tensor-bounded and does not require this digest. Janus does
not claim general or bit-exact upstream BT4 compatibility.

CNN and BT4 retain the newest eight real positions from the UCI move
transcript and extend that window along each MCTS path. History before a
supplied root FEN is unknown except when a valid en-passant target identifies
the immediately preceding double-pawn-push position. If the oldest position
records a double push, the shared `Classical112` encoder fills missing slots
with the placement before that push. Otherwise it repeats the oldest
placement. LC0 repetition flags are unavailable and their planes stay zero.

The optional BT4 OpenCL worker is a separate C++17 process built with
`bash native/opencl/build.sh`; see
[`native/opencl/README.md`](../native/opencl/README.md). The scalar CPU backend is
the reference and fallback. Intel Iris Xe is the only GPU path with retained
end-to-end hardware-corpus evidence. NVIDIA and AMD use the same compiled
OpenCL graph but remain hardware-unverified.

## Safety contract

Rust `unsafe` is forbidden throughout the workspace except the two
maintainer-approved upstream-NNUE SIMD leaf backends in
`crates/janus-simd/src/avx2.rs` and `avx512.rs`. Each
unsafe block wraps one `std::arch` intrinsic behind a safe-signature function;
there are no public pointer interfaces, stored pointers, pointer offsets,
transmutes, or manual memory-management operations. The only raw pointer
expressions are immediate intrinsic operands derived from fixed-size array
parameters with an in-block `as_ptr()` or `as_mut_ptr()` and register cast; they
are never returned, stored, or offset. The safe scalar backend implements the
same interface and is the exact-output reference oracle: CI builds every tier
and requires its fixed-node search to match the scalar build's line for line.

## Layout

| Path | Contents |
| --- | --- |
| `crates/janus-core` | FEN and Chess960 state, legal move generation, make/unmake, hashing, and perft. |
| `crates/janus-engine` | Alpha-beta, MCTS, evaluation, transposition tables, and neural formats. |
| `crates/janus-uci` | The `janus` binary: UCI coordinator, options and `bench`. |
| `native/opencl` | Optional BT4-only OpenCL worker source and build guide. |
| `docs` | Guides to setup, networks, tablebases, building and strength testing, and how the engine works: architecture, search, evaluation, parallel search and the developer commands. |

All chess rules and state transitions use the one `janus-core` implementation.
Build-only research features, examples, corpora, models and generated match
artifacts are not part of this release tree. Its test suite is:
`cargo test --workspace --locked` runs it, and the tests that need a network
file skip when that file is absent.

## Documentation

Setting Janus up and running it:

- [UCI setup](UCI_QUICKSTART.md): how the engine sequences GUI commands,
  what it does with a setting it cannot use, and Chess960.
- [Networks](NETWORKS.md): which network to download, how to check it,
  and its licence.
- [Syzygy tablebases](SYZYGY.md): setup, the probing options, and what
  the engine probes and when.
- [Building](BUILDING.md): toolchains, CPU tiers and the `RUSTFLAGS`
  pitfall, cross builds, profile-guided builds and the OpenCL helper.
- [Lichess bot](LICHESS.md): lichess-bot's engine section, time settings
  and the check to run before a bot plays.

How this release works, for readers who want to change or study it:

- [Architecture](ARCHITECTURE.md): the crates, the path one UCI command
  takes through them, and the module that holds each mechanism.
- [Search](SEARCH.md): what the alpha-beta search does, feature by feature,
  with its parameters as the code writes them.
- [Classical evaluation](EVALUATION.md): every term group of the
  hand-crafted evaluator and how the terms are combined.
- [Parallel search](SMP.md): how `Threads` above 1 works and what is and
  is not deterministic.
- [Developer commands](COMMANDS.md): `bench`, `d`, `eval` and `go perft`,
  whose output other tools parse.
- [Testing strength](STRENGTH_TESTING.md): how to tell whether a change,
  build or network is stronger, and what counts as evidence.
- [OpenCL backend decision](decisions/0001-opencl-backend.md): why BT4's
  optional GPU inference runs in a separate OpenCL helper process.

## Licence

Janus is licensed under the GNU General Public License, version 3
only; see `LICENSE.txt`. The complete source of this release is the tag
[dated release tag](https://github.com/LenniAConrad/janus/tags).
Network files are not part of Janus and carry their own terms: the Stockfish
networks are distributed by the Stockfish project under the GPL-3.0.

Janus owes a great deal to others' published work, above all
[Stockfish](https://github.com/official-stockfish/Stockfish): Janus reads its
network formats and networks, its NNUE loaders and Syzygy prober follow
Stockfish's source, and its search studies Stockfish's.
[ACKNOWLEDGEMENTS.md](../ACKNOWLEDGEMENTS.md) lists every source.
