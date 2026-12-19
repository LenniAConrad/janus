<p align="center">
  <img src="assets/janus-official-logo.svg" width="92" height="101" alt="Janus logo, two outward-facing profiles beneath a rook crown">
</p>

<h1 align="center">Janus</h1>

<p align="center">
  <strong>A UCI chess engine written in Rust for Windows, Linux and macOS.</strong>
</p>

<p align="center">
  <a href="#download">Download</a> ·
  <a href="#see-janus-choose-a-move">Try a search</a> ·
  <a href="#playing-strength">Playing strength</a> ·
  <a href="docs/USER_GUIDE.md">User guide</a>
</p>

Play against Janus in a chess GUI or use it to analyse a position from the
terminal. **Classical evaluation works out of the box.** You can also load a
[compatible neural network](docs/NETWORKS.md).

Janus supports standard chess and Chess960, analysis of multiple lines with
MultiPV, pondering and Syzygy endgame tablebases. Its four Rust crates build
without third-party Rust dependencies.

## Install and run

### Download

1. Open the [latest release](https://github.com/LenniAConrad/janus/releases/latest)
   and find your system under **Assets**. If your platform is missing,
   [build from source](#build-from-source).
2. On Apple silicon, choose `macos-aarch64`. On x86-64 with POPCNT, start with
   `scalar` if you are unsure. Run `janus --version` to see which faster builds
   your CPU supports.
3. [Verify the checksum](docs/USER_GUIDE.md#download), extract the archive and
   [add Janus to your GUI](docs/UCI_QUICKSTART.md#add-janus-to-a-gui) as a UCI
   engine. Select `janus.exe` on Windows or `janus` on Linux and macOS.

### See Janus choose a move

Open a terminal in the folder containing the executable. Ask Janus to
search the starting position.

| Terminal | Command |
| --- | --- |
| Linux or macOS | `./janus go depth 4` |
| Windows PowerShell | `.\janus.exe go depth 4` |

With the default settings, the search ends with this line.

```text
bestmove b1c3 ponder b8c6
```

Janus moves the knight from b1 to c3 and predicts that Black will move the
knight from b8 to c6. For a deeper search, change `4` to `12`.
See a [full UCI session](docs/screenshots/README.md) or learn how to
[reproduce a search](docs/USER_GUIDE.md#reproducibility).

## Playing strength

**Classical, no network.** Janus played 500 games against three versions
of Stockfish at full strength. Each side had 3 seconds plus 30 milliseconds
per move, one thread and 64 MiB of hash. Janus played both colours from
each opening.

| Opponent | Janus score | Relative Elo (95% interval) |
| --- | ---: | ---: |
| Stockfish 4 | 30% | −147 (−205 to −96) |
| Stockfish 6 | 9.75% | −387 (−456 to −330) |
| Stockfish 8 | 4.5% | −531 (−636 to −449) |

Janus scored 13 wins, 34 draws and 53 losses against Stockfish 4. That
puts it about **150 Elo below Stockfish 4** in this test. Up to six games
ran at once, each on a separate core. These short games give a relative
comparison only. They cannot establish a human or tournament rating.

**Optional NNUE.** In an earlier 400-game test with a Stockfish network,
Janus scored 63% against Stockfish 11 and 43% against Stockfish 12.
That test used a different build and a longer clock. See the
[match settings, results and uncertainty intervals](docs/USER_GUIDE.md#measured-playing-strength)
for both experiments.

## Build from source

Download the source with **Code → Download ZIP**, extract it and run the
installer from the source folder. The installer checks for build tools and
prints the path to the finished executable.

| System | Installer |
| --- | --- |
| Linux | `bash install-linux.sh` |
| macOS | `bash install-macos.sh` |
| Windows | Open `install-windows.cmd` |

With the pinned Rust toolchain and a C linker installed, you can also run

```sh
cargo build --release --locked -p janus-uci
```

The executable is in `target/release/` by default. See the
[build guide](docs/BUILDING.md) for prerequisites and CPU options.

## Guides

- [User guide](docs/USER_GUIDE.md) · Engine options, setup and troubleshooting
- [Architecture](docs/ARCHITECTURE.md) · Chess rules, search and evaluation
- [Testing strength](docs/STRENGTH_TESTING.md) · Paired games and Elo estimates
- [Build a Chess Engine](https://lenniaconrad.github.io/build-a-chess-engine/) · Companion book with interactive examples

## Version

This source snapshot is release `2026-12-18`. See the
[source tag](https://github.com/LenniAConrad/janus/tree/v2026-12-18)
and [published binaries](https://github.com/LenniAConrad/janus/releases).

Janus is [GPL-3.0-only](LICENSE.txt).
[Credits](ACKNOWLEDGEMENTS.md) · [Changelog](CHANGELOG.md)
