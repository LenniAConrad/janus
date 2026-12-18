<p align="center">
  <img src="assets/janus-official-logo.svg" width="92" height="101" alt="Janus logo, two outward-facing profiles beneath a rook crown">
</p>

<h1 align="center">Janus</h1>

<p align="center">
  <strong>A Rust chess engine with built-in Classical evaluation. No weights to download.</strong>
</p>

<p align="center">
  <a href="#download">Download</a> ·
  <a href="#see-janus-choose-a-move">Try a search</a> ·
  <a href="docs/USER_GUIDE.md">User guide</a>
</p>

Use Janus to play or analyse in a UCI chess GUI. In a fresh engine session,
a one-thread Classical search to a fixed depth or node limit is reproducible
with the same build, options, position and move history.
See [reproducibility](docs/USER_GUIDE.md#reproducibility).

Janus builds with zero third-party Rust dependencies and can also load
[compatible NNUE networks](docs/NETWORKS.md).

## Install and run

### Download

Open **Assets** on the release page and extract the archive for your system.
If your platform is missing, use the source installer below.
[Latest release](https://github.com/LenniAConrad/janus/releases/latest) ·
[Archive names and checksums](docs/USER_GUIDE.md#download)

### Build from source

For a source build, choose **Code → Download ZIP** on GitHub, extract it,
and run the installer for your system from the extracted source folder.

| System | Installer |
| --- | --- |
| Linux | `bash install-linux.sh` |
| macOS | `bash install-macos.sh` |
| Windows | Open `install-windows.cmd` |

The installers get the build tools and pinned Rust toolchain if needed.
If you already have the toolchain and a C linker, run
`cargo build --release --locked -p janus-uci`. The executable is in
`target/release/` by default. See the [build guide](docs/BUILDING.md) for
prerequisites, installer options and CPU tiers.

Once you have the executable, [add it as a UCI engine](docs/UCI_QUICKSTART.md#add-janus-to-a-gui)
in a GUI such as Cute Chess or En Croissant, or try it in a terminal.

## See Janus choose a move

Launch the executable in a terminal. From the extracted binary directory,
run `./janus` on Linux or macOS, or `.\janus.exe` in PowerShell. With the default
Linux or macOS source install, run `"$HOME/.local/bin/janus"`. The source
installers print the executable's path.

Enter `uci` and wait for `uciok`. Then enter these lines one at a time.

```text
setoption name Threads value 1
setoption name Eval value Classical
isready
```

After `readyok`, give Janus the starting position and ask it to search to
depth four.

```text
position startpos
go depth 4
```

In this abbreviated run from a source build, `>` marks the commands entered.

```text
> position startpos
> go depth 4
bestmove b1c3 ponder b8c6
```

`b1c3` moves the knight from b1 to c3. After `bestmove`, enter `quit` to exit.
See [another terminal example](docs/screenshots/README.md) for the full
protocol exchange from a position after `e2e4 e7e5`.

## Guides

- [User guide](docs/USER_GUIDE.md) · GUI setup, engine options and troubleshooting
- [Networks and licences](docs/NETWORKS.md) · Supported NNUE files and model terms
- [Architecture](docs/ARCHITECTURE.md) · Chess rules, search and evaluation
- [Measured playing strength](docs/USER_GUIDE.md#measured-playing-strength) · Dated match results with the tested revision, network and uncertainty
- [Build a Chess Engine](https://lenniaconrad.github.io/build-a-chess-engine/) · Companion book with a sample and interactive algorithms

## Version

This source snapshot is release `2026-12-18`. See the
[source tag](https://github.com/LenniAConrad/janus/tree/v2026-12-18)
and [published binaries](https://github.com/LenniAConrad/janus/releases).

Janus is [GPL-3.0-only](LICENSE.txt).
[Credits](ACKNOWLEDGEMENTS.md) · [Changelog](CHANGELOG.md)
