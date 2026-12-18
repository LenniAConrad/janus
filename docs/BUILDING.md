# Building Janus

The [README](../README.md) covers the quick routes: run
`install-linux.sh`, `install-macos.sh`, `install-windows.cmd` or `cargo build --release --locked -p janus-uci`. This page
is the reference for everything beyond them: toolchains, CPU tiers, build
routes, the OpenCL helper, and which CI job verifies which platform. Janus has no third-party dependencies, so nothing below needs
network access once the Rust toolchain is installed.

## Toolchain

| Item | Value | Where it is set |
|---|---|---|
| Pinned toolchain | Rust 1.97.1, `minimal` profile plus `clippy` and `rustfmt` | `rust-toolchain.toml`; rustup installs it on first use |
| Minimum supported Rust | 1.75 | `rust-version` in `Cargo.toml`, inherited by all four public crates |
| Edition | 2021 | `Cargo.toml` |

The 1.75 promise is checked, not just declared: the `msrv` CI job runs
`cargo +1.75.0 check --workspace --all-targets --locked`.

The two AVX-512 tiers are outside that check: Rust 1.75 does not know their
target features and silently builds the AVX2 backend, so build those tiers with
the pinned toolchain.

Rust links through the platform C toolchain: `build-essential` (or any `cc`) on
Linux, the Xcode Command Line Tools on macOS, and the Visual Studio C++ build
tools on Windows (MSVC). The MinGW target `x86_64-pc-windows-gnu` compiles and
links too, but only MSVC builds are tested in CI and released.

## Install scripts for a bare machine

Each platform has one installer in the repository root, written for a computer
with nothing set up. It gets the C build tools and the pinned Rust, builds Janus,
installs it and checks that it answers a UCI handshake. The Linux and macOS
installers build and install through `scripts/build/install.sh`; the Windows one
runs `cargo build --release --locked --offline -p janus-uci` itself and copies
`janus.exe` and the licence, README and acknowledgements into the prefix.

| System | Run | What it gets first |
|---|---|---|
| Linux (glibc, x86-64 or ARM64) | `bash install-linux.sh` | a C compiler and linker, curl and certificates through apt, dnf, yum, pacman or zypper (may require sudo); Rust through rustup |
| macOS 11+ (Apple silicon) or 10.12+ (Intel) | `bash install-macos.sh` | Apple's Command Line Tools (macOS opens an install window and the script waits for it); Rust through rustup |
| Windows 10+ (x64) | `install-windows.cmd` | the Microsoft C++ Build Tools (several GB, one administrator prompt); Rust through rustup |

All three print the same five steps (check this computer, install build tools,
install Rust, build and install Janus, check the installed engine). Each line
says what it is doing (`doing:`), what worked (`ok:`) or what went wrong
(`error:` with a `hint:`), and the run ends with `SUCCESS:` and the engine file,
or `FAILED:`, the step it stopped at and the command to run again. Each engine
self-check has a ten-second timeout. Reruns are
safe and reuse what is already installed. `--prefix PATH` (`-Prefix` on Windows)
chooses the destination and `--uninstall` (`-Uninstall`) removes what an install
put there; the Linux and macOS scripts also take `--backend TIER` (see below).
On Linux, `--no-system-packages` leaves system packages alone and reports any
missing build prerequisites. It can still install the pinned Rust toolchain.
`install-windows.cmd` starts `install-windows.ps1` without changing PowerShell's
script policy and builds the portable x86-64 engine.

Rust comes from [official rustup](https://rust-lang.org/tools/install/): the
exact repository pin with the minimal profile, installed without changing
existing default toolchains, `PATH` or shell profiles. `CARGO_HOME` and
`RUSTUP_HOME` are honoured. The first run needs HTTPS access to `sh.rustup.rs`
(Windows: `static.rust-lang.org`) and `static.rust-lang.org`; on Windows it also
downloads Microsoft's Build Tools installer from `aka.ms` when the C++ tools are
missing and checks its Microsoft Authenticode signature before requesting
administrator permission. Cargo then builds the dependency-free engine offline.

On macOS the script refuses older systems and a Rosetta Terminal before
fetching anything, requests `xcode-select --install`, waits for Apple's window
(`JANUS_APPLE_TOOLS_WAIT_SECONDS`, one hour by default) and then checks an
actual C link. It does not install Homebrew, use sudo or upgrade the system. On
a Mac you reach only over SSH, install Apple's tools from Apple's developer
downloads first. The default path is `~/.local/bin/janus`; `--prefix`,
`JANUS_INSTALL_PREFIX`, `DESTDIR` and `CARGO_TARGET_DIR` work as with
`scripts/build/install.sh`.

No model, Python, CMake, GUI, GPU driver or OpenCL helper is required for
Classical play. Neural model files and their licences are separate; see
[NETWORKS.md](NETWORKS.md). The optional BT4 helper has separate prerequisites
below. PGO is an optional, model-dependent performance workflow, not first setup.
The result is a local executable and installation manifest, not a signed or
notarized application bundle or a portable multi-architecture archive.

## CPU tiers and `RUSTFLAGS`

The NNUE evaluators have one scalar reference backend and SIMD backends selected
at compile time. A build is therefore *for* a tier, and a vector-tier binary
stops with an illegal instruction before `main` on a CPU that lacks the tier;
there is no runtime fallback.

| Tier | `RUSTFLAGS` | Backend reported by `janus --version` |
|---|---|---|
| `scalar` | `-C target-feature=+popcnt` (what `.cargo/config.toml` already sets) | `scalar` |
| `avx2` | `-C target-cpu=x86-64-v3 -C target-feature=+popcnt` | `avx2` |
| `avx512-novnni` | `-C target-cpu=x86-64-v4 -C target-feature=+popcnt` | `avx512` |
| `avx512` | `-C target-cpu=x86-64-v4 -C target-feature=+avx512vnni,+popcnt` | `avx512-vnni` |

Use the tier in the first column with `scripts/build/install.sh --backend` or
when choosing a release archive. The `NNUE backend` line in `janus --version`
identifies the compiled backend. The fastest-tier line and the UCI upgrade
advisory name both the archive tier and its backend. For example, an
`avx512-novnni` build on a VNNI host reports its own backend as `avx512`
and recommends `avx512 (NNUE backend: avx512-vnni)`. The installer verifies
the compiled backend against the requested tier.

**The `RUSTFLAGS` pitfall.** `.cargo/config.toml` enables `+popcnt` for every
x86-64 build. Setting the `RUSTFLAGS` environment variable *replaces* those
configured flags instead of adding to them, so a custom build must repeat
`-C target-feature=+popcnt`, as the table does. Leaving it out compiles a binary
that is neither the portable tier nor a tested one.

To pick the fastest tier the build machine supports, source the helper and ask
it:

```sh
. scripts/backend_tier.sh
tier=$(janus_detect_backend_tier)            # avx512, avx512-novnni, avx2 or scalar
RUSTFLAGS="$(janus_tier_rustflags "$tier")" cargo build --release --locked -p janus-uci
```

Detection reads `/proc/cpuinfo` on Linux and `sysctl` on Intel macOS.
Every non-x86-64 CPU uses `scalar`. Prefer `scripts/build/install.sh`, which wraps the same steps, builds
the vector tiers into `target/tier-<tier>/` (the `scalar` tier uses `target/`), replaces any inherited
`RUSTFLAGS` with the tier's and unsets `CARGO_ENCODED_RUSTFLAGS` and `RUSTUP_TOOLCHAIN` first.

## Build routes

| Route | Command | Notes |
|---|---|---|
| Cargo | `cargo build --release --locked -p janus-uci` | Portable tier; binary at `target/release/janus` (`janus.exe` on Windows) |
| Install scripts | `bash install-linux.sh`, `bash install-macos.sh`, `install-windows.cmd` | Get the build tools and pinned Rust, then build, install and check; see [Install scripts](#install-scripts-for-a-bare-machine) |
| Install script | `bash scripts/build/install.sh [--prefix PATH] [--backend TIER] [--features cnn,bt4] [--gpu-helper auto\|off\|require]` | Linux and macOS; `--uninstall` removes what the install manifest lists; honours `DESTDIR` for packaging |
| Make | `make EXE=dist/janus-ob` | One offline, locked release build for OpenBench-style clients, copied to `EXE` (`.exe` appended for a Windows build unless `EXE` ends in it); honours `CARGO_TARGET_DIR`, `RUSTFLAGS` and `TARGET`. `EVALFILE` records a runtime default model path. `TIER=scalar\|avx2\|avx512-novnni\|avx512\|auto` applies that tier's flags (replacing `RUSTFLAGS`) and, for a native build on a host that can run the tier, refuses to copy a binary that reports another backend (otherwise it prints a note and copies the binary unverified); `make test`, `make bench` and `make install` (`PREFIX`, `DESTDIR`) are the other targets |

`mcts` is the default feature of both engine crates. Default binaries and
release archives offer Classical, the NNUE families and MCTS.
`--no-default-features` builds the portable alpha-beta configuration.

| Cargo feature on `janus-uci` | Adds |
|---|---|
| `cnn` | CRTK `LC0J` CNN with MCTS |
| `bt4` | CRTK `BT4J` v2 on CPU with MCTS |
| `gpu` | BT4 with the OpenCL helper client, including `bt4` and MCTS |

Pass a comma-separated list to Cargo or to a source installer.

```bash
cargo build --release --locked -p janus-uci --features cnn,bt4
bash install-linux.sh --features cnn,gpu
bash install-macos.sh --features cnn,bt4
```

On Windows use `install-windows.cmd -Features "cnn,bt4"`. The macOS and
Windows installers can compile the GPU client. The bundled helper build
requires Linux. The Linux release builder also accepts `--features=cnn,bt4` or another combination
for custom packages. Build the matching helper separately for GPU packages.

### Termux (Android arm64), untested

This route is **untested**. No CI job builds or runs Janus on Android, and the
steps below have not been run; they apply the Cargo route above to Termux's
`aarch64-linux-android` toolchain.

```sh
pkg install rust git
cargo build --release --locked -p janus-uci      # from a source checkout
```

The binary is `target/release/janus`.

- Janus needs Rust 1.75 or newer. Termux's `rust` package is not managed by
  rustup, so the pin in `rust-toolchain.toml` does not apply; check
  `rustc --version`.
- arm64 builds only the scalar NNUE tier, because there is no NEON backend, and
  `.cargo/config.toml` sets its flags for x86-64 only. Use Cargo directly rather
  than `install-linux.sh`, which is written for glibc Linux.
- Rust reports Android as `target_os = "android"`, not `"linux"`, so the two
  places that check for Linux take their fallback paths. The `Hash` option is
  not checked against free memory (only the allocator limits the table), and a
  model file is opened without the non-blocking flag that stops a path replaced
  by a FIFO from blocking the open.
- Opt-in `bt4` uses CPU inference on this route.

## The OpenCL helper

BT4 networks can run their GPU work in a separate `janus-bt4-opencl` process.
It is optional: without it, BT4 uses the CPU path, and no other evaluator uses
a GPU. The helper is not part of the Cargo build and is not in the release
archives.

```sh
bash native/opencl/build.sh [OUTPUT_DIR]          # default: target/release
```

It needs a C++17 compiler (`CXX`, default `c++`), the OpenCL headers, and an
OpenCL loader to link against; running it on a device additionally needs that
vendor's ICD and driver. `scripts/build/install.sh --gpu-helper auto` builds it when
the headers are present, and `--gpu-helper require` fails the install if they
are not.

The build script supports Linux only: it links with `-lOpenCL` and the source
includes `CL/cl.h`. macOS links OpenCL as a framework and Windows needs an
`OpenCL.lib` import library, so building the helper on either is unsupported and
unverified, and no test builds it there. Without the helper, BT4 uses the CPU
path.

At run time the engine looks for the helper beside its own executable
(`janus-bt4-opencl`, or `janus-bt4-opencl.exe` on Windows). The environment
variable `JANUS_BT4_OPENCL_HELPER` overrides that with an absolute path; empty
and relative values are errors; there is no `PATH` search. See
[native/opencl/README.md](../native/opencl/README.md) for the protocol and the
hardware status, which is the authority on which vendors have been validated.

## Which CI job verifies what

The workflows are `.github/workflows/ci.yml` and `release.yml`.

| Platform | CI job | What it covers |
|---|---|---|
| Linux x86-64 | `lint`, `shell`, `python`, `python-tests`, `test`, `msrv`, `syzygy`, `perft`, `clock`, `protocol`, `simd`, `floor` | format, Clippy, docs; ShellCheck over the shell scripts; Ruff over the Python scripts; the shipped scripts' unit tests on Python 3.10 and 3.14; tests, the bench signature and node total, and the install script; Rust 1.75; real pinned-subset Syzygy WDL, DTZ and root filtering; release perft; clock safety and whole games driven the way lichess-bot drives an engine; the UCI protocol (handshake and options, a ponder move on every deep line, every reported line playable, a seeded fuzz session); SIMD kernel tests and exact search parity for `avx2`, `avx512-novnni` and `avx512`, using Intel SDE for tiers the host cannot run; the CPU floors: the portable and `avx2` builds' `bench` on an emulated Nehalem and Haswell, and a fault on the CPU before each |
| Linux aarch64 | `test` (`ubuntu-24.04-arm`) | tests, release build, bench signature and node total, the install script; the release workflow builds an optional `linux-aarch64` archive separately |
| Windows x86-64 | `test`, `clock` | tests, bench signature and node total; clock safety and the lichess-bot-style game flow; release archives come from the `windows` release job |
| macOS Apple silicon and Intel | `test` (`macos-latest`, `macos-15-intel`), `clock` (`macos-latest`) | tests, bench signature and node total, the install script; clock safety and the lichess-bot-style game flow on Apple silicon; release archives come from the `macos` release job |

The release workflow (`release.yml`) builds every tier, packages reproducible
archives with a `SHA256SUMS.txt`, runs `scripts/release_smoke.py` on each
archive on its own operating system, and drafts the release with build
provenance attestations.

## Static checks

The pinned Rust toolchain includes rustfmt and Clippy. From the source root:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings -D missing-docs
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items --locked
cargo test --workspace --locked
```

CI also pins ShellCheck 0.11.0 (`git ls-files -z '*.sh' | xargs -0 shellcheck`)
and Ruff 0.17.0 (`ruff check scripts/ tools/`). The rules are recorded in `ruff.toml`;
keep any necessary exclusions local, with a reason.
