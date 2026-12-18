# Build and install

Run these commands from the repository root. Paths and prerequisites are in
the [build guide](../../docs/BUILDING.md).

| Entry point | Purpose |
|---|---|
| [`install-linux.sh`](../../install-linux.sh), [`install-macos.sh`](../../install-macos.sh), [`install-windows.cmd`](../../install-windows.cmd) | One installer per system, run from the repository root: get the C build tools and pinned Rust, build, install and check. [`installer_common.sh`](installer_common.sh) holds the shared steps. |
| [`install.sh`](install.sh) | `bash scripts/build/install.sh --gpu-helper off`: build/install with an existing Rust toolchain and C linker. Accepts `--prefix PATH`, backend selection, staged packaging and `--uninstall`. |
| [`build_release_linux.sh`](build_release_linux.sh) | Build release CPU tiers from an exported tree in the glibc 2.28 container. `--print-plan` shows the commands; requires Docker. |

The Linux and macOS installers default to `~/.local/bin/janus`, the Windows one to
`%LOCALAPPDATA%\Programs\Janus\janus.exe`; Classical play needs no model.
The shared backend selector and Python build helpers remain in `scripts/`.
Older history records the former `scripts/<entry-point>.sh` paths; these four
implementations now live here.
