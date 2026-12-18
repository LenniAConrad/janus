#!/usr/bin/env bash
# Install Janus on macOS from a downloaded copy of this repository, on a Mac
# that has nothing set up yet: it asks macOS for Apple's Command Line Tools
# (the C compiler and linker) and installs Rust 1.97.1 (through rustup) if they
# are missing, builds Janus, installs it and checks it. Open Terminal, go to
# this folder and run:
#
#   bash install-macos.sh
#
# See --help for options. The build itself is scripts/build/install.sh.
# Compatible with macOS's /bin/bash 3.2; no Homebrew, sudo or shell-profile edits.

set -Eeuo pipefail
export LC_ALL=C TZ=UTC

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
JANUS_DIR=$SCRIPT_DIR
for needed in rust-toolchain.toml scripts/backend_tier.sh scripts/build/install.sh \
    scripts/build/installer_common.sh; do
    if [[ ! -f $JANUS_DIR/$needed ]]; then
        printf 'install-macos.sh: %s is missing next to this script.\n' "$needed" >&2
        printf 'Download all of Janus from https://github.com/LenniAConrad/janus (Code, then Download ZIP),\n' >&2
        printf 'unzip it, and run install-macos.sh from inside the unzipped folder.\n' >&2
        exit 2
    fi
done
# shellcheck source=scripts/build/installer_common.sh
source "$JANUS_DIR/scripts/build/installer_common.sh"

usage() {
    printf '%s\n' \
        'Usage: bash install-macos.sh [--prefix PATH] [--backend TIER] [--features LIST]' \
        '       bash install-macos.sh --uninstall [--prefix PATH]' \
        '' \
        'Install Janus on this Mac, getting whatever is missing first: Apple'"'"'s' \
        'Command Line Tools (macOS opens an install window; click Install and' \
        'accept the licence, and this script carries on by itself) and Rust 1.97.1' \
        '(through the official rustup, into ~/.cargo). It then builds Janus and' \
        'installs it to ~/.local/bin/janus. Nothing needs installing first, and it' \
        'is safe to run again. Shell profiles are not changed.' \
        '' \
        'Options:' \
        '  --prefix PATH    Install under PATH instead of ~/.local (spaces are fine)' \
        '  --backend TIER   auto (default), avx512, avx512-novnni, avx2 or scalar' \
        '  --features LIST  Enable comma-separated cnn, bt4, gpu features' \
        '  --uninstall      Remove a Janus this installer put under the prefix' \
        '  -h, --help       Show this help' \
        '' \
        'Environment: JANUS_APPLE_TOOLS_WAIT_SECONDS (default 3600) bounds how long' \
        'to wait for Apple'"'"'s installer window.'
}

PREFIX=${JANUS_INSTALL_PREFIX:-${HOME:-}/.local}
BACKEND=auto
FEATURES=
UNINSTALL=0
PREFIX_GIVEN=0
# What to type to run this installer again, and to undo it, in the messages.
RERUN_COMMAND='bash install-macos.sh'
for argument in "$@"; do
    RERUN_COMMAND+=" $(printf '%q' "$argument")"
done
UNINSTALL_COMMAND='bash install-macos.sh --uninstall'
while (($#)); do
    case $1 in
        --features)
            if (($# < 2)) || [[ ! $2 =~ ^(cnn|bt4|gpu)(,(cnn|bt4|gpu))*$ ]]; then
                printf '%s: --features expects a comma-separated list of cnn, bt4, gpu\n' "$0" >&2
                exit 2
            fi
            FEATURES=$2
            shift 2
            ;;
        --prefix | --backend)
            if (($# < 2)) || [[ -z $2 ]]; then
                printf 'install-macos.sh: %s needs a nonempty value (see --help)\n' "$1" >&2
                exit 2
            fi
            if [[ $1 == --prefix ]]; then
                PREFIX=$2
                PREFIX_GIVEN=1
                UNINSTALL_COMMAND+=" --prefix $(printf '%q' "$2")"
            else
                case $2 in
                    auto | scalar | avx2 | avx512-novnni | avx512) BACKEND=$2 ;;
                    *)
                        printf 'install-macos.sh: unknown backend: %s (use auto, avx512, avx512-novnni, avx2 or scalar)\n' "$2" >&2
                        exit 2
                        ;;
                esac
            fi
            shift 2
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            printf 'install-macos.sh: unknown option: %s (see --help)\n' "$1" >&2
            exit 2
            ;;
    esac
done
# A prefix from JANUS_INSTALL_PREFIX is named too, so both commands also work
# in a terminal where the variable is not set.
if ((PREFIX_GIVEN == 0)) && [[ -n ${JANUS_INSTALL_PREFIX:-} ]]; then
    RERUN_COMMAND+=" --prefix $(printf '%q' "$PREFIX")"
    UNINSTALL_COMMAND+=" --prefix $(printf '%q' "$PREFIX")"
fi

# Succeeds when Apple's selected developer directory has a macOS SDK and clang;
# sets SDK and CLANG, and leaves what xcrun printed to stderr in XCRUN_ERRORS.
apple_tools_ready() {
    SDK=
    CLANG=
    XCRUN_ERRORS="$INSTALLER_WORK/xcrun-errors.txt"
    : > "$XCRUN_ERRORS"
    if xcode-select -p >/dev/null 2>&1; then
        SDK=$(xcrun --sdk macosx --show-sdk-path 2>>"$XCRUN_ERRORS" || true)
        CLANG=$(xcrun --sdk macosx --find clang 2>>"$XCRUN_ERRORS" || true)
    fi
    [[ -d $SDK && -x $CLANG ]]
}

if ((UNINSTALL)); then
    INSTALLER_TOTAL_STEPS=1
    installer_begin 'Janus uninstaller for macOS' "$RERUN_COMMAND"
    installer_step 'Remove Janus'
    installer_doing "removing what the installer put under $PREFIX"
    bash "$JANUS_DIR/scripts/build/install.sh" --uninstall --prefix "$PREFIX" \
        || installer_die 1 "nothing was removed." \
            "Pass the same --prefix you installed with; with the default prefix it is ~/.local."
    installer_ok "removed"
    installer_uninstall_success "$PREFIX"
    exit 0
fi

PIN=$(installer_rust_pin "$JANUS_DIR")
installer_begin 'Janus installer for macOS' "$RERUN_COMMAND"
printf 'This will check this Mac, get Apple'"'"'s Command Line Tools and Rust %s if they are\n' "$PIN"
printf 'missing, build Janus, and install it to %s/bin/janus. Nothing needs installing first.\n' \
    "$PREFIX"

# ---------------------------------------------------------------- 1. computer
installer_step 'Check this computer'
[[ $(uname -s) == Darwin ]] \
    || installer_die 2 "this installer is for macOS; this computer runs $(uname -s)." \
        "On Linux run: bash install-linux.sh" \
        "On Windows double-click install-windows.cmd"
MACHINE=$(uname -m)
case $MACHINE in
    arm64) HOST=aarch64-apple-darwin ;;
    x86_64)
        [[ $(sysctl -in sysctl.proc_translated 2>/dev/null || true) != 1 ]] \
            || installer_die 2 "this Terminal is running under Rosetta, which would build an Intel engine on an Apple-silicon Mac." \
                "Open a native Terminal (Get Info on Terminal.app, untick 'Open using Rosetta') and run the same command again."
        HOST=x86_64-apple-darwin
        ;;
    *) installer_die 2 "unsupported processor: $MACHINE." \
        "Janus builds on Apple silicon (arm64) and Intel (x86_64) Macs." ;;
esac
MAC_VERSION=$(sw_vers -productVersion)
[[ $MAC_VERSION =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]] \
    || installer_die 2 "unrecognized macOS version: $MAC_VERSION"
IFS=. read -r MAC_MAJOR MAC_MINOR _ <<< "$MAC_VERSION"
# Floors reported by the pinned rustc's --print deployment-target for each host.
if [[ $MACHINE == arm64 ]]; then
    ((MAC_MAJOR >= 11)) \
        || installer_die 2 "Apple silicon needs macOS 11 or newer; this Mac runs macOS $MAC_VERSION." \
            "Update macOS in System Settings, then run the same command again."
else
    ((MAC_MAJOR > 10 || (MAC_MAJOR == 10 && MAC_MINOR >= 12))) \
        || installer_die 2 "Intel builds need macOS 10.12 or newer; this Mac runs macOS $MAC_VERSION." \
            "Update macOS in System Settings, then run the same command again."
fi
installer_ok "macOS $MAC_VERSION, $MACHINE (build target $HOST)"
FREE_MB=$(installer_free_mb "$HOME")
if [[ -n $FREE_MB ]]; then
    if ((FREE_MB < 2048)); then
        installer_die 2 "only $FREE_MB MB are free where Rust is installed ($HOME); about 2048 MB are needed." \
            "Free some disk space, then run the same command again."
    fi
    installer_ok "free disk space: $FREE_MB MB"
fi

# ----------------------------------------------------------------- 2. tools
installer_step 'Install build tools'
if apple_tools_ready; then
    installer_ok "Apple Command Line Tools are installed"
else
    # xcrun refuses to run for a selected Xcode whose licence nobody accepted,
    # and no install window accepts it, so waiting for one cannot help.
    LICENCE_MESSAGE=$(grep -i -m 1 'licen[cs]e' "$XCRUN_ERRORS" || true)
    if [[ -n $LICENCE_MESSAGE ]]; then
        installer_die 1 "Apple's tools refuse to run until the Xcode licence is accepted; xcrun said: $LICENCE_MESSAGE" \
            "Run: sudo xcodebuild -license accept" \
            "Then rerun this same command."
    fi
    installer_note "Apple's Command Line Tools (the C compiler and linker) are not installed"
    installer_doing "asking macOS to install them"
    installer_note "a window named 'Install Command Line Developer Tools' should open: click Install and accept the licence"
    xcode-select --install > /dev/null 2>&1 || true
    WAIT_LIMIT=${JANUS_APPLE_TOOLS_WAIT_SECONDS:-3600}
    POLL=${JANUS_APPLE_TOOLS_POLL_SECONDS:-5}
    [[ $WAIT_LIMIT =~ ^[0-9]+$ ]] || WAIT_LIMIT=3600
    WAITED_FROM=$SECONDS
    NEXT_REPORT=60
    installer_doing "waiting for Apple's installer to finish (this script carries on by itself)"
    until apple_tools_ready; do
        WAITED=$((SECONDS - WAITED_FROM))
        if ((WAITED >= WAIT_LIMIT)); then
            installer_die 3 "Apple's tools were not installed within $((WAIT_LIMIT / 60)) minutes." \
                "Finish Apple's installation window if it is still open, then rerun this same command." \
                "No window? On a Mac you reach only over SSH, install the Command Line Tools from https://developer.apple.com/download/all/ or select a full Xcode with xcode-select, then rerun this same command."
        fi
        if ((WAITED >= NEXT_REPORT)); then
            installer_note "still waiting for Apple's installer ($((WAITED / 60)) min so far)"
            NEXT_REPORT=$((NEXT_REPORT + 60))
        fi
        sleep "$POLL"
    done
    installer_ok "Apple Command Line Tools are now installed"
fi
printf 'int main(void) { return 0; }\n' > "$INSTALLER_WORK/link.c"
"$CLANG" -arch "$MACHINE" -isysroot "$SDK" "$INSTALLER_WORK/link.c" -o "$INSTALLER_WORK/link" \
    || installer_die 1 "Apple's compiler, linker or SDK failed a test build." \
        "If a message above mentions the Xcode licence, run: sudo xcodebuild -license accept" \
        "Otherwise resolve the message above, then rerun this same command."
installer_ok "Apple compiler and linker work (SDK: $SDK)"

# ------------------------------------------------------------------ 3. rust
installer_step "Install Rust $PIN"
installer_setup_rust "$JANUS_DIR" "$HOST"

# ----------------------------------------------------------------- 4. build
installer_step 'Build and install Janus'
installer_build "$JANUS_DIR" "$PREFIX" "$BACKEND" "$FEATURES"
BINARY="${DESTDIR:-}$PREFIX/bin/janus"
[[ $BINARY == /* ]] || BINARY="$PWD/$BINARY"
installer_ok "installed $BINARY"
INSTALLER_INSTALLED=$BINARY

# ---------------------------------------------------------------- 5. verify
installer_step 'Check the installed engine'
installer_verify "$BINARY"

installer_success "$BINARY" "$(dirname -- "$BINARY")" "$UNINSTALL_COMMAND"
