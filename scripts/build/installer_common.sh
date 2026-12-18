#!/usr/bin/env bash
# Shared by install-linux.sh and install-macos.sh. Source it; do not run it.
#
# Every Janus installer prints the same kind of text (install-windows.ps1 uses
# the same words from PowerShell): a title, five numbered steps, indented
# "doing", "ok", "note", "warn" and "error" lines, and a closing SUCCESS or
# FAILED block that says what happened and what to do next. Keep the wording
# in step with install-windows.ps1, and the five step titles identical.
#
# Compatible with macOS's /bin/bash 3.2: no associative arrays, no mapfile.

INSTALLER_TOTAL_STEPS=5
INSTALLER_STEP=0
INSTALLER_STEP_TITLE=
INSTALLER_ERROR_SHOWN=0
INSTALLER_DONE=0
INSTALLER_INSTALLED=
INSTALLER_COMMAND=
INSTALLER_WORK=
INSTALLER_STARTED=$SECONDS

# The seconds since the installer began, as "42s" or "3m 07s".
installer_elapsed() {
    local total=$((SECONDS - INSTALLER_STARTED))
    if ((total >= 60)); then
        printf '%dm %02ds' $((total / 60)) $((total % 60))
    else
        printf '%ds' "$total"
    fi
}

installer_step() {
    INSTALLER_STEP=$((INSTALLER_STEP + 1))
    INSTALLER_STEP_TITLE=$1
    printf '\n[%d/%d] %s\n' "$INSTALLER_STEP" "$INSTALLER_TOTAL_STEPS" "$1"
}
installer_doing() { printf '      doing: %s\n' "$*"; }
installer_ok() { printf '      ok:    %s\n' "$*"; }
installer_note() { printf '      note:  %s\n' "$*"; }
installer_warn() { printf '      warn:  %s\n' "$*" >&2; }

# installer_die CODE MESSAGE [HINT...]: report why the installer stopped, with
# what the user can do about it, and exit. The EXIT trap prints the FAILED block.
installer_die() {
    local code=$1 hint
    shift
    printf '      error: %s\n' "$1" >&2
    shift
    for hint in "$@"; do
        printf '      hint:  %s\n' "$hint" >&2
    done
    INSTALLER_ERROR_SHOWN=1
    exit "$code"
}

# The closing block of a run that did not finish. It runs from the EXIT trap,
# so an unexpected failure under `set -e` is reported too.
installer_on_exit() {
    local code=$?
    trap - EXIT
    [[ -z $INSTALLER_WORK ]] || rm -rf -- "$INSTALLER_WORK"
    if ((INSTALLER_DONE == 1 || code == 0)); then
        return 0
    fi
    if ((INSTALLER_ERROR_SHOWN == 0)); then
        printf '      error: this step stopped unexpectedly (exit status %d); the lines above show why.\n' \
            "$code" >&2
    fi
    if [[ -n $INSTALLER_INSTALLED ]]; then
        printf '\nFAILED: Janus was copied to %s but did not pass its self-check.\n' \
            "$INSTALLER_INSTALLED" >&2
    else
        printf '\nFAILED: Janus was NOT installed.\n' >&2
    fi
    if ((INSTALLER_STEP > 0)); then
        printf '  It stopped at step %d of %d: %s.\n' \
            "$INSTALLER_STEP" "$INSTALLER_TOTAL_STEPS" "$INSTALLER_STEP_TITLE" >&2
    fi
    printf '  Nothing that was already set up is undone, so after fixing the problem above\n' >&2
    printf '  you can run the same command again and it continues from there:\n' >&2
    printf '    %s\n' "$INSTALLER_COMMAND" >&2
    printf '  Time spent: %s.\n' "$(installer_elapsed)" >&2
}

# installer_begin TITLE COMMAND: print the title and arm the closing block.
# COMMAND is what a user types to run this installer again.
installer_begin() {
    INSTALLER_COMMAND=$2
    INSTALLER_WORK=$(mktemp -d "${TMPDIR:-/tmp}/janus-install.XXXXXX") || {
        printf 'error: cannot create a temporary directory under %s\n' "${TMPDIR:-/tmp}" >&2
        exit 1
    }
    trap installer_on_exit EXIT
    printf '%s\n' "$1"
}

# installer_success BINARY BIN_DIR UNINSTALL_COMMAND: the closing block of a
# run that finished.
installer_success() {
    local binary=$1 bin_dir=$2 uninstall_command=$3
    INSTALLER_DONE=1
    printf '\nSUCCESS: Janus is installed and passed its self-check.\n'
    printf '  Engine file:  %s\n' "$binary"
    printf '  Next:         add that file as a UCI engine in your chess program.\n'
    printf '  Try it now:   %s   (type uci, then quit)\n' "$binary"
    case ":${PATH:-}:" in
        *":$bin_dir:"*) ;;
        *)
            printf '  Terminal:     to type just "janus", add this line to your shell profile:\n'
            printf '%s\n' "                export PATH=\"$bin_dir:\$PATH\""
            ;;
    esac
    printf '  Uninstall:    %s\n' "$uninstall_command"
    printf '  Finished in %s.\n' "$(installer_elapsed)"
}

# installer_uninstall_success PREFIX: the closing block of a finished removal.
installer_uninstall_success() {
    INSTALLER_DONE=1
    printf '\nSUCCESS: Janus was removed from %s.\n' "$1"
    printf '  Your chess programs may still list it; remove it there too.\n'
    printf '  The C tools and Rust that the installer added are left in place.\n'
    printf '  Finished in %s.\n' "$(installer_elapsed)"
}

# Free megabytes on the filesystem holding a directory, or nothing when unknown.
installer_free_mb() {
    local dir=$1 available
    available=$(df -Pk "$dir" 2>/dev/null | { read -r _; read -r _ _ _ kb _; printf '%s' "${kb:-}"; })
    [[ $available =~ ^[0-9]+$ ]] || return 0
    printf '%d' $((available / 1024))
}

# installer_download URL DESTINATION: fetch over HTTPS to a file, so a failed
# or partial transfer is never executed. Returns 127 when no downloader exists.
installer_download() {
    local url=$1 destination=$2
    if command -v curl >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 --fail --show-error --silent --location \
            --connect-timeout 30 --max-time 300 "$url" -o "$destination"
    elif command -v wget >/dev/null 2>&1; then
        wget --https-only --quiet --tries=3 --timeout=30 -O "$destination" "$url"
    else
        return 127
    fi
}

# The exact Rust version the repository pins, or nothing.
installer_rust_pin() {
    sed -n 's/^channel *= *"\([0-9][0-9.]*\)"$/\1/p' "$1/rust-toolchain.toml"
}

# installer_setup_rust JANUS_DIR HOST_TRIPLE: make the pinned toolchain usable
# in this process. Sets CARGO_BIN and RUSTC_BIN and puts the toolchain first on
# PATH. Rust comes from the official rustup; shell profiles and existing
# default toolchains are left alone.
installer_setup_rust() {
    local janus_dir=$1 host=$2 pin toolchain installed need component
    pin=$(installer_rust_pin "$janus_dir")
    [[ $pin =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] \
        || installer_die 2 "rust-toolchain.toml does not pin one exact Rust version." \
            "Download Janus again from https://github.com/LenniAConrad/janus"
    toolchain="$pin-$host"
    CARGO_HOME=${CARGO_HOME:-${HOME:?HOME is required}/.cargo}
    [[ $CARGO_HOME == /* ]] || CARGO_HOME="$PWD/$CARGO_HOME"
    export CARGO_HOME
    # First-run PATH takes effect now; no profile edits.
    PATH="$CARGO_HOME/bin:$PATH"
    export PATH
    if command -v rustup >/dev/null 2>&1; then
        installer_ok "rustup is already installed: $(command -v rustup)"
    else
        installer_doing "downloading the official Rust installer (rustup) from https://sh.rustup.rs"
        installer_download https://sh.rustup.rs "$INSTALLER_WORK/rustup-init.sh" \
            || installer_die 1 "could not download rustup from https://sh.rustup.rs." \
                "Check your internet connection (and any proxy or firewall), then run the same command again."
        installer_doing "installing rustup into $CARGO_HOME (your shell profile is not changed)"
        sh "$INSTALLER_WORK/rustup-init.sh" -y --no-modify-path --profile minimal \
            --default-toolchain none --default-host "$host" \
            || installer_die 1 "the rustup installer failed; its messages are above." \
                "Run the same command again; it is safe to repeat."
    fi
    command -v rustup >/dev/null 2>&1 \
        || installer_die 1 "rustup installed but is not usable ($CARGO_HOME/bin/rustup is missing)."
    # Installing an already complete pin still syncs the download service, so
    # ask local component metadata first: a repeat run then works offline.
    installed=$(rustup component list --installed --toolchain "$toolchain" 2>/dev/null || true)
    need=0
    for component in cargo rustc rust-std; do
        grep -qxF "$component-$host" <<< "$installed" || need=1
    done
    if ((need)); then
        installer_doing "installing Rust $pin for $host (a download of a few hundred MB)"
        rustup toolchain install "$toolchain" --profile minimal --no-self-update \
            || installer_die 1 "could not install Rust $pin." \
                "Check your internet connection (static.rust-lang.org must be reachable), then run the same command again."
    else
        installer_ok "Rust $pin for $host is already installed; nothing to download"
    fi
    # Direct toolchain binaries keep the pin even with an inherited override.
    CARGO_BIN=$(rustup which --toolchain "$toolchain" cargo)
    RUSTC_BIN=$(rustup which --toolchain "$toolchain" rustc)
    [[ -x $CARGO_BIN && -x $RUSTC_BIN ]] \
        || installer_die 1 "the Rust $pin toolchain is missing cargo or rustc."
    [[ $("$RUSTC_BIN" --version) == "rustc $pin "* ]] \
        || installer_die 1 "rustc does not report version $pin, which this checkout pins."
    [[ $("$RUSTC_BIN" -vV | sed -n 's/^host: //p') == "$host" ]] \
        || installer_die 1 "rustc does not build for $host, this computer's native target."
    PATH="$(dirname -- "$CARGO_BIN"):$PATH"
    export PATH
    # Cargo's RUSTC override takes precedence over PATH and build.rustc.
    # Build with the compiler whose version and native host we just checked.
    export RUSTC="$RUSTC_BIN"
    unset RUSTUP_TOOLCHAIN CARGO_BUILD_TARGET CARGO_ENCODED_RUSTFLAGS
    export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-4}
    installer_ok "Rust $pin ready: $CARGO_BIN"
}

# installer_build JANUS_DIR PREFIX BACKEND FEATURES: build and install with the normal
# installer, which owns tier selection, the manifest and --uninstall.
installer_build() {
    local janus_dir=$1 prefix=$2 backend=$3 features=$4
    local feature_args=()
    [[ -z $features ]] || feature_args=(--features "$features")
    installer_doing "building the optimised engine for this computer (usually 1 to 5 minutes)"
    bash "$janus_dir/scripts/build/install.sh" --backend "$backend" \
        --prefix "$prefix" ${feature_args[@]+"${feature_args[@]}"} \
        || installer_die 1 "the build did not finish; its messages are above." \
            "Run the same command again; if it fails the same way, report it at https://github.com/LenniAConrad/janus/issues with those messages."
}

# Run one direct engine child with explicit input and output files. Bash 3.2
# can wait for the child but has no timed wait, and macOS has no GNU timeout.
installer_run_engine_check() {
    local input=$1 output=$2 label=$3 child deadline status=0
    shift 3
    "$@" <"$input" >"$output" &
    child=$!
    deadline=$((SECONDS + 10))
    while kill -0 "$child" 2>/dev/null; do
        if ((SECONDS >= deadline)); then
            kill -KILL "$child" 2>/dev/null || true
            wait "$child" 2>/dev/null || true
            installer_die 1 "the installed engine $label timed out after 10 seconds."
        fi
        sleep 0.1
    done
    wait "$child" || status=$?
    if ((status != 0)); then
        installer_die 1 "the installed engine $label failed (exit status $status)."
    fi
}

# installer_verify BINARY: run the installed engine as a chess program would.
installer_verify() {
    local binary=$1 line input="$INSTALLER_WORK/uci.in" output="$INSTALLER_WORK/engine.out"
    [[ -x $binary ]] || installer_die 1 "the engine file is missing after the build: $binary"
    installer_run_engine_check /dev/null "$output" --version "$binary" --version
    while IFS= read -r line; do
        installer_note "$line"
    done < "$output"
    printf 'uci\nisready\nquit\n' > "$input"
    installer_run_engine_check "$input" "$output" 'UCI handshake' "$binary"
    grep -qx 'uciok' "$output" \
        || installer_die 1 "the installed engine did not answer 'uciok' to 'uci'."
    grep -qx 'readyok' "$output" \
        || installer_die 1 "the installed engine did not answer 'readyok' to 'isready'."
    installer_ok "the engine answered the UCI handshake (uciok and readyok)"
}
