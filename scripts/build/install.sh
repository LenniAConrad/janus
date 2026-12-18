#!/usr/bin/env bash
# Build and install the Janus UCI command into a user-selected prefix.

set -Eeuo pipefail

export LC_ALL=C
export TZ=UTC

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
JANUS_DIR=$(cd -- "$SCRIPT_DIR/../.." && pwd -P)
PREFIX=${JANUS_INSTALL_PREFIX:-${HOME:?HOME is required}/.local}
GPU_HELPER=
FEATURES=
BACKEND=auto
UNINSTALL=0
# Where the files land is DESTDIR followed by the prefix, so a package build
# can stage an install without writing to the prefix itself.
DESTDIR=${DESTDIR:-}
# Every installed file, one prefix-relative path per line, and every directory
# the install created, as `dir:` and its path; `--uninstall` removes exactly
# these, a directory only once it is empty.
MANIFEST=share/janus/install-manifest.txt
# The directories under the prefix an install writes into, each after its
# parent. Only those absent before the install count as its own.
INSTALL_DIRS=(bin share share/doc share/doc/janus share/janus)
# The documents installed next to the binary, each from the checkout's root.
DOC_FILES=(LICENSE.txt README.md ACKNOWLEDGEMENTS.md)
# Every file an install can write. A manifest may name only these and
# INSTALL_DIRS, so an edited one cannot make --uninstall remove anything else
# under the prefix, such as bin/python3 in /usr/local.
INSTALL_FILES=(bin/janus bin/janus-bt4-opencl)
for doc in "${DOC_FILES[@]}"; do
    INSTALL_FILES+=("share/doc/janus/$doc")
done

# shellcheck source=scripts/backend_tier.sh
source "$SCRIPT_DIR/../backend_tier.sh"

usage() {
    printf '%s\n' \
        "Usage: scripts/build/install.sh [--prefix PATH] [--gpu-helper auto|off|require]" \
        "                          [--backend auto|avx512|avx512-novnni|avx2|scalar] [--features LIST]" \
        "       scripts/build/install.sh --uninstall [--prefix PATH]" \
        "" \
        "Build Janus with the repository's pinned Rust toolchain and install:" \
        "  PREFIX/bin/janus" \
        "  PREFIX/share/doc/janus/   licence, README and acknowledgements" \
        "  PREFIX/$MANIFEST" \
        "" \
        "The default prefix is \$JANUS_INSTALL_PREFIX, or \$HOME/.local when the" \
        "variable is unset. A nonempty \$DESTDIR is prepended to an absolute" \
        "prefix, for staging a package. Request the GPU feature to build the helper" \
        "when OpenCL build prerequisites are available." \
        "--uninstall removes exactly the files the manifest lists, then the" \
        "manifest and, once empty, the directories the install created." \
        "" \
        "NNUE backend selection is a compile-time decision, so --backend auto" \
        "detects this host and selects AVX-512, then AVX2, then scalar. The" \
        "installed binary reports what it holds: janus --version. A vector build" \
        "is host specific and executes an illegal instruction on a CPU without" \
        "those features. --backend scalar is the portable build: an x86-64 host" \
        "needs POPCNT, and on any other architecture it is the only tier." \
        "" \
        "Options:" \
        "  --prefix PATH             Installation prefix" \
        "  --backend auto            Detect the best tier for this host (default)" \
        "  --backend TIER            Force avx512, avx512-novnni, avx2, or scalar" \
        "  --features LIST           Enable comma-separated cnn, bt4, gpu features" \
        "  --gpu-helper auto         Enable GPU and build helper when available" \
        "  --gpu-helper off          Omit the helper even when the GPU client is enabled" \
        "  --gpu-helper require      Enable GPU and fail unless the helper builds" \
        "  --uninstall               Remove a previous install from the prefix" \
        "  -h, --help                Show this help"
}

die() {
    printf 'install.sh: %s\n' "$*" >&2
    exit 2
}

while (($#)); do
    case $1 in
        --prefix)
            (($# >= 2)) || die "--prefix expects a path"
            PREFIX=$2
            shift 2
            ;;
        --features)
            (($# >= 2)) || die "--features expects cnn, bt4, or gpu"
            [[ $2 =~ ^(cnn|bt4|gpu)(,(cnn|bt4|gpu))*$ ]] || die "invalid --features list '$2'"
            FEATURES=$2
            shift 2
            ;;
        --gpu-helper)
            (($# >= 2)) || die "--gpu-helper expects auto, off, or require"
            GPU_HELPER=$2
            shift 2
            ;;
        --backend)
            (($# >= 2)) || die "--backend expects auto or a tier name"
            BACKEND=$2
            shift 2
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option '$1' (use --help)"
            ;;
    esac
done

[[ -n $PREFIX ]] || die "installation prefix must not be empty"
if [[ -n $DESTDIR && $PREFIX != /* ]]; then
    die "with DESTDIR the prefix must be absolute, not '$PREFIX'"
fi
ROOT="$DESTDIR$PREFIX"

# Succeeds when the first argument equals one of the others.
is_one_of() {
    local wanted=$1 item
    shift
    for item; do
        [[ $item == "$wanted" ]] && return 0
    done
    return 1
}

# Succeeds unless the directory holding the prefix-relative path exists and
# resolves outside the prefix: `rm` and `rmdir` follow a symlinked directory
# anywhere along the way, out of the prefix as readily as within it.
parent_inside_root() {
    local parent root
    parent=$(dirname -- "$ROOT/$1")
    [[ -d $parent ]] || return 0
    root=$(cd -P -- "$ROOT" && pwd) || return 1
    parent=$(cd -P -- "$parent" && pwd) || return 1
    [[ $parent == "$root" || $parent == "$root"/* ]]
}

# Prints the manifest's entries once all of them have been checked, so a bad
# one stops the removal before anything is gone. A file entry must be one of
# INSTALL_FILES and a directory entry one of INSTALL_DIRS, which also keeps
# absolute paths and `..` out; neither may sit in a directory that resolves
# outside the prefix. A file entry must not exist as anything but a regular
# file or symlink, which `rm -f` would refuse halfway.
manifest_entries() {
    local entry path
    [[ -f $ROOT/$MANIFEST ]] || return 0
    while IFS= read -r entry || [[ -n $entry ]]; do
        [[ -n $entry ]] || continue
        path=${entry#dir:}
        if [[ $entry == dir:* ]]; then
            is_one_of "$path" "${INSTALL_DIRS[@]}" \
                || die "refusing manifest entry '$entry': not a directory install.sh creates"
        else
            is_one_of "$path" "${INSTALL_FILES[@]}" \
                || die "refusing manifest entry '$entry': not a file install.sh writes"
        fi
        parent_inside_root "$path" \
            || die "refusing manifest entry '$entry': its directory is outside $ROOT"
        if [[ $entry != dir:* && -e $ROOT/$path && ! -f $ROOT/$path \
            && ! -L $ROOT/$path ]]; then
            die "refusing manifest entry '$entry': not a regular file or symlink"
        fi
        printf '%s\n' "$entry"
    done < "$ROOT/$MANIFEST"
}

# Removes the files the manifest lists, then the manifest, then -- each once
# empty -- the directories it records as created by the install and the
# share/janus and share/doc/janus only Janus uses. A directory that predates
# the install, or that something else still uses, stays.
remove_installed() {
    local entries entry dir
    local -a dirs=(share/janus share/doc/janus)
    entries=$(manifest_entries) || exit $?
    while IFS= read -r entry; do
        case $entry in
            "") ;;
            dir:*) dirs+=("${entry#dir:}") ;;
            *)
                rm -f -- "${ROOT:?}/$entry"
                printf 'Removed %s\n' "$ROOT/$entry"
                ;;
        esac
    done <<< "$entries"
    rm -f -- "${ROOT:?}/$MANIFEST"
    # Reverse order puts every directory before its parent.
    while IFS= read -r dir; do
        rmdir -- "$ROOT/$dir" 2>/dev/null || true
    done < <(printf '%s\n' "${dirs[@]}" | sort -ru)
}

if ((UNINSTALL)); then
    [[ -f $ROOT/$MANIFEST ]] || die "nothing to uninstall: no $ROOT/$MANIFEST"
    remove_installed
    printf 'Uninstalled Janus from %s\n' "$ROOT"
    exit 0
fi
case $GPU_HELPER in
    '') if [[ ,$FEATURES, == *,gpu,* ]]; then GPU_HELPER=auto; else GPU_HELPER=off; fi ;;
    auto|require) [[ ,$FEATURES, == *,gpu,* ]] || FEATURES=${FEATURES:+$FEATURES,}gpu ;;
    off) ;;
    *) die "--gpu-helper must be auto, off, or require" ;;
esac
case $BACKEND in
    auto)
        BACKEND=$(janus_detect_backend_tier)
        printf 'Detected NNUE backend tier: %s\n' "$BACKEND"
        ;;
    avx512|avx512-novnni|avx2|scalar) ;;
    *) die "--backend must be auto, avx512, avx512-novnni, avx2, or scalar" ;;
esac
# The tier flags are x86-64 target features, and other architectures do not
# know `popcnt`. There the portable build is the only tier and the checked-in
# Cargo configuration already says how to build it, as release.yml does for
# Apple silicon.
MACHINE=$(uname -m)
if [[ $MACHINE == x86_64 ]]; then
    BACKEND_RUSTFLAGS=$(janus_tier_rustflags "$BACKEND") \
        || die "no build flags for backend tier '$BACKEND'"
elif [[ $BACKEND == scalar ]]; then
    BACKEND_RUSTFLAGS=
else
    die "backend tier '$BACKEND' needs an x86-64 CPU; this one is $MACHINE"
fi

TARGET_DIR=${CARGO_TARGET_DIR:-$JANUS_DIR/target}
# Preserve caller-relative output paths when the build enters the repository.
[[ $TARGET_DIR = /* ]] || TARGET_DIR="$PWD/$TARGET_DIR"
# A vector tier gets its own target directory so the portable cache -- the one
# the gate's parity oracle is built from -- is never overwritten by a build
# with different target features.
if [[ $BACKEND == scalar ]]; then
    BUILD_TARGET_DIR="$TARGET_DIR"
else
    BUILD_TARGET_DIR="$TARGET_DIR/tier-$BACKEND"
fi
RELEASE_DIR="$BUILD_TARGET_DIR/release"
BIN_DIR="$PREFIX/bin"

printf 'Building Janus with the pinned Rust toolchain (backend tier %s)...\n' \
    "$BACKEND"
(
    # rustup and Cargo discover toolchain/config files from the working
    # directory, not from --manifest-path.
    cd -- "$JANUS_DIR"
    # An inherited RUSTUP_TOOLCHAIN overrides rust-toolchain.toml, and Cargo
    # prefers CARGO_ENCODED_RUSTFLAGS over RUSTFLAGS: either would silently
    # replace the pin or the tier flags this build is defined by. An inherited
    # CARGO_BUILD_TARGET would build for that triple into
    # $BUILD_TARGET_DIR/<triple>/release, not the RELEASE_DIR installed below.
    unset RUSTUP_TOOLCHAIN CARGO_BUILD_TARGET CARGO_ENCODED_RUSTFLAGS
    feature_args=()
    [[ -z $FEATURES ]] || feature_args=(--features "$FEATURES")
    RUSTFLAGS="$BACKEND_RUSTFLAGS" CARGO_TARGET_DIR="$BUILD_TARGET_DIR" \
        cargo build --manifest-path "$JANUS_DIR/Cargo.toml" \
        --release --locked --offline --package janus-uci ${feature_args[@]+"${feature_args[@]}"}
)

# The build is the only thing that chooses the backend, so refuse to install a
# binary that does not report the tier that was asked for.
janus_assert_tier_backend "$RELEASE_DIR/janus" "$BACKEND" \
    || die "the built binary does not report backend tier '$BACKEND'"

INSTALL_HELPER=0
if [[ $GPU_HELPER != off ]]; then
    if command -v "${CXX:-c++}" >/dev/null \
        && "${CXX:-c++}" -E -x c++ -include CL/cl.h /dev/null >/dev/null 2>&1; then
        if bash "$JANUS_DIR/native/opencl/build.sh" "$RELEASE_DIR"; then
            INSTALL_HELPER=1
        elif [[ $GPU_HELPER == require ]]; then
            die "the required OpenCL helper failed to build"
        else
            printf 'OpenCL helper build failed; installing the CPU-capable command only.\n' >&2
        fi
    elif [[ $GPU_HELPER == require ]]; then
        die "the required C++ compiler or OpenCL headers are unavailable"
    else
        printf 'OpenCL prerequisites not found; installing the CPU-capable command only.\n'
    fi
fi

# A reinstall first removes what the previous one recorded, so a file the new
# install does not write (a helper since switched off) cannot outlive the
# manifest that would uninstall it.
previous=
if [[ -f $ROOT/$MANIFEST ]]; then
    previous=$(manifest_entries) || exit $?
    remove_installed > /dev/null
fi
# A directory is the install's own if it is absent now, or if the install
# being replaced created it and something else has kept it in use since.
installed=()
for dir in "${INSTALL_DIRS[@]}"; do
    if [[ ! -d $ROOT/$dir ]] || grep -qxF -- "dir:$dir" <<< "$previous"; then
        installed+=("dir:$dir")
    fi
    mkdir -p -- "$ROOT/$dir"
done
install -m 0755 -- "$RELEASE_DIR/janus" "$ROOT/bin/janus"
installed+=(bin/janus)
if ((INSTALL_HELPER)); then
    install -m 0755 -- "$RELEASE_DIR/janus-bt4-opencl" "$ROOT/bin/janus-bt4-opencl"
    installed+=(bin/janus-bt4-opencl)
fi
for doc in "${DOC_FILES[@]}"; do
    if [[ -f $JANUS_DIR/$doc ]]; then
        install -m 0644 -- "$JANUS_DIR/$doc" "$ROOT/share/doc/janus/$doc"
        installed+=("share/doc/janus/$doc")
    fi
done
printf '%s\n' "${installed[@]}" > "$ROOT/$MANIFEST"

printf 'Installed Janus: %s (NNUE backend tier %s)\n' "$ROOT/bin/janus" "$BACKEND"
if ((INSTALL_HELPER)); then
    printf 'Installed BT4 OpenCL helper: %s\n' "$ROOT/bin/janus-bt4-opencl"
fi
printf 'Uninstall with: bash scripts/build/install.sh --uninstall --prefix %s\n' "$PREFIX"

case ":${PATH:-}:" in
    *":$BIN_DIR:"*)
        printf 'Run it with: janus\n'
        ;;
    *)
        printf '%s\n' \
            "Add $BIN_DIR to PATH, then run: janus" \
            "For Bash, add this line to ~/.bashrc:" \
            "  export PATH=\"$BIN_DIR:\$PATH\""
        ;;
esac
