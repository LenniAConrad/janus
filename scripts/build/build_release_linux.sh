#!/usr/bin/env bash
# Build native Linux x86-64 or aarch64 release binaries for glibc 2.28 and later.
#
# A binary linked on this host carries the host's glibc symbol versions: the
# 2026-09-09 release required GLIBC_2.39 (pidfd_spawnp from the standard
# library's process code, pthread_* at 2.34), so it would not start on Ubuntu
# 22.04, Debian 12 or RHEL 9. Rust's standard library supports glibc 2.17 and
# later; the floor is set by the C library the binary is *linked* against, not by
# the code. So this links inside an AlmaLinux 8 container (glibc 2.28,
# `release/linux/glibc228.Dockerfile`) with the repository's pinned Rust
# toolchain mounted read-only from the host: the compiler is exactly the one
# every other build uses, and the container contributes only libc and the linker.
#
# Measured 2026-10-04: the container build's highest symbol version is
# GLIBC_2.28; it starts on Debian 11 (glibc 2.31) and AlmaLinux 8 (2.28); and its
# Classical `bench` signature equals the pinned `bb0b43840465bbea` in both.
#
# Each tier is refused unless its highest required glibc version is at most
# 2.28 and, where this CPU can run the tier, both `--version` and the `uci`
# handshake report the tier's NNUE backend. `scripts/package_release.py` packs
# the results and `scripts/release_smoke.py` checks the archives.
#
# Usage:
#   scripts/build/build_release_linux.sh EXPORTED_TREE OUT_DIR [TIER ...] [--features=LIST] [--print-plan]
#
# EXPORTED_TREE comes from `scripts/make_public_tree.sh`, so the binaries report
# the dated release version. TIER defaults to every tier of
# `scripts/backend_tier.sh`; each lands in OUT_DIR/janus-linux-x86_64-<tier>.
# On aarch64 there is one scalar binary, OUT_DIR/janus-linux-aarch64, built
# without x86 flags. The pinned compiler's host selects the native container;
# this script does not cross-compile or use emulation.
# Docker is required. Containers do not inherit the caller's CPU affinity, so
# set JANUS_DOCKER_CPUSET (for example 0-3) to confine them on a shared host.
# Containers do not inherit the caller's environment either: JANUS_SOURCE_COMMIT,
# the full commit id `janus --version` names (the release workflow sets it to
# the tagged commit), is passed in explicitly when set.

set -Eeuo pipefail

export LC_ALL=C
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
JANUS_DIR=$(cd -- "$SCRIPT_DIR/../.." && pwd -P)
# shellcheck source=scripts/backend_tier.sh
source "$SCRIPT_DIR/../backend_tier.sh"

IMAGE=janus-release-build:glibc228
DOCKERFILE="$JANUS_DIR/release/linux/glibc228.Dockerfile"
GLIBC_FLOOR=2.28

die() {
    printf 'build_release_linux.sh: %s\n' "$1" >&2
    exit 2
}

# True when glibc version $1 is no newer than $2.
version_at_most() {
    [[ $(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -1) == "$2" ]]
}

PRINT_PLAN=0
features=()
positional=()
for argument in "$@"; do
    case $argument in
        --print-plan) PRINT_PLAN=1 ;;
        --features=*)
            list=${argument#*=}
            [[ $list =~ ^(cnn|bt4|gpu)(,(cnn|bt4|gpu))*$ ]] || die "invalid --features list '$list'"
            features=(--features "$list")
            ;;
        -*) die "unknown option: $argument" ;;
        *) positional+=("$argument") ;;
    esac
done
((${#positional[@]} >= 2)) \
    || die "usage: build_release_linux.sh EXPORTED_TREE OUT_DIR [TIER ...] [--features=LIST] [--print-plan]"
[[ -d ${positional[0]} ]] || die "no such tree: ${positional[0]}"
TREE=$(cd -- "${positional[0]}" && pwd -P)
# Docker bind mounts need absolute paths; a relative one would be read as the
# name of a Docker volume.
OUT=${positional[1]}
[[ $OUT == /* ]] || OUT=$PWD/$OUT
tiers=("${positional[@]:2}")

[[ -f $TREE/Cargo.toml && -f $TREE/crates/janus-uci/src/main.rs ]] \
    || die "not a Janus source tree: $TREE"
stamp=$TREE/crates/janus-uci/version.txt
if [[ ! -f $stamp || ! $(cat "$stamp") =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
    die "not an exported tree (version.txt does not contain a release date): $TREE"
fi
channel=$(sed -n 's/^channel *= *"\(.*\)"$/\1/p' "$TREE/rust-toolchain.toml")
SYSROOT=$(cd -- "$TREE" && rustc --print sysroot) || die "rustc is not on PATH"
[[ -n $channel && $(basename -- "$SYSROOT") == "$channel"-* ]] \
    || die "toolchain $SYSROOT is not the tree's pinned $channel"
[[ -x $SYSROOT/bin/cargo ]] || die "no cargo in $SYSROOT"
host=$(cd -- "$TREE" && rustc -vV | sed -n 's/^host: //p')
case $host in
    x86_64-unknown-linux-gnu)
        ARCH=x86_64
        PLATFORM=linux/amd64
        ((${#tiers[@]})) || tiers=(scalar avx2 avx512-novnni avx512)
        ;;
    aarch64-unknown-linux-gnu)
        ARCH=aarch64
        PLATFORM=linux/arm64
        IMAGE=janus-release-build:glibc228-aarch64
        ((${#tiers[@]})) || tiers=(scalar)
        [[ ${#tiers[@]} == 1 && ${tiers[0]} == scalar ]] \
            || die "aarch64 supports only one scalar build (no x86 tiers)"
        ;;
    *) die "unsupported native toolchain host: $host" ;;
esac
for tier in "${tiers[@]}"; do
    janus_tier_rustflags "$tier" >/dev/null 2>&1 || die "unknown tier: $tier"
done

# Names the native artifact; aarch64 has no tier suffix.
release_binary() {
    if [[ $ARCH == aarch64 ]]; then
        printf '%s/janus-linux-aarch64\n' "$OUT"
    else
        printf '%s/janus-linux-x86_64-%s\n' "$OUT" "$1"
    fi
}

cpuset=()
[[ -z ${JANUS_DOCKER_CPUSET:-} ]] || cpuset=(--cpuset-cpus "$JANUS_DOCKER_CPUSET")
commit=()
if [[ -n ${JANUS_SOURCE_COMMIT:-} ]]; then
    [[ $JANUS_SOURCE_COMMIT =~ ^[0-9a-f]{40}([0-9a-f]{24})?$ ]] \
        || die "JANUS_SOURCE_COMMIT is not a full commit id: $JANUS_SOURCE_COMMIT"
    commit=(-e "JANUS_SOURCE_COMMIT=$JANUS_SOURCE_COMMIT")
fi

# Prints or runs the container build of one tier.
build_tier() {
    local tier=$1 flags
    flags=
    [[ $ARCH != x86_64 ]] || flags=$(janus_tier_rustflags "$tier")
    local command=(docker run --rm --platform "$PLATFORM" "${cpuset[@]}" --user "$(id -u):$(id -g)"
        -v "$TREE:/src:ro" -v "$SYSROOT:/toolchain:ro" -v "$OUT/target-$tier:/target"
        -e CARGO_HOME=/tmp/cargo -e CARGO_TARGET_DIR=/target
        -e "CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-4}" -e "RUSTFLAGS=$flags" "${commit[@]}"
        -e PATH=/toolchain/bin:/usr/bin:/bin -w /src "$IMAGE"
        cargo build --release --locked --offline -p janus-uci "${features[@]}")
    if ((PRINT_PLAN)); then
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        mkdir -p "$OUT/target-$tier"
        "${command[@]}"
    fi
}

if ((PRINT_PLAN)); then
    printf 'docker build -q -t %s --platform %s -f %s %s\n' "$IMAGE" "$PLATFORM" "$DOCKERFILE" "$(dirname -- "$DOCKERFILE")"
    for tier in "${tiers[@]}"; do
        build_tier "$tier"
        printf 'cp -- %q %q\n' "$OUT/target-$tier/release/janus" "$(release_binary "$tier")"
    done
    exit 0
fi

command -v docker >/dev/null || die "docker is required"
command -v objdump >/dev/null || die "objdump (binutils) is required"
for tier in "${tiers[@]}"; do
    [[ ! -e $(release_binary "$tier") ]] \
        || die "refusing to overwrite $(release_binary "$tier")"
done
mkdir -p "$OUT"
docker build -q -t "$IMAGE" --platform "$PLATFORM" -f "$DOCKERFILE" "$(dirname -- "$DOCKERFILE")" >/dev/null
# The base image is pinned by digest but `dnf` installs the newest gcc and
# binutils, and `cc` links every binary, so an image built on another day can
# link different bytes from the same source. Name them, so two runs whose
# digests differ can be compared (JAN-REVIEW-REPRO-CROSSRUN).
printf 'build_release_linux.sh: linker toolchain %s\n' \
    "$(docker run --rm --platform "$PLATFORM" "${cpuset[@]}" "$IMAGE" rpm -q gcc binutils glibc-devel | tr '\n' ' ')"

for tier in "${tiers[@]}"; do
    build_tier "$tier"
    binary="$OUT/target-$tier/release/janus"
    [[ -x $binary ]] || die "the $tier build produced no binary"
    floor=$(objdump -T "$binary" | grep -o 'GLIBC_[0-9.]*' | sed 's/^GLIBC_//' | sort -V | tail -1)
    [[ -n $floor ]] || die "no glibc symbol versions found in the $tier binary"
    version_at_most "$floor" "$GLIBC_FLOOR" \
        || die "the $tier binary requires GLIBC_$floor, above the $GLIBC_FLOOR floor"
    if janus_host_runs_tier "$tier"; then
        janus_assert_tier_backend "$binary" "$tier" || die "the $tier binary reports the wrong backend"
        checked=backend
    else
        checked="backend not checked: this CPU cannot run $tier"
    fi
    cp -- "$binary" "$(release_binary "$tier")"
    printf 'build_release_linux.sh: %s (needs GLIBC_%s; %s)\n' \
        "$(release_binary "$tier")" "$floor" "$checked"
done
