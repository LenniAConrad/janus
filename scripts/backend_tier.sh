#!/usr/bin/env bash
# Host detection and build flags for Janus's NNUE backend tiers.
#
# NNUE backend dispatch is a compile-time `#[cfg(target_feature)]` alias with
# no runtime detection, which is what makes the intrinsics in the approved
# leaf backends sound on every CPU a given binary may run on. The consequence
# is that the *build* has to choose, so anything that produces a binary for
# this host sources this file and asks it.
#
# Source it; it defines functions and sets nothing else:
#
#   source scripts/backend_tier.sh
#   tier=$(janus_detect_backend_tier)
#   RUSTFLAGS=$(janus_tier_rustflags "$tier") cargo build --release ...
#   janus_assert_tier_backend ./janus "$tier"
#
# A tiered binary is host specific: an AVX-512 build executes an illegal
# instruction on a CPU without AVX-512. Only `scalar` is portable to every
# x86-64 host that meets the `+popcnt` floor.

# Prints the host's CPU feature flags as one line of Linux spellings.
#
# On Darwin the kernel's names come from `sysctl` (`machdep.cpu.features`,
# `machdep.cpu.leaf7_features`, `machdep.cpu.extfeatures`) in upper case with
# dots, and a few differ from Linux: `SSE4.1` becomes `sse4_1`, `AVX1.0` (the
# Darwin name for AVX) becomes `avx1_0` and gains `avx`, `LAHF` gains the Linux
# `lahf_lm`, and `AVX512VNNI` gains `avx512_vnni`. `SSE3` and `LZCNT` are
# kept as they are; the detector accepts both spellings. Under Rosetta the
# sysctl list is the emulated CPU's, which is what a translated binary can use.
_janus_host_flags() {
    local flags
    if [[ $(uname -s) == Darwin ]]; then
        flags=$(sysctl -n machdep.cpu.features machdep.cpu.leaf7_features \
            machdep.cpu.extfeatures 2>/dev/null | tr 'A-Z.' 'a-z_' | tr '\n' ' ' || true)
        flags=" $flags "
        flags=${flags// avx1_0 / avx1_0 avx }
        flags=${flags// lahf / lahf lahf_lm }
        flags=${flags// avx512vnni / avx512vnni avx512_vnni }
        printf '%s\n' "$flags"
    else
        grep -m1 '^flags' /proc/cpuinfo || true
    fi
}

# Prints the best backend tier this host can run: avx512, avx512-novnni,
# avx2, or scalar.
#
# Reads /proc/cpuinfo on Linux, whose flag list already reflects what the
# kernel has actually enabled, so an AVX-512 flag here means the state is
# saveable and usable rather than merely present in the silicon; on Darwin it
# reads sysctl instead (`_janus_host_flags`), so an Intel Mac is no longer
# always scalar. Any non-x86-64 host, or Linux without a readable
# /proc/cpuinfo, yields scalar.
janus_detect_backend_tier() {
    if [[ $(uname -m) != x86_64 ]] \
        || { [[ $(uname -s) != Darwin && ! -r /proc/cpuinfo ]]; }; then
        printf 'scalar\n'
        return 0
    fi
    local flags flag
    flags=$(_janus_host_flags)
    _janus_has_flag() { [[ " $flags " == *" $1 "* ]]; }

    # The named compiler profiles enable more than the NNUE kernel's own
    # AVX2 or F/BW instructions. A VM may mask any of those prerequisites,
    # so auto must admit the entire v3 base before selecting either profile.
    # Linux calls SSE3 "pni" and LZCNT "abm"; accept their direct spellings
    # too. The kernel's AVX/XSAVE flags retain the OS-state admission above.
    for flag in avx avx2 bmi1 bmi2 cx16 f16c fma fxsr lahf_lm movbe popcnt \
        sse sse2 sse4_1 sse4_2 ssse3 xsave; do
        if ! _janus_has_flag "$flag"; then
            printf 'scalar\n'
            return 0
        fi
    done
    if ! { _janus_has_flag pni || _janus_has_flag sse3; } \
        || ! { _janus_has_flag abm || _janus_has_flag lzcnt; }; then
        printf 'scalar\n'
        return 0
    fi

    if _janus_has_flag avx512f && _janus_has_flag avx512bw \
        && _janus_has_flag avx512cd && _janus_has_flag avx512dq \
        && _janus_has_flag avx512vl; then
        if _janus_has_flag avx512_vnni; then
            printf 'avx512\n'
        else
            printf 'avx512-novnni\n'
        fi
    else
        printf 'avx2\n'
    fi
}

# Prints the RUSTFLAGS value for one tier, or fails for an unknown tier.
#
# Every tier repeats `+popcnt`. Cargo lets an environment RUSTFLAGS *replace*
# the `.cargo/config.toml` list rather than merge with it, so a tier that
# forgot the flag would silently ship the twelve-instruction population-count
# expansion while appearing to test a faster build.
janus_tier_rustflags() {
    case ${1-} in
        scalar)
            printf -- '-C target-feature=+popcnt\n'
            ;;
        avx2)
            printf -- '-C target-cpu=x86-64-v3 -C target-feature=+popcnt\n'
            ;;
        avx512-novnni)
            # Same change as the `avx512` tier below and measured the same way
            # (`PERF-20260917-751`): **0.9831** median over fifteen
            # ABBA-interleaved `bench` blocks, 12 of 15 faster, fingerprint
            # unmoved, still reporting `avx512`. `x86-64-v4` *is* F + BW + CD +
            # DQ + VL on the `v3` base, so this tier's flags become the target
            # name plus `+popcnt`.
            printf -- '-C target-cpu=x86-64-v4 -C target-feature=+popcnt\n'
            ;;
        avx512)
            # `x86-64-v4` rather than the three features alone, measured
            # 2026-09-17 on the **shipped binary** (`PERF-20260917-750`):
            # 0.9844 median over fifteen ABBA-interleaved `bench` blocks, 14 of
            # 15 faster, with the `bench` fingerprint unmoved. The `avx2` tier
            # already passed `-C target-cpu=x86-64-v3`; this tier passed no
            # `target-cpu` at all, so LLVM scheduled it for generic x86-64 while
            # emitting AVX-512.
            #
            # FLOOR. `v4` requires AVX-512 CD, DQ and VL and the whole `v3`
            # base on top of F and BW. Every CPU that has AVX-512 VNNI — the
            # feature this tier already required — has them, so no machine that
            # could run the previous flags is excluded in practice; on paper it
            # is a narrowing, and it is one edit to undo.
            printf -- '-C target-cpu=x86-64-v4 -C target-feature=+avx512vnni,+popcnt\n'
            ;;
        *)
            printf 'backend_tier.sh: unknown tier %s\n' "${1-<none>}" >&2
            return 2
            ;;
    esac
}

# Succeeds when this host can run a binary built for one tier.
#
# Tiers nest: an AVX-512 host runs the no-VNNI and AVX2 builds, and every host
# runs scalar. This asks janus_detect_backend_tier rather than testing a few
# flags itself, so a gate leg never builds for a profile that auto selection
# would refuse -- a VM masking BMI2 has AVX2 but cannot run x86-64-v3 code.
janus_host_runs_tier() {
    local host
    host=$(janus_detect_backend_tier)
    case ${1-} in
        scalar) return 0 ;;
        avx2) [[ $host == avx2 || $host == avx512-novnni || $host == avx512 ]] ;;
        avx512-novnni) [[ $host == avx512-novnni || $host == avx512 ]] ;;
        avx512) [[ $host == avx512 ]] ;;
        *)
            printf 'backend_tier.sh: unknown tier %s\n' "${1-<none>}" >&2
            return 2
            ;;
    esac
}

# Prints the NNUE backend name a binary built for one tier must report.
janus_tier_backend_name() {
    case ${1-} in
        scalar) printf 'scalar\n' ;;
        avx2) printf 'avx2\n' ;;
        avx512-novnni) printf 'avx512\n' ;;
        avx512) printf 'avx512-vnni\n' ;;
        *)
            printf 'backend_tier.sh: unknown tier %s\n' "${1-<none>}" >&2
            return 2
            ;;
    esac
}

# Requires a built binary to report the backend its tier selected.
#
# Checks both reporting paths, because a build that silently fell back to a
# narrower backend is exactly the failure this whole mechanism exists to make
# impossible to ship unnoticed.
janus_assert_tier_backend() {
    local binary=$1 tier=$2 expected reported handshake
    expected=$(janus_tier_backend_name "$tier") || return 2
    reported=$("$binary" --version | sed -n 's/^NNUE backend: //p')
    if [[ $reported != "$expected" ]]; then
        printf 'backend_tier.sh: %s --version reports %s, expected %s for tier %s\n' \
            "$binary" "${reported:-<none>}" "$expected" "$tier" >&2
        return 1
    fi
    handshake=$(printf 'uci\nquit\n' | "$binary" \
        | sed -n 's/^info string NNUE backend: //p')
    if [[ $handshake != "$expected" ]]; then
        printf 'backend_tier.sh: %s handshake reports %s, expected %s for tier %s\n' \
            "$binary" "${handshake:-<none>}" "$expected" "$tier" >&2
        return 1
    fi
    return 0
}
