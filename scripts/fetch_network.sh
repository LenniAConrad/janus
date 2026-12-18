#!/usr/bin/env bash
# Download a network file and refuse it unless its SHA-256 is the expected one.
#
# Janus ships no network weights. Its strong configuration loads Stockfish's
# `nn-fcf986aea78a.nnue`, which fishtest serves by name; this fetches it (or one
# of the other networks below), checks size and SHA-256 against the values
# recorded below, and moves it into place only when both match.
# A tampered, truncated or mislabelled download is deleted and refused, and an
# existing file at the destination is never overwritten.
#
# Usage:
#   scripts/fetch_network.sh [NAME] [DESTINATION_DIRECTORY]
#   scripts/fetch_network.sh NAME DESTINATION_DIRECTORY --sha256 HEX
#
# NAME defaults to nn-fcf986aea78a.nnue and the directory, created if missing,
# to the current one.
# --sha256 admits a network that is not in the table below, verified against
# the digest given. On success the script prints the absolute path to use as
# the `Eval File` option. JANUS_NETWORK_BASE_URL overrides the download
# location (default https://tests.stockfishchess.org/api/nn).
#
# Works with bash 3.2 (macOS), curl or wget, and sha256sum or shasum.
set -euo pipefail

die() {
    printf 'fetch_network.sh: %s\n' "$1" >&2
    exit 1
}

name=nn-fcf986aea78a.nnue
destination=.
expected=
size=
positional=0
while (($#)); do
    case $1 in
        --sha256)
            (($# >= 2)) || die "--sha256 needs a digest"
            expected=$2
            shift 2
            continue
            ;;
        -h|--help)
            sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        -*) die "unknown option: $1" ;;
        *)
            case $positional in
                0) name=$1 ;;
                1) destination=$1 ;;
                *) die "too many arguments" ;;
            esac
            positional=$((positional + 1))
            ;;
    esac
    shift
done

# Recorded size and SHA-256 of each network admitted by name.
case $name in
    nn-fcf986aea78a.nnue)
        recorded=fcf986aea78a22de420ec0f0d1f4cf5b2b8497896aa678ff1e1bee5922fab113
        size=89153567
        ;;
    nn-1a298aa575a0.nnue)
        recorded=1a298aa575a085434d29027978dc36867fe9c5bcea9376654b7a8eba1e52dfc2
        size=98511183
        ;;
    nn-37f18f62d772-small.nnue)
        recorded=37f18f62d772f3107e1d6aaca3898c130c3c86f2ab63e6555fbbca20635a899d
        size=3519630
        ;;
    *) recorded= ;;
esac
if [[ -n $recorded && -n $expected && $expected != "$recorded" ]]; then
    die "--sha256 disagrees with the recorded digest of $name"
fi
expected=${expected:-$recorded}
[[ -n $expected ]] || die "unknown network $name; give its digest with --sha256"
[[ $expected =~ ^[0-9a-f]{64}$ ]] || die "a SHA-256 digest is 64 lowercase hex digits"
[[ $name =~ ^[A-Za-z0-9._-]+$ && $name != .* ]] || die "unsafe network name: $name"
# fishtest serves Stockfish's small network under its upstream name; Janus
# files it as -small beside the big one.
remote=$name
[[ $name != nn-37f18f62d772-small.nnue ]] || remote=nn-37f18f62d772.nnue
# Nothing larger than the recorded size is downloaded; a network given only by
# digest is capped at 1 GiB.
cap=${size:-1073741824}

# Read from standard input: given a path, sha256sum escapes a name holding a
# backslash and prefixes the digest with one.
digest() {
    if command -v sha256sum >/dev/null; then
        sha256sum <"$1" | cut -d' ' -f1
    elif command -v shasum >/dev/null; then
        shasum -a 256 <"$1" | cut -d' ' -f1
    else
        die "need sha256sum or shasum"
    fi
}

mkdir -p -- "$destination" || die "cannot create directory: $destination"
destination=$(cd -- "$destination" && pwd -P)
target="$destination/$name"
if [[ -e $target ]]; then
    [[ $(digest "$target") == "$expected" ]] \
        || die "$target exists with a different digest; not overwriting it"
    printf '%s\n' "$target"
    exit 0
fi

url="${JANUS_NETWORK_BASE_URL:-https://tests.stockfishchess.org/api/nn}/$remote"
partial=$(mktemp "$destination/.$name.XXXXXX")
trap 'rm -f -- "$partial"' EXIT
if command -v curl >/dev/null; then
    # A transient server or network error is retried; the size cap and the
    # digest check below still bound whatever finally arrives. --retry-all-errors
    # needs curl 7.71.0 and older curls (Ubuntu 20.04, RHEL 8, macOS 11) reject
    # it outright, so it is passed only when this curl advertises it. The help
    # text goes through a variable: a pipe into `grep -q` would hand pipefail a
    # SIGPIPE from curl.
    retry=(--retry 3)
    curl_help=$(curl --help all 2>/dev/null || true)
    if [[ $curl_help == *--retry-all-errors* ]]; then
        retry+=(--retry-all-errors)
    fi
    curl --fail --location --silent --show-error "${retry[@]}" \
        --max-filesize "$cap" --output "$partial" -- "$url" \
        || die "download failed or exceeded $cap bytes: $url"
elif command -v wget >/dev/null; then
    # wget has no size limit; one byte past the cap ends the pipe, and the
    # truncated file fails the size or digest check below.
    wget --quiet --output-document=- -- "$url" | head -c "$((cap + 1))" >"$partial" \
        || die "download failed or exceeded $cap bytes: $url"
else
    die "need curl or wget"
fi
if [[ -n $size ]]; then
    actual_size=$(wc -c <"$partial" | tr -d ' ')
    [[ $actual_size == "$size" ]] || die "$name is $actual_size bytes, not $size; refused"
fi
actual=$(digest "$partial")
[[ $actual == "$expected" ]] || die "$name has SHA-256 $actual, not $expected; refused"
chmod 0644 "$partial"
# A hard link refuses an existing target, so a file that appeared meanwhile is
# never replaced. A file system without hard links (FAT, some network shares)
# gets a no-clobber move instead; if that fails too, the link's error is the
# one reported.
if ! link_error=$(ln -- "$partial" "$target" 2>&1); then
    [[ ! -e $target ]] || die "$target appeared meanwhile; not overwriting it"
    mv -n -- "$partial" "$target" 2>/dev/null || true
    [[ ! -e $partial ]] || die "cannot place $target: $link_error"
fi
printf '%s\n' "$target"
