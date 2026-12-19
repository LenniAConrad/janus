#!/usr/bin/env python3
"""Require a binary's `bench` fingerprints to equal the frozen ones.

`bench` searches twelve fixed positions at a fixed node budget and prints one
`info string bench signature ...` line that hashes each position's index, best
move, score and node count. `oracle/golden/v1/bench-signature.txt` holds the
line each configuration must print, one tab-separated row per key. The gate,
the release PGO build and continuous integration all compare against it, and
this is the one implementation they share: no `awk` or `sed`, so it runs the
same on Linux, macOS and Windows.

Every key sets `Hash` to 32 MiB, because the fingerprint depends on the table
size. `upstream` also loads the given network and selects `UpstreamNNUE`.

`depth` checks the other number a build is known by: `janus bench` on the
command line also searches the corpus to a fixed depth and prints
`info string bench depth ...`, whose node total is the `Nodes searched` line
OpenBench reads to identify a build. The command line always benches at the
default `Hash` of 32 MiB. `depth` also reads the whole output the way
OpenBench's client does (`openbench_numbers`) and requires that reading to
find the frozen node total and a speed, so a line printed after the totals
cannot change the number OpenBench records.

Usage::

    python3 scripts/bench_signature.py --binary target/release/janus
    python3 scripts/bench_signature.py --binary target/release/janus \\
        --key classical --key upstream --network models/nn-fcf986aea78a.nnue
    python3 scripts/bench_signature.py --binary target/release/janus \\
        --key classical --key depth

Exit status: 0 when every key matched, 1 when one did not, had no row or no
report line of its kind, exited unsuccessfully, or did not finish within
`BENCH_TIMEOUT_SECONDS` (the message says which), 2 for a usage error.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
SIGNATURES = REPOSITORY / "oracle/golden/v1/bench-signature.txt"
KEYS = ("classical", "upstream", "depth")
SIGNATURE_PREFIX = "info string bench "
#: The report line each key is judged by: the fixed-node fingerprint, or the
#: depth pass's node total.
ROW_KINDS = {"classical": "signature", "upstream": "signature", "depth": "depth"}
# The scalar build benches `upstream` in seconds; this bounds a hung process.
BENCH_TIMEOUT_SECONDS = 600
# What OpenBench's client matches in a bench line once every run of other
# characters than ASCII letters, digits and spaces is a space, ignoring case:
# the node total and the speed (Client/bench.py, `parse_stream_output`, read
# 2026-10-13; restated here, the client is GPL-3.0).
OPENBENCH_NODES = re.compile(r"(\d+\s+nodes)|(nodes\s+\d+)|(nodes searched\s+\d+)", re.IGNORECASE)
OPENBENCH_NPS = re.compile(r"(\d+\s+nps)|(nps\s+\d+)|(nodes second\s+\d+)", re.IGNORECASE)


def golden_row(key: str, path: pathlib.Path = SIGNATURES) -> str | None:
    """Return the frozen signature line for `key`.

    # Arguments

    * `key` - configuration name in the first column
    * `path` - the golden file

    # Returns

    The row's second column, such as `signature <hex> corpus ... evaluator ...`
    or `depth <n> corpus ... nodes <n> evaluator ...`, or `None` when the file
    has no row for `key`.
    """
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        name, _, row = line.partition("\t")
        if name == key:
            return row
    return None


def bench_commands(key: str, network: pathlib.Path | None) -> str:
    """Return the UCI input that benches `key`.

    # Arguments

    * `key` - `classical` or `upstream`
    * `network` - network file for `upstream`

    # Returns

    The commands ending at `bench`; EOF waits for the background report.

    # Errors

    `ValueError` when `upstream` is asked for without a network.
    """
    lines = ["setoption name Hash value 32"]
    if key == "upstream":
        if network is None:
            raise ValueError("the upstream fingerprint needs --network")
        lines += [f"setoption name Eval File value {network.resolve()}",
                  "setoption name Eval value UpstreamNNUE"]
    return "\n".join([*lines, "bench", ""])


def bench_invocation(key: str, network: pathlib.Path | None) -> tuple[list[str], str]:
    """Return the arguments and standard input that bench `key`.

    # Arguments

    * `key` - a name in `KEYS`
    * `network` - network file for `upstream`

    # Returns

    Arguments after the binary, and the input to send: `depth` runs
    `janus bench` with no input, the others a UCI session.

    # Errors

    `ValueError` when `upstream` is asked for without a network.
    """
    if key == "depth":
        return ["bench"], ""
    return [], bench_commands(key, network)


def observed_rows(output: str, kind: str = "signature") -> list[str]:
    """Return every report line of one kind in `output`, without its prefix.

    # Arguments

    * `output` - the engine's standard output
    * `kind` - `signature` or `depth`, the word after the prefix

    # Returns

    Each `<kind> ...` remainder, in order.
    """
    return [line[len(SIGNATURE_PREFIX):] for line in output.splitlines()
            if line.startswith(SIGNATURE_PREFIX + kind + " ")]


def openbench_numbers(output: str) -> tuple[int | None, int | None]:
    """Return the node total and speed OpenBench's client reads from `output`.

    Used for checking the `Nodes searched` total as OpenBench records it, not
    only as the depth row prints it: the client scans the lines last to first,
    blanks every character other than an ASCII letter, digit or space, and
    keeps the first match of each pattern, so a later line wins over the
    totals.

    # Arguments

    * `output` - standard output of `janus bench`

    # Returns

    `(nodes, nps)`, each `None` when no line matches, which the client
    rejects as a failed benchmark.
    """
    nodes = nps = None
    for line in reversed(output.strip().split("\n")):
        line = re.sub(r"[^a-zA-Z0-9 ]+", " ", line)
        found_nodes, found_nps = OPENBENCH_NODES.search(line), OPENBENCH_NPS.search(line)
        if nodes is None and found_nodes:
            nodes = int(re.search(r"\d+", found_nodes.group()).group())
        if nps is None and found_nps:
            nps = int(re.search(r"\d+", found_nps.group()).group())
    return nodes, nps


def resolve_binary(binary: str) -> pathlib.Path:
    """Return the engine path, adding `.exe` where only that exists.

    # Arguments

    * `binary` - the path as given; `target/release/janus` names
      `janus.exe` on Windows

    # Returns

    The existing file.

    # Errors

    `FileNotFoundError` when neither form exists.
    """
    for candidate in (pathlib.Path(binary), pathlib.Path(binary + ".exe")):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no engine binary at {binary}")


def check(binary: pathlib.Path, key: str, network: pathlib.Path | None,
          path: pathlib.Path = SIGNATURES) -> bool:
    """Bench `key` with `binary` and report whether it printed its frozen line.

    # Arguments

    * `binary` - engine executable
    * `key` - configuration to bench
    * `network` - network file for `upstream`
    * `path` - the golden file

    # Returns

    Whether exactly the frozen line was printed; the verdict is printed too. A
    bench that outlives `BENCH_TIMEOUT_SECONDS` is killed and is `False`, with
    a message that names the timeout rather than a mismatch.
    """
    expected = golden_row(key, path)
    if expected is None:
        print(f"bench fingerprint: FAILED (no {key} row in {path})", file=sys.stderr)
        return False
    arguments, commands = bench_invocation(key, network)
    try:
        result = subprocess.run([str(binary), *arguments], input=commands,
                                capture_output=True, text=True, check=False,
                                timeout=BENCH_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        print(f"bench fingerprint {key}: FAILED (the bench did not finish within "
              f"{BENCH_TIMEOUT_SECONDS} s; no fingerprint was read)", file=sys.stderr)
        return False
    if result.returncode:
        print(f"bench fingerprint {key}: FAILED (process exit {result.returncode})",
              file=sys.stderr)
        for stream in (result.stdout, result.stderr):
            if stream.strip():
                print(stream.strip()[-2000:], file=sys.stderr)
        return False
    kind = ROW_KINDS[key]
    observed = observed_rows(result.stdout, kind)
    if observed == [expected] and key == "depth":
        words = expected.split()
        frozen = int(words[words.index("nodes") + 1])
        nodes, nps = openbench_numbers(result.stdout)
        if nodes != frozen or nps is None:
            print(f"bench fingerprint depth: FAILED (OpenBench would read nodes {nodes} "
                  f"and nps {nps}, not nodes {frozen} and a speed)", file=sys.stderr)
            return False
    if observed == [expected]:
        print(f"bench fingerprint {key}: OK ({expected.split(' corpus')[0]})")
        return True
    print(f"bench fingerprint {key}: FAILED\n  expected: {expected}\n"
          f"  observed: {' | '.join(observed) or f'<no {kind} line>'}", file=sys.stderr)
    print("  The search answers the frozen corpus differently than recorded.\n"
          f"  If that is intended, update {path.name} in the same commit as the change;\n"
          "  the file says how. If it is not, the search changed by accident.",
          file=sys.stderr)
    return False


def main(arguments: list[str] | None = None) -> int:
    """Check every requested key.

    # Arguments

    * `arguments` - command-line arguments, `sys.argv[1:]` when `None`

    # Returns

    The exit status described in the module documentation.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--key", action="append", choices=KEYS)
    parser.add_argument("--network", type=pathlib.Path)
    parser.add_argument("--signatures", type=pathlib.Path, default=SIGNATURES)
    options = parser.parse_args(arguments)
    keys = options.key or ["classical"]
    if "upstream" in keys and (options.network is None or not options.network.is_file()):
        print(f"bench_signature.py: the upstream fingerprint needs --network, "
              f"and {options.network} is not a file", file=sys.stderr)
        return 2
    try:
        binary = resolve_binary(options.binary)
    except FileNotFoundError as error:
        print(f"bench_signature.py: {error}", file=sys.stderr)
        return 2
    verdicts = [check(binary, key, options.network, options.signatures) for key in keys]
    return 0 if all(verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())
