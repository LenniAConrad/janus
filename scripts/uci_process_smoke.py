#!/usr/bin/env python3
"""Exercise Janus's UCI and standalone benchmark process boundaries."""

from __future__ import annotations

import re
import subprocess
import sys
from collections import deque
from collections.abc import Callable

from janus_tools.uci import UciEngine


class Engine(UciEngine):
    """Release smoke adapter retaining assertion failures and the output count."""

    error = AssertionError
    quit_timeout = kill_timeout = 2.0
    terminate_on_quit_failure = True

    def __init__(self, executable: str) -> None:
        self.output_count = 0
        self.tail: deque[str] = deque(maxlen=12)
        super().__init__("uci-process-smoke", executable)

    def until(self, predicate: Callable[[str], bool], timeout: float = 5.0) -> list[str]:
        """Collect a bounded exchange and account for its received records."""
        lines = list(self.iter_until(predicate, timeout, "smoke response"))
        self.output_count += len(lines)
        self.tail.extend(lines)
        return lines


#: Positions the `bench` corpus must report, matching `BENCH_POSITIONS`.
BENCH_POSITIONS = 12


def parse_bench_report(lines: list[str]) -> tuple[str, int, int]:
    """Read the fingerprint, position count, and node total out of a `bench` run.

    Kept separate from the engine session so it can be tested without one. The
    export gate reads this signature out of the smoke's own output with `sed`,
    so a parser that silently returned the wrong field would make that gate
    either always pass or always fail.

    # Arguments

    * `lines` - output lines collected from a `bench` command.

    # Returns

    The 16-hex-digit signature, the number of positions searched, and the total
    node count.

    # Errors

    Raises `ValueError` when no signature line is present, when the signature is
    not sixteen lowercase hex digits, when a named field is missing, or when the
    corpus did not report the expected number of positions.
    """
    signature_line = next(
        (line for line in lines if " bench signature " in f" {line} "), None
    )
    if signature_line is None:
        raise ValueError("bench produced no signature line")
    fields = signature_line.split()

    def value_after(name: str) -> str:
        try:
            return fields[fields.index(name) + 1]
        except (ValueError, IndexError) as error:
            raise ValueError(f"bench signature line has no {name}: {signature_line}") from error

    signature = value_after("signature")
    if len(signature) != 16 or any(c not in "0123456789abcdef" for c in signature):
        raise ValueError(f"bench signature is not 16 hex digits: {signature_line}")
    try:
        searched = int(value_after("positions"))
        nodes = int(value_after("nodes"))
    except ValueError as error:
        raise ValueError(f"bench counts are not numbers: {signature_line}") from error
    if searched != BENCH_POSITIONS:
        raise ValueError(
            f"bench searched {searched} positions, expected {BENCH_POSITIONS}: {signature_line}"
        )
    if nodes <= 0:
        raise ValueError(f"bench searched no nodes: {signature_line}")
    return signature, searched, nodes


def check_cli_bench(executable: str) -> tuple[str, int]:
    """Run the standalone benchmark with closed stdin and check its summary.

    `janus bench` prints the fixed-node report a UCI `bench` prints, then the
    depth pass's `info string bench depth ...` line, then `Nodes searched` and
    `Nodes/second`. Those two totals must be the depth pass's: its node total
    is the number `OpenBench` identifies a build by, and the fixed-node total
    is the same in every build (`JAN-INT-003`).

    # Arguments

    * `executable` - the engine binary to run.

    # Returns

    The fixed-node fingerprint, for comparison with the interactive UCI
    benchmark, and the depth pass's node total.

    # Errors

    `AssertionError` when the process fails or the summary is missing,
    malformed or disagrees with the depth line; `ValueError` when the
    fixed-node report is malformed.
    """
    result = subprocess.run(
        [executable, "bench"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, (result.returncode, result.stderr)
    lines = result.stdout.splitlines()
    signature, _searched, _fixed_nodes = parse_bench_report(lines)
    assert len(lines) >= 5, lines
    timing = re.fullmatch(
        r"info string bench timing elapsed_ms [0-9]+ nps [0-9]+", lines[-4]
    )
    assert timing is not None, lines[-4]
    depth = re.fullmatch(
        r"info string bench depth [0-9]+ corpus [0-9]+ positions ([0-9]+) "
        r"nodes ([0-9]+) evaluator \S+",
        lines[-3],
    )
    assert depth is not None, lines[-3]
    assert int(depth.group(1)) == BENCH_POSITIONS, lines[-3]
    nodes = int(depth.group(2))
    assert nodes > 0, lines[-3]
    assert lines[-2] == f"Nodes searched: {nodes}", lines[-3:-1]
    speed = re.fullmatch(r"Nodes/second: ([0-9]+)", lines[-1])
    assert speed is not None, lines[-1]
    assert int(speed.group(1)) > 0, lines[-1]
    return signature, nodes


def run(executable: str, expect_signature: str | None = None) -> int:
    """Run handshake, bounded-search, and asynchronous lifecycle checks.

    # Arguments

    * `executable` - the engine binary to drive.
    * `expect_signature` - when given, the `bench` fingerprint this binary must
      produce. The public-tree export gate passes the private build's, which
      turns "the exported tree compiles" into "the exported tree plays the same
      game" -- the property that actually matters about what leaves the
      repository, and one nothing checked while the export shipped a tree that
      did not even build (`FIX-20260914-625`).

    # Returns

    Zero on success. The `bench` signature is printed either way so a caller
    can read it out of the transcript.
    """
    engine = Engine(executable)
    try:
        engine.send("uci")
        handshake = engine.until(lambda line: line == "uciok")
        assert handshake[0] == "id name Janus", handshake
        required = {
            "Search",
            "Eval",
            "Eval File",
            "Threads",
            "Hash",
            "Clear Hash",
            "MultiPV",
            "UCI_Chess960",
            "UCI_ShowWDL",
            "Move Overhead",
        }
        offered = {
            line.removeprefix("option name ").split(" type ", 1)[0]
            for line in handshake
            if line.startswith("option name ")
        }
        assert required <= offered, required - offered

        engine.send("isready")
        assert engine.until(lambda line: line == "readyok")[-1] == "readyok"

        for command in (
            "setoption name Threads value 2",
            "setoption name Hash value 32",
            "setoption name MultiPV value 2",
            "setoption name UCI_ShowWDL value true",
            "position startpos",
            "go searchmoves e2e4 d2d4 nodes 2048",
        ):
            engine.send(command)
        bounded = engine.until(lambda line: line.startswith("bestmove "), timeout=10.0)
        # The line carries a `ponder` token when the variation names a reply
        # (`FIX-20260914-649`), so the move is compared and not the whole line.
        answer = bounded[-1].split()
        assert answer[1] in {"e2e4", "d2d4"}, bounded[-1]
        if len(answer) > 2:
            assert answer[2] == "ponder" and len(answer) == 4, bounded[-1]
        info = [line for line in bounded if line.startswith("info ")]
        assert any(" multipv 1 " in f" {line} " for line in info)
        assert any(" multipv 2 " in f" {line} " for line in info)
        assert any(" wdl " in f" {line} " for line in info)
        assert any(" hashfull " in f" {line} " for line in info)
        assert bounded[-2].startswith("info "), bounded[-4:]

        engine.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        engine.send("go nodes 1")
        terminal = engine.until(lambda line: line.startswith("bestmove "))
        assert terminal[-1] == "bestmove 0000", terminal
        assert terminal[-2].startswith("info "), terminal

        engine.send("setoption name MultiPV value 1")
        engine.send("position startpos")
        engine.send("go infinite")
        engine.send("isready")
        live_ready = engine.until(lambda line: line == "readyok", timeout=5.0)
        assert not any(line.startswith("bestmove ") for line in live_ready), live_ready
        engine.send("stop")
        stopped = engine.until(lambda line: line.startswith("bestmove "), timeout=5.0)
        assert sum(line.startswith("bestmove ") for line in stopped) == 1, stopped

        # MCTS honours `MultiPV` as of `INFRA-20260914-640`, and its ranked
        # lines must come out best first. The first attempt scored line 1 from
        # the root's mean value and the runners-up from their own, which are
        # different quantities and put a runner-up above the best line. This is
        # checked here rather than in the crate's tests because it needs a
        # search that finishes, and those stop when their scripted input ends.
        engine.send("setoption name Search value MCTS")
        engine.send("setoption name MultiPV value 3")
        engine.send("position startpos")
        engine.send("go nodes 20000")
        ranked = engine.until(lambda line: line.startswith("bestmove "), timeout=30.0)
        scores: dict[int, int] = {}
        for line in ranked:
            match = re.search(r" multipv (\d+) score cp (-?\d+)", line)
            if match:
                scores[int(match.group(1))] = int(match.group(2))
        assert sorted(scores) == [1, 2, 3], scores
        assert scores[1] >= scores[2] >= scores[3], scores

        engine.send("setoption name MultiPV value 1")
        engine.send("position startpos")
        engine.send("go infinite")
        progress = engine.until(
            lambda line: line.startswith("info ") and " nodes " in f" {line} ",
            timeout=5.0,
        )
        assert not any(line.startswith("bestmove ") for line in progress), progress
        engine.send("isready")
        mcts_ready = engine.until(lambda line: line == "readyok", timeout=5.0)
        assert not any(line.startswith("bestmove ") for line in mcts_ready), mcts_ready
        engine.send("stop")
        mcts_stop = engine.until(lambda line: line.startswith("bestmove "), timeout=5.0)
        assert mcts_stop[-1].split()[1] != "0000", mcts_stop

        # `bench` is a fixed workload with a reproducible fingerprint, so it
        # is both a search smoke -- twelve positions actually searched, not one
        # move returned -- and the comparison the export gate needs. It is sent
        # last because it is the slowest check here.
        engine.send("setoption name Search value AlphaBeta")
        engine.send("bench")
        bench = engine.until(
            lambda line: " bench timing " in f" {line} ", timeout=120.0
        )
        signature, _searched, _nodes = parse_bench_report(bench)
        if expect_signature is not None and signature != expect_signature:
            print(
                f"uci-process-smoke: bench signature {signature} does not match the "
                f"expected {expect_signature}; this binary does not play the same "
                f"game as the one it was compared against",
                file=sys.stderr,
            )
            return 1

        engine.send("quit")
        return_code = engine.process.wait(timeout=5.0)
        assert return_code == 0, return_code
        cli_signature, _cli_nodes = check_cli_bench(executable)
        assert cli_signature == signature, (cli_signature, signature)
        print(
            f"uci-process-smoke: ok ({engine.output_count} output lines, "
            f"bench signature {signature})"
        )
        return 0
    finally:
        engine.close()


def main() -> int:
    """Validate arguments and run the smoke."""
    if len(sys.argv) == 2:
        return run(sys.argv[1])
    if len(sys.argv) == 3:
        return run(sys.argv[1], sys.argv[2])
    print(
        "usage: uci_process_smoke.py PATH_TO_JANUS [EXPECTED_BENCH_SIGNATURE]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
