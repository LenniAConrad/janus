#!/usr/bin/env python3
"""Require every deep principal variation to be long enough to read.

A principal variation is collected from the search's own bookkeeping, and the
collection stops wherever a node on the line returns on a transposition-table
cutoff. Under `Threads > 1` the helpers fill the shared table deeply enough
that it stopped at ply one: depth 18 reported `pv e2e4 e7e5` and depths 2 to 8
a single move, so a GUI showed no line and had no ponder move (`JAN-UCI-009`).
The engine now continues a reported line through the table; this check holds
it to that.

From `--min-depth` on, every rank-one line must hold at least
`min(depth // 2, 6)` moves. The positions are openings and middlegames with no
forced short ending, searched once per `--threads` count. The Classical
evaluator is selected explicitly, so no network is needed. Whether the moves
can be played is `uci_pv_legality.py`'s question, not this one's.

Usage::

    python3 scripts/uci_pv_length.py --binary target/release/janus
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from uci_pv_legality import Session, multipv_rank, pv_moves

POSITIONS = (
    "startpos",
    "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "fen r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "fen rnbq1rk1/ppp1bppp/4pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQ - 4 6",
    "fen r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 10",
)


def required_length(depth: int) -> int:
    """Return the fewest moves a line reported at `depth` may hold.

    # Arguments

    * `depth` - the line's reported iteration depth

    # Returns

    Half the depth, capped at six moves.
    """
    return min(depth // 2, 6)


def reported_depth(line: str) -> int:
    """Return the `depth` of one `info` line, or zero.

    # Arguments

    * `line` - one line of engine output

    # Returns

    The reported depth, or ``0`` when the line carries none.
    """
    fields = line.split()
    if "string" in fields:
        fields = fields[:fields.index("string")]
    if fields[:1] != ["info"] or "depth" not in fields:
        return 0
    try:
        return int(fields[fields.index("depth") + 1])
    except (IndexError, ValueError):
        return 0


def judged_lines(output: list[str], min_depth: int) -> tuple[int, list[str]]:
    """Judge every rank-one line reported from `min_depth` on.

    # Arguments

    * `output` - the engine's lines for one search
    * `min_depth` - shallowest depth the length rule applies to

    # Returns

    How many lines were judged, and each one that was too short.
    """
    judged, short = 0, []
    for line in output:
        moves = pv_moves(line)
        depth = reported_depth(line)
        if not moves or depth < min_depth or multipv_rank(line) > 1:
            continue
        judged += 1
        if len(moves) < required_length(depth):
            short.append(f"depth {depth}: {len(moves)} moves, {required_length(depth)} required")
    return judged, short


def search(session: Session, position: str, depth: int) -> tuple[str, list[str]]:
    """Search one position to `depth` from a fresh game.

    # Arguments

    * `session` - engine process to search with
    * `position` - `position` command argument
    * `depth` - `go depth` argument

    # Returns

    The move played and every line the engine emitted before it.
    """
    session.send("ucinewgame")
    session.drain()
    session.send(f"position {position}")
    session.send(f"go depth {depth}")
    output: list[str] = []
    while True:
        line = session.read_line("during a search")
        if line.startswith("bestmove"):
            return line.split()[1], output
        output.append(line.rstrip("\n"))


def main() -> int:
    """Search every position at every thread count and judge the lines.

    # Returns

    Zero when every judged line was long enough, one otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument("--min-depth", type=int, default=12)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    arguments = parser.parse_args()
    if not pathlib.Path(arguments.binary).is_file():
        raise SystemExit(f"no engine binary at {arguments.binary}")

    judged, failures = 0, 0
    for threads in arguments.threads:
        with Session(
            arguments.binary,
            ["Eval value Classical", "Hash value 16", f"Threads value {threads}"],
        ) as session:
            for position in POSITIONS:
                best, output = search(session, position, arguments.depth)
                count, short = judged_lines(output, arguments.min_depth)
                judged += count
                final = [pv_moves(line) for line in output if pv_moves(line)]
                if final and final[-1][0] != best:
                    short.append(f"bestmove {best} is not the last line's {final[-1][0]}")
                if count == 0:
                    short.append(f"no line reported from depth {arguments.min_depth} on")
                for complaint in short:
                    failures += 1
                    print(f"{position} [Threads {threads}]: {complaint}")
    print(f"principal variations: {judged} judged, {failures} failures")
    return 1 if failures or judged == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
