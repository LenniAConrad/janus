#!/usr/bin/env python3
"""Require that every reported principal variation can actually be played.

A principal variation is assembled from the search's own bookkeeping, and under
`MultiPV` from several roots at once, so a line can name a move that is not
legal in the position it claims to follow — the classic symptom of a
transposition-table move trusted without validation. `uci_fuzz.py` checks the
`bestmove` against a second process; nothing checked the rest of the line.

The engine is its own oracle here: `position ... moves` refuses an illegal move
with `info string invalid position`, so replaying a line into a second process
either succeeds or names the move that could not be played.

Usage::

    python3 scripts/uci_pv_legality.py --binary target/release/janus \\
        --model models/nn-fcf986aea78a.nnue
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from contextlib import ExitStack

from janus_tools.uci import BlockingUci, evaluator_options, refusal

DEFAULT_POSITIONS = (
    "startpos",
    "fen r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
    "fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "fen 4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "fen 8/8/8/8/8/4k3/4p3/4K3 w - - 0 1",
)
# This deliberately sparse corpus includes one legal terminal (stalemate)
# position to ensure the UCI `0000` response is exercised.  Keep terminal
# positions explicit: a missing bestmove is an error everywhere else.
TERMINAL_POSITIONS = frozenset({DEFAULT_POSITIONS[-1]})


def pv_moves(line: str) -> list[str]:
    """Return the moves of one `info` line's principal variation.

    # Arguments

    * `line` - one line of engine output

    # Returns

    The moves after `pv`, or an empty list when the line carries none.
    """
    fields = line.split()
    if "string" in fields:
        fields = fields[:fields.index("string")]
    if fields[:1] != ["info"] or "pv" not in fields:
        return []
    return fields[fields.index("pv") + 1 :]


def multipv_rank(line: str) -> int:
    """Return the `multipv` rank of one `info` line, or zero.

    # Arguments

    * `line` - one line of engine output

    # Returns

    The one-based rank, or ``0`` when the line carries none.
    """
    fields = line.split()
    if "string" in fields:
        fields = fields[:fields.index("string")]
    if fields[:1] != ["info"] or "multipv" not in fields:
        return 0
    try:
        return int(fields[fields.index("multipv") + 1])
    except (IndexError, ValueError):
        return 0


def rejections(lines: list[str]) -> list[str]:
    """Return the engine's complaints about a rejected position command.

    # Arguments

    * `lines` - lines the engine emitted after the command

    # Returns

    Every line reporting an invalid position.
    """
    return [line for line in lines if "invalid position" in line]


def require_accepted(line: str) -> None:
    """Fail verification on explicit configuration or search failure output.

    A rejected replayed position is the check's subject, so the caller counts
    `invalid position` lines with `rejections` instead of stopping on them.
    """
    if refusal(line, tolerated=("invalid position",)) is not None:
        raise SystemExit(f"engine refused PV verification workload: {line.strip()}")


class Session(BlockingUci):
    """One engine process driven over the UCI protocol.

    Every line read is vetted by `require_accepted`; `quit` lets
    `subprocess.TimeoutExpired` propagate.
    """

    def __init__(self, binary: str, options: list[str]) -> None:
        """Apply options; failed setup reaps the child before losing ownership."""
        super().__init__(binary)
        with ExitStack() as startup:
            startup.callback(self.quit, force=True)
            self.send("uci")
            self.expect("uciok")
            for option in options:
                self.send(f"setoption name {option}")
            self.drain()
            startup.pop_all()

    def accept(self, line: str) -> None:
        """Fail PV verification on a refusal diagnostic."""
        require_accepted(line)

    def drain(self) -> list[str]:
        """Return everything the engine said before answering `isready`."""
        self.send("isready")
        said: list[str] = []
        while True:
            line = self.read_line("before answering")
            if line.startswith("readyok"):
                return said
            said.append(line.rstrip("\n"))

    def search(self, position: str, budget: str) -> tuple[str, list[list[str]], dict[int, list[str]]]:
        """Search one position.

        # Returns

        The move played, every line reported, and the deepest complete
        iteration's lines by `multipv` rank.
        """
        self.send(f"position {position}")
        self.send(f"go {budget}")
        reported: list[list[str]] = []
        by_depth: dict[int, dict[int, list[str]]] = {}
        while True:
            line = self.read_line("during a search")
            moves = pv_moves(line)
            if moves:
                reported.append(moves)
                fields = line.split()
                rank = multipv_rank(line)
                if rank and "depth" in fields:
                    depth = int(fields[fields.index("depth") + 1])
                    by_depth.setdefault(depth, {})[rank] = moves
            if line.startswith("bestmove"):
                deepest = by_depth[max(by_depth)] if by_depth else {}
                return line.split()[1], reported, deepest


def main() -> int:
    """Replay every reported line through a second process.

    # Returns

    Zero when every line was accepted, one otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", help="network UpstreamNNUE loads; unused by --eval Classical")
    parser.add_argument(
        "--eval",
        choices=("UpstreamNNUE", "Classical"),
        default="UpstreamNNUE",
        help="evaluator the searches use (default: %(default)s); `Classical` "
        "needs no --model",
    )
    parser.add_argument("--nodes", type=int, default=20_000)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--multipv", type=int, nargs="+", default=[1, 3])
    parser.add_argument(
        "--search",
        default="AlphaBeta",
        help="search to test (default: %(default)s). `MCTS` ships enabled and "
        "builds its principal variation from its tree rather than from a "
        "PV table, which is a different mechanism this check had never seen",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="searcher thread count (default: %(default)s); above one the "
        "principal variation is assembled while helpers share the table, which "
        "is the case this check could not reach while the count was fixed at one",
    )
    arguments = parser.parse_args()
    if not pathlib.Path(arguments.binary).is_file():
        raise SystemExit(f"no engine binary at {arguments.binary}")
    options = evaluator_options(arguments.eval, arguments.model) + ["Hash value 16"]
    pv_checked, best_checked, rejected = 0, 0, 0
    with Session(
        arguments.binary,
        options + [f"Threads value {arguments.threads}", f"Search value {arguments.search}"],
    ) as searcher, Session(arguments.binary, options) as oracle:
        for multipv in arguments.multipv:
            searcher.send(f"setoption name MultiPV value {multipv}")
            searcher.drain()
            for position in DEFAULT_POSITIONS:
                for budget in (f"nodes {arguments.nodes}", f"depth {arguments.depth}"):
                    searcher.send("ucinewgame")
                    searcher.drain()
                    best, reported, ranked = searcher.search(position, budget)
                    # A cancelled search may return a legal fallback bestmove before
                    # completing an iteration, so it has no PV to report.  The
                    # fallback is still replayed below; reject only a missing move.
                    if best == "0000" and position not in TERMINAL_POSITIONS:
                        rejected += 1
                        print(f"{position} [{budget}, MultiPV {multipv}]: "
                              "no legal bestmove for a nonterminal position")
                    elif best == "0000":
                        print(f"{position} [{budget}, MultiPV {multipv}]: "
                              "terminal position has no bestmove")
                    elif not reported:
                        print(f"{position} [{budget}, MultiPV {multipv}]: "
                              "bestmove-only fallback; no completed PV iteration")
                    # Two things a GUI relies on: the move played is the one shown
                    # first, and each rank opens with a different move.
                    if ranked.get(1) and ranked[1][0] != best and best != "0000":
                        rejected += 1
                        print(f"{position} [{budget}, MultiPV {multipv}]: bestmove {best} "
                              f"is not rank 1's {ranked[1][0]}")
                    firsts = [moves[0] for rank, moves in sorted(ranked.items()) if moves]
                    if len(set(firsts)) != len(firsts):
                        rejected += 1
                        print(f"{position} [{budget}, MultiPV {multipv}]: repeated root move "
                              f"in {firsts}")
                    # Earlier iterations are observable too; replay every PV.
                    replays = [(moves, True) for moves in reported]
                    if best != "0000":
                        replays.append(([best], False))
                    for moves, is_pv in replays:
                        oracle.send(f"position {position} moves {' '.join(moves)}")
                        complaints = rejections(oracle.drain())
                        if is_pv:
                            pv_checked += 1
                        else:
                            best_checked += 1
                        if complaints:
                            rejected += 1
                            print(
                                f"{position} [{budget}, MultiPV {multipv}]: "
                                f"{' '.join(moves)}\n  {complaints[0]}"
                            )
    print(
        f"principal variations: {pv_checked} replayed, "
        f"bestmoves: {best_checked} replayed, {rejected} rejected"
    )
    # Bestmove replays alone prove nothing about PV output: an engine that
    # stopped emitting `info ... pv` would otherwise pass.
    if pv_checked == 0:
        print("no search reported a principal variation; nothing was checked")
        return 1
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
