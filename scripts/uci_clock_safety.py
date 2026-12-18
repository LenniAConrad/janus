#!/usr/bin/env python3
"""Require that a search answers inside the clock it was given.

Losing on time forfeits the whole game, and nothing in this repository checked
the bound directly: the ladder measures Elo, which mixes a forfeit in with every
other way to lose. The searcher's own budget arithmetic has unit tests; what
was untested is the chain from a `go wtime ...` line to the moment `bestmove`
appears, which is where a protocol stall, an unbounded extension, or a worker
that ignores the deadline would show up.

The check drives one process and times each answer from the `go` line to
`bestmove`. Two bounds, because only both together mean anything:

* **never late** — every answer arrives inside the remaining clock, and inside
  a `movetime` plus a tolerance;
* **not asleep** — a search given a full second and an increment must actually
  use some of it, so a build that answers everything instantly fails instead of
  passing every deadline trivially.

A terminal position is exempt from the second bound: a checkmated root has no
move to think about and answers in microseconds, correctly.

Usage::

    python3 scripts/uci_clock_safety.py --binary target/release/janus \\
        --model /path/to/nn-fcf986aea78a.nnue   # see scripts/fetch_network.sh
    python3 scripts/uci_clock_safety.py --binary target/release/janus \\
        --eval Classical --movetime-slack 0     # no network; st= rules
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import queue
import sys
import time
from collections.abc import Iterator

from janus_tools.uci import UciEngine, validate_timeout
from janus_tools.uci import refusal

# A scheduling hiccup on a loaded host costs a few milliseconds and is not the
# defect this looks for; a searcher that ignores its deadline overshoots by far
# more than this, and the smallest clock below is 25 ms.
CLOCK_SLACK_MS = 25.0
# `movetime` is a deadline the engine takes `Move Overhead` out of (in full,
# keeping at least a quarter of it, `JAN-TM-01`), so it gets the same scheduling allowance as a
# clock. `--movetime-slack 0` holds it to the zero margin Cute Chess's and
# fastchess's `st=` controls give by default.
MOVETIME_SLACK_MS = CLOCK_SLACK_MS
# The floor for the "not asleep" arm: one second and a 100 ms increment.
AWAKE_CLOCK_MS = 1_000
AWAKE_INCREMENT_MS = 100
AWAKE_FLOOR_MS = 15.0

POSITIONS = (
    ("start", "startpos", True),
    (
        "kiwipete",
        "fen r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
        True,
    ),
    # A checkmated root: it must answer, and it must answer at once.
    (
        "mated",
        "fen rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
        False,
    ),
    ("endgame", "fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", True),
)
CLOCKS = (25, 100, 250, AWAKE_CLOCK_MS)
INCREMENTS = (0, AWAKE_INCREMENT_MS)
MOVETIMES = (10, 50, 200)
# A ponder search runs on the opponent's time; `ponderhit` hands it the clock
# that came with `go ponder`, and the GUI times the answer from `ponderhit`
# (`JAN-UCI-016`). The opponent "thinks" this long before playing the
# predicted move.
PONDER_CLOCKS = (100, 250, AWAKE_CLOCK_MS)
PONDER_WAIT_MS = 30
# A movetime answer that misses its bound is put down to the host, not the
# engine, only when all four hold (`JAN-FLAKE-CLOCK-LOAD`): the engine's own
# last `info ... time` is inside the bound, the wall clock is not, `bestmove`
# arrived within the slack of that `info` line, and the one-minute load
# average exceeds this many runnable tasks per CPU. The engine writes its last
# `info` and `bestmove` back to back, so a gap between their arrivals is the
# engine's (`JAN-REVIEW-CLOCKLOAD-BOUND`); a delay before the `info` arrived
# cannot be told from scheduling on such a host. Below the threshold, and
# without a load average (Windows), every overshoot fails. Clocked searches and
# ponderhits are judged strictly at any load: losing on time is the defect
# this check exists for.
HOST_LOAD_PER_CPU = 1.5
# Bounds transport failure, independently of the tighter measured verdicts.
# All current search arms are at most one second; setup gets the same allowance.
RESPONSE_TIMEOUT_SECONDS = 30.0


def clock_verdict(elapsed_ms: float, clock_ms: int) -> str:
    """Return the complaint about one clocked answer, or the empty string.

    # Arguments

    * `elapsed_ms` - measured time from `go` to `bestmove`
    * `clock_ms` - remaining clock the search was given

    # Returns

    A one-line complaint, or `""` when the answer was inside the clock.
    """
    if elapsed_ms > clock_ms + CLOCK_SLACK_MS:
        return f"answered in {elapsed_ms:.1f} ms with {clock_ms} ms on the clock"
    return ""


def movetime_verdict(
    elapsed_ms: float, movetime_ms: int, slack_ms: float = MOVETIME_SLACK_MS
) -> str:
    """Return the complaint about one `movetime` answer, or the empty string.

    # Arguments

    * `elapsed_ms` - measured time from `go` to `bestmove`
    * `movetime_ms` - requested per-move time
    * `slack_ms` - how far past `movetime` an answer may arrive

    # Returns

    A one-line complaint, or `""` when the answer was close enough.
    """
    if elapsed_ms > movetime_ms + slack_ms:
        return f"answered in {elapsed_ms:.1f} ms for movetime {movetime_ms}"
    return ""


def reported_time_ms(line: str) -> float | None:
    """Return the search time an `info` line reports.

    # Arguments

    * `line` - one line of engine output

    # Returns

    The `time` field in milliseconds, or `None` for any other line, an
    `info string`, or a line without a readable `time`.
    """
    words = line.split()
    if len(words) < 2 or words[0] != "info" or words[1] == "string" or "time" not in words:
        return None
    try:
        return float(words[words.index("time") + 1])
    except (IndexError, ValueError):
        return None


def host_load_per_cpu() -> float | None:
    """Return the one-minute load average per CPU, or `None` where there is none."""
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        return None
    return load / (os.cpu_count() or 1)


def movetime_judgement(
    elapsed_ms: float,
    engine_ms: float | None,
    gap_ms: float | None,
    movetime_ms: int,
    slack_ms: float,
    load_per_cpu: float | None,
) -> tuple[str, str]:
    """Judge one `movetime` answer, putting a late one down to the host only
    as [`HOST_LOAD_PER_CPU`] allows.

    # Arguments

    * `elapsed_ms` - measured time from `go` to `bestmove`
    * `engine_ms` - the engine's last reported search time, if any
    * `gap_ms` - time from the arrival of that report to `bestmove`'s, if any
    * `movetime_ms` - requested per-move time
    * `slack_ms` - how far past `movetime` an answer may arrive
    * `load_per_cpu` - the host's load average per CPU, if known

    # Returns

    A complaint and a host-load note, at most one of them nonempty.
    """
    complaint = movetime_verdict(elapsed_ms, movetime_ms, slack_ms)
    if not complaint:
        return "", ""
    reported = "no time" if engine_ms is None else f"{engine_ms:.0f} ms"
    if gap_ms is not None and gap_ms > slack_ms:
        reported += f", then bestmove {gap_ms:.0f} ms after that report"
    if (
        engine_ms is not None
        and engine_ms <= movetime_ms + slack_ms
        and gap_ms is not None
        and gap_ms <= slack_ms
        and load_per_cpu is not None
        and load_per_cpu > HOST_LOAD_PER_CPU
    ):
        return "", (
            f"HOST-LOAD: {complaint}, but the engine reported {reported}; "
            f"load {load_per_cpu:.2f} per CPU"
        )
    return f"{complaint} (the engine reported {reported})", ""


class Session(UciEngine):
    """One bounded UCI transport retaining each complete record's arrival time."""

    # Write failures and write timeouts end the run like `_abort` does, as a
    # `SystemExit` carrying the message, not as a `RuntimeError` traceback that
    # callers waiting on `SystemExit` (`uci_soak.py`) would miss.
    error = SystemExit

    def __init__(self, binary: str, options: list[str]) -> None:
        """Start the shared transport and apply options; failed setup closes it."""
        # The search time of the last `info` line read and when it arrived,
        # and when the line `expect` last returned arrived, for the host-load
        # judgement of a late `movetime` answer.
        self.reported_ms: float | None = None
        self.reported_arrival: float | None = None
        self.arrival = 0.0
        super().__init__("clock verifier", binary)
        try:
            self.send("uci")
            self.expect("uciok")
            for option in options:
                self.send(f"setoption name {option}")
            self.ready()
        except BaseException:
            self.close()
            raise

    def _publish(self, line: str | None) -> None:
        """Stamp complete records before shared queue backpressure can delay them."""
        super()._publish(None if line is None else (line, time.monotonic()))

    def _abort(self, message: str) -> None:
        """Release this verifier's transport and reap its child before failing."""
        self.close()
        raise SystemExit(message)

    def _responses(self, seconds: float) -> Iterator[tuple[str, float]]:
        """Yield timestamped replies within one time and output budget.

        Silence ends iteration. Invalid waits, EOF, malformed output, excess
        chatter and explicit refusals close the transport and raise SystemExit.
        Read-ahead and record size use the shared transport's independent bounds.
        """
        try:
            validate_timeout(seconds)
        except ValueError as error:
            self._abort(str(error))
        deadline = time.monotonic() + seconds
        characters = records = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            try:
                item = self.lines.get(timeout=remaining)
            except queue.Empty:
                return
            if item is None:
                self._abort(self._read_error or "engine exited before answering")
            line, arrival = item
            characters += len(line)
            records += 1
            if characters > self.max_exchange_chars or records > self.max_exchange_lines:
                self._abort("output exceeds exchange limit")
            if message := refusal(line):
                self._abort(f"engine refused request: {message}")
            yield line, arrival

    def expect(self, prefix: str) -> str:
        """Read to `prefix` under one budget; transport failures abort and reap."""
        for line, arrival in self._responses(RESPONSE_TIMEOUT_SECONDS):
            reported = reported_time_ms(line)
            if reported is not None:
                self.reported_ms = reported
                self.reported_arrival = arrival
            if line.startswith(prefix):
                self.arrival = arrival
                return line
        self._abort(f"timeout waiting for {prefix}")

    def info_gap_ms(self) -> float | None:
        """Return the milliseconds from the last timed `info` line's arrival to
        the arrival of the line `expect` last returned, or `None` without one."""
        if self.reported_arrival is None:
            return None
        return (self.arrival - self.reported_arrival) * 1000.0

    def silent_about_moves(self, seconds: float) -> str:
        """Return the `bestmove` line the engine sends within `seconds`, if any.

        # Arguments

        * `seconds` - how long to listen; other lines are read and dropped

        # Returns

        The offending line, or `""` when none arrived.
        Explicit refusals abort and reap instead of being discarded as chatter.
        """
        for line, _ in self._responses(seconds):
            if line.startswith("bestmove"):
                return line
        return ""

    def ready(self) -> None:
        """Wait for the engine to finish what it was told to do."""
        self.send("isready")
        self.expect("readyok")

    def timed_search(self, position: str, budget: str) -> tuple[float, str]:
        """Search one position and return the elapsed milliseconds and move."""
        self.send("ucinewgame")
        self.ready()
        self.send(f"position {position}")
        self.ready()
        self.reported_ms = None
        self.reported_arrival = None
        started = time.monotonic()
        self.send(f"go {budget}")
        best = self.expect("bestmove")
        return (self.arrival - started) * 1000.0, best.split()[1]

    def timed_ponderhit(self, position: str, clock: int) -> tuple[float, str, str]:
        """Ponder one position, hit it, and time `ponderhit` to `bestmove`.

        The engine must stay silent about a move while it ponders: a
        `bestmove` before `ponderhit` would be read as an instant answer to
        it, so the wait listens for one and returns it
        (`JAN-REVIEW-PONDER-EARLY-BESTMOVE`).

        # Arguments

        * `position` - the `position` arguments, as if after the predicted move
        * `clock` - both sides' remaining milliseconds, no increment

        # Returns

        The milliseconds from `ponderhit` to `bestmove`, the move, and any
        `bestmove` line sent while pondering (`""` when none was).
        """
        self.send("ucinewgame")
        self.ready()
        self.send(f"position {position}")
        self.ready()
        self.send(f"go ponder wtime {clock} btime {clock} winc 0 binc 0")
        early = self.silent_about_moves(PONDER_WAIT_MS / 1000.0)
        started = time.monotonic()
        self.send("ponderhit")
        best = self.expect("bestmove")
        return (self.arrival - started) * 1000.0, best.split()[1], early

    def quit(self) -> None:
        """Close shared transport, draining queued output and reaping this child."""
        self.close()


def main() -> int:
    """Time every arm and report every answer that broke a bound.

    # Returns

    Zero when every answer was inside its clock and the engine used the clock
    it was given, one otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument(
        "--model", help="the network UpstreamNNUE loads; required unless --eval Classical"
    )
    parser.add_argument(
        "--eval",
        choices=("UpstreamNNUE", "Classical"),
        default="UpstreamNNUE",
        help="evaluator the searches use (default: %(default)s)",
    )
    parser.add_argument(
        "--movetime-slack",
        type=float,
        default=MOVETIME_SLACK_MS,
        help="milliseconds a movetime answer may arrive late (default: %(default)s); "
        "0 is the margin an st= control gives",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="searcher thread count (default: %(default)s). `FIX-20260914-659` "
        "was a clock defect that only appeared above one: helpers checked their "
        "hard deadline only, so joining them held `bestmove` 411 ms past a "
        "finished search. Nothing guards that fix while this stays at one",
    )
    arguments = parser.parse_args()
    if not pathlib.Path(arguments.binary).is_file():
        raise SystemExit(f"no engine binary at {arguments.binary}")
    evaluator = [f"Eval value {arguments.eval}"]
    if arguments.eval == "UpstreamNNUE":
        if arguments.model is None or not pathlib.Path(arguments.model).is_file():
            raise SystemExit(f"no network at {arguments.model}")
        evaluator.insert(0, f"Eval File value {arguments.model}")

    options = evaluator + ["Hash value 16", f"Threads value {arguments.threads}"]
    complaints: list[str] = []
    host_load: list[str] = []
    searches = 0
    # The closest any answer came to its clock; negative is time to spare.
    worst = -math.inf
    awake: list[float] = []
    with Session(arguments.binary, options) as session:
        for name, position, thinks in POSITIONS:
            for clock in CLOCKS:
                for increment in INCREMENTS:
                    budget = f"wtime {clock} btime {clock} winc {increment} binc {increment}"
                    elapsed, best = session.timed_search(position, budget)
                    searches += 1
                    worst = max(worst, elapsed - clock)
                    if arguments.verbose:
                        print(f"  {name} clock={clock} inc={increment}: {elapsed:.1f} ms {best}")
                    complaint = clock_verdict(elapsed, clock)
                    if complaint:
                        complaints.append(f"{name} [{budget}]: {complaint}")
                    if thinks and clock == AWAKE_CLOCK_MS and increment == AWAKE_INCREMENT_MS:
                        awake.append(elapsed)
            for movetime in MOVETIMES:
                elapsed, best = session.timed_search(position, f"movetime {movetime}")
                searches += 1
                if arguments.verbose:
                    print(f"  {name} movetime={movetime}: {elapsed:.1f} ms {best}")
                complaint, note = movetime_judgement(
                    elapsed,
                    session.reported_ms,
                    session.info_gap_ms(),
                    movetime,
                    arguments.movetime_slack,
                    host_load_per_cpu(),
                )
                if complaint:
                    complaints.append(f"{name} [movetime {movetime}]: {complaint}")
                if note:
                    host_load.append(f"{name} [movetime {movetime}]: {note}")

    # Pondering, in a session that enables it as a GUI does. A checkmated root
    # answers `go ponder` at once, which is the lichess-flow check's business.
    with Session(arguments.binary, options + ["Ponder value true"]) as pondering:
        for name, position, thinks in POSITIONS:
            if not thinks:
                continue
            for clock in PONDER_CLOCKS:
                elapsed, best, early = pondering.timed_ponderhit(position, clock)
                searches += 1
                if early:
                    complaints.append(
                        f"{name} [go ponder wtime {clock}]: answered while pondering: {early}"
                    )
                worst = max(worst, elapsed - clock)
                if arguments.verbose:
                    print(f"  {name} ponderhit clock={clock}: {elapsed:.1f} ms {best}")
                complaint = clock_verdict(elapsed, clock)
                if complaint:
                    complaints.append(f"{name} [go ponder wtime {clock}, ponderhit]: {complaint}")

    # The other half of the contract: a search with a real clock must use it.
    for elapsed in awake:
        if elapsed < AWAKE_FLOOR_MS:
            complaints.append(
                f"a search with {AWAKE_CLOCK_MS} ms and a {AWAKE_INCREMENT_MS} ms increment "
                f"answered in {elapsed:.1f} ms, which is not a search"
            )
    for complaint in complaints:
        print(complaint)
    for note in host_load:
        print(note)
    print(
        f"clock safety: {searches} searches, {len(complaints)} broke a bound, "
        f"{len(host_load)} late movetime answers put down to host load; "
        f"closest approach to the remaining clock {worst:+.1f} ms"
    )
    return 1 if complaints else 0


if __name__ == "__main__":
    sys.exit(main())
