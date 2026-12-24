#!/usr/bin/env python3
"""Fuzz Janus's UCI surface with random command sequences and check invariants.

It found `FIX-20260915-671`, which hand-picked probes had not. Commands come
from a small grammar mixing well-formed and hostile input; after each one:

* the process must still be alive;
* `isready` must be answered with `readyok`, even mid-search;
* a finite `go` must produce a `bestmove`, or produce one after `stop` (bare
  `go`, increments only and `movestogo` are unbounded here as in Stockfish);
* a `bestmove` other than `0000` must be legal in the position `d` reported
  just before the `go`, judged by a second Janus process's `position` parser
  running in the same `UCI_Chess960` dialect.

A quarter of `position` commands continue a game built from the engine's own
legal answers, and some FENs are randomly mutated. Output is `FAULT:` lines and
one summary line of counters; the exit status is 1 if any fault occurred.
"""

from __future__ import annotations

import argparse
import collections
import random
import re
import subprocess
import sys
from typing import Callable, Optional

from janus_tools.uci import UciEngine, evaluator_options

READY_TIMEOUT = 10.0
GO_TIMEOUT = 20.0
QUIT_TIMEOUT = 15.0
# How long a search with no limit of its own is left running before `stop`.
# It only has to be long enough that an engine which *would* have answered by
# itself gets the chance to; `bounds_itself` decides which searches wait this
# long instead of `GO_TIMEOUT`.
UNBOUNDED_WAIT = 0.75

FENS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/8/8/8/8/8/6k1/4K2R w K - 0 1",
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    "6rk/5Qpp/8/8/8/8/8/6K1 b - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 99 80",
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
)
BAD_FENS = (
    "",
    "8/8/8 w - - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e9 0 1",
    "pppppppp/8/8/8/8/8/8/K6k w - - 0 1",
    "K7/8/8/8/8/8/8/7K w - - 0 1",
    "♔" * 20,
)
LEGAL_LINE = tuple("e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8".split())
JUNK_MOVES = ("e2e4", "e7e5", "g1f3", "e1g1", "a7a8q", "e2e5", "0000", "zz99", "h7h8n", "e1h1")
VALID_GO = {
    "depth": (1, 7), "nodes": (1, 30000), "movetime": (1, 250), "wtime": (0, 3000), "btime": (0, 3000),
    "winc": (0, 100), "binc": (0, 100), "movestogo": (1, 40), "mate": (1, 3),
}
BAD_NUMBERS = ("0", "-1", "99999999999999999999", "abc", "", "3.5", "-0")
OTHER = (
    "isready", "ucinewgame", "stop", "ponderhit", "d", "eval", "uci", "debug on", "debug off", "", "   ",
    "garbage line", "go\tdepth\t2", "x" * 5000, "position", "setoption", "register later",
    "position startpos moves " + " ".join(["g1f3", "g8f6", "f3g1", "f6g8"] * 3),
)


def options(model: str, evaluator: str = "UpstreamNNUE") -> list[tuple[str, list[str]]]:
    """Return each fuzzed option with its well-formed value first."""
    return [
        ("Threads", ["1", "2", "4", "0", "1025", "x"]), ("Hash", ["16", "1", "64", "0", "9999999", "q"]),
        ("MultiPV", ["1", "3", "0", "501", "x"]), ("Eval", [evaluator, "UpstreamNNUE", "Classical", "SF19NNUE", "SMALLNNUE", "Bogus", ""]),
        ("Eval File", [model, "/nonexistent.nnue", ""]), ("UCI_Chess960", ["true", "false", "maybe"]),
        ("Move Overhead", ["10", "0", "5000", "-3"]), ("Ponder", ["true", "false"]), ("Clear Hash", [""]),
        ("SyzygyPath", ["", "/nonexistent", "<empty>"]), ("Nonexistent Option", ["1"]),
        ("Search", ["AlphaBeta", "MCTS", "Bogus"]),
        # Spin options nothing else ever set (`TEST-20260918-790`). Each entry
        # leads with an in-range value and then walks off both ends of the
        # declared range, because a spin the engine accepts out of range is a
        # setting a GUI can produce and no other check here would see.
        ("Clock Moves To Go", ["40", "1", "200", "0", "201", "x"]),
        ("Falling Eval Percent", ["0", "25", "50", "-1", "51", "x"]),
        ("Root Fail High Reduction", ["1", "0", "8", "-1", "9", "x"]),
        ("MCTS Tree Nodes", ["219", "218", "0", "1048577", "x"]),
        ("SyzygyCache", ["64", "0", "1024", "-1", "1025", "x"]),
        ("Syzygy50MoveRule", ["true", "false", "maybe"]),
        ("SyzygyProbeDepth", ["1", "100", "0", "101", "x"]),
        ("SyzygyProbeLimit", ["7", "0", "8", "-1", "x"]),
        # The BT4 selection pair, which completes the advertised-option set.
        # Safe to fuzz without touching a device: `apply_bt4_selection` reloads
        # only when a BT4 evaluator is already loaded, and this session never
        # loads one, so the engine records the choice and answers "applies on
        # next BT4 load" (`TEST-20260918-792`). The GPU addendum is not engaged.
        ("BT4 Backend", ["Auto", "CPU", "Nvidia", "AMD", "Intel", "Bogus", ""]),
        ("BT4 Device", ["0", "15", "16", "-1", "x"]),
        ("UCI_ShowWDL", ["true", "false", "maybe"]),
        ("UCI_AnalyseMode", ["true", "false", "maybe"]),
        ("UCI_EngineAbout", ["anything", ""]),
    ]


def rand_number(rng: random.Random, key: str, well_formed: float) -> str:
    """Return a `go` field value, in range with probability `well_formed`."""
    if rng.random() < well_formed:
        low, high = VALID_GO[key]
        return str(rng.randint(low, high))
    return rng.choice(BAD_NUMBERS)


MUTATION_ALPHABET = "pnbrqkPNBRQK12345678/ -wbKQkqabcdefghABCDEFGH09"


def mutate_fen(rng: random.Random, fen: str) -> str:
    """Apply one to three random character substitutions, deletions or duplications."""
    text = list(fen)
    for _ in range(rng.randint(1, 3)):
        index = rng.randrange(len(text))
        operation = rng.random()
        if operation < 0.5:
            text[index] = rng.choice(MUTATION_ALPHABET)
        elif operation < 0.75 and len(text) > 1:
            del text[index]
        else:
            text.insert(index, text[index])
    return "".join(text)


def rand_command(rng: random.Random, model: str, well_formed: float, evaluator: str = "UpstreamNNUE") -> str:
    """Draw one command line from the grammar."""
    roll = rng.random()
    if roll < 0.18:
        kind = rng.random()
        if kind < 0.45 + (well_formed - 0.7):
            line = LEGAL_LINE[: rng.randint(0, len(LEGAL_LINE))]
            return "position startpos" + (" moves " + " ".join(line) if line else "")
        if kind < 0.62:
            return "position fen " + rng.choice(FENS)
        if kind < 0.80:
            return "position fen " + mutate_fen(rng, rng.choice(FENS))
        source = rng.choice(["startpos", "fen " + rng.choice(FENS), "fen " + rng.choice(BAD_FENS), "", "garbage"])
        moves = " ".join(rng.choice(JUNK_MOVES) for _ in range(rng.randint(0, 4)))
        return f"position {source}" + (f" moves {moves}" if rng.random() < 0.6 else "")
    if roll < 0.45:
        parts = ["go"]
        for key in rng.sample(sorted(VALID_GO), rng.randint(0, 4)):
            parts += [key, rand_number(rng, key, well_formed)]
        if rng.random() < 0.08:
            parts.append("infinite")
        if rng.random() < 0.05:
            parts.append("ponder")
        if rng.random() < 0.08 * (1.7 - well_formed):
            parts += ["searchmoves"] + rng.sample(JUNK_MOVES, rng.randint(0, 3))
        if rng.random() < 0.03:
            parts = ["go", "perft", rng.choice(["1", "2", "3", "x", "-2"])]
        return " ".join(parts)
    if roll < 0.60:
        name, values = rng.choice(options(model, evaluator))
        value = values[0] if rng.random() < well_formed else rng.choice(values)
        return f"setoption name {name}" + (f" value {value}" if value or rng.random() < 0.5 else "")
    return rng.choice(OTHER)


def unbounded_shape(command: str) -> str:
    """Strip numbers from a `go` command so its limit shape can be counted."""
    return " ".join(token for token in command.split() if not re.fullmatch(r"-?[0-9.]+|abc", token))


def bounds_itself(command: str, turn: Optional[str] = None) -> bool:
    """Whether a generated search must finish unaided within GO_TIMEOUT.

    The parser saturates long integers. A huge positive budget is finite
    but can outlive a session. Zero nodes means no node limit. Movetime
    overrides the clocks, while either a small depth or a small positive
    node count still bounds an alpha-beta search. With only one clock the
    missing side reads zero. Increments and a positive mate distance alone
    cannot guarantee completion.
    """
    tokens = command.split()
    if any(flag in tokens for flag in ("infinite", "ponder", "perft")):
        return False

    fields = {key: value for key, value in zip(tokens, tokens[1:]) if key in VALID_GO}

    def within(key: str, high: int, low: int = 0) -> bool:
        value = fields.get(key, "")
        if not re.fullmatch(r"[+-]?[0-9]+", value):
            return False
        # Ignore leading zeros without converting arbitrarily long digit strings.
        if value.startswith("-"):
            return key in ("movetime", "wtime", "btime")
        digits = value.lstrip("+0") or "0"
        return len(digits) <= len(str(high)) and low <= int(digits) <= high

    if within("depth", VALID_GO["depth"][1]) or within("nodes", VALID_GO["nodes"][1], 1):
        return True
    if "depth" not in fields and within("mate", 0):
        return True
    # Leave time for scheduling and the first iteration.
    clock_limit = int(GO_TIMEOUT * 500)
    if "movetime" in fields:
        return within("movetime", clock_limit)
    clocks = [key for key in ("wtime", "btime") if key in fields]
    if turn in ("w", "b") and clocks:
        active = f"{turn}time"
        return active not in clocks or within(active, clock_limit)
    return bool(clocks) and all(within(key, clock_limit) for key in clocks)


FEN_PREFIX = "info string d fen "


def is_fen(line: str) -> bool:
    """Identify the final line of one Janus board display."""
    return line.startswith(FEN_PREFIX)


class FuzzTransportError(RuntimeError):
    """A protocol exchange failed before the fuzzer could classify the reply."""


class Engine(UciEngine):
    """Fuzzing adapter with soft waits and bounded panic observation."""

    error = FuzzTransportError
    quit_timeout = QUIT_TIMEOUT

    def __init__(self, binary: str) -> None:
        self.panicked = False
        super().__init__("uci-fuzz", binary, errors="replace", observe_output=self._notice_panic)

    def _notice_panic(self, line: str) -> None:
        """Remember Rust panic diagnostics even during the final drain."""
        if "panick" in line:
            self.panicked = True

    def send(self, line: str) -> None:
        """Leave an already-exited process for the fuzzer's status checks."""
        if self.process.poll() is not None:
            return
        try:
            super().send(line)
        except FuzzTransportError:
            if self._write_error is None:
                raise
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                raise self.error(f"{self.name}: {self._write_error}") from None

    def wait_for(self, predicate: Callable[[str], bool], timeout: float) -> tuple[Optional[str], list[str]]:
        """Return a matching record or a partial transcript on timeout or EOF."""
        matched = None

        def record_match(line: str) -> bool:
            nonlocal matched
            if predicate(line):
                matched = line
            return matched is not None

        seen = list(self.iter_until(record_match, timeout, "fuzz response", allow_incomplete=True))
        return matched, seen


def fuzz(
    binary: str,
    model: Optional[str],
    seed: int,
    commands: int,
    well_formed: float,
    evaluator: str,
    unbounded_wait: float = UNBOUNDED_WAIT,
) -> int:
    """Run one fuzz session and return its fault count.

    `model` may be `None` for `Classical`, which loads no network; the fuzzed
    `Eval File` values then draw from the unreadable ones only. Both engine
    processes are reaped on every exit, including an error mid-session.
    """
    startup = evaluator_options(evaluator, model)
    try:
        with Engine(binary) as engine, Engine(binary) as oracle:
            return fuzz_session(
                engine, oracle, startup, model or "", seed, commands, well_formed, evaluator,
                unbounded_wait,
            )
    except FuzzTransportError as error:
        print("FAULT:", error, flush=True)
        return 1


def fuzz_session(
    engine: Engine,
    oracle: Engine,
    startup: list[str],
    model: str,
    seed: int,
    commands: int,
    well_formed: float,
    evaluator: str,
    unbounded_wait: float,
) -> int:
    """Drive `engine` through one command sequence, judged by `oracle`, and return its fault count.

    `startup` holds the `setoption` payloads that select the evaluator, and
    `model` the network path the grammar draws its `Eval File` values around.
    """
    rng = random.Random(seed)
    for process in (engine, oracle):
        process.send("uci")
        process.wait_for(lambda line: line == "uciok", READY_TIMEOUT)
    for option in startup:
        engine.send(f"setoption name {option}")
    stats: collections.Counter[str] = collections.Counter()
    faults = 0
    pending: Optional[tuple[str, str]] = None
    oracle_failed = False
    game: list[str] = []
    in_game = False

    def fault(message: str) -> None:
        nonlocal faults
        faults += 1
        print("FAULT:", message, flush=True)

    def check_move(line: str, advance_game: bool) -> None:
        nonlocal pending, in_game, oracle_failed
        if pending is None:
            fault(f"unexpected {line!r} without a search")
            return
        request, root = pending
        pending = None
        parts = line.split()
        if len(parts) < 2:
            fault(f"missing bestmove for {request!r}")
            return
        move = parts[1]
        if move in ("0000", "(none)"):
            stats["bestmove_refused_or_none"] += 1
            if advance_game and in_game:
                game.clear()
                stats["games_ended"] += 1
            return
        oracle.send(f"position fen {root} moves {move}")
        oracle.send("isready")
        answer, seen = oracle.wait_for(lambda text: text == "readyok", READY_TIMEOUT)
        if answer is None:
            fault(f"legality oracle did not answer for {move} in {root}")
            oracle_failed = True
        elif any("invalid position" in text for text in seen):
            fault(f"illegal bestmove {move} for {root} after {request!r}")
        else:
            stats["bestmove_checked"] += 1
            if advance_game and in_game:
                game.append(move)
                stats["game_plies_max"] = max(stats["game_plies_max"], len(game))
                in_game = False

    def drain_until(predicate: Callable[[str], bool], timeout: float, advance_game: bool = False) -> bool:
        line, seen = engine.wait_for(predicate, timeout)
        for text in seen:
            if text.startswith("bestmove"):
                check_move(text, advance_game)
        return line is not None

    def drain_move(timeout: float, advance_game: bool = False) -> bool:
        return drain_until(lambda text: text.startswith("bestmove"), timeout, advance_game)

    for _ in range(commands):
        command = rand_command(rng, model, well_formed, evaluator)
        if command.startswith("position") and rng.random() < 0.25:
            command = "position startpos" + (" moves " + " ".join(game) if game else "")
            in_game = True
        elif command.startswith("position") or command.startswith("ucinewgame"):
            in_game = False
        stats["commands"] += 1
        is_go = command.startswith("go") and not command.startswith("go perft")
        # An interrupted go still owns a bestmove. Send its successor
        # before draining that reply to exercise the real queue. A position
        # change during an infinite search is ordered before its readyok,
        # so back-to-back searches share the same root.
        if is_go and pending is None:
            engine.send("d")
            line, replies = engine.wait_for(is_fen, READY_TIMEOUT)
            for reply in replies:
                if reply.startswith("bestmove"):
                    check_move(reply, False)
            if line is None:
                fault(f"missing root position before {command!r}")
                break
            fen = line.removeprefix(FEN_PREFIX)
            if len(fen.split()) != 6 or fen.split()[1] not in ("w", "b"):
                fault(f"malformed root position {fen!r}")
                break
        engine.send(command)
        if engine.process.poll() is not None:
            fault(f"process exited ({engine.process.returncode}) after {command[:80]!r}")
            break
        if is_go and pending is not None:
            stats["go_while_searching"] += 1
            fen = pending[1]
            if not drain_move(GO_TIMEOUT):
                fault(f"no bestmove for prior search before {command!r}")
                break
        if is_go:
            pending = (command, fen)
        if command == "d":
            # A readyok can precede a deferred display. Never let a random
            # display's FEN satisfy the next search's root query.
            if not drain_until(is_fen, READY_TIMEOUT):
                fault("no position after d")
                break
        elif command == "stop" and pending is not None:
            if not drain_move(GO_TIMEOUT):
                fault("no bestmove after stop")
                break
        elif is_go or (command == "ponderhit" and pending is not None):
            request, root = pending
            flags = request.split()
            if command == "ponderhit" and "ponder" in flags:
                flags.remove("ponder")
            if "ponder" not in flags and "infinite" not in flags:
                self_bounding = bounds_itself(" ".join(flags), root.split()[1])
                patience = GO_TIMEOUT if self_bounding else unbounded_wait
                if not drain_move(patience, advance_game=True):
                    engine.send("stop")
                    if not drain_move(GO_TIMEOUT, advance_game=True):
                        fault(f"no bestmove within {patience} s or after stop for {request!r}")
                        break
                    if self_bounding:
                        fault(f"a bounded search needed a stop: {request!r}")
                    stats["unbounded:" + unbounded_shape(request)] += 1
        if command != "isready":
            engine.send("isready")
        if not drain_until(lambda text: text == "readyok", READY_TIMEOUT):
            fault(f"isready unanswered after {command[:80]!r}")
            break
        if re.fullmatch(r"setoption name UCI_Chess960 value (true|false)", command):
            oracle.send(command)
        if oracle_failed:
            break
    engine.send("stop")
    if pending is not None and not faults and not drain_move(GO_TIMEOUT):
        fault("no bestmove after final stop")
    engine.discard_output()
    engine.send("quit")
    try:
        status = engine.process.wait(timeout=QUIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        fault(f"quit did not exit within {QUIT_TIMEOUT:g} s")
        engine.process.kill()
    else:
        if status != 0:
            # A crash during the final stop or quit leaves no readyok to miss.
            fault(f"engine exited with status {status} after quit")
    engine.close()
    if engine.panicked:
        fault("panic in engine output")
    print(f"seed={seed} well_formed={well_formed} faults={faults} {dict(sorted(stats.items()))}")
    return faults


def main(arguments: Optional[list[str]] = None) -> int:
    """Parse arguments and run one session."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", help="network file for --eval; unused by --eval Classical")
    parser.add_argument("--eval", default="UpstreamNNUE", help="evaluator the session selects")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--commands", type=int, default=600)
    parser.add_argument("--well-formed", type=float, default=0.93, help="share of in-range values, 0-1")
    parser.add_argument(
        "--unbounded-wait",
        type=float,
        default=UNBOUNDED_WAIT,
        help="seconds a search with no limit of its own runs before stop",
    )
    parsed = parser.parse_args(arguments)
    return min(
        1,
        fuzz(
            parsed.binary,
            parsed.model,
            parsed.seed,
            parsed.commands,
            parsed.well_formed,
            parsed.eval,
            parsed.unbounded_wait,
        ),
    )


if __name__ == "__main__":
    sys.exit(main())
