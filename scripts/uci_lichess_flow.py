#!/usr/bin/env python3
"""Play whole games the way lichess-bot drives an engine, with pondering on.

lichess-bot talks UCI through python-chess, and with `ponder: true` the
sequence it sends is not one a match runner sends. Traced from python-chess
1.11.2 (`chess/engine.py`, `UciProtocol.play`) and lichess-bot `df7e730`
(`lib/engine_wrapper.py`, `lib/lichess_bot.py`):

* every game gets a fresh engine process: `uci`, the configured options, and
  before the first search `setoption name Ponder value true`, `ucinewgame`
  and `isready`; later searches send no `isready`;
* a search is `position startpos moves ...` and
  `go wtime W btime B winc I binc I`, both increments always present;
* after `bestmove X ponder Y` come `position ... X Y` and `go ponder` with the
  same clocks plus each side's increment, less the time the engine just used;
* when the opponent then plays `Y`, only `ponderhit` is sent, with no fresh
  clocks; otherwise `stop`, the pondered `bestmove` is read and discarded, and
  a fresh `position` and `go` follow;
* at the end of the game, `stop` if pondering, `isready`, and `quit`.

The opponent alternates between the predicted reply, so the engine gets a
`ponderhit`, and another legal move, so it gets a `stop`. Every game starts
with both knights out and back twice, so the engine is first asked in a
position that has occurred three times: Lichess draws a repetition only on a
claim and lichess-bot never claims, so the engine still owes a move
(`JAN-UCI-006`). That history also keeps lichess-bot's fixed ten-second
first-move rule, which applies below two plies, out of the game.

Checks, per engine move:

* exactly one `bestmove` answers each `go`, `ponderhit` and `stop`, and none
  arrives while a ponder search waits for the opponent;
* the move is legal, and so is the ponder move after it, as judged by a
  second process's `go perft 1 divide`;
* the answer arrives inside the engine's game clock, measured the way Lichess
  measures it: from the opponent's move to the engine's. Each `go` carries
  that clock exactly, without lichess-bot's own `move_overhead` deduction, so
  the bound is tighter than a real bot's.

Before any game, the bot's options are applied once and the engine's own
replies to `isready` are read: a failed load fails the run, and a network
given with `--eval-file` must report that it loaded. A network that does not
load makes the engine refuse every search (`bestmove 0000`), which a live bot
would only find out in a game. Without `--eval-file` the Classical evaluator
is selected explicitly, so no network is needed.

Usage::

    python3 scripts/uci_lichess_flow.py --binary target/release/janus
    python3 scripts/uci_lichess_flow.py --binary /path/to/janus \\
        --eval-file /path/to/nn-fcf986aea78a.nnue --threads 1 --hash 256
"""

from __future__ import annotations

import argparse
from contextlib import closing
import pathlib
import random
import sys
import time

from uci_clock_safety import CLOCK_SLACK_MS, RESPONSE_TIMEOUT_SECONDS, Session
from janus_tools.uci import UciEngine
from janus_tools.uci import refusal

# lichess-bot's 10+0.1 is the reference control; a short game keeps this quick.
START_CLOCK_MS = 10_000
INCREMENT_MS = 100
SHUFFLE = ("g1f3", "g8f6", "f3g1", "f6g8") * 2
# How long the opponent "thinks" while the engine ponders.
OPPONENT_THINK_SECONDS = 0.05
# How long a second answer to one command is waited for after the first.
STRAY_WINDOW_SECONDS = 0.02
# lichess-bot's `uci_options` block from its default configuration, less the
# Syzygy path; `Hash`, `Threads` and the evaluator come from the command line.
UCI_OPTIONS = ("Move Overhead value 100", "UCI_ShowWDL value true")


def preflight(binary: str, options: list[str], eval_file: str | None) -> list[str]:
    """Apply the bot's options once and return what the engine said was wrong.

    lichess-bot sends its `uci_options` at the start of every game and then
    plays; nothing reads the `info string` lines in between. Collect them under
    the shared transport's bounds so refusals become complaints. The process
    closes on success or failure; game sessions still abort on refusals.

    # Arguments

    * `binary` - engine executable
    * `options` - `setoption` arguments, as each game applies them
    * `eval_file` - the configured network, which must report loading, if any

    # Returns

    One complaint per failure line, and one when a configured network never
    reported that it loaded; empty when the options took effect. An engine
    that exits, stalls or floods its output during the exchange yields its
    transport error as the only complaint, so the run fails the same way.
    """
    try:
        with closing(UciEngine("lichess preflight", binary)) as engine:
            engine.send("uci")
            handshake = list(engine.iter_until(lambda line: line == "uciok",
                                               RESPONSE_TIMEOUT_SECONDS, "uciok"))
            for option in options:
                engine.send(f"setoption name {option}")
            engine.send("isready")
            replies = list(engine.iter_until(lambda line: line == "readyok",
                                             RESPONSE_TIMEOUT_SECONDS, "readyok"))
    except UciEngine.error as error:
        return [f"options: {error}"]
    complaints = [f"options: {line}" for line in (*handshake, *replies) if refusal(line)]
    if eval_file is not None and not any(
        line.startswith("info string loaded evaluator") for line in replies
    ):
        complaints.append(f"options: Eval File {eval_file} never reported loading")
    return complaints


def legal_moves(oracle: Session, moves: list[str]) -> list[str]:
    """Return the legal moves after `moves` from the start position.

    # Arguments

    * `oracle` - engine process used only for move generation
    * `moves` - game moves from the standard start

    # Returns

    The legal moves in UCI notation; empty at mate or stalemate.
    """
    oracle.send(f"position startpos moves {' '.join(moves)}".rstrip())
    oracle.send("go perft 1 divide")
    found: list[str] = []
    while True:
        fields = oracle.expect("info string ").split()
        if fields[2:4] == ["perft", "divide"]:
            found.append(fields[4])
        elif fields[2:4] == ["perft", "complete"]:
            return found
        elif fields[2:4] == ["invalid", "position:"]:
            raise SystemExit(f"oracle refused the game: {' '.join(fields)}")


def answer(engine: Session) -> tuple[str, str | None]:
    """Read the one `bestmove` that answers the last command.

    # Arguments

    * `engine` - the playing process

    # Returns

    The move, and the ponder move when one was named.
    """
    fields = engine.expect("bestmove").split()
    ponder = fields[3] if fields[2:3] == ["ponder"] and len(fields) > 3 else None
    return (fields[1] if len(fields) > 1 else ""), ponder


def go_clock(clock: dict[bool, float]) -> str:
    """Return the clock arguments python-chess sends, white first.

    # Arguments

    * `clock` - remaining milliseconds by side, `True` for White

    # Returns

    The `wtime btime winc binc` arguments.
    """
    return (f"wtime {max(1, round(clock[True]))} btime {max(1, round(clock[False]))} "
            f"winc {INCREMENT_MS} binc {INCREMENT_MS}")


def play_game(binary: str, options: list[str], oracle: Session, engine_white: bool,
              plies: int, chooser: random.Random) -> tuple[dict[str, int], list[str]]:
    """Play one game in a fresh engine process.

    # Arguments

    * `binary` - engine executable
    * `options` - `setoption` arguments applied after `uci`
    * `oracle` - move-generation process
    * `engine_white` - whether the engine has the white pieces
    * `plies` - game length cap after the opening shuffle
    * `chooser` - seeded source for the opponent's other moves

    # Returns

    How many moves the engine made, how many followed a `ponderhit` and how
    many a `stop`, and every complaint.
    """
    with Session(binary, options) as engine:
        counts = {"moves": 0, "ponderhit": 0, "stop": 0}
        moves = list(SHUFFLE)
        clock = {True: float(START_CLOCK_MS), False: float(START_CLOCK_MS)}
        complaints: list[str] = []
        pondering: str | None = None
        while len(moves) < len(SHUFFLE) + plies and not complaints:
            legal = legal_moves(oracle, moves)
            if not legal:
                break
            if (len(moves) % 2 == 0) != engine_white:
                others = [mv for mv in legal if mv != pondering] or legal
                hit = pondering in legal and counts["moves"] % 2 == 1
                moves.append(pondering if hit and pondering else chooser.choice(others))
                continue

            where = f"move {len(moves) // 2 + 1} ({'white' if engine_white else 'black'})"
            started = time.monotonic()
            if pondering is not None and moves[-1] == pondering:
                engine.send("ponderhit")
                counts["ponderhit"] += 1
                best, ponder = answer(engine)
            else:
                if pondering is not None:
                    engine.send("stop")
                    counts["stop"] += 1
                    answer(engine)
                    stray = engine.silent_about_moves(STRAY_WINDOW_SECONDS)
                    if stray:
                        complaints.append(f"{where}: second answer to stop: {stray}")
                if counts["moves"] == 0:
                    engine.send("setoption name Ponder value true")
                    engine.send("ucinewgame")
                    engine.ready()
                engine.send(f"position startpos moves {' '.join(moves)}")
                engine.send(f"go {go_clock(clock)}")
                best, ponder = answer(engine)
            used_ms = (time.monotonic() - started) * 1000.0
            counts["moves"] += 1
            if used_ms > clock[engine_white] + CLOCK_SLACK_MS:
                complaints.append(f"{where}: {used_ms:.0f} ms with "
                                  f"{clock[engine_white]:.0f} ms on the clock")
            if best not in legal:
                complaints.append(f"{where}: illegal bestmove '{best}'")
                break
            moves.append(best)
            pondering = None
            if ponder is not None and ponder not in legal_moves(oracle, moves):
                complaints.append(f"{where}: illegal ponder move {ponder} after {best}")
            elif ponder is not None:
                pondering = ponder
                clock = {side: left + INCREMENT_MS for side, left in clock.items()}
                clock[engine_white] = max(clock[engine_white] - used_ms, 1.0)
                engine.send(f"position startpos moves {' '.join(moves + [ponder])}")
                engine.send(f"go ponder {go_clock(clock)}")
                early = engine.silent_about_moves(OPPONENT_THINK_SECONDS)
                if early:
                    complaints.append(f"{where}: answered while pondering: {early}")
                continue
            clock = {side: left + INCREMENT_MS for side, left in clock.items()}
            clock[engine_white] = max(clock[engine_white] - used_ms, 1.0)
        if pondering is not None and not complaints:
            engine.send("stop")
            answer(engine)
        engine.ready()
        return counts, complaints


def main() -> int:
    """Play every game and report.

    # Returns

    Zero when every game was clean, one otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--plies", type=int, default=60)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--hash", type=int, default=64)
    parser.add_argument(
        "--eval-file",
        help="the bot's configured Eval File, played with Eval Auto as the bot "
        "plays it (default: no network, Classical)",
    )
    parser.add_argument("--seed", type=int, default=20261004)
    arguments = parser.parse_args()
    if not pathlib.Path(arguments.binary).is_file():
        raise SystemExit(f"no engine binary at {arguments.binary}")

    evaluator = (
        ["Eval value Auto", f"Eval File value {arguments.eval_file}"]
        if arguments.eval_file is not None
        else ["Eval value Classical"]
    )
    options = [*UCI_OPTIONS, f"Hash value {arguments.hash}", *evaluator,
               f"Threads value {arguments.threads}"]
    complaints = preflight(arguments.binary, options, arguments.eval_file)
    if complaints:
        for complaint in complaints:
            print(complaint)
        print("lichess flow: the configured options did not take effect; no game played")
        return 1
    chooser = random.Random(arguments.seed)
    total = {"moves": 0, "ponderhit": 0, "stop": 0}
    failures = 0
    with Session(arguments.binary, ["Threads value 1"]) as oracle:
        for game in range(arguments.games):
            counts, complaints = play_game(arguments.binary, options, oracle, game % 2 == 0,
                                           arguments.plies, chooser)
            for key, count in counts.items():
                total[key] += count
            for complaint in complaints:
                failures += 1
                print(f"game {game + 1}: {complaint}")
    print(f"lichess flow: {arguments.games} games, {total['moves']} engine moves "
          f"({total['ponderhit']} after ponderhit, {total['stop']} after a missed "
          f"ponder), {failures} failures")
    # A run that never hit or never missed a ponder did not test that path.
    return 1 if failures or not total["ponderhit"] or not total["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
