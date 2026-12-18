#!/usr/bin/env python3
"""Stream independent FEN analyses through one bounded, long-lived Janus process.

JSONL preserves raw UCI reports and explicit completion boundaries. No chess
rules or score conversion live here: Janus validates each FEN. See the UCI
quickstart for the record contract, limits and external worker-pool guidance.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import signal
import stat
import sys
from collections.abc import Iterator
from typing import TextIO

from janus_tools.artifact import sha256_stream
from janus_tools.uci import UciEngine, evaluator_options, refusal, validate_timeout

# Bound input independently of the transport's output limits. Normal FENs are
# much shorter; the engine remains the only authority on board legality.
MAX_FEN_CHARS = 1024
MOVE = r"(?:0000|[a-h][1-8][a-h][1-8][qrbn]?)"
BESTMOVE = re.compile(rf"bestmove ({MOVE})(?: ponder ({MOVE}))?")


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Admit evaluator, search budgets and platform-safe waits before child startup.

    Nodes must fit Janus's unsigned 64-bit wire field. The engine remains the
    authority on advertised option ranges and the supported depth ceiling.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=pathlib.Path, required=True)
    parser.add_argument("--eval", choices=("Classical", "UpstreamNNUE", "CompactNNUE",
                                           "SF19NNUE", "SMALLNNUE"), required=True)
    parser.add_argument("--model", type=pathlib.Path)
    limits = parser.add_mutually_exclusive_group(required=True)
    limits.add_argument("--nodes", type=int)
    limits.add_argument("--depth", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--hash-mib", type=int, default=32)
    parser.add_argument("--multipv", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=60,
                        help="seconds per setup/barrier/search exchange (default: 60)")
    args = parser.parse_args(argv)
    for name in ("nodes", "depth", "threads", "hash_mib", "multipv"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.nodes is not None and args.nodes > (1 << 64) - 1:
        parser.error(f"--nodes must be at most {(1 << 64) - 1}")
    try:
        validate_timeout(args.timeout)
    except ValueError as error:
        parser.error(f"--timeout: {error}")
    if args.eval == "Classical" and args.model is not None:
        parser.error("Classical does not use --model")
    if args.eval != "Classical" and args.model is None:
        parser.error("a neural evaluator requires --model")
    return args


def file_identity(path: pathlib.Path) -> dict[str, str]:
    """Hash a regular input in bounded memory, checking the opened descriptor.

    A nonblocking POSIX open lets the descriptor check reject a replacement
    FIFO without waiting for a writer. Regular-file reads remain unchanged;
    callers still keep startup files immutable throughout the session.
    """
    path = path.resolve()
    if not path.is_file() or any(ord(char) < 32 or ord(char) == 127 for char in str(path)):
        raise ValueError("engine/model must be a regular file with a single-line path")
    with open(path, "rb", opener=lambda name, flags: os.open(
            name, flags | getattr(os, "O_NONBLOCK", 0))) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("engine/model must be a regular file")
        return {"path": str(path), "sha256": sha256_stream(stream)}


def fens(stream: TextIO) -> Iterator[str]:
    """Yield six-field ASCII records; reject excess length or command delimiters.

    LF/CRLF and a final line without a newline are accepted. Blank records fail.
    Reject the UCI moves delimiter so a record cannot append position history.
    Board, counters and side-to-move validity are checked by the engine, never
    duplicated here. Reading one bounded record does not load the whole corpus.
    """
    while True:
        line = stream.readline(MAX_FEN_CHARS + 3)
        if not line:
            return
        fen = line.removesuffix("\n").removesuffix("\r")
        if len(fen) > MAX_FEN_CHARS or any(not 32 <= ord(char) <= 126 for char in fen):
            raise ValueError("FEN record exceeds limit or contains non-printable ASCII")
        fields = fen.split()
        if len(fields) != 6 or "moves" in fields:
            raise ValueError("each input record must contain one six-field FEN")
        yield fen


class AnalysisEngine(UciEngine):
    """Validate each exchange and reject search output outside its active search."""

    def exchange(self, sentinel: str, timeout: float, searching: bool = False) -> Iterator[str]:
        """Yield raw records through an exact token under one transport budget.

        A bestmove is legal only during a search; info carrying structured
        search fields is likewise refused during readiness and setup. This
        catches queued duplicates before the next position can consume them.
        A depth clamp fails the exchange: requested-limit provenance must not
        describe a position completed under a changed search budget.
        """
        for line in self.iter_until(lambda record: record.split(" ", 1)[0] == sentinel,
                                    timeout, sentinel):
            message = refusal(line)
            if message:
                raise RuntimeError(f"Janus refused the request: {message}")
            if line.startswith("info string go depth clamped to "):
                raise RuntimeError(f"Janus changed the requested search budget: {line}")
            token = line.split(" ", 1)[0]
            if token == "bestmove":
                if not searching or BESTMOVE.fullmatch(line) is None:
                    raise RuntimeError(f"unexpected or malformed bestmove: {line}")
            elif searching and token in ("readyok", "uciok", "id", "option"):
                raise RuntimeError(f"unexpected search response: {line}")
            elif not searching and token == "info" and not line.startswith("info string "):
                raise RuntimeError(f"stale search output: {line}")
            if token == sentinel and line != sentinel and sentinel != "bestmove":
                raise RuntimeError(f"malformed response: {line}")
            yield line


def analyse(args: argparse.Namespace, source: TextIO, output: TextIO) -> int:
    """Stream a session and per-position events; close the child on every exit.

    A position completes only after bestmove and the following ready barrier.
    Failure leaves no position-complete/session-end record for unfinished work;
    already completed positions remain usable. Session end also requires a zero
    engine exit and a finished output reader without framing failures. Check these
    only after successful analysis so cleanup cannot replace an earlier error.
    Attempt shutdown on every exit; a shutdown exception propagates only when
    analysis succeeded, preserving input/output failures and cancellation.
    Hashes describe startup files;
    callers must keep the binary/model immutable for the session's duration.
    """
    binary = file_identity(args.engine)
    model = file_identity(args.model) if args.model is not None else None
    options = evaluator_options(args.eval, model["path"] if model else None)
    options += ["Search value AlphaBeta", f"Threads value {args.threads}",
                f"Hash value {args.hash_mib}", f"MultiPV value {args.multipv}",
                "UCI_ShowWDL value true"]
    limit = f"nodes {args.nodes}" if args.nodes is not None else f"depth {args.depth}"

    def emit(kind: str, **fields: object) -> None:
        """Flush each event so downstream consumers never need an in-memory corpus."""
        print(json.dumps({"type": kind, **fields}, ensure_ascii=True), file=output, flush=True)

    count = 0
    with AnalysisEngine("Janus", pathlib.Path(binary["path"])) as engine:
        engine.send("uci")
        handshake = list(engine.exchange("uciok", args.timeout))
        for option in options:
            engine.send("setoption name " + option)
        engine.send("isready")
        setup = list(engine.exchange("readyok", args.timeout))
        emit("session", schema="janus-analysis/v1", engine=binary, model=model,
             options=options, go=limit, timeout_seconds=args.timeout,
             reset="ucinewgame per position", handshake=handshake, setup=setup,
             score_perspective="side to move")
        for count, fen in enumerate(fens(source), 1):
            engine.send("ucinewgame")
            engine.send("isready")
            for _ in engine.exchange("readyok", args.timeout):
                pass
            engine.send("position fen " + fen)
            engine.send("isready")
            for _ in engine.exchange("readyok", args.timeout):
                pass
            emit("position", index=count, fen=fen)
            engine.send("go " + limit)
            for line in engine.exchange("bestmove", args.timeout, searching=True):
                emit("uci", index=count, line=line)
                if line.startswith("bestmove "):
                    bestmove = line
            engine.send("isready")
            for _ in engine.exchange("readyok", args.timeout):
                pass
            emit("complete", index=count, bestmove=bestmove)
    if engine.process.returncode != 0:
        raise RuntimeError(f"Janus exited with {engine.process.returncode} during shutdown")
    if engine.pump.is_alive():
        raise RuntimeError("Janus output did not finish during shutdown")
    if engine._read_error is not None:
        raise RuntimeError(f"Janus output failed during shutdown: {engine._read_error}")
    emit("end", positions=count)
    return count


def main(argv: list[str] | None = None) -> int:
    """Stream FEN/JSONL and unwind owned children on interactive/POSIX cancellation.

    POSIX SIGTERM uses the same cleanup as Ctrl-C; repeated termination waits
    for the existing bounded shutdown. Restore the caller's handler on exit.
    Failures exit one; interruption exits 128 plus its signal, without an end.
    """
    args = arguments(argv)
    interrupted = signal.SIGINT

    def terminate(signum: int, _frame: object) -> None:
        """Unwind once so another SIGTERM cannot interrupt the child's cleanup."""
        nonlocal interrupted
        interrupted = signum
        signal.signal(signum, signal.SIG_IGN)
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, terminate) if os.name == "posix" else None
    try:
        analyse(args, sys.stdin, sys.stdout)
    except (OSError, UnicodeError, ValueError, RuntimeError) as error:
        print(f"analysis failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("analysis interrupted", file=sys.stderr)
        return 128 + interrupted
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
