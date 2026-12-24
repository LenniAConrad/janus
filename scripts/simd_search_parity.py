#!/usr/bin/env python3
"""Require identical fixed-node NNUE search output across builds.

Runs the portable (pure scalar) Janus binary and one vector-backend binary
(AVX2 via x86-64-v3, or AVX-512 via the explicit
``+avx512f,+avx512bw,+avx512vnni`` feature set) over the upstream-NNUE bench
corpus with the same fixed node budget and compares every search-output line
after removing the machine-dependent ``time`` and ``nps`` fields, dropping the
``currmove`` progress lines a search prints after a wall-clock second of
silence, and collapsing immediately adjacent identical ``info depth`` lines
within each position. A timing-only final update may be emitted by just one
build; its multiplicity is not search parity, and neither is whether a slower
build crossed the progress clock. All other lines and changed search fields
remain visible.
The compile-time SIMD backends are required to be bit-identical, so any
difference in depth, nodes, score, principal variation, or best move fails
the gate.

Automatic discovery may skip (exit 0) when no CURRENT/BIG model is available.
An explicit CLI or environment model path is binding. SMALLNNUE requires
an explicit path. Both engines must report the selected evaluator and the
digest of the same network before their search lines can count.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys
from typing import Optional

from janus_tools import uci as uci_engine
from janus_tools.artifact import sha256_file

# Bench corpus shared with crates/janus-engine/examples/upstream_nnue_bench.rs.
POSITION_FENS = (
    ("start", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    (
        "kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
    ),
    (
        "quiet_middle",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2P1PN2/PPQN1PPP/R1B1KB1R w KQ - 4 8",
    ),
    (
        "tactical_middle",
        "2r2rk1/1bqnbppp/p2ppn2/1p6/3NP3/P1N1B3/1PQ1BPPP/2RR2K1 w - - 4 17",
    ),
    ("pawn_endgame", "8/2p5/3p2k1/1p1Pp3/1P2P3/2K5/8/8 w - - 0 40"),
)

# Machine-dependent UCI info fields excluded from the comparison.
TIMING_FIELDS = re.compile(r"\b(?:time|nps) \d+ ?")


class ParityError(Exception):
    """Raised when an engine misbehaves or the outputs diverge."""


class UciEngine(uci_engine.UciEngine):
    """Line-oriented UCI process driver whose protocol failures are ``ParityError``."""

    error = ParityError

    def __init__(self, executable: pathlib.Path) -> None:
        super().__init__(str(executable), executable)


BACKEND_PREFIX = "info string NNUE backend: "


def reported_backend(handshake: "list[str]", name: str) -> str:
    """Return the NNUE backend one binary names in its `uci` handshake.

    Arguments:
        handshake: lines the engine emitted up to and including `uciok`.
        name: executable name, for the error message.

    Returns:
        The backend name, one of `scalar`, `avx2`, `avx512`, `avx512-vnni`.

    Raises:
        ParityError: when the handshake names no backend. A binary that cannot
            say which backend it compiled cannot be a party to a backend
            comparison, so this is refused rather than defaulted.
    """
    names = [line.removeprefix(BACKEND_PREFIX).strip() for line in handshake if line.startswith(BACKEND_PREFIX)]
    if not names:
        raise ParityError(f"{name}: handshake names no NNUE backend, tail={handshake[-6:]}")
    if len(names) != 1 or names[0] not in {"scalar", "avx2", "avx512", "avx512-vnni"}:
        raise ParityError(f"{name}: expected one known NNUE backend, got {names!r}")
    return names[0]


def normalize_search_transcript(transcript: list[str]) -> list[str]:
    """Remove timing and progress, then collapse adjacent identical search-info lines.

    Called separately for each position. Progress lines are dropped before the
    collapse, so a final update either side of one still merges with its twin.
    Non-search lines remain boundaries, including best moves and diagnostics;
    changed semantic fields never merge. Raw transcripts are checked for search
    failures before normalization.
    """
    normalized: list[str] = []
    for raw in transcript:
        if uci_engine.is_progress_line(raw):
            continue
        line = TIMING_FIELDS.sub("", raw).rstrip()
        if line.startswith("info depth ") and normalized and normalized[-1] == line:
            continue
        normalized.append(line)
    return normalized


def search_signature(
    executable: pathlib.Path, model: pathlib.Path, nodes: int, timeout: float,
    *, evaluator: str, expected_digest: str,
) -> "tuple[str, list[str]]":
    """Return one binary's reported backend and its fixed-node transcript.

    The backend is returned alongside the transcript because a comparison
    between two builds of the *same* backend proves nothing while looking
    exactly like a pass — the failure mode this gate exists to exclude.
    """
    with UciEngine(executable) as engine:
        engine.send("uci")
        handshake = engine.collect_until("uciok", timeout)
        backend = reported_backend(handshake, engine.name)
        try:
            options = uci_engine.evaluator_options(evaluator, str(model.resolve()))
        except SystemExit as error:
            raise ParityError(str(error)) from error
        for option in options:
            engine.send(f"setoption name {option}")
        engine.send("position startpos")
        engine.send("eval")
        engine.send("isready")
        readiness = engine.collect_until("readyok", timeout)
        errors = [line for line in readiness if line.lower().startswith(
            ("info string error", "info string invalid", "info string failed")
        )]
        if errors:
            raise ParityError(f"{engine.name}: model load failed: {errors}")
        prefix = "info string Eval File sha256 "
        digests = {line.removeprefix(prefix) for line in readiness if line.startswith(prefix)}
        if digests != {expected_digest}:
            raise ParityError(f"{engine.name}: expected model SHA-256 {expected_digest}, got {sorted(digests)}")
        scores = [line for line in readiness if line.startswith("info string eval ")]
        if len(scores) != 1 or not re.fullmatch(rf"info string eval -?[0-9]+ raw -?[0-9]+ evaluator {evaluator}", scores[0]):
            raise ParityError(f"{engine.name}: expected an evaluation from {evaluator}, got {scores!r}")
        signature = scores
        for name, fen in POSITION_FENS:
            engine.send("ucinewgame")
            engine.send("isready")
            before = engine.collect_until("readyok", timeout)
            engine.send(f"position fen {fen}")
            engine.send(f"go nodes {nodes}")
            transcript = engine.collect_until("bestmove", timeout)
            require_completed_search(transcript, f"{engine.name}: {name}")
            # A probe after `bestmove` drains anything the search emitted late
            # (a second bestmove, a trailing info line) so it is compared too.
            engine.send("isready")
            after = engine.collect_until("readyok", timeout)
            signature.append(f"# {name}")
            for part in (before, transcript, after):
                signature.extend(normalize_search_transcript(part))
        return backend, signature


def require_completed_search(transcript: list[str], context: str) -> None:
    """Require real search output for this fixed, nonterminal corpus.

    A matching refusal or partial failure is not parity evidence. This checks
    structured node reporting and move syntax, not independent chess legality.
    """
    searched = False
    for line in transcript:
        if line.startswith("info string "):
            message = line[len("info string "):]
            if "Refusing to search." in message or message.startswith((
                "invalid ", "search failed:", "search worker could not start:",
                "search worker panicked",
            )):
                raise ParityError(f"{context}: search failed: {line}")
        fields = line.split()
        if not fields or fields[0] != "info":
            continue
        if "string" in fields:
            fields = fields[:fields.index("string")]
        if "nodes" in fields:
            index = fields.index("nodes") + 1
            if index < len(fields) and fields[index].isdigit():
                searched |= int(fields[index]) > 0
    best = transcript[-1].split() if transcript else []
    if not searched or len(best) < 2 or best[0] != "bestmove" or re.fullmatch(
        r"(?:[a-h][1-8]){2}[qrbn]?", best[1]
    ) is None:
        raise ParityError(
            f"{context}: no successful nonterminal search result; tail={transcript[-6:]}"
        )


def locate_model(explicit: Optional[pathlib.Path]) -> Optional[pathlib.Path]:
    """Honor requested model identity; only automatic discovery may be absent."""
    environment = os.environ.get("JANUS_NNUE_MODEL")
    if explicit is not None:
        requested = explicit
    elif environment:
        requested = pathlib.Path(environment)
    else:
        requested = None
    if requested is not None:
        if not requested.is_file():
            raise ParityError(f"requested model is not a file: {requested}")
        return requested
    repository = pathlib.Path(__file__).resolve().parent.parent
    candidate = repository / "models" / "nn-fcf986aea78a.nnue"
    return candidate if candidate.is_file() else None


def main() -> int:
    """Compare fixed-node search output between the two supplied binaries."""
    parser = argparse.ArgumentParser(
        description="require identical fixed-node search output across SIMD builds"
    )
    parser.add_argument("portable", type=pathlib.Path, help="portable scalar binary")
    parser.add_argument(
        "vector", type=pathlib.Path, help="vector-backend (AVX2 or AVX-512) binary"
    )
    parser.add_argument(
        "--model",
        type=pathlib.Path,
        default=None,
        help="model path (CURRENT/BIG defaults to $JANUS_NNUE_MODEL or models/)",
    )
    parser.add_argument(
        "--nodes", type=int, default=50_000, help="fixed node budget per position"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="seconds allowed per protocol step and per search",
    )
    parser.add_argument("--eval", choices=("UpstreamNNUE", "SMALLNNUE"), default="UpstreamNNUE",
                        help="network family to verify (SMALLNNUE requires --model)")
    arguments = parser.parse_args()
    if not 1 <= arguments.nodes < 2**64:
        parser.error("--nodes must be a positive 64-bit node budget")
    if arguments.eval == "SMALLNNUE" and arguments.model is None:
        parser.error("SMALLNNUE requires an explicit --model")
    try:
        uci_engine.validate_timeout(arguments.timeout)
    except ValueError as error:
        parser.error(str(error))

    try:
        model = locate_model(arguments.model)
        if model is None:
            print("simd_search_parity: skipped (no CURRENT/BIG model available)")
            return 0
        fingerprint = sha256_file(model)
        portable_backend, portable = search_signature(
            arguments.portable, model, arguments.nodes, arguments.timeout,
            evaluator=arguments.eval, expected_digest=fingerprint,
        )
        vector_backend, vector = search_signature(
            arguments.vector, model, arguments.nodes, arguments.timeout,
            evaluator=arguments.eval, expected_digest=fingerprint,
        )
    except (OSError, ParityError) as error:
        print(f"simd_search_parity: FAIL: {error}")
        return 1
    # The gate's claim is that a vector backend reproduces the scalar
    # reference bit for bit, and that claim is the basis for the
    # maintainer-approved `unsafe` exception in the SIMD leaves. Two binaries
    # on the same backend agree trivially, so such a run would print OK while
    # exercising nothing -- and a build whose `RUSTFLAGS` silently failed to
    # apply lands exactly there. Refused, with both names, rather than trusted
    # to the caller.
    if portable_backend != "scalar":
        print(
            f"simd_search_parity: FAIL: the reference binary reports "
            f"'{portable_backend}', not 'scalar'; the parity claim is against "
            f"the scalar backend"
        )
        return 1
    if vector_backend == portable_backend:
        print(
            f"simd_search_parity: FAIL: both binaries report "
            f"'{portable_backend}', so this comparison cannot detect a "
            f"divergence between backends"
        )
        return 1
    if portable != vector:
        print("simd_search_parity: FAIL: fixed-node search output diverged")
        for index, (left, right) in enumerate(zip(portable, vector)):
            if left != right:
                print(f"  line {index}:")
                print(f"    portable: {left}")
                print(f"    vector:   {right}")
        if len(portable) != len(vector):
            print(f"  line counts differ: {len(portable)} vs {len(vector)}")
        return 1
    print(
        f"simd_search_parity: OK ({len(POSITION_FENS)} positions, "
        f"{arguments.nodes} nodes each, {arguments.eval} model {model.name}, SHA-256 {fingerprint}, "
        f"{portable_backend} vs {vector_backend})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
