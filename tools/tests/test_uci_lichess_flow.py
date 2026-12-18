#!/usr/bin/env python3
"""Tests for the lichess-bot flow check against a stand-in engine.

The stand-in plays in a toy world where White may always play `e2e4` or
`d2d4` and Black `e7e5` or `d7d5`, judged by a stub oracle, so every way the
check can fail is reachable without a chess engine misbehaving on cue.
"""

from __future__ import annotations

import os
import pathlib
import random
import stat
import sys
import tempfile
import unittest
from unittest import mock

import uci_lichess_flow as flow

WHITE_MOVES = ("e2e4", "d2d4")
BLACK_MOVES = ("e7e5", "d7d5")

# `FAKE_MODE` selects the defect: `good`, `early` (answers `go ponder` at
# once), `double` (answers a ponder `stop` twice), `illegal`, `slow`, `mute`
# (loads a network without saying so), or `die` (exits on `uci` before
# `uciok`). An `Eval File` is reported at `isready` the way Janus reports it.
FAKE_ENGINE = """\
import os, sys, time
mode = os.environ.get("FAKE_MODE", "good")
plies, pondering, network = 0, False, None
def say(text):
    print(text, flush=True)
def best():
    move, reply = ("e2e4", "e7e5") if plies % 2 == 0 else ("e7e5", "e2e4")
    return f"bestmove {'h2h5' if mode == 'illegal' else move} ponder {reply}"
for raw in sys.stdin:
    word = raw.split()
    if not word:
        continue
    if word[0] == "uci":
        if mode == "die":
            sys.exit(3)
        if mode == "handshake-loaded":
            say("info string loaded evaluator: default.nnue")
        say("uciok")
    elif word[:4] == ["setoption", "name", "Eval", "File"]:
        network = raw.split(" value ", 1)[1].strip()
    elif word[:3] == ["setoption", "name", "Hash"] and int(word[-1]) > 1024:
        say(f"info string hash of {word[-1]} MiB exceeds three quarters of the 1365 MiB "
            "of available memory; using 1024 MiB (a 1024 MiB table)")
    elif word[0] == "isready":
        if os.environ.get("FAKE_REFUSAL"):
            say("info string " + os.environ["FAKE_REFUSAL"])
        if network is not None and not os.path.isfile(network):
            say(f"info string failed to load Eval File: {network}: No such file")
        elif network is not None and mode not in ("mute", "handshake-loaded"):
            say(f"info string loaded evaluator: {network}")
        network = None
        say("readyok")
    elif word[0] == "position":
        plies = len(word) - 3
    elif word[0] == "go" and "ponder" in word:
        pondering = True
        if mode == "early":
            say(best())
    elif word[0] == "go":
        if mode == "slow":
            time.sleep(0.3)
        say(best())
    elif word[0] == "ponderhit":
        pondering = False
        say(best())
    elif word[0] == "stop" and pondering:
        pondering = False
        say(best())
        if mode == "double":
            say(best())
    elif word[0] == "quit":
        break
"""


class StubOracle:
    """Answers `go perft 1 divide` with the toy world's moves."""

    def __init__(self) -> None:
        self.plies = 0
        self.pending: list[str] = []

    def send(self, line: str) -> None:
        if line.startswith("position"):
            self.plies = len(line.split()) - 3
        elif line == "go perft 1 divide":
            moves = WHITE_MOVES if self.plies % 2 == 0 else BLACK_MOVES
            self.pending = [f"info string perft divide {mv} nodes 1" for mv in moves]
            self.pending.append("info string perft complete")

    def expect(self, prefix: str) -> str:
        while self.pending:
            line = self.pending.pop(0)
            if line.startswith(prefix):
                return line
        raise AssertionError(f"stub oracle has no {prefix!r} line")


class PlayGameTest(unittest.TestCase):
    def play(self, mode: str, clock_ms: int = flow.START_CLOCK_MS) -> tuple[dict[str, int], list[str]]:
        with tempfile.TemporaryDirectory() as directory:
            engine = pathlib.Path(directory) / "engine"
            engine.write_text(f"#!{sys.executable}\n{FAKE_ENGINE}", encoding="utf-8")
            engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
            with mock.patch.dict(os.environ, {"FAKE_MODE": mode}), mock.patch.object(
                flow, "START_CLOCK_MS", clock_ms
            ):
                return flow.play_game(
                    str(engine), [], StubOracle(), True, 12, random.Random(1)  # type: ignore[arg-type]
                )

    def test_a_well_behaved_engine_passes_through_hits_and_misses(self) -> None:
        counts, complaints = self.play("good")
        self.assertEqual(complaints, [])
        self.assertEqual(counts["moves"], 6)
        self.assertGreater(counts["ponderhit"], 0)
        self.assertGreater(counts["stop"], 0)

    def test_an_answer_while_pondering_is_reported(self) -> None:
        _, complaints = self.play("early")
        self.assertEqual(len(complaints), 1)
        self.assertIn("answered while pondering", complaints[0])

    def test_a_second_answer_to_stop_is_reported(self) -> None:
        _, complaints = self.play("double")
        self.assertEqual(len(complaints), 1)
        self.assertIn("second answer to stop", complaints[0])

    def test_an_illegal_move_is_reported(self) -> None:
        _, complaints = self.play("illegal")
        self.assertEqual(complaints, ["move 5 (white): illegal bestmove 'h2h5'"])

    def test_a_flag_is_reported(self) -> None:
        _, complaints = self.play("slow", clock_ms=100)
        self.assertEqual(len(complaints), 1)
        self.assertIn("ms on the clock", complaints[0])


class PreflightTest(unittest.TestCase):
    """A bot whose network does not load must fail before any game."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = pathlib.Path(directory.name)
        self.engine = self.directory / "engine"
        self.engine.write_text(f"#!{sys.executable}\n{FAKE_ENGINE}", encoding="utf-8")
        self.engine.chmod(self.engine.stat().st_mode | stat.S_IXUSR)
        self.network = self.directory / "nn.nnue"
        self.network.write_bytes(b"stand-in network")

    def preflight(self, eval_file: pathlib.Path | None, mode: str = "good") -> list[str]:
        options = [*flow.UCI_OPTIONS, "Eval value Classical"]
        if eval_file is not None:
            options = [*flow.UCI_OPTIONS, "Eval value Auto", f"Eval File value {eval_file}"]
        with mock.patch.dict(os.environ, {"FAKE_MODE": mode}):
            return flow.preflight(
                str(self.engine), options, None if eval_file is None else str(eval_file)
            )

    def test_classical_and_a_loading_network_pass(self) -> None:
        self.assertEqual(self.preflight(None), [])
        self.assertEqual(self.preflight(self.network), [])

    def test_a_missing_network_is_reported_in_the_engines_words(self) -> None:
        missing = self.directory / "absent.nnue"
        complaints = self.preflight(missing)
        self.assertEqual(len(complaints), 2, complaints)
        self.assertIn("info string failed to load Eval File", complaints[0])
        self.assertIn("never reported loading", complaints[1])

    def test_a_network_that_never_reports_loading_is_reported(self) -> None:
        self.assertEqual(
            self.preflight(self.network, mode="mute"),
            [f"options: Eval File {self.network} never reported loading"],
        )

    def test_a_handshake_load_does_not_confirm_the_configured_network(self) -> None:
        self.assertEqual(
            self.preflight(self.network, mode="handshake-loaded"),
            [f"options: Eval File {self.network} never reported loading"],
        )

    def test_a_hash_cut_to_fit_memory_is_reported(self) -> None:
        options = [*flow.UCI_OPTIONS, "Hash value 4096", "Eval value Classical"]
        complaints = flow.preflight(str(self.engine), options, None)
        self.assertEqual(len(complaints), 1, complaints)
        self.assertIn("info string hash of 4096 MiB exceeds", complaints[0])

    def test_other_explicit_refusals_are_reported(self) -> None:
        for message in ("unknown option: Test", "search worker panicked",
                        "neural evaluation requires a model", "Invalid Threads value: 0"):
            with self.subTest(message=message), mock.patch.dict(
                os.environ, {"FAKE_REFUSAL": message}
            ):
                self.assertEqual(self.preflight(None), [f"options: info string {message}"])

    def test_a_failure_word_in_the_network_path_is_not_a_failure(self) -> None:
        network = self.directory / "invalid-old-failed.nnue"
        network.write_bytes(b"stand-in network")
        self.assertEqual(self.preflight(network), [])

    def test_a_bad_path_fails_the_run_before_any_game(self) -> None:
        printed: list[str] = []
        argv = ["uci_lichess_flow.py", "--binary", str(self.engine),
                "--eval-file", str(self.directory / "absent.nnue")]
        with mock.patch.object(sys, "argv", argv), mock.patch(
            "builtins.print", lambda *args, **_: printed.append(" ".join(map(str, args)))
        ):
            self.assertEqual(flow.main(), 1)
        self.assertIn("failed to load Eval File", printed[0])
        self.assertIn("no game played", printed[-1])

    def test_an_engine_that_dies_in_the_handshake_fails_the_run_without_a_traceback(
        self,
    ) -> None:
        """A transport error during the preflight is a complaint, not a crash."""
        complaints = self.preflight(None, mode="die")
        self.assertEqual(len(complaints), 1, complaints)
        self.assertTrue(complaints[0].startswith("options: lichess preflight: "), complaints)
        self.assertIn("before uciok", complaints[0])

        printed: list[str] = []
        argv = ["uci_lichess_flow.py", "--binary", str(self.engine)]
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(
            os.environ, {"FAKE_MODE": "die"}
        ), mock.patch(
            "builtins.print", lambda *args, **_: printed.append(" ".join(map(str, args)))
        ):
            self.assertEqual(flow.main(), 1)
        self.assertIn("before uciok", printed[0])
        self.assertIn("no game played", printed[-1])


class SessionOwnershipTest(unittest.TestCase):
    """A failed run closes the sessions it opened and ends with a message."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine = pathlib.Path(directory.name) / "engine"
        self.engine.write_text(f"#!{sys.executable}\n{FAKE_ENGINE}", encoding="utf-8")
        self.engine.chmod(self.engine.stat().st_mode | stat.S_IXUSR)
        self.created: list[flow.Session] = []
        original = flow.Session

        def recording(*arguments: object) -> flow.Session:
            session = original(*arguments)  # type: ignore[arg-type]
            self.created.append(session)
            self.addCleanup(session.close)
            return session

        patcher = mock.patch.object(flow, "Session", recording)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assert_closed(self, session: flow.Session) -> None:
        """Require a reaped child, stopped pipe threads and closed descriptors."""
        self.assertIsNotNone(session.process.poll(), "left its child running")
        self.assertFalse(session.pump.is_alive())
        self.assertFalse(session.writer.is_alive())
        self.assertTrue(session.process.stdin.closed)
        self.assertTrue(session.process.stdout.closed)

    def test_a_write_to_an_engine_that_died_after_answering_closes_it(self) -> None:
        answered = flow.answer

        def answer_then_die(engine: flow.Session) -> tuple[str, str | None]:
            found = answered(engine)
            engine.process.kill()
            engine.process.wait()
            return found

        with mock.patch.object(flow, "answer", answer_then_die), \
                self.assertRaisesRegex(SystemExit, "clock verifier: input"):
            flow.play_game(str(self.engine), [], StubOracle(), True, 12,  # type: ignore[arg-type]
                           random.Random(1))
        self.assertEqual(len(self.created), 1)
        self.assert_closed(self.created[0])

    def test_a_failed_game_closes_the_oracle(self) -> None:
        argv = ["uci_lichess_flow.py", "--binary", str(self.engine), "--games", "1"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(flow, "play_game", side_effect=SystemExit("game failed")), \
                self.assertRaisesRegex(SystemExit, "game failed"):
            flow.main()
        self.assertEqual(len(self.created), 1)
        self.assert_closed(self.created[0])

    def test_a_clean_run_still_closes_the_oracle(self) -> None:
        argv = ["uci_lichess_flow.py", "--binary", str(self.engine), "--games", "1"]
        counts = ({"moves": 1, "ponderhit": 1, "stop": 1}, [])
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(flow, "play_game", return_value=counts), \
                mock.patch("builtins.print"):
            self.assertEqual(flow.main(), 0)
        self.assert_closed(self.created[0])


class GoClockTest(unittest.TestCase):
    def test_both_clocks_and_both_increments_are_sent(self) -> None:
        self.assertEqual(
            flow.go_clock({True: 9_876.4, False: 0.2}),
            f"wtime 9876 btime 1 winc {flow.INCREMENT_MS} binc {flow.INCREMENT_MS}",
        )


if __name__ == "__main__":
    unittest.main()
