#!/usr/bin/env python3
"""Tests for the principal-variation length check."""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
import stat
import sys
import tempfile
import unittest
from unittest import mock

import uci_pv_length as length

# A stand-in engine: every iteration reports a line of `FAKE_PV_MOVES` moves,
# or of the full depth when unset, and plays that line's first move.
FAKE_ENGINE = """\
import os, sys
moves = ["g1f3", "g8f6", "b1c3", "b8c6", "e2e4", "e7e5"] * 3
for command in sys.stdin:
    word = command.split()
    if word[:1] == ["uci"]:
        print("uciok", flush=True)
    elif word[:1] == ["isready"]:
        print("readyok", flush=True)
    elif word[:1] == ["go"]:
        depth = int(word[2])
        for d in range(1, depth + 1):
            count = int(os.environ.get("FAKE_PV_MOVES", d))
            print(f"info depth {d} score cp 10 pv {' '.join(moves[:count])}", flush=True)
        print(f"bestmove {moves[0]}", flush=True)
    elif word[:1] == ["quit"]:
        break
"""


class RequiredLengthTest(unittest.TestCase):
    def test_half_the_depth_is_required(self) -> None:
        self.assertEqual(length.required_length(8), 4)
        self.assertEqual(length.required_length(9), 4)

    def test_six_moves_are_enough_at_any_depth(self) -> None:
        self.assertEqual(length.required_length(12), 6)
        self.assertEqual(length.required_length(40), 6)


class ReportedDepthTest(unittest.TestCase):
    def test_the_depth_is_read_and_seldepth_is_not_it(self) -> None:
        self.assertEqual(length.reported_depth("info depth 12 seldepth 20 pv e2e4"), 12)

    def test_lines_without_a_depth_are_zero(self) -> None:
        for line in ("info nodes 9 pv e2e4", "bestmove e2e4", "", "info string depth 5", "info depth x"):
            self.assertEqual(length.reported_depth(line), 0)


class JudgedLinesTest(unittest.TestCase):
    def test_a_short_deep_line_is_reported(self) -> None:
        judged, short = length.judged_lines(["info depth 12 score cp 5 pv e2e4"], 12)
        self.assertEqual(judged, 1)
        self.assertEqual(short, ["depth 12: 1 moves, 6 required"])

    def test_a_long_enough_line_passes(self) -> None:
        line = "info depth 13 score cp 5 pv " + " ".join(["e2e4"] * 6)
        self.assertEqual(length.judged_lines([line], 12), (1, []))

    def test_shallow_lower_rank_and_moveless_lines_are_not_judged(self) -> None:
        output = [
            "info depth 11 score cp 5 pv e2e4",
            "info depth 12 multipv 2 score cp 5 pv d2d4",
            "info depth 12 score cp 5 nodes 900",
            "info string depth 12 pv e2e4",
        ]
        self.assertEqual(length.judged_lines(output, 12), (0, []))

    def test_a_rank_one_multipv_line_is_judged(self) -> None:
        judged, short = length.judged_lines(["info depth 12 multipv 1 score cp 5 pv e2e4"], 12)
        self.assertEqual((judged, len(short)), (1, 1))


class EndToEndTest(unittest.TestCase):
    """`main` against a stand-in engine, so the exit status is what is tested."""

    def run_main(self, moves: str | None) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as directory:
            engine = pathlib.Path(directory) / "engine"
            engine.write_text(f"#!{sys.executable}\n{FAKE_ENGINE}", encoding="utf-8")
            engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
            environment = dict(os.environ)
            environment.pop("FAKE_PV_MOVES", None)
            if moves is not None:
                environment["FAKE_PV_MOVES"] = moves
            arguments = ["uci_pv_length.py", "--binary", str(engine), "--threads", "1", "4"]
            printed = io.StringIO()
            with mock.patch.dict(os.environ, environment, clear=True), mock.patch.object(
                sys, "argv", arguments
            ), contextlib.redirect_stdout(printed):
                status = length.main()
        return status, printed.getvalue()

    def test_full_lines_pass(self) -> None:
        status, printed = self.run_main(None)
        self.assertEqual(status, 0, printed)
        self.assertIn("30 judged, 0 failures", printed)

    def test_one_move_lines_fail_on_every_position_and_thread_count(self) -> None:
        status, printed = self.run_main("1")
        self.assertEqual(status, 1)
        self.assertIn("30 judged, 30 failures", printed)


if __name__ == "__main__":
    unittest.main()
