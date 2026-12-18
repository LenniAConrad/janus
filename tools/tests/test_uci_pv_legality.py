#!/usr/bin/env python3
"""Tests for the principal-variation legality check's parsing."""

from __future__ import annotations

import contextlib
import io
import pathlib
import subprocess
import unittest
from unittest import mock

import uci_pv_legality as legality

SCRIPT = (pathlib.Path(__file__).resolve().parents[2] / "scripts") / "uci_pv_legality.py"


class PvMovesTest(unittest.TestCase):
    def test_the_line_after_pv_is_returned(self) -> None:
        self.assertEqual(
            legality.pv_moves("info depth 6 score cp 20 nodes 900 pv e2e4 e7e5 g1f3"),
            ["e2e4", "e7e5", "g1f3"],
        )

    def test_an_empty_line_after_pv_is_empty(self) -> None:
        self.assertEqual(legality.pv_moves("info depth 6 score cp 20 pv"), [])

    def test_lines_without_a_pv_are_ignored(self) -> None:
        for line in ("info depth 6 score cp 20 nodes 900", "bestmove e2e4", "", "info string pvs"):
            self.assertEqual(legality.pv_moves(line), [])

    def test_a_multipv_line_still_yields_its_own_moves(self) -> None:
        self.assertEqual(
            legality.pv_moves("info depth 5 multipv 2 score cp -8 pv d2d4 d7d5"),
            ["d2d4", "d7d5"],
        )


class MultipvRankTest(unittest.TestCase):
    def test_the_rank_is_read(self) -> None:
        self.assertEqual(legality.multipv_rank("info depth 5 multipv 3 score cp 1 pv e2e4"), 3)

    def test_lines_without_a_rank_are_zero(self) -> None:
        for line in ("info depth 5 score cp 1 pv e2e4", "bestmove e2e4", "", "info multipv"):
            self.assertEqual(legality.multipv_rank(line), 0)


class RejectionsTest(unittest.TestCase):
    def test_an_invalid_position_is_reported(self) -> None:
        said = ["info string invalid position: illegal move e2e5", "info string other"]
        self.assertEqual(len(legality.rejections(said)), 1)

    def test_ordinary_output_is_not_a_rejection(self) -> None:
        self.assertEqual(legality.rejections(["info string Syzygy: found 0 WDL", "info depth 1"]), [])


class ThreadOptionTest(unittest.TestCase):
    """The searcher's thread count has to be selectable, and default to one.

    This check pinned `Threads value 1` from the day it was written, so the one
    case it is best placed to catch — a principal variation assembled while
    several workers share one table — was the case it never ran
    (`TEST-20260918-785`). The gate now runs it at four as well, which only
    works while this flag exists and keeps its default.
    """

    def test_the_threads_flag_exists_and_defaults_to_one(self) -> None:
        result = subprocess.run(
            ["python3", str(SCRIPT), "--help"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--threads", result.stdout)
        self.assertIn("default: 1", result.stdout)

    def test_the_search_flag_exists_and_defaults_to_alpha_beta(self) -> None:
        result = subprocess.run(
            ["python3", str(SCRIPT), "--help"],
            check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--search", result.stdout)
        self.assertIn("default: AlphaBeta", result.stdout)

    def test_a_thread_count_must_be_an_integer(self) -> None:
        result = subprocess.run(
            ["python3", str(SCRIPT), "--binary", "/bin/true",
             "--model", "/dev/null", "--threads", "many"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--threads", result.stderr)


class ReplayBoundaryTest(unittest.TestCase):
    def run_fixture(
        self,
        best: str,
        reported: list[list[str]],
        position: str = "startpos",
        later: list[list[str]] | None = None,
    ) -> int:
        """Run every search as `best`/`reported`, or only the first if `later` is given."""
        searcher, oracle = mock.MagicMock(), mock.MagicMock()
        searcher.__enter__.return_value = searcher
        oracle.__enter__.return_value = oracle
        first = (best, reported, {1: ["e2e4"]})
        if later is None:
            searcher.search.return_value = first
        else:
            rest = (best, later, {1: ["e2e4"]})
            searcher.search.side_effect = lambda *_: first if searcher.search.call_count == 1 else rest
        oracle.drain.side_effect = lambda: (
            ["info string invalid position: illegal move e2e5"]
            if "e2e5" in oracle.send.call_args.args[0] else []
        )
        if position in legality.TERMINAL_POSITIONS:
            # As in the real corpus, the terminal fixture sits beside positions
            # that do report PVs; alone it could never satisfy the PV floor.
            ordinary = ("e2e4", [["e2e4", "e7e5"]], {1: ["e2e4"]})
            searcher.search.side_effect = lambda where, *_: (
                (best, reported, {}) if where == position else ordinary
            )
            corpus = (position, "startpos")
        else:
            corpus = (position,)
        with mock.patch.object(legality, "Session", side_effect=[searcher, oracle]), \
             mock.patch.object(legality, "DEFAULT_POSITIONS", corpus), \
             mock.patch.object(legality.pathlib.Path, "is_file", return_value=True), \
             mock.patch.object(legality.sys, "argv", ["check", "--binary", "fake", "--model", "fake", "--multipv", "1"]), \
             contextlib.redirect_stdout(io.StringIO()):
            return legality.main()

    def test_earlier_illegal_pv_cannot_be_hidden_by_legal_final_pv(self) -> None:
        self.assertEqual(self.run_fixture("e2e4", [["e2e5"], ["e2e4"]]), 1)

    def test_null_bestmove_cannot_pass_the_nonterminal_corpus(self) -> None:
        self.assertEqual(self.run_fixture("0000", []), 1)

    def test_null_bestmove_is_accepted_for_the_explicit_terminal_fixture(self) -> None:
        terminal = next(iter(legality.TERMINAL_POSITIONS))
        self.assertEqual(self.run_fixture("0000", [], terminal), 0)

    def test_legal_bestmove_without_completed_pv_is_a_valid_fallback(self) -> None:
        self.assertEqual(self.run_fixture("e2e4", [], later=[["e2e4", "e7e5"]]), 0)

    def test_a_run_that_reports_no_pv_at_all_checked_nothing(self) -> None:
        # Replaying bestmoves alone would pass an engine that stopped
        # emitting `info ... pv` entirely.
        self.assertEqual(self.run_fixture("e2e4", []), 1)

    def test_valid_lines_still_pass(self) -> None:
        self.assertEqual(self.run_fixture("e2e4", [["e2e4", "e7e5"], ["e2e4"]]), 0)

    def test_explicit_workload_refusals_fail(self) -> None:
        for family in ("BT4",):
            for cause in ("supports MCTS only; select Search MCTS",
                          "supports MCTS only; Search remains MCTS",
                          "supports MCTS only, which was not compiled into this build",
                          "requires MCTS, which was not compiled into this build"):
                line = f"info string {family} evaluation {cause}"
                with self.subTest(line=line), self.assertRaises(SystemExit):
                    legality.require_accepted(line)
            legality.require_accepted(
                f"info string {family} evaluation requires MCTS; Search set to MCTS"
            )
        for line in ("info string failed to load Eval File: bad format",
                     "info string Eval was set to UpstreamNNUE but no model is loaded. Refusing to search.",
                     "info string neural evaluation requires setoption name Eval File value PATH",
                     "info string loaded Eval File is UpstreamNNUE, not Classical; load a compatible model first",
                     "info string search failed: no workspace"):
            with self.assertRaises(SystemExit):
                legality.require_accepted(line)
        legality.require_accepted("info string loaded Eval File: fixture")
        # Replay rejections are counted by the caller, not treated as setup errors.
        legality.require_accepted("info string invalid position: illegal move e2e5")

    def test_diagnostic_payloads_are_not_structured_pvs(self) -> None:
        for line in ("info string pv e2e5 multipv 3", "information pv e2e5 multipv 3"):
            self.assertEqual(legality.pv_moves(line), [])
            self.assertEqual(legality.multipv_rank(line), 0)


class ClassicalWithoutANetworkTest(unittest.TestCase):
    def test_classical_runs_with_no_model_and_names_no_file(self) -> None:
        searcher, oracle = mock.MagicMock(), mock.MagicMock()
        searcher.__enter__.return_value = searcher
        oracle.__enter__.return_value = oracle
        searcher.search.return_value = ("e2e4", [["e2e4", "e7e5"]], {1: ["e2e4"]})
        oracle.drain.return_value = []
        with mock.patch.object(legality, "Session", side_effect=[searcher, oracle]) as session, \
             mock.patch.object(legality, "DEFAULT_POSITIONS", ("startpos",)), \
             mock.patch.object(legality.pathlib.Path, "is_file", return_value=True), \
             mock.patch.object(legality.sys, "argv",
                               ["check", "--binary", "fake", "--eval", "Classical", "--multipv", "1"]), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(legality.main(), 0)
        for call in session.call_args_list:
            options = call.args[1]
            self.assertIn("Eval value Classical", options)
            self.assertFalse([o for o in options if o.startswith("Eval File")])

    def test_the_network_evaluator_still_requires_one(self) -> None:
        with mock.patch.object(legality.pathlib.Path, "is_file", return_value=True), \
             mock.patch.object(legality.sys, "argv", ["check", "--binary", "fake"]), \
             self.assertRaises(SystemExit) as raised:
            legality.main()
        self.assertEqual(str(raised.exception), "no network at None")


if __name__ == "__main__":
    unittest.main()
