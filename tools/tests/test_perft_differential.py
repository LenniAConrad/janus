#!/usr/bin/env python3
"""Perft parsing, mismatch detection and ownership of engine processes."""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
import subprocess
import sys
import unittest
from unittest import mock

import perft_differential as differential


class ChildOwnershipTest(unittest.TestCase):
    """Reject invalid probes before startup and reap every acquired child."""

    CHILD = """\
import os, sys
failure = sys.argv[1]
for command in sys.stdin:
    word = command.split()
    if word[:1] == ['quit']:
        break
    if word[:1] == ['uci']:
        phase, reply = 'uci', 'uciok'
    elif word[:1] == ['isready']:
        phase, reply = 'ready', 'readyok'
    elif word[:2] == ['go', 'perft']:
        phase, reply = 'perft', 'e2e4: 1\\nNodes searched: 1'
    else:
        continue
    if phase == failure:
        os.close(1)
    else:
        print(reply, flush=True)
"""

    def setUp(self) -> None:
        self.children = []
        self.addCleanup(self.reap)

    def reap(self) -> None:
        # Failing regressions must not themselves leave children behind.
        for child in self.children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
            for pipe in (child.stdin, child.stdout):
                if not pipe.closed:
                    pipe.close()

    def run_tool(self, modes, extra_args=()) -> int:
        popen = subprocess.Popen
        modes = iter(modes)

        def spawn(_args, **kwargs):
            child = popen([sys.executable, '-u', '-c', self.CHILD, next(modes)], **kwargs)
            self.children.append(child)
            return child

        argv = ['perft_differential', '--janus', __file__, '--stockfish', __file__,
                '--positions', '1', '--plies', '0', *extra_args]
        self.output = io.StringIO()
        with mock.patch('janus_tools.uci.subprocess.Popen', side_effect=spawn):
            with mock.patch('sys.argv', argv), contextlib.redirect_stdout(self.output):
                return differential.main()

    def assert_reaped(self) -> None:
        self.assertEqual(len(self.children), 2)
        for child in self.children:
            self.assertIsNotNone(child.returncode, f'unreaped child {child.pid}')
            self.assertTrue(child.stdin.closed)
            self.assertTrue(child.stdout.closed)

    def test_invalid_numeric_arguments_start_no_children(self) -> None:
        for flag, values in (
            ('--positions', ('0', '-1', '1.5', 'text')),
            ('--depth', ('-1', '0', '13', '4294967296', '1.5', 'text')),
            ('--plies', ('-1', '1.5', 'text')),
        ):
            for value in values:
                with self.subTest(flag=flag, value=value):
                    self.children = []
                    try:
                        with contextlib.redirect_stderr(io.StringIO()) as diagnostic:
                            with self.assertRaises(SystemExit) as raised:
                                self.run_tool(('normal', 'normal'), (flag, value))
                        self.assertEqual(raised.exception.code, 2)
                        self.assertIn(flag, diagnostic.getvalue())
                        self.assertEqual(self.children, [])
                        self.assertNotIn('perft differential:', self.output.getvalue())
                    finally:
                        self.reap()

    def test_valid_depth_boundaries_and_zero_walk_compare_positions(self) -> None:
        # The protocol fixture answers immediately at either boundary; this
        # checks admission and loop execution, not a depth-twelve enumeration.
        for depth in ('1', '12'):
            with self.subTest(depth=depth):
                self.children = []
                try:
                    self.assertEqual(self.run_tool(
                        ('normal', 'normal'), ('--positions', '2', '--depth', depth)), 0)
                    self.assertIn(f'2 orthodox positions at depth {depth}, 2 oracle nodes, '
                                  '0 disagreeing', self.output.getvalue())
                    self.assert_reaped()
                finally:
                    self.reap()

    def test_failed_second_handshake_cleans_up_both_children(self) -> None:
        for phase in ('uci', 'ready'):
            with self.subTest(phase=phase):
                self.children = []
                try:
                    with self.assertRaisesRegex(SystemExit, 'engine exited before answering'):
                        self.run_tool(('normal', phase))
                    self.assert_reaped()
                finally:
                    self.reap()

    def test_failed_perft_cleans_up_both_children(self) -> None:
        for modes in (('perft', 'normal'), ('normal', 'perft')):
            with self.subTest(modes=modes):
                self.children = []
                try:
                    with self.assertRaisesRegex(SystemExit, 'engine exited during perft'):
                        self.run_tool(modes)
                    self.assert_reaped()
                finally:
                    self.reap()

    def test_one_shutdown_error_does_not_skip_the_other_child(self) -> None:
        quit_engine = differential.Engine.quit
        error = OSError('shutdown failed')

        def quit_then_fail(engine):
            quit_engine(engine)
            if not any(child.returncode is None for child in self.children):
                return
            raise error

        with mock.patch.object(differential.Engine, 'quit', quit_then_fail):
            with self.assertRaises(OSError) as raised:
                self.run_tool(('normal', 'normal'))
        self.assertIs(raised.exception, error)
        self.assert_reaped()


class ParsingTest(unittest.TestCase):
    def test_a_per_move_line_is_read(self) -> None:
        match = differential.MOVE_COUNT.match("e2e4: 20")
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "e2e4")
        self.assertEqual(match.group(2), "20")

    def test_a_promotion_is_read_in_either_case(self) -> None:
        for text in ("a7a8q: 7", "a7a8Q: 7"):
            match = differential.MOVE_COUNT.match(text)
            self.assertIsNotNone(match, text)

    def test_the_total_is_read(self) -> None:
        self.assertEqual(
            differential.TOTAL.search("Nodes searched: 197281").group(1), "197281"
        )

    def test_prose_is_not_mistaken_for_a_move(self) -> None:
        for line in ("info string perft cancelled", "Nodes searched: 20", "readyok"):
            self.assertIsNone(differential.MOVE_COUNT.match(line))


class DivergentMoveTest(unittest.TestCase):
    def test_agreement_is_empty(self) -> None:
        counts = {"e2e4": 20, "d2d4": 20}
        self.assertEqual(differential.divergent_move(counts, dict(counts)), "")

    def test_a_move_we_never_generated_is_named_as_missing(self) -> None:
        # The failure this whole check exists for: a legal move Janus omits.
        complaint = differential.divergent_move({"e2e4": 20}, {"e2e4": 20, "b1c3": 19})
        self.assertIn("b1c3", complaint)
        self.assertIn("missing from Janus", complaint)

    def test_a_move_only_we_generate_is_named(self) -> None:
        complaint = differential.divergent_move({"e2e4": 20, "e1e3": 3}, {"e2e4": 20})
        self.assertIn("e1e3", complaint)
        self.assertIn("Janus only", complaint)

    def test_a_differing_count_names_both_numbers(self) -> None:
        complaint = differential.divergent_move({"e2e4": 20}, {"e2e4": 21})
        self.assertIn("20", complaint)
        self.assertIn("21", complaint)


class DetectionTest(unittest.TestCase):
    """The plumbing, proved to fire on a real disagreement.

    Every correct engine agrees on perft, so a genuine mismatch cannot be
    manufactured from two correct engines on the *same* position. Handing the
    oracle a different position produces one, which is enough to show that a
    disagreement is detected and localised rather than silently averaged away.
    """

    def test_equal_totals_do_not_hide_different_root_move_counts(self) -> None:
        for counts, status in (({"e2e4": 21, "d2d4": 19}, 1),
                               ({"e2e4": 20, "d2d4": 20}, 0)):
            with self.subTest(counts=counts):
                janus, oracle = mock.Mock(), mock.Mock()
                janus.perft.return_value = (40, {"e2e4": 20, "d2d4": 20})
                oracle.perft.return_value = (40, counts)
                argv = ["perft_differential", "--janus", str(__file__),
                        "--stockfish", str(__file__), "--positions", "1", "--plies", "0"]
                with mock.patch.object(differential, "Engine", side_effect=[janus, oracle]):
                    with mock.patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()) as log:
                        self.assertEqual(differential.main(), status)
                if status:
                    self.assertIn("first difference: d2d4: Janus 20, oracle 19", log.getvalue())
                janus.quit.assert_called_once()
                oracle.quit.assert_called_once()

    def test_a_real_disagreement_is_detected_and_localised(self) -> None:
        engine = os.environ.get("JANUS_PERFT_ENGINE") or os.environ.get("JANUS_TEST_BINARY")
        stockfish = os.environ.get("JANUS_PERFT_ORACLE")
        if not engine or not stockfish:
            self.skipTest("set JANUS_TEST_BINARY and JANUS_PERFT_ORACLE for a real comparison")
        janus = differential.Engine(engine, chess960=False)
        self.addCleanup(janus.quit)
        janus.stockfish_format = True
        oracle = differential.Engine(stockfish, chess960=False)
        self.addCleanup(oracle.quit)
        mine, my_moves = janus.perft("startpos", 3)
        theirs, their_moves = oracle.perft("startpos moves e2e4", 3)
        self.assertNotEqual(mine, theirs)
        complaint = differential.divergent_move(my_moves, their_moves)
        self.assertNotEqual(complaint, "")


if __name__ == "__main__":
    os.chdir((pathlib.Path(__file__).resolve().parents[2] / "scripts"))
    unittest.main()
