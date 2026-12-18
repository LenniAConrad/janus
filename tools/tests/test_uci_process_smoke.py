#!/usr/bin/env python3
"""Tests for benchmark parsing and standalone command-line compatibility.

The export gate reads a `bench` signature out of this script's own output and
requires the exported engine to reproduce it, so a parser that returned the
wrong field would make that gate either always pass or always fail without
either outcome looking wrong.
"""

import os
import pathlib
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, str((pathlib.Path(__file__).resolve().parents[2] / "scripts")))

import bench_signature
from uci_process_smoke import BENCH_POSITIONS, Engine, check_cli_bench, parse_bench_report

GOOD = (
    "info string bench signature b21aa4110405c371 corpus 1 budget 60000 "
    f"positions {BENCH_POSITIONS} nodes 600000 evaluator Classical"
)


class ParseBenchReportTest(unittest.TestCase):
    """Cover the shapes the gate depends on telling apart."""

    def test_a_well_formed_line_yields_its_three_fields(self) -> None:
        """The signature, the position count, and the node total."""
        signature, searched, nodes = parse_bench_report(
            ["info string bench position 0 move e2e4 score 1 depth 2 nodes 3", GOOD]
        )
        self.assertEqual(signature, "b21aa4110405c371")
        self.assertEqual(searched, BENCH_POSITIONS)
        self.assertEqual(nodes, 600_000)

    def test_the_node_total_is_not_a_per_position_count(self) -> None:
        """`nodes` appears on the per-position lines too, and earlier.

        Reading the first `nodes` in the whole transcript rather than the one
        on the signature line would return 3 here and still look plausible.
        """
        _, _, nodes = parse_bench_report(
            ["info string bench position 0 move e2e4 score 1 depth 2 nodes 3", GOOD]
        )
        self.assertEqual(nodes, 600_000)

    def test_a_missing_signature_line_is_refused(self) -> None:
        """Silence must not read as a match."""
        with self.assertRaises(ValueError):
            parse_bench_report(["info string bench timing elapsed_ms 1 nps 2"])
        with self.assertRaises(ValueError):
            parse_bench_report([])

    def test_a_malformed_signature_is_refused(self) -> None:
        """Sixteen lowercase hex digits, or nothing."""
        for bad in ("b21aa411", "b21aa4110405c3712", "B21AA4110405C371", "zzzzzzzzzzzzzzzz"):
            with self.assertRaises(ValueError, msg=bad):
                parse_bench_report([GOOD.replace("b21aa4110405c371", bad)])

    def test_a_short_corpus_is_refused(self) -> None:
        """A run that searched fewer positions is not comparable."""
        with self.assertRaises(ValueError):
            parse_bench_report([GOOD.replace(f"positions {BENCH_POSITIONS}", "positions 3")])

    def test_a_zero_node_run_is_refused(self) -> None:
        """Every position terminal, or a budget of nothing: not a search."""
        with self.assertRaises(ValueError):
            parse_bench_report([GOOD.replace("nodes 600000", "nodes 0")])

    def test_a_truncated_line_is_refused(self) -> None:
        """A field name with no value must not index past the end."""
        with self.assertRaises(ValueError):
            parse_bench_report(["info string bench signature"])


DEPTH = (
    f"info string bench depth 12 corpus 1 positions {BENCH_POSITIONS} "
    "nodes 1040733 evaluator Classical"
)
#: A whole `janus bench` transcript tail: the fixed-node report, its timing,
#: the depth pass and the two totals, which are the depth pass's.
SUMMARY = [
    GOOD,
    "info string bench timing elapsed_ms 10 nps 60000000",
    DEPTH,
    "Nodes searched: 1040733",
    "Nodes/second: 1400000",
]


class CliBenchSummaryTest(unittest.TestCase):
    """A successful process must still report a complete, consistent benchmark."""

    def test_summary_mismatches_and_failed_processes_are_refused(self) -> None:
        good = SUMMARY
        bad_outputs = [
            good[:-1],
            good + ["unexpected trailing output"],
            good[:3] + ["Nodes searched: 1", good[-1]],
            # The fixed-node total is the same in every build: not the summary.
            good[:3] + ["Nodes searched: 600000", good[-1]],
            good[:-1] + ["Nodes/second: 0"],
            good[:2] + good[3:],
            good[:2] + [DEPTH.replace("positions 12", "positions 11")] + good[3:],
            good[:2] + [DEPTH.replace("nodes 1040733", "nodes 0"), "Nodes searched: 0", good[-1]],
            good[:1] + good[2:],
            [GOOD.replace("positions 12", "positions 11")] + good[1:],
        ]
        for lines in bad_outputs:
            with self.subTest(lines=lines), mock.patch(
                "uci_process_smoke.subprocess.run",
                return_value=subprocess.CompletedProcess([], 0, "\n".join(lines), ""),
            ), self.assertRaises((AssertionError, ValueError)):
                check_cli_bench("janus")
        with mock.patch(
            "uci_process_smoke.subprocess.run",
            return_value=subprocess.CompletedProcess([], 2, "\n".join(good), "failed"),
        ), self.assertRaises(AssertionError):
            check_cli_bench("janus")

    def test_consistent_summary_returns_the_signature_and_the_depth_total(self) -> None:
        with mock.patch(
            "uci_process_smoke.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, "\n".join(SUMMARY), ""),
        ):
            self.assertEqual(check_cli_bench("janus"), ("b21aa4110405c371", 1_040_733))

    @unittest.skipUnless(
        os.environ.get("JANUS_TEST_BINARY"), "set JANUS_TEST_BINARY for CLI process test"
    )
    def test_real_cli_bench_exits_without_stdin_and_ends_with_the_frozen_depth_total(
        self,
    ) -> None:
        _signature, nodes = check_cli_bench(os.environ["JANUS_TEST_BINARY"])
        row = bench_signature.golden_row("depth")
        self.assertIsNotNone(row)
        self.assertIn(f" nodes {nodes} ", row)

    @unittest.skipUnless(
        os.environ.get("JANUS_TEST_BINARY"), "set JANUS_TEST_BINARY for CLI process test"
    )
    def test_real_cli_help_and_extra_arguments(self) -> None:
        binary = os.environ["JANUS_TEST_BINARY"]
        help_result = subprocess.run(
            [binary, "--help"], stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=5, check=False,
        )
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn(
            "Usage: janus [--version | --help | bench | <UCI command>]", help_result.stdout
        )
        short = subprocess.run(
            [binary, "-h"], stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=5, check=False,
        )
        self.assertEqual((short.returncode, short.stdout), (0, help_result.stdout))
        for arguments in [("bench", "extra"), ("--help", "bench"), ("--version", "bench")]:
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    [binary, *arguments], stdin=subprocess.DEVNULL,
                    capture_output=True, text=True, timeout=5, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("unsupported argument", result.stderr)
                self.assertEqual(result.stdout, "")

    @unittest.skipUnless(
        os.environ.get("JANUS_TEST_BINARY"), "set JANUS_TEST_BINARY for CLI process test"
    )
    def test_real_cli_runs_one_uci_command_and_exits(self) -> None:
        binary = os.environ["JANUS_TEST_BINARY"]

        def run(*arguments: str) -> "subprocess.CompletedProcess[str]":
            return subprocess.run(
                [binary, *arguments], stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=60, check=False,
            )

        # The search runs to its depth, not to the end of the (empty) input.
        for arguments in [("go", "depth", "5"), ("go depth 5",)]:
            with self.subTest(arguments=arguments):
                search = run(*arguments)
                self.assertEqual(search.returncode, 0, search.stderr)
                lines = search.stdout.splitlines()
                self.assertTrue(any(line.startswith("info depth 5 ") for line in lines))
                self.assertTrue(lines[-1].startswith("bestmove "), lines[-1:])
        perft = run("go", "perft", "3")
        self.assertEqual(perft.returncode, 0, perft.stderr)
        self.assertIn("info string perft nodes 8902", perft.stdout)
        # A go that only `stop` could end, or an unknown command, never starts.
        for arguments in [("go", "infinite"), ("go",), ("gox", "depth", "5")]:
            with self.subTest(arguments=arguments):
                refused = run(*arguments)
                self.assertEqual(refused.returncode, 2)
                self.assertIn("cannot run", refused.stderr)
                self.assertEqual(refused.stdout, "")

    @unittest.skipUnless(
        os.environ.get("JANUS_TEST_BINARY"), "set JANUS_TEST_BINARY for CLI process test"
    )
    def test_real_cli_refusals_cannot_inject_terminal_controls_or_lines(self) -> None:
        binary = os.environ["JANUS_TEST_BINARY"]
        for arguments, diagnostic in [
            (("--bad\x1b[31m",), "unsupported argument"),
            (("--version", "extra\nforged\rheader\t\x1b[31m\u0085"), "unsupported argument"),
            (("bad\nforged",), "unsupported argument"),
            (("go", "depth", "\x1b[31m"), "cannot run"),
            (("unknown\u0085token",), "cannot run"),
            (("--snowman-\u2603",), "unsupported argument"),
        ]:
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    [binary, *arguments], stdin=subprocess.DEVNULL,
                    capture_output=True, timeout=5, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")
                text = result.stderr.decode("utf-8")
                first, usage = text.split("\n", 1)
                self.assertTrue(first.startswith("janus: " + diagnostic), repr(text))
                self.assertTrue(usage.startswith("Usage: janus "), repr(text))
                self.assertFalse(any(
                    (ord(ch) < 32 and ch != "\n") or 127 <= ord(ch) <= 159
                    for ch in text
                ), repr(text))
                if "\u2603" in arguments[0]:
                    self.assertIn("\u2603", first)


class EngineCloseTest(unittest.TestCase):
    """Closing an engine that exits mid-shutdown must not raise.

    Windows reports a write to the stdin of a child that has just exited as
    OSError(EINVAL), not BrokenPipeError, so catching only the latter failed
    the release smoke on a Windows runner whenever the engine won the race.
    """

    def closed_with(self, error: OSError) -> mock.Mock:
        process = mock.Mock()
        process.poll.return_value = None
        process.stdout.readline.return_value = ""
        process.stdin.write.side_effect = error
        with mock.patch("uci_process_smoke.subprocess.Popen", return_value=process):
            Engine("janus").close()
        return process

    def test_a_windows_einval_write_is_handled(self) -> None:
        process = self.closed_with(OSError(22, "Invalid argument"))
        process.terminate.assert_called_once()
        process.stdout.close.assert_called_once_with()

    def test_a_posix_broken_pipe_is_still_handled(self) -> None:
        process = self.closed_with(BrokenPipeError(32, "Broken pipe"))
        process.terminate.assert_called_once()
        process.stdout.close.assert_called_once_with()

    def test_a_child_that_outlives_its_kill_still_closes_stdin_and_the_drained_stdout(
        self,
    ) -> None:
        """The failed reap is reported, but only after stdin is closed and,
        because the mocked reader has already finished, stdout too.

        A real child that survives its kill keeps the write end of stdout
        open, so its reader never reaches end of file and `close` leaves
        stdout for the reader instead of closing it under a live read.
        """
        process = mock.Mock()
        process.poll.return_value = None
        process.stdout.readline.return_value = ""
        process.wait.side_effect = subprocess.TimeoutExpired("janus", 2.0)
        with mock.patch("uci_process_smoke.subprocess.Popen", return_value=process), \
             self.assertRaises(subprocess.TimeoutExpired):
            Engine("janus").close()
        process.kill.assert_called_once_with()
        process.stdin.close.assert_called_once_with()
        process.stdout.close.assert_called_once_with()


class EngineStartTest(unittest.TestCase):
    """A reader that cannot start must not leave its child running."""

    def test_smoke_rejects_an_oversized_record(self) -> None:
        child = subprocess.Popen(
            [sys.executable, "-c", "print('x' * 65536); print('uciok', flush=True)"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        with mock.patch("uci_process_smoke.subprocess.Popen", return_value=child):
            engine = Engine("janus")
            self.addCleanup(engine.close)
            with self.assertRaisesRegex(AssertionError, "output line exceeds character limit"):
                engine.until(lambda line: line == "uciok")

    def test_reader_start_failure_reaps_child_and_closes_pipes(self) -> None:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        try:
            with mock.patch("uci_process_smoke.subprocess.Popen", return_value=child), \
                 mock.patch("threading.Thread.start", side_effect=RuntimeError("no thread")):
                with self.assertRaisesRegex(RuntimeError, "no thread"):
                    Engine("janus")
            self.assertIsNotNone(child.poll())
            self.assertTrue(child.stdin.closed)
            self.assertTrue(child.stdout.closed)
        finally:
            # Reap the original implementation's leaked child when proving failure.
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
            child.stdin.close()
            child.stdout.close()


if __name__ == "__main__":
    unittest.main()
