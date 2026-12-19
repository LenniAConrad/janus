#!/usr/bin/env python3
"""Tests for the shared bench-fingerprint check, against a stand-in engine."""

from __future__ import annotations

import contextlib
import io
import pathlib
import stat
import sys
import tempfile
import unittest
from unittest import mock

import bench_signature

ROW = "signature 0123456789abcdef corpus 1 budget 60000 positions 12 nodes 600000 evaluator Classical"
DEPTH_ROW = "depth 12 corpus 1 positions 12 nodes 1040733 evaluator Classical"

# Prints `FAKE_LINES` (lines separated by `|`) once `bench` arrives on its
# input or as its one argument, and records its arguments and the commands it
# was sent next to itself.
FAKE_ENGINE = """\
import pathlib, sys
here = pathlib.Path(__file__).parent
received = sys.stdin.read()
(here / "received.txt").write_text(received, encoding="utf-8")
(here / "argv.txt").write_text(" ".join(sys.argv[1:]), encoding="utf-8")
if "bench" in received.split("\\n") or sys.argv[1:] == ["bench"]:
    for line in (here / "lines.txt").read_text(encoding="utf-8").split("|"):
        if line:
            print(line)
"""


class StandIn:
    """A temporary directory holding the stand-in engine and a golden file."""

    def __init__(self, directory: pathlib.Path, lines: list[str]) -> None:
        self.directory = directory
        self.engine = directory / "engine"
        self.engine.write_text(f"#!{sys.executable}\n{FAKE_ENGINE}", encoding="utf-8")
        self.engine.chmod(self.engine.stat().st_mode | stat.S_IXUSR)
        (directory / "lines.txt").write_text("|".join(lines), encoding="utf-8")
        self.golden = directory / "golden.txt"
        self.golden.write_text(
            f"# comment\tignored\nclassical\t{ROW}\ndepth\t{DEPTH_ROW}\n", encoding="utf-8"
        )
        self.network = directory / "net.nnue"
        self.network.write_bytes(b"")

    def received(self) -> str:
        return (self.directory / "received.txt").read_text(encoding="utf-8")

    def argv(self) -> str:
        return (self.directory / "argv.txt").read_text(encoding="utf-8")

    def main(self, *arguments: str) -> tuple[int, str]:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            status = bench_signature.main(
                ["--binary", str(self.engine), "--signatures", str(self.golden), *arguments]
            )
        return status, printed.getvalue()


class GoldenRowTest(unittest.TestCase):
    def test_the_repository_rows_are_found(self) -> None:
        for key in bench_signature.KEYS:
            with self.subTest(key=key):
                row = bench_signature.golden_row(key)
                self.assertIsNotNone(row)
                self.assertTrue(row.startswith(bench_signature.ROW_KINDS[key] + " "), row)

    def test_a_missing_key_is_none(self) -> None:
        self.assertIsNone(bench_signature.golden_row("nonesuch"))


class CommandsTest(unittest.TestCase):
    def test_eof_finishes_the_background_bench_without_cancelling_it(self) -> None:
        for key, network in [("classical", None), ("upstream", pathlib.Path("/n/net.nnue"))]:
            commands = bench_signature.bench_commands(key, network)
            self.assertEqual(commands.splitlines()[-1], "bench")
            self.assertNotIn("quit", commands.splitlines())

    def test_every_key_sets_the_table_size(self) -> None:
        commands = bench_signature.bench_commands("classical", None)
        self.assertEqual(commands, "setoption name Hash value 32\nbench\n")

    def test_upstream_loads_and_selects_the_network(self) -> None:
        commands = bench_signature.bench_commands("upstream", pathlib.Path("/n/net.nnue"))
        self.assertIn("setoption name Eval File value /n/net.nnue\n", commands)
        self.assertIn("setoption name Eval value UpstreamNNUE\nbench\n", commands)

    def test_upstream_without_a_network_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            bench_signature.bench_commands("upstream", None)

    def test_depth_runs_the_command_line_bench_without_input(self) -> None:
        self.assertEqual(bench_signature.bench_invocation("depth", None), (["bench"], ""))
        self.assertEqual(
            bench_signature.bench_invocation("classical", None),
            ([], bench_signature.bench_commands("classical", None)),
        )


class CheckTest(unittest.TestCase):
    def run_with(self, lines: list[str], *arguments: str) -> tuple[int, str, StandIn]:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stand_in = StandIn(pathlib.Path(directory.name), lines)
        status, printed = stand_in.main(*arguments)
        return status, printed, stand_in

    def test_the_frozen_line_passes(self) -> None:
        status, printed, stand_in = self.run_with(
            ["info depth 1", f"info string bench {ROW}", "info string bench timing x"]
        )
        self.assertEqual(status, 0, printed)
        self.assertIn("bench fingerprint classical: OK (signature 0123456789abcdef)", printed)
        self.assertTrue(stand_in.received().startswith("setoption name Hash value 32\n"))

    def test_the_frozen_depth_line_passes_and_the_signature_is_not_read(self) -> None:
        # The command-line bench prints both reports; `depth` judges only its own.
        lines = [f"info string bench {ROW.replace('0123', '9999')}",
                 f"info string bench {DEPTH_ROW}", "Nodes searched: 1040733", "Nodes/second: 625115"]
        status, printed, stand_in = self.run_with(lines, "--key", "depth")
        self.assertEqual(status, 0, printed)
        self.assertIn("bench fingerprint depth: OK (depth 12)", printed)
        self.assertEqual(stand_in.argv(), "bench")
        self.assertEqual(stand_in.received(), "")

    def test_the_depth_total_must_be_what_openbench_reads(self) -> None:
        # The client keeps the last matching line, so a line after the totals
        # decides the recorded number, and without a speed it rejects the
        # bench. Without `Nodes searched` it reads the depth row, where
        # `positions 12 nodes` matches first: 12.
        totals = [f"info string bench {DEPTH_ROW}", "Nodes searched: 1040733", "Nodes/second: 625115"]
        for name, lines, message in (
            ("later line", [*totals, "info string 5 nodes left"], "read nodes 5 and nps 625115"),
            ("no speed", totals[:2], "read nodes 1040733 and nps None"),
            ("no total", [totals[0], totals[2]], "read nodes 12 and nps 625115"),
        ):
            with self.subTest(name):
                status, printed, _ = self.run_with(lines, "--key", "depth")
                self.assertEqual(status, 1, printed)
                self.assertIn(f"OpenBench would {message}", printed)

    def test_a_different_depth_total_fails(self) -> None:
        lines = [f"info string bench {ROW}",
                 f"info string bench {DEPTH_ROW.replace('1040733', '1040734')}"]
        status, printed, _ = self.run_with(lines, "--key", "classical", "--key", "depth")
        self.assertEqual(status, 1)
        self.assertIn("bench fingerprint classical: OK", printed)
        self.assertIn("observed: depth 12 corpus 1 positions 12 nodes 1040734", printed)

    def test_no_depth_line_fails(self) -> None:
        status, printed, _ = self.run_with([f"info string bench {ROW}"], "--key", "depth")
        self.assertEqual(status, 1)
        self.assertIn("<no depth line>", printed)

    def test_a_different_line_fails(self) -> None:
        status, printed, _ = self.run_with([f"info string bench {ROW.replace('0123', '9999')}"])
        self.assertEqual(status, 1)
        self.assertIn("FAILED", printed)
        self.assertIn("observed: signature 9999456789abcdef", printed)

    def test_process_failure_reports_diagnostics_even_after_a_valid_signature(self) -> None:
        failed = bench_signature.subprocess.CompletedProcess(
            ["janus"], 17, f"info string bench {ROW}\n", "emulator failed"
        )
        with mock.patch.object(bench_signature.subprocess, "run", return_value=failed):
            status, printed, _ = self.run_with([])
        self.assertEqual(status, 1)
        self.assertIn("process exit 17", printed)
        self.assertIn("emulator failed", printed)
        self.assertNotIn("search answers", printed)

    def test_no_signature_line_fails(self) -> None:
        status, printed, _ = self.run_with(["info string bench timing elapsed_ms 5"])
        self.assertEqual(status, 1)
        self.assertIn("<no signature line>", printed)

    def test_a_bench_that_outlives_its_timeout_fails_with_its_own_message(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stand_in = StandIn(pathlib.Path(directory.name), [f"info string bench {ROW}"])
        stand_in.engine.write_text(
            f"#!{sys.executable}\nimport time\ntime.sleep(60)\n", encoding="utf-8"
        )
        with mock.patch.object(bench_signature, "BENCH_TIMEOUT_SECONDS", 1):
            status, printed = stand_in.main()
        self.assertEqual(status, 1)
        self.assertIn("bench fingerprint classical: FAILED (the bench did not finish within 1 s", printed)
        self.assertNotIn("Traceback", printed)
        self.assertNotIn("observed:", printed)

    def test_a_timeout_on_one_key_does_not_hide_the_next(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stand_in = StandIn(pathlib.Path(directory.name), [f"info string bench {ROW}"])
        real_run = bench_signature.subprocess.run
        calls = []

        def run(command, **keywords):
            calls.append(command)
            if len(calls) == 1:
                raise bench_signature.subprocess.TimeoutExpired(command, keywords["timeout"])
            return real_run(command, **keywords)

        with mock.patch.object(bench_signature.subprocess, "run", run):
            status, printed = stand_in.main("--key", "depth", "--key", "classical")
        self.assertEqual(status, 1)
        self.assertEqual(len(calls), 2)
        self.assertIn("bench fingerprint depth: FAILED (the bench did not finish", printed)
        self.assertIn("bench fingerprint classical: OK", printed)

    def test_two_signature_lines_fail(self) -> None:
        status, _, _ = self.run_with([f"info string bench {ROW}"] * 2)
        self.assertEqual(status, 1)

    def test_a_missing_row_fails(self) -> None:
        status, printed, stand_in = self.run_with([f"info string bench {ROW}"])
        stand_in.golden.write_text("upstream\tsignature x\n", encoding="utf-8")
        status, printed = stand_in.main()
        self.assertEqual(status, 1)
        self.assertIn("no classical row", printed)

    def test_upstream_needs_an_existing_network(self) -> None:
        status, printed, _ = self.run_with([], "--key", "upstream")
        self.assertEqual(status, 2)
        self.assertIn("needs --network", printed)

    def test_a_missing_binary_is_a_usage_error(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as printed:
            status = bench_signature.main(["--binary", "/nonexistent/janus"])
        self.assertEqual(status, 2)
        self.assertIn("no engine binary", printed.getvalue())


class ResolveBinaryTest(unittest.TestCase):
    def test_a_windows_executable_is_found_without_its_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            executable = pathlib.Path(directory) / "janus.exe"
            executable.write_bytes(b"")
            self.assertEqual(
                bench_signature.resolve_binary(str(pathlib.Path(directory) / "janus")),
                executable,
            )



class OpenBenchNumbersTest(unittest.TestCase):
    def test_the_command_line_totals_are_read(self) -> None:
        output = (
            "info string bench signature 0123 corpus 1 budget 60000 positions 12 nodes 600000\n"
            "info string bench timing elapsed_ms 1001 nps 599360\n"
            "info string bench depth 12 corpus 1 positions 12 nodes 1040734 evaluator Classical\n"
            "Nodes searched: 1040734\nNodes/second: 625115\n"
        )
        self.assertEqual(bench_signature.openbench_numbers(output), (1040734, 625115))
        self.assertEqual(bench_signature.openbench_numbers(output.replace("\n", "\r\n")), (1040734, 625115))

    def test_nothing_matching_is_none(self) -> None:
        self.assertEqual(bench_signature.openbench_numbers(""), (None, None))
        self.assertEqual(bench_signature.openbench_numbers("bestmove e2e4\n"), (None, None))
if __name__ == "__main__":
    unittest.main()
