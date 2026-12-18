#!/usr/bin/env python3
"""Real-pipe regressions for streaming analysis and trustworthy completion records."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import uci_analyse

FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
REPORT = "info depth 2 multipv 1 score cp 23 lowerbound nodes 31 pv e2e4 e7e5"
FIXTURE = """
import sys
for raw in sys.stdin:
    command = raw.strip()
    if command == 'uci':
        print('id name Janus\\nuciok', flush=True)
    elif command == 'isready':
        print('readyok', flush=True)
    elif command == 'quit':
        SHUTDOWN
    elif command.startswith('go '):
        GO
    elif command.startswith('position fen '):
        POSITION
    elif command.startswith('setoption '):
        OPTION
"""


class StreamingAnalysisTest(unittest.TestCase):
    """Exercise lifecycle failures through the actual transport and reader thread."""

    def drive(self, source=None, go=None, position="pass", option="pass", output=None,
              timeout="3", shutdown="break", limit=("--nodes", "50"), hold_stdout=False):
        """Run a controllable child, retaining its completion events and exit state."""
        code = FIXTURE.replace("GO", go if go is not None else
                               f"print({REPORT!r} + '\\nbestmove e2e4', flush=True)")
        code = code.replace("POSITION", position).replace("OPTION", option)
        code = code.replace("SHUTDOWN", shutdown)
        original = subprocess.Popen
        children = []
        held_writers = []
        engines = []
        close = uci_analyse.AnalysisEngine.close

        def track_close(engine):
            engines.append(engine)
            close(engine)
            self.assertEqual(engine.process.returncode, 0)
            self.assertTrue(engine.pump.is_alive(), "fixture did not retain stdout")

        def spawn(*args, **kwargs):
            if hold_stdout:
                # Model an inherited stdout writer without leaving a descendant
                # process behind. Only the test releases this end of the pipe.
                read_fd, write_fd = os.pipe()
                held_writers.append(write_fd)
                kwargs["stdout"] = write_fd
            child = original([sys.executable, "-u", "-c", code], **kwargs)
            if hold_stdout:
                child.stdout = os.fdopen(read_fd, encoding="utf-8")
            children.append(child)
            return child

        args = uci_analyse.arguments(["--engine", sys.executable, "--eval", "Classical",
                                      *limit, "--timeout", timeout])
        self.output = output if output is not None else io.StringIO()
        tracking = (mock.patch.object(uci_analyse.AnalysisEngine, "close", track_close)
                    if hold_stdout else contextlib.nullcontext())
        with mock.patch("janus_tools.uci.subprocess.Popen", side_effect=spawn), tracking:
            try:
                return uci_analyse.analyse(args, source or io.StringIO(FEN + "\n"), self.output)
            finally:
                for descriptor in held_writers:
                    os.close(descriptor)
                for engine in engines:
                    engine.pump.join(timeout=3)
                    self.assertFalse(engine.pump.is_alive(), "fixture retained the reader")
                    close(engine)
                for child in children:
                    self.assertIsNotNone(child.poll(), "analysis leaked its child")
                    self.assertTrue(child.stdin.closed)
                    self.assertTrue(child.stdout.closed)

    def events(self):
        """Decode the complete JSONL records, including those preceding a failure."""
        return [json.loads(line) for line in self.output.getvalue().splitlines()]

    def test_repeated_positions_keep_raw_reports_and_finish_each_before_reading_next(self):
        output = io.StringIO()

        class StreamingInput:
            """Refuse an unbounded read or reading ahead of completed output."""

            def __init__(self):
                self.index = 0

            def readline(self, size):
                self_test.assertEqual(size, uci_analyse.MAX_FEN_CHARS + 3)
                if self.index:
                    self_test.assertIn(f'"type": "complete", "index": {self.index}',
                                       output.getvalue())
                self.index += 1
                return FEN + "\n" if self.index <= 3 else ""

        self_test = self
        self.assertEqual(self.drive(source=StreamingInput(), output=output), 3)
        events = self.events()
        session = events[0]
        self.assertEqual(session["schema"], "janus-analysis/v1")
        self.assertEqual(len(session["engine"]["sha256"]), 64)
        self.assertIsNone(session["model"])
        self.assertIn("Eval value Classical", session["options"])
        self.assertIn("Threads value 1", session["options"])
        self.assertIn("Hash value 32", session["options"])
        self.assertEqual([event["line"] for event in events
                          if event["type"] == "uci" and event["line"].startswith("info")],
                         [REPORT] * 3)
        self.assertEqual([event["index"] for event in events if event["type"] == "complete"],
                         [1, 2, 3])
        self.assertEqual(events[-1], {"type": "end", "positions": 3})

    def test_duplicate_or_stale_bestmove_never_completes_a_position(self):
        for kwargs in ({"go": "print('bestmove e2e4\\nbestmove d2d4', flush=True)"},
                       {"position": "print('bestmove d2d4', flush=True)"},
                       {"position": f"print({REPORT!r}, flush=True)"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(RuntimeError, "unexpected|stale"):
                    self.drive(**kwargs)
                self.assertFalse(any(event["type"] in ("complete", "end")
                                     for event in self.events()))

    def test_refused_config_and_position_do_not_become_successful_fallbacks(self):
        for kwargs in ({"option": "print('info string invalid Hash value', flush=True)"},
                       {"position": "print('info string invalid FEN', flush=True)"},
                       {"go": "print('info string refusing to search\\nbestmove 0000', flush=True)"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(RuntimeError, "refused"):
                    self.drive(**kwargs)
                self.assertFalse(any(event["type"] in ("complete", "end")
                                     for event in self.events()))

    def test_bad_completion_tokens_and_unsolicited_readiness_fail(self):
        for line in ("bestmove", "bestmove e9e4", "bestmove e2e4 extra", "readyok"):
            with self.subTest(line=line):
                with self.assertRaisesRegex(RuntimeError, "unexpected|malformed"):
                    self.drive(go=f"print({line!r}, flush=True)")

    def test_changed_depth_budget_never_completes_a_position(self):
        for depth, effective in (("119", 118), ("9" * 40, 118)):
            with self.subTest(depth=depth, effective=effective):
                line = f"info string go depth clamped to {effective}\nbestmove e2e4"
                with self.assertRaisesRegex(RuntimeError, "changed.*search budget"):
                    self.drive(go=f"print({line!r}, flush=True)", limit=("--depth", depth))
                self.assertFalse(any(event["type"] in ("complete", "end")
                                     for event in self.events()))

    def test_later_budget_change_retains_only_previously_completed_positions(self):
        go = ("print(('info string go depth clamped to 118\\n' if "
              "globals().get('finished') else '') + 'bestmove e2e4', flush=True); "
              "finished = True")
        with self.assertRaisesRegex(RuntimeError, "changed.*search budget"):
            self.drive(source=io.StringIO((FEN + "\n") * 2), go=go,
                       limit=("--depth", "2"))
        events = self.events()
        self.assertEqual([event["index"] for event in events if event["type"] == "complete"], [1])
        self.assertEqual(events[-1], {"type": "position", "index": 2, "fen": FEN})
        self.assertFalse(any(event["type"] == "end" for event in events))

    def test_silent_search_deadline_closes_child_without_completion(self):
        with self.assertRaisesRegex(RuntimeError, "timeout waiting for bestmove"):
            self.drive(go="pass", timeout="0.5")
        self.assertEqual(self.events()[-1]["type"], "position")

    def test_empty_input_completes_a_zero_position_session(self):
        self.assertEqual(self.drive(source=io.StringIO("")), 0)
        self.assertEqual(self.events()[-1], {"type": "end", "positions": 0})

    def test_shutdown_failure_cannot_publish_session_end(self):
        close = uci_analyse.AnalysisEngine.close

        def failed_shutdown(engine):
            close(engine)
            raise RuntimeError("shutdown failed")

        with mock.patch.object(uci_analyse.AnalysisEngine, "close", failed_shutdown):
            with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
                self.drive()
        self.assertEqual(self.events()[-1]["type"], "complete")

    def test_shutdown_failure_preserves_the_original_input_error_or_cancellation(self):
        close = uci_analyse.AnalysisEngine.close

        def failed_shutdown(engine):
            close(engine)
            raise OSError("shutdown failed")

        for error in (ValueError("invalid corpus record"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                source = mock.Mock()
                source.readline.side_effect = [FEN + "\n", error]
                with mock.patch.object(uci_analyse.AnalysisEngine, "close", failed_shutdown):
                    with self.assertRaises(type(error)) as caught:
                        self.drive(source=source)
                self.assertIs(caught.exception, error)
                self.assertEqual(self.events()[-1]["type"], "complete")
                self.assertFalse(any(event["type"] == "end" for event in self.events()))

    def test_nonzero_shutdown_retains_completed_positions_without_session_end(self):
        for source, count in ((FEN + "\n", 1), ("", 0)):
            with self.subTest(positions=count):
                with self.assertRaisesRegex(RuntimeError, "exited with 7 during shutdown"):
                    self.drive(source=io.StringIO(source), shutdown="sys.exit(7)")
                events = self.events()
                self.assertEqual(sum(event["type"] == "complete" for event in events), count)
                self.assertFalse(any(event["type"] == "end" for event in events))

    def test_malformed_shutdown_output_cannot_publish_session_end(self):
        for payload in ("b'unfinished'", "b'\\xff\\n'", "b'x' * (64 * 1024 + 1) + b'\\n'"):
            for source, count in ((FEN + "\n", 1), ("", 0)):
                with self.subTest(payload=payload, positions=count):
                    shutdown = f"sys.stdout.buffer.write({payload}); sys.stdout.flush(); break"
                    with self.assertRaisesRegex(RuntimeError, "output.*shutdown"):
                        self.drive(source=io.StringIO(source), shutdown=shutdown)
                    events = self.events()
                    self.assertEqual(sum(event["type"] == "complete" for event in events), count)
                    self.assertFalse(any(event["type"] == "end" for event in events))

    def test_shutdown_framing_failure_does_not_replace_an_earlier_error(self):
        with self.assertRaisesRegex(RuntimeError, "refused.*invalid FEN"):
            self.drive(position="print('info string invalid FEN', flush=True)",
                       shutdown="sys.stdout.write('unfinished'); sys.stdout.flush(); break")
        self.assertFalse(any(event["type"] in ("complete", "end")
                             for event in self.events()))

    def test_unfinished_output_reader_cannot_publish_session_end(self):
        for source, count in ((FEN + "\n", 1), ("", 0)):
            with self.subTest(positions=count):
                with self.assertRaisesRegex(RuntimeError, "output.*shutdown"):
                    self.drive(source=io.StringIO(source), hold_stdout=True)
                events = self.events()
                self.assertEqual(sum(event["type"] == "complete" for event in events), count)
                self.assertFalse(any(event["type"] == "end" for event in events))

    def test_unfinished_output_reader_does_not_replace_an_earlier_error(self):
        with self.assertRaisesRegex(RuntimeError, "refused.*invalid FEN"):
            self.drive(position="print('info string invalid FEN', flush=True)", hold_stdout=True)
        self.assertFalse(any(event["type"] in ("complete", "end")
                             for event in self.events()))

    def test_forced_shutdown_retains_completed_position_without_session_end(self):
        with self.assertRaisesRegex(RuntimeError, "exited with .* during shutdown"):
            self.drive(shutdown="__import__('time').sleep(60)")
        self.assertEqual(self.events()[-1]["type"], "complete")

    @unittest.skipUnless(os.name == "posix", "requires catchable POSIX SIGTERM")
    def test_sigterm_reaps_child_without_committing_interrupted_work(self):
        for completed in (False, True):
            with self.subTest(completed=completed), tempfile.TemporaryDirectory() as directory:
                pidfile = pathlib.Path(directory) / "engine.pid"
                executable = pathlib.Path(directory) / "engine"
                go = ("print('bestmove e2e4', flush=True)" if completed else
                      "print('info string searching', flush=True); "
                      "__import__('time').sleep(60)")
                code = FIXTURE.replace("GO", go).replace("SHUTDOWN", "break")
                code = code.replace("POSITION", "pass").replace("OPTION", "pass")
                executable.write_text(f"#!{sys.executable}\nimport os, pathlib\n"
                                      f"pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()))\n"
                                      + code)
                executable.chmod(0o700)
                driver = uci_analyse.UciEngine("analysis CLI", sys.executable, arguments=(
                    str(pathlib.Path(uci_analyse.__file__).resolve()),
                    "--engine", str(executable), "--eval", "Classical", "--nodes", "50"))
                child_pid = None
                try:
                    driver.send(FEN)
                    records = [json.loads(line) for line in driver.iter_until(
                        lambda line: json.loads(line).get("type") == "complete" if completed
                        else json.loads(line).get("line") == "info string searching",
                        5, "completed position or active search")]
                    child_pid = int(pidfile.read_text())
                    driver.process.send_signal(signal.SIGTERM)
                    driver.process.wait(timeout=12)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(child_pid, 0)
                    self.assertEqual(driver.process.returncode, 128 + signal.SIGTERM)
                    self.assertEqual(sum(record["type"] == "complete" for record in records),
                                     int(completed))
                    remaining = []
                    with self.assertRaisesRegex(RuntimeError, "engine exited"):
                        for line in driver.iter_until(lambda _: False, 1, "EOF"):
                            remaining.append(line)
                    self.assertEqual(remaining, ["analysis interrupted"])
                finally:
                    driver.close()
                    if child_pid is None and pidfile.exists():
                        child_pid = int(pidfile.read_text())
                    if child_pid is not None:
                        try:
                            os.kill(child_pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_terminal_and_ponder_moves_are_preserved(self):
        for line in ("bestmove 0000", "bestmove e7e8q ponder a7a8n"):
            with self.subTest(line=line):
                self.drive(go=f"print({line!r}, flush=True)")
                self.assertEqual(self.events()[-2]["bestmove"], line)

    @unittest.skipUnless(os.name == "posix", "requires catchable POSIX SIGTERM")
    def test_cli_restores_signal_handler_after_success_failure_and_cancellation(self):
        previous = signal.getsignal(signal.SIGTERM)

        def terminated(*_args):
            try:
                signal.raise_signal(signal.SIGTERM)
            finally:
                self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
                signal.raise_signal(signal.SIGTERM)

        for effect, code, diagnostic in (
                (None, 0, ""), (RuntimeError("failed"), 1, "analysis failed: failed"),
                (KeyboardInterrupt(), 130, "analysis interrupted"),
                (terminated, 143, "analysis interrupted")):
            with self.subTest(code=code), mock.patch("uci_analyse.analyse", side_effect=effect):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    self.assertEqual(uci_analyse.main([
                        "--engine", sys.executable, "--eval", "Classical", "--nodes", "50"]), code)
                self.assertEqual(stderr.getvalue().strip(), diagnostic)
                self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_input_and_output_failures_close_the_child(self):
        with self.assertRaisesRegex(ValueError, "six-field"):
            self.drive(source=io.StringIO("garbage\n"))

        class BrokenOutput(io.StringIO):
            """Model a downstream consumer closing its pipe mid-session."""

            def write(self, value):
                raise BrokenPipeError("closed downstream")

        with self.assertRaises(BrokenPipeError):
            self.drive(output=BrokenOutput())

    def test_move_clause_input_retains_only_previous_completed_positions(self):
        record = FEN.rsplit(" ", 2)[0] + " moves e2e4"
        for prefix, completed in (("", []), (FEN + "\n", [1])):
            with self.subTest(completed=completed):
                with self.assertRaisesRegex(ValueError, "six-field"):
                    self.drive(source=io.StringIO(prefix + record + "\n"))
                events = self.events()
                self.assertEqual([event["index"] for event in events
                                  if event["type"] == "complete"], completed)
                self.assertEqual(sum(event["type"] == "position" for event in events),
                                 len(completed))
                self.assertFalse(any(event["type"] == "end" for event in events))


class InputContractTest(unittest.TestCase):
    """Fail before engine startup when input cannot be one safe finite request."""

    def test_bounded_ascii_fen_records(self):
        self.assertEqual(list(uci_analyse.fens(io.StringIO(FEN + "\r\n" + FEN))), [FEN, FEN])
        for text in ("\n", "x" * 2000, FEN + "\x00", FEN + " moves e2e4", FEN + "\rquit"):
            with self.subTest(text=text[:60]):
                with self.assertRaises(ValueError):
                    list(uci_analyse.fens(io.StringIO(text)))

    def test_six_tokens_cannot_embed_a_uci_move_clause(self):
        fields = FEN.split()
        for index in range(len(fields)):
            record = " ".join(fields[:index] + ["moves"] + fields[index + 1:])
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "six-field"):
                    list(uci_analyse.fens(io.StringIO(record)))

    def test_explicit_neural_model_and_finite_positive_limits(self):
        base = ["--engine", sys.executable, "--eval", "Classical", "--depth", "2"]
        for extra in (["--timeout", "nan"], ["--timeout", "inf"], ["--timeout", "0"],
                      ["--threads", "0"], ["--nodes", "10"], ["--model", "unused"],
                      ["--eval", "UpstreamNNUE"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    uci_analyse.arguments(base + extra)

    def test_node_budget_wire_boundary_is_checked_before_startup(self):
        base = ["--engine", sys.executable, "--eval", "Classical", "--nodes"]
        maximum = (1 << 64) - 1
        for nodes in (1, maximum):
            with self.subTest(nodes=nodes):
                self.assertEqual(uci_analyse.arguments(base + [str(nodes)]).nodes, nodes)
        stderr = io.StringIO()
        with mock.patch("uci_analyse.file_identity") as identity, \
                mock.patch("janus_tools.uci.subprocess.Popen") as spawn:
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                uci_analyse.main(base + [str(maximum + 1)])
            self.assertEqual(error.exception.code, 2)
            identity.assert_not_called()
            spawn.assert_not_called()
        self.assertIn("--nodes", stderr.getvalue())
        self.assertIn(str(maximum), stderr.getvalue())

    def test_nonregular_or_control_delimited_files_are_refused(self):
        for path in (pathlib.Path(__file__).parent, pathlib.Path("not\na\nmodel")):
            with self.assertRaises(ValueError):
                uci_analyse.file_identity(path)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX named pipes")
    def test_regular_file_replaced_by_fifo_cannot_block_hashing(self):
        code = """
import hashlib
import os
import pathlib
import sys
from unittest import mock
import uci_analyse
path = pathlib.Path(sys.argv[1])
assert uci_analyse.file_identity(path) == {
    'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
original = pathlib.Path.is_file
def replace(candidate):
    result = original(candidate)
    if candidate == path:
        candidate.unlink()
        os.mkfifo(candidate)
    return result
with mock.patch.object(pathlib.Path, 'is_file', replace):
    try:
        uci_analyse.file_identity(path)
    except ValueError as error:
        assert 'regular file' in str(error), error
    else:
        raise AssertionError('replacement FIFO was admitted')
"""
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory).resolve() / "model"
            path.write_bytes(b"regular input\r\n\x00\xff")
            result = subprocess.run([sys.executable, "-W", "error::ResourceWarning",
                                     "-c", code, str(path)],
                                    cwd=pathlib.Path(uci_analyse.__file__).resolve().parent,
                                    capture_output=True, text=True, timeout=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def test_timeout_platform_boundary_is_checked_before_startup(self):
        base = ["--engine", sys.executable, "--eval", "Classical", "--depth", "2"]
        for timeout in (0.125, threading.TIMEOUT_MAX):
            with self.subTest(timeout=timeout):
                args = uci_analyse.arguments(base + ["--timeout", str(timeout)])
                self.assertEqual(args.timeout, timeout)
        timeout = math.nextafter(threading.TIMEOUT_MAX, math.inf)
        stderr = io.StringIO()
        with mock.patch("janus_tools.uci.subprocess.Popen", side_effect=AssertionError(
                "invalid timeout started the engine")) as spawn:
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                uci_analyse.main(base + ["--timeout", str(timeout)])
            self.assertEqual(error.exception.code, 2)
            spawn.assert_not_called()
        self.assertIn("--timeout", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
