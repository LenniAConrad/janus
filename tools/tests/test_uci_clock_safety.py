#!/usr/bin/env python3
"""Tests for the clock-safety check, including that it fails when it should.

The bounds are the point of the check, so each one is driven end to end against
a stub engine built to break exactly that bound: one that answers far too late,
and one that never thinks at all.
"""

from __future__ import annotations

import os
import pathlib
import queue
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import uci_clock_safety as clock
from janus_tools.uci import UciEngine

STUB = '''#!/usr/bin/env python3
"""A UCI engine that answers every search after a fixed delay.

`go ponder` waits for `ponderhit`, and the answer then comes after its own
delay.
"""
import sys
import time

DELAY = {delay}
PONDER_DELAY = {ponder_delay}
EARLY_PONDER = {early_ponder}

for line in sys.stdin:
    command = line.strip()
    if command == "uci":
        print("id name Stub")
        print("uciok", flush=True)
    elif command == "isready":
        print("readyok", flush=True)
    elif command == "ponderhit":
        time.sleep(PONDER_DELAY)
        print("bestmove e2e4", flush=True)
    elif command.startswith("go ponder"):
        if EARLY_PONDER:
            print("bestmove e2e4", flush=True)
    elif command.startswith("go"):
        time.sleep(DELAY)
        print("bestmove e2e4", flush=True)
    elif command == "quit":
        break
'''


def write_stub(directory: str, delay: float, ponder_delay: float | None = None,
               early_ponder: bool = False) -> str:
    """Write an executable stub engine that sleeps `delay` seconds per search.

    # Arguments

    * `directory` - directory to write into
    * `delay` - seconds each search takes
    * `ponder_delay` - seconds from `ponderhit` to its answer; `delay` if omitted
    * `early_ponder` - also answer `go ponder` at once, before `ponderhit`

    # Returns

    The path to the stub.
    """
    path = pathlib.Path(directory) / "stub-engine"
    ponder = delay if ponder_delay is None else ponder_delay
    path.write_text(STUB.format(delay=delay, ponder_delay=ponder, early_ponder=early_ponder),
                    encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def run_against(
    binary: str,
    *extra: str,
    model: bool = True,
    ponder_clocks: tuple[int, ...] = (clock.AWAKE_CLOCK_MS,),
) -> tuple[int, str]:
    """Run the check against one engine and capture its report.

    One position and one clock of each kind, because a stub proves a bound has
    teeth in one arm and the real check is the one that needs breadth.

    # Arguments

    * `binary` - engine to drive
    * `extra` - further command-line arguments
    * `model` - whether to pass a `--model` file
    * `ponder_clocks` - the ponder arm's clocks; the generous one by default, so
      a stub's delay is judged by the arm a test is about

    # Returns

    The exit status and everything printed.
    """
    argv = ["uci_clock_safety.py", "--binary", binary, *extra]
    if model:
        network = pathlib.Path(binary).with_name("model.nnue")
        network.write_bytes(b"not a real network, only its presence is checked")
        argv += ["--model", str(network)]
    printed: list[str] = []
    with mock.patch.object(sys, "argv", argv), mock.patch.object(
        clock, "POSITIONS", (("start", "startpos", True),)
    ), mock.patch.object(clock, "CLOCKS", (clock.AWAKE_CLOCK_MS,)), mock.patch.object(
        clock, "PONDER_CLOCKS", ponder_clocks
    ), mock.patch.object(
        clock, "MOVETIMES", (50,)
    ), mock.patch(
        "builtins.print", lambda *args, **_: printed.append(" ".join(str(a) for a in args))
    ):
        status = clock.main()
    return status, "\n".join(printed)


SCRIPT = (pathlib.Path(__file__).resolve().parents[2] / "scripts") / "uci_clock_safety.py"

class ClockVerdictTest(unittest.TestCase):
    def test_an_answer_inside_the_clock_is_accepted(self) -> None:
        self.assertEqual(clock.clock_verdict(80.0, 100), "")

    def test_an_answer_just_past_the_clock_is_within_the_slack(self) -> None:
        self.assertEqual(clock.clock_verdict(100.0 + clock.CLOCK_SLACK_MS - 1.0, 100), "")

    def test_a_late_answer_is_reported_with_both_numbers(self) -> None:
        complaint = clock.clock_verdict(500.0, 100)
        self.assertIn("500.0", complaint)
        self.assertIn("100", complaint)


class MovetimeVerdictTest(unittest.TestCase):
    def test_a_movetime_met_closely_is_accepted(self) -> None:
        self.assertEqual(clock.movetime_verdict(210.0, 200), "")

    def test_a_zero_slack_refuses_any_lateness(self) -> None:
        """`st=` controls give no margin, which `--movetime-slack 0` reproduces."""
        self.assertEqual(clock.movetime_verdict(199.0, 200, 0.0), "")
        self.assertIn("movetime 200", clock.movetime_verdict(200.5, 200, 0.0))

    def test_a_movetime_blown_through_is_reported(self) -> None:
        self.assertIn("movetime 50", clock.movetime_verdict(1_000.0, 50))


class HostLoadJudgementTest(unittest.TestCase):
    """A late movetime answer is the host's only under every condition
    (JAN-FLAKE-CLOCK-LOAD); everything else stays a failure."""

    def judge(self, elapsed: float, engine: float | None, load: float | None,
              gap: float | None = 0.4) -> tuple[str, str]:
        return clock.movetime_judgement(elapsed, engine, gap, 200, 25.0, load)

    def test_an_answer_inside_the_bound_needs_no_judgement(self) -> None:
        self.assertEqual(self.judge(210.0, 205.0, 9.0), ("", ""))

    def test_a_loaded_host_carries_the_wall_clock_overshoot(self) -> None:
        complaint, note = self.judge(248.0, 196.0, 8.8)
        self.assertEqual(complaint, "")
        self.assertIn("HOST-LOAD", note)
        self.assertIn("answered in 248.0 ms for movetime 200", note)
        self.assertIn("the engine reported 196 ms", note)
        self.assertIn("load 8.80 per CPU", note)

    def test_an_overshoot_the_engine_reports_fails_at_any_load(self) -> None:
        complaint, note = self.judge(260.0, 240.0, 50.0)
        self.assertIn("answered in 260.0 ms for movetime 200", complaint)
        self.assertIn("the engine reported 240 ms", complaint)
        self.assertEqual(note, "")

    def test_a_gap_between_the_last_info_and_bestmove_is_the_engines(self) -> None:
        # The engine writes the two back to back: a 200 ms gap is a stall in
        # the engine, which no host load excuses (JAN-REVIEW-CLOCKLOAD-BOUND).
        complaint, note = self.judge(248.0, 40.0, 9.0, gap=200.0)
        self.assertIn("answered in 248.0 ms for movetime 200", complaint)
        self.assertIn("then bestmove 200 ms after that report", complaint)
        self.assertEqual(note, "")
        for gap in (25.0, None):
            with self.subTest(gap=gap):
                complaint, note = self.judge(248.0, 196.0, 9.0, gap=gap)
                self.assertEqual(bool(complaint), gap is None)
                self.assertEqual(bool(note), gap is not None)

    def test_a_quiet_host_gets_no_excuse(self) -> None:
        complaint, note = self.judge(248.0, 196.0, clock.HOST_LOAD_PER_CPU)
        self.assertTrue(complaint)
        self.assertEqual(note, "")

    def test_no_reported_time_or_no_load_average_gets_no_excuse(self) -> None:
        for engine, load in ((None, 9.0), (196.0, None)):
            with self.subTest(engine=engine, load=load):
                complaint, note = self.judge(248.0, engine, load)
                self.assertTrue(complaint)
                self.assertEqual(note, "")

    def test_the_reported_time_is_read_from_search_info_only(self) -> None:
        self.assertEqual(
            clock.reported_time_ms("info depth 9 score cp 20 nodes 1 time 196 pv e2e4"), 196.0
        )
        for line in (
            "info string search stopped before depth 1 completed time 5",
            "info depth 9 nodes 1",
            "info depth 9 time x",
            "bestmove e2e4",
            "",
        ):
            with self.subTest(line=line):
                self.assertIsNone(clock.reported_time_ms(line))


class EndToEndTest(unittest.TestCase):
    def test_an_engine_that_answers_late_fails_the_check(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            # Longer than the largest clock and the largest movetime.
            status, report = run_against(write_stub(directory, 1.4))
            self.assertEqual(status, 1, report)
            self.assertIn("on the clock", report)
            self.assertIn("movetime", report)

    def test_classical_needs_no_network(self) -> None:
        """`--eval Classical` runs without `--model`.

        The subject is the missing network, not timing, so the movetime bound
        gets a second of slack: at the default 25 ms a 30 ms stub has 45 ms of
        headroom for being scheduled, and main CI at load average 58 woke it
        at 80.3 ms (main CI on `1ce33cab`, 2026-10-13), which a stub that reports
        no time cannot have excused as host load. The bounds themselves are
        `test_the_movetime_slack_is_the_one_given`'s subject.
        """
        with tempfile.TemporaryDirectory() as directory:
            status, report = run_against(
                write_stub(directory, 0.03),
                "--eval",
                "Classical",
                "--movetime-slack",
                "1000",
                model=False,
            )
            self.assertEqual(status, 0, report)

    def test_upstream_nnue_without_a_network_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(SystemExit, "no network"):
                run_against(write_stub(directory, 0.03), model=False)

    def test_the_movetime_slack_is_the_one_given(self) -> None:
        """60 ms for movetime 50 is inside a 200 ms slack and outside zero.

        The stub's answer is late by 10 ms at the least and by far less than
        200 ms on any host, so neither half depends on scheduling.
        """
        with tempfile.TemporaryDirectory() as directory:
            stub = write_stub(directory, 0.06)
            status, report = run_against(stub, "--movetime-slack", "200")
            self.assertEqual(status, 0, report)
            status, report = run_against(stub, "--movetime-slack", "0")
            self.assertEqual(status, 1, report)
            self.assertIn("for movetime 50", report)

    def test_an_answer_while_pondering_fails_the_check(self) -> None:
        """`go ponder` answered at once, and `ponderhit` answered too: the early
        `bestmove` must not pass for an instant answer to `ponderhit`."""
        with tempfile.TemporaryDirectory() as directory:
            status, report = run_against(
                write_stub(directory, 0.03, early_ponder=True), ponder_clocks=(100,)
            )
            self.assertEqual(status, 1, report)
            self.assertIn("[go ponder wtime 100]: answered while pondering: bestmove e2e4", report)

    def test_a_late_answer_to_ponderhit_fails_the_check(self) -> None:
        """Searches answer in 30 ms, but `ponderhit` only after 500 ms."""
        with tempfile.TemporaryDirectory() as directory:
            status, report = run_against(write_stub(directory, 0.03, 0.5), ponder_clocks=(100,))
            self.assertEqual(status, 1, report)
            self.assertIn("[go ponder wtime 100, ponderhit]", report)
            self.assertNotIn("for movetime", report)

    def test_an_engine_that_never_thinks_fails_the_check(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            status, report = run_against(write_stub(directory, 0.0))
            self.assertEqual(status, 1, report)
            self.assertIn("which is not a search", report)


class ThreadOptionTest(unittest.TestCase):
    """The thread count must be selectable, because a real defect needed it.

    `FIX-20260914-659` was a clock defect that appeared only above one thread:
    helpers checked their hard deadline only, so joining them held `bestmove`
    411 ms past a finished search. This check pinned one thread, so nothing
    guarded that fix (`TEST-20260918-786`). The gate now runs it at four, which
    works only while the flag exists and keeps its default.
    """

    def test_the_threads_flag_exists_and_defaults_to_one(self) -> None:
        result = subprocess.run(
            ["python3", str(SCRIPT), "--help"],
            check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--threads", result.stdout)
        self.assertIn("default: 1", result.stdout)

    def test_the_help_names_the_defect_it_guards(self) -> None:
        result = subprocess.run(
            ["python3", str(SCRIPT), "--help"],
            check=False, stdout=subprocess.PIPE, text=True,
        )
        self.assertIn("659", result.stdout)


class RefusalResponseTest(unittest.TestCase):
    """A ready or move token cannot turn an explicit engine refusal into evidence."""

    def drive(self, phase: str, diagnostic: str, ponder: bool = False) -> None:
        """Run real pipes and check that every acquired child is reaped and closed."""
        code = f'''
import sys
for raw in sys.stdin:
    command = raw.strip()
    if command == 'uci':
        print('id name Stub\\nuciok', flush=True)
    elif command == 'isready':
        print('readyok', flush=True)
    elif command == 'quit':
        break
    else:
        if command.startswith({phase!r}):
            print({diagnostic!r}, flush=True)
        if command.startswith('go ') or command == 'ponderhit':
            print('bestmove e2e4', flush=True)
'''
        original = subprocess.Popen
        children = []

        def spawn(_argv, **kwargs):
            child = original([sys.executable, '-u', '-c', code], **kwargs)
            children.append(child)
            return child

        with mock.patch.object(subprocess, 'Popen', side_effect=spawn):
            session = None
            try:
                session = clock.Session('stub', ['Threads value 1'])
                if ponder:
                    session.timed_ponderhit('startpos', 1000)
                else:
                    session.timed_search('startpos', 'nodes 10')
            finally:
                if session is not None and session.process.poll() is None:
                    session.quit()
                for child in children:
                    self.assertIsNotNone(child.poll(), 'clock verifier leaked its child')
                    self.assertTrue(child.stdin.closed)
                    self.assertTrue(child.stdout.closed)

    def test_refused_setup_position_and_search_fail_before_accepting_completion(self) -> None:
        for phase, message in (
            ('setoption ', 'invalid Threads value: 2048'),
            ('position ', 'invalid position: illegal move'),
            ('go ', 'search failed: workspace unavailable'),
            ('go ', 'search worker could not start: unavailable'),
            ('go ', 'search worker panicked'),
            ('go ', 'neural evaluation requires setoption name Eval File value PATH'),
        ):
            with self.subTest(phase=phase, message=message):
                with self.assertRaisesRegex(SystemExit, 'engine refused request'):
                    self.drive(phase, 'info string ' + message)

    def test_refusal_during_ponder_silence_also_fails(self) -> None:
        with self.assertRaisesRegex(SystemExit, 'engine refused request'):
            self.drive('go ponder ', 'info string search worker panicked', ponder=True)

    def test_successful_backend_report_remains_accepted(self) -> None:
        self.drive('go ', 'info string backend scalar')


class OutputBoundsTest(unittest.TestCase):
    """Real pipes must reject malformed or excessive output before accepting a move."""

    def drive(self, output: str, *, ponder: bool = False) -> None:
        """Run one scripted search and verify that its child and pipes are released."""
        code = '''
import sys
for raw in sys.stdin:
    command = raw.strip()
    if command == 'uci':
        print('uciok', flush=True)
    elif command == 'isready':
        print('readyok', flush=True)
    elif command == 'quit':
        break
    elif command.startswith('go '):
        exec(OUTPUT)
'''.replace('OUTPUT', repr(output))
        original = subprocess.Popen
        children = []

        def spawn(_argv, **kwargs):
            child = original([sys.executable, '-u', '-c', code], **kwargs)
            children.append(child)
            return child

        with mock.patch.object(subprocess, 'Popen', side_effect=spawn):
            session = None
            try:
                session = clock.Session('stub', [])
                if ponder:
                    session.send('go ponder wtime 1000 btime 1000')
                    session.silent_about_moves(1)
                else:
                    session.timed_search('startpos', 'nodes 10')
            finally:
                if session is not None and session.process.poll() is None:
                    session.quit()
                for child in children:
                    self.assertIsNotNone(child.poll(), 'clock verifier leaked its child')
                    self.assertTrue(child.stdin.closed)
                    self.assertTrue(child.stdout.closed)

    def test_oversized_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(SystemExit, 'line exceeds'):
            self.drive(f"print('x' * {UciEngine.max_line_chars + 1}); print('bestmove e2e4', flush=True)")

    def test_unterminated_move_is_rejected(self) -> None:
        with self.assertRaisesRegex(SystemExit, 'unterminated'):
            self.drive("sys.stdout.write('bestmove e2e4'); sys.stdout.flush(); sys.exit(0)")

    def test_chatter_is_bounded_during_search_and_ponder_silence(self) -> None:
        for ponder in (False, True):
            for limits, output in (
                ({'max_exchange_lines': 4}, "print('info string noise\\n' * 5, end='')"),
                ({'max_exchange_chars': 64}, "print('info string ' + 'x' * 64)"),
            ):
                with self.subTest(ponder=ponder, limits=limits), \
                     mock.patch.multiple(clock.Session, create=True, **limits), \
                     self.assertRaisesRegex(SystemExit, 'exchange limit'):
                    self.drive(output + "; print('bestmove e2e4', flush=True)", ponder=ponder)

    def test_arrival_time_precedes_delayed_consumption(self) -> None:
        code = "print('info depth 1 time 7\\nbestmove e2e4', flush=True)"
        original = subprocess.Popen
        with mock.patch.object(subprocess, 'Popen', side_effect=lambda _argv, **kw:
                               original([sys.executable, '-u', '-c', code], **kw)):
            # This process intentionally skips the handshake to isolate arrival timing.
            session = clock.Session.__new__(clock.Session)
            UciEngine.__init__(session, 'clock', 'stub')
            try:
                session.pump.join(timeout=2)
                self.assertFalse(session.pump.is_alive())
                before_read = time.monotonic()
                session.expect('bestmove')
                self.assertLessEqual(session.reported_arrival, session.arrival)
                self.assertLessEqual(session.arrival, before_read)
                self.assertEqual(session.reported_ms, 7)
            finally:
                session.quit()


class ResponseDeadlineTest(unittest.TestCase):
    def session(self) -> clock.Session:
        session = clock.Session.__new__(clock.Session)
        session.process = mock.Mock()
        session.process.poll.return_value = None
        session.process.stdout.readline.side_effect = AssertionError("unbounded blocking read")
        session.lines = mock.Mock()
        session._read_error = None
        session.close = mock.Mock()
        return session

    def test_silence_times_out_and_reaps_the_owned_process(self) -> None:
        session = self.session()
        session.lines.get.side_effect = queue.Empty
        with mock.patch.object(clock.time, "monotonic", return_value=0), \
             self.assertRaisesRegex(SystemExit, "timeout"):
            session.expect("bestmove")
        session.close.assert_called_once()

    def test_chatter_does_not_extend_the_total_deadline(self) -> None:
        session = self.session()
        session.lines.get.return_value = ("info depth 1", 0.0)
        with mock.patch.object(clock.time, "monotonic", side_effect=[0, 0, 31]), \
             self.assertRaisesRegex(SystemExit, "timeout"):
            session.expect("bestmove")
        session.lines.get.assert_called_once()

    def test_eof_is_not_a_successful_answer(self) -> None:
        session = self.session()
        session.lines.get.return_value = None
        with self.assertRaisesRegex(SystemExit, "exited"):
            session.expect("bestmove")

    def test_initialization_eof_cleans_up_before_session_is_returned(self) -> None:
        original = subprocess.Popen
        children = []

        def spawn(_argv, **kwargs):
            child = original([sys.executable, '-c', 'pass'], **kwargs)
            children.append(child)
            return child

        with mock.patch.object(subprocess, 'Popen', side_effect=spawn), \
             self.assertRaisesRegex(SystemExit, "exited"):
            clock.Session("fake", [])
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertTrue(children[0].stdin.closed)
        self.assertTrue(children[0].stdout.closed)

    def test_answer_before_the_deadline_is_returned(self) -> None:
        session = self.session()
        session.lines.get.return_value = ("bestmove e2e4", 0.0)
        self.assertEqual(session.expect("bestmove"), "bestmove e2e4")
        session.process.kill.assert_not_called()


class WriteFailureTest(unittest.TestCase):
    """A write to an engine that has died ends the run like a failed read does."""

    @staticmethod
    def die_then_write(session: clock.Session, *_arguments: object) -> None:
        """Stand in for a search: the engine dies, then the check writes to it."""
        session.process.kill()
        session.process.wait()
        session.send("ucinewgame")

    def test_a_write_to_a_dead_engine_ends_the_run_with_a_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = clock.Session(write_stub(directory, 0.0), [])
            self.addCleanup(session.close)
            session.process.kill()
            session.process.wait()
            with self.assertRaisesRegex(SystemExit, "clock verifier: input"):
                session.send("isready")

    def test_main_closes_every_session_when_a_write_fails(self) -> None:
        for target in ("timed_search", "timed_ponderhit"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                created: list[clock.Session] = []
                original = clock.Session.__init__

                def recording(session: clock.Session, *arguments: object) -> None:
                    original(session, *arguments)
                    created.append(session)

                with mock.patch.object(clock.Session, "__init__", recording), \
                        mock.patch.object(clock.Session, target, self.die_then_write), \
                        self.assertRaisesRegex(SystemExit, "clock verifier: input"):
                    run_against(write_stub(directory, 0.0))
                # The search arm opens one session; the ponder arm a second.
                self.assertEqual(len(created), 1 if target == "timed_search" else 2)
                for session in created:
                    self.addCleanup(session.close)
                    self.assertIsNotNone(session.process.poll(), "main left its child running")
                    self.assertFalse(session.pump.is_alive())
                    self.assertFalse(session.writer.is_alive())
                    self.assertTrue(session.process.stdin.closed)
                    self.assertTrue(session.process.stdout.closed)

if __name__ == "__main__":
    os.chdir((pathlib.Path(__file__).resolve().parents[2] / "scripts"))
    unittest.main()
