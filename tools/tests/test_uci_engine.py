#!/usr/bin/env python3
"""Exercise the shared queued transport against malformed and noisy subprocesses."""

from __future__ import annotations

import pathlib
import queue
import subprocess
import sys
import threading
import unittest
from itertools import product
from unittest import mock

from janus_tools import uci as uci_engine


class QueuedTransportTest(unittest.TestCase):
    """A deadline alone must not permit unbounded or incomplete output."""

    def test_invalid_timeouts_fail_before_reading_even_queued_output(self) -> None:
        """Invalid budgets cannot hang an empty queue or accept a buffered result."""
        class TransportError(Exception):
            """Preserve the consuming tool's error contract."""

        for timeout in (float("nan"), float("inf"), float("-inf"),
                        threading.TIMEOUT_MAX + 1, 1e100, 0.0, -1.0):
            for line in ("uciok", None):
                with self.subTest(timeout=timeout, queued=line):
                    engine = object.__new__(uci_engine.UciEngine)
                    engine.name = "fixture"
                    engine.error = TransportError
                    engine.lines = mock.Mock()
                    engine.lines.get.return_value = line
                    with self.assertRaisesRegex(TransportError, "timeout must be"):
                        engine.collect_until("uciok", timeout)
                    engine.lines.get.assert_not_called()

    def test_valid_timeouts_preserve_complete_records(self) -> None:
        """Fractional, normal and maximum platform budgets retain the transcript."""
        engine = object.__new__(uci_engine.UciEngine)
        engine.name = "fixture"
        engine.lines = queue.Queue()
        for timeout in (0.125, 30.0, threading.TIMEOUT_MAX):
            with self.subTest(timeout=timeout):
                engine.lines.put("uciok")
                self.assertEqual(engine.collect_until("uciok", timeout), ["uciok"])

    def test_invalid_write_timeouts_reject_before_delivery_and_recover(self) -> None:
        """Refused budgets send no command and do not poison subsequent writes."""
        class TransportError(Exception):
            """Preserve the consuming tool's error contract."""

        engine = self.engine(
            "import sys\nfor command in sys.stdin:\n"
            " line = command.removesuffix('\\n')\n"
            " if line == 'quit': break\n"
            " print(repr(line), flush=True)\n"
            " if line == 'isready': print('readyok', flush=True)\n"
        )
        engine.error = TransportError
        for timeout in (float("nan"), float("inf"), float("-inf"),
                        threading.TIMEOUT_MAX + 1, 1e100, 0.0, -1.0):
            with self.subTest(timeout=timeout):
                with mock.patch.object(engine, "write_timeout", timeout), \
                     mock.patch.object(engine._commands, "put_nowait",
                                       wraps=engine._commands.put_nowait) as enqueue:
                    with self.assertRaisesRegex(TransportError, "timeout must be"):
                        engine.send("position startpos")
                    enqueue.assert_not_called()
                engine.send("isready")
                self.assertEqual(engine.collect_until("readyok", 3),
                                 [repr("isready"), "readyok"])
        # Accepted boundary budgets still flush a command successfully.
        for timeout in (0.125, 30.0, threading.TIMEOUT_MAX):
            with self.subTest(valid_timeout=timeout), \
                 mock.patch.object(engine, "write_timeout", timeout):
                engine.send("isready")
                self.assertEqual(engine.collect_until("readyok", 3),
                                 [repr("isready"), "readyok"])

    def test_thread_refusal_reaps_child_and_closes_pipes(self) -> None:
        """Failed or cancelled startup releases the child and any started threads."""
        popen = subprocess.Popen

        def spawn(*args, **kwargs):
            return popen([sys.executable, "-u", "-c", "import time; time.sleep(60)"],
                         **kwargs)

        start = threading.Thread.start
        for error, refused, started in product(
            (RuntimeError("can't start new thread"), KeyboardInterrupt(), SystemExit(2)),
            (1, 2), (False, True),
        ):
            with self.subTest(error=type(error).__name__, refused=refused, started=started):
                threads = []
                engine = object.__new__(uci_engine.UciEngine)

                def start_or_refuse(thread):
                    threads.append(thread)
                    if len(threads) != refused or started:
                        start(thread)
                    if len(threads) == refused:
                        raise error

                try:
                    with mock.patch.object(uci_engine.subprocess, "Popen", side_effect=spawn), \
                         mock.patch.object(threading.Thread, "start", autospec=True,
                                           side_effect=start_or_refuse):
                        with self.assertRaises(type(error)) as raised:
                            engine.__init__("fixture", pathlib.Path("unused"))
                    self.assertIs(raised.exception, error)
                    child = engine.process
                    self.assertIsNotNone(child.returncode, "constructor did not reap its child")
                    self.assertTrue(child.stdin.closed)
                    self.assertTrue(child.stdout.closed)
                    self.assertFalse(any(thread.is_alive() for thread in threads))
                finally:
                    # Reap even the original implementation when proving failure.
                    engine._stopping.set()
                    engine._write_stopping.set()
                    if engine.process.poll() is None:
                        engine.process.kill()
                    engine.process.wait(timeout=5)
                    for thread in threads:
                        if thread.ident is not None:
                            thread.join(timeout=5)
                    engine.process.stdin.close()
                    engine.process.stdout.close()

    def test_thread_refusal_survives_a_child_that_outlives_its_kill(self) -> None:
        """A failed reap cannot replace the startup error or skip pipe cleanup."""
        popen = subprocess.Popen
        children = []

        def spawn(*args, **kwargs):
            child = popen([sys.executable, "-u", "-c", "import time; time.sleep(60)"],
                          **kwargs)
            # Model a child the bounded reap cannot collect.
            child.wait = mock.Mock(side_effect=subprocess.TimeoutExpired("fixture", 5))
            children.append(child)
            return child

        error = RuntimeError("can't start new thread")
        try:
            with mock.patch.object(uci_engine.subprocess, "Popen", side_effect=spawn), \
                 mock.patch.object(threading.Thread, "start", side_effect=error):
                with self.assertRaises(RuntimeError) as raised:
                    uci_engine.UciEngine("fixture", pathlib.Path("unused"))
            self.assertIs(raised.exception, error)
            self.assertEqual(len(children), 1)
            children[0].wait.assert_called_once_with(timeout=5)
            self.assertTrue(children[0].stdin.closed)
            self.assertTrue(children[0].stdout.closed)
        finally:
            for child in children:
                del child.wait
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)
                child.stdin.close()
                child.stdout.close()

    def test_transport_setup_failure_does_not_spawn_child(self) -> None:
        """Allocate queues and unstarted threads before taking ownership of pipes."""
        popen = subprocess.Popen
        for (module, name, count), error in product(
            ((uci_engine.queue, "Queue", 2), (threading, "Event", 3),
             (threading, "Thread", 2)),
            (MemoryError(), KeyboardInterrupt(), SystemExit(2)),
        ):
            construct = getattr(module, name)
            for refused in range(1, count + 1):
                with self.subTest(constructor=name, refused=refused,
                                  error=type(error).__name__):
                    children = []
                    calls = 0

                    def construct_or_refuse(*args, **kwargs):
                        nonlocal calls
                        calls += 1
                        if calls == refused:
                            raise error
                        return construct(*args, **kwargs)

                    def spawn(*args, **kwargs):
                        child = popen(
                            [sys.executable, "-u", "-c", "import time; time.sleep(60)"],
                            **kwargs,
                        )
                        children.append(child)
                        return child

                    try:
                        with mock.patch.object(uci_engine.subprocess, "Popen",
                                               side_effect=spawn) as spawn_mock, \
                             mock.patch.object(module, name, side_effect=construct_or_refuse):
                            with self.assertRaises(type(error)) as raised:
                                uci_engine.UciEngine("fixture", pathlib.Path("unused"))
                        self.assertIs(raised.exception, error)
                        spawn_mock.assert_not_called()
                    finally:
                        # Reap the original implementation's leaked real child.
                        for child in children:
                            if child.poll() is None:
                                child.kill()
                            child.wait(timeout=5)
                            child.stdin.close()
                            child.stdout.close()

    def engine(self, source: str) -> uci_engine.UciEngine:
        """Run a Python stand-in through the real pipes and reader thread."""
        popen = subprocess.Popen
        with mock.patch.object(
            uci_engine.subprocess, "Popen",
            side_effect=lambda *args, **kwargs: popen(
                [sys.executable, "-u", "-c", source], **kwargs
            ),
        ):
            engine = uci_engine.UciEngine("fixture", pathlib.Path("unused"))
        self.addCleanup(engine.close)
        return engine

    def test_scope_preserves_failure_or_cancellation_when_shutdown_also_fails(self) -> None:
        """A second failure cannot hide the exchange error; real pipes still close."""
        for failure, close_failure in product(
            (RuntimeError("exchange failed"), KeyboardInterrupt(), SystemExit(2)),
            (False, True),
        ):
            with self.subTest(error=type(failure).__name__, close_failure=close_failure):
                engine = self.engine(
                    "import sys\nfor line in sys.stdin:\n"
                    " if line.strip() == 'quit': break\n"
                )
                close = engine.close

                def shutdown():
                    close()
                    if close_failure:
                        raise OSError("shutdown failed")

                with mock.patch.object(engine, "close", side_effect=shutdown) as cleanup:
                    with self.assertRaises(type(failure)) as caught:
                        with engine as owned:
                            self.assertIs(owned, engine)
                            raise failure
                    cleanup.assert_called_once_with()
                self.assertIs(caught.exception, failure)
                self.assertEqual(engine.process.returncode, 0)
                self.assertTrue(engine.process.stdin.closed)
                self.assertTrue(engine.process.stdout.closed)
                self.assertFalse(engine.pump.is_alive())
                self.assertFalse(engine.writer.is_alive())

    def test_scope_propagates_shutdown_failure_after_success(self) -> None:
        """Successful work cannot hide a failed shutdown behind a normal return."""
        engine = self.engine(
            "import sys\nfor line in sys.stdin:\n"
            " if line.strip() == 'quit': break\n"
        )
        close = engine.close
        failure = OSError("shutdown failed")

        def shutdown():
            close()
            raise failure

        with mock.patch.object(engine, "close", side_effect=shutdown):
            with self.assertRaises(OSError) as caught:
                with engine:
                    pass
        self.assertIs(caught.exception, failure)
        self.assertEqual(engine.process.returncode, 0)
        self.assertTrue(engine.process.stdin.closed)
        self.assertTrue(engine.process.stdout.closed)

    def test_command_separators_are_rejected_before_delivery(self) -> None:
        """Refused multi-line input sends no prefix and leaves the session usable."""
        class TransportError(Exception):
            """Preserve the consuming tool's error contract."""

        engine = self.engine(
            "import sys\nfor command in sys.stdin:\n"
            " line = command.removesuffix('\\n')\n"
            " if line == 'quit': break\n"
            " print(repr(line), flush=True)\n"
            " if line == 'isready': print('readyok', flush=True)\n"
        )
        engine.error = TransportError
        for separator in ("\n", "\r", "\r\n"):
            for command in (separator + "isready", "uci" + separator,
                            "setoption name Eval File value model" + separator + "quit"):
                with self.subTest(command=repr(command)):
                    with self.assertRaisesRegex(TransportError, "single-line"):
                        engine.send(command)
                    engine.send("isready")
                    self.assertEqual(engine.collect_until("readyok", 3),
                                     [repr("isready"), "readyok"])
        # Tabs and Unicode in a single command still reach the child verbatim.
        command = "setoption\tname Eval File value réseau modèle.nnue"
        engine.send(command)
        engine.send("isready")
        self.assertEqual(engine.collect_until("readyok", 3),
                         [repr(command), repr("isready"), "readyok"])

    def test_unterminated_bestmove_is_not_a_complete_record(self) -> None:
        engine = self.engine("import sys; sys.stdout.write('bestmove e2e4')")
        with self.assertRaisesRegex(RuntimeError, "unterminated"):
            engine.collect_until("bestmove", 3)

    def test_end_of_output_stays_diagnosed_across_exchanges(self) -> None:
        """A later exchange reports the exit at once instead of waiting it out."""
        for source, expected in (
            ("print('readyok', flush=True)", "engine exited"),
            ("import sys; sys.stdout.write('bestmove e2e4')", "unterminated"),
        ):
            with self.subTest(expected=expected):
                engine = self.engine(source)
                for _ in range(3):
                    with self.assertRaisesRegex(RuntimeError, expected):
                        engine.collect_until("bestmove", 1)

    def test_output_without_a_newline_has_a_size_bound(self) -> None:
        engine = self.engine("import sys; sys.stdout.write('x' * 100000)")
        with self.assertRaisesRegex(RuntimeError, "line.*limit"):
            engine.collect_until("bestmove", 3)

    def test_many_small_lines_have_an_exchange_bound(self) -> None:
        engine = self.engine("print('info depth 1\\n' * 20 + 'bestmove e2e4')")
        engine.max_exchange_lines = 10
        with self.assertRaisesRegex(RuntimeError, "output.*limit"):
            engine.collect_until("bestmove", 3)

    def test_large_transcript_has_a_character_bound(self) -> None:
        engine = self.engine("print('info depth 1\\n' * 20 + 'bestmove e2e4')")
        engine.max_exchange_chars = 32
        with self.assertRaisesRegex(RuntimeError, "output.*limit"):
            engine.collect_until("bestmove", 3)

    def test_invalid_utf8_is_reported_without_losing_the_reader(self) -> None:
        engine = self.engine("import sys; sys.stdout.buffer.write(b'\\xff\\n')")
        with self.assertRaisesRegex(RuntimeError, "output read failed"):
            engine.collect_until("bestmove", 3)

    def test_explicit_argv_and_replacement_decoding_preserve_output(self) -> None:
        """Optional argv stays separate; strict decoding remains the default."""
        source = (
            "import sys\nprint(sys.argv[1], flush=True)\n"
            "sys.stdout.buffer.write(b'info string \\xff\\nreadyok\\n')\n"
            "sys.stdout.buffer.flush()\n"
        )
        engine = uci_engine.UciEngine(
            "fixture", sys.executable, arguments=("-u", "-c", source, "argument with spaces"),
            errors="replace",
        )
        try:
            self.assertEqual(engine.collect_until("readyok", 3),
                             ["argument with spaces", "info string \ufffd", "readyok"])
        finally:
            engine.close()

    def test_ordered_complete_output_survives_across_exchanges(self) -> None:
        engine = self.engine(
            "import sys\nfor command in sys.stdin:\n"
            " if command.strip() == 'quit': break\n"
            " print('info depth 1\\nbestmove e2e4', flush=True)\n"
        )
        for _ in range(3):
            engine.send("go depth 1")
            self.assertEqual(engine.collect_until("bestmove", 3),
                             ["info depth 1", "bestmove e2e4"])

    def test_stalled_input_times_out_and_shutdown_reaps_child(self) -> None:
        """A full stdin pipe must not block either send or subsequent cleanup."""
        engine = self.engine("import time; print('readyok', flush=True); time.sleep(60)")
        engine.collect_until("readyok", 3)
        engine.write_timeout = 0.1
        finished = threading.Event()
        failures = []

        def send():
            try:
                engine.send("x" * (1024 * 1024))
            except Exception as error:
                failures.append(error)
            finally:
                finished.set()

        sender = threading.Thread(target=send, daemon=True)
        sender.start()
        try:
            self.assertTrue(finished.wait(3), "send blocked on a child that never reads")
            self.assertEqual(len(failures), 1)
            self.assertIsInstance(failures[0], engine.error)
            self.assertIn("timeout writing", str(failures[0]))
            with self.assertRaisesRegex(engine.error, "input.*failed"):
                engine.send("isready")
            engine.close()
            self.assertIsNotNone(engine.process.returncode)
            self.assertFalse(engine.writer.is_alive())
            self.assertFalse(engine.pump.is_alive())
            self.assertTrue(engine.process.stdin.closed)
        finally:
            # Unblock and reap the original implementation when proving failure.
            if engine.process.poll() is None:
                engine.process.kill()
            engine.process.wait(timeout=5)
            sender.join(timeout=5)

    def test_interrupted_send_cannot_reuse_pending_input(self) -> None:
        """Cancellation before the writer runs must poison input and allow cleanup."""
        write = uci_engine.UciEngine._write
        for interruption in (KeyboardInterrupt(), SystemExit(2)):
            with self.subTest(interruption=type(interruption).__name__):
                release = threading.Event()

                def paused_writer(engine):
                    # Model a writer that has not been scheduled to consume input.
                    release.wait()
                    write(engine)

                with mock.patch.object(uci_engine.UciEngine, "_write", paused_writer):
                    engine = self.engine(
                        "import sys\nprint('readyok', flush=True)\n"
                        "for command in sys.stdin:\n"
                        " if command.strip() == 'quit': break\n"
                    )
                try:
                    engine.collect_until("readyok", 3)
                    with mock.patch.object(engine._write_done, "wait",
                                           side_effect=interruption):
                        with self.assertRaises(type(interruption)) as raised:
                            engine.send("isready")
                    self.assertIs(raised.exception, interruption)
                    with self.assertRaisesRegex(engine.error, "input.*failed"):
                        engine.send("isready")
                finally:
                    # Drain the pending command even on the original implementation.
                    release.set()
                    engine._write_done.wait(3)
                    engine.close()
                self.assertIsNotNone(engine.process.returncode)
                self.assertFalse(engine.writer.is_alive())
                self.assertFalse(engine.pump.is_alive())
                self.assertTrue(engine.process.stdin.closed)
                self.assertTrue(engine.process.stdout.closed)

    def test_write_errors_use_subclass_exception_and_poison_input(self) -> None:
        """Broken pipes and UTF-8 errors must reach the caller and prevent reuse."""
        class TransportError(Exception):
            """Model a consuming tool's reported transport failure."""

        for source, command in (
            ("import os, time; os.close(0); print('readyok', flush=True); time.sleep(60)",
             "isready"),
            ("import time; print('readyok', flush=True); time.sleep(60)", "\ud800"),
        ):
            with self.subTest(command=repr(command)):
                engine = self.engine(source)
                engine.error = TransportError
                engine.collect_until("readyok", 3)
                with self.assertRaisesRegex(TransportError, "input write failed"):
                    engine.send(command)
                with self.assertRaisesRegex(TransportError, "input.*failed"):
                    engine.send("isready")
                engine.close()
                self.assertIsNotNone(engine.process.returncode)
                self.assertFalse(engine.writer.is_alive())
                self.assertTrue(engine.process.stdin.closed)
                with self.assertRaisesRegex(TransportError, "closed"):
                    engine.send("isready")

    def test_interrupted_close_reaps_child_and_releases_pipes(self) -> None:
        """Cancellation during quit or wait must finish cleanup and propagate."""
        for stage, interruption in product(
            ("send", "wait"), (KeyboardInterrupt(), SystemExit(2)),
        ):
            with self.subTest(stage=stage, interruption=type(interruption).__name__):
                engine = self.engine(
                    "import time; print('readyok', flush=True); time.sleep(60)"
                )
                engine.collect_until("readyok", 3)
                target = engine._write_done if stage == "send" else engine.process
                wait = target.wait
                interrupted = False

                def interrupt_once(*args, **kwargs):
                    nonlocal interrupted
                    if not interrupted:
                        interrupted = True
                        raise interruption
                    return wait(*args, **kwargs)

                try:
                    with mock.patch.object(target, "wait", side_effect=interrupt_once):
                        with self.assertRaises(type(interruption)) as raised:
                            engine.close()
                    self.assertIs(raised.exception, interruption)
                    self.assertIsNotNone(engine.process.returncode, "close leaked its child")
                    self.assertFalse(engine.writer.is_alive())
                    self.assertFalse(engine.pump.is_alive())
                    self.assertTrue(engine.process.stdin.closed)
                    self.assertTrue(engine.process.stdout.closed)
                finally:
                    # Bound the original implementation's leaked real child too.
                    if engine.process.poll() is None:
                        engine.process.kill()
                    engine.process.wait(timeout=5)
                    engine.close()

    def test_close_releases_a_reader_waiting_on_a_full_queue(self) -> None:
        """Drain pending output so a blocked writer can read quit and exit cleanly."""
        blocked = threading.Event()

        class ObservedQueue(queue.Queue):
            """Notify the test when the producer reaches backpressure."""

            def put(self, item, block=True, timeout=None):
                if self.full():
                    blocked.set()
                return super().put(item, block, timeout)

        with mock.patch.object(uci_engine.queue, "Queue", ObservedQueue):
            engine = self.engine(
                # Fill both the read-ahead queue and the OS pipe before quit.
                "import sys\nprint(('info string ' + 'x' * 1024 + '\\n') * 4096, flush=True)\n"
                "for command in sys.stdin:\n"
                " if command.strip() == 'quit': break\n"
            )
        self.assertGreater(engine.lines.maxsize, 0)
        self.assertTrue(blocked.wait(3), "producer never reached the full queue")
        engine.close()
        self.assertFalse(engine.pump.is_alive())
        self.assertEqual(engine.process.returncode, 0, "shutdown killed a cooperative child")


if __name__ == "__main__":
    unittest.main()
