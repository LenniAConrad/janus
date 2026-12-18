#!/usr/bin/env python3
"""UCI pipe transport for the gate, benchmark tools and diagnostics.

``engine_nps_compare.py``, ``simd_search_parity.py`` and (outside the public
tree) ``sf19_reference_eval.py`` each drive an engine through one subprocess and
need every exchange bounded: a hung or noisy engine must fail the run rather
than stall it or exhaust memory. A reader thread forwards size-limited complete
records into a bounded queue. Consumers spend one monotonic time and output
budget per protocol step; ``iter_until`` also lets callers stream the records.
A separate writer gives every flushed command a five-second deadline even
when the child stops reading; failed input cannot be reused.

Tools subclass ``UciEngine`` to select their exception and completion policy.
The synchronous adapter retains the diagnostic tools' inherited stderr and
quit policies. Evaluator setup, refusal detection and comparison filtering
are independent of how a caller reads the replies.
"""

from __future__ import annotations

import os
import pathlib
import queue
import re
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from types import TracebackType
from typing import TextIO

# A search's progress report (JAN-UCI-011), in exactly the shape the engine's
# ``write_progress_info`` prints. It appears only after a wall-clock second
# without other output, so whether it appears, and the move and node count it
# samples, depend on the machine. It carries no score, PV or best move.
PROGRESS_LINE = re.compile(
    r"info depth \d+ currmove \S+ currmovenumber \d+ nodes \d+ nps \d+"
    r" hashfull \d+ tbhits \d+ time \d+"
)


def is_progress_line(line: str) -> bool:
    """Return whether ``line`` is a progress report, which comparisons drop.

    Only the exact progress shape matches: a line with any further field, such
    as a score or a PV, is a search report and stays in the comparison.
    """
    return PROGRESS_LINE.fullmatch(line.rstrip()) is not None


def validate_timeout(timeout: float) -> None:
    """Reject budgets outside the platform's positive, finite wait range.

    Raise ValueError before starting an exchange or consuming queued output.
    NaN can defeat Queue.get's deadline; larger waits can overflow its lock.
    """
    if not 0 < timeout <= threading.TIMEOUT_MAX:
        raise ValueError(
            f"timeout must be positive finite seconds <= {threading.TIMEOUT_MAX}"
        )


class _OutputError(Exception):
    """The engine's stdout could not provide another complete record."""


def _output_lines(stdout: TextIO, max_line_chars: int) -> Iterator[str]:
    """Read bounded complete records, retaining the line terminators."""
    try:
        while line := stdout.readline(max_line_chars + 1):
            if len(line) > max_line_chars:
                raise _OutputError("output line exceeds character limit")
            if not line.endswith("\n"):
                raise _OutputError("unterminated output line")
            yield line
    except (OSError, UnicodeError) as error:
        raise _OutputError(f"output read failed: {error}") from error


def _publish_output(
    lines: queue.Queue[str | None], stopping: threading.Event, line: str | None,
) -> None:
    """Apply backpressure until a reader consumes output or close cancels it."""
    while not stopping.is_set():
        try:
            lines.put(line, timeout=0.05)
            return
        except queue.Full:
            continue


class UciEngine:
    """Line-oriented UCI process driver with bounded reads and writes.

    Subclasses set ``error`` to the exception type their tool reports; the
    base class uses it for transport failures. Callers serialize exchanges;
    a failed write poisons input because a command may be partially delivered.
    """

    error: type[BaseException] = RuntimeError
    # Character bounds apply after UTF-8 decoding; queue backpressure bounds
    # read-ahead independently of each consumer's exchange budget.
    max_line_chars = 64 * 1024
    max_queue_lines = 64
    max_exchange_chars = 8 * 1024 * 1024
    max_exchange_lines = 65536
    write_timeout = 5.0
    quit_timeout = 5.0
    kill_timeout = 5.0
    terminate_on_quit_failure = False
    # The pump publishes its end-of-output sentinel once; remembering that a
    # consumer took it lets every later exchange report the exit at once.
    _output_ended = False

    def __init__(
        self, name: str, executable: pathlib.Path | str, *,
        arguments: Sequence[str] = (), errors: str = "strict",
        stderr: int | None = subprocess.STDOUT,
        observe_output: Callable[[str], None] | None = None,
    ) -> None:
        """Start the engine and its pipe threads, retaining ownership of them.

        Prepare queues and unstarted threads before spawning the child. Thread
        startup failure or cancellation kills and reaps it, stops any started
        thread and closes unowned pipes before propagating the error. A child
        that outlives the bounded reap cannot replace that error.
        Arguments remain separate argv entries; decoding is strict unless a
        caller explicitly requests replacement of malformed UTF-8 output.
        An optional observer runs on the reader thread for each complete line,
        including during shutdown. It must return promptly and must not raise.
        """
        self.name = name
        self.lines: queue.Queue[str | None] = queue.Queue(self.max_queue_lines)
        self._stopping = threading.Event()
        self._observe_output = observe_output
        self._read_error: str | None = None
        self._commands: queue.Queue[str] = queue.Queue(1)
        self._write_stopping = threading.Event()
        self._write_done = threading.Event()
        self._write_error: str | None = None
        self._write_failed = False
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.process = _spawn(
            executable, arguments, stderr=stderr, encoding="utf-8", errors=errors,
        )
        try:
            self.pump.start()
            self.writer.start()
        except BaseException:
            self._stopping.set()
            self._write_stopping.set()
            self.process.kill()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass  # the startup error outranks a child that outlives its kill
            for thread, pipe in ((self.writer, self.process.stdin),
                                 (self.pump, self.process.stdout)):
                if thread.ident is not None:
                    thread.join(timeout=5)
                if not thread.is_alive() and pipe is not None:
                    pipe.close()
            raise

    def _publish(self, line: str | None) -> None:
        """Apply backpressure until a reader consumes output or close cancels it."""
        _publish_output(self.lines, self._stopping, line)

    def __enter__(self) -> UciEngine:
        """Keep the constructed transport owned until its caller's scope exits."""
        return self

    def __exit__(
        self, error_type: type[BaseException] | None,
        error: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        """Close on every exit, preserving an existing failure or cancellation.

        Ordinary shutdown errors propagate after a successful exchange, but
        cannot replace an exception already in flight. Close retains its
        bounded child-reaping and pipe-thread cleanup on either path.
        """
        try:
            self.close()
        except Exception:
            if error_type is None:
                raise

    def _pump(self) -> None:
        """Queue bounded complete records; after close, drain without publishing.

        A child blocked writing stdout must finish that write before it can
        read quit. Draining lets it reach shutdown even after backpressure;
        close's bounded wait still kills a child that will not exit.
        """
        assert self.process.stdout is not None
        try:
            for line in _output_lines(self.process.stdout, self.max_line_chars):
                record = line.rstrip("\r\n")
                if self._observe_output is not None:
                    self._observe_output(record)
                self._publish(record)
        except _OutputError as error:
            self._read_error = str(error)
        except (OSError, UnicodeError) as error:
            self._read_error = f"output read failed: {error}"
        finally:
            self._publish(None)

    def _write(self) -> None:
        """Own stdin so a blocked OS write never holds up the calling thread.

        Portable pipe writes can block even during close. Only this thread
        touches stdin after startup, including closing it on cancellation.
        """
        assert self.process.stdin is not None
        try:
            while not self._write_stopping.is_set():
                try:
                    command = self._commands.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    _write_command(self.process, command)
                except (OSError, UnicodeError) as error:
                    self._write_error = str(error)
                finally:
                    self._write_done.set()
                if self._write_error is not None:
                    return
        finally:
            try:
                self.process.stdin.close()
            except OSError:
                pass  # closing buffered text can report the same broken pipe

    def send(self, command: str) -> None:
        """Write and flush one command within ``write_timeout`` seconds.

        Reject embedded CR/LF before queuing or poisoning input: an option
        value must never become another command. The caller supplies no line
        terminator; rejected framing leaves the transport usable.
        Validate the timeout before queuing too: refused budgets send nothing
        and leave the transport usable, as invalid read budgets do.
        Write failure or interruption requires closing the driver: delivery may be
        partial or still pending. Input stays poisoned until flush is confirmed.
        """
        if self._write_failed or self._write_stopping.is_set():
            raise self.error(f"{self.name}: input transport failed or closed")
        if "\r" in command or "\n" in command:
            raise self.error(f"{self.name}: UCI command must be single-line")
        timeout = self.write_timeout
        try:
            validate_timeout(timeout)
        except ValueError as error:
            raise self.error(f"{self.name}: {error}") from error
        self._write_failed = True
        self._write_done.clear()
        self._commands.put_nowait(command)
        if not self._write_done.wait(timeout):
            raise self.error(f"{self.name}: timeout writing UCI command")
        if self._write_error is not None:
            raise self.error(f"{self.name}: input write failed: {self._write_error}")
        self._write_failed = False

    def collect_until(self, sentinel: str, timeout: float) -> list[str]:
        """Collect through a prefix within one total time and output budget."""
        return list(self.iter_until(lambda line: line.startswith(sentinel),
                                    timeout, repr(sentinel)))

    def iter_until(
        self, predicate: Callable[[str], bool], timeout: float, description: str,
        *, allow_incomplete: bool = False,
    ) -> Iterator[str]:
        """Yield through a matching record; reject timeout, EOF or excess output.

        The matching record is included. The caller must consume the iterator
        before sending another exchange, or close the process on failure. Only
        six trailing records are retained for diagnostics; subclass ``error``
        reports invalid timeouts and transport failures. Exceptions from
        ``predicate`` propagate. Timeout must fit the platform's wait range.
        End of output stays reported: once one exchange has seen it, later
        exchanges fail at once with the same diagnosis rather than a timeout.
        When polling with ``allow_incomplete``, ordinary EOF or timeout ends the
        iterator. Framing, decoding and output-budget failures remain errors.
        """
        try:
            validate_timeout(timeout)
        except ValueError as error:
            raise self.error(f"{self.name}: {error}") from error
        deadline = time.monotonic() + timeout
        tail: deque[str] = deque(maxlen=6)
        characters = 0
        records = 0
        while True:
            if self._output_ended:
                line = None
            else:
                remaining = deadline - time.monotonic()
                try:
                    if remaining <= 0:
                        raise queue.Empty
                    line = self.lines.get(timeout=remaining)
                except queue.Empty as error:
                    if allow_incomplete:
                        return
                    raise self.error(
                        f"{self.name}: timeout waiting for {description}; "
                        f"tail={list(tail)}"
                    ) from error
            if line is None:
                self._output_ended = True
                if self._read_error:
                    raise self.error(f"{self.name}: {self._read_error}")
                if allow_incomplete:
                    return
                raise self.error(
                    f"{self.name}: engine exited with {self.process.poll()} "
                    f"before {description}; tail={list(tail)}"
                )
            characters += len(line)
            records += 1
            if characters > self.max_exchange_chars or records > self.max_exchange_lines:
                raise self.error(f"{self.name}: output exceeds exchange limit before {description}")
            tail.append(line)
            matched = predicate(line)
            yield line
            if matched:
                return

    def close(self) -> None:
        """Request clean shutdown, bound a failed run, and release both pipes.

        Release queue backpressure and drain pending stdout so a cooperative child
        can read quit after finishing its writes. An interruption during quit or
        its wait still reaps the child and releases transport before propagating.
        Stdout closes only after the pump ends, avoiding read/close races. Stdin belongs
        to the writer. A pipe held open by a descendant after the bounded joins
        stays with its daemon thread; shutdown never waits on its stream lock.
        """
        self.discard_output()
        try:
            if self.process.poll() is None:
                try:
                    self.send("quit")
                    self.process.wait(timeout=self.quit_timeout)
                except (self.error, OSError, subprocess.TimeoutExpired):
                    if self.terminate_on_quit_failure and self.process.poll() is None:
                        try:
                            self.process.terminate()
                            self.process.wait(timeout=self.quit_timeout)
                        except (OSError, subprocess.TimeoutExpired):
                            pass  # the finalizer reaps a child that did not shut down
        finally:
            try:
                if self.process.poll() is None:
                    self.process.kill()
                    self.process.wait(timeout=self.kill_timeout)
            finally:
                self._write_stopping.set()
                self.writer.join(timeout=5)
                self.pump.join(timeout=5)
                if not self.pump.is_alive() and self.process.stdout is not None:
                    self.process.stdout.close()

    def discard_output(self) -> None:
        """Drain remaining output without queuing it once no exchanges remain."""
        self._stopping.set()


def _spawn(
    executable: pathlib.Path | str, arguments: Sequence[str] = (), *,
    stderr: int | None = None, encoding: str | None = None, errors: str | None = None,
) -> subprocess.Popen[str]:
    """Open the command and reply pipes with the caller's stderr and decoding policy."""
    return subprocess.Popen(
        [str(executable), *arguments], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=stderr, text=True, encoding=encoding, errors=errors, bufsize=1,
    )


def _write_command(process: subprocess.Popen[str], command: str) -> None:
    """Frame and flush one UCI command; the caller controls its write deadline."""
    assert process.stdin is not None
    process.stdin.write(command + "\n")
    process.stdin.flush()


def evaluator_options(evaluator: str, model: str | None) -> list[str]:
    """Name the `setoption` payloads that select `evaluator` for a probe.

    `Classical` is the shipped default and needs no file. Every other evaluator
    loads a network, so a probe that selects one without a regular `model` file has
    nothing to measure and stops instead of testing whatever the engine falls
    back to (`JAN-TEST-08`).

    # Arguments

    * `evaluator` - the `Eval` combo value to select
    * `model` - network file path without CR/LF or whitespace UCI trims, or `None`

    # Returns

    The option payloads without the `setoption name ` prefix, the network file
    first because the engine reads it when `Eval` is set.

    # Errors

    Raises `SystemExit` when a network evaluator has no regular `model` file,
    its path could split the payload into commands, or leading ASCII/trailing
    whitespace could select another file. Internal whitespace stays intact.
    """
    if evaluator == "Classical":
        return ["Eval value Classical"]
    if model is not None and ("\r" in model or "\n" in model):
        raise SystemExit("network path must not contain CR or LF")
    if model is not None and model.lstrip(" \t\v\f").rstrip() != model:
        raise SystemExit("network path must not contain outer whitespace UCI can trim")
    if model is None or not pathlib.Path(model).is_file():
        raise SystemExit(f"no network at {model}")
    return [f"Eval File value {model}", f"Eval value {evaluator}"]


#: Lower-cased prefixes of the `info string` messages by which the engine says a
#: setup command or a search did not do what it was asked: an out-of-range or
#: unparsable option value (`invalid Threads value: 2048 (expected 1..=1024);
#: keeping previous value 1`), an option it does not have, a network that did
#: not load, a `Hash` cut down to fit memory, and a search that could not run.
#: A refused `setoption` leaves the engine on its previous setting and still
#: answers `readyok`, so a harness that does not read these lines labels a run
#: with a configuration it never had (`JAN-REVIEW-45`).
REFUSAL_PREFIXES = (
    "invalid ",
    "unknown option",
    "failed to ",
    "hash ",
    "neural evaluation requires",
    "loaded eval file is",
    "search failed",
    "search worker could not start",
    "search worker panicked",
    # A refused algorithm request or unavailable MCTS build must fail probes;
    # successful automatic selection ("requires MCTS; Search set ...") may pass.
    "bt4 evaluation supports mcts only",
    "cnn evaluation supports mcts only",
    "bt4 evaluation requires mcts, which was not compiled",
)


def refusal(line: str, tolerated: tuple[str, ...] = ()) -> str | None:
    """Name the refusal an engine output line reports, if it reports one.

    # Arguments

    * `line` - one line of engine output, with or without its newline
    * `tolerated` - lower-cased message prefixes that are expected here and are
      not refusals, such as `invalid position` for a script that probes bad
      positions on purpose

    # Returns

    The `info string` message when it begins with one of `REFUSAL_PREFIXES` or
    says the engine is refusing to search; `None` for every other line,
    structured `info` lines and `info string` notes that only report state.
    MCTS-only algorithm refusals also fail probes, while successful automatic
    selection of MCTS remains a state report.
    """
    stripped = line.strip()
    if not stripped.startswith("info string "):
        return None
    message = stripped[len("info string "):]
    lowered = message.lower()
    if lowered.startswith(tolerated):
        return None
    if "refusing to search" in lowered or lowered.startswith(REFUSAL_PREFIXES):
        return message
    return None


class BlockingUci:
    """One engine process driven through synchronous, deadline-bound reads.

    Subclasses set `exit_prefix` and `kill_on_quit_timeout` and override
    `accept`; they build the handshake on top of `send` and `expect`.
    From the first read after a command, all lines in its response share a
    `read_timeout` budget. `JANUS_UCI_READ_TIMEOUT` overrides the default in
    seconds at construction. Callers serialize commands and response reads.
    """

    # Prepended to engine output failure messages.
    exit_prefix: str = ""
    # What `quit` does when the engine has not exited within `quit_timeout`:
    # kill and reap it, or let `subprocess.TimeoutExpired` propagate.
    kill_on_quit_timeout: bool = False
    read_timeout: float = 300
    quit_timeout: float = 30
    # Set once `quit` has reaped the child and closed both pipes.
    _quit_done: bool = False
    _read_deadline: float | None = None
    _read_thread: threading.Thread | None = None
    _read_error: str | None = None
    _output_ended: bool = False

    def __init__(self, binary: str) -> None:
        """Start the engine with pipes on stdin and stdout and stderr inherited.

        # Arguments

        * `binary` - path to the engine executable

        Raises `SystemExit` before spawning for an invalid timeout override.
        """
        timeout = os.environ.get("JANUS_UCI_READ_TIMEOUT")
        if timeout is not None:
            try:
                self.read_timeout = float(timeout)
                validate_timeout(self.read_timeout)
            except ValueError as error:
                raise SystemExit(
                    f"{self.exit_prefix}invalid JANUS_UCI_READ_TIMEOUT: {error}"
                ) from error
        self.process = _spawn(binary)

    def accept(self, line: str) -> None:
        """Vet one line the engine printed; the default accepts every line.

        # Errors

        Overrides raise `SystemExit` for a line that is an explicit refusal.
        """

    def __enter__(self) -> BlockingUci:
        """Keep the constructed session owned until the diagnostic scope exits."""
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Reap on failure or cancellation; normal exit retains the quit policy.

        A failed diagnostic cannot return its child to a caller for recovery.
        On success, a quit timeout still propagates with the child owned by the
        caller, just as for an explicit `quit` call. An ordinary shutdown error
        must not replace a diagnostic failure or cancellation already in flight.
        """
        try:
            self.quit(force=error_type is not None)
        except Exception:
            if error_type is None:
                raise

    def send(self, line: str) -> None:
        """Write one command; reject CR/LF before touching the pipe.

        The caller supplies no terminator. Invalid framing raises ValueError
        without sending a partial command, leaving the session usable.
        """
        if "\r" in line or "\n" in line:
            raise ValueError("UCI command must be single-line")
        _write_command(self.process, line)
        self._read_deadline = None

    def _start_reader(self) -> None:
        """Start the sole stdout reader, with bounded read-ahead."""
        self._read_lines: queue.Queue[str | None] = queue.Queue(UciEngine.max_queue_lines)
        self._read_stopping = threading.Event()
        self._read_thread = threading.Thread(target=self._read_output, daemon=True)
        self._read_thread.start()

    def _read_output(self) -> None:
        """Forward complete lines and own stdout if it outlives shutdown."""
        stdout = self.process.stdout
        assert stdout is not None
        try:
            for line in _output_lines(stdout, UciEngine.max_line_chars):
                _publish_output(self._read_lines, self._read_stopping, line)
        except _OutputError as error:
            self._read_error = str(error)
        finally:
            _publish_output(self._read_lines, self._read_stopping, None)
            if self._read_stopping.is_set():
                with suppress(OSError):
                    stdout.close()

    def read_line(self, when: str) -> str:
        """Read one line within the response budget and pass it to `accept`.

        # Arguments

        * `when` - the point the failure message names, such as
          `"before answering"` or `"during a search"`

        # Returns

        The line, newline included.

        # Errors

        Raises `SystemExit` if output ends or the response deadline expires.
        """
        if self._read_deadline is None:
            try:
                validate_timeout(self.read_timeout)
            except ValueError as error:
                raise SystemExit(f"{self.exit_prefix}{error}") from error
            self._read_deadline = time.monotonic() + self.read_timeout
        if self._read_thread is None:
            self._start_reader()
        line = None
        if not self._output_ended:
            remaining = self._read_deadline - time.monotonic()
            try:
                if remaining <= 0:
                    raise queue.Empty
                line = self._read_lines.get(timeout=remaining)
            except queue.Empty as error:
                raise SystemExit(
                    f"{self.exit_prefix}timeout waiting for engine output {when}"
                ) from error
        if line is None:
            self._output_ended = True
            detail = self._read_error or "engine exited"
            raise SystemExit(f"{self.exit_prefix}{detail} {when}")
        self.accept(line)
        return line

    def expect(self, prefix: str) -> str:
        """Read until a line starts with `prefix` and return it without its newline.

        # Errors

        Raises `SystemExit` if output ends or the response deadline expires,
        and whatever `accept` raises on any line read on the way.
        """
        while True:
            line = self.read_line("before answering")
            if line.startswith(prefix):
                return line.rstrip("\n")

    def abort(self) -> None:
        """Kill and reap a failed probe before releasing its streams."""
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=5)
        self._close_pipes()

    def _close_pipes(self) -> None:
        """Release a reaped child's pipes without waiting on the reader's lock."""
        if self._read_thread is not None:
            self._read_stopping.set()
            if self._read_thread.ident is not None:
                self._read_thread.join(timeout=1)
        stdout = self.process.stdout
        if self._read_thread is not None and self._read_thread.is_alive():
            stdout = None  # a descendant can still hold the write end open
        for pipe in (self.process.stdin, stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass  # close reports unwritten bytes after releasing the descriptor
        self._quit_done = True

    def quit(self, *, force: bool = False) -> None:
        """Ask the engine to exit, wait up to `quit_timeout` seconds for it,
        and close both pipes once it has.

        An engine that already closed stdin still needs the same bounded wait
        and pipe cleanup. A broken pipe while sending or flushing buffered text
        at close does not bypass that shutdown policy.
        Once shutdown begins, discard unread output so a child blocked writing
        stdout can finish its write and read quit. A timed-out quit can be retried.
        With forced shutdown enabled, interruption during send or wait also
        runs kill/reap/pipe cleanup before propagating. Once a quit has reaped
        the child and closed both pipes, later calls, such as the context exit
        after an explicit `quit`, return at once.

        # Arguments

        * `force` - require cleanup after failed construction, when no caller
          can receive the process; the session's normal quit policy is unchanged

        # Errors

        Raises `subprocess.TimeoutExpired` when the engine is still running
        after the wait, unless `force` or `kill_on_quit_timeout` is set. Forced
        cleanup kills the child and waits up to five more seconds to reap it
        before closing the pipes; failure to reap also raises
        `subprocess.TimeoutExpired`.
        """
        if self._quit_done:
            return
        if self._read_thread is not None:
            self._read_stopping.set()
        force = force or self.kill_on_quit_timeout
        try:
            try:
                self.send("quit")
            except BrokenPipeError:
                pass  # stdin may close before the child exits; wait below still applies
            try:
                self.process.wait(timeout=self.quit_timeout)
            except subprocess.TimeoutExpired:
                if not force:
                    raise
        finally:
            if force and self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=5)
            if self.process.returncode is not None:
                self._close_pipes()
