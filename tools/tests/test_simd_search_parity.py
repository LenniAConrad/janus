#!/usr/bin/env python3
"""Protect requested model identity in the CPU backend parity gate."""

from __future__ import annotations

import contextlib
import hashlib
import io
import pathlib
import unittest
from unittest import mock

import simd_search_parity as parity


def ready(model: str = "UpstreamNNUE") -> list[str]:
    fingerprint = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    return [f"info string Eval File sha256 {fingerprint}",
            f"info string eval 13 raw 13 evaluator {model}", "readyok"]


class SearchVerdictTest(unittest.TestCase):
    """Matching refusals must not establish cross-backend search parity."""

    def run_comparison(self, scalar: list[str], vector: list[str], *, evaluator="UpstreamNNUE", probe=None) -> int:
        """Run the real comparator against model-free scripted transports."""
        def engine(executable):
            driver = mock.MagicMock()
            driver.__enter__.return_value = driver
            driver.__exit__.side_effect = lambda *args: parity.uci_engine.UciEngine.__exit__(driver, *args)
            driver.name = str(executable)
            portable = executable.name == "scalar"
            backend = "scalar" if portable else "avx2"
            driver.collect_until.side_effect = lambda sentinel, _: {
                "uciok": [f"info string NNUE backend: {backend}", "uciok"],
                "readyok": probe if probe is not None else ready(evaluator),
                "bestmove": scalar if portable else vector,
            }[sentinel]
            return driver

        argv = ["simd_search_parity.py", "scalar", "vector", "--eval", evaluator, "--model", __file__]
        with mock.patch.object(parity.sys, "argv", argv), \
                mock.patch.object(parity, "locate_model", return_value=pathlib.Path(__file__)), \
                mock.patch.object(parity, "UciEngine", side_effect=engine), \
                contextlib.redirect_stdout(io.StringIO()):
            return parity.main()

    def run_with_stray_after_bestmove(self, vector_stray: str) -> int:
        """Compare transports whose vector side may emit a late line after `bestmove`."""
        search = ["info depth 1 nodes 100 score cp 17 pv e2e4", "bestmove e2e4"]

        def engine(executable):
            driver = mock.MagicMock()
            driver.__enter__.return_value = driver
            driver.__exit__.side_effect = lambda *args: parity.uci_engine.UciEngine.__exit__(driver, *args)
            driver.name = str(executable)
            portable = executable.name == "scalar"
            backend = "scalar" if portable else "avx2"
            state = {"searched": False, "loaded": False}

            def collect(sentinel, _):
                if sentinel == "uciok":
                    return [f"info string NNUE backend: {backend}", "uciok"]
                if sentinel == "bestmove":
                    state["searched"] = True
                    return search
                if not state["loaded"]:
                    state["loaded"] = True
                    return ready()
                lines = ["readyok"]
                if state["searched"] and not portable and vector_stray:
                    lines.insert(0, vector_stray)
                state["searched"] = False
                return lines

            driver.collect_until.side_effect = collect
            return driver

        with mock.patch.object(parity.sys, "argv", ["simd_search_parity.py", "scalar", "vector"]), \
                mock.patch.object(parity, "locate_model", return_value=pathlib.Path(__file__)), \
                mock.patch.object(parity, "UciEngine", side_effect=engine), \
                contextlib.redirect_stdout(io.StringIO()):
            return parity.main()

    def test_small_requires_matching_digest_and_evaluator(self) -> None:
        search = ["info depth 1 nodes 100 score cp 17 pv e2e4", "bestmove e2e4"]
        self.assertEqual(self.run_comparison(search, search, evaluator="SMALLNNUE"), 0)
        valid = ready("SMALLNNUE")
        for probe in (ready(), valid[1:], valid[:1], ["info string Eval File sha256 wrong", *valid],
                      [valid[0], valid[1], valid[1]], ["info string invalid option", *valid]):
            with self.subTest(probe=probe):
                self.assertEqual(self.run_comparison(search, search, evaluator="SMALLNNUE", probe=probe), 1)

    def test_an_explicit_small_model_and_finite_search_are_required(self) -> None:
        for arguments in (["--nodes", "0"], ["--nodes", "-1"], ["--nodes", str(2**64)], ["--eval", "SMALLNNUE"]):
            argv = ["simd_search_parity.py", "scalar", "vector", *arguments]
            with self.subTest(arguments=arguments), mock.patch.object(parity.sys, "argv", argv), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parity.main()
            self.assertEqual(error.exception.code, 2)

    def test_a_stray_line_after_bestmove_on_one_backend_fails_parity(self) -> None:
        self.assertEqual(self.run_with_stray_after_bestmove(""), 0)
        self.assertEqual(self.run_with_stray_after_bestmove("bestmove e2e4"), 1)
        self.assertEqual(
            self.run_with_stray_after_bestmove("info depth 2 nodes 9 score cp 3 pv d2d4"), 1
        )

    def test_matching_search_failures_do_not_pass_parity(self) -> None:
        refused = ["info string search failed: workspace allocation failed", "bestmove 0000"]
        self.assertEqual(self.run_comparison(refused, refused), 1)

    def test_diagnostic_nodes_do_not_prove_a_search_ran(self) -> None:
        empty = ["info string debug nodes 100", "bestmove e2e4"]
        self.assertEqual(self.run_comparison(empty, empty), 1)

    def test_partial_failure_cannot_pass_with_nodes_and_a_fallback_move(self) -> None:
        partial = [
            "info depth 1 nodes 100 score cp 17 pv e2e4",
            "info string search failed: workspace allocation failed",
            "bestmove e2e4",
        ]
        self.assertEqual(self.run_comparison(partial, partial), 1)

    def test_only_timing_is_normalized_for_successful_searches(self) -> None:
        scalar = ["info depth 1 nodes 100 score cp 17 time 4 nps 25000 pv e2e4", "bestmove e2e4"]
        vector = ["info depth 1 nodes 100 score cp 17 time 2 nps 50000 pv e2e4", "bestmove e2e4"]
        self.assertEqual(self.run_comparison(scalar, vector), 0)
        changed = [vector[0].replace("score cp 17", "score cp 18"), vector[1]]
        self.assertEqual(self.run_comparison(scalar, changed), 1)

    INFO = "info depth 4 seldepth 6 multipv 1 score cp 17 nodes 100 nps 25000 hashfull 2 tbhits 0 time 4 pv e2e4 e7e5"
    BEST = "bestmove e2e4 ponder e7e5"

    def test_extra_timing_only_final_info_has_equal_parity(self) -> None:
        final = self.INFO.replace("time 4", "time 5").replace("nps 25000", "nps 20000")
        self.assertEqual(self.run_comparison([self.INFO, self.BEST],
                                            [self.INFO, final, self.BEST]), 0)

    PROGRESS = ("info depth 4 currmove e2e4 currmovenumber 1 nodes 61 nps 60 hashfull 1"
                " tbhits 0 time 1016")

    def test_a_progress_line_only_one_backend_printed_has_equal_parity(self) -> None:
        """A loaded build crossing the one-second progress clock is not a divergence."""
        self.assertEqual(self.run_comparison([self.PROGRESS, self.INFO, self.BEST],
                                            [self.INFO, self.BEST]), 0)
        final = self.INFO.replace("time 4", "time 1500")
        self.assertEqual(self.run_comparison([self.INFO, self.PROGRESS, final, self.BEST],
                                            [self.INFO, self.BEST]), 0)

    def test_a_progress_shaped_line_with_a_search_field_is_compared(self) -> None:
        for extra in [" score cp 17", " pv e2e4", " seldepth 6", " multipv 1"]:
            with self.subTest(extra=extra):
                line = self.PROGRESS + extra
                self.assertEqual(parity.normalize_search_transcript([line]), [
                    parity.TIMING_FIELDS.sub("", line).rstrip()])
                self.assertEqual(self.run_comparison([line, self.INFO, self.BEST],
                                                    [self.INFO, self.BEST]), 1)

    def test_any_changed_search_field_remains_unequal(self) -> None:
        for before, after in [("nodes 100", "nodes 101"), ("score cp 17", "score cp 18"),
                              ("pv e2e4 e7e5", "pv d2d4 d7d5"), ("depth 4", "depth 5"),
                              ("hashfull 2", "hashfull 3"), ("tbhits 0", "tbhits 1"),
                              ("seldepth 6", "seldepth 7"), ("multipv 1", "multipv 2")]:
            with self.subTest(field=before):
                changed = self.INFO.replace(before, after)
                self.assertEqual(self.run_comparison([self.INFO, self.BEST],
                                                    [self.INFO, changed, self.BEST]), 1)

    def test_duplicate_bestmoves_and_diagnostics_are_not_hidden(self) -> None:
        self.assertEqual(self.run_comparison([self.INFO, self.BEST],
                                            [self.INFO, self.BEST, self.BEST]), 1)
        for line in [self.BEST, "info string search failed: broken", "readyok", ""]:
            with self.subTest(line=line):
                self.assertEqual(parity.normalize_search_transcript([line, line]), [line, line])

    def test_nonadjacent_search_lines_are_not_collapsed(self) -> None:
        other = self.INFO.replace("score cp 17", "score cp 19")
        for separator in [other, "info string note", self.BEST, "# next_position"]:
            with self.subTest(separator=separator):
                rows = [self.INFO, separator, self.INFO]
                self.assertEqual(len(parity.normalize_search_transcript(rows)), 3)

    def test_normalization_state_does_not_cross_position_calls(self) -> None:
        one = parity.normalize_search_transcript([self.INFO])
        two = parity.normalize_search_transcript([self.INFO])
        self.assertEqual(len(one + two), 2)


class ModelSelectionTest(unittest.TestCase):
    """Prevent a missing requested model from silently selecting local weights."""

    def test_cli_invalid_timeout_fails_before_model_discovery(self) -> None:
        """Bad budgets cannot launch binaries or turn into a model-free skip."""
        for timeout in ("nan", "inf", "-inf", "1e100", "0", "-1"):
            with self.subTest(timeout=timeout):
                output = io.StringIO()
                with mock.patch.object(parity.sys, "argv", [
                    "simd_search_parity.py", "scalar", "vector", f"--timeout={timeout}"
                ]), mock.patch.object(parity, "locate_model") as locate, \
                        contextlib.redirect_stderr(output):
                    with self.assertRaises(SystemExit) as raised:
                        parity.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("timeout must be", output.getvalue())
                locate.assert_not_called()

    def test_missing_explicit_model_does_not_use_existing_fallback(self) -> None:
        """An explicit path remains binding even when environment weights exist."""
        with mock.patch.dict(parity.os.environ, {"JANUS_NNUE_MODEL": "/fallback.nnue"}), \
                mock.patch.object(pathlib.Path, "is_file", autospec=True,
                                  side_effect=lambda path: str(path) != "/missing.nnue"):
            with self.assertRaises(parity.ParityError):
                parity.locate_model(pathlib.Path("/missing.nnue"))

    def test_missing_environment_model_does_not_use_repository_fallback(self) -> None:
        """An environment request cannot be replaced by repository discovery."""
        with mock.patch.dict(parity.os.environ, {"JANUS_NNUE_MODEL": "/missing.nnue"}), \
                mock.patch.object(pathlib.Path, "is_file", autospec=True,
                                  side_effect=lambda path: str(path) != "/missing.nnue"):
            with self.assertRaises(parity.ParityError):
                parity.locate_model(None)

    def test_valid_cli_model_overrides_missing_environment_model(self) -> None:
        """CLI selection has priority over an unrelated environment setting."""
        expected = pathlib.Path("/selected.nnue")
        with mock.patch.dict(parity.os.environ, {"JANUS_NNUE_MODEL": "/missing.nnue"}), \
                mock.patch.object(pathlib.Path, "is_file", autospec=True,
                                  side_effect=lambda path: path == expected):
            self.assertEqual(parity.locate_model(expected), expected)

    def test_valid_environment_model_is_selected(self) -> None:
        """A requested existing environment path is returned without substitution."""
        expected = pathlib.Path("/environment.nnue")
        with mock.patch.dict(parity.os.environ, {"JANUS_NNUE_MODEL": str(expected)}), \
                mock.patch.object(pathlib.Path, "is_file", return_value=True):
            self.assertEqual(parity.locate_model(None), expected)

    def test_absent_automatic_model_remains_optional(self) -> None:
        """A model-free portable checkout can still use the documented skip."""
        with mock.patch.dict(parity.os.environ, {}, clear=True), \
                mock.patch.object(pathlib.Path, "is_file", return_value=False):
            self.assertIsNone(parity.locate_model(None))

    def test_cli_missing_model_fails_before_search(self) -> None:
        """The command reports failure without launching either supplied binary."""
        output = io.StringIO()
        with mock.patch.object(parity.sys, "argv", ["simd_search_parity.py", "scalar", "vector", "--model", "/missing.nnue"]), \
                mock.patch.object(pathlib.Path, "is_file", return_value=False), \
                mock.patch.object(parity, "search_signature") as search, \
                contextlib.redirect_stdout(output):
            self.assertEqual(parity.main(), 1)
        search.assert_not_called()
        self.assertIn("FAIL", output.getvalue())


class ReportedBackendTest(unittest.TestCase):
    """The gate must not be able to compare a backend against itself.

    This comparison is the evidence behind the maintainer-approved `unsafe`
    exception in the SIMD leaves. Two builds of the same backend agree
    trivially, so such a run would print OK while exercising nothing — and a
    build whose `RUSTFLAGS` silently failed to apply lands exactly there.
    """

    HANDSHAKE = [
        "id name Janus 0.1.0",
        "id author LenniAConrad",
        "info string NNUE backend: avx512-vnni",
        "option name Eval type combo default Classical",
        "uciok",
    ]

    def test_backend_is_read_from_the_handshake(self) -> None:
        """The line the engine prints after its identity lines is the source."""
        self.assertEqual(
            parity.reported_backend(self.HANDSHAKE, "janus"),
            "avx512-vnni",
        )

    def test_a_handshake_naming_no_backend_is_refused(self) -> None:
        """A binary that cannot say what it compiled cannot be compared."""
        silent = [line for line in self.HANDSHAKE if "NNUE backend" not in line]

        with self.assertRaises(parity.ParityError) as caught:
            parity.reported_backend(silent, "janus")

        self.assertIn("names no NNUE backend", str(caught.exception))

    def test_backend_must_be_known_and_unambiguous(self) -> None:
        for name in ("", "unknown", "avx2"):
            line = parity.BACKEND_PREFIX + name
            handshake = [*self.HANDSHAKE, line] if name == "avx2" else [line]
            with self.assertRaises(parity.ParityError):
                parity.reported_backend(handshake, "janus")

    def test_scalar_is_read_as_scalar(self) -> None:
        """The reference side must be identifiable, not merely present."""
        scalar = [
            line.replace("avx512-vnni", "scalar") for line in self.HANDSHAKE
        ]

        self.assertEqual(
            parity.reported_backend(scalar, "janus"), "scalar"
        )


class ProtocolDeadlineTest(unittest.TestCase):
    """Intermediate output must not extend an accepted protocol step forever."""

    def engine(self) -> parity.UciEngine:
        """Use an in-memory transport so timeout tests need no process or sleep."""
        engine = object.__new__(parity.UciEngine)
        engine.name = "deadline-fixture"
        engine.lines = mock.Mock()
        return engine

    def test_chatter_cannot_extend_deadline_to_late_bestmove(self) -> None:
        """An engine that keeps talking still has to finish within the budget."""
        engine = self.engine()
        engine.lines.get.side_effect = ["info depth 1", "info depth 2", "bestmove e2e4"]
        with mock.patch("time.monotonic", side_effect=[10.0, 10.0, 10.4, 11.1]):
            with self.assertRaisesRegex(parity.ParityError, "timeout"):
                engine.collect_until("bestmove", 1.0)
        self.assertEqual(engine.lines.get.call_count, 2)

    def test_each_read_receives_only_the_remaining_budget(self) -> None:
        """Successful chatter consumes budget without altering the transcript."""
        engine = self.engine()
        expected = ["info depth 1", "bestmove e2e4"]
        engine.lines.get.side_effect = expected
        with mock.patch("time.monotonic", side_effect=[10.0, 10.0, 10.4]):
            self.assertEqual(engine.collect_until("bestmove", 1.0), expected)
        budgets = [call.kwargs["timeout"] for call in engine.lines.get.call_args_list]
        self.assertAlmostEqual(budgets[0], 1.0)
        self.assertAlmostEqual(budgets[1], 0.6)

    def test_expired_budget_never_reads_output(self) -> None:
        """An already expired step cannot consume a queued late result."""
        engine = self.engine()
        engine.lines.get.return_value = "bestmove e2e4"
        with mock.patch("time.monotonic", side_effect=[10.0, 11.0]):
            with self.assertRaisesRegex(parity.ParityError, "timeout"):
                engine.collect_until("bestmove", 1.0)
        engine.lines.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
