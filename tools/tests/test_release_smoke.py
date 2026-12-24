#!/usr/bin/env python3
"""Tests for the packaged-release smoke check."""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
import platform
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from unittest import mock

import package_release
import release_smoke as smoke
import test_package_release

EXPORTED_BUILD = os.environ.get("JANUS_TEST_EXPORTED_BINARY")
# The network the pinned `upstream` signature is benched with, when present.
NETWORK = smoke.REPOSITORY / "models/nn-fcf986aea78a.nnue"
# The x86_64 tier whose build reports each `NNUE backend:`.
BACKEND_TIERS = {"scalar": "scalar", "avx2": "avx2", "avx512": "avx512-novnni", "avx512-vnni": "avx512"}
# A platform this host cannot run, whatever it is.
FOREIGN = "windows-x86_64" if platform.system() != "Windows" else "linux-x86_64"
# The member modes `package_release` writes, by file name under the root.
PACKAGED_MODES = {"janus": 0o755, **{name: 0o644 for name in package_release.DOCUMENTS}}


def write_archive(path: pathlib.Path, modes: dict[str, int]) -> None:
    """Write a one-byte-per-file release archive whose files carry `modes`.

    Used for archives `package_release` would never write: the root directory
    is the archive's name, and the format follows its suffix.
    """
    root = path.name.removesuffix(".zip").removesuffix(".tar.gz")
    if path.name.endswith(".zip"):
        with zipfile.ZipFile(path, "w") as bundle:
            folder = zipfile.ZipInfo(root + "/")
            folder.external_attr = (0o040755 << 16) | 0x10
            bundle.writestr(folder, b"")
            for name, mode in modes.items():
                info = zipfile.ZipInfo(f"{root}/{name}")
                info.external_attr = (0o100000 | mode) << 16
                bundle.writestr(info, b"x")
        return
    with tarfile.open(path, "w:gz") as bundle:
        folder = tarfile.TarInfo(root)
        folder.type, folder.mode = tarfile.DIRTYPE, 0o755
        bundle.addfile(folder)
        for name, mode in modes.items():
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size, info.mode = 1, mode
            bundle.addfile(info, io.BytesIO(b"x"))


def exported_platform(machine: str, backend: str) -> str | None:
    """Return the `package_release` name of a Linux build on `machine`.

    Used for packaging the gate's exported build as the host it was built on:
    an x86_64 build is named with the tier of the backend it reports, while
    aarch64 has no tiers, so its name carries none (JAN-REVIEW-27).

    # Returns

    `linux-<arch>[-<tier>]`, or `None` when `machine` (a `platform.machine()`
    value) is no release architecture.
    """
    arch = smoke.HOST_ARCH.get(machine)
    if arch is None:
        return None
    if arch != "x86_64":
        return f"linux-{arch}"
    return f"linux-{arch}-{BACKEND_TIERS[backend]}"


class PureChecksTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.scratch.name)
        self.tree = self.root / "tree"
        self.tree.mkdir()
        for name in package_release.PACKAGE_DOCUMENTS:
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / name).write_text(name, encoding="utf-8")
        (self.tree / "README.md").write_text(test_package_release.README, encoding="utf-8")
        self.binary = self.root / "janus"
        self.binary.write_bytes(test_package_release.elf())

    def tearDown(self) -> None:
        self.scratch.cleanup()

    def test_the_pinned_classical_signature_is_read(self) -> None:
        self.assertRegex(smoke.expected_signature(), r"^[0-9a-f]{16}$")

    def test_the_command_line_bench_must_print_the_pinned_depth_line(self) -> None:
        row = smoke.bench_signature.golden_row("depth")
        nodes = row.split()[row.split().index("nodes") + 1]
        output = f"info string bench signature x\ninfo string bench {row}\nNodes searched: {nodes}\n"
        self.assertEqual(smoke.check_depth_line(output), nodes)
        for wrong in ("", output.replace(f"nodes {nodes}", "nodes 1"), output + f"info string bench {row}\n"):
            with self.assertRaisesRegex(smoke.SmokeError, "janus bench printed"):
                smoke.check_depth_line(wrong)

    def test_the_version_report_must_name_date_and_tier_backend(self) -> None:
        good = "Janus 2026-10-04\nNNUE backend: avx512-vnni\nTarget architecture: x86_64\n"
        smoke.check_version(good, "2026-10-04", "avx512")
        with self.assertRaisesRegex(smoke.SmokeError, "not Janus 2026-10-05"):
            smoke.check_version(good, "2026-10-05", "avx512")
        with self.assertRaisesRegex(smoke.SmokeError, "NNUE backend: avx2"):
            smoke.check_version(good, "2026-10-04", "avx2")
        with self.assertRaisesRegex(smoke.SmokeError, "not Janus"):
            smoke.check_version("Janus 2026.10.4\nNNUE backend: scalar\n", "2026-10-04", None)

    def test_a_requested_source_commit_must_be_the_one_reported(self) -> None:
        commit = "0123456789abcdef0123456789abcdef01234567"
        good = f"Janus 2026-10-04\nSource commit: {commit}\nNNUE backend: scalar\n"
        smoke.check_version(good, "2026-10-04", "scalar", commit)
        smoke.check_version(good, "2026-10-04", "scalar")
        unstamped = good.replace(commit, "unrecorded")
        smoke.check_version(unstamped, "2026-10-04", "scalar")
        for report in (unstamped, good.replace(f"Source commit: {commit}\n", "")):
            with self.assertRaisesRegex(smoke.SmokeError, f"Source commit: {commit}"):
                smoke.check_version(report, "2026-10-04", "scalar", commit)

    def test_an_x86_64_binary_must_report_popcnt(self) -> None:
        good = (
            "Janus 2026-10-04\nNNUE backend: avx2\nTarget architecture: x86_64\n"
            "Target features: popcnt,avx,avx2,bmi1,bmi2,fma\n"
        )
        smoke.check_version(good, "2026-10-04", "avx2", arch="x86_64")
        for report in (
            good.replace("popcnt,", ""),
            good.replace("Target features: popcnt,avx,avx2,bmi1,bmi2,fma\n", ""),
            good.replace("Target features: popcnt,", "Target features: popcnt2,"),
            good.replace("x86_64", "aarch64"),
        ):
            with self.assertRaisesRegex(smoke.SmokeError, "target feature 'popcnt'"):
                smoke.check_version(report, "2026-10-04", "avx2", arch="x86_64")
        arm = "Janus 2026-10-04\nNNUE backend: scalar\nTarget architecture: aarch64\n"
        smoke.check_version(arm + "Target features: not reported on this architecture\n",
                            "2026-10-04", None, arch="aarch64")

    def test_the_digest_must_be_listed_and_match(self) -> None:
        written = package_release.package(
            self.tree, "2026-10-04", self.root / "out", {"linux-x86_64": self.binary}
        )
        archive, sums = written
        smoke.verify_digest(archive, sums)
        sums.write_text(f"{'0' * 64}  {archive.name}\n", encoding="ascii")
        with self.assertRaisesRegex(smoke.SmokeError, "differs"):
            smoke.verify_digest(archive, sums)
        sums.write_text("", encoding="ascii")
        with self.assertRaisesRegex(smoke.SmokeError, "does not list"):
            smoke.verify_digest(archive, sums)

    def test_packager_output_unpacks_to_its_binary(self) -> None:
        windows = self.root / "janus.exe"
        windows.write_bytes(test_package_release.pe())
        written = package_release.package(
            self.tree,
            "2026-10-04",
            self.root / "out",
            {"linux-x86_64-avx2": self.binary, "windows-x86_64-avx2": windows},
        )
        for archive, expected in ((written[0], self.binary), (written[1], windows)):
            destination = self.root / archive.name.split(".")[0]
            destination.mkdir()
            unpacked = smoke.unpack(archive, destination)
            self.assertEqual(unpacked.read_bytes(), expected.read_bytes())
            self.assertEqual(
                sorted(p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()),
                sorted([unpacked.name, *package_release.PACKAGE_DOCUMENTS]),
            )
            if os.name == "posix":
                # The archive's own modes, not ones the smoke supplied.
                self.assertEqual(unpacked.stat().st_mode & 0o7777, 0o755)
                self.assertEqual((destination / "README.md").stat().st_mode & 0o7777, 0o644)

    def test_a_member_mode_other_than_the_packagers_is_refused(self) -> None:
        for suffix in (".tar.gz", ".zip"):
            for name, mode in (("janus", 0o644), ("janus", 0o775), ("README.md", 0o755)):
                with self.subTest(suffix=suffix, name=name, mode=oct(mode)):
                    directory = self.root / f"{suffix}-{name}-{mode:o}"
                    directory.mkdir()
                    archive = directory / f"janus-2026-10-04-linux-x86_64{suffix}"
                    write_archive(archive, {**PACKAGED_MODES, name: mode})
                    with self.assertRaisesRegex(smoke.SmokeError, f"/{name} has mode {mode:04o}, not "):
                        smoke.unpack(archive, directory)
        good = self.root / "good" / "janus-2026-10-04-linux-x86_64.tar.gz"
        good.parent.mkdir()
        write_archive(good, PACKAGED_MODES)
        self.assertEqual(smoke.unpack(good, good.parent).read_bytes(), b"x")

    def test_an_extra_archive_member_is_refused(self) -> None:
        archive = self.root / "janus-2026-10-04-linux-x86_64.tar.gz"
        root = "janus-2026-10-04-linux-x86_64"
        with tarfile.open(archive, "w:gz") as bundle:
            for name in ("janus", *package_release.DOCUMENTS, "extra.sh"):
                info = tarfile.TarInfo(f"{root}/{name}")
                info.size = 1
                bundle.addfile(info, io.BytesIO(b"x"))
        destination = self.root / "x"
        destination.mkdir()
        with self.assertRaisesRegex(smoke.SmokeError, "layout"):
            smoke.unpack(archive, destination)

    def test_recorded_session_is_required_only_for_the_december_18_archives(self) -> None:
        current = {"janus": 0o755, **{name: 0o644 for name in package_release.PACKAGE_DOCUMENTS}}
        previous = current.copy()
        for name in ("janus-banner.svg", "janus-social-preview.png", "janus-social-preview.svg"):
            previous[f"assets/{name}"] = 0o644
        for name in ("README.md", "janus-terminal.png", "janus-terminal.svg", "janus-terminal.txt"):
            previous[(pathlib.PurePosixPath("docs", "screenshots") / name).as_posix()] = 0o644
        incomplete = previous.copy()
        del incomplete["assets/janus-banner.svg"]
        cases = (
            ("2026-12-18", previous, True),
            ("2026-12-18", incomplete, False),
            ("2026-12-18", current, False),
            ("2026-12-24", previous, False),
            ("2026-12-24", PACKAGED_MODES, False),
            ("2026-12-24", current, True),
        )
        for suffix in (".tar.gz", ".zip"):
            for index, (date, modes, accepted) in enumerate(cases):
                with self.subTest(suffix=suffix, date=date, case=index):
                    archive = self.root / f"janus-{date}-linux-x86_64{suffix}"
                    dest = self.root / f"case-{index}{suffix}"
                    dest.mkdir()
                    write_archive(archive, modes)
                    if accepted:
                        self.assertTrue(smoke.unpack(archive, dest).is_file())
                    else:
                        with self.assertRaisesRegex(smoke.SmokeError, "layout"):
                            smoke.unpack(archive, dest)

    def test_a_partial_current_document_set_is_not_a_historical_package(self) -> None:
        modes = {"janus": 0o755, **{name: 0o644 for name in package_release.PACKAGE_DOCUMENTS}}
        del modes["assets/janus-official-logo.svg"]
        for suffix in (".tar.gz", ".zip"):
            with self.subTest(suffix=suffix):
                archive = self.root / f"janus-2026-10-04-linux-x86_64{suffix}"
                write_archive(archive, modes)
                with self.assertRaisesRegex(smoke.SmokeError, "layout"):
                    smoke.unpack(archive, self.root)

    def test_an_illegal_instruction_is_not_runnable_but_other_exits_fail(self) -> None:
        with self.assertRaisesRegex(smoke.CannotRun, "avx2 tier"):
            smoke.check_run("--version", -4, "", "avx2")
        with self.assertRaisesRegex(smoke.CannotRun, "avx512 tier"):
            smoke.check_run("--version", 0xC000001D, "", "avx512")
        with self.assertRaisesRegex(smoke.SmokeError, "--version exited 1"):
            smoke.check_run("--version", 1, "janus: unsupported argument\n", "avx2")
        with self.assertRaisesRegex(smoke.SmokeError, "exited -11"):
            smoke.check_run("--version", -11, "", "avx2")
        smoke.check_run("--version", 0, "", "avx2")

    def test_an_illegal_instruction_in_bench_is_not_runnable_either(self) -> None:
        # A vector tier can survive --version on a CPU without its
        # instructions and fault only once the search runs.
        with self.assertRaisesRegex(smoke.CannotRun, "illegal instruction in bench"):
            smoke.check_run("bench", -4, "", "avx512-novnni")
        with self.assertRaisesRegex(smoke.SmokeError, "bench exited 101"):
            smoke.check_run("bench", 101, "thread panicked\n", "avx2")

    def test_an_illegal_instruction_on_a_checked_cpu_is_a_failure(self) -> None:
        # The CPU has every feature of the tier, so the binary uses more: a
        # mislabelled tier, which users would get as a crash.
        for step in ("--version", "bench"):
            for status in smoke.ILLEGAL_INSTRUCTION_RETURNS:
                with self.assertRaisesRegex(smoke.SmokeError, f"in {step} on a CPU with every avx2"):
                    smoke.check_run(step, status, "", "avx2", cpu_checked=True)
        smoke.check_run("bench", 0, "", "avx2", cpu_checked=True)

    def test_a_tier_above_the_cpus_best_is_not_run(self) -> None:
        for tier, best in (("avx512", "avx2"), ("avx512", "avx512-novnni"), ("avx2", "scalar")):
            with self.assertRaisesRegex(smoke.CannotRun, f"best tier is {best}, below the archive's {tier}"):
                smoke.check_cpu(tier, best)
        for tier, best in (("avx2", "avx512"), ("avx512", "avx512"), (None, "scalar"), ("scalar", "scalar")):
            self.assertTrue(smoke.check_cpu(tier, best), (tier, best))
        self.assertFalse(smoke.check_cpu("avx512", None))

    def test_the_host_tier_is_known_only_where_the_detector_runs(self) -> None:
        best = smoke.host_tier()
        if platform.system() == "Linux" and smoke.HOST_ARCH.get(platform.machine()) == "x86_64":
            self.assertIn(best, smoke.TIER_RANKS)
            self.assertIsNotNone(best)
        with mock.patch.object(smoke.platform, "system", return_value="Windows"):
            self.assertIsNone(smoke.host_tier())
        with mock.patch.object(smoke.platform, "machine", return_value="aarch64"):
            self.assertIsNone(smoke.host_tier())

    def test_usage_errors_exit_3_not_the_not_checked_status(self) -> None:
        archive = self.root / "janus-2026-10-04-linux-x86_64.tar.gz"
        write_archive(archive, PACKAGED_MODES)
        for argv in ([], ["--no-such-option", str(archive)], [str(self.root / "missing.tar.gz")],
                     [str(archive), "--network", str(self.root / "missing.nnue")]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    smoke.main(argv)
                self.assertEqual(raised.exception.code, smoke.USAGE_ERROR)
        self.assertNotEqual(smoke.USAGE_ERROR, smoke.NOT_RUNNABLE)

    def test_a_binary_that_cannot_start_or_times_out_fails_in_one_line(self) -> None:
        # JAN-REVIEW-14: these used to end in a traceback.
        archive = self.root / "janus-2026-10-04-linux-x86_64.tar.gz"
        write_archive(archive, PACKAGED_MODES)
        for error in (subprocess.TimeoutExpired(["janus", "bench"], 600),
                      OSError(8, "Exec format error")):
            with self.subTest(error=type(error).__name__):
                stderr = io.StringIO()
                with mock.patch.object(smoke, "smoke", side_effect=error), \
                        contextlib.redirect_stderr(stderr):
                    self.assertEqual(smoke.main([str(archive)]), smoke.FAILED)
                self.assertEqual(stderr.getvalue().count("\n"), 1)
                self.assertIn(f"release-smoke: FAILED {archive.name}: {error}", stderr.getvalue())

    def test_the_exported_build_is_named_for_the_host_architecture(self) -> None:
        names = {
            ("x86_64", "avx512-vnni"): "linux-x86_64-avx512",
            ("AMD64", "avx512"): "linux-x86_64-avx512-novnni",
            ("x86_64", "scalar"): "linux-x86_64-scalar",
            ("aarch64", "scalar"): "linux-aarch64",
            ("arm64", "scalar"): "linux-aarch64",
        }
        for (machine, backend), expected in names.items():
            name = exported_platform(machine, backend)
            self.assertEqual(name, expected, (machine, backend))
            package_release.parse_name(name)
        self.assertIsNone(exported_platform("riscv64", "scalar"))

    def test_a_foreign_platform_is_reported_as_not_runnable(self) -> None:
        binary = self.root / "foreign"
        windows = FOREIGN.startswith("windows")
        binary.write_bytes(test_package_release.pe() if windows else test_package_release.elf())
        archive, sums = package_release.package(self.tree, "2026-10-04", self.root / "out", {FOREIGN: binary})
        with self.assertRaisesRegex(smoke.CannotRun, f"cannot run a {FOREIGN} binary"):
            smoke.smoke(archive, sums)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(smoke.main([str(archive)]), smoke.NOT_RUNNABLE)

    def test_a_foreign_archive_still_gets_its_layout_and_modes_checked(self) -> None:
        executable = "janus.exe" if FOREIGN.startswith("windows") else "janus"
        modes = {executable: 0o755, **{name: 0o644 for name in package_release.DOCUMENTS}}
        for case, broken in (("mode", {**modes, executable: 0o644}), ("layout", {**modes, "extra.sh": 0o644})):
            with self.subTest(case=case):
                directory = self.root / case
                directory.mkdir()
                archive = directory / f"janus-2026-10-04-{FOREIGN}.zip"
                write_archive(archive, broken)
                with self.assertRaisesRegex(smoke.SmokeError, case):
                    smoke.smoke(archive, None)
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    self.assertEqual(smoke.main([str(archive)]), smoke.FAILED)
                self.assertIn("release-smoke: FAILED", stderr.getvalue())


class ExportedBuildTest(unittest.TestCase):
    """The whole smoke, on the exported tree the gate built, packaged for real."""

    @unittest.skipUnless(EXPORTED_BUILD, "set JANUS_TEST_EXPORTED_BINARY after building the export")
    def test_a_packaged_exported_build_passes(self) -> None:
        if platform.system() != "Linux":
            self.skipTest("needs a Linux runner")
        binary = pathlib.Path(EXPORTED_BUILD).resolve()
        self.assertTrue(binary.is_file(), f"exported binary missing: {binary}")
        report = subprocess.run(
            [str(binary), "--version"], capture_output=True, text=True, check=True,
            timeout=30,
        ).stdout.splitlines()
        self.assertTrue(report, "exported binary returned no version")
        self.assertRegex(report[0], r"^Janus 20[0-9]{2}-[0-9]{2}-[0-9]{2}$")
        date = report[0].split()[1]
        # The gate builds the export without the release workflow's stamp.
        self.assertRegex(report[1], r"^Source commit: (unrecorded|[0-9a-f]{40})$")
        backend = next(line.split(": ")[1] for line in report if line.startswith("NNUE backend"))
        name = exported_platform(platform.machine(), backend)
        if name is None:
            self.skipTest(f"no release architecture for machine {platform.machine()!r}")
        with tempfile.TemporaryDirectory() as scratch:
            tree = pathlib.Path(scratch) / "tree"
            tree.mkdir()
            for document in package_release.PACKAGE_DOCUMENTS:
                (tree / document).parent.mkdir(parents=True, exist_ok=True)
                (tree / document).write_text(document, encoding="utf-8")
            (tree / "README.md").write_text(
                test_package_release.README.replace(test_package_release.DATE, date), encoding="utf-8"
            )
            archive, sums = package_release.package(
                tree, date, pathlib.Path(scratch) / "out", {name: binary}
            )
            summary = smoke.smoke(archive, sums)
            # The second run adds the NNUE bench where the network is present,
            # as the gate's other NNUE legs do.
            network = NETWORK if os.access(NETWORK, os.R_OK) else None
            unchecked = smoke.smoke(archive, None, network=network)
        self.assertIn(f"perft 5 {smoke.START_PERFT_5}", summary)
        self.assertIn("digest checked against SHA256SUMS.txt", summary)
        self.assertIn("NNUE not run (no --network)", summary)
        self.assertIn("digest NOT checked (no SHA256SUMS.txt)", unchecked)
        if network is not None:
            upstream = smoke.bench_signature.golden_row("upstream").split()[1]
            self.assertIn(f"NNUE upstream {upstream}", unchecked)


if __name__ == "__main__":
    unittest.main()
