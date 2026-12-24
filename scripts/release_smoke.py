#!/usr/bin/env python3
"""Smoke-test one packaged release archive the way a user would receive it.

The 2026-09-09 release shipped a Windows binary nobody had run and a Linux
binary that printed nothing for `--version`; both were checked as builds, not as
the files people download. This takes an archive written by
`scripts/package_release.py`, checks it against its `SHA256SUMS.txt`, unpacks
it, and runs the binary inside:

* the layout is exactly the binary plus `LICENSE.txt`, `README.md`,
  `CHANGELOG.md`, `ACKNOWLEDGEMENTS.md` and the reader guides and logo under one
  `janus-<date>-<platform>/` directory, with the binary's member mode 0755 and
  each document's 0644, the modes a user's unpacker applies; this holds for an
  archive of any platform, including one this host cannot run. The verifier also recognises
  the earlier four-document archives and the December 18 illustration set;
* `--version` names the archive's release date and the NNUE backend its CPU
  tier must compile to, and with `--source-commit` the commit it was built
  from; an x86-64 binary must list `popcnt` among its target features;
* `janus bench` prints the pinned `depth` row of
  `oracle/golden/v1/bench-signature.txt`, the node total OpenBench reads;
* `scripts/uci_process_smoke.py` passes, with `bench` producing the pinned
  `classical` signature from the same file;
* `go perft 5` from the start position counts 4,865,609 leaves;
* with `--network nn-fcf986aea78a.nnue`, the binary benches the pinned
  `upstream` signature with that network, which runs the NNUE code the tier's
  SIMD backend compiles; Classical alone never reaches it.

Without a `SHA256SUMS.txt` beside the archive or given by `--sums`, the digest
is not checked, and without `--network` NNUE is not run; the summary line says
which.

It exits 0 on success, 1 on any failure (a binary that cannot be started or
that outlives its timeout included, reported in one line), 2 when this host
cannot run the archive at all (another OS or architecture, or a CPU without the
tier's instructions), which a release workflow must treat as "not checked
here", never as a pass, and 3 on a usage error, such as an unknown option or a
missing archive or network, so that a broken invocation is never read as "not
checked here".

On x86-64 Linux and macOS the CPU is checked before the binary runs, with
`scripts/backend_tier.sh`, the detector the release builds use: a tier above
the host's best is not run, and an illegal instruction from a tier the CPU has
every feature of is a failure, since the binary then needs more than its tier
promises. Elsewhere (Windows, or no `bash`) an illegal instruction in
`--version` or `bench` is taken to mean the CPU lacks the tier.

Usage::

    python3 scripts/release_smoke.py ARCHIVE [--sums SHA256SUMS.txt] [--source-commit SHA]
        [--network models/nn-fcf986aea78a.nnue]
"""

from __future__ import annotations

import argparse
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from typing import NoReturn

import bench_signature
import package_release
from janus_tools.artifact import sha256_file
import uci_process_smoke

REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
SIGNATURES = bench_signature.SIGNATURES
START_PERFT_5 = 4_865_609
ARCHIVE_NAME = re.compile(r"janus-(\d{4}-\d{2}-\d{2})-([a-z0-9_-]+)\.(tar\.gz|zip)")
# The tier names of `scripts/backend_tier.sh` and the backend each must report.
TIER_BACKENDS = {
    None: "scalar",
    "scalar": "scalar",
    "avx2": "avx2",
    "avx512-novnni": "avx512",
    "avx512": "avx512-vnni",
}
HOST_OS = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}
# How a binary built for a tier this CPU lacks ends: an illegal instruction,
# which Python reports as -SIGILL on POSIX and as the NTSTATUS
# STATUS_ILLEGAL_INSTRUCTION (0xC000001D) on Windows. It happens before main,
# in the standard library's start-up code, so no binary can report it itself.
ILLEGAL_INSTRUCTION_RETURNS = (-4, 0xC000001D)
HOST_ARCH = {"x86_64": "x86_64", "AMD64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
# Each tier's rank: a CPU that can run a tier can run every lower one. An
# untiered name (`None`) is the portable build.
TIER_RANKS = {None: 0, "scalar": 0, "avx2": 1, "avx512-novnni": 2, "avx512": 3}
# The exit statuses: passed, failed, not checked on this host, usage error.
PASSED, FAILED, NOT_RUNNABLE, USAGE_ERROR = 0, 1, 2, 3
# The mode each archive member must carry, as `scripts/package_release.py`
# writes it and as a user's unpacker applies it.
EXECUTABLE_MODE, DOCUMENT_MODE = 0o755, 0o644


class SmokeError(RuntimeError):
    """Report one failed release property."""


class CannotRun(RuntimeError):
    """Report that this host cannot execute the archive's binary."""


def check_run(
    step: str, returncode: int, stderr: str, tier: str | None, cpu_checked: bool = False
) -> None:
    """Classify a command-line run that this CPU may not be able to execute.

    # Arguments

    * `step` - the command run, `--version` or `bench`, for the message
    * `returncode` - its exit status
    * `stderr` - its error output
    * `tier` - the archive's CPU tier
    * `cpu_checked` - whether `check_cpu` found every feature of `tier` on
      this CPU, so that an illegal instruction cannot mean the CPU lacks one

    # Errors

    Raises `CannotRun` when the binary died of an illegal instruction on a CPU
    that was not checked, and `SmokeError` for an illegal instruction on a
    checked one or any other non-zero exit.
    """
    if returncode in ILLEGAL_INSTRUCTION_RETURNS:
        if cpu_checked:
            raise SmokeError(
                f"illegal instruction in {step} on a CPU with every {tier or 'base'} tier "
                "feature: the binary needs more than its tier"
            )
        raise CannotRun(f"this CPU cannot run the {tier} tier (illegal instruction in {step})")
    if returncode != 0:
        raise SmokeError(f"{step} exited {returncode}: {stderr.strip()}")


def host_tier() -> str | None:
    """Return the best backend tier this host's CPU runs, or `None` if unknown.

    Used for refusing a tier the CPU lacks before its binary runs, through
    `janus_detect_backend_tier` of `scripts/backend_tier.sh`, the one reading
    of the CPU flags the release builds and CI already use.

    # Returns

    A key of `TIER_RANKS` on an x86-64 Linux or macOS host with `bash`;
    `None` on any other host, or when the detector fails or prints anything
    else.
    """
    if platform.system() not in ("Linux", "Darwin") or HOST_ARCH.get(platform.machine()) != "x86_64":
        return None
    bash = shutil.which("bash")
    if bash is None:
        return None
    detector = REPOSITORY / "scripts" / "backend_tier.sh"
    result = subprocess.run(
        [bash, "-c", 'source "$1" && janus_detect_backend_tier', "bash", str(detector)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    tier = result.stdout.strip()
    return tier if result.returncode == 0 and tier in TIER_RANKS else None


def check_cpu(tier: str | None, best: str | None) -> bool:
    """Refuse a tier above this CPU's best one.

    # Arguments

    * `tier` - the archive's CPU tier
    * `best` - `host_tier()`, the best tier this CPU runs, or `None`

    # Returns

    Whether the CPU was checked: `False` when `best` is unknown.

    # Errors

    Raises `CannotRun` when `best` ranks below `tier`.
    """
    if best is None:
        return False
    if TIER_RANKS[tier] > TIER_RANKS[best]:
        raise CannotRun(f"this CPU's best tier is {best}, below the archive's {tier} tier")
    return True


def expected_signature(path: pathlib.Path = SIGNATURES) -> str:
    """Return the pinned `classical` bench signature.

    # Errors

    Raises `SmokeError` when the file has no `classical` row.
    """
    row = bench_signature.golden_row("classical", path)
    if row is None:
        raise SmokeError(f"no classical row in {path}")
    return row.split()[1]


def check_depth_line(output: str, path: pathlib.Path = SIGNATURES) -> str:
    """Require `janus bench`'s depth report to be the pinned `depth` row.

    # Arguments

    * `output` - standard output of `janus bench`
    * `path` - the golden file

    # Returns

    The pass's node total, the `Nodes searched` number OpenBench reads.

    # Errors

    Raises `SmokeError` when the file has no `depth` row or the output does
    not hold exactly that line.
    """
    row = bench_signature.golden_row("depth", path)
    if row is None:
        raise SmokeError(f"no depth row in {path}")
    observed = bench_signature.observed_rows(output, "depth")
    if observed != [row]:
        raise SmokeError(f"janus bench printed {observed or 'no depth line'}, not {row!r}")
    words = row.split()
    return words[words.index("nodes") + 1]


def verify_digest(archive: pathlib.Path, sums: pathlib.Path) -> None:
    """Require `sums` to list `archive` with its actual SHA-256.

    # Errors

    Raises `SmokeError` when the archive is unlisted or its digest differs.
    """
    listed = {}
    for line in sums.read_text(encoding="ascii").splitlines():
        digest, _, name = line.partition("  ")
        listed[name] = digest
    if archive.name not in listed:
        raise SmokeError(f"{sums} does not list {archive.name}")
    actual = sha256_file(archive)
    if listed[archive.name] != actual:
        raise SmokeError(f"{archive.name} digest {actual} differs from {sums}")


def unpack(archive: pathlib.Path, destination: pathlib.Path) -> pathlib.Path:
    """Extract an archive and return its binary, refusing any unexpected layout.

    Each file is written with its member's mode, as a user's unpacker would
    write it, so a binary is executable only when its archive says so.

    # Errors

    Raises `SmokeError` for a member outside the single root directory, an
    unexpected or missing file, a member that is not a plain file, or a file
    whose mode is not `EXECUTABLE_MODE` for the binary and `DOCUMENT_MODE` for
    a document.
    """
    match = ARCHIVE_NAME.fullmatch(archive.name)
    if match is None:
        raise SmokeError(f"not a release archive name: {archive.name}")
    root = archive.name.removesuffix("." + match.group(3))
    system, _, _ = package_release.parse_name(match.group(2))
    executable = "janus.exe" if system == "windows" else "janus"
    expected = {executable, *package_release.PACKAGE_DOCUMENTS}
    historical = {executable, *package_release.DOCUMENTS}
    # Each file's contents and its permission bits, by member name.
    contents: dict[str, tuple[bytes, int]] = {}
    if match.group(3) == "zip":
        with zipfile.ZipFile(archive) as bundle:
            names = [n.rstrip("/") for n in bundle.namelist()]
            for info in bundle.infolist():
                if not info.is_dir():
                    contents[info.filename] = (bundle.read(info), (info.external_attr >> 16) & 0o7777)
    else:
        with tarfile.open(archive, "r:gz") as bundle:
            names = [member.name for member in bundle.getmembers()]
            for member in bundle.getmembers():
                if member.isfile():
                    contents[member.name] = (bundle.extractfile(member).read(), member.mode)
                elif not (member.isdir() and member.name == root):
                    raise SmokeError(f"unexpected archive member: {member.name}")
    files = {name.removeprefix(root + "/") for name in contents}
    # The December 18 release included a recorded terminal session and
    # social images. Require the complete set on that date only.
    if match.group(1) == "2026-12-18":
        screenshots = pathlib.PurePosixPath("docs", "screenshots")
        expected.update(
            (screenshots / name).as_posix()
            for name in ("README.md", "janus-terminal.png", "janus-terminal.svg", "janus-terminal.txt")
        )
        expected.update(("assets/janus-banner.svg", "assets/janus-social-preview.png", "assets/janus-social-preview.svg"))
    elif match.group(1) < "2026-12-18" and files == historical:
        expected = historical
    if sorted(names) != sorted([root] + [f"{root}/{n}" for n in expected]) or files != expected:
        raise SmokeError(f"archive layout is not {root}/{{{', '.join(sorted(expected))}}}: {names}")
    for name, (_, mode) in sorted(contents.items()):
        wanted = EXECUTABLE_MODE if name == f"{root}/{executable}" else DOCUMENT_MODE
        if mode != wanted:
            raise SmokeError(f"archive member {name} has mode {mode:04o}, not {wanted:04o}")
    for name, (data, mode) in contents.items():
        target = destination / name.removeprefix(root + "/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(mode)
    return destination / executable


def check_version(
    report: str,
    date: str,
    tier: str | None,
    source_commit: str | None = None,
    arch: str | None = None,
) -> None:
    """Require the `--version` report to name the release date and tier backend.

    With `source_commit`, also require the `Source commit:` line to name it: the
    release workflow passes the commit it built, so an archive whose binary
    lost the stamp on the way (a container that dropped the variable) fails.

    With `arch` `x86_64`, also require the report to name that architecture and
    list `popcnt` among its target features. Every tier is built with
    `RUSTFLAGS`, which makes Cargo drop the `+popcnt` of `.cargo/config.toml`,
    so each tier's flags repeat it (`scripts/backend_tier.sh`). A build that
    lost it still runs and plays the same moves, only slower, so nothing but
    its own report shows the loss (JAN-BUILD-007).

    # Errors

    Raises `SmokeError` naming the first line that disagrees.
    """
    lines = report.splitlines()
    if not lines or lines[0] != f"Janus {date}":
        raise SmokeError(f"--version reports {lines[:1]}, not Janus {date}")
    backend = f"NNUE backend: {TIER_BACKENDS[tier]}"
    if backend not in lines:
        raise SmokeError(f"--version does not report '{backend}': {lines}")
    if source_commit is not None and f"Source commit: {source_commit}" not in lines:
        raise SmokeError(f"--version does not report 'Source commit: {source_commit}': {lines}")
    if arch == "x86_64":
        features = [
            feature.strip()
            for line in lines
            if line.startswith("Target features: ")
            for feature in line.removeprefix("Target features: ").split(",")
        ]
        if "Target architecture: x86_64" not in lines or "popcnt" not in features:
            raise SmokeError(f"--version does not report x86_64 with target feature 'popcnt': {lines}")


def perft_five(binary: pathlib.Path) -> int:
    """Return the engine's `go perft 5` count from the start position."""
    engine = uci_process_smoke.Engine(str(binary))
    try:
        for command in ("setoption name Threads value 1", "position startpos", "go perft 5"):
            engine.send(command)
        lines = engine.until(lambda line: line == "info string perft complete", timeout=120.0)
    finally:
        engine.close()
    for line in lines:
        if line.startswith("info string perft nodes "):
            return int(line.rsplit(" ", 1)[1])
    raise SmokeError(f"perft printed no node count: {lines[-3:]}")


def smoke(
    archive: pathlib.Path,
    sums: pathlib.Path | None,
    source_commit: str | None = None,
    network: pathlib.Path | None = None,
) -> str:
    """Run every check on one archive and return a one-line summary.

    `source_commit`, when given, is the commit `--version` must name, and
    `network` the file the pinned `upstream` signature is benched with. The
    digest, layout and member modes are checked before whether this host can
    run the archive, so a foreign archive gets every check that needs no
    execution.

    # Errors

    Raises `SmokeError` for a failed property and `CannotRun` when this host
    cannot execute the binary.
    """
    match = ARCHIVE_NAME.fullmatch(archive.name)
    if match is None:
        raise SmokeError(f"not a release archive name: {archive.name}")
    date = match.group(1)
    system, arch, tier = package_release.parse_name(match.group(2))
    if sums is not None:
        verify_digest(archive, sums)
        digest = f"digest checked against {sums.name}"
    else:
        digest = "digest NOT checked (no SHA256SUMS.txt)"
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="janus-smoke-"))
    try:
        binary = unpack(archive, scratch)
        if (HOST_OS.get(platform.system()), HOST_ARCH.get(platform.machine())) != (system, arch):
            raise CannotRun(f"this host cannot run a {system}-{arch} binary")
        cpu_checked = check_cpu(tier, host_tier())
        version = subprocess.run(
            [str(binary), "--version"], capture_output=True, text=True, timeout=30, check=False
        )
        check_run("--version", version.returncode, version.stderr, tier, cpu_checked)
        check_version(version.stdout, date, tier, source_commit, arch)
        # `janus bench` runs most of the search and evaluation from the
        # command line, where the exit status is visible. On a CPU that was
        # not checked, a tier whose instructions it lacks can get through
        # `--version` and fault only here, which means "cannot run here", not
        # a failed release; the process smoke below reports only that the
        # engine went away.
        bench = subprocess.run(
            [str(binary), "bench"], capture_output=True, text=True, timeout=600, check=False
        )
        check_run("bench", bench.returncode, bench.stderr, tier, cpu_checked)
        bench_nodes = check_depth_line(bench.stdout)
        signature = expected_signature()
        if uci_process_smoke.run(str(binary), signature) != 0:
            raise SmokeError(f"process smoke failed (expected bench signature {signature})")
        nodes = perft_five(binary)
        if nodes != START_PERFT_5:
            raise SmokeError(f"go perft 5 counted {nodes}, not {START_PERFT_5}")
        nnue = "NNUE not run (no --network)"
        if network is not None:
            if not bench_signature.check(binary, "upstream", network):
                raise SmokeError(f"the NNUE bench with {network.name} did not reproduce the pinned upstream signature")
            nnue = f"NNUE upstream {bench_signature.golden_row('upstream').split()[1]}"
    finally:
        # On Windows a virus scanner can still hold the unpacked janus.exe
        # open; a temporary directory left behind is not a failed release.
        shutil.rmtree(scratch, ignore_errors=True)
    return (f"{archive.name}: {digest}, Janus {date}, backend {TIER_BACKENDS[tier]}, "
            f"bench {signature}, bench nodes {bench_nodes}, perft 5 {nodes}, {nnue}")


class UsageParser(argparse.ArgumentParser):
    """Parse the command line, exiting `USAGE_ERROR` rather than argparse's 2.

    Used because 2 already means "not checked here", which the release
    workflow skips; a broken invocation must fail it instead.
    """

    def error(self, message: str) -> NoReturn:
        """Print the usage and `message`, then exit `USAGE_ERROR`."""
        self.print_usage(sys.stderr)
        self.exit(USAGE_ERROR, f"{self.prog}: error: {message}\n")


def main(argv: list[str] | None = None) -> int:
    """Run the command line: 0 passed, 1 failed, 2 could not run here.

    A usage error, including an archive that is not a file, exits 3 from the
    parser instead.
    """
    parser = UsageParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument("--sums", type=pathlib.Path, help="defaults to SHA256SUMS.txt beside the archive")
    parser.add_argument("--source-commit", help="the commit `--version` must name (the release workflow's)")
    parser.add_argument("--network", type=pathlib.Path,
                        help="nn-fcf986aea78a.nnue, to bench the pinned upstream signature (runs the SIMD code)")
    arguments = parser.parse_args(argv)
    if not arguments.archive.is_file():
        parser.error(f"no such archive: {arguments.archive}")
    if arguments.network is not None and not arguments.network.is_file():
        parser.error(f"no such network: {arguments.network}")
    sums = arguments.sums
    if sums is None and (arguments.archive.parent / "SHA256SUMS.txt").is_file():
        sums = arguments.archive.parent / "SHA256SUMS.txt"
    try:
        summary = smoke(arguments.archive, sums, arguments.source_commit, arguments.network)
        print(f"release-smoke: ok {summary}")
    except CannotRun as reason:
        print(f"release-smoke: SKIPPED {arguments.archive.name}: {reason}", file=sys.stderr)
        return NOT_RUNNABLE
    except (
        SmokeError, package_release.PackageError, AssertionError, tarfile.TarError, zipfile.BadZipFile,
        subprocess.TimeoutExpired, OSError,
    ) as error:
        # A binary that cannot be started (OSError) or outlives its timeout
        # is a failed release too, reported in one line, not a traceback.
        print(f"release-smoke: FAILED {arguments.archive.name}: {error}", file=sys.stderr)
        return FAILED
    return PASSED


if __name__ == "__main__":
    sys.exit(main())
