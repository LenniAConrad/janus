#!/usr/bin/env python3
"""Tests for the verifying network downloader, served from file:// fixtures."""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest

REPOSITORY = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPOSITORY / "scripts/fetch_network.sh"


class FetchNetworkTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.scratch.name)
        self.served = self.root / "served"
        self.served.mkdir()
        self.destination = self.root / "networks"
        self.destination.mkdir()
        self.payload = b"not really a network\n"
        (self.served / "fixture.nnue").write_bytes(self.payload)
        self.digest = hashlib.sha256(self.payload).hexdigest()

    def tearDown(self) -> None:
        self.scratch.cleanup()

    def fetch(self, *arguments: str, path: str | None = None) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "JANUS_NETWORK_BASE_URL": f"file://{self.served}"}
        if path is not None:
            env["PATH"] = path
        return subprocess.run(
            ["bash", str(SCRIPT), *arguments], env=env, text=True, capture_output=True, check=False
        )

    def failing_tools(self, *names: str) -> str:
        """Return a PATH on which each named tool prints an error and fails."""
        shims = self.root / "shims"
        shims.mkdir(exist_ok=True)
        for name in names:
            shim = shims / name
            shim.write_text(f"#!/bin/sh\necho '{name}: injected failure' >&2\nexit 1\n", encoding="utf-8")
            shim.chmod(0o755)
        return f"{shims}:{os.environ['PATH']}"

    def test_a_verified_download_is_moved_into_place_and_printed(self) -> None:
        result = self.fetch("fixture.nnue", str(self.destination), "--sha256", self.digest)
        self.assertEqual(result.returncode, 0, result.stderr)
        target = self.destination / "fixture.nnue"
        self.assertEqual(result.stdout.strip(), str(target.resolve()))
        self.assertEqual(target.read_bytes(), self.payload)
        self.assertEqual([p.name for p in self.destination.iterdir()], ["fixture.nnue"])

    def test_a_missing_destination_directory_is_created(self) -> None:
        nested = self.root / "new" / "networks"
        result = self.fetch("fixture.nnue", str(nested), "--sha256", self.digest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((nested / "fixture.nnue").read_bytes(), self.payload)

    def test_a_tampered_download_is_refused_and_deleted(self) -> None:
        result = self.fetch("fixture.nnue", str(self.destination), "--sha256", "0" * 64)
        self.assertEqual(result.returncode, 1)
        self.assertIn("refused", result.stderr)
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_a_recorded_network_is_checked_against_its_recorded_digest(self) -> None:
        (self.served / "nn-fcf986aea78a.nnue").write_bytes(self.payload)
        result = self.fetch("nn-fcf986aea78a.nnue", str(self.destination))
        self.assertEqual(result.returncode, 1)
        self.assertIn("not 89153567", result.stderr)
        self.assertEqual(list(self.destination.iterdir()), [])
        conflicting = self.fetch("nn-fcf986aea78a.nnue", str(self.destination), "--sha256", self.digest)
        self.assertEqual(conflicting.returncode, 1)
        self.assertIn("disagrees with the recorded digest", conflicting.stderr)

    def test_an_existing_file_is_kept_or_refused_never_overwritten(self) -> None:
        target = self.destination / "fixture.nnue"
        target.write_bytes(self.payload)
        same = self.fetch("fixture.nnue", str(self.destination), "--sha256", self.digest)
        self.assertEqual(same.returncode, 0, same.stderr)
        target.write_bytes(b"something else\n")
        different = self.fetch("fixture.nnue", str(self.destination), "--sha256", self.digest)
        self.assertEqual(different.returncode, 1)
        self.assertIn("not overwriting", different.stderr)
        self.assertEqual(target.read_bytes(), b"something else\n")

    def test_unknown_or_unsafe_names_are_refused(self) -> None:
        unknown = self.fetch("fixture.nnue", str(self.destination))
        self.assertEqual(unknown.returncode, 1)
        self.assertIn("give its digest with --sha256", unknown.stderr)
        unsafe = self.fetch("../escape.nnue", str(self.destination), "--sha256", self.digest)
        self.assertEqual(unsafe.returncode, 1)
        self.assertIn("unsafe network name", unsafe.stderr)

    def test_a_file_system_without_hard_links_still_gets_the_file(self) -> None:
        result = self.fetch(
            "fixture.nnue", str(self.destination), "--sha256", self.digest, path=self.failing_tools("ln")
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.destination / "fixture.nnue").read_bytes(), self.payload)
        self.assertEqual([p.name for p in self.destination.iterdir()], ["fixture.nnue"])

    def test_when_no_way_to_place_the_file_works_the_real_cause_is_reported(self) -> None:
        result = self.fetch(
            "fixture.nnue", str(self.destination), "--sha256", self.digest,
            path=self.failing_tools("ln", "mv"),
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot place", result.stderr)
        self.assertIn("ln: injected failure", result.stderr)
        self.assertNotIn("appeared meanwhile", result.stderr)

    def test_a_download_larger_than_the_recorded_size_is_not_fetched(self) -> None:
        oversized = self.served / "nn-fcf986aea78a.nnue"
        with oversized.open("wb") as sparse:
            sparse.truncate(89_153_568)
        result = self.fetch("nn-fcf986aea78a.nnue", str(self.destination))
        self.assertEqual(result.returncode, 1)
        self.assertIn("exceeded 89153567 bytes", result.stderr)
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_the_small_network_is_fetched_under_its_upstream_name(self) -> None:
        # Served only under fishtest's name, so reaching the size check proves
        # the download used it.
        (self.served / "nn-37f18f62d772.nnue").write_bytes(self.payload)
        result = self.fetch("nn-37f18f62d772-small.nnue", str(self.destination))
        self.assertEqual(result.returncode, 1)
        self.assertIn("not 3519630", result.stderr)

    def curl_shim(self, advertises_retry_all_errors: bool) -> tuple[str, pathlib.Path]:
        """Return a PATH whose curl logs its arguments and behaves like an old or new curl.

        The old shim answers `--help all` without the flag and exits 2 on it,
        as curl 7.61 to 7.68 do; the new one advertises the flag and forwards
        everything to the real curl.
        """
        real = subprocess.run(
            ["bash", "-c", "command -v curl"], text=True, capture_output=True, check=False
        ).stdout.strip()
        if not real:
            self.skipTest("curl is not installed")
        shims = self.root / ("new-shims" if advertises_retry_all_errors else "old-shims")
        shims.mkdir(exist_ok=True)
        log = shims / "curl-arguments"
        body = f'echo "$@" >>{log}\n'
        if advertises_retry_all_errors:
            body += (
                'case "$1" in --help) echo "     --retry-all-errors  Retry on any error";'
                " exit 0;; esac\n"
            )
        else:
            body += (
                'case "$1" in --help) echo "     --retry <num>  Retry request if transient'
                ' problems occur"; exit 0;; esac\n'
                'for a in "$@"; do if [ "$a" = --retry-all-errors ]; then\n'
                '  echo "curl: option --retry-all-errors: is unknown" >&2; exit 2; fi; done\n'
            )
        shim = shims / "curl"
        shim.write_text(f"#!/bin/sh\n{body}exec {real} \"$@\"\n", encoding="utf-8")
        shim.chmod(0o755)
        return f"{shims}:{os.environ['PATH']}", log

    def test_curl_retries_transient_failures(self) -> None:
        """A flaky server must not fail a CI job outright (JAN-CI-CLOCK-NET)."""
        path, log = self.curl_shim(advertises_retry_all_errors=True)
        result = self.fetch("fixture.nnue", str(self.destination), "--sha256", self.digest, path=path)
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = log.read_text(encoding="utf-8")
        self.assertIn("--retry 3", arguments)
        self.assertIn("--retry-all-errors", arguments)

    def test_an_old_curl_without_retry_all_errors_still_downloads(self) -> None:
        """curl before 7.71 rejects --retry-all-errors; it must not be passed (JAN-REVIEW-52)."""
        path, log = self.curl_shim(advertises_retry_all_errors=False)
        result = self.fetch("fixture.nnue", str(self.destination), "--sha256", self.digest, path=path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.destination / "fixture.nnue").read_bytes(), self.payload)
        arguments = log.read_text(encoding="utf-8")
        self.assertIn("--retry 3", arguments)
        self.assertNotIn("--retry-all-errors", arguments)

    def test_a_destination_with_a_backslash_verifies(self) -> None:
        awkward = self.root / "back\\slash"
        result = self.fetch("fixture.nnue", str(awkward), "--sha256", self.digest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((awkward / "fixture.nnue").read_bytes(), self.payload)

    def test_the_table_matches_the_network_manifest(self) -> None:
        script = SCRIPT.read_text(encoding="utf-8")
        table = re.findall(
            r"^\s+(nn-[0-9a-f-]+(?:small)?\.nnue)\)\n\s+recorded=([0-9a-f]{64})\n\s+size=(\d+)",
            script,
            re.MULTILINE,
        )
        self.assertGreaterEqual(len(table), 3)
        manifest = (REPOSITORY / "docs/NETWORKS.md").read_text(encoding="utf-8")
        for name, digest, size in table:
            row = next(line for line in manifest.splitlines() if line.startswith(f"| `{name}` |"))
            self.assertIn(f"`{digest}`", row, name)
            self.assertIn(f"{int(size):,}", row, name)


if __name__ == "__main__":
    unittest.main()
