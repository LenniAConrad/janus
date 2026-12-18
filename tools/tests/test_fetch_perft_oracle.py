#!/usr/bin/env python3
"""Offline tests of oracle authentication, bounded reads and safe publication."""

from __future__ import annotations

import contextlib
import hashlib
import io
import pathlib
import tarfile
import tempfile
import unittest
from unittest import mock

import fetch_perft_oracle as oracle


class OracleTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name)
        self.destination = self.root / "bin/stockfish"

    def archive(self, entries: list[tuple[str, bytes | None]]) -> bytes:
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for name, content in entries:
                member = tarfile.TarInfo(name)
                if content is None:
                    member.type = tarfile.SYMTYPE
                    member.linkname = "/etc/passwd"
                    archive.addfile(member)
                else:
                    member.size = len(content)
                    archive.addfile(member, io.BytesIO(content))
        return stream.getvalue()

    def pin(self, data: bytes) -> None:
        for name, value in (
            ("ARCHIVE_BYTES", len(data)),
            ("ARCHIVE_SHA256", hashlib.sha256(data).hexdigest()),
        ):
            patch = mock.patch.object(oracle, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_valid_archive_installs_only_the_named_executable(self) -> None:
        binary = b"synthetic executable"
        data = self.archive([(oracle.MEMBER, binary), ("../../escape", b"unrelated")])
        self.pin(data)
        digest = oracle.install(data, self.destination)
        self.assertEqual(self.destination.read_bytes(), binary)
        self.assertEqual(digest, hashlib.sha256(binary).hexdigest())
        self.assertEqual(self.destination.stat().st_mode & 0o777, 0o755)
        self.assertEqual(list(self.destination.parent.iterdir()), [self.destination])
        self.assertFalse((self.root / "escape").exists())

    def test_corrupt_truncated_and_oversized_archives_preserve_previous_binary(self) -> None:
        data = self.archive([(oracle.MEMBER, b"valid")])
        self.pin(data)
        self.destination.parent.mkdir()
        self.destination.write_bytes(b"previous")
        corrupt = bytes([data[0] ^ 1]) + data[1:]
        for bad in (corrupt, data[:-1], data + b"extra"):
            with self.subTest(size=len(bad)), self.assertRaisesRegex(ValueError, "reviewed pin"):
                oracle.install(bad, self.destination)
            self.assertEqual(self.destination.read_bytes(), b"previous")

    def test_missing_duplicate_linked_and_empty_executables_are_refused(self) -> None:
        for entries in (
            [("other", b"file")],
            [(oracle.MEMBER, b"one"), (oracle.MEMBER, b"two")],
            [(oracle.MEMBER, None)],
            [(oracle.MEMBER, b"")],
        ):
            with self.subTest(entries=entries):
                data = self.archive(entries)
                self.pin(data)
                with self.assertRaises(ValueError):
                    oracle.install(data, self.destination)
                self.assertFalse(self.destination.exists())

    def test_network_read_is_bounded_and_the_fixed_url_is_used(self) -> None:
        data = self.archive([(oracle.MEMBER, b"test")])
        self.pin(data)
        source = mock.MagicMock()
        source.__enter__.return_value.read.return_value = data
        with mock.patch.object(oracle.urllib.request, "urlopen", return_value=source) as fetch:
            with contextlib.redirect_stdout(io.StringIO()):
                result = oracle.main(["--destination", str(self.destination)])
        self.assertEqual(result, 0)
        fetch.assert_called_once_with(oracle.URL, timeout=30)
        source.__enter__.return_value.read.assert_called_once_with(len(data) + 1)

    def test_network_failure_is_a_nonzero_admission_failure(self) -> None:
        with mock.patch.object(oracle.urllib.request, "urlopen", side_effect=OSError("offline")):
            with contextlib.redirect_stderr(io.StringIO()) as error:
                result = oracle.main(["--destination", str(self.destination)])
        self.assertEqual(result, 2)
        self.assertIn("offline", error.getvalue())
        self.assertFalse(self.destination.exists())

    def test_local_archive_is_verified_without_network_access(self) -> None:
        data = self.archive([(oracle.MEMBER, b"test")])
        self.pin(data)
        path = self.root / "cached.tar"
        path.write_bytes(data)
        with mock.patch.object(oracle.urllib.request, "urlopen") as fetch:
            with contextlib.redirect_stdout(io.StringIO()):
                result = oracle.main(["--destination", str(self.destination), "--archive", str(path)])
        self.assertEqual(result, 0)
        fetch.assert_not_called()
        path.write_bytes(data + b"extra")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(oracle.main([
                "--destination", str(self.destination), "--archive", str(path)
            ]), 2)
        self.assertEqual(self.destination.read_bytes(), b"test")


if __name__ == "__main__":
    unittest.main()
