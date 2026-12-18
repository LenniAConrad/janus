#!/usr/bin/env python3
"""Offline regressions for Syzygy fixture admission and cache validation."""

from __future__ import annotations

import contextlib
import hashlib
import io
import pathlib
import tempfile
import unittest
from unittest import mock

import fetch_syzygy_ci as fixtures


class FixtureTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name) / "tables"
        self.data = {"KPvK.rtbw": b"pawn wdl", "KPvK.rtbz": b"pawn dtz"}
        pins = {name: (len(data), hashlib.sha256(data).hexdigest())
                for name, data in self.data.items()}
        patch = mock.patch.object(fixtures, "PINS", pins)
        patch.start()
        self.addCleanup(patch.stop)

    def download(self, url: str, timeout: int) -> io.BytesIO:
        self.assertEqual(timeout, 30)
        name = url.rsplit("/", 1)[1]
        category = "wdl" if name.endswith(".rtbw") else "dtz"
        self.assertEqual(url, f"{fixtures.BASE_URL}3-4-5-{category}/{name}")
        return io.BytesIO(self.data[name])

    def run_fetch(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            fixtures.fetch(self.root)

    def test_downloads_exact_authenticated_subset_then_rehashes_cache(self) -> None:
        with mock.patch.object(fixtures.urllib.request, "urlopen", side_effect=self.download) as get:
            self.run_fetch()
            self.assertEqual(get.call_count, 2)
            get.reset_mock()
            self.run_fetch()
            get.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, self.data)

    def test_bad_size_and_hash_are_refused(self) -> None:
        good = self.data["KPvK.rtbw"]
        for data in (good[:-1], good + b"x", b"x" * len(good)):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "reviewed pin"):
                fixtures.authenticate("KPvK.rtbw", data)

    def test_source_directory_is_authenticated_without_network_fallback(self) -> None:
        source = self.root.parent / "source"
        source.mkdir()
        for name, data in self.data.items():
            (source / name).write_bytes(data)
        with mock.patch.object(fixtures.urllib.request, "urlopen") as get:
            with contextlib.redirect_stdout(io.StringIO()):
                fixtures.fetch(self.root, source)
            get.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, self.data)
        for corrupt in (True, False):
            bad_destination = self.root.parent / str(corrupt)
            target = source / "KPvK.rtbz"
            if corrupt:
                target.write_bytes(b"wrong")
            else:
                target.unlink()
            with mock.patch.object(fixtures.urllib.request, "urlopen") as get:
                with self.assertRaises((OSError, ValueError)):
                    fixtures.fetch(bad_destination, source)
                get.assert_not_called()
            self.assertFalse(bad_destination.exists())

    def test_network_reads_are_bounded(self) -> None:
        streams = []
        def source(url: str, timeout: int):
            response = mock.MagicMock()
            response.__enter__.return_value.read.return_value = self.download(url, timeout).read()
            streams.append(response)
            return response
        with mock.patch.object(fixtures.urllib.request, "urlopen", side_effect=source):
            self.run_fetch()
        for response, data in zip(streams, self.data.values()):
            response.__enter__.return_value.read.assert_called_once_with(len(data) + 1)

    def test_last_file_integrity_failure_preserves_entire_previous_set(self) -> None:
        self.root.mkdir()
        for name in self.data:
            (self.root / name).write_bytes(b"previous")
        self.data["KPvK.rtbz"] = b"corrupt"
        with mock.patch.object(fixtures.urllib.request, "urlopen", side_effect=self.download):
            with self.assertRaisesRegex(ValueError, "KPvK.rtbz"):
                self.run_fetch()
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()},
                         {name: b"previous" for name in self.data})

    def test_symlink_cache_is_replaced_without_writing_its_target(self) -> None:
        self.root.mkdir()
        outside = self.root.parent / "owner-file"
        outside.write_bytes(self.data["KPvK.rtbw"])
        (self.root / "KPvK.rtbw").symlink_to(outside)
        with mock.patch.object(fixtures.urllib.request, "urlopen", side_effect=self.download) as get:
            self.run_fetch()
            self.assertEqual(get.call_count, 2)
        self.assertFalse((self.root / "KPvK.rtbw").is_symlink())
        self.assertEqual(outside.read_bytes(), self.data["KPvK.rtbw"])

    def test_publish_failure_cleans_temporary_files(self) -> None:
        with mock.patch.object(fixtures.urllib.request, "urlopen", side_effect=self.download):
            with mock.patch.object(pathlib.Path, "replace", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    self.run_fetch()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cli_failure_exits_two_and_names_the_problem(self) -> None:
        errors = io.StringIO()
        with mock.patch.object(fixtures.urllib.request, "urlopen", side_effect=OSError("offline")):
            with contextlib.redirect_stderr(errors):
                self.assertEqual(fixtures.main(["--destination", str(self.root)]), 2)
        self.assertIn("offline", errors.getvalue())
        self.assertFalse(self.root.exists())


class PinsTest(unittest.TestCase):
    def test_only_the_reviewed_material_closure_is_fetched(self) -> None:
        self.assertEqual(set(fixtures.PINS),
                         {f"{material}.{suffix}" for material in
                          ("KBvK", "KNvK", "KPvK", "KQvK", "KRvK", "KQvKQ", "KPvKP", "KPPvK")
                          for suffix in ("rtbw", "rtbz")})
        self.assertEqual(sum(size for size, _ in fixtures.PINS.values()), 382_656)
        for size, digest in fixtures.PINS.values():
            self.assertGreater(size, 0)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
