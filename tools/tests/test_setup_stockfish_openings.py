#!/usr/bin/env python3
"""Tests for the opening-corpus admission checks, over a synthetic pinned corpus.

The real corpus is 8 MB behind a download; every check it goes through is
about bytes against a `CorpusSpec`, so the tests build a small corpus of their
own, pin it the same way, and then tamper with it one property at a time.
`StockfishOpeningAdmissionTest` runs the whole admission end to end over
`file:` URLs, so no test touches the network.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile

import setup_stockfish_openings as openings

LICENSE = b"Creative Commons Legal Code\nCC0 1.0 Universal\n" + b"text\n" * 8


def pgn(entries: int) -> bytes:
    """Build a corpus of `entries` drawn games with the mandatory headers."""
    games = []
    for index in range(entries):
        games.append(
            f'[Event "Synthetic"]\n[Site "?"]\n[Date "2026.09.16"]\n[Round "{index + 1}"]\n'
            '[White "?"]\n[Black "?"]\n[Result "1/2-1/2"]\n\n1. e4 e5 1/2-1/2\n\n'
        )
    return "".join(games).encode("ascii")


def member(name: str) -> zipfile.ZipInfo:
    """A regular-file member: `writestr` alone stamps a mode with no file type,
    which the admission check rejects, and the upstream archive has one."""
    info = zipfile.ZipInfo(name, date_time=(2026, 9, 16, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (0o100644) << 16
    return info


def archive_of(content: bytes, name: str) -> bytes:
    """Zip one regular-file member under `name`, deflated as upstream is."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member(name), content)
    return buffer.getvalue()


def spec_for(content: bytes, archive: bytes, entries: int) -> openings.CorpusSpec:
    """Pin a synthetic corpus exactly as `PINNED_SPEC` pins the real one."""
    return dataclasses.replace(
        openings.PINNED_SPEC,
        corpus_id="synthetic",
        archive_name="book.pgn.zip",
        archive_sha256=hashlib.sha256(archive).hexdigest(),
        archive_bytes=len(archive),
        content_name="book.pgn",
        content_sha256=hashlib.sha256(content).hexdigest(),
        content_bytes=len(content),
        license_sha256=hashlib.sha256(LICENSE).hexdigest(),
        license_bytes=len(LICENSE),
        entries=entries,
    )


class ContentValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.content = pgn(3)
        self.archive = archive_of(self.content, "book.pgn")
        self.spec = spec_for(self.content, self.archive, 3)

    def test_the_pinned_bytes_validate_and_report_their_counts(self) -> None:
        record = openings._validate_content(self.content, self.spec)
        self.assertEqual(record["entries"], 3)
        self.assertEqual(record["draw_result_headers"], 3)
        self.assertEqual(record["mandatory_header_counts"]["White"], 3)
        self.assertEqual((record["fen_headers"], record["setup_headers"]), (0, 0))

    def test_content_that_does_not_match_the_pin_is_refused(self) -> None:
        with self.assertRaisesRegex(openings.CorpusError, "do not match the reviewed pin"):
            openings._validate_content(self.content + b"\n", self.spec)
        swapped = bytearray(self.content)
        swapped[0] ^= 0x20
        with self.assertRaisesRegex(openings.CorpusError, "do not match the reviewed pin"):
            openings._validate_content(bytes(swapped), self.spec)

    def test_a_missing_entry_is_caught_by_the_header_counts(self) -> None:
        content = pgn(2)
        spec = spec_for(content, archive_of(content, "book.pgn"), 3)
        with self.assertRaisesRegex(openings.CorpusError, "header counts differ from 3"):
            openings._validate_content(content, spec)

    def test_a_decisive_result_header_is_refused(self) -> None:
        content = pgn(3).replace(b'[Result "1/2-1/2"]', b'[Result "1-0"]', 1)
        spec = spec_for(content, archive_of(content, "book.pgn"), 3)
        with self.assertRaisesRegex(openings.CorpusError, "2 draw result headers"):
            openings._validate_content(content, spec)

    def test_a_start_position_header_is_refused(self) -> None:
        content = pgn(3).replace(b'[Site "?"]', b'[Site "?"]\n[FEN "8/8/8/8/8/8/8/K6k w - - 0 1"]', 1)
        spec = spec_for(content, archive_of(content, "book.pgn"), 3)
        with self.assertRaisesRegex(openings.CorpusError, "FEN/SetUp headers"):
            openings._validate_content(content, spec)

    def test_non_ascii_and_nul_bytes_are_refused(self) -> None:
        for tampered, message in (
            (pgn(3).replace(b"Synthetic", b"Synth\xc3\xa9tic"), "bounded ASCII"),
            (pgn(3).replace(b"Synthetic", b"Synthet\x00c"), "NUL byte"),
        ):
            spec = spec_for(tampered, archive_of(tampered, "book.pgn"), 3)
            with self.assertRaisesRegex(openings.CorpusError, message):
                openings._validate_content(tampered, spec)


class ArchiveValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.content = pgn(4)
        self.archive = archive_of(self.content, "book.pgn")
        self.spec = spec_for(self.content, self.archive, 4)

    def test_the_sole_member_is_extracted_and_described(self) -> None:
        extracted, record = openings._archive_content(self.archive, self.spec)
        self.assertEqual(extracted, self.content)
        self.assertEqual(record["member"], "book.pgn")
        self.assertEqual(record["members"], 1)
        self.assertEqual(record["uncompressed_bytes"], len(self.content))
        self.assertEqual(record["content"]["entries"], 4)

    def test_an_archive_that_does_not_match_the_pin_is_refused(self) -> None:
        other = archive_of(self.content, "book.pgn")
        spec = dataclasses.replace(self.spec, archive_sha256="0" * 64)
        with self.assertRaisesRegex(openings.CorpusError, "archive bytes do not match"):
            openings._archive_content(other, spec)

    def test_a_second_member_is_refused(self) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(member("book.pgn"), self.content)
            archive.writestr(member("extra.txt"), b"hello")
        data = buffer.getvalue()
        spec = dataclasses.replace(
            self.spec, archive_sha256=hashlib.sha256(data).hexdigest(), archive_bytes=len(data)
        )
        with self.assertRaisesRegex(openings.CorpusError, "has 2 members"):
            openings._archive_content(data, spec)

    def test_a_member_under_the_wrong_name_is_refused(self) -> None:
        data = archive_of(self.content, "other.pgn")
        spec = dataclasses.replace(
            self.spec, archive_sha256=hashlib.sha256(data).hexdigest(), archive_bytes=len(data)
        )
        with self.assertRaisesRegex(openings.CorpusError, "member is 'other.pgn'"):
            openings._archive_content(data, spec)

    def test_a_member_that_expands_past_its_pin_is_refused(self) -> None:
        data = archive_of(self.content + b"\n", "book.pgn")
        spec = dataclasses.replace(
            self.spec, archive_sha256=hashlib.sha256(data).hexdigest(), archive_bytes=len(data)
        )
        with self.assertRaisesRegex(openings.CorpusError, "expands to"):
            openings._archive_content(data, spec)


class AdmissionValidationTest(unittest.TestCase):
    def admitted(self, root: pathlib.Path) -> openings.CorpusSpec:
        """Lay out an admitted corpus by hand, the way `admit` leaves one."""
        content = pgn(5)
        archive = archive_of(content, "book.pgn")
        spec = spec_for(content, archive, 5)
        (root / spec.archive_name).write_bytes(archive)
        (root / spec.content_name).write_bytes(content)
        (root / spec.license_name).write_bytes(LICENSE)
        _, archive_validation = openings._archive_content(archive, spec)
        manifest = {
            "format": openings.FORMAT,
            "corpus": openings._corpus_record(spec),
            "validation": {
                "archive": archive_validation,
                "license": openings._validate_license(LICENSE, spec),
            },
            "admitted_utc": "2026-09-16T00:00:00Z",
        }
        (root / "admission.json").write_text(json.dumps(manifest), encoding="utf-8")
        return spec

    def test_a_consistent_admission_revalidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            spec = self.admitted(root)
            manifest = openings.validate_admission(root, spec)
            self.assertEqual(manifest["format"], openings.FORMAT)

    def test_a_manifest_claiming_a_different_corpus_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            spec = self.admitted(root)
            path = root / "admission.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["corpus"]["revision"] = "0" * 40
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(openings.CorpusError, "wrong format or upstream identity"):
                openings.validate_admission(root, spec)

    def test_a_pgn_that_differs_from_the_archive_member_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            spec = self.admitted(root)
            path = root / spec.content_name
            data = bytearray(path.read_bytes())
            data[-2] = ord("0")
            path.write_bytes(bytes(data))
            with self.assertRaisesRegex(
                openings.CorpusError, "admitted PGN differs from the authenticated archive member"
            ):
                openings.validate_admission(root, spec)

    def test_a_missing_manifest_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            spec = self.admitted(root)
            (root / "admission.json").unlink()
            with self.assertRaisesRegex(openings.CorpusError, "missing or not regular"):
                openings.validate_admission(root, spec)

    def test_an_admission_without_a_bounded_timestamp_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            spec = self.admitted(root)
            path = root / "admission.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["admitted_utc"] = "x" * 65
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(openings.CorpusError, "bounded admission timestamp"):
                openings.validate_admission(root, spec)


class StockfishOpeningAdmissionTest(unittest.TestCase):
    """Exercise pins, structural bounds, publication, and offline verification."""

    def setUp(self) -> None:
        """Create one isolated cache and upstream source directory."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temporary.name)

    def tearDown(self) -> None:
        """Discard only this test's isolated temporary tree."""
        self.temporary.cleanup()

    @staticmethod
    def _digest(data: bytes) -> str:
        """Return the fixture SHA-256 digest."""
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _content(entries: int = 2) -> bytes:
        """Build a tiny start-position PGN with the required header contract."""
        games: list[str] = []
        for index in range(entries):
            games.append(
                "\n".join(
                    (
                        f'[Event "fixture-{index}"]',
                        '[Site "?"]',
                        '[Date "2026.07.20"]',
                        '[Round "1"]',
                        '[White "Stockfish"]',
                        '[Black "Stockfish"]',
                        '[Result "1/2-1/2"]',
                        "",
                        "1. e4 e5 2. Nf3 Nc6 1/2-1/2",
                        "",
                    )
                )
            )
        return "\n".join(games).encode("ascii")

    def _archive(self, member: str, content: bytes, *, extra: bool = False) -> pathlib.Path:
        """Create a deterministic regular-file ZIP fixture."""
        path = self.root / f"source-{len(list(self.root.glob('source-*.zip')))}.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            info = zipfile.ZipInfo(member, date_time=(2026, 7, 20, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, content)
            if extra:
                archive.writestr("extra.txt", b"unexpected")
        return path

    def _spec(
        self,
        archive: pathlib.Path,
        content: bytes,
        license_path: pathlib.Path,
        *,
        entries: int = 2,
        content_name: str = "fixture.pgn",
    ) -> openings.CorpusSpec:
        """Pin one local fixture with the production admission schema."""
        archive_data = archive.read_bytes()
        license_data = license_path.read_bytes()
        return openings.CorpusSpec(
            corpus_id="fixture-openings",
            repository_url="https://example.invalid/books.git",
            revision="1" * 40,
            archive_name="fixture.pgn.zip",
            archive_url=archive.as_uri(),
            archive_sha256=self._digest(archive_data),
            archive_bytes=len(archive_data),
            content_name=content_name,
            content_sha256=self._digest(content),
            content_bytes=len(content),
            license_name="LICENSE",
            license_url=license_path.as_uri(),
            license_sha256=self._digest(license_data),
            license_bytes=len(license_data),
            license_id="CC0-1.0",
            entries=entries,
        )

    def _valid_fixture(self) -> tuple[openings.CorpusSpec, pathlib.Path]:
        """Create a valid two-entry source archive and license."""
        content = self._content()
        archive = self._archive("fixture.pgn", content)
        license_path = self.root / "source-license.txt"
        license_path.write_bytes(
            b"Creative Commons Legal Code\nCC0 1.0 Universal\nfixture\n"
        )
        return self._spec(archive, content, license_path), self.root / "admitted"

    def test_online_admission_and_offline_revalidation_round_trip(self) -> None:
        """Publish only authenticated files and reproduce their manifest offline."""
        spec, target = self._valid_fixture()
        manifest = openings.admit(target, spec)
        self.assertEqual(manifest["format"], openings.FORMAT)
        self.assertEqual(manifest["corpus"]["revision"], "1" * 40)
        self.assertEqual(manifest["validation"]["archive"]["content"]["entries"], 2)
        self.assertEqual(openings.admit(target, spec, offline=True), manifest)
        parsed = json.loads((target / "admission.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed, manifest)

    def test_corruption_fails_closed_and_force_repairs_from_pins(self) -> None:
        """Require explicit force before replacing a corrupt admitted file."""
        spec, target = self._valid_fixture()
        openings.admit(target, spec)
        (target / spec.content_name).write_bytes(b"x" * spec.content_bytes)
        with self.assertRaisesRegex(openings.CorpusError, "authenticated archive member"):
            openings.admit(target, spec)
        repaired = openings.admit(target, spec, force=True)
        self.assertEqual(repaired["corpus"]["content"]["sha256"], spec.content_sha256)

    def test_extra_and_traversal_members_are_rejected(self) -> None:
        """Reject both extra ZIP members and a sole path-traversal member."""
        content = self._content()
        license_path = self.root / "license.txt"
        license_path.write_bytes(b"Creative Commons Legal Code\nCC0 1.0 Universal\n")
        extra = self._archive("fixture.pgn", content, extra=True)
        extra_spec = self._spec(extra, content, license_path)
        with self.assertRaisesRegex(openings.CorpusError, "2 members"):
            openings.admit(self.root / "extra-admission", extra_spec)

        traversal = self._archive("../fixture.pgn", content)
        traversal_spec = self._spec(traversal, content, license_path)
        with self.assertRaisesRegex(openings.CorpusError, "expected 'fixture.pgn'"):
            openings.admit(self.root / "traversal-admission", traversal_spec)

    def test_wrong_entry_count_and_license_pin_are_rejected(self) -> None:
        """Authenticate semantic entry counts and the exact CC0 license bytes."""
        content = self._content()
        archive = self._archive("fixture.pgn", content)
        license_path = self.root / "license-count.txt"
        license_path.write_bytes(b"Creative Commons Legal Code\nCC0 1.0 Universal\n")
        wrong_count = self._spec(archive, content, license_path, entries=3)
        with self.assertRaisesRegex(openings.CorpusError, "header counts"):
            openings.admit(self.root / "count-admission", wrong_count)

        valid = self._spec(archive, content, license_path)
        with self.assertRaisesRegex(openings.CorpusError, "license bytes"):
            openings._validate_license(license_path.read_bytes() + b"x", valid)

    def test_download_declared_size_is_bounded(self) -> None:
        """Reject a source whose declared length exceeds the reviewed byte count."""
        source = self.root / "oversize.bin"
        source.write_bytes(b"12345")
        with self.assertRaisesRegex(openings.CorpusError, "declares 5 bytes, expected 4"):
            openings._download(source.as_uri(), self.root / "staged.bin", 4)

    def test_print_config_is_exact_and_does_not_create_cache(self) -> None:
        """Expose real pins and resolved paths without filesystem mutation."""
        cache = self.root / "unused-cache"
        script = pathlib.Path(openings.__file__).resolve()
        result = subprocess.run(
            [sys.executable, str(script), "--cache", str(cache), "--print-config"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        values = dict(line.split("=", 1) for line in result.stdout.splitlines())
        self.assertEqual(values["revision"], openings.PINNED_SPEC.revision)
        self.assertEqual(values["content_sha256"], openings.PINNED_SPEC.content_sha256)
        self.assertEqual(values["entries"], "34700")
        self.assertFalse(cache.exists())

    def test_offline_missing_cache_reports_failure(self) -> None:
        """Refuse to imply admission when offline inputs do not exist."""
        cache = self.root / "missing-cache"
        script = pathlib.Path(openings.__file__).resolve()
        result = subprocess.run(
            [sys.executable, str(script), "--cache", str(cache), "--offline"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("archive is missing or not a regular file", result.stderr)


if __name__ == "__main__":
    unittest.main()
