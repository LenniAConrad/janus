#!/usr/bin/env python3
"""Fetch and fail-closed admit Janus's pinned official Stockfish opening book."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pathlib
import stat
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone


FORMAT = "janus-opening-corpus-admission-v1"
DEFAULT_CORPUS_ID = "official-stockfish-8moves-v3"
MANDATORY_HEADERS = ("Event", "Site", "Date", "Round", "White", "Black", "Result")
MAX_MANIFEST_BYTES = 64 * 1024
DOWNLOAD_CHUNK_BYTES = 64 * 1024


class CorpusError(RuntimeError):
    """Report a bounded admission or revalidation failure."""


@dataclass(frozen=True)
class CorpusSpec:
    """Describe every immutable upstream byte and structural corpus invariant."""

    corpus_id: str
    repository_url: str
    revision: str
    archive_name: str
    archive_url: str
    archive_sha256: str
    archive_bytes: int
    content_name: str
    content_sha256: str
    content_bytes: int
    license_name: str
    license_url: str
    license_sha256: str
    license_bytes: int
    license_id: str
    entries: int


PINNED_SPEC = CorpusSpec(
    corpus_id=DEFAULT_CORPUS_ID,
    repository_url="https://github.com/official-stockfish/books.git",
    revision="65815ccdbc7727cd4f6aee252ba8f67fb740e92f",
    archive_name="8moves_v3.pgn.zip",
    archive_url=(
        "https://raw.githubusercontent.com/official-stockfish/books/"
        "65815ccdbc7727cd4f6aee252ba8f67fb740e92f/8moves_v3.pgn.zip"
    ),
    archive_sha256="7e1e9dd118b4bb97d8a8b5b8a790c86e21f8509d59a27d2883767d94477be02e",
    archive_bytes=807_558,
    content_name="8moves_v3.pgn",
    content_sha256="5835239f88cc2c7511b177c32392a69f3ede21819cf0616f80a7f907cd21d17e",
    content_bytes=8_037_438,
    license_name="LICENSE",
    license_url=(
        "https://raw.githubusercontent.com/official-stockfish/books/"
        "65815ccdbc7727cd4f6aee252ba8f67fb740e92f/LICENSE"
    ),
    license_sha256="a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499",
    license_bytes=7_048,
    license_id="CC0-1.0",
    entries=34_700,
)


def _sha256(data: bytes) -> str:
    """Return the lowercase SHA-256 digest of one bounded byte string."""
    return hashlib.sha256(data).hexdigest()


def _read_bounded(path: pathlib.Path, expected_bytes: int, label: str) -> bytes:
    """Read one regular non-symlink file with an exact byte bound."""
    if path.is_symlink() or not path.is_file():
        raise CorpusError(f"{label} is missing or not a regular file: {path}")
    try:
        size = path.stat().st_size
    except OSError as error:
        raise CorpusError(f"cannot stat {label} {path}: {error}") from error
    if size != expected_bytes:
        raise CorpusError(f"{label} has {size} bytes, expected {expected_bytes}: {path}")
    try:
        with path.open("rb") as source:
            data = source.read(expected_bytes + 1)
    except OSError as error:
        raise CorpusError(f"cannot read {label} {path}: {error}") from error
    if len(data) != expected_bytes:
        raise CorpusError(f"{label} changed while being read: {path}")
    return data


def _validate_content(data: bytes, spec: CorpusSpec) -> dict[str, object]:
    """Authenticate PGN bytes and count the headers required for every entry."""
    if len(data) != spec.content_bytes or _sha256(data) != spec.content_sha256:
        raise CorpusError("extracted PGN bytes do not match the reviewed pin")
    if b"\x00" in data:
        raise CorpusError("extracted PGN contains a NUL byte")
    try:
        lines = data.decode("ascii").splitlines()
    except UnicodeDecodeError as error:
        raise CorpusError("extracted PGN is not bounded ASCII text") from error
    header_counts = {
        name: sum(line.startswith(f"[{name} ") for line in lines)
        for name in MANDATORY_HEADERS
    }
    wrong = {name: count for name, count in header_counts.items() if count != spec.entries}
    if wrong:
        raise CorpusError(
            f"extracted PGN header counts differ from {spec.entries}: {wrong}"
        )
    draw_results = sum(line == '[Result "1/2-1/2"]' for line in lines)
    if draw_results != spec.entries:
        raise CorpusError(
            f"extracted PGN has {draw_results} draw result headers, expected {spec.entries}"
        )
    fen_headers = sum(line.startswith("[FEN ") for line in lines)
    setup_headers = sum(line.startswith("[SetUp ") for line in lines)
    if fen_headers or setup_headers:
        raise CorpusError("reviewed start-position corpus unexpectedly contains FEN/SetUp headers")
    return {
        "entries": spec.entries,
        "mandatory_header_counts": header_counts,
        "draw_result_headers": draw_results,
        "fen_headers": fen_headers,
        "setup_headers": setup_headers,
        "text_encoding": "ASCII",
    }


def _validate_license(data: bytes, spec: CorpusSpec) -> dict[str, object]:
    """Authenticate the pinned repository license and its declared identifier."""
    if len(data) != spec.license_bytes or _sha256(data) != spec.license_sha256:
        raise CorpusError("license bytes do not match the reviewed pin")
    if not data.startswith(b"Creative Commons Legal Code\n") or b"CC0 1.0 Universal" not in data:
        raise CorpusError("pinned license does not contain the reviewed CC0 identity")
    return {"id": spec.license_id, "identity_text": "CC0 1.0 Universal"}


def _archive_content(data: bytes, spec: CorpusSpec) -> tuple[bytes, dict[str, object]]:
    """Authenticate and extract the sole regular PGN member from a bounded ZIP."""
    if len(data) != spec.archive_bytes or _sha256(data) != spec.archive_sha256:
        raise CorpusError("opening archive bytes do not match the reviewed pin")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) != 1:
                raise CorpusError(f"opening archive has {len(members)} members, expected one")
            member = members[0]
            if member.filename != spec.content_name or member.is_dir():
                raise CorpusError(
                    f"opening archive member is {member.filename!r}, expected {spec.content_name!r}"
                )
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode) or (mode and not stat.S_ISREG(mode)):
                raise CorpusError("opening archive member is not a regular file")
            if member.flag_bits & 0x1:
                raise CorpusError("opening archive member is encrypted")
            if member.file_size != spec.content_bytes:
                raise CorpusError(
                    f"opening archive expands to {member.file_size} bytes, "
                    f"expected {spec.content_bytes}"
                )
            if member.compress_size > spec.archive_bytes:
                raise CorpusError("opening archive member has an invalid compressed size")
            with archive.open(member, "r") as source:
                content = source.read(spec.content_bytes + 1)
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise CorpusError(f"cannot read reviewed opening archive: {error}") from error
    if len(content) != spec.content_bytes:
        raise CorpusError("opening archive exceeded or missed its decompression bound")
    validation = _validate_content(content, spec)
    return content, {
        "member": member.filename,
        "members": 1,
        "compressed_bytes": member.compress_size,
        "uncompressed_bytes": member.file_size,
        "content": validation,
    }


def _download(url: str, destination: pathlib.Path, expected_bytes: int) -> bytes:
    """Download one URL into a staged file without exceeding its reviewed size."""
    request = urllib.request.Request(url, headers={"User-Agent": "Janus-corpus-admission/1"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            declared = response.headers.get("Content-Length")
            if declared is not None:
                try:
                    declared_bytes = int(declared)
                except ValueError as error:
                    raise CorpusError(f"download has invalid Content-Length: {url}") from error
                if declared_bytes != expected_bytes:
                    raise CorpusError(
                        f"download declares {declared_bytes} bytes, expected {expected_bytes}: {url}"
                    )
            total = 0
            digest = hashlib.sha256()
            with destination.open("xb") as output:
                while True:
                    block = response.read(min(DOWNLOAD_CHUNK_BYTES, expected_bytes + 1 - total))
                    if not block:
                        break
                    total += len(block)
                    if total > expected_bytes:
                        raise CorpusError(f"download exceeds {expected_bytes} bytes: {url}")
                    digest.update(block)
                    output.write(block)
    except CorpusError:
        raise
    except (OSError, urllib.error.URLError) as error:
        raise CorpusError(f"cannot download {url}: {error}") from error
    if total != expected_bytes:
        raise CorpusError(f"download has {total} bytes, expected {expected_bytes}: {url}")
    data = _read_bounded(destination, expected_bytes, "staged download")
    if digest.hexdigest() != _sha256(data):
        raise CorpusError(f"download changed while being staged: {url}")
    return data


def _corpus_record(spec: CorpusSpec) -> dict[str, object]:
    """Build the immutable upstream identity recorded in every admission."""
    return {
        "id": spec.corpus_id,
        "repository_url": spec.repository_url,
        "revision": spec.revision,
        "archive": {
            "name": spec.archive_name,
            "url": spec.archive_url,
            "bytes": spec.archive_bytes,
            "sha256": spec.archive_sha256,
        },
        "content": {
            "name": spec.content_name,
            "bytes": spec.content_bytes,
            "sha256": spec.content_sha256,
        },
        "license": {
            "name": spec.license_name,
            "url": spec.license_url,
            "bytes": spec.license_bytes,
            "sha256": spec.license_sha256,
            "id": spec.license_id,
        },
    }


def _manifest(
    spec: CorpusSpec,
    archive_validation: dict[str, object],
    license_validation: dict[str, object],
) -> dict[str, object]:
    """Create one versioned machine-readable admission record."""
    return {
        "format": FORMAT,
        "admitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": _corpus_record(spec),
        "validation": {
            "archive": archive_validation,
            "license": license_validation,
        },
        "claim_limit": (
            "opening input only; admission supplies no engine strength, rating, "
            "compatibility, or independence claim"
        ),
    }


def _write_json(path: pathlib.Path, value: dict[str, object]) -> None:
    """Write one staged canonical human-readable JSON document."""
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, indent=2, sort_keys=True)
        output.write("\n")


def _load_manifest(path: pathlib.Path) -> dict[str, object]:
    """Read one bounded admission manifest without following a file symlink."""
    if path.is_symlink() or not path.is_file():
        raise CorpusError(f"admission manifest is missing or not regular: {path}")
    size = path.stat().st_size
    if size < 1 or size > MAX_MANIFEST_BYTES:
        raise CorpusError(f"admission manifest has invalid size {size}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CorpusError(f"cannot read admission manifest {path}: {error}") from error
    if not isinstance(value, dict):
        raise CorpusError(f"admission manifest is not a JSON object: {path}")
    return value


def validate_admission(root: pathlib.Path, spec: CorpusSpec = PINNED_SPEC) -> dict[str, object]:
    """Re-hash every admitted input and authenticate its machine-readable record."""
    archive_data = _read_bounded(root / spec.archive_name, spec.archive_bytes, "archive")
    extracted, archive_validation = _archive_content(archive_data, spec)
    content = _read_bounded(root / spec.content_name, spec.content_bytes, "PGN")
    if content != extracted:
        raise CorpusError("admitted PGN differs from the authenticated archive member")
    license_data = _read_bounded(root / spec.license_name, spec.license_bytes, "license")
    license_validation = _validate_license(license_data, spec)
    manifest = _load_manifest(root / "admission.json")
    if manifest.get("format") != FORMAT or manifest.get("corpus") != _corpus_record(spec):
        raise CorpusError("admission manifest has the wrong format or upstream identity")
    expected_validation = {
        "archive": archive_validation,
        "license": license_validation,
    }
    if manifest.get("validation") != expected_validation:
        raise CorpusError("admission manifest validation record differs from revalidation")
    admitted_utc = manifest.get("admitted_utc")
    if not isinstance(admitted_utc, str) or len(admitted_utc) > 64:
        raise CorpusError("admission manifest lacks a bounded admission timestamp")
    return manifest


def admit(
    root: pathlib.Path,
    spec: CorpusSpec = PINNED_SPEC,
    *,
    offline: bool = False,
    force: bool = False,
) -> dict[str, object]:
    """Admit or revalidate one corpus, publishing its manifest only after all gates."""
    if root.is_symlink():
        raise CorpusError(f"corpus root must not be a symlink: {root}")
    expected = (
        root / spec.archive_name,
        root / spec.content_name,
        root / spec.license_name,
        root / "admission.json",
    )
    present = [path for path in expected if path.exists() or path.is_symlink()]
    if present and not force:
        return validate_admission(root, spec)
    if offline:
        if force:
            raise CorpusError("--offline and --force cannot be combined")
        return validate_admission(root, spec)

    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{root.name}.stage-", dir=root.parent) as raw_stage:
        stage = pathlib.Path(raw_stage)
        archive_path = stage / spec.archive_name
        license_path = stage / spec.license_name
        archive_data = _download(spec.archive_url, archive_path, spec.archive_bytes)
        content, archive_validation = _archive_content(archive_data, spec)
        license_data = _download(spec.license_url, license_path, spec.license_bytes)
        license_validation = _validate_license(license_data, spec)
        content_path = stage / spec.content_name
        with content_path.open("xb") as output:
            output.write(content)
        manifest = _manifest(spec, archive_validation, license_validation)
        _write_json(stage / "admission.json", manifest)
        validate_admission(stage, spec)

        root.mkdir(parents=True, exist_ok=True)
        for name in (spec.archive_name, spec.content_name, spec.license_name, "admission.json"):
            destination = root / name
            if destination.is_symlink():
                raise CorpusError(f"refusing to replace symlinked corpus file: {destination}")
            os.replace(stage / name, destination)
            destination.chmod(0o600)
    return validate_admission(root, spec)


def _parser(default_cache: pathlib.Path) -> argparse.ArgumentParser:
    """Construct the bounded command-line interface."""
    parser = argparse.ArgumentParser(
        description="Fetch and admit Janus's pinned official Stockfish opening corpus."
    )
    parser.add_argument(
        "--cache",
        type=pathlib.Path,
        default=default_cache,
        help="ignored opponent cache root (default: %(default)s)",
    )
    parser.add_argument("--offline", action="store_true", help="forbid downloads")
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace reviewed corpus files after staged online validation",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print pins and resolved paths without changing state",
    )
    return parser


def main(arguments: list[str] | None = None) -> int:
    """Run corpus configuration, online admission, or offline revalidation."""
    janus_root = pathlib.Path(__file__).resolve().parents[1]
    parser = _parser(janus_root / "dump" / "opponents")
    args = parser.parse_args(arguments)
    cache = args.cache.expanduser().absolute()
    root = cache / "books" / PINNED_SPEC.corpus_id
    if args.print_config:
        values = {
            "corpus_id": PINNED_SPEC.corpus_id,
            "revision": PINNED_SPEC.revision,
            "archive_url": PINNED_SPEC.archive_url,
            "archive_sha256": PINNED_SPEC.archive_sha256,
            "content_sha256": PINNED_SPEC.content_sha256,
            "license_id": PINNED_SPEC.license_id,
            "license_sha256": PINNED_SPEC.license_sha256,
            "entries": PINNED_SPEC.entries,
            "corpus_root": root,
            "pgn": root / PINNED_SPEC.content_name,
            "manifest": root / "admission.json",
        }
        for key, value in values.items():
            print(f"{key}={value}")
        return 0
    try:
        admit(root, offline=args.offline, force=args.force)
    except CorpusError as error:
        print(f"setup_stockfish_openings.py: {error}", file=sys.stderr)
        return 2
    print(f"Opening corpus admitted: {PINNED_SPEC.corpus_id}")
    print(f"PGN: {root / PINNED_SPEC.content_name}")
    print(f"Manifest: {root / 'admission.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
