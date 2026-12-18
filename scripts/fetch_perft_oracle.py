#!/usr/bin/env python3
"""Admit the official Stockfish 17 Linux x86-64 binary for CI perft only.

The release archive is pinned by size and SHA-256 before any member is read.
Only its named regular executable is installed; no archive paths are extracted.
Stockfish is GPL-3.0: upstream source, licence and release provenance are at
https://github.com/official-stockfish/Stockfish/releases/tag/sf_17 (e0bfc4b).
This test oracle is downloaded separately, never included in Janus packages.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import pathlib
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request

URL = (
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_17/stockfish-ubuntu-x86-64.tar"
)
ARCHIVE_BYTES = 79_943_680
ARCHIVE_SHA256 = "b2d3984eefddd03fbbc3767d03f28c358970570487d952d698eda670f5016c20"
MEMBER = "stockfish/stockfish-ubuntu-x86-64"


def install(data: bytes, destination: pathlib.Path) -> str:
    """Authenticate bounded archive bytes and atomically install its executable.

    Return the executable's SHA-256. Admission or I/O failures preserve any
    previously installed file; archive links and duplicate members are refused.
    """
    if len(data) != ARCHIVE_BYTES or hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Stockfish archive size or SHA-256 differs from the reviewed pin")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        members = [member for member in archive.getmembers() if member.name == MEMBER]
        if len(members) != 1 or not members[0].isfile():
            raise ValueError("Stockfish executable must be exactly one regular archive member")
        member = members[0]
        if not 0 < member.size <= ARCHIVE_BYTES:
            raise ValueError("Stockfish executable has an invalid size")
        with archive.extractfile(member) as source:
            binary = source.read(member.size + 1)
        if len(binary) != member.size:
            raise ValueError("Stockfish executable is truncated")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="perft-oracle-", dir=destination.parent) as temporary:
        staged = pathlib.Path(temporary) / "stockfish"
        staged.write_bytes(binary)
        staged.chmod(0o755)
        staged.replace(destination)
    return hashlib.sha256(binary).hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Fetch or reuse a local archive; refuse errors with status 2 and no execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=pathlib.Path)
    parser.add_argument("--archive", type=pathlib.Path, help="verify a previously downloaded archive")
    arguments = parser.parse_args(argv)
    try:
        if arguments.archive is not None:
            with arguments.archive.open("rb") as source:
                data = source.read(ARCHIVE_BYTES + 1)
        else:
            with urllib.request.urlopen(URL, timeout=30) as source:
                data = source.read(ARCHIVE_BYTES + 1)
        digest = install(data, arguments.destination)
    except (OSError, ValueError, tarfile.TarError, urllib.error.URLError) as error:
        print(f"perft oracle: {error}", file=sys.stderr)
        return 2
    print(f"Stockfish 17 archive SHA-256 {ARCHIVE_SHA256}; executable SHA-256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
