#!/usr/bin/env python3
"""Streaming file digests and canonical JSON bytes shared by the artifact tools."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
from collections.abc import Callable
from typing import BinaryIO, TextIO


def sha256_file(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    """Return the lowercase SHA-256 hex digest of ``path``, read ``chunk`` bytes at a time.

    Raises ``OSError`` when the file cannot be opened or read; callers translate
    it into their own error type.
    """
    with path.open("rb") as source:
        return sha256_stream(source, chunk)


def sha256_stream(source: BinaryIO, chunk: int = 1 << 20) -> str:
    """Hash an open stream from its current offset without taking ownership."""
    digest = hashlib.sha256()
    while block := source.read(chunk):
        digest.update(block)
    return digest.hexdigest()


def canonical_bytes(
    value: object, *, newline: bool = False, allow_nan: bool = False,
) -> bytes:
    """Encode sorted, ASCII-escaped compact JSON for stable artifact identity.

    The newline and non-finite number options retain existing artifact formats.
    New callers use strict JSON by default.
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=allow_nan)
    if newline:
        encoded += "\n"
    return encoded.encode("utf-8")


def write_atomic(path: pathlib.Path, render: Callable[[TextIO], object]) -> None:
    """Render and fsync a private text file before replacing its destination.

    The temporary file lives beside the destination so the rename is atomic.
    A failed render or replacement leaves the destination intact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = pathlib.Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            render(output)
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_atomic(path: pathlib.Path, value: object, *, allow_nan: bool = False) -> None:
    """Write indented JSON with sorted keys and a final newline atomically."""
    def render(output: TextIO) -> None:
        json.dump(value, output, indent=2, sort_keys=True, allow_nan=allow_nan)
        output.write("\n")

    write_atomic(path, render)
