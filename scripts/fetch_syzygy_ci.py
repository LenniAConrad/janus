#!/usr/bin/env python3
"""Fetch the checksum-pinned Syzygy CI subset, never bundled in Janus releases.

All three-man materials plus KQvKQ, KPvKP and KPPvK cover pawn promotion,
four-man captures and en passant.
Files come from the Lichess standard WDL/DTZ mirror; each pin was independently
matched to the existing local Syzygy set. No generator/prober source is bundled.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import tempfile
import urllib.error
import urllib.request

BASE_URL = "https://tablebase.lichess.ovh/tables/standard/"
# Exact lengths and SHA-256 values, reviewed on 2026-10-13 and 2026-12-11.
PINS = {
    "KBvK.rtbw": (80, "bc0d8ab3560de9038460f0e8f61e3b7efd3e3d0327d19ae0387c0da7ddeb244d"),
    "KBvK.rtbz": (80, "6246c8a5c643eec9d4758d55ed843e31cc28a9b82a6f630c1c950d8b7755975b"),
    "KNvK.rtbw": (80, "9d3518b12df3d2006441df758bce31e961346e70a11920aaad75c647003bb6e7"),
    "KNvK.rtbz": (80, "0e49a0f2810a131c32fc14872e83044aa9810ce2c86df071851512077291fc25"),
    "KPvK.rtbw": (7824, "02fd2bdcd92821c869458f019f63524def1c9e7a2862ca8d2b16dc7712b16183"),
    "KPvK.rtbz": (4176, "ad01af2076183c90ccee662ca6c5d74da3222ff1fee47c01b5d4e56ed01938de"),
    "KQvK.rtbw": (272, "517667dff787162dbb1ed9d5d6484d30ee854e686ee0675c08d99ecf045d2d50"),
    "KQvK.rtbz": (5392, "71ea9444fa5bd42897d781a0c356975ea6f23e0f65a4254e470897031c161c8c"),
    "KRvK.rtbw": (208, "386fbde73308e49a4207836922c68b30b664e83c5a37f7fa37305a15cd16f2f1"),
    "KRvK.rtbz": (7632, "cab59f42e75c2a25da3939231850a79fa838593fff5c28d7772da92062ed965a"),
    "KQvKQ.rtbw": (16528, "571a85d86e635e48567997ea648fd1e90dde39c9b413b2fe968f5e7faeacfbb0"),
    "KQvKQ.rtbz": (6736, "98327247ba50c403199faec4df4a5f21e333c5c51b6ea2649ef9fd71264f8344"),
    "KPvKP.rtbw": (245328, "6d21860e47a91d00841ccf63a657dc09b78f602e0ec005f925470e2449e1ae05"),
    "KPvKP.rtbz": (54480, "2967707c971ec847c5ef3fe6f1934166aeb10c8cc151a1ae9d7c922c5aed1fc3"),
    "KPPvK.rtbw": (25104, "55aa91c460bc5eea322b8a6cde4f94d2e0a244b6fc14f6aca17e6ccfb2e56ef6"),
    "KPPvK.rtbz": (8656, "a56cb0a0fd1baa54a47f14b383a8bb0e74051832fbd7f12a0a47f09e5e68b370"),
}


def authenticate(name: str, data: bytes) -> None:
    """Refuse a truncated, oversized or changed fixture before publication."""
    size, digest = PINS[name]
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: size or SHA-256 differs from the reviewed pin")


def fetch(destination: pathlib.Path, source_directory: pathlib.Path | None = None) -> None:
    """Authenticate the complete subset before atomically replacing each file.

    Valid cached files avoid network reads but are always rehashed. Network and
    admission failures leave existing fixtures untouched; an I/O failure during
    publication may leave a partial set and must be retried before testing.
    A supplied source directory admits local files only, without network fallback.
    """
    admitted = {}
    for name, (size, _) in PINS.items():
        target = destination / name
        data = None
        if target.is_file() and not target.is_symlink():
            with target.open("rb") as source:
                cached = source.read(size + 1)
            try:
                authenticate(name, cached)
                data = cached
            except ValueError:
                pass
        if data is None:
            if source_directory is not None:
                with (source_directory / name).open("rb") as source:
                    data = source.read(size + 1)
            else:
                category = "wdl" if name.endswith(".rtbw") else "dtz"
                url = f"{BASE_URL}3-4-5-{category}/{name}"
                with urllib.request.urlopen(url, timeout=30) as source:
                    data = source.read(size + 1)
            authenticate(name, data)
        admitted[name] = data

    destination.mkdir(parents=True, exist_ok=True)
    for name, data in admitted.items():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination, delete=False) as output:
                temporary = pathlib.Path(output.name)
                output.write(data)
                output.flush()
            temporary.replace(destination / name)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f"{name}: {len(data)} bytes SHA-256 {PINS[name][1]} verified")


def main(argv: list[str] | None = None) -> int:
    """Return 2 on download, integrity or filesystem failure; never continue tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=pathlib.Path, required=True)
    parser.add_argument("--source-dir", type=pathlib.Path,
                        help="authenticate local fixtures only; do not download missing files")
    args = parser.parse_args(argv)
    try:
        fetch(args.destination, args.source_dir)
    except (OSError, ValueError, urllib.error.URLError) as error:
        print(f"Syzygy fixture admission failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
