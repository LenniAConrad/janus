#!/usr/bin/env python3
"""Pack release binaries into reproducible archives and a `SHA256SUMS.txt`.

The 2026-08-06 and 2026-09-09 release archives were made by hand: tar entries
owned by the builder's account, wall-clock modification times, and no script in
the tree that could make them again. This packs each built binary with the
exported tree's licence and documents into one archive per platform and CPU
tier, and fixes every byte by its inputs: entries in a fixed order, owned by
0:0, stamped with midnight UTC of the release date, gzip without a stored name
or time, zip entries with a fixed date. Packing the same inputs twice gives
byte-identical archives and an identical `SHA256SUMS.txt`, which
`sha256sum -c SHA256SUMS.txt` verifies.

That holds for one deflate implementation. The archives are compressed by
Python's `zlib` module at level 9, and another implementation, such as zlib-ng
(which some distributions install as their zlib and some Python builds
bundle), compresses the same bytes differently, so two hosts give the same
archives only when they share it. The command line names it on standard error
(`zlib.ZLIB_RUNTIME_VERSION`), and `scripts/test_package_release.py` pins the
digests of a fixed input for each version they were measured with
(JAN-REVIEW-22). The uncompressed tar stream depends on Python's `tarfile`
alone.

Each `NAME=PATH` argument pairs a platform name with a built binary. `NAME` is
`<os>-<arch>` or `<os>-<arch>-<tier>`: the OS is `linux`, `macos` or `windows`,
the architecture `x86_64` or `aarch64`, and the tier one of
`scripts/backend_tier.sh`'s names. A binary whose header does not match its OS
(ELF, Mach-O, PE) or whose machine type does not match its architecture (ELF
`e_machine`, PE `Machine`, Mach-O `cputype`, every slice of a universal binary
checked) is refused, so two swapped paths cannot ship under each other's
names, and an exported tree whose README names another release date than
`--date` is refused too. Windows binaries go into a `.zip` as `janus.exe`, the others into
a `.tar.gz` as `janus`. Every archive holds one directory,
`janus-<date>-<NAME>/`, with the binary, `LICENSE.txt`, `README.md`,
`CHANGELOG.md` and `ACKNOWLEDGEMENTS.md` from the exported tree. An existing
archive is never overwritten.

Usage::

    python3 scripts/package_release.py --tree EXPORTED_TREE --date YYYY-MM-DD \\
        --out DIR linux-x86_64-avx2=PATH windows-x86_64-avx2=PATH ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import pathlib
import re
import sys
import tarfile
import time
import zipfile
import zlib

OPERATING_SYSTEMS = ("linux", "macos", "windows")
ARCHITECTURES = ("x86_64", "aarch64")
TIERS = ("scalar", "avx2", "avx512-novnni", "avx512")
# ACKNOWLEDGEMENTS.md names the projects whose source parts of Janus follow,
# with their copyright holders, so it travels with every binary.
DOCUMENTS = ("LICENSE.txt", "README.md", "CHANGELOG.md", "ACKNOWLEDGEMENTS.md")
#: Reader documentation matched to the standalone authenticated source exporter.
GUIDES = (
    "docs/ARCHITECTURE.md",
    "docs/BUILDING.md",
    "docs/COMMANDS.md",
    "docs/decisions/0001-opencl-backend.md",
    "docs/EVALUATION.md",
    "docs/LICHESS.md",
    "docs/NETWORKS.md",
    "docs/SEARCH.md",
    "docs/SMP.md",
    "docs/STRENGTH_TESTING.md",
    "docs/SYZYGY.md",
    "docs/UCI_QUICKSTART.md",
    "docs/USER_GUIDE.md",
    "docs/screenshots/README.md",
)
#: Recorded illustration and editable source linked by the shipped documentation.
DOC_ASSETS = (
    "docs/screenshots/janus-terminal.png",
    "docs/screenshots/janus-terminal.svg",
    "docs/screenshots/janus-terminal.txt",
)
#: Editable identity assets required by the README.
BRAND_ASSETS = (
    "assets/janus-banner.svg",
    "assets/janus-official-logo.svg",
    "assets/janus-social-preview.png",
    "assets/janus-social-preview.svg",
)
#: Complete current package layout; DOCUMENTS remains the historical layout.
PACKAGE_DOCUMENTS = (*DOCUMENTS, *GUIDES, *DOC_ASSETS, *BRAND_ASSETS, "scripts/build/README.md")
MAGIC = {
    "linux": (b"\x7fELF",),
    "macos": (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"),
    "windows": (b"MZ",),
}


# The machine field each header format gives an architecture.
ELF_MACHINES = {62: "x86_64", 183: "aarch64"}
PE_MACHINES = {0x8664: "x86_64", 0xAA64: "aarch64"}
MACH_O_CPU_TYPES = {0x01000007: "x86_64", 0x0100000C: "aarch64"}
# The README template's sentence naming the snapshot's release date.
README_DATE = re.compile(r"This source snapshot is release `(\d{4}-\d{2}-\d{2})`")
# A release date as archive names spell it: four-digit year, two-digit month and
# day. `strptime` alone also takes `2026-1-4`, which would name the archives
# `janus-2026-1-4-*` while the README says `2026-01-04`.
RELEASE_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class PackageError(RuntimeError):
    """Report one refused input or output."""


def architectures(data: bytes, system: str) -> list[str]:
    """Return the architectures an executable's header says it runs on.

    ELF and PE files name one machine; a Mach-O universal binary names one per
    slice. A machine outside the two release architectures is reported by its
    number, so the caller's refusal can name it.

    # Arguments

    * `data` - the whole executable
    * `system` - `linux`, `macos` or `windows`, whose header format `data` has

    # Returns

    Every architecture the header names, in header order.

    # Errors

    Raises `PackageError` when the header is too short to hold its machine
    field.
    """
    def unsigned(offset: int, size: int, order: str) -> int:
        if len(data) < offset + size:
            raise PackageError(f"{system} header is truncated before byte {offset + size}")
        return int.from_bytes(data[offset:offset + size], order)

    def named(table: dict[int, str], machine: int) -> str:
        return table.get(machine, f"machine {machine:#x}")

    if system == "linux":
        order = "big" if unsigned(5, 1, "little") == 2 else "little"
        return [named(ELF_MACHINES, unsigned(18, 2, order))]
    if system == "windows":
        header = unsigned(0x3C, 4, "little")
        if data[header:header + 4] != b"PE\0\0":
            raise PackageError("windows header has no PE signature")
        return [named(PE_MACHINES, unsigned(header + 4, 2, "little"))]
    if data.startswith(b"\xca\xfe\xba\xbe"):
        slices = unsigned(4, 4, "big")
        return [named(MACH_O_CPU_TYPES, unsigned(8 + 20 * index, 4, "big")) for index in range(slices)]
    return [named(MACH_O_CPU_TYPES, unsigned(4, 4, "little"))]


def parse_name(name: str) -> tuple[str, str, str | None]:
    """Split a platform name into its OS, architecture and optional tier.

    # Arguments

    * `name` - `<os>-<arch>` or `<os>-<arch>-<tier>`

    # Returns

    `(os, arch, tier)`, with `tier` `None` when the name carries none.

    # Errors

    Raises `PackageError` for any part outside the fixed vocabularies.
    """
    match = re.fullmatch(r"([a-z]+)-(x86_64|aarch64)(?:-([a-z0-9-]+))?", name)
    if match is None or match.group(1) not in OPERATING_SYSTEMS:
        raise PackageError(f"unrecognised platform name: {name}")
    tier = match.group(3)
    if tier is not None and tier not in TIERS:
        raise PackageError(f"unrecognised CPU tier in {name}: {tier}")
    if tier is not None and match.group(2) != "x86_64":
        raise PackageError(f"CPU tiers exist only for x86_64: {name}")
    return match.group(1), match.group(2), tier


def release_epoch(date: str) -> int:
    """Return midnight UTC of a `YYYY-MM-DD` release date as a Unix time.

    # Errors

    Raises `PackageError` when `date` is not a real calendar date in that form,
    including one written without zero padding.
    """
    if not RELEASE_DATE.fullmatch(date):
        raise PackageError(f"release date must be YYYY-MM-DD: {date}")
    try:
        day = dt.datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    except ValueError as error:
        raise PackageError(f"release date must be YYYY-MM-DD: {date}") from error
    if day.year < 1980:
        raise PackageError("zip timestamps cannot precede 1980")
    return int(day.timestamp())


def members(
    tree: pathlib.Path, binary: pathlib.Path, system: str, arch: str
) -> list[tuple[str, bytes, int]]:
    """Return one archive's files as `(name, contents, mode)`, in archive order.

    # Errors

    Raises `PackageError` when a document is missing, the binary's header
    does not belong to `system`, or its machine type is not `arch`.
    """
    if not binary.is_file():
        raise PackageError(f"binary is not a regular file: {binary}")
    data = binary.read_bytes()
    if not data.startswith(MAGIC[system]):
        raise PackageError(f"{binary} is not a {system} executable")
    found = architectures(data, system)
    if arch not in found:
        raise PackageError(f"{binary} is a {'/'.join(found)} executable, not {arch}")
    executable = "janus.exe" if system == "windows" else "janus"
    files = [(executable, data, 0o755)]
    for document in PACKAGE_DOCUMENTS:
        path = tree / document
        if not path.is_file():
            raise PackageError(f"exported tree has no {document}: {tree}")
        files.append((document, path.read_bytes(), 0o644))
    return sorted(files)


def tar_gz(root: str, files: list[tuple[str, bytes, int]], epoch: int) -> bytes:
    """Return a deterministic `.tar.gz` holding `files` under `root/`."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        entries = [(root + "/", b"", 0o755, tarfile.DIRTYPE)]
        entries += [(f"{root}/{name}", data, mode, tarfile.REGTYPE) for name, data, mode in files]
        for name, data, mode, kind in entries:
            info = tarfile.TarInfo(name)
            info.type, info.mode, info.mtime = kind, mode, epoch
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
    packed = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=packed, mtime=0, compresslevel=9) as stream:
        stream.write(raw.getvalue())
    return packed.getvalue()


def zip_bytes(root: str, files: list[tuple[str, bytes, int]], epoch: int) -> bytes:
    """Return a deterministic `.zip` holding `files` under `root/`."""
    stamp = time.gmtime(epoch)[:6]
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        folder = zipfile.ZipInfo(root + "/", date_time=stamp)
        folder.create_system = 3
        folder.external_attr = (0o040755 << 16) | 0x10
        archive.writestr(folder, b"")
        for name, data, mode in files:
            info = zipfile.ZipInfo(f"{root}/{name}", date_time=stamp)
            info.create_system = 3
            info.external_attr = (0o100000 | mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data, compresslevel=9)
    return raw.getvalue()


def package(
    tree: pathlib.Path, date: str, out: pathlib.Path, binaries: dict[str, pathlib.Path]
) -> list[pathlib.Path]:
    """Write every archive and `SHA256SUMS.txt` into `out`.

    All inputs are read and every archive is built in memory before the first
    write, so a refused input leaves `out` untouched.

    # Returns

    The written archive paths, sorted, followed by the checksum file.

    # Errors

    Raises `PackageError` for an invalid name, date, binary or tree, or when
    any output file already exists.
    """
    if not binaries:
        raise PackageError("no binaries to package")
    epoch = release_epoch(date)
    readme = tree / "README.md"
    stated = README_DATE.search(readme.read_text(encoding="utf-8")) if readme.is_file() else None
    if stated is None:
        raise PackageError(f"{readme} does not name its release date")
    if stated.group(1) != date:
        raise PackageError(f"{readme} is release {stated.group(1)}, not {date}")
    built: dict[str, bytes] = {}
    for name in sorted(binaries):
        system, arch, _ = parse_name(name)
        root = f"janus-{date}-{name}"
        files = members(tree, binaries[name], system, arch)
        if system == "windows":
            built[root + ".zip"] = zip_bytes(root, files, epoch)
        else:
            built[root + ".tar.gz"] = tar_gz(root, files, epoch)
    sums = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(built.items())
    )
    outputs = {**built, "SHA256SUMS.txt": sums.encode("ascii")}
    for name in outputs:
        if (out / name).exists():
            raise PackageError(f"refusing to overwrite {out / name}")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in sorted(built) + ["SHA256SUMS.txt"]:
        (out / name).write_bytes(outputs[name])
        written.append(out / name)
    return written


def parse_binaries(pairs: list[str]) -> dict[str, pathlib.Path]:
    """Turn `NAME=PATH` arguments into a mapping, refusing repeats.

    # Errors

    Raises `PackageError` for a malformed pair or a repeated name.
    """
    binaries: dict[str, pathlib.Path] = {}
    for pair in pairs:
        name, separator, path = pair.partition("=")
        if not separator or not name or not path:
            raise PackageError(f"expected NAME=PATH, got: {pair}")
        if name in binaries:
            raise PackageError(f"platform named twice: {name}")
        binaries[name] = pathlib.Path(path)
    return binaries


def main(argv: list[str] | None = None) -> int:
    """Run the command line; return 0 on success and 1 on a refusal."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tree", type=pathlib.Path, required=True, help="exported public tree")
    parser.add_argument("--date", required=True, help="release date, YYYY-MM-DD")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="output directory")
    parser.add_argument("binaries", nargs="+", metavar="NAME=PATH")
    arguments = parser.parse_args(argv)
    try:
        written = package(
            arguments.tree, arguments.date, arguments.out, parse_binaries(arguments.binaries)
        )
    except PackageError as error:
        print(f"package_release: {error}", file=sys.stderr)
        return 1
    print(f"package_release: deflate by zlib {zlib.ZLIB_RUNTIME_VERSION}", file=sys.stderr)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
