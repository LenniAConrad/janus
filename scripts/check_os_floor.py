#!/usr/bin/env python3
"""Refuse a macOS or Windows release binary that demands a newer OS than promised.

The public README promises Apple-silicon builds for macOS 11 or newer, Intel
Mac builds for macOS 10.12 or newer and Windows builds for 64-bit Windows 10 or
newer, and nothing compared the built binaries with those promises.
`scripts/build/build_release_linux.sh` already refuses a Linux binary that needs more
than glibc 2.28; this is the same refusal for the other two systems, read from
the header the operating system's loader itself consults:

* Mach-O: the `minos` field of `LC_BUILD_VERSION` (load command 0x32) for the
  macOS platform, or the `version` field of the older `LC_VERSION_MIN_MACOSX`
  (0x24). Both encode X.Y.Z in nibbles as xxxx.yy.zz. A universal (fat) binary
  is checked slice by slice, and every slice must pass.
* PE32+: the optional header's `MajorOperatingSystemVersion` and
  `MinorOperatingSystemVersion` (offsets 40 and 42) and `MajorSubsystemVersion`
  and `MinorSubsystemVersion` (48 and 50). Windows refuses to load an image
  whose subsystem version is above its own, so the higher of the two pairs is
  the floor.

A header floor at or below the promise is necessary, not sufficient: an import
of a function newer than the promised OS would still fail at load time, and
only running the binary there shows that. Every read is bounded: the file is
never read whole, load commands are read up to `LOAD_COMMANDS_LIMIT` bytes per
slice, and a table that points outside what was read is refused.

Usage::

    python3 scripts/check_os_floor.py BINARY... [--macos-max X.Y] [--windows-max X.Y]

One line per binary names its kind and floor. Exit 1 when a floor is above the
maximum given for its system; otherwise exit 2 when a file is unreadable or not
a recognised 64-bit Mach-O or PE32+ image; otherwise 0. A binary whose system
has no maximum given is reported and not judged.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import pathlib
import re
import stat
import struct
import sys
from typing import BinaryIO

#: Most bytes of load commands read from one Mach-O slice. A release binary's
#: table is a few KiB; a larger one is refused rather than read.
LOAD_COMMANDS_LIMIT = 256 * 1024
#: Furthest offset of the PE signature (`e_lfanew`) accepted. Linkers put it a
#: few hundred bytes in.
PE_HEADER_LIMIT = 64 * 1024
#: Most slices accepted in a universal binary. Java class files share its magic
#: and read as 45 or more slices, so a small bound also tells the two apart.
FAT_SLICE_LIMIT = 16

MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
FAT_MAGIC_64 = 0xCAFEBABF
LC_VERSION_MIN_MACOSX = 0x24
LC_BUILD_VERSION = 0x32
PLATFORM_MACOS = 1
MACHO_CPU_NAMES = {0x01000007: "x86_64", 0x0100000C: "arm64"}
PE32_PLUS_MAGIC = 0x20B
#: Bytes of the PE32+ optional header up to and including
#: `NumberOfRvaAndSizes`; a smaller declared header cannot hold the fields read.
PE32_PLUS_FIXED_SIZE = 112
PE_MACHINE_NAMES = {0x8664: "x86-64", 0xAA64: "arm64"}


class FloorError(RuntimeError):
    """Report a file that is unreadable, truncated or not a recognised image."""


@dataclasses.dataclass(frozen=True)
class Floor:
    """The oldest OS release one image, or one slice of it, declares it runs on.

    # Fields

    * `system` - `"macos"` or `"windows"`, the key of the maximum it is held to
    * `kind` - the image format and architecture, for the report
    * `version` - `(major, minor, patch)`; PE images carry no patch, so it is 0
    * `source` - the header field or load command the version came from
    """

    system: str
    kind: str
    version: tuple[int, int, int]
    source: str


def decode_nibbles(value: int) -> tuple[int, int, int]:
    """Split a Mach-O xxxx.yy.zz version word into its three parts.

    # Arguments

    * `value` - a 32-bit `minos` or `version` field

    # Returns

    `(major, minor, patch)`: bits 31-16, 15-8 and 7-0.
    """
    return value >> 16, (value >> 8) & 0xFF, value & 0xFF


def format_version(version: tuple[int, int, int]) -> str:
    """Render a version as `major.minor`, adding `.patch` only when it is not 0.

    # Arguments

    * `version` - `(major, minor, patch)`

    # Returns

    `"11.0"`, `"10.12"` or `"10.12.1"`.
    """
    major, minor, patch = version
    return f"{major}.{minor}.{patch}" if patch else f"{major}.{minor}"


def parse_version(text: str) -> tuple[int, int, int]:
    """Parse a maximum given on the command line.

    # Arguments

    * `text` - `X`, `X.Y` or `X.Y.Z`, each part at most five digits

    # Returns

    `(major, minor, patch)`, missing parts filled with 0, so `10` and `10.0`
    are the same maximum.

    # Errors

    Raises `argparse.ArgumentTypeError` for any other text.
    """
    if not re.fullmatch(r"\d{1,5}(?:\.\d{1,5}){0,2}", text):
        raise argparse.ArgumentTypeError(f"expected a version such as 10.12, got {text!r}")
    parts = [int(part) for part in text.split(".")] + [0, 0]
    return parts[0], parts[1], parts[2]


def read_at(handle: BinaryIO, offset: int, size: int, what: str) -> bytes:
    """Read exactly `size` bytes at `offset`.

    # Arguments

    * `handle` - the binary, opened for reading
    * `offset` - the byte offset to read from
    * `size` - the number of bytes required; callers bound it
    * `what` - the structure being read, for the error message

    # Returns

    The `size` bytes.

    # Errors

    Raises `FloorError` when the file ends first.
    """
    handle.seek(offset)
    data = handle.read(size)
    if len(data) != size:
        raise FloorError(f"truncated {what}: needed {size} bytes at offset {offset}")
    return data


def macho_floor(handle: BinaryIO, offset: int, size: int) -> Floor:
    """Read the macOS floor of one thin 64-bit Mach-O image.

    # Arguments

    * `handle` - the binary, opened for reading
    * `offset` - where the image starts: 0, or a universal binary's slice offset
    * `size` - bytes from `offset` that belong to the image

    # Returns

    The highest macOS version any of its `LC_BUILD_VERSION` (macOS platform) or
    `LC_VERSION_MIN_MACOSX` commands declares.

    # Errors

    Raises `FloorError` for a header that is not a 64-bit Mach-O, a load
    command table larger than `LOAD_COMMANDS_LIMIT` or outside the image, a
    malformed command, or an image that declares no macOS minimum at all.
    """
    if size < 32:
        raise FloorError(f"Mach-O image at offset {offset} is shorter than its header")
    header = read_at(handle, offset, 32, "Mach-O header")
    if struct.unpack_from("<I", header)[0] == MH_MAGIC_64:
        order = "<"
    elif struct.unpack_from(">I", header)[0] == MH_MAGIC_64:
        order = ">"
    else:
        raise FloorError(f"no 64-bit Mach-O header at offset {offset}")
    cputype, _, _, ncmds, sizeofcmds, _, _ = struct.unpack_from(order + "7I", header, 4)
    if sizeofcmds > LOAD_COMMANDS_LIMIT:
        raise FloorError(f"load commands span {sizeofcmds} bytes, above {LOAD_COMMANDS_LIMIT}")
    if 32 + sizeofcmds > size:
        raise FloorError("load commands run past the end of the image")
    if ncmds * 8 > sizeofcmds:
        raise FloorError(f"{ncmds} load commands cannot fit in {sizeofcmds} bytes")
    table = read_at(handle, offset + 32, sizeofcmds, "Mach-O load commands")
    found: list[tuple[tuple[int, int, int], str]] = []
    position = 0
    for _ in range(ncmds):
        if position + 8 > sizeofcmds:
            raise FloorError("a load command starts past the end of the table")
        command, length = struct.unpack_from(order + "II", table, position)
        if length < 8 or position + length > sizeofcmds:
            raise FloorError(f"load command 0x{command:x} has size {length} outside the table")
        if command == LC_BUILD_VERSION:
            if length < 24:
                raise FloorError(f"LC_BUILD_VERSION is {length} bytes, shorter than 24")
            platform, minos = struct.unpack_from(order + "II", table, position + 8)
            if platform == PLATFORM_MACOS:
                found.append((decode_nibbles(minos), "LC_BUILD_VERSION"))
        elif command == LC_VERSION_MIN_MACOSX:
            if length < 16:
                raise FloorError(f"LC_VERSION_MIN_MACOSX is {length} bytes, shorter than 16")
            (version,) = struct.unpack_from(order + "I", table, position + 8)
            found.append((decode_nibbles(version), "LC_VERSION_MIN_MACOSX"))
        position += length
    if not found:
        raise FloorError("the Mach-O image declares no macOS minimum version")
    version, source = max(found)
    cpu = MACHO_CPU_NAMES.get(cputype, f"cputype 0x{cputype:x}")
    return Floor("macos", f"Mach-O {cpu}", version, source)


def fat_slices(handle: BinaryIO, file_size: int) -> list[tuple[int, int]]:
    """List the slices of a universal binary.

    # Arguments

    * `handle` - the binary, opened for reading, with a fat magic at offset 0
    * `file_size` - the binary's size in bytes

    # Returns

    `(offset, size)` of every slice, in table order.

    # Errors

    Raises `FloorError` for no slices or more than `FAT_SLICE_LIMIT`, or a slice
    that overlaps the table or runs past the end of the file.
    """
    magic, count = struct.unpack(">II", read_at(handle, 0, 8, "universal header"))
    if not 0 < count <= FAT_SLICE_LIMIT:
        raise FloorError(f"universal header lists {count} slices, not 1 to {FAT_SLICE_LIMIT}")
    entry = 32 if magic == FAT_MAGIC_64 else 20
    table = read_at(handle, 8, count * entry, "universal slice table")
    slices = []
    for index in range(count):
        if magic == FAT_MAGIC_64:
            offset, size = struct.unpack_from(">QQ", table, index * entry + 8)
        else:
            offset, size = struct.unpack_from(">II", table, index * entry + 8)
        if offset < 8 + len(table) or offset + size > file_size:
            raise FloorError(f"slice {index} at {offset}+{size} lies outside the file")
        slices.append((offset, size))
    return slices


def pe_floor(handle: BinaryIO) -> Floor:
    """Read the Windows floor of a PE32+ image.

    # Arguments

    * `handle` - the binary, opened for reading, with `MZ` at offset 0

    # Returns

    The higher of the optional header's operating-system and subsystem
    versions, with both pairs named in `source`.

    # Errors

    Raises `FloorError` for a PE offset beyond `PE_HEADER_LIMIT`, a missing
    `PE\\0\\0` signature, a magic other than PE32+ (0x20b), or an optional
    header too short to hold the version fields.
    """
    (pe_offset,) = struct.unpack_from("<I", read_at(handle, 0, 64, "DOS header"), 0x3C)
    if not 64 <= pe_offset <= PE_HEADER_LIMIT:
        raise FloorError(f"PE header offset {pe_offset} is outside 64..{PE_HEADER_LIMIT}")
    headers = read_at(handle, pe_offset, 24 + PE32_PLUS_FIXED_SIZE, "PE headers")
    if headers[:4] != b"PE\0\0":
        raise FloorError(f"no PE signature at offset {pe_offset}")
    (machine,) = struct.unpack_from("<H", headers, 4)
    (optional_size,) = struct.unpack_from("<H", headers, 20)
    (magic,) = struct.unpack_from("<H", headers, 24)
    if magic != PE32_PLUS_MAGIC:
        raise FloorError(f"optional header magic 0x{magic:x} is not PE32+ (0x20b)")
    if optional_size < PE32_PLUS_FIXED_SIZE:
        raise FloorError(
            f"optional header is {optional_size} bytes, shorter than {PE32_PLUS_FIXED_SIZE}"
        )
    os_major, os_minor = struct.unpack_from("<HH", headers, 24 + 40)
    subsystem_major, subsystem_minor = struct.unpack_from("<HH", headers, 24 + 48)
    system = (os_major, os_minor, 0)
    subsystem = (subsystem_major, subsystem_minor, 0)
    source = f"OS {os_major}.{os_minor}, subsystem {subsystem_major}.{subsystem_minor}"
    name = PE_MACHINE_NAMES.get(machine, f"machine 0x{machine:x}")
    return Floor("windows", f"PE32+ {name}", max(system, subsystem), source)


def read_floors(path: pathlib.Path) -> list[Floor]:
    """Read every floor one binary declares.

    # Arguments

    * `path` - a regular file

    # Returns

    One `Floor` for a thin Mach-O or a PE32+ image, one per slice for a
    universal binary.

    # Errors

    Raises `FloorError` for anything other than a readable regular file
    holding a recognised image.
    """
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise FloorError("not a regular file")
        with open(path, "rb") as handle:
            file_size = os.fstat(handle.fileno()).st_size
            magic = handle.read(4)
            if magic[:2] == b"MZ":
                return [pe_floor(handle)]
            if magic in (FAT_MAGIC.to_bytes(4, "big"), FAT_MAGIC_64.to_bytes(4, "big")):
                slices = fat_slices(handle, file_size)
                return [macho_floor(handle, offset, size) for offset, size in slices]
            if magic in (MH_MAGIC_64.to_bytes(4, "little"), MH_MAGIC_64.to_bytes(4, "big")):
                return [macho_floor(handle, 0, file_size)]
    except OSError as error:
        raise FloorError(error.strerror or str(error)) from error
    raise FloorError("not a 64-bit Mach-O, universal or PE32+ image")


def judge(path: pathlib.Path, maxima: dict[str, tuple[int, int, int] | None]) -> tuple[int, str]:
    """Check one binary against the maxima.

    # Arguments

    * `path` - the binary
    * `maxima` - the highest floor allowed per system; `None` leaves it unjudged

    # Returns

    `(status, line)`: status 0 within every maximum or unjudged, 1 above one,
    2 unreadable or unrecognised; `line` names the kind, floor and verdict.
    """
    try:
        floors = read_floors(path)
    except FloorError as error:
        return 2, f"{path}: UNREADABLE: {error}"
    status = 0
    parts = []
    for floor in floors:
        limit = maxima[floor.system]
        name = "macOS" if floor.system == "macos" else "Windows"
        part = f"{floor.kind}, {name} {format_version(floor.version)} ({floor.source})"
        if limit is None:
            verdict = "no maximum given"
        elif floor.version > limit:
            verdict = f"ABOVE the maximum {format_version(limit)}"
            status = 1
        else:
            verdict = f"within {format_version(limit)}"
        parts.append(f"{part}: {verdict}")
    prefix = "universal; " if len(floors) > 1 else ""
    return status, f"{path}: {prefix}{'; '.join(parts)}"


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    # Arguments

    * `argv` - the arguments after the program name; `None` reads `sys.argv`

    # Returns

    1 when any floor is above its maximum, otherwise 2 when any binary was
    unreadable or unrecognised, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("binaries", nargs="+", type=pathlib.Path, metavar="BINARY")
    parser.add_argument("--macos-max", type=parse_version, metavar="X.Y",
                        help="highest macOS floor allowed")
    parser.add_argument("--windows-max", type=parse_version, metavar="X.Y",
                        help="highest Windows floor allowed")
    arguments = parser.parse_args(argv)
    maxima = {"macos": arguments.macos_max, "windows": arguments.windows_max}
    statuses = set()
    for path in arguments.binaries:
        status, line = judge(path, maxima)
        print(f"check_os_floor: {line}")
        statuses.add(status)
    return 1 if 1 in statuses else max(statuses)


if __name__ == "__main__":
    sys.exit(main())
