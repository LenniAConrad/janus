#!/usr/bin/env python3
"""Synthetic header tests for the release binaries' OS-floor check.

Every fixture is a minimal Mach-O or PE32+ header built here with `struct`,
laid out by the published formats rather than copied from a real binary, so
the tests need no macOS or Windows build.
"""

from __future__ import annotations

import contextlib
import io
import pathlib
import struct
import tempfile
import unittest

import check_os_floor as floor

CPU_X86_64 = 0x01000007
CPU_ARM64 = 0x0100000C


def nibbles(major: int, minor: int, patch: int = 0) -> int:
    """Encode a version as Mach-O's xxxx.yy.zz word."""
    return (major << 16) | (minor << 8) | patch


def build_version(minos: int, platform: int = floor.PLATFORM_MACOS) -> bytes:
    """Return an `LC_BUILD_VERSION` with no tool entries."""
    return struct.pack("<6I", floor.LC_BUILD_VERSION, 24, platform, minos, minos, 0)


def version_min_macosx(version: int) -> bytes:
    """Return an `LC_VERSION_MIN_MACOSX`."""
    return struct.pack("<4I", floor.LC_VERSION_MIN_MACOSX, 16, version, version)


def segment_padding() -> bytes:
    """Return an unrelated 72-byte load command the reader must step over."""
    return struct.pack("<II", 0x19, 72) + bytes(64)


def macho(*commands: bytes, cpu: int = CPU_ARM64, ncmds: int | None = None) -> bytes:
    """Return a thin little-endian 64-bit Mach-O header with `commands`."""
    table = b"".join(commands)
    count = len(commands) if ncmds is None else ncmds
    header = struct.pack("<8I", floor.MH_MAGIC_64, cpu, 0, 2, count, len(table), 0, 0)
    return header + table + bytes(64)


def fat(*slices: bytes) -> bytes:
    """Return a universal binary holding `slices`, each 4 KiB aligned."""
    table = b""
    body = b""
    offset = 4096
    for image in slices:
        cpu = struct.unpack_from("<I", image, 4)[0]
        table += struct.pack(">iiIII", cpu, 0, offset + len(body), len(image), 12)
        body += image + bytes(-len(image) % 4096)
    header = struct.pack(">II", floor.FAT_MAGIC, len(slices)) + table
    return header + bytes(offset - len(header)) + body


def pe(os_version: tuple[int, int], subsystem: tuple[int, int], magic: int = 0x20B) -> bytes:
    """Return a PE32+ x86-64 header with the given optional-header versions."""
    dos = bytearray(128)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 128)
    coff = struct.pack("<HHIIIHH", 0x8664, 0, 0, 0, 0, 240, 0x22)
    optional = bytearray(240)
    struct.pack_into("<H", optional, 0, magic)
    struct.pack_into("<HH", optional, 40, *os_version)
    struct.pack_into("<HH", optional, 44, 0, 0)
    struct.pack_into("<HH", optional, 48, *subsystem)
    struct.pack_into("<H", optional, 68, 3)
    return bytes(dos) + b"PE\0\0" + coff + bytes(optional) + bytes(256)


class OsFloorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.scratch.name)

    def tearDown(self) -> None:
        self.scratch.cleanup()

    def write(self, name: str, data: bytes) -> pathlib.Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    def run_cli(self, *arguments: str | pathlib.Path) -> tuple[int, str]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = floor.main([str(argument) for argument in arguments])
        return status, output.getvalue()

    def test_version_words_decode_by_nibbles(self) -> None:
        self.assertEqual(floor.decode_nibbles(0x000B0000), (11, 0, 0))
        self.assertEqual(floor.decode_nibbles(0x000A0C00), (10, 12, 0))
        self.assertEqual(floor.decode_nibbles(0x000A0C01), (10, 12, 1))
        self.assertEqual(floor.format_version((10, 12, 0)), "10.12")
        self.assertEqual(floor.format_version((10, 12, 1)), "10.12.1")
        self.assertEqual(floor.parse_version("10"), (10, 0, 0))
        self.assertEqual(floor.parse_version("10.12"), (10, 12, 0))
        for bad in ("", "ten", "10.", "1.2.3.4", "-1"):
            with self.assertRaises(Exception, msg=bad):
                floor.parse_version(bad)

    def test_build_version_11_passes_an_11_maximum_and_14_fails_it(self) -> None:
        good = self.write("good", macho(segment_padding(), build_version(nibbles(11, 0))))
        status, output = self.run_cli(good, "--macos-max", "11.0")
        self.assertEqual(status, 0, output)
        self.assertIn("Mach-O arm64, macOS 11.0 (LC_BUILD_VERSION): within 11.0", output)
        bad = self.write("bad", macho(build_version(nibbles(14, 0))))
        status, output = self.run_cli(bad, "--macos-max", "11.0")
        self.assertEqual(status, 1, output)
        self.assertIn("macOS 14.0 (LC_BUILD_VERSION): ABOVE the maximum 11.0", output)

    def test_a_patch_release_floor_is_above_its_minor_release(self) -> None:
        path = self.write("patch", macho(build_version(nibbles(11, 0, 1))))
        self.assertEqual(self.run_cli(path, "--macos-max", "11.0")[0], 1)
        self.assertEqual(self.run_cli(path, "--macos-max", "11.1")[0], 0)

    def test_the_older_version_min_command_is_read_too(self) -> None:
        path = self.write("old", macho(version_min_macosx(nibbles(10, 12)), cpu=CPU_X86_64))
        status, output = self.run_cli(path, "--macos-max", "10.12")
        self.assertEqual(status, 0, output)
        self.assertIn("Mach-O x86_64, macOS 10.12 (LC_VERSION_MIN_MACOSX): within 10.12", output)
        self.assertEqual(self.run_cli(path, "--macos-max", "10.11")[0], 1)

    def test_a_build_version_for_another_platform_is_not_a_macos_floor(self) -> None:
        ios_only = self.write("ios", macho(build_version(nibbles(9, 0), platform=2)))
        status, output = self.run_cli(ios_only, "--macos-max", "11.0")
        self.assertEqual(status, 2, output)
        self.assertIn("declares no macOS minimum version", output)
        both = self.write(
            "both", macho(build_version(nibbles(9, 0), platform=2), build_version(nibbles(10, 15)))
        )
        self.assertIn("macOS 10.15", self.run_cli(both, "--macos-max", "11.0")[1])

    def test_a_universal_binary_fails_when_any_slice_is_above(self) -> None:
        intel = macho(version_min_macosx(nibbles(10, 12)), cpu=CPU_X86_64)
        good_arm = macho(build_version(nibbles(11, 0)))
        bad_arm = macho(build_version(nibbles(12, 0)))
        passing = self.write("universal-good", fat(intel, good_arm))
        status, output = self.run_cli(passing, "--macos-max", "11.0")
        self.assertEqual(status, 0, output)
        self.assertIn("universal; Mach-O x86_64, macOS 10.12", output)
        self.assertIn("Mach-O arm64, macOS 11.0", output)
        failing = self.write("universal-bad", fat(intel, bad_arm))
        status, output = self.run_cli(failing, "--macos-max", "11.0")
        self.assertEqual(status, 1, output)
        self.assertIn("macOS 10.12 (LC_VERSION_MIN_MACOSX): within 11.0", output)
        self.assertIn("macOS 12.0 (LC_BUILD_VERSION): ABOVE the maximum 11.0", output)

    def test_pe_floors_at_or_below_windows_10_pass(self) -> None:
        for versions in (((10, 0), (10, 0)), ((6, 0), (6, 0)), ((6, 0), (10, 0))):
            path = self.write("janus.exe", pe(*versions))
            status, output = self.run_cli(path, "--windows-max", "10.0")
            self.assertEqual(status, 0, output)
            self.assertIn(f"PE32+ x86-64, Windows {versions[1][0]}.{versions[1][1]}", output)
        self.assertIn("(OS 6.0, subsystem 10.0)", output)

    def test_a_pe_floor_above_windows_10_fails_by_either_version(self) -> None:
        for versions in (((10, 1), (6, 0)), ((6, 0), (11, 0))):
            path = self.write("janus.exe", pe(*versions))
            status, output = self.run_cli(path, "--windows-max", "10.0")
            self.assertEqual(status, 1, output)
            self.assertIn("ABOVE the maximum 10.0", output)

    def test_a_32_bit_pe_or_a_missing_signature_is_unrecognised(self) -> None:
        pe32 = self.write("pe32.exe", pe((6, 0), (6, 0), magic=0x10B))
        self.assertEqual(self.run_cli(pe32, "--windows-max", "10.0")[0], 2)
        unsigned = bytearray(pe((6, 0), (6, 0)))
        unsigned[128:132] = b"NE\0\0"
        self.assertEqual(self.run_cli(self.write("ne.exe", bytes(unsigned)))[0], 2)

    def test_truncated_and_garbage_files_exit_two(self) -> None:
        cases = {
            "empty": b"",
            "garbage": b"definitely not an executable" * 10,
            "elf": b"\x7fELF" + bytes(60),
            "short-macho": macho(build_version(nibbles(11, 0)))[:40],
            "short-pe": pe((6, 0), (6, 0))[:150],
            "short-dos": b"MZ" + bytes(20),
            "java-class": b"\xca\xfe\xba\xbe\x00\x00\x00\x41" + bytes(64),
            "fat-outside": fat(macho(build_version(nibbles(11, 0))))[:4200],
        }
        for name, data in cases.items():
            status, output = self.run_cli(self.write(name, data), "--macos-max", "11.0")
            self.assertEqual(status, 2, f"{name}: {output}")
            self.assertIn("UNREADABLE", output, name)
        status, output = self.run_cli(self.root / "missing", "--windows-max", "10.0")
        self.assertEqual(status, 2, output)
        self.assertEqual(self.run_cli(self.root, "--windows-max", "10.0")[0], 2)

    def test_load_command_tables_outside_the_read_are_refused(self) -> None:
        image = bytearray(macho(build_version(nibbles(11, 0))))
        struct.pack_into("<I", image, 20, floor.LOAD_COMMANDS_LIMIT + 8)
        self.assertEqual(self.run_cli(self.write("huge", bytes(image)))[0], 2)
        overlong = macho(struct.pack("<II", floor.LC_BUILD_VERSION, 4096) + bytes(16))
        self.assertEqual(self.run_cli(self.write("overlong", overlong))[0], 2)
        too_many = macho(build_version(nibbles(11, 0)), ncmds=50)
        self.assertEqual(self.run_cli(self.write("too-many", too_many))[0], 2)
        far = bytearray(pe((6, 0), (6, 0)))
        struct.pack_into("<I", far, 0x3C, floor.PE_HEADER_LIMIT + 8)
        self.assertEqual(self.run_cli(self.write("far.exe", bytes(far)))[0], 2)

    def test_an_above_floor_outranks_an_unreadable_file(self) -> None:
        bad = self.write("bad", macho(build_version(nibbles(14, 0))))
        good = self.write("good", macho(build_version(nibbles(11, 0))))
        status, output = self.run_cli(good, self.root / "missing", bad, "--macos-max", "11.0")
        self.assertEqual(status, 1)
        self.assertEqual(len(output.splitlines()), 3)
        self.assertEqual(self.run_cli(good, self.root / "missing", "--macos-max", "11.0")[0], 2)

    def test_a_system_without_a_maximum_is_reported_not_judged(self) -> None:
        path = self.write("janus.exe", pe((10, 0), (10, 0)))
        status, output = self.run_cli(path, "--macos-max", "11.0")
        self.assertEqual(status, 0, output)
        self.assertIn("Windows 10.0 (OS 10.0, subsystem 10.0): no maximum given", output)


if __name__ == "__main__":
    unittest.main()
