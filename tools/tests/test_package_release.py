#!/usr/bin/env python3
"""Synthetic tests for the reproducible release packager."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import pathlib
import stat
import tarfile
import tempfile
import unittest
from unittest import mock
import zipfile
import zlib

import package_release as packager

DATE = "2026-10-04"
EPOCH = 1791072000  # 2026-10-04T00:00:00Z
# The historical README is part of the fixed input for the pinned archive digests.
README = f"# Janus\n\nThis source snapshot is release `{DATE}`. Janus releases are dated.\n"
X86_64_ELF, AARCH64_ELF = 62, 183
X86_64_PE, ARM64_PE = 0x8664, 0xAA64
X86_64_MACH_O, ARM64_MACH_O = 0x01000007, 0x0100000C
# The SHA-256 of the fixed input's uncompressed tar stream, which Python's
# `tarfile` alone writes (JAN-REVIEW-22).
GOLDEN_TAR_STREAM = "16fcc50a7e1bfacc5612f69c9a626f2ffa4fe6985120d432cef526102417df74"
# The fixed input's archive digests, by the `zlib.ZLIB_RUNTIME_VERSION` they
# were measured with on 2026-10-13: zlib 1.3 under Python 3.12.3, and 1.3.1
# under Python 3.13.13, which gave the same bytes.
GOLDEN_ARCHIVES = dict.fromkeys(("1.3", "1.3.1"), {
    f"janus-{DATE}-linux-x86_64-avx2.tar.gz": "77d6c616577721977a70c74b2846e08e35a1526bb7b6e583233568857a09c5b0",
    f"janus-{DATE}-windows-x86_64-avx2.zip": "5ce0399b16cb88b6724e8af71869b07bc52c1f42551f3fecd7735c381e0a6804",
})


def elf(machine: int = X86_64_ELF) -> bytes:
    """Return a minimal little-endian 64-bit ELF header naming `machine`."""
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    header[18:20] = machine.to_bytes(2, "little")
    return bytes(header)


def pe(machine: int = X86_64_PE) -> bytes:
    """Return a minimal MZ stub and PE header naming `machine`."""
    data = bytearray(0x80)
    data[:2] = b"MZ"
    data[0x3C:0x40] = (0x40).to_bytes(4, "little")
    data[0x40:0x46] = b"PE\0\0" + machine.to_bytes(2, "little")
    return bytes(data)


def mach_o(*cpu_types: int) -> bytes:
    """Return a thin 64-bit Mach-O header, or a universal one for several CPUs."""
    if len(cpu_types) == 1:
        return b"\xcf\xfa\xed\xfe" + cpu_types[0].to_bytes(4, "little") + bytes(24)
    slices = b"".join(cpu.to_bytes(4, "big") + bytes(16) for cpu in cpu_types)
    return b"\xca\xfe\xba\xbe" + len(cpu_types).to_bytes(4, "big") + slices


class PackageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.scratch.name)
        self.tree = self.root / "tree"
        self.tree.mkdir()
        for name in packager.PACKAGE_DOCUMENTS:
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / name).write_text(f"{name} body\n", encoding="utf-8")
        (self.tree / "README.md").write_text(README, encoding="utf-8")
        self.linux = self.root / "janus-linux"
        self.linux.write_bytes(elf())
        self.windows = self.root / "janus-windows.exe"
        self.windows.write_bytes(pe())

    def tearDown(self) -> None:
        self.scratch.cleanup()

    def pack(self, out: str, **binaries: pathlib.Path) -> list[pathlib.Path]:
        named = {name.replace("_", "-").replace("x86-64", "x86_64"): path for name, path in binaries.items()}
        return packager.package(self.tree, DATE, self.root / out, named)

    def test_the_release_epoch_is_midnight_utc(self) -> None:
        self.assertEqual(packager.release_epoch(DATE), EPOCH)
        for bad in ("2026-02-30", "2026-1-4", "2026-01-4", "26-01-04", " 2026-01-04", "2026-01-04\n"):
            with self.assertRaises(packager.PackageError, msg=repr(bad)):
                packager.release_epoch(bad)

    def test_platform_names_use_fixed_vocabularies(self) -> None:
        self.assertEqual(packager.parse_name("linux-x86_64-avx2"), ("linux", "x86_64", "avx2"))
        self.assertEqual(packager.parse_name("macos-aarch64"), ("macos", "aarch64", None))
        for bad in ("linux-x86_64-avx9", "beos-x86_64", "linux-arm", "macos-aarch64-avx2", "linux"):
            with self.assertRaises(packager.PackageError, msg=bad):
                packager.parse_name(bad)

    def test_a_tarball_holds_one_directory_owned_by_root_at_the_release_date(self) -> None:
        written = self.pack("out", linux_x86_64_avx2=self.linux)
        archive = self.root / "out" / f"janus-{DATE}-linux-x86_64-avx2.tar.gz"
        self.assertEqual(written, [archive, self.root / "out/SHA256SUMS.txt"])
        with tarfile.open(archive, "r:gz") as tar:
            entries = tar.getmembers()
            names = [entry.name for entry in entries]
            prefix = f"janus-{DATE}-linux-x86_64-avx2"
            self.assertEqual(
                names,
                [prefix] + [
                    f"{prefix}/{n}"
                    for n in sorted(["janus", *packager.PACKAGE_DOCUMENTS])
                ],
            )
            for entry in entries:
                self.assertEqual((entry.uid, entry.gid, entry.uname, entry.gname), (0, 0, "", ""))
                self.assertEqual(entry.mtime, EPOCH)
            binary = tar.getmember(prefix + "/janus")
            self.assertEqual(stat.S_IMODE(binary.mode), 0o755)
            self.assertEqual(tar.extractfile(binary).read(), self.linux.read_bytes())
            self.assertEqual(stat.S_IMODE(tar.getmember(prefix + "/README.md").mode), 0o644)
        with gzip.open(archive) as stream:
            stream.read()
        header = archive.read_bytes()[:10]
        self.assertEqual(header[4:8], b"\0\0\0\0", "gzip must not store a modification time")
        self.assertEqual(header[3] & 0x08, 0, "gzip must not store a file name")

    def test_a_windows_zip_carries_janus_exe_with_fixed_dates(self) -> None:
        self.pack("out", windows_x86_64_avx2=self.windows)
        archive = self.root / "out" / f"janus-{DATE}-windows-x86_64-avx2.zip"
        with zipfile.ZipFile(archive) as bundle:
            prefix = f"janus-{DATE}-windows-x86_64-avx2"
            self.assertIn(prefix + "/janus.exe", bundle.namelist())
            self.assertEqual(bundle.read(prefix + "/janus.exe"), self.windows.read_bytes())
            for info in bundle.infolist():
                self.assertEqual(info.date_time, (2026, 10, 4, 0, 0, 0))
            self.assertEqual(
                stat.S_IMODE(bundle.getinfo(prefix + "/janus.exe").external_attr >> 16), 0o755
            )

    def test_packing_twice_gives_identical_bytes(self) -> None:
        first = self.pack("one", linux_x86_64_scalar=self.linux, windows_x86_64_scalar=self.windows)
        second = self.pack("two", linux_x86_64_scalar=self.linux, windows_x86_64_scalar=self.windows)
        self.assertEqual([p.name for p in first], [p.name for p in second])
        for left, right in zip(first, second):
            self.assertEqual(left.read_bytes(), right.read_bytes(), left.name)

    def test_a_fixed_input_packs_to_the_pinned_digests(self) -> None:
        # Packing twice in one process cannot see a deflate that differs
        # between hosts; pinned digests can.
        # Keep the original four-document serializer corpus and its cross-zlib
        # pins unchanged. Complete current layout/membership is checked above.
        with mock.patch.object(packager, "PACKAGE_DOCUMENTS", packager.DOCUMENTS):
            written = self.pack("out", linux_x86_64_avx2=self.linux, windows_x86_64_avx2=self.windows)
        archives = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in written[:-1]}
        tarball = self.root / "out" / f"janus-{DATE}-linux-x86_64-avx2.tar.gz"
        stream = gzip.decompress(tarball.read_bytes())
        self.assertEqual(hashlib.sha256(stream).hexdigest(), GOLDEN_TAR_STREAM)
        golden = GOLDEN_ARCHIVES.get(zlib.ZLIB_RUNTIME_VERSION)
        if golden is None:
            self.skipTest(f"no archive digests pinned for zlib {zlib.ZLIB_RUNTIME_VERSION}")
        self.assertEqual(archives, golden)

    def test_the_command_line_names_its_deflate(self) -> None:
        stderr, stdout = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
            status = packager.main([
                "--tree", str(self.tree), "--date", DATE, "--out", str(self.root / "out"),
                f"linux-x86_64-avx2={self.linux}",
            ])
        self.assertEqual(status, 0)
        self.assertEqual(stderr.getvalue(), f"package_release: deflate by zlib {zlib.ZLIB_RUNTIME_VERSION}\n")
        self.assertEqual(len(stdout.getvalue().splitlines()), 2)

    def test_the_checksum_file_matches_every_archive(self) -> None:
        self.pack("out", linux_x86_64_avx2=self.linux, windows_x86_64_avx2=self.windows)
        out = self.root / "out"
        lines = (out / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            digest, name = line.split("  ")
            self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)

    def test_a_binary_for_the_wrong_os_is_refused_before_anything_is_written(self) -> None:
        with self.assertRaisesRegex(packager.PackageError, "is not a linux executable"):
            self.pack("out", windows_x86_64_avx2=self.windows, linux_x86_64_avx2=self.windows)
        self.assertFalse((self.root / "out").exists())

    def test_a_binary_for_another_architecture_is_refused(self) -> None:
        """An aarch64 build cannot ship under an x86_64 name, or the reverse."""
        cases = {
            "linux_x86_64_avx2": (elf(AARCH64_ELF), "aarch64 executable, not x86_64"),
            "linux_aarch64": (elf(), "x86_64 executable, not aarch64"),
            "windows_x86_64_avx2": (pe(ARM64_PE), "aarch64 executable, not x86_64"),
            "macos_x86_64_avx2": (mach_o(ARM64_MACH_O), "aarch64 executable, not x86_64"),
            "macos_aarch64": (mach_o(X86_64_MACH_O), "x86_64 executable, not aarch64"),
            "linux_x86_64": (elf(40), "machine 0x28 executable, not x86_64"),
        }
        for name, (data, message) in cases.items():
            with self.subTest(name=name):
                binary = self.root / name
                binary.write_bytes(data)
                with self.assertRaisesRegex(packager.PackageError, message):
                    self.pack("refused", **{name: binary})
                self.assertFalse((self.root / "refused").exists())

    def test_each_header_format_names_its_architectures(self) -> None:
        self.assertEqual(packager.architectures(elf(AARCH64_ELF), "linux"), ["aarch64"])
        big_endian = bytearray(elf())
        big_endian[5] = 2
        big_endian[18:20] = X86_64_ELF.to_bytes(2, "big")
        self.assertEqual(packager.architectures(bytes(big_endian), "linux"), ["x86_64"])
        self.assertEqual(packager.architectures(pe(), "windows"), ["x86_64"])
        universal = mach_o(X86_64_MACH_O, ARM64_MACH_O)
        self.assertEqual(packager.architectures(universal, "macos"), ["x86_64", "aarch64"])
        binary = self.root / "universal"
        binary.write_bytes(universal)
        self.pack("both", macos_aarch64=binary)
        for truncated, system in ((b"\x7fELF", "linux"), (b"MZ", "windows"), (b"\xcf\xfa\xed\xfe", "macos")):
            with self.assertRaisesRegex(packager.PackageError, "truncated"):
                packager.architectures(truncated, system)
        with self.assertRaisesRegex(packager.PackageError, "no PE signature"):
            packager.architectures(b"MZ" + bytes(0x3A) + (2).to_bytes(4, "little"), "windows")

    def test_candidate_readme_names_the_source_date(self) -> None:
        candidate = README.replace("This source snapshot is", "Source for")
        (self.tree / "README.md").write_text(candidate, encoding="utf-8")
        self.pack("out", linux_x86_64_avx2=self.linux)

    def test_a_tree_of_another_release_date_is_refused(self) -> None:
        (self.tree / "README.md").write_text(README.replace(DATE, "2026-10-05"), encoding="utf-8")
        with self.assertRaisesRegex(packager.PackageError, "is release 2026-10-05, not 2026-10-04"):
            self.pack("out", linux_x86_64_avx2=self.linux)
        (self.tree / "README.md").write_text("# Janus\n", encoding="utf-8")
        with self.assertRaisesRegex(packager.PackageError, "does not name its release date"):
            self.pack("out", linux_x86_64_avx2=self.linux)
        self.assertFalse((self.root / "out").exists())

    def test_an_existing_archive_is_never_overwritten(self) -> None:
        self.pack("out", linux_x86_64_avx2=self.linux)
        with self.assertRaisesRegex(packager.PackageError, "refusing to overwrite"):
            self.pack("out", linux_x86_64_avx2=self.linux)

    def test_a_tree_without_its_changelog_is_refused(self) -> None:
        (self.tree / "CHANGELOG.md").unlink()
        with self.assertRaisesRegex(packager.PackageError, "no CHANGELOG.md"):
            self.pack("out", linux_x86_64_avx2=self.linux)

    def test_the_command_line_reports_refusals_with_status_one(self) -> None:
        status = packager.main(
            ["--tree", str(self.tree), "--date", DATE, "--out", str(self.root / "out"), "linux"]
        )
        self.assertEqual(status, 1)
        self.assertEqual(
            packager.parse_binaries([f"linux-x86_64={self.linux}"]), {"linux-x86_64": self.linux}
        )
        with self.assertRaises(packager.PackageError):
            packager.parse_binaries(["a=b", "a=c"])


if __name__ == "__main__":
    unittest.main()
