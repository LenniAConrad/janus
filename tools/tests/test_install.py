#!/usr/bin/env python3
"""Verify install build context and paths without compiling an engine."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
import unittest

REPOSITORY = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPOSITORY / "scripts/build/install.sh"


def run_install(
    temporary: str, tier: str, backend: str, machine: str | None = None,
    prefix: str = "relative prefix", extra: tuple[str, ...] = (),
    destdir: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], pathlib.Path]:
    """Run install.sh from outside the checkout with a recording cargo.

    `machine`, when given, is what a stand-in `uname -m` reports; `extra`
    follows the other arguments, and `destdir` becomes `DESTDIR`. A second
    call with the same `temporary` reuses the caller's directory.

    # Returns

    The finished process and the caller's directory.
    """
    caller = pathlib.Path(temporary) / "outside checkout"
    caller.mkdir(exist_ok=True)
    fakebin = caller / "fake bin"
    fakebin.mkdir(exist_ok=True)
    cargo = fakebin / "cargo"
    cargo.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['JANUS_INSTALL_TEST_LOG']).write_text(\n"
        "    json.dumps({'cwd': os.getcwd(), 'argv': sys.argv[1:],\n"
        "                'target': os.environ['CARGO_TARGET_DIR'],\n"
        "                'rustflags': os.environ.get('RUSTFLAGS'),\n"
        "                'leaked': [name for name in ('RUSTUP_TOOLCHAIN',\n"
        "                           'CARGO_BUILD_TARGET', 'CARGO_ENCODED_RUSTFLAGS')\n"
        "                           if name in os.environ]}))\n"
        "# Like Cargo, an explicit target triple moves the output one level down.\n"
        "release = pathlib.Path(os.environ['CARGO_TARGET_DIR'],\n"
        "                       os.environ.get('CARGO_BUILD_TARGET', ''), 'release')\n"
        "release.mkdir(parents=True, exist_ok=True)\n"
        "binary = release / 'janus'\n"
        "backend = os.environ['JANUS_INSTALL_TEST_BACKEND']\n"
        "binary.write_text('#!/bin/sh\\n'\n"
        "    'if [ \\\"${1-}\\\" = --version ]; then\\n'\n"
        "    f'    printf \\\"NNUE backend: {backend}\\\\n\\\"\\n'\n"
        "    'else\\n'\n"
        "    f'    printf \\\"info string NNUE backend: {backend}\\\\n\\\"\\n'\n"
        "    '    cat >/dev/null\\n'\n"
        "    'fi\\n')\n"
        "binary.chmod(0o755)\n"
    )
    cargo.chmod(0o755)
    if machine is not None:
        uname = fakebin / "uname"
        uname.write_text(f"#!/bin/sh\nprintf '%s\\n' {machine}\n")
        uname.chmod(0o755)
    environment = dict(os.environ)
    environment.update(
        {
            "PATH": str(fakebin) + os.pathsep + environment["PATH"],
            "CARGO_TARGET_DIR": "relative build",
            "JANUS_INSTALL_TEST_LOG": str(caller / "build.json"),
            "JANUS_INSTALL_TEST_BACKEND": backend,
        }
    )
    # A caller's toolchain override, target triple and encoded flags must
    # not reach the pinned tier build.
    environment["RUSTUP_TOOLCHAIN"] = "stable"
    environment["CARGO_BUILD_TARGET"] = "x86_64-unknown-linux-musl"
    environment["CARGO_ENCODED_RUSTFLAGS"] = "-Ctarget-cpu=native"
    environment.pop("DESTDIR", None)
    if destdir is not None:
        environment["DESTDIR"] = destdir
    result = subprocess.run(
        [
            "bash", str(SCRIPT), "--backend", tier,
            "--gpu-helper", "off", "--prefix", prefix, *extra,
        ],
        cwd=caller, env=environment, text=True, capture_output=True,
    )
    return result, caller


class InstallContextTest(unittest.TestCase):
    def test_feature_selection_reaches_cargo(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, caller = run_install(
                temporary, "scalar", "scalar", extra=("--features", "cnn,bt4"),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            arguments = json.loads((caller / "build.json").read_text())["argv"]
            self.assertEqual(arguments[-2:], ["--features", "cnn,bt4"])

    def test_external_invocation_preserves_paths_and_uses_repository_context(self) -> None:
        """Rust/Cargo discover repo configuration while caller paths stay local."""
        for tier, backend in (("scalar", "scalar"), ("avx2", "avx2")):
            with self.subTest(tier=tier), tempfile.TemporaryDirectory() as temporary:
                result, caller = run_install(temporary, tier, backend, "x86_64")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                recorded = json.loads((caller / "build.json").read_text())
                self.assertEqual(recorded["cwd"], str(REPOSITORY))
                self.assertEqual(recorded["leaked"], [])
                self.assertIn("+popcnt", recorded["rustflags"])
                target = caller / "relative build"
                if tier != "scalar":
                    target /= f"tier-{tier}"
                self.assertEqual(pathlib.Path(recorded["target"]), target)
                installed = caller / "relative prefix/bin/janus"
                self.assertTrue(installed.is_file())
                self.assertEqual(
                    installed.read_bytes(), (target / "release/janus").read_bytes()
                )

    def test_another_architecture_builds_the_portable_tier_without_x86_flags(self) -> None:
        # `popcnt` is an x86-64 feature: rustc warns that passing it elsewhere
        # "might be unsound", and the release workflow builds Apple silicon
        # without tier flags for that reason.
        for machine in ("arm64", "aarch64"):
            with self.subTest(machine=machine), tempfile.TemporaryDirectory() as temporary:
                result, caller = run_install(temporary, "auto", "scalar", machine)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Detected NNUE backend tier: scalar", result.stdout)
                recorded = json.loads((caller / "build.json").read_text())
                self.assertEqual(recorded["rustflags"], "")
                self.assertTrue((caller / "relative prefix/bin/janus").is_file())

    def test_a_vector_tier_is_refused_on_another_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, caller = run_install(temporary, "avx2", "avx2", "aarch64")
            self.assertEqual(result.returncode, 2)
            self.assertIn("needs an x86-64 CPU; this one is aarch64", result.stderr)
            self.assertFalse((caller / "build.json").exists())

class InstallLayoutTest(unittest.TestCase):
    """DESTDIR staging, the manifest, and `--uninstall` (JAN-PKG-04)."""

    PREFIX = "/opt/janus-install-test"

    def staged(self, temporary: str, *extra: str) -> tuple[subprocess.CompletedProcess[str], pathlib.Path]:
        stage = pathlib.Path(temporary) / "stage"
        result, _ = run_install(
            temporary, "scalar", "scalar", "x86_64", self.PREFIX, extra, str(stage)
        )
        return result, stage / self.PREFIX.lstrip("/")

    def test_a_staged_install_uninstalls_to_an_empty_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(pathlib.Path(self.PREFIX).exists(), "wrote outside DESTDIR")
            manifest = (root / "share/janus/install-manifest.txt").read_text().split()
            directories = [entry for entry in manifest if entry.startswith("dir:")]
            files = [entry for entry in manifest if not entry.startswith("dir:")]
            # The prefix itself is the caller's, so only what lies under it.
            self.assertEqual(
                directories,
                ["dir:bin", "dir:share", "dir:share/doc", "dir:share/doc/janus",
                 "dir:share/janus"],
            )
            self.assertEqual(files[0], "bin/janus")
            self.assertIn("share/doc/janus/LICENSE.txt", files)
            self.assertIn("share/doc/janus/README.md", files)
            for entry in files:
                self.assertTrue((root / entry).is_file(), entry)
            self.assertEqual(
                (root / "share/doc/janus/LICENSE.txt").read_bytes(),
                (REPOSITORY / "LICENSE.txt").read_bytes(),
            )

            result, root = self.staged(temporary, "--uninstall")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(sorted(root.iterdir()), [])

    def test_uninstall_without_a_manifest_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, _ = self.staged(temporary, "--uninstall")
            self.assertEqual(result.returncode, 2)
            self.assertIn("nothing to uninstall", result.stderr)

    def test_a_relative_prefix_under_destdir_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, _ = run_install(
                temporary, "scalar", "scalar", "x86_64", "relative", (), temporary
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("prefix must be absolute", result.stderr)

    def test_a_manifest_entry_outside_the_prefix_removes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            decoy = root.parent / "decoy"
            decoy.write_text("not Janus's")
            manifest = root / "share/janus/install-manifest.txt"
            manifest.write_text("bin/janus\n../decoy\n")
            result, _ = self.staged(temporary, "--uninstall")
            self.assertEqual(result.returncode, 2)
            self.assertIn("refusing manifest entry '../decoy'", result.stderr)
            self.assertTrue(decoy.is_file())
            self.assertTrue((root / "bin/janus").is_file())

    def test_a_directory_entry_outside_the_prefix_removes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            decoy = root.parent / "decoy"
            decoy.mkdir()
            manifest = root / "share/janus/install-manifest.txt"
            manifest.write_text("bin/janus\ndir:../decoy\n")
            result, _ = self.staged(temporary, "--uninstall")
            self.assertEqual(result.returncode, 2)
            self.assertIn("refusing manifest entry 'dir:../decoy'", result.stderr)
            self.assertTrue(decoy.is_dir())
            self.assertTrue((root / "bin/janus").is_file())

    def test_a_manifest_entry_naming_a_directory_removes_nothing(self) -> None:
        # `rm -f` refuses a directory, and a path through a file, so either
        # would stop the uninstall halfway, after the entries before it.
        for entry in ("bin/", "bin", "share/doc/janus/README.md/"):
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as temporary:
                result, root = self.staged(temporary)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                manifest = root / "share/janus/install-manifest.txt"
                lines = manifest.read_text().splitlines()
                lines.insert(lines.index("bin/janus") + 1, entry)
                manifest.write_text("\n".join(lines) + "\n")
                before = sorted(root.rglob("*"))
                result, _ = self.staged(temporary, "--uninstall")
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(f"refusing manifest entry '{entry}'", result.stderr)
                self.assertEqual(sorted(root.rglob("*")), before)

    def assert_uninstall_refuses(
        self, temporary: str, root: pathlib.Path, entry: str, reason: str = ""
    ) -> None:
        """Append `entry` to the manifest and require `--uninstall` to refuse
        it, naming it, before anything under or outside the prefix is gone."""
        manifest = root / "share/janus/install-manifest.txt"
        manifest.write_text(manifest.read_text() + entry + "\n")
        outside = pathlib.Path(temporary) / "outside"
        before = sorted(root.rglob("*")) + sorted(outside.rglob("*"))
        result, _ = self.staged(temporary, "--uninstall")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(f"refusing manifest entry '{entry}'{reason}", result.stderr)
        self.assertEqual(sorted(root.rglob("*")) + sorted(outside.rglob("*")), before)

    def test_a_file_the_install_never_writes_is_refused(self) -> None:
        # With --prefix /usr/local an edited manifest could otherwise remove
        # bin/python3 (JAN-REVIEW-INSTALL-MANIFEST-SET).
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            (root / "bin/other-tool").write_text("someone else's")
            self.assert_uninstall_refuses(temporary, root, "bin/other-tool")

    def test_a_directory_the_install_never_creates_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            (root / "lib").mkdir()
            self.assert_uninstall_refuses(temporary, root, "dir:lib")

    def test_a_path_through_a_symlinked_directory_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            outside = pathlib.Path(temporary) / "outside"
            outside.mkdir()
            (outside / "victim").write_text("not Janus's")
            (root / "share/x").symlink_to(outside)
            self.assert_uninstall_refuses(temporary, root, "share/x/victim")

    def test_an_installed_path_whose_directory_leaves_the_prefix_is_refused(self) -> None:
        # The entry is one install.sh writes, but its directory was replaced by
        # a link out of the prefix, so `rm -f` would follow it.
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            outside = pathlib.Path(temporary) / "outside"
            outside.mkdir()
            (outside / "README.md").write_text("not Janus's")
            docs = root / "share/doc/janus"
            for item in docs.iterdir():
                item.unlink()
            docs.rmdir()
            docs.symlink_to(outside)
            manifest = root / "share/janus/install-manifest.txt"
            entries = manifest.read_text().splitlines()
            manifest.write_text(
                "\n".join(e for e in entries if not e.startswith("share/doc/janus/")) + "\n"
            )
            self.assert_uninstall_refuses(
                temporary, root, "share/doc/janus/README.md", ": its directory is outside"
            )

    def test_directories_that_predate_the_install_survive_its_uninstall(self) -> None:
        # Debian ships an empty /usr/local/bin, for one.
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary) / "stage" / self.PREFIX.lstrip("/")
            (root / "bin").mkdir(parents=True)
            (root / "share/doc").mkdir(parents=True)
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = (root / "share/janus/install-manifest.txt").read_text().split()
            self.assertEqual(
                [entry for entry in manifest if entry.startswith("dir:")],
                ["dir:share/doc/janus", "dir:share/janus"],
            )

            result, root = self.staged(temporary, "--uninstall")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                sorted(root.rglob("*")),
                [root / "bin", root / "share", root / "share/doc"],
            )

    def test_a_manifest_without_directory_entries_still_uninstalls(self) -> None:
        # Earlier installs recorded files only, so nothing says which of the
        # shared directories they created: only Janus's own are removed.
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = root / "share/janus/install-manifest.txt"
            files = [
                line for line in manifest.read_text().splitlines()
                if not line.startswith("dir:")
            ]
            manifest.write_text("\n".join(files) + "\n")
            result, root = self.staged(temporary, "--uninstall")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                sorted(root.rglob("*")),
                [root / "bin", root / "share", root / "share/doc"],
            )

    def test_a_reinstall_keeps_the_directories_the_first_install_created(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            # Something else keeps bin/ in use across the reinstall.
            other = root / "bin/other"
            other.write_text("not Janus's")
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = (root / "share/janus/install-manifest.txt").read_text().split()
            self.assertIn("dir:bin", manifest)
            other.unlink()
            result, root = self.staged(temporary, "--uninstall")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(sorted(root.iterdir()), [])

    def test_a_reinstall_drops_what_it_no_longer_installs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            # As if an earlier install had built the GPU helper.
            helper = root / "bin/janus-bt4-opencl"
            helper.write_text("helper")
            manifest = root / "share/janus/install-manifest.txt"
            manifest.write_text(manifest.read_text() + "bin/janus-bt4-opencl\n")
            result, root = self.staged(temporary)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(helper.exists())
            self.assertNotIn("janus-bt4-opencl", manifest.read_text())


if __name__ == "__main__":
    unittest.main()
