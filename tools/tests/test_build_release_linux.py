#!/usr/bin/env python3
"""Plan-mode tests for the containerised Linux release build.

The real build needs Docker and minutes per tier, so these drive
`--print-plan` with a stand-in `rustc` and check what would run: one container
per tier, the tier's own `RUSTFLAGS` from `backend_tier.sh`, the source and the
toolchain mounted read-only, and the refusals that keep a development tree or
an unpinned toolchain out of a release.
"""

from __future__ import annotations

import os
import pathlib
import shlex
import subprocess
import tempfile
import textwrap
import unittest

REPOSITORY = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPOSITORY / "scripts/build/build_release_linux.sh"


class PlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.scratch.name)
        self.tree = root / "tree"
        (self.tree / "crates/janus-uci/src").mkdir(parents=True)
        (self.tree / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
        (self.tree / "rust-toolchain.toml").write_text(
            '[toolchain]\nchannel = "1.97.1"\n', encoding="utf-8"
        )
        (self.tree / "crates/janus-uci/src/main.rs").touch()
        self.version_file = self.tree / "crates/janus-uci/version.txt"
        self.version_file.write_text("2026-10-04\n", encoding="utf-8")
        self.sysroot = root / "toolchains/1.97.1-x86_64-unknown-linux-gnu"
        (self.sysroot / "bin").mkdir(parents=True)
        (self.sysroot / "bin/cargo").write_text("#!/bin/sh\n", encoding="utf-8")
        (self.sysroot / "bin/cargo").chmod(0o755)
        fake = root / "fake-bin"
        fake.mkdir()
        (fake / "rustc").write_text(
            '#!/bin/sh\nif [ "$1" = -vV ]; then\n'
            '  printf "host: %s\\n" "${JANUS_TEST_HOST:-x86_64-unknown-linux-gnu}"\n'
            f'else\n  echo "{self.sysroot}"\nfi\n', encoding="utf-8"
        )
        (fake / "rustc").chmod(0o755)
        self.env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}
        self.env.pop("JANUS_DOCKER_CPUSET", None)
        self.env.pop("JANUS_SOURCE_COMMIT", None)
        self.env.pop("JANUS_TEST_HOST", None)
        self.out = root / "out"

    def tearDown(self) -> None:
        self.scratch.cleanup()

    def plan(self, *tiers: str, **extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCRIPT), str(self.tree), str(self.out), *tiers, "--print-plan"],
            env={**self.env, **extra},
            text=True,
            capture_output=True,
            check=False,
        )

    def test_each_tier_gets_one_container_with_its_own_flags(self) -> None:
        result = self.plan("scalar", "avx2")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertTrue(lines[0].startswith("docker build -q -t janus-release-build:glibc228"))
        runs = [line for line in lines if line.startswith("docker run")]
        self.assertEqual(len(runs), 2)
        self.assertIn(r"RUSTFLAGS=-C\ target-feature=+popcnt", runs[0])
        self.assertIn(r"RUSTFLAGS=-C\ target-cpu=x86-64-v3\ -C\ target-feature=+popcnt", runs[1])
        for run in runs:
            self.assertIn(f"{self.tree}:/src:ro", run)
            self.assertIn(f"{self.sysroot}:/toolchain:ro", run)
            self.assertIn("--user", run)
            self.assertTrue(run.endswith("cargo build --release --locked --offline -p janus-uci "))
            self.assertNotIn("--cpuset-cpus", run)

    def test_custom_features_reach_cargo_in_the_container(self) -> None:
        result = self.plan("scalar", "--features=cnn,gpu")
        self.assertEqual(result.returncode, 0, result.stderr)
        command = next(line for line in result.stdout.splitlines() if line.startswith("docker run"))
        self.assertEqual(shlex.split(command)[-4:], ["-p", "janus-uci", "--features", "cnn,gpu"])
        result = self.plan("scalar", "--features=research-tools")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("invalid --features list", result.stderr)

    def test_a_relative_output_directory_is_mounted_by_absolute_path(self) -> None:
        result = subprocess.run(
            ["bash", str(SCRIPT), str(self.tree), "out", "scalar", "--print-plan"],
            cwd=self.tree.parent,
            env=self.env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"{self.tree.parent.resolve()}/out/target-scalar:/target", result.stdout)
        self.assertNotIn(" out/target-scalar:/target", result.stdout)

    def test_all_four_tiers_are_built_by_default(self) -> None:
        result = self.plan()
        self.assertEqual(result.returncode, 0, result.stderr)
        runs = [line for line in result.stdout.splitlines() if line.startswith("docker run")]
        self.assertEqual(len(runs), 4)
        self.assertIn("target-avx512-novnni:/target", runs[2])

    def test_aarch64_builds_one_native_scalar_artifact_without_x86_flags(self) -> None:
        result = self.plan(JANUS_TEST_HOST="aarch64-unknown-linux-gnu", RUSTFLAGS="-C target-cpu=native")
        self.assertEqual(result.returncode, 0, result.stderr)
        runs = [line for line in result.stdout.splitlines() if line.startswith("docker run")]
        self.assertEqual(len(runs), 1)
        self.assertIn("--platform linux/arm64", result.stdout)
        self.assertIn("janus-release-build:glibc228-aarch64", result.stdout)
        self.assertIn("-e RUSTFLAGS= ", runs[0])
        self.assertNotIn("target-feature", runs[0])
        self.assertNotIn("target-cpu", runs[0])
        self.assertIn(f"{self.out}/janus-linux-aarch64", result.stdout)
        self.assertNotIn("janus-linux-aarch64-scalar", result.stdout)
        self.assertNotIn("janus-linux-x86_64", result.stdout)

    def test_aarch64_refuses_x86_tiers_and_duplicate_scalar_outputs(self) -> None:
        for tiers in (("avx2",), ("scalar", "avx512"), ("scalar", "scalar")):
            with self.subTest(tiers=tiers):
                result = self.plan(*tiers, JANUS_TEST_HOST="aarch64-unknown-linux-gnu")
                self.assertEqual(result.returncode, 2)
                self.assertIn("aarch64 supports only one scalar build", result.stderr)

    def test_unsupported_native_compilers_are_refused(self) -> None:
        for host in ("riscv64gc-unknown-linux-gnu", "aarch64-apple-darwin", "x86_64-unknown-linux-musl", ""):
            with self.subTest(host=host):
                result = self.plan(JANUS_TEST_HOST=host or "missing-host")
                self.assertEqual(result.returncode, 2)
                self.assertIn("unsupported native toolchain host", result.stderr)

    def test_a_cpu_set_confines_the_containers(self) -> None:
        result = self.plan("scalar", JANUS_DOCKER_CPUSET="0-3,6-7")
        self.assertIn("--cpuset-cpus 0-3\\,6-7", result.stdout)

    def test_the_source_commit_reaches_every_container_only_when_set(self) -> None:
        commit = "0123456789abcdef0123456789abcdef01234567"
        runs = [line for line in self.plan("scalar", "avx2", JANUS_SOURCE_COMMIT=commit).stdout.splitlines()
                if line.startswith("docker run")]
        self.assertEqual(len(runs), 2)
        for run in runs:
            self.assertIn(f"-e JANUS_SOURCE_COMMIT={commit} ", run)
        self.assertNotIn("JANUS_SOURCE_COMMIT", self.plan("scalar").stdout)

    def test_a_source_commit_that_is_not_a_full_id_is_refused(self) -> None:
        for wrong in ("0123456789ab", "0123456789abcdef0123456789abcdef0123456 ", "main"):
            with self.subTest(wrong=wrong):
                result = self.plan("scalar", JANUS_SOURCE_COMMIT=wrong)
                self.assertEqual(result.returncode, 2)
                self.assertIn("not a full commit id", result.stderr)

    def test_a_development_tree_is_refused(self) -> None:
        self.version_file.write_text("2026-10-04-dev\n", encoding="utf-8")
        result = self.plan("scalar")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not an exported tree", result.stderr)

    def test_an_unknown_tier_is_refused(self) -> None:
        result = self.plan("avx1024")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown tier: avx1024", result.stderr)

    def test_a_toolchain_other_than_the_pinned_one_is_refused(self) -> None:
        (self.tree / "rust-toolchain.toml").write_text(
            '[toolchain]\nchannel = "1.80.0"\n', encoding="utf-8"
        )
        result = self.plan("scalar")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not the tree's pinned 1.80.0", result.stderr)

    def test_missing_arguments_print_usage(self) -> None:
        result = subprocess.run(
            ["bash", str(SCRIPT), str(self.tree)], text=True, capture_output=True, check=False
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)


class WorkflowSmokeTest(unittest.TestCase):
    """Execute the workflow's shell to distinguish missing and broken ARM archives."""

    def smoke(self, arch: str, archive: bool, status: int = 0) -> subprocess.CompletedProcess[str]:
        template = REPOSITORY / "release/public/.github/workflows/release.yml"
        workflow_path = template if template.is_file() else REPOSITORY / ".github/workflows/release.yml"
        workflow = workflow_path.read_text(encoding="utf-8")
        step = workflow.split("      - name: Every archive this runner can execute passes\n", 1)[1]
        body = step.split("        run: |\n", 1)[1]
        lines = []
        for line in body.splitlines():
            if line and not line.startswith("          "):
                break
            lines.append(line)
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "dist").mkdir()
            if archive:
                (root / "dist/janus-2026-10-13-linux-aarch64.tar.gz").touch()
            (root / "bin").mkdir()
            python = root / "bin/python3"
            python.write_text(f"#!/bin/sh\nexit {status}\n", encoding="utf-8")
            python.chmod(0o755)
            return subprocess.run(
                ["bash", "-e", "-c", textwrap.dedent("\n".join(lines))],
                cwd=root, env={**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
                               "RUNNER_OS": "Linux", "RUNNER_ARCH": arch},
                text=True, capture_output=True, check=False,
            )

    def test_only_an_absent_optional_arm_archive_skips(self) -> None:
        result = self.smoke("ARM64", archive=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("optional Linux aarch64 archive absent", result.stdout)
        self.assertEqual(self.smoke("X64", archive=False).returncode, 1)

    def test_a_present_arm_archive_must_pass_native_smoke(self) -> None:
        self.assertEqual(self.smoke("ARM64", archive=True).returncode, 0)
        for status in (1, 2, 3):
            with self.subTest(status=status):
                self.assertEqual(self.smoke("ARM64", archive=True, status=status).returncode, 1)


if __name__ == "__main__":
    unittest.main()
