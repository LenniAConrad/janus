#!/usr/bin/env python3
"""Auto tiers must satisfy the whole compiler profile on feature-masked hosts."""

from __future__ import annotations

import os
import pathlib
import subprocess
import unittest

SCRIPT = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "backend_tier.sh")
V3_FLAGS = {
    "avx", "avx2", "bmi1", "bmi2", "cx16", "f16c", "fma", "fxsr",
    "lahf_lm", "abm", "movbe", "popcnt", "sse", "sse2", "pni",
    "sse4_1", "sse4_2", "ssse3", "xsave",
}
V4_FLAGS = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}


def detect(flags: set[str], architecture: str = "x86_64") -> str:
    """Feed one deterministic Linux flag line without changing the real host."""
    environment = dict(os.environ)
    environment["JANUS_TEST_FLAGS"] = " ".join(sorted(flags))
    environment["JANUS_TEST_ARCH"] = architecture
    result = subprocess.run(
        [
            "bash", "-c",
            'source "$1"\n'
            'uname() { printf "%s\\n" "$JANUS_TEST_ARCH"; }\n'
            'grep() { printf "flags : %s\\n" "$JANUS_TEST_FLAGS"; }\n'
            "janus_detect_backend_tier\n",
            "backend-tier-test", str(SCRIPT),
        ],
        env=environment, text=True, capture_output=True, check=True,
    )
    return result.stdout.strip()


def runnable(flags: set[str]) -> dict[str, bool]:
    """Ask janus_host_runs_tier about every tier for one fake flag line."""
    environment = dict(os.environ)
    environment["JANUS_TEST_FLAGS"] = " ".join(sorted(flags))
    result = subprocess.run(
        [
            "bash", "-c",
            'source "$1"\n'
            'uname() { printf "x86_64\\n"; }\n'
            'grep() { printf "flags : %s\\n" "$JANUS_TEST_FLAGS"; }\n'
            "for tier in scalar avx2 avx512-novnni avx512; do\n"
            '  if janus_host_runs_tier "$tier"; then echo "$tier 1"; else echo "$tier 0"; fi\n'
            "done\n",
            "backend-tier-test", str(SCRIPT),
        ],
        env=environment, text=True, capture_output=True, check=True,
    )
    return {tier: flag == "1" for tier, flag in (line.split() for line in result.stdout.splitlines())}


@unittest.skipUnless(pathlib.Path("/proc/cpuinfo").is_file(), "Linux CPU flag fixtures")
class AutoTierTest(unittest.TestCase):
    def test_complete_profiles_select_the_expected_tier(self) -> None:
        for flags, expected in [
            ({"popcnt"}, "scalar"),
            (V3_FLAGS, "avx2"),
            (V3_FLAGS | V4_FLAGS, "avx512-novnni"),
            (V3_FLAGS | V4_FLAGS | {"avx512_vnni"}, "avx512"),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(detect(flags), expected)

    def test_auto_requires_every_v3_prerequisite_even_with_avx512(self) -> None:
        full = V3_FLAGS | V4_FLAGS | {"avx512_vnni"}
        for missing in sorted(V3_FLAGS):
            with self.subTest(missing=missing):
                self.assertEqual(detect(full - {missing}), "scalar")

    def test_auto_falls_back_when_a_v4_prerequisite_is_masked(self) -> None:
        full = V3_FLAGS | V4_FLAGS | {"avx512_vnni"}
        for missing in sorted(V4_FLAGS):
            with self.subTest(missing=missing):
                self.assertEqual(detect(full - {missing}), "avx2")

    def test_gate_legs_follow_the_detected_tier(self) -> None:
        """A masked v3 prerequisite skips every vector leg, even with AVX-512."""
        full = V3_FLAGS | V4_FLAGS | {"avx512_vnni"}
        self.assertEqual(
            runnable(full),
            {"scalar": True, "avx2": True, "avx512-novnni": True, "avx512": True},
        )
        self.assertEqual(
            runnable(full - {"bmi2"}),
            {"scalar": True, "avx2": False, "avx512-novnni": False, "avx512": False},
        )
        self.assertEqual(
            runnable(V3_FLAGS | V4_FLAGS),
            {"scalar": True, "avx2": True, "avx512-novnni": True, "avx512": False},
        )

    def test_linux_feature_aliases_are_accepted(self) -> None:
        aliases = (V3_FLAGS - {"pni", "abm"}) | {"sse3", "lzcnt"}
        self.assertEqual(detect(aliases), "avx2")

    def test_non_x86_hosts_keep_the_scalar_fallback(self) -> None:
        self.assertEqual(detect(V3_FLAGS | V4_FLAGS, "aarch64"), "scalar")


# `sysctl -n` output of an Ice Lake Intel Mac, one list per name, in the order
# `backend_tier.sh` asks for them (flag names as Darwin spells them).
DARWIN_FEATURES = (
    "FPU VME DE PSE TSC MSR PAE MCE CX8 APIC SEP MTRR PGE MCA CMOV PAT PSE36 CLFSH DS "
    "ACPI MMX FXSR SSE SSE2 SS HTT TM PBE SSE3 PCLMULQDQ DTES64 MON DSCPL VMX SMX EST "
    "TM2 SSSE3 FMA CX16 TPR PDCM SSE4.1 SSE4.2 x2APIC MOVBE POPCNT AES PCID XSAVE "
    "OSXSAVE SEGLIM64 TSCTMR AVX1.0 RDRAND F16C"
)
DARWIN_LEAF7_V3 = "RDWRFSGS TSC_THREAD_OFFSET SGX BMI1 AVX2 SMEP BMI2 ERMS INVPCID FPU_CSDS"
DARWIN_LEAF7_V4 = "AVX512F AVX512DQ AVX512IFMA AVX512CD AVX512BW AVX512VL"
DARWIN_EXTFEATURES = "SYSCALL XD 1GBPAGE EM64T LAHF LZCNT PREFETCHW RDTSCP TSCI"


def detect_darwin(
    features: str, leaf7: str, extfeatures: str, architecture: str = "x86_64"
) -> str:
    """Feed Darwin `sysctl` lists to the detector on any host.

    # Arguments
    * `features` - `machdep.cpu.features` text
    * `leaf7` - `machdep.cpu.leaf7_features` text
    * `extfeatures` - `machdep.cpu.extfeatures` text
    * `architecture` - what `uname -m` reports

    # Returns
    The tier the detector selects.
    """
    environment = dict(os.environ)
    environment.update(
        JANUS_TEST_ARCH=architecture,
        JANUS_TEST_FEATURES=features,
        JANUS_TEST_LEAF7=leaf7,
        JANUS_TEST_EXT=extfeatures,
    )
    result = subprocess.run(
        [
            "bash", "-c",
            'source "$1"\n'
            'uname() { if [[ ${1-} == -s ]]; then echo Darwin; else echo "$JANUS_TEST_ARCH"; fi; }\n'
            'sysctl() {\n'
            '  shift\n'
            '  for name in "$@"; do\n'
            '    case $name in\n'
            '      machdep.cpu.features) echo "$JANUS_TEST_FEATURES" ;;\n'
            '      machdep.cpu.leaf7_features) echo "$JANUS_TEST_LEAF7" ;;\n'
            '      machdep.cpu.extfeatures) echo "$JANUS_TEST_EXT" ;;\n'
            '    esac\n'
            '  done\n'
            '}\n'
            "janus_detect_backend_tier\n",
            "backend-tier-test", str(SCRIPT),
        ],
        env=environment, text=True, capture_output=True, check=True,
    )
    return result.stdout.strip()


class DarwinTierTest(unittest.TestCase):
    """macOS reads `sysctl`, not /proc/cpuinfo (JAN-BUILD-06); no Mac is needed."""

    def test_intel_mac_tiers_follow_the_sysctl_lists(self) -> None:
        v3 = (DARWIN_FEATURES, DARWIN_LEAF7_V3, DARWIN_EXTFEATURES)
        self.assertEqual(detect_darwin(*v3), "avx2")
        v4 = (DARWIN_FEATURES, f"{DARWIN_LEAF7_V3} {DARWIN_LEAF7_V4}", DARWIN_EXTFEATURES)
        self.assertEqual(detect_darwin(*v4), "avx512-novnni")
        vnni = (
            DARWIN_FEATURES,
            f"{DARWIN_LEAF7_V3} {DARWIN_LEAF7_V4} AVX512VNNI",
            DARWIN_EXTFEATURES,
        )
        self.assertEqual(detect_darwin(*vnni), "avx512")

    def test_a_missing_v3_feature_is_scalar(self) -> None:
        # Each is a v3 prerequisite spelled the Darwin way; dropping any one must demote.
        for token, where in (
            ("AVX1.0", 0), ("SSE4.1", 0), ("MOVBE", 0), ("F16C", 0), ("FMA", 0),
            ("AVX2", 1), ("BMI1", 1), ("BMI2", 1), ("LZCNT", 2), ("LAHF", 2),
        ):
            with self.subTest(missing=token):
                lists = [DARWIN_FEATURES, DARWIN_LEAF7_V3, DARWIN_EXTFEATURES]
                lists[where] = " ".join(w for w in lists[where].split() if w != token)
                self.assertEqual(detect_darwin(*lists), "scalar")

    def test_apple_silicon_and_empty_sysctl_stay_scalar(self) -> None:
        v3 = (DARWIN_FEATURES, DARWIN_LEAF7_V3, DARWIN_EXTFEATURES)
        self.assertEqual(detect_darwin(*v3, architecture="arm64"), "scalar")
        self.assertEqual(detect_darwin("", "", ""), "scalar")


if __name__ == "__main__":
    unittest.main()
