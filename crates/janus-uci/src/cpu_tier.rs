//! x86-64 release CPU tiers shared by UCI reporting and the Windows build probe.

use std::fmt;

/// Instruction-set floors in order of increasing capability.
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum CpuTier {
    /// The CPU lacks the portable release's POPCNT instruction.
    BelowScalar,
    /// The portable build with POPCNT and scalar NNUE.
    Scalar,
    /// The x86-64-v3 profile with AVX2 NNUE.
    Avx2,
    /// The x86-64-v4 profile with AVX-512 NNUE.
    Avx512,
    /// The x86-64-v4 profile with VNNI accelerated NNUE.
    Avx512Vnni,
}

/// Maps each tier to its installer token and the NNUE backend it runs.
///
/// The rows follow the order of the [`CpuTier`] discriminants.
pub(super) const TIER_NAMES: [(CpuTier, &str, Option<&str>); 5] = [
    (CpuTier::BelowScalar, "none", None),
    (CpuTier::Scalar, "scalar", Some("scalar")),
    (CpuTier::Avx2, "avx2", Some("avx2")),
    (CpuTier::Avx512, "avx512-novnni", Some("avx512")),
    (CpuTier::Avx512Vnni, "avx512", Some("avx512-vnni")),
];

impl CpuTier {
    /// Identifier used by release archives and installer profile selection.
    pub(super) const fn name(self) -> &'static str {
        TIER_NAMES[self as usize].1
    }
}

impl fmt::Display for CpuTier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())?;
        if let Some(backend) = TIER_NAMES[*self as usize].2 {
            write!(formatter, " (NNUE backend: {backend})")?;
        }
        Ok(())
    }
}

/// Detects the most capable usable release tier with Rust's CPU and OS
/// register-state checks. Compile the installer probe for baseline x86-64:
/// detection assumes any feature enabled at compile time is available.
pub(super) fn fastest_cpu_tier() -> CpuTier {
    use std::arch::is_x86_feature_detected as has;
    let v2 = has!("sse3")
        && has!("ssse3")
        && has!("sse4.1")
        && has!("sse4.2")
        && has!("popcnt")
        && has!("cmpxchg16b");
    let v3 = v2
        && has!("avx")
        && has!("avx2")
        && has!("bmi1")
        && has!("bmi2")
        && has!("f16c")
        && has!("fma")
        && has!("lzcnt")
        && has!("movbe")
        && has!("xsave");
    let v4 = v3
        && has!("avx512f")
        && has!("avx512bw")
        && has!("avx512cd")
        && has!("avx512dq")
        && has!("avx512vl");
    if v4 && has!("avx512vnni") {
        CpuTier::Avx512Vnni
    } else if v4 {
        CpuTier::Avx512
    } else if v3 {
        CpuTier::Avx2
    } else if has!("popcnt") {
        CpuTier::Scalar
    } else {
        CpuTier::BelowScalar
    }
}
