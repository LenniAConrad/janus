//! Baseline x86-64 probe built with the pinned Rust compiler before selecting
//! Windows Cargo target flags. It uses the engine's own host detection.

mod cpu_tier;

/// Writes the detected release tier as one token for the PowerShell installer.
fn main() {
    println!("{}", cpu_tier::fastest_cpu_tier().name());
}
