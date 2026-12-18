//! Enables opt-in modules only in source trees that carry their implementation.

use std::env;
use std::path::Path;

/// Maps each Cargo feature to its Rust cfg and an excluded module entry point.
const PRIVATE_FEATURES: [(&str, &str, &str); 2] = [
    (
        "CARGO_FEATURE_RESEARCH_TOOLS",
        "janus_research_tools",
        "src/state_image.rs",
    ),
    (
        "CARGO_FEATURE_SEARCH_STATS",
        "janus_search_stats",
        "src/alpha_beta/search_stats.rs",
    ),
];

/// Public snapshots keep the manifest but omit the private implementation files.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for (feature, cfg, entry) in PRIVATE_FEATURES {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
        if env::var_os(feature).is_some() {
            // Watch the directory even if an entry is absent so a checkout
            // change in the same build directory can enable the module again.
            println!("cargo:rerun-if-changed=src");
            if Path::new(entry).is_file() {
                println!("cargo:rustc-cfg={cfg}");
            }
        }
    }
}
