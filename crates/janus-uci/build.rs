//! Build script that records the version and source identity for `janus --version`.
//!
//! A development build reports `<last release>-dev+<revision>` through
//! `janus --version`, so builds of different
//! commits can be told apart. The revision comes from `git rev-parse` in the
//! source checkout and is `unknown` when there is no checkout, no Git, or a
//! repository whose root is not this workspace's (a copy of the tree inside
//! another project). A dated snapshot uses its recorded date. A build can
//! supply the release date and source commit through the build environment.

use std::env;
use std::path::Path;
use std::process::Command;

/// The last published date with a development suffix, or this snapshot's date.
const SOURCE_VERSION: &str = include_str!("version.txt");

/// Checks the canonical calendar-date format used by release tags.
fn is_release_date(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    if !bytes[..4]
        .iter()
        .chain(&bytes[5..7])
        .chain(&bytes[8..])
        .all(u8::is_ascii_digit)
    {
        return false;
    }
    let year = value[..4].parse::<u16>().expect("four ASCII digits");
    let month = value[5..7].parse::<u8>().expect("two ASCII digits");
    let day = value[8..].parse::<u8>().expect("two ASCII digits");
    let days = match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => return false,
    };
    year != 0 && (1..=days).contains(&day)
}

/// Used for running one read-only Git query from the package directory.
///
/// # Arguments
///
/// * `arguments` - the arguments passed to `git`
///
/// # Returns
///
/// The trimmed standard output, or `None` when Git is missing, fails, or
/// prints nothing.
fn git(arguments: &[&str]) -> Option<String> {
    let mut command = Command::new("git");
    command.args(arguments);
    // A `GIT_DIR` or `GIT_WORK_TREE` inherited from a hook or another tool
    // would name a different repository than the one holding this file.
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("GIT_") {
            command.env_remove(name);
        }
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

/// Returns the development revision and watches the files whose changes make it stale.
///
/// A commit moves the branch reference rather than `HEAD`, so both are
/// watched, along with `packed-refs`. After `git pack-refs` the branch has no
/// file of its own until the next commit creates one, which nothing watched
/// yet, so the `HEAD` reflog, which every commit and checkout appends to, is
/// watched too. Only files that exist are named: Cargo treats a missing
/// watched file as always changed.
fn development_revision() -> String {
    // Run from this package's directory, the prefix proves the repository is
    // this workspace rather than one the tree was copied into.
    let ours = git(&["rev-parse", "--show-prefix"]).as_deref() == Some("crates/janus-uci/");
    let revision = ours
        .then(|| git(&["rev-parse", "--short=12", "HEAD"]))
        .flatten()
        .unwrap_or_else(|| "unknown".to_owned());
    let mut watched = vec![
        "HEAD".to_owned(),
        "packed-refs".to_owned(),
        "logs/HEAD".to_owned(),
    ];
    watched.extend(git(&["symbolic-ref", "-q", "HEAD"]));
    for name in &watched {
        if let Some(file) = git(&["rev-parse", "--git-path", name]) {
            if Path::new(&file).exists() {
                println!("cargo:rerun-if-changed={file}");
            }
        }
    }
    revision
}

/// Select the optional SMALLNNUE input. Cargo runs this script in the
/// package directory, while Make paths start at the workspace root.
fn embedded_network() {
    println!("cargo:rustc-check-cfg=cfg(janus_embedded_nnue)");
    println!("cargo:rerun-if-env-changed=JANUS_EMBED_NNUE");
    let Some(name) = env::var_os("JANUS_EMBED_NNUE").filter(|s| !s.is_empty()) else {
        return;
    };
    println!("cargo:rerun-if-env-changed=JANUS_DEFAULT_EVAL_FILE");
    assert!(
        env::var_os("JANUS_DEFAULT_EVAL_FILE")
            .unwrap_or_default()
            .is_empty(),
        "choose either an embedded network or a runtime default path"
    );
    let package = env::current_dir().expect("cannot resolve package directory");
    let file = package.join("../..").join(name);
    let path = file.to_str().expect("EMBED_NNUE path must be UTF-8");
    assert!(!path.contains(['\r', '\n']), "invalid EMBED_NNUE path");
    assert!(file.is_file(), "EMBED_NNUE must name a regular file");
    println!("cargo:rerun-if-changed={path}");
    println!("cargo:rustc-env=JANUS_EMBEDDED_PATH={path}");
    println!("cargo:rustc-cfg=janus_embedded_nnue");
}

/// Emits compile-time identity and watches the inputs for the next Cargo invocation.
fn main() {
    embedded_network();
    println!("cargo:rustc-check-cfg=cfg(janus_uci_tuning)");
    if env::var_os("CARGO_FEATURE_RESEARCH_UCI_TUNING").is_some() {
        // Public snapshots omit the tuning directory. Watch its parent so
        // restoring or removing it in the same checkout refreshes this cfg.
        println!("cargo:rerun-if-changed=src");
        if Path::new("src/tuning/options.rs").is_file() {
            println!("cargo:rustc-cfg=janus_uci_tuning");
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=version.txt");
    println!("cargo:rerun-if-env-changed=JANUS_RELEASE_DATE");
    println!("cargo:rerun-if-env-changed=JANUS_SOURCE_COMMIT");
    let version = SOURCE_VERSION.trim();
    let development = version.ends_with("-dev");
    if let Some(date) = env::var_os("JANUS_RELEASE_DATE") {
        let date = date.to_str().expect("JANUS_RELEASE_DATE must use ASCII");
        assert!(
            is_release_date(date),
            "JANUS_RELEASE_DATE must be a calendar date in YYYY-MM-DD form"
        );
        assert!(
            development || date == version,
            "JANUS_RELEASE_DATE disagrees with version.txt"
        );
        stamp_release(date);
    } else if development {
        let revision = development_revision();
        println!("cargo:rustc-env=JANUS_ENGINE_VERSION={version}+{revision}");
        println!("cargo:rustc-env=JANUS_BUILD_COMMIT={revision}");
    } else {
        assert!(
            is_release_date(version),
            "version.txt must name a calendar date"
        );
        stamp_release(version);
    }
}

/// Keeps the version date and the caller's optional full commit ID in the binary.
fn stamp_release(date: &str) {
    let commit = env::var_os("JANUS_SOURCE_COMMIT");
    let commit = commit.as_deref().map_or("unrecorded", |commit| {
        let commit = commit.to_str().expect("JANUS_SOURCE_COMMIT must use ASCII");
        assert!(
            matches!(commit.len(), 40 | 64)
                && commit
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')),
            "JANUS_SOURCE_COMMIT must be a full lowercase hexadecimal commit ID"
        );
        commit
    });
    println!("cargo:rustc-env=JANUS_ENGINE_VERSION={date}");
    println!("cargo:rustc-env=JANUS_BUILD_COMMIT={commit}");
}
