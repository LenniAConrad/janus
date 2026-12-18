//! The shipped executable when its output streams fail (JAN-UCI-028).
//!
//! A GUI that crashes or a shell pipeline that stops reading (`janus
//! --version | true`) leaves Janus writing to a stream nobody reads. The
//! release profile aborts on panic, so a `print!` that panics on the failed
//! write ends the process with `SIGABRT` and, on many hosts, a core dump.
//! Every process mode must instead end with exit status 2 and, when standard
//! error still works, a `janus: ... failed: ...` diagnostic.
//!
//! A closed pipe only fails once its reader is gone, which races with the
//! child's write. Linux's `/dev/full` refuses every write with `ENOSPC`
//! instead, so each case fails at the same write on every run. The tests
//! spawn the real binary, because the failure being guarded against is the
//! process's own exit, not a function's return value.

#![cfg(target_os = "linux")]

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::process::{Command, Output, Stdio};

/// Used for a stream whose every write fails.
///
/// # Returns
///
/// `/dev/full` opened for writing.
fn full_device() -> File {
    OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .expect("/dev/full opens for writing")
}

/// Used for running the engine binary with standard output on `/dev/full`.
///
/// # Arguments
///
/// * `arguments` - process arguments
/// * `input` - bytes written to standard input, which is then closed
/// * `stderr_full` - whether standard error also goes to `/dev/full`
///
/// # Returns
///
/// The finished process's status and captured standard error.
fn run_with_full_stdout(arguments: &[&str], input: &[u8], stderr_full: bool) -> Output {
    let stderr = if stderr_full {
        Stdio::from(full_device())
    } else {
        Stdio::piped()
    };
    let mut child = Command::new(env!("CARGO_BIN_EXE_janus"))
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::from(full_device()))
        .stderr(stderr)
        .spawn()
        .expect("the janus binary starts");
    let mut stdin = child.stdin.take().expect("standard input is piped");
    // A mode that never reads its input may exit before this write; the
    // resulting broken pipe on the test's side is not under test.
    let _ = stdin.write_all(input);
    drop(stdin);
    child.wait_with_output().expect("the janus binary finishes")
}

/// Used for verifying that every mode that writes standard output exits 2 with
/// a diagnostic, not a signal, when that output fails.
#[test]
fn failed_standard_output_exits_two_with_a_diagnostic() {
    let cases: [(&[&str], &[u8], &str); 4] = [
        (&["--version"], b"", "version output"),
        (&["--help"], b"", "help output"),
        (&["-h"], b"", "help output"),
        (&[], b"uci\nquit\n", "UCI input/output"),
    ];
    for (arguments, input, failure) in cases {
        let output = run_with_full_stdout(arguments, input, false);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{arguments:?}: {stderr}");
        assert!(
            stderr.starts_with(&format!("janus: {failure} failed: ")),
            "{arguments:?}: {stderr}"
        );
        assert!(!stderr.contains("panicked"), "{arguments:?}: {stderr}");
    }
}

/// Used for verifying that, with standard error failing too, nothing can be
/// reported, and the exit status is still 2 rather than the abort of a
/// panicking diagnostic.
#[test]
fn failed_standard_error_still_exits_two() {
    let cases: [(&[&str], &[u8]); 4] = [
        (&["--version"], b""),
        (&["--help"], b""),
        (&[], b"uci\nquit\n"),
        (&["--unsupported"], b""),
    ];
    for (arguments, input) in cases {
        let output = run_with_full_stdout(arguments, input, true);
        assert_eq!(output.status.code(), Some(2), "{arguments:?}");
    }
}

/// Used for verifying that the success path is unchanged: a readable report and
/// status 0.
#[test]
fn readable_standard_output_still_exits_zero() {
    for arguments in [["--version"], ["--help"]] {
        let output = Command::new(env!("CARGO_BIN_EXE_janus"))
            .args(arguments)
            .stdin(Stdio::null())
            .output()
            .expect("the janus binary runs");
        assert_eq!(output.status.code(), Some(0), "{arguments:?}");
        assert!(!output.stdout.is_empty(), "{arguments:?}");
        assert!(output.stderr.is_empty(), "{arguments:?}");
    }
}
