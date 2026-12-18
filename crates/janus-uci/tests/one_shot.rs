//! The shipped executable's command-line form with a `go` that only `stop`
//! could end (JAN-UCI-019, JAN-REVIEW-UCI35-1012).
//!
//! A command given as arguments is the whole session: nothing can send `stop`
//! after it, and the position is the start position. A `go` bounded only by
//! `mate` searches until it proves the mate, and the start position has none,
//! so the process must refuse it before the engine starts instead of
//! searching toward the depth cap. The tests spawn the real binary because the
//! failure guarded against is a process that does not exit.

use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Used for bounding how long a one-shot process may take before the test
/// calls it hung; generous, because it guards a hang, not a speed.
const PROCESS_DEADLINE: Duration = Duration::from_secs(60);

/// Used for running the engine binary with its arguments as the whole session.
///
/// # Arguments
///
/// * `arguments` - process arguments forming one UCI command
///
/// # Returns
///
/// The finished process's status, standard output and standard error.
///
/// # Panics
///
/// Kills the process and panics when it is still running after
/// [`PROCESS_DEADLINE`].
fn run_one_shot(arguments: &[&str]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_janus"))
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the janus binary starts");
    let deadline = Instant::now() + PROCESS_DEADLINE;
    while child
        .try_wait()
        .expect("the process status is readable")
        .is_none()
    {
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!(
                "`janus {}` was still running after {PROCESS_DEADLINE:?}",
                arguments.join(" ")
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    child.wait_with_output().expect("the janus binary finishes")
}

/// Used for verifying that a `go` bounded only by a nonzero `mate` is refused
/// with status 2 and the usual diagnostic, and writes nothing to standard
/// output.
#[test]
fn a_mate_only_go_is_refused_from_the_command_line() {
    for line in [["go", "mate", "1"], ["go", "mate", "3"]] {
        let output = run_one_shot(&line);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{line:?}: {stderr}");
        assert!(
            stderr.starts_with(&format!(
                "janus: cannot run `{}` from the command line: this go ends only on stop",
                line.join(" ")
            )),
            "{line:?}: {stderr}"
        );
        assert!(output.stdout.is_empty(), "{line:?}");
    }
}

/// Used for verifying that, with a depth as well, the same mate search ends by
/// itself and answers.
#[test]
fn a_mate_go_with_a_depth_answers_from_the_command_line() {
    let output = run_one_shot(&["go", "mate", "1", "depth", "2"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(output.status.code(), Some(0), "{stdout}");
    assert!(
        stdout
            .lines()
            .last()
            .is_some_and(|line| line.starts_with("bestmove ")),
        "{stdout}"
    );
}
