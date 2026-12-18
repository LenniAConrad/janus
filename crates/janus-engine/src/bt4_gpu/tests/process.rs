//! CPU-only subprocess tests of the real helper protocol on Unix.
//!
//! The executable fixture records the arguments and requests and sends canned
//! frames. It never loads a model or invokes `OpenCL`. No parent-process
//! environment is changed, so parallel tests keep their own helper and receipts.

use super::*;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::MutexGuard;

/// Used for distinguishing fixture directories within a test process.
static NEXT_HELPER: AtomicU64 = AtomicU64::new(0);

/// Synthetic upload sentinel, received before the first request frame.
const UPLOAD: &[u8] = b"BT4W-test-WEND";

/// Used for keeping a sibling mock from forking while another script is open for writing.
/// A briefly inherited writer can otherwise make Unix exec return `ETXTBSY`.
static HELPER_LIFECYCLE: Mutex<()> = Mutex::new(());

/// Owns one executable mock and its recorded protocol requests.
pub(crate) struct MockHelper {
    /// Used for serializing these fixtures through creation, spawning, and teardown.
    _lifecycle: MutexGuard<'static, ()>,
    /// Used for naming the directory removed after the client has terminated its helper.
    directory: PathBuf,
    /// Used for exercising argument-safe spawning with an executable path containing spaces.
    executable: PathBuf,
}

impl MockHelper {
    /// Used for creating a helper that reads a complete request before sending `response`.
    fn new(response: &[u8]) -> Self {
        let lifecycle = HELPER_LIFECYCLE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sequence = NEXT_HELPER.fetch_add(1, Ordering::Relaxed);
        let directory = env::temp_dir().join(format!(
            "janus-bt4-helper-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("response.bin"), response).unwrap();
        let executable = directory.join("mock helper.sh");
        // The shell is a test fixture, launched as an explicit executable by
        // connect_to; production still spawns its helper without a shell.
        // Absolute utilities avoid depending on ambient PATH inside the mock.
        fs::write(
            &executable,
            format!(
                "#!/bin/sh\nset -eu\n\
                 directory=${{0%/*}}\n\
                 printf '%s\\n' \"$@\" > \"$directory/args.txt\"\n\
                 /bin/dd bs=1 count={startup_bytes} \
                 of=\"$directory/request.bin\" 2>/dev/null\n\
                 exec /bin/cat \"$directory/response.bin\"\n",
                startup_bytes = FRAME_HEADER_BYTES + UPLOAD.len()
            ),
        )
        .unwrap();
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
        Self {
            _lifecycle: lifecycle,
            directory,
            executable,
        }
    }

    /// Runs a scenario after sending the valid startup frame.
    fn after_hello(&self, script: &str) {
        let startup = fs::read_to_string(&self.executable).unwrap();
        fs::write(
            &self.executable,
            format!(
                "{}\n{script}\n",
                startup.replace("exec /bin/cat", "/bin/cat")
            ),
        )
        .unwrap();
    }

    /// Runs the production startup path with synthetic upload bytes.
    pub(crate) fn connect(&self) -> Result<Bt4GpuClient, Bt4GpuError> {
        Bt4GpuClient::connect_to(&self.executable, Bt4Backend::Intel, 2, |input| {
            input.write_all(UPLOAD)
        })
    }

    /// Reports when the helper has received the complete first prediction.
    pub(crate) fn first_prediction_received(&self) -> bool {
        self.directory.join("first-received").exists()
    }

    /// Allows the helper to send its held first prediction reply.
    pub(crate) fn release_first_prediction(&self) {
        fs::write(self.directory.join("release-first"), []).unwrap();
    }

    /// Used for verifying both the command-line version and the versioned HELLO request.
    fn assert_startup_request(&self) {
        let mut expected = UPLOAD.to_vec();
        write_frame(&mut expected, OPCODE_HELLO, 1, STATUS_OK, &[]).unwrap();
        assert_eq!(
            fs::read(self.directory.join("request.bin")).unwrap(),
            expected
        );
        let args = fs::read_to_string(self.directory.join("args.txt")).unwrap();
        let protocol = PROTOCOL_VERSION.to_string();
        assert_eq!(
            args.lines().collect::<Vec<_>>(),
            [
                "--worker",
                "--protocol",
                &protocol,
                "--vendor",
                "intel",
                "--device",
                "2",
            ]
        );
    }
}

impl Drop for MockHelper {
    /// Used for removing only this fixture's files, including after an assertion panic.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}

/// Used for building a valid HELLO response so each rejection changes one wire field.
fn startup_response() -> Vec<u8> {
    let mut response = Vec::new();
    write_frame(
        &mut response,
        OPCODE_HELLO | RESPONSE_BIT,
        1,
        STATUS_OK,
        &hello_payload(3, 2, "CPU-only mock"),
    )
    .unwrap();
    response
}

#[test]
fn subprocess_hello_accepts_supported_version_and_exact_startup_arguments() {
    let helper = MockHelper::new(&startup_response());
    let client = helper.connect().unwrap();
    assert_eq!(client.status().requested(), Bt4Backend::Intel);
    assert_eq!(client.status().active(), Bt4Backend::Intel);
    assert_eq!(client.status().device_index(), 2);
    assert_eq!(client.status().device_name(), Some("CPU-only mock"));
    drop(client);
    helper.assert_startup_request();
}

#[test]
fn subprocess_hello_refuses_other_protocol_versions() {
    for version in [PROTOCOL_VERSION - 1, PROTOCOL_VERSION + 1] {
        let mut response = startup_response();
        response[4..6].copy_from_slice(&version.to_le_bytes());
        let helper = MockHelper::new(&response);
        let error = helper.connect().unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "protocol version {version} is unsupported; expected {PROTOCOL_VERSION}"
            )),
            "{error}"
        );
        helper.assert_startup_request();
    }
}

#[test]
fn subprocess_hello_refuses_wrong_response_identity() {
    let mut response = startup_response();
    response[8..16].copy_from_slice(&2_u64.to_le_bytes());
    let helper = MockHelper::new(&response);
    let error = helper.connect().unwrap_err().to_string();
    assert!(
        error.contains("response id 2 does not match request 1"),
        "{error}"
    );
    helper.assert_startup_request();
}

#[test]
fn subprocess_hello_refuses_wrong_response_opcode() {
    let mut response = startup_response();
    response[6..8].copy_from_slice(&(OPCODE_PREDICT | RESPONSE_BIT).to_le_bytes());
    let helper = MockHelper::new(&response);
    let error = helper.connect().unwrap_err().to_string();
    assert!(
        error.contains("response opcode") && error.contains("does not match request 1"),
        "{error}"
    );
    helper.assert_startup_request();
}

#[test]
fn subprocess_shutdown_allows_helper_to_exit_cleanly() {
    let helper = MockHelper::new(&startup_response());
    let mut ack = Vec::new();
    write_frame(&mut ack, OPCODE_SHUTDOWN | RESPONSE_BIT, 2, STATUS_OK, &[]).unwrap();
    fs::write(helper.directory.join("shutdown-ack.bin"), ack).unwrap();
    helper.after_hello(
        "/bin/dd bs=1 count=24 of=\"$directory/shutdown.bin\" 2>/dev/null\n\
         /bin/sleep 0.03\n\
         /bin/cat \"$directory/shutdown-ack.bin\"\n\
         : > \"$directory/exited\"",
    );
    drop(helper.connect().unwrap());
    let mut expected = Vec::new();
    write_frame(&mut expected, OPCODE_SHUTDOWN, 2, STATUS_OK, &[]).unwrap();
    assert_eq!(
        fs::read(helper.directory.join("shutdown.bin")).unwrap(),
        expected
    );
    assert!(helper.directory.join("exited").exists());
}

#[test]
fn subprocess_budget_bounds_a_blocked_write_and_a_blocked_read() {
    for receive_request in [false, true] {
        let helper = MockHelper::new(&startup_response());
        let consume_request = format!(
            "/bin/dd bs=1 count={} of=/dev/null 2>/dev/null\n",
            FRAME_HEADER_BYTES + INPUT_FLOATS * size_of::<f32>()
        );
        let read = if receive_request {
            &consume_request
        } else {
            ""
        };
        helper.after_hello(&format!("{read}exec /bin/sleep 3"));
        let mut client = helper.connect().unwrap();
        let started = Instant::now();
        // Simulates a ponder hit activating a hard clock during the exchange.
        let budget = || {
            let elapsed = started.elapsed();
            (elapsed >= Duration::from_millis(20))
                .then(|| Duration::from_millis(100).saturating_sub(elapsed))
        };
        let error = client
            .predict_with_budget(
                &vec![0.0; INPUT_FLOATS],
                &mut vec![0.0; POLICY_FLOATS],
                Some(&budget),
            )
            .unwrap_err();
        drop(client);
        assert!(error.timed_out(), "{error}");
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}

/// Builds a prediction frame with distinguishable policy and value outputs.
fn prediction_response(request_id: u64, logit: f32, wdl: [f32; WDL_FLOATS]) -> Vec<u8> {
    let mut payload = vec![logit.to_le_bytes(); POLICY_FLOATS].concat();
    for value in wdl {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    let mut response = Vec::new();
    write_frame(
        &mut response,
        OPCODE_PREDICT | RESPONSE_BIT,
        request_id,
        STATUS_OK,
        &payload,
    )
    .unwrap();
    response
}

/// Holds the first prediction after receipt until the test releases its reply.
pub(crate) fn interruptible_helper(first_response_id: u64) -> MockHelper {
    let helper = MockHelper::new(&startup_response());
    fs::write(
        helper.directory.join("first-response.bin"),
        prediction_response(first_response_id, 2.0, [0.75, 0.25, 0.0]),
    )
    .unwrap();
    fs::write(
        helper.directory.join("second-response.bin"),
        prediction_response(3, -3.0, [0.0, 0.25, 0.75]),
    )
    .unwrap();
    helper.after_hello(&format!(
        "printf '%s\\n' \"$$\" > \"$directory/pid.txt\"\n\
         /bin/dd bs=1 count={request_bytes} of=\"$directory/first-predict.bin\" 2>/dev/null\n\
         : > \"$directory/first-received\"\n\
         while [ ! -f \"$directory/release-first\" ]; do /bin/sleep 0.01; done\n\
         /bin/sleep 0.05\n\
         /bin/cat \"$directory/first-response.bin\"\n\
         /bin/dd bs=1 count={request_bytes} of=\"$directory/second-predict.bin\" 2>/dev/null\n\
         /bin/cat \"$directory/second-response.bin\"\n\
         /bin/dd bs=1 count={FRAME_HEADER_BYTES} of=\"$directory/shutdown.bin\" 2>/dev/null",
        request_bytes = FRAME_HEADER_BYTES + INPUT_FLOATS * size_of::<f32>()
    ));
    helper
}

/// Stops only after the helper has read the complete first request.
fn stop_in_flight(helper: &MockHelper, client: &mut Bt4GpuClient, policy: &mut [f32]) {
    let budget = || helper.first_prediction_received().then_some(Duration::ZERO);
    let error = client
        .predict_with_budget(&vec![1.0; INPUT_FLOATS], policy, Some(&budget))
        .unwrap_err();
    assert!(error.timed_out(), "{error}");
    assert!(helper.first_prediction_received());
}

/// Checks the complete outgoing frame and which input was actually submitted.
fn assert_prediction_request(helper: &MockHelper, name: &str, request_id: u64, input: f32) {
    let payload = vec![input.to_le_bytes(); INPUT_FLOATS].concat();
    let mut expected = Vec::new();
    write_frame(
        &mut expected,
        OPCODE_PREDICT,
        request_id,
        STATUS_OK,
        &payload,
    )
    .unwrap();
    assert_eq!(fs::read(helper.directory.join(name)).unwrap(), expected);
}

#[test]
fn subprocess_stop_keeps_helper_for_next_prediction() {
    let helper = interruptible_helper(2);
    let mut client = helper.connect().unwrap();
    let pid = client.child.as_ref().unwrap().id();
    let mut policy = vec![0.0; POLICY_FLOATS];

    stop_in_flight(&helper, &mut client, &mut policy);
    assert_eq!(
        client.child.as_ref().map(std::process::Child::id),
        Some(pid)
    );
    assert_prediction_request(&helper, "first-predict.bin", 2, 1.0);
    assert_eq!(
        fs::read_to_string(helper.directory.join("pid.txt"))
            .unwrap()
            .trim(),
        pid.to_string()
    );

    // Interrupt a new search while it waits on the outstanding reply.
    let started = Instant::now();
    let budget = || Some(Duration::from_millis(10).saturating_sub(started.elapsed()));
    let error = client
        .predict_with_budget(&vec![2.0; INPUT_FLOATS], &mut policy, Some(&budget))
        .unwrap_err();
    assert!(error.timed_out(), "{error}");
    assert_eq!(
        client.child.as_ref().map(std::process::Child::id),
        Some(pid)
    );

    helper.release_first_prediction();
    let wdl = client
        .predict(&vec![3.0; INPUT_FLOATS], &mut policy)
        .unwrap();
    assert_eq!(
        client.child.as_ref().map(std::process::Child::id),
        Some(pid)
    );
    assert_eq!(
        wdl.map(f32::to_bits),
        [0.0_f32, 0.25, 0.75].map(f32::to_bits)
    );
    assert!(policy
        .iter()
        .all(|value| value.to_bits() == (-3.0_f32).to_bits()));
    assert_prediction_request(&helper, "second-predict.bin", 3, 3.0);
}

#[test]
fn subprocess_stop_still_retires_helper_on_invalid_pending_response() {
    let helper = interruptible_helper(7);
    let mut client = helper.connect().unwrap();
    let mut policy = vec![0.0; POLICY_FLOATS];
    stop_in_flight(&helper, &mut client, &mut policy);

    helper.release_first_prediction();
    let error = client
        .predict(&vec![3.0; INPUT_FLOATS], &mut policy)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("response id 7 does not match request 2"),
        "{error}"
    );
    assert!(client.child.is_none());
}

/// Starts a prediction under a short helper watchdog, then stops the search
/// once the request is in the pipe. The caller controls when the reply is sent.
fn interrupt_with_watchdog(helper: &MockHelper, client: &mut Bt4GpuClient, timeout: Duration) {
    let budget = || helper.first_prediction_received().then_some(Duration::ZERO);
    let error = client
        .transact(
            OPCODE_PREDICT,
            vec![0; INPUT_FLOATS * size_of::<f32>()],
            timeout,
            Some(&budget),
        )
        .unwrap_err();
    assert!(error.timed_out(), "{error}");
    assert!(helper.first_prediction_received());
    assert!(client.child.is_some());
}

#[test]
fn subprocess_stop_preserves_pending_watchdog() {
    let helper = interruptible_helper(2);
    let mut client = helper.connect().unwrap();
    let timeout = Duration::from_secs(1);
    interrupt_with_watchdog(&helper, &mut client, timeout);
    // Let the first response arrive after its watchdog has already expired.
    thread::sleep(timeout);
    helper.release_first_prediction();
    let error = client
        .predict(&vec![3.0; INPUT_FLOATS], &mut vec![0.0; POLICY_FLOATS])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("timed out after 1000 milliseconds"),
        "{error}"
    );
    assert!(client.child.is_none());
}

#[test]
fn subprocess_stop_can_collect_timely_reply_after_search_was_idle() {
    let helper = interruptible_helper(2);
    let mut client = helper.connect().unwrap();
    let timeout = Duration::from_secs(1);
    interrupt_with_watchdog(&helper, &mut client, timeout);
    helper.release_first_prediction();
    // The cancelled reply completes during the pause between searches.
    thread::sleep(timeout);
    let wdl = client
        .predict(&vec![3.0; INPUT_FLOATS], &mut vec![0.0; POLICY_FLOATS])
        .unwrap();
    assert_eq!(
        wdl.map(f32::to_bits),
        [0.0_f32, 0.25, 0.75].map(f32::to_bits)
    );
}

#[test]
fn subprocess_failure_collects_the_stderr_tail_and_sanitizes_it() {
    let helper = MockHelper::new(&startup_response());
    helper.after_hello(
        "/bin/dd bs=1 count=24 of=/dev/null 2>/dev/null\n\
         printf 'device broke\\nlast message\\t' >&2\n\
         exit 5",
    );
    let mut client = helper.connect().unwrap();
    let error = client
        .predict(&vec![0.0; INPUT_FLOATS], &mut vec![0.0; POLICY_FLOATS])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .ends_with("helper stderr: device broke last message"),
        "{error}"
    );
}
