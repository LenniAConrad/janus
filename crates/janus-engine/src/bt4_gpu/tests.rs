//! Unit tests for the helper frame codec, HELLO decoding, prediction
//! validation, and backend status reporting.

use super::*;
#[cfg(feature = "gpu")]
use std::io::Cursor;

#[cfg(all(feature = "gpu", unix))]
pub(crate) mod process;

/// Used for verifying that default discovery selects the exact sibling
/// executable without consulting environment search directories or requiring
/// a helper to exist yet.
#[cfg(feature = "gpu")]
#[test]
fn helper_resolution_uses_only_the_executable_directory_by_default() {
    let directory = env::temp_dir().join("Janus install ü");
    let executable = directory.join("janus");
    let name = if cfg!(windows) {
        "janus-bt4-opencl.exe"
    } else {
        "janus-bt4-opencl"
    };
    assert_eq!(
        resolve_helper_path(&executable, None).unwrap(),
        directory.join(name)
    );
}

/// Used for verifying that an explicit absolute override retains its exact
/// spelling, including spaces and Unicode; it need not be installed beside
/// the engine.
#[cfg(feature = "gpu")]
#[test]
fn helper_resolution_preserves_an_absolute_override() {
    let directory = env::temp_dir();
    let executable = directory.join("engine install/janus");
    let helper = directory.join("separate helper ü/custom helper");
    assert_eq!(
        resolve_helper_path(&executable, Some(&helper)).unwrap(),
        helper
    );
}

/// Used for verifying the refusal of empty and relative overrides. Bare
/// names would make `Command::new` search `PATH`; relative paths also
/// depend on the launch directory. Both are refused before spawning.
#[cfg(feature = "gpu")]
#[test]
fn helper_resolution_refuses_empty_and_relative_overrides() {
    let executable = env::temp_dir().join("janus");
    let error = resolve_helper_path(&executable, Some(Path::new(""))).unwrap_err();
    assert!(error.to_string().contains("set but empty"));
    for relative in [
        "janus-bt4-opencl",
        "./janus-bt4-opencl",
        "helpers/worker",
        "../worker",
    ] {
        let error = resolve_helper_path(&executable, Some(Path::new(relative))).unwrap_err();
        assert!(error.to_string().contains("must be an absolute path"));
    }
    #[cfg(windows)]
    for relative in [r"C:worker.exe", r"\worker.exe"] {
        assert!(resolve_helper_path(&executable, Some(Path::new(relative))).is_err());
    }
}

/// Used for verifying that a malformed executable location cannot
/// accidentally produce a relative sibling path that would reintroduce
/// ambient executable search.
#[cfg(feature = "gpu")]
#[test]
fn helper_resolution_refuses_nonabsolute_or_parentless_executable_locations() {
    assert!(resolve_helper_path(Path::new("janus"), None).is_err());
    let absolute = env::temp_dir();
    let root = absolute.ancestors().last().unwrap();
    assert!(resolve_helper_path(root, None).is_err());
}

/// Used for building one exact HELLO payload for codec and status tests.
///
/// # Arguments
///
/// * `vendor` - wire vendor code
/// * `device` - wire device index
/// * `name` - UTF-8 device name appended after the fixed fields
///
/// # Returns
///
/// Payload bytes matching the helper's successful HELLO layout.
#[cfg(feature = "gpu")]
fn hello_payload(vendor: u32, device: u32, name: &str) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&vendor.to_le_bytes());
    payload.extend_from_slice(&device.to_le_bytes());
    payload.extend_from_slice(
        &u32::try_from(INPUT_FLOATS)
            .expect("fixed input width fits u32")
            .to_le_bytes(),
    );
    payload.extend_from_slice(
        &u32::try_from(POLICY_FLOATS)
            .expect("fixed policy width fits u32")
            .to_le_bytes(),
    );
    payload.extend_from_slice(
        &u32::try_from(WDL_FLOATS)
            .expect("fixed WDL width fits u32")
            .to_le_bytes(),
    );
    payload.extend_from_slice(
        &u32::try_from(name.len())
            .expect("test device name fits u32")
            .to_le_bytes(),
    );
    payload.extend_from_slice(name.as_bytes());
    payload
}

/// Used for verifying that the frame codec round-trips an exact header
/// and payload.
#[cfg(feature = "gpu")]
#[test]
fn frame_codec_round_trips_exact_header_and_payload() {
    let mut bytes = Vec::new();
    write_frame(
        &mut bytes,
        OPCODE_PREDICT | RESPONSE_BIT,
        17,
        STATUS_OK,
        b"payload",
    )
    .unwrap();
    let frame = read_frame(&mut Cursor::new(bytes)).unwrap();
    assert_eq!(frame.opcode, OPCODE_PREDICT | RESPONSE_BIT);
    assert_eq!(frame.request_id, 17);
    assert_eq!(frame.status, STATUS_OK);
    assert_eq!(frame.payload, b"payload");
}

/// Used for verifying that the frame reader rejects a bad protocol
/// version and an oversized payload before allocating.
#[cfg(feature = "gpu")]
#[test]
fn frame_reader_rejects_bad_version_and_oversized_payload_before_allocation() {
    let mut bad_version = Vec::new();
    write_frame(&mut bad_version, OPCODE_HELLO, 1, STATUS_OK, &[]).unwrap();
    bad_version[4..6].copy_from_slice(&(PROTOCOL_VERSION + 1).to_le_bytes());
    assert!(read_frame(&mut Cursor::new(bad_version))
        .unwrap_err()
        .to_string()
        .contains("unsupported"));

    let mut oversized = [0_u8; FRAME_HEADER_BYTES];
    oversized[0..4].copy_from_slice(&FRAME_MAGIC);
    oversized[4..6].copy_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    let oversized_length = u32::try_from(MAX_FRAME_PAYLOAD_BYTES).expect("frame cap fits u32") + 1;
    oversized[16..20].copy_from_slice(&oversized_length.to_le_bytes());
    assert!(read_frame(&mut Cursor::new(oversized))
        .unwrap_err()
        .to_string()
        .contains("limit"));
}

/// Used for verifying that HELLO decoding enforces vendor acceptance, the
/// fixed tensor shape, and a bounded device name.
#[cfg(feature = "gpu")]
#[test]
fn hello_enforces_vendor_shape_and_bounded_device_name() {
    let status =
        decode_hello(&hello_payload(1, 2, "NVIDIA test device"), Bt4Backend::Auto).unwrap();
    assert_eq!(status.requested(), Bt4Backend::Auto);
    assert_eq!(status.active(), Bt4Backend::Nvidia);
    assert_eq!(status.device_index(), 2);
    assert_eq!(status.device_name(), Some("NVIDIA test device"));
    assert_eq!(status.fallback_reason(), None);

    assert!(decode_hello(&hello_payload(2, 0, "AMD test device"), Bt4Backend::Nvidia).is_err());

    let mut wrong_shape = hello_payload(3, 0, "Intel test device");
    wrong_shape[8..12].copy_from_slice(&1_u32.to_le_bytes());
    assert!(decode_hello(&wrong_shape, Bt4Backend::Intel).is_err());
}

/// Used for verifying that prediction decoding validates shape,
/// finiteness, and WDL normalization.
#[cfg(feature = "gpu")]
#[test]
fn prediction_decoder_validates_shape_finiteness_and_wdl_normalization() {
    let mut payload = Vec::with_capacity((POLICY_FLOATS + WDL_FLOATS) * 4);
    for index in 0..POLICY_FLOATS {
        let value = f32::from(u16::try_from(index).expect("policy index fits u16")) * 0.25;
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    for value in [0.25_f32, 0.5, 0.25] {
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    let mut policy = vec![0.0; POLICY_FLOATS];
    let wdl = decode_prediction(&payload, |index, logit| policy[index] = logit).unwrap();
    assert_eq!(policy[17].to_bits(), 4.25_f32.to_bits());
    assert_eq!(
        wdl.map(f32::to_bits),
        [0.25_f32, 0.5, 0.25].map(f32::to_bits)
    );

    let mut nonfinite = payload.clone();
    nonfinite[0..4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert!(decode_prediction(&nonfinite, |_, _| {}).is_err());

    let wdl_start = POLICY_FLOATS * 4;
    let mut bad_sum = payload;
    bad_sum[wdl_start..wdl_start + 4].copy_from_slice(&0.9_f32.to_bits().to_le_bytes());
    assert!(decode_prediction(&bad_sum, |_, _| {}).is_err());
}

/// Used for verifying that backend status constructors expose CPU,
/// automatic fallback, and runtime fallback state.
#[test]
fn backend_status_exposes_cpu_and_fallback_state() {
    let cpu = Bt4BackendStatus::cpu(4);
    assert_eq!(cpu.requested(), Bt4Backend::Cpu);
    assert_eq!(cpu.active(), Bt4Backend::Cpu);
    assert_eq!(cpu.device_index(), 4);
    assert_eq!(cpu.device_name(), None);

    let fallback = Bt4BackendStatus::fallback(3, "helper missing");
    assert_eq!(fallback.requested(), Bt4Backend::Auto);
    assert_eq!(fallback.active(), Bt4Backend::Cpu);
    assert_eq!(fallback.device_index(), 3);
    assert_eq!(fallback.fallback_reason(), Some("helper missing"));

    let runtime = Bt4BackendStatus::runtime_fallback(Bt4Backend::Nvidia, 1, "device was lost");
    assert_eq!(runtime.requested(), Bt4Backend::Nvidia);
    assert_eq!(runtime.active(), Bt4Backend::Cpu);
    assert_eq!(runtime.device_index(), 1);
    assert_eq!(runtime.fallback_reason(), Some("device was lost"));
}
