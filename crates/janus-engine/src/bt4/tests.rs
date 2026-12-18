//! Unit tests for the BT4 container loader.
//!
//! Covers the v2 layout, lazy tensor loading, rejection of trailing bytes and
//! unsupported versions, and the fallible byte-buffer reads; the repository-model tests
//! report a `fixture skipped:` line and return when `models/bt4-1024x15x32h.bin` is absent.

use super::*;
use crate::loader_error::mutation::{sweep, Shape};
use std::error::Error;
use std::fs;
use std::io;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn rejects_v1_in_the_manifest_loader() {
    let path = temporary_path("retired-v1");
    fs::write(&path, b"BT4J\x01\0\0\0").expect("write v1 prelude");
    let result = Bt4Model::open(&path);
    fs::remove_file(path).expect("remove test model");
    assert_eq!(
        result.expect_err("v1 must fail at admission").kind(),
        Bt4ErrorKind::UnsupportedVersion
    );
}

#[test]
fn rejects_retired_input_vocabulary_at_the_header() {
    for (format, embedding, diagnostic) in [
        ("CASTLING_PLANE_112", "NONE", "BT4 input format"),
        ("BT4_CANONICAL_112", "NONE", "BT4 input format"),
        ("CLASSICAL_112", "PE_MAP", "BT4 input embedding"),
    ] {
        let mut bytes = b"BT4J\x02\0\0\0".to_vec();
        for name in ["retired-input", format, embedding] {
            put_string(&mut bytes, name);
        }
        let path = temporary_path("retired-input");
        fs::write(&path, bytes).unwrap();
        let result = Bt4Model::open(&path);
        fs::remove_file(path).unwrap();
        let error = result.unwrap_err();
        assert_eq!(error.kind(), Bt4ErrorKind::UnsupportedShape);
        assert!(error
            .to_string()
            .starts_with(&format!("unsupported {diagnostic} ")));
    }
}

#[test]
fn rejects_nonzero_policy_encoder_count() {
    let mut bytes = tiny_v2_model();
    let path = temporary_path("retired-policy");
    fs::write(&path, &bytes).unwrap();
    let reference = Bt4Model::open(&path).unwrap();
    let bias = reference
        .tensors()
        .iter()
        .find(|tensor| tensor.name == "policy.embedding.bias")
        .unwrap();
    let count_offset = usize::try_from(bias.byte_offset).unwrap() + 4 * 4;
    let mut old_policy = 1_u32.to_le_bytes().to_vec();
    put_encoder(&mut old_policy, 4, 2, 3);
    bytes.splice(count_offset..count_offset + 4, old_policy);
    fs::write(&path, bytes).unwrap();
    let result = Bt4Model::open(&path);
    fs::remove_file(path).unwrap();
    let error = result.unwrap_err();
    assert_eq!(error.kind(), Bt4ErrorKind::UnsupportedShape);
    assert_eq!(
        error.to_string(),
        "BT4 policy-only encoders are unsupported"
    );
}

/// Used for locating the pinned BT4J v2 model in the workspace `models`
/// directory, if present.
///
/// # Returns
///
/// The model's path, or `None` when it is absent, after the calling test's
/// `fixture skipped:` line has been written.
fn repository_model_path() -> Option<std::path::PathBuf> {
    crate::test_fixtures::fixture_or_skip(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/bt4-1024x15x32h.bin"),
        "place the pinned BT4J v2 model there",
    )
}

/// Used for verifying that the checked-in v2 model parses with exactly
/// the header, file size, and inference support the Java descriptor
/// promises.
///
/// Reports a `fixture skipped:` line and returns when the repository
/// model file is absent.
#[test]
fn repository_v2_model_layout_matches_java_descriptor() {
    let Some(path) = repository_model_path() else {
        return;
    };
    let model = Bt4Model::open(path).expect("repository BT4 v2 model should parse");
    let architecture = model.architecture();
    assert_eq!(model.version(), 2);
    assert_eq!(architecture.name, "lc0-bt4-1024x15x32h");
    assert_eq!(architecture.input_format, Bt4InputFormat::Classical112);
    assert_eq!(
        architecture.input_embedding,
        Bt4InputEmbedding::PositionDense
    );
    assert_eq!(architecture.input_channels, 112);
    assert_eq!(architecture.tokens, 64);
    assert_eq!(architecture.embedding_size, 1024);
    assert_eq!(architecture.encoder_layers, 15);
    assert_eq!(architecture.attention_heads, 32);
    assert_eq!(architecture.policy_size, 1858);
    assert_eq!(model.file_bytes(), 739_840_557);
    assert!(!model.tensors().is_empty());
    assert!(model.scalar_inference_supported());
}

/// Used for verifying that every weight in the repository model is
/// finite via the streaming numeric validator.
///
/// Ignored by default because it reads the full 706 MiB payload; when
/// run without the model file it reports a `fixture skipped:` line and
/// returns.
#[test]
#[ignore = "streams every float in the 706 MiB repository model"]
fn fixture_model_repository_v2_model_has_only_finite_weights() {
    let Some(path) = repository_model_path() else {
        return;
    };
    Bt4Model::open(path)
        .expect("repository model should parse")
        .validate_numeric_weights()
        .expect("repository model weights should be finite");
}

/// Used for verifying that a synthetic v2 container parses, reports its
/// metadata, loads a tensor lazily, and passes numeric validation.
#[test]
fn v2_layout_and_lazy_tensor_loading_work() {
    let bytes = tiny_v2_model();
    let path = temporary_path("v2");
    fs::write(&path, &bytes).expect("write test model");
    let model = Bt4Model::open(&path).expect("tiny v1 model should parse");
    assert_eq!(model.version(), 2);
    assert_eq!(model.architecture().name, "tiny-v2");
    assert_eq!(model.architecture().v2.ffn_hidden_size, 3);
    assert_eq!(
        model.file_bytes(),
        u64::try_from(bytes.len()).expect("test file length fits u64")
    );
    assert!(model.parameter_count() > 0);
    assert_eq!(model.load_tensor(0).expect("first tensor"), vec![0.0; 16]);
    model
        .validate_numeric_weights()
        .expect("all synthetic weights should be finite");
    fs::remove_file(path).expect("remove test model");
}

/// Used for verifying that all payload entry points reject a path
/// removed, replaced by a directory, or resized after structural
/// admission.
#[test]
fn lazy_readers_refuse_missing_directory_and_resized_paths() {
    let path = temporary_path("changed-path");
    let mut bytes = tiny_v2_model();
    fs::write(&path, &bytes).expect("write test model");
    let model = Bt4Model::open(&path).expect("admit test model");
    fs::remove_file(&path).expect("remove admitted model");
    for error in payload_read_errors(&model) {
        assert_eq!(error.kind(), Bt4ErrorKind::Io);
        assert_eq!(
            error
                .source()
                .unwrap()
                .downcast_ref::<io::Error>()
                .unwrap()
                .kind(),
            io::ErrorKind::NotFound
        );
    }
    fs::create_dir(&path).expect("replace model with directory");
    for error in payload_read_errors(&model) {
        assert_eq!(error.kind(), Bt4ErrorKind::Io);
        let source = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(source.kind(), io::ErrorKind::InvalidInput);
        assert!(source.to_string().contains("directory"), "{source}");
    }
    fs::remove_dir(&path).expect("remove replacement directory");
    bytes.push(0);
    fs::write(&path, bytes).expect("replace model with resized file");
    for error in payload_read_errors(&model) {
        assert_eq!(error.kind(), Bt4ErrorKind::Format);
        assert!(
            error.to_string().contains("changed after parsing"),
            "{error}"
        );
    }
    fs::remove_file(path).expect("remove resized model");
}

/// Used for verifying that symlinks remain supported when admission and
/// subsequent payload reads resolve to ordinary model storage.
#[cfg(unix)]
#[test]
fn lazy_readers_follow_symlinks_to_regular_files() {
    let path = temporary_path("symlink-target");
    let link = temporary_path("symlink");
    fs::write(&path, tiny_v2_model()).expect("write test model");
    std::os::unix::fs::symlink(&path, &link).expect("link model");
    let model = Bt4Model::open(&link).expect("admit linked model");
    assert_eq!(model.load_tensor(0).expect("first tensor"), vec![0.0; 16]);
    assert_eq!(
        model.load_all_tensors().expect("all tensors").len(),
        model.tensors().len()
    );
    model.validate_numeric_weights().expect("finite weights");
    fs::remove_file(link).expect("remove model link");
    fs::remove_file(path).expect("remove model target");
}

/// Used for verifying that a FIFO substituted after admission fails before
/// opening it. Release only this test's blocked reader on timeout, then
/// report the regression.
#[cfg(unix)]
#[test]
fn lazy_readers_refuse_a_replacement_fifo_without_blocking() {
    use std::sync::mpsc;
    use std::time::Duration;

    let path = temporary_path("replacement-fifo");
    fs::write(&path, tiny_v2_model()).expect("write test model");
    let model = Bt4Model::open(&path).expect("admit test model");
    fs::remove_file(&path).expect("remove admitted model");
    if !crate::test_fixtures::make_fifo_or_skip(&path) {
        return;
    }
    let (sender, receiver) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        sender
            .send(payload_read_errors(&model))
            .expect("send errors");
    });
    let outcome = receiver.recv_timeout(Duration::from_secs(10));
    // Keep the writer alive until every reopen finishes, including when the
    // old implementation tries all three entry points against the same FIFO.
    let writer = if matches!(outcome, Err(mpsc::RecvTimeoutError::Timeout)) {
        Some(
            fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .expect("release test reader"),
        )
    } else {
        None
    };
    reader.join().expect("payload reader completed");
    drop(writer);
    fs::remove_file(path).expect("remove replacement FIFO");
    for error in outcome.expect("opening a replacement FIFO blocked") {
        assert_eq!(error.kind(), Bt4ErrorKind::Io);
        let source = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(source.kind(), io::ErrorKind::InvalidInput);
        assert!(source.to_string().contains("FIFO"), "{source}");
    }
}

/// Used for exercising the single-tensor, full-model and streaming
/// validation paths against the same admitted manifest, requiring each to
/// refuse its storage.
fn payload_read_errors(model: &Bt4Model) -> [Bt4Error; 3] {
    [
        model.load_tensor(0).map(drop),
        model.load_all_tensors().map(drop),
        model.validate_numeric_weights(),
    ]
    .map(|outcome| outcome.expect_err("changed model storage must be refused"))
}

/// Used for proving that BT4-owned byte scratch has an ordinary resource
/// error boundary instead of relying on allocator abort behavior.
#[test]
fn loader_byte_buffers_are_fallible_and_exact() {
    assert_eq!(
        zeroed_bytes(7, "test buffer").expect("small buffer should reserve"),
        vec![0; 7]
    );
    let error = zeroed_bytes(usize::MAX, "impossible test buffer")
        .expect_err("capacity overflow must fail before allocation");
    assert_eq!(error.kind(), Bt4ErrorKind::ResourceLimit);
    assert!(error.to_string().contains("impossible test buffer"));
}

/// Used for verifying that a corrupted dense element count is rejected as
/// an unsupported shape before any tensor allocation happens.
#[test]
fn rejects_wrong_dense_count_before_allocating() {
    let mut bytes = tiny_v2_model();
    // First tensor length follows the header, input dense dimensions, and
    // is found from a successfully parsed reference manifest.
    let path = temporary_path("bad-count-reference");
    fs::write(&path, &bytes).expect("write reference model");
    let reference = Bt4Model::open(&path).expect("reference model should parse");
    let length_offset = usize::try_from(reference.tensors()[0].byte_offset)
        .expect("test tensor offset fits usize")
        - 4;
    bytes[length_offset..length_offset + 4].copy_from_slice(&15_u32.to_le_bytes());
    fs::write(&path, bytes).expect("rewrite malformed model");
    let error = Bt4Model::open(&path).expect_err("bad dense count must fail");
    assert_eq!(error.kind(), Bt4ErrorKind::UnsupportedShape);
    fs::remove_file(path).expect("remove test model");
}

/// Used for verifying that trailing bytes fail as a format error and an
/// out-of-range version fails as an unsupported version.
#[test]
fn rejects_trailing_bytes_and_unsupported_versions() {
    let path = temporary_path("trailing");
    let mut trailing = tiny_v2_model();
    trailing.push(0);
    fs::write(&path, trailing).expect("write trailing model");
    assert_eq!(
        Bt4Model::open(&path)
            .expect_err("trailing byte must fail")
            .kind(),
        Bt4ErrorKind::Format
    );

    let mut version = tiny_v2_model();
    version[4..8].copy_from_slice(&3_u32.to_le_bytes());
    fs::write(&path, version).expect("write version model");
    assert_eq!(
        Bt4Model::open(&path)
            .expect_err("unsupported version must fail")
            .kind(),
        Bt4ErrorKind::UnsupportedVersion
    );
    fs::remove_file(path).expect("remove test model");
}

/// Used for verifying that a header string declaring more bytes than the
/// file still holds is refused as truncation before its buffer is
/// allocated, naming the declared and remaining byte counts.
#[test]
fn rejects_a_string_longer_than_the_remaining_file_before_allocating() {
    let path = temporary_path("long-string");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&MAGIC);
    put_u32(&mut bytes, 2);
    put_u32(&mut bytes, MAX_STRING_BYTES);
    bytes.extend_from_slice(b"tiny");
    fs::write(&path, bytes).expect("write long-string model");
    let error = Bt4Model::open(&path).expect_err("overlong string must fail");
    fs::remove_file(path).expect("remove test model");
    assert_eq!(error.kind(), Bt4ErrorKind::Format);
    assert!(
        error
            .to_string()
            .contains("architecture name declares 1000000 bytes; 4 remain"),
        "{error}"
    );
}

/// Used for verifying that an unrecognised input format or activation read
/// from a file is quoted in the error only up to
/// [`MAX_ECHOED_STRING_CHARS`] characters plus its byte length.
#[test]
fn unknown_header_strings_are_quoted_only_up_to_the_echo_cap() {
    let path = temporary_path("long-vocabulary");
    let mut header = Vec::new();
    header.extend_from_slice(&MAGIC);
    put_u32(&mut header, 2);
    put_string(&mut header, "tiny-v2");
    put_string(&mut header, &"X".repeat(1_000));
    fs::write(&path, header).expect("write long-format model");
    let error = Bt4Model::open(&path).expect_err("unknown input format must fail");
    assert_eq!(error.kind(), Bt4ErrorKind::UnsupportedShape);
    let quoted = format!("{}... (1000 bytes)", "X".repeat(MAX_ECHOED_STRING_CHARS));
    assert_eq!(
        error.to_string(),
        format!("unsupported BT4 input format {quoted}")
    );

    // Replace the length-prefixed default activation.
    let tiny = tiny_v2_model();
    let mish = tiny
        .windows(4)
        .position(|window| window == b"MISH")
        .expect("the tiny model has a MISH default");
    let mut activation = tiny[..mish - 4].to_vec();
    put_string(&mut activation, &"Y".repeat(1_000));
    activation.extend_from_slice(&tiny[mish + 4..]);
    fs::write(&path, activation).expect("write long-activation model");
    let error = Bt4Model::open(&path).expect_err("unknown activation must fail");
    fs::remove_file(path).expect("remove test model");
    assert_eq!(error.kind(), Bt4ErrorKind::UnsupportedShape);
    let quoted = format!(" {}... (1000 bytes)", "Y".repeat(MAX_ECHOED_STRING_CHARS));
    assert!(error.to_string().ends_with(&quoted), "{error}");
    assert!(error.to_string().len() < 200, "{error}");
}

/// Used for verifying that the echo cap keeps short strings whole, counts
/// characters rather than bytes, and reports the full byte length.
#[test]
fn echoed_quotes_whole_strings_up_to_the_cap_and_marks_longer_ones() {
    assert_eq!(echoed("BOGUS"), "BOGUS");
    assert_eq!(echoed(""), "");
    let at_cap = "Z".repeat(MAX_ECHOED_STRING_CHARS);
    assert_eq!(echoed(&at_cap), at_cap);
    let head = "\u{e9}".repeat(MAX_ECHOED_STRING_CHARS);
    let wide = format!("{head}\u{e9}");
    assert_eq!(echoed(&wide), format!("{head}... (130 bytes)"));
}

/// Used for proving no truncation, trailing byte, flipped byte or overwritten
/// header word of the synthetic v2 container makes the BT4 reader panic,
/// exhaust memory or accept a file that stops short or runs long, and that a
/// corrupted container the reader does admit still loads every tensor and
/// validates without a panic.
///
/// `Bt4Model::open` reads a path, so each case is written to one scratch file.
#[test]
fn corrupted_v2_containers_are_refused_without_panicking() {
    let seed = tiny_v2_model();
    let path = temporary_path("sweep");
    let report = sweep("BT4", &seed, true, Shape::FULL, |bytes| {
        fs::write(&path, bytes).expect("write sweep case");
        let Ok(model) = Bt4Model::open(&path) else {
            return false;
        };
        for index in 0..model.tensors().len() {
            let _ = model.load_tensor(index);
        }
        let _ = model.validate_numeric_weights();
        true
    });
    fs::remove_file(path).expect("remove sweep case");
    assert!(report.cases > 500, "the sweep shrank: {report:?}");
}

/// Used for building the small structurally valid v2 container
/// exercised by the parser tests.
///
/// The synthetic model uses one encoder block, no learned position embedding,
/// an empty policy encoder sequence, and all-zero weights.
///
/// # Returns
///
/// Complete serialized model bytes.
fn tiny_v2_model() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    put_u32(&mut out, 2);
    put_string(&mut out, "tiny-v2");
    put_string(&mut out, "CLASSICAL_112");
    put_string(&mut out, "NONE");
    for value in [4, 2, 4, 1, 2, 8] {
        put_u32(&mut out, value);
    }
    put_f32(&mut out, 1.0e-6);

    for dimension in [3, 1, 1, 1, 1] {
        put_u32(&mut out, dimension);
    }
    for activation in ["MISH", "NONE", "MISH"] {
        put_string(&mut out, activation);
    }
    out.extend_from_slice(&[0; 4]);

    put_dense(&mut out, 4, 4);
    put_u32(&mut out, 1); // body encoder count
    put_encoder(&mut out, 4, 2, 3);

    // Policy: width 4, no policy-only encoders, Q/K width 2.
    put_dense(&mut out, 4, 4);
    put_u32(&mut out, 0);
    put_dense(&mut out, 4, 2);
    put_dense(&mut out, 4, 2);
    put_array(&mut out, 8);
    put_string(&mut out, "MISH");

    // Value: per-token width 1, flatten 2 tokens -> hidden 2 -> WDL 3.
    put_dense(&mut out, 4, 1);
    put_dense(&mut out, 2, 2);
    put_dense(&mut out, 2, 3);
    put_string(&mut out, "MISH");
    out
}

/// Used for serializing one synthetic encoder block with a Mish
/// activation and the single-block v2 residual alpha.
///
/// # Arguments
///
/// * `out` - destination byte buffer
/// * `width` - token width of the block
/// * `heads` - attention head count written for the block
/// * `hidden` - FFN hidden width
fn put_encoder(out: &mut Vec<u8>, width: u32, heads: u32, hidden: u32) {
    put_u32(out, heads);
    for _ in 0..4 {
        put_dense(out, width, width);
    }
    put_dense(out, width, hidden);
    put_dense(out, hidden, width);
    for _ in 0..4 {
        put_array(out, width);
    }
    put_string(out, "MISH");
    put_f32(out, 0.840_896_4);
}

/// Used for serializing one dense layer as dimensions, a zeroed weight
/// matrix, and a zeroed bias vector.
///
/// # Arguments
///
/// * `out` - destination byte buffer
/// * `input` - input dimension written before the tensors
/// * `output` - output dimension written before the tensors
fn put_dense(out: &mut Vec<u8>, input: u32, output: u32) {
    put_u32(out, input);
    put_u32(out, output);
    put_array(out, input * output);
    put_array(out, output);
}

/// Used for serializing one length-prefixed all-zero float tensor.
///
/// # Arguments
///
/// * `out` - destination byte buffer
/// * `count` - number of zero float values to write
fn put_array(out: &mut Vec<u8>, count: u32) {
    put_u32(out, count);
    for _ in 0..count {
        put_f32(out, 0.0);
    }
}

/// Used for serializing one length-prefixed UTF-8 string.
///
/// # Arguments
///
/// * `out` - destination byte buffer
/// * `value` - string contents to append after the length prefix
///
/// # Panics
///
/// Panics if the string length does not fit in a `u32`.
fn put_string(out: &mut Vec<u8>, value: &str) {
    put_u32(
        out,
        u32::try_from(value.len()).expect("test string length fits u32"),
    );
    out.extend_from_slice(value.as_bytes());
}

/// Used for serializing one `f32` as its little-endian bit pattern.
///
/// # Arguments
///
/// * `out` - destination byte buffer
/// * `value` - float value to write
fn put_f32(out: &mut Vec<u8>, value: f32) {
    put_u32(out, value.to_bits());
}

/// Used for serializing one little-endian unsigned 32-bit value.
///
/// # Arguments
///
/// * `out` - destination byte buffer
/// * `value` - unsigned value to write
fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Used for building a unique temporary model path from the process id
/// and a nanosecond nonce.
///
/// # Arguments
///
/// * `label` - short tag distinguishing the calling test
///
/// # Returns
///
/// Collision-resistant path inside the system temporary directory.
///
/// # Panics
///
/// Panics if the system clock reports a time before the Unix epoch.
fn temporary_path(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "janus-bt4-{label}-{}-{nonce}.bin",
        std::process::id()
    ))
}
