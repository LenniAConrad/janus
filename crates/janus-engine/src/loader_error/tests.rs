//! Unit tests of the shared model-loader plumbing: the capped file read, the
//! in-memory length cap and the per-loader error prefixes.

use super::{check_buffer_len, read_model_contents, read_model_file, ModelFileError};
#[cfg(feature = "cnn")]
use crate::cnn::{CnnError, CnnErrorKind};
use crate::nnue::{NnueError, NnueErrorKind};
use crate::sf19_nnue::{Sf19NnueError, Sf19NnueErrorKind};
use crate::upstream_nnue::{UpstreamNnueError, UpstreamNnueErrorKind};
use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};

/// Used for writing a uniquely named temporary file and returning its path.
fn temp_file(name: &str, contents: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "janus-model-file-{}-{name}.bin",
        std::process::id()
    ));
    std::fs::write(&path, contents).unwrap();
    path
}

/// Used for proving a file exactly at the limit is returned whole.
#[test]
fn a_file_at_the_limit_is_read_whole() {
    let path = temp_file("at-limit", &[7; 16]);
    let bytes = read_model_file(&path, 16, "TEST");
    std::fs::remove_file(&path).unwrap();
    assert_eq!(bytes.unwrap(), vec![7; 16]);
}

/// Used for proving one byte over the limit is refused with the figure.
#[test]
fn a_file_over_the_limit_names_the_kind_and_the_size() {
    let path = temp_file("over-limit", &[7; 17]);
    let result = read_model_file(&path, 16, "TEST");
    std::fs::remove_file(&path).unwrap();
    let Err(ModelFileError::ResourceLimit(message)) = result else {
        panic!("an oversized file must be a resource-limit refusal");
    };
    assert_eq!(message, "TEST file is 17 bytes; limit is 16");
}

/// Used for proving a missing file is an I/O failure, not a size refusal.
#[test]
fn a_missing_file_is_an_io_failure() {
    let path = std::env::temp_dir().join(format!("janus-model-file-{}-absent", std::process::id()));
    assert!(matches!(
        read_model_file(&path, 16, "TEST"),
        Err(ModelFileError::Io(_))
    ));
}

/// Used for verifying that a source growing after metadata admission consumes only one
/// extra byte, even when the model-family limit would allow a much larger allocation.
#[test]
fn growing_model_reads_stop_at_the_metadata_sentinel() {
    for declared in [0, 16] {
        let mut source = io::Cursor::new(vec![7; 4096]);
        let result = read_model_contents(&mut source, declared, 8192, "TEST");
        let Err(ModelFileError::Io(error)) = result else {
            panic!("growth after metadata admission must fail");
        };
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(source.position(), declared + 1);
        assert_eq!(
            error.to_string(),
            format!(
                "TEST file changed length while reading: expected {declared} bytes, read {}",
                declared + 1
            )
        );
    }
}

/// Used for verifying that stable empty/short sources succeed, truncation fails, and
/// impossible sentinel capacities fail before any read rather than overflowing.
#[test]
fn metadata_sized_model_reads_check_eof_and_capacity() {
    for size in [0, 16] {
        let contents = vec![7; size];
        assert_eq!(
            read_model_contents(&contents[..], size as u64, size, "TEST").unwrap(),
            contents
        );
    }
    let result = read_model_contents(&[7; 15][..], 16, 8192, "TEST");
    let Err(ModelFileError::Io(error)) = result else {
        panic!("truncation after metadata admission must fail");
    };
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert_eq!(
        error.to_string(),
        "TEST file changed length while reading: expected 16 bytes, read 15"
    );

    let mut source = io::Cursor::new([7]);
    assert!(matches!(
        read_model_contents(&mut source, u64::MAX, usize::MAX, "TEST"),
        Err(ModelFileError::ResourceLimit(_))
    ));
    assert_eq!(source.position(), 0);
}

/// Used for handing one loader a file a byte over `cap` and returning its
/// refusal.
///
/// On Linux and macOS the file is sparse and occupies no disk blocks
/// (Windows may allocate them); reading it would cost `cap` bytes of
/// memory.
///
/// # Panics
///
/// Panics when the loader admits the file.
fn refusal_of_oversized_sparse_file(
    name: &str,
    cap: u64,
    load: impl FnOnce(&Path) -> Result<(), String>,
) -> String {
    let path = temp_file(name, &[]);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(cap + 1)
        .unwrap();
    let result = load(&path);
    std::fs::remove_file(&path).unwrap();
    result.expect_err(name)
}

/// Used for proving every model loader measures the file before it reads
/// or allocates anything (`JAN-SEC-005`): only the length check's refusal
/// names both the declared size and the cap, while a loader that read
/// first would spend the cap in memory before it could refuse.
#[test]
fn every_loader_refuses_an_oversized_sparse_file_before_reading() {
    /// One loader under test: its name, its cap, a call that loads a
    /// path, and how its refusal names the file kind.
    type LoaderCase = (
        &'static str,
        u64,
        fn(&Path) -> Result<(), String>,
        &'static str,
    );
    let upstream_cap = crate::upstream_nnue::MAX_UPSTREAM_MODEL_BYTES as u64;
    let cases: &[LoaderCase] = &[
        (
            "nnue",
            crate::nnue::MAX_MODEL_BYTES as u64,
            |path| {
                crate::CompactNnue::load(path)
                    .map(drop)
                    .map_err(|e| e.to_string())
            },
            "NNUE file is",
        ),
        (
            "upstream",
            upstream_cap,
            |path| {
                crate::UpstreamNnue::load(path)
                    .map(drop)
                    .map_err(|e| e.to_string())
            },
            "Stockfish NNUE file is",
        ),
        (
            "sf19",
            upstream_cap,
            |path| {
                crate::Sf19Nnue::load(path)
                    .map(drop)
                    .map_err(|e| e.to_string())
            },
            "Stockfish 19 NNUE file is",
        ),
        (
            "small",
            upstream_cap,
            |path| {
                crate::SmallNnue::load(path)
                    .map(drop)
                    .map_err(|e| e.to_string())
            },
            "Stockfish small NNUE file is",
        ),
        #[cfg(feature = "cnn")]
        (
            "cnn",
            crate::cnn::MAX_MODEL_BYTES as u64,
            |path| {
                crate::CnnModel::load(path)
                    .map(drop)
                    .map_err(|e| e.to_string())
            },
            "LC0J file is",
        ),
        #[cfg(feature = "bt4")]
        (
            "bt4",
            crate::bt4::MAX_MODEL_BYTES,
            |path| {
                crate::bt4::Bt4Model::open(path)
                    .map(drop)
                    .map_err(|e| e.to_string())
            },
            "BT4 model is",
        ),
    ];
    for &(name, cap, load, kind) in cases {
        let message = refusal_of_oversized_sparse_file(name, cap, load);
        let declared = format!("{kind} {} bytes", cap + 1);
        assert!(message.contains(&declared), "{name}: {message}");
        assert!(
            message.contains(&format!("limit is {cap}")),
            "{name}: {message}"
        );
    }
}

/// Used for proving the in-memory cap accepts the limit and names the
/// figure when it is passed.
#[test]
fn the_buffer_cap_accepts_the_limit_and_refuses_one_more() {
    assert!(check_buffer_len(16, 16, "TEST").is_ok());
    let Err(ModelFileError::ResourceLimit(message)) = check_buffer_len(17, 16, "TEST") else {
        panic!("an oversized buffer must be a resource-limit refusal");
    };
    assert_eq!(message, "TEST buffer is 17 bytes; limit is 16");
}

/// Check the actual file entry points, including the two readers that
/// share an error type and the optional policy networks.
#[test]
fn every_loader_keeps_the_io_error_as_its_source() {
    let path = std::env::temp_dir().join(format!("janus-absent-{}", std::process::id()));
    assert!(!path.try_exists().unwrap());
    let check = |error: &dyn Error| {
        let cause = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(cause.kind(), io::ErrorKind::NotFound);
    };
    check(&crate::CompactNnue::load(&path).err().unwrap());
    check(&crate::UpstreamNnue::load(&path).err().unwrap());
    check(&crate::SmallNnue::load(&path).err().unwrap());
    check(&crate::Sf19Nnue::load(&path).err().unwrap());
    #[cfg(feature = "cnn")]
    check(&crate::CnnModel::load(&path).err().unwrap());
    #[cfg(feature = "bt4")]
    check(&crate::bt4::Bt4Model::open(&path).err().unwrap());
}

/// Reusing an upstream reader must preserve the I/O cause and context.
#[test]
fn sf19_keeps_the_source_of_an_upstream_read_error() {
    let upstream = UpstreamNnueError::from(io::Error::from(io::ErrorKind::PermissionDenied));
    let message = upstream.message().to_owned();
    let converted = Sf19NnueError::from(upstream);
    assert_eq!(converted.kind(), Sf19NnueErrorKind::Io);
    assert_eq!(converted.message(), message);
    let cause = converted
        .source()
        .unwrap()
        .downcast_ref::<io::Error>()
        .unwrap();
    assert_eq!(cause.kind(), io::ErrorKind::PermissionDenied);
}

/// Used for pinning the text and category each loader reports for a raw
/// I/O failure and for a size guard, because the `loader_error!` macro
/// generates both and a prefix typo would otherwise be silent.
#[test]
fn every_loader_reports_its_own_io_prefix_and_the_shared_size_guard() {
    let failure = || io::Error::new(io::ErrorKind::NotFound, "gone");
    let guard = || ModelFileError::ResourceLimit("too big".to_owned());

    #[cfg(feature = "cnn")]
    {
        let cnn = CnnError::from(failure());
        assert_eq!(
            (cnn.kind(), cnn.message()),
            (CnnErrorKind::Io, "LC0J I/O failed: gone")
        );
        assert_eq!(CnnError::from(guard()).kind(), CnnErrorKind::ResourceLimit);
    }
    let nnue = NnueError::from(failure());
    assert_eq!(
        (nnue.kind(), nnue.message()),
        (NnueErrorKind::Io, "NNUE I/O failed: gone")
    );
    let sf19 = Sf19NnueError::from(failure());
    assert_eq!(
        (sf19.kind(), sf19.message()),
        (Sf19NnueErrorKind::Io, "Stockfish 19 NNUE I/O failed: gone")
    );
    let upstream = UpstreamNnueError::from(failure());
    assert_eq!(
        (upstream.kind(), upstream.message()),
        (UpstreamNnueErrorKind::Io, "Stockfish NNUE I/O failed: gone")
    );

    assert_eq!(
        NnueError::from(guard()).kind(),
        NnueErrorKind::ResourceLimit
    );
    assert_eq!(
        Sf19NnueError::from(guard()).kind(),
        Sf19NnueErrorKind::ResourceLimit
    );
    let upstream = UpstreamNnueError::from(guard());
    assert_eq!(
        (upstream.kind(), upstream.message()),
        (UpstreamNnueErrorKind::ResourceLimit, "too big")
    );
    assert!(matches!(
        UpstreamNnueError::from(ModelFileError::Io(failure())).kind(),
        UpstreamNnueErrorKind::Io
    ));
}

/// Used for a four-field image the sweep tests below corrupt: a magic word,
/// a count and that many one-byte records, accepted only at its exact length.
fn counted_image() -> Vec<u8> {
    let mut bytes = b"JNSX".to_vec();
    bytes.extend_from_slice(&40_u32.to_le_bytes());
    bytes.extend((0..40_u8).map(|value| value.wrapping_mul(3)));
    bytes
}

/// Used for a parser of [`counted_image`] that reads its count from the file
/// and refuses anything that is not exactly that long.
fn parse_counted(bytes: &[u8]) -> bool {
    let Some(header) = bytes.get(..8) else {
        return false;
    };
    let count = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    &header[..4] == b"JNSX" && usize::try_from(count).is_ok_and(|count| bytes.len() == 8 + count)
}

/// Used for proving a careful parser passes the sweep and that the sweep
/// reaches every kind of case: refused prefixes and trailing bytes, plus
/// flips and word overwrites that a count-agnostic payload accepts.
#[test]
fn the_sweep_passes_a_parser_that_checks_every_length() {
    use super::mutation::{sweep, Shape};
    let seed = counted_image();
    let report = sweep("counted", &seed, true, Shape::FULL, parse_counted);
    assert!(report.cases > 100, "{report:?}");
    // The 40 payload bytes may change freely, so some flips are accepted.
    assert!(
        report.accepted > 0 && report.accepted < report.cases,
        "{report:?}"
    );
}

/// Used for proving the sweep is a function of the seed and the shape alone.
#[test]
fn the_sweep_is_deterministic() {
    use super::mutation::{sweep, Shape};
    let seed = counted_image();
    let mut first = Vec::new();
    sweep("counted", &seed, true, Shape::FULL, |bytes| {
        first.push(bytes.to_vec());
        parse_counted(bytes)
    });
    let mut second = Vec::new();
    sweep("counted", &seed, true, Shape::FULL, |bytes| {
        second.push(bytes.to_vec());
        parse_counted(bytes)
    });
    assert_eq!(first, second);
}

/// Used for proving a parser that accepts a truncated image fails the sweep.
#[test]
#[should_panic(expected = "was accepted")]
fn the_sweep_fails_a_parser_that_accepts_a_prefix() {
    use super::mutation::{sweep, Shape};
    let seed = counted_image();
    sweep("lenient", &seed, true, Shape::FULL, |bytes| {
        bytes.len() >= 8
    });
}

/// Used for proving a parser that panics on a corrupted count fails the sweep
/// and that the failure names the mutation.
#[test]
#[should_panic(expected = "the parser panicked on byte 6 xor 0xff")]
fn the_sweep_names_the_mutation_a_parser_panics_on() {
    use super::mutation::{sweep, Shape};
    let seed = counted_image();
    sweep("panicky", &seed, true, Shape::FULL, |bytes| {
        if bytes.len() < 8 {
            return false;
        }
        let count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        // The bug a sweep exists to find: a count trusted before it is checked
        // against the file.
        assert!(count < 1_000_000, "a count the file does not back");
        bytes.len() == 8 + usize::try_from(count).unwrap()
    });
}
