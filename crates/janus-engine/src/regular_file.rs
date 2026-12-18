//! Opening a file the operator named without blocking on a special file.
//!
//! Model files and Syzygy tables are read from paths a GUI supplies. Opening
//! a FIFO for reading blocks until a writer appears, which would freeze the
//! UCI coordinator inside `setoption`, and a device such as `/dev/zero` never
//! reaches end of file. [`open_regular_file`] therefore checks that the path
//! names a regular file, after following symbolic links, before it opens it,
//! then checks the opened handle before returning it to a reader.
//!
//! On Linux x86-64/aarch64 and macOS, a nonblocking open also refuses a FIFO
//! substituted between the path and handle checks without waiting for a writer.
//! Other targets retain their ordinary open semantics. This does not bound
//! filesystem latency or detect changes to an admitted regular file's contents;
//! callers must preserve those contents throughout use.

use std::fs::File;
use std::io;
use std::path::Path;

/// `O_NONBLOCK` for the supported Unix ABIs, leaving regular-file reads unchanged.
///
/// Linux x86-64/aarch64 use `include/uapi/asm-generic/fcntl.h`'s octal 4000;
/// Darwin uses `bsd/sys/fcntl.h`'s hexadecimal 4. Other targets do not reuse
/// these ABI-specific values.
#[cfg(any(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    target_os = "macos"
))]
const NONBLOCKING_OPEN_FLAG: i32 = if cfg!(target_os = "macos") {
    0x4
} else {
    0o4000
};

/// Used for opening a model or table only after both its path and handle identify a
/// regular file.
///
/// Symlinks remain supported. On Linux x86-64/aarch64 and macOS, a nonblocking
/// open prevents a replacement FIFO from waiting for a writer between checks.
/// Other targets retain ordinary open semantics, so a replacement FIFO may
/// still block there. Regular-file contents must remain immutable during use.
///
/// # Arguments
///
/// * `path` - filesystem location of the file; symbolic links are followed
///
/// # Returns
///
/// The opened file, positioned at its start.
///
/// # Errors
///
/// Returns the error of reading the path's metadata (for example
/// [`io::ErrorKind::NotFound`]), an [`io::ErrorKind::InvalidInput`] error that
/// says what the path names instead when it is not a regular file, or the
/// error of opening it or reading the handle's metadata. A handle that is not
/// a regular file also produces [`io::ErrorKind::InvalidInput`].
pub fn open_regular_file(path: &Path) -> io::Result<File> {
    let file_type = std::fs::metadata(path)?.file_type();
    if !file_type.is_file() {
        let found = if file_type.is_dir() {
            "a directory"
        } else {
            "not a regular file (a FIFO, socket or device)"
        };
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is {found}", path.display()),
        ));
    }
    open_checked_handle(path)
}

/// Used for opening a prechecked path and validating the actual handle before any reads.
///
/// The path's earlier metadata can be stale. Inspecting the handle follows
/// any admitted symlink and rejects a substituted special file even if the
/// path changes again. Supported Unix ABIs open without waiting for a FIFO
/// writer; other targets retain ordinary open semantics.
///
/// # Errors
///
/// Propagates open/metadata errors and returns [`io::ErrorKind::InvalidInput`]
/// when the opened handle is not a regular file.
fn open_checked_handle(path: &Path) -> io::Result<File> {
    let mut options = File::options();
    options.read(true);
    #[cfg(any(
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
        target_os = "macos"
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(NONBLOCKING_OPEN_FLAG);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} opened as a non-regular file", path.display()),
        ));
    }
    Ok(file)
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::open_regular_file;
    use std::io::{ErrorKind, Read};

    /// Used for a scratch directory unique to one test.
    fn scratch(name: &str) -> std::path::PathBuf {
        let directory =
            std::env::temp_dir().join(format!("janus-regular-file-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn a_regular_file_opens_and_reads_from_its_start() {
        let directory = scratch("regular");
        let path = directory.join("model.bin");
        std::fs::write(&path, b"JANUS").unwrap();
        let mut text = String::new();
        open_regular_file(&path)
            .unwrap()
            .read_to_string(&mut text)
            .unwrap();
        assert_eq!(text, "JANUS");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_directory_and_a_missing_path_are_refused() {
        let directory = scratch("directory");
        let error = open_regular_file(&directory).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.to_string().ends_with("is a directory"), "{error}");
        let missing = open_regular_file(&directory.join("absent.nnue")).unwrap_err();
        assert_eq!(missing.kind(), ErrorKind::NotFound);
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// Used for verifying the replacement of a symlink target exactly between preflight
    /// and open, without relying on scheduling a race. The device must be refused before
    /// reading.
    #[cfg(unix)]
    #[test]
    fn a_replacement_device_is_refused_by_its_opened_handle() {
        let directory = scratch("replacement");
        let target = directory.join("target");
        let path = directory.join("model.nnue");
        std::fs::write(&target, b"JANUS").unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();
        let mut bytes = Vec::new();
        open_regular_file(&path)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        assert_eq!(bytes, b"JANUS");
        assert!(std::fs::metadata(&path).unwrap().is_file());
        std::fs::remove_file(&target).unwrap();
        std::os::unix::fs::symlink("/dev/zero", &target).unwrap();
        let error = super::open_checked_handle(&path).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.to_string().ends_with("opened as a non-regular file"));
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// Used for verifying that a FIFO is refused without blocking, since opening one with
    /// `File::open` blocks until a writer appears. The
    /// attempt runs on its own thread under a deadline; if it is still blocked
    /// there, the test opens the FIFO for writing to release it, then fails.
    #[cfg(unix)]
    #[test]
    fn a_fifo_is_refused_without_blocking() {
        use std::sync::mpsc;
        use std::time::Duration;

        let directory = scratch("fifo");
        let fifo = directory.join("model.nnue");
        if !crate::test_fixtures::make_fifo_or_skip(&fifo) {
            return;
        }
        let (sender, receiver) = mpsc::channel();
        let path = fifo.clone();
        let opener = std::thread::spawn(move || {
            sender.send(open_regular_file(&path).map(drop)).unwrap();
        });
        let outcome = receiver.recv_timeout(Duration::from_secs(10));
        if outcome.is_err() {
            drop(std::fs::OpenOptions::new().write(true).open(&fifo));
        }
        opener.join().unwrap();
        let error = outcome
            .expect("opening the FIFO blocked")
            .expect_err("a FIFO opened as a model file");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.to_string().contains("FIFO"), "{error}");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// Exercise the post-preflight open directly after substituting a FIFO.
    /// Release a blocked reader before failing so the original code is testable.
    #[cfg(any(
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
        target_os = "macos"
    ))]
    #[test]
    fn a_replacement_fifo_is_refused_without_blocking() {
        use std::sync::mpsc;
        use std::time::Duration;

        let directory = scratch("replacement-fifo");
        let target = directory.join("target");
        let path = directory.join("model.nnue");
        std::fs::write(&target, b"JANUS").unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();
        assert!(std::fs::metadata(&path).unwrap().is_file());
        std::fs::remove_file(&target).unwrap();
        if !crate::test_fixtures::make_fifo_or_skip(&target) {
            std::fs::remove_dir_all(&directory).unwrap();
            return;
        }
        let (sender, receiver) = mpsc::channel();
        let opener = std::thread::spawn(move || {
            sender
                .send(super::open_checked_handle(&path).map(drop))
                .unwrap();
        });
        let outcome = receiver.recv_timeout(Duration::from_secs(2));
        if matches!(outcome, Err(mpsc::RecvTimeoutError::Timeout)) {
            drop(std::fs::OpenOptions::new().write(true).open(&target));
        }
        opener.join().unwrap();
        let error = outcome
            .expect("opening a replacement FIFO blocked")
            .expect_err("a replacement FIFO opened as a model file");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.to_string().ends_with("opened as a non-regular file"));
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
