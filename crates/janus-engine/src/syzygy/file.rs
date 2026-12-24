//! Bounded positional reads and the shared pool of open table files.
//!
//! A table keeps its captured length. Disk reads acquire a lease for a
//! regular file, then read at an explicit offset without holding the pool
//! lock. The pool reserves space before opening outside the lock and closes
//! the least recently used idle file first when it is full.

// Parses untrusted input: failures are `Err`, never a panic, and indexing and
// slicing are checked. Tests keep their unwraps.
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)
)]

use super::SyzygyError;
use std::collections::VecDeque;
use std::fs;
use std::io::{self, Read};
#[cfg(not(any(unix, windows)))]
use std::io::{Seek, SeekFrom};
use std::path::Path;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// Path and access failures require a new registry. Other filesystem errors
/// may clear within the existing registry, including a changed file length.
fn file_io_error(operation: impl std::fmt::Display, error: &io::Error) -> SyzygyError {
    let message = format!("{operation}: {error}");
    match error.kind() {
        io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied | io::ErrorKind::InvalidInput => {
            SyzygyError::new(message)
        }
        _ => SyzygyError::retryable(message),
    }
}

/// Used for buffering files at most this large fully in memory at open time.
///
/// The three-to-five-men set contains many tiny tables; buffering them
/// avoids both syscalls and block-cache traffic entirely.
pub(crate) const FULL_BUFFER_LIMIT: u64 = 256 * 1024;

/// Used for reading one metadata-classified small file with an exact cap.
///
/// Reserving one sentinel byte beyond the recorded length lets the read
/// distinguish exact input from concurrent growth without buffering an
/// unbounded changing file. The reservation is fallible, and the caller's
/// reader is never asked for more than the recorded length plus that byte.
///
/// # Arguments
///
/// * `reader` - byte source positioned at the start of the file
/// * `expected_len` - file length captured from metadata
/// * `path` - source path used only in diagnostics
///
/// # Returns
///
/// Exactly `expected_len` bytes when the source remained stable.
///
/// # Errors
///
/// Returns [`SyzygyError`] when the classified length exceeds the buffering
/// limit, capacity cannot be reserved, the read fails, or the source is
/// shorter or longer than the captured length.
pub(super) fn read_buffered_exact(
    reader: &mut impl Read,
    expected_len: u64,
    path: &Path,
) -> Result<Vec<u8>, SyzygyError> {
    if expected_len > FULL_BUFFER_LIMIT {
        return Err(SyzygyError::new(format!(
            "buffered table {} exceeds the {FULL_BUFFER_LIMIT}-byte limit",
            path.display()
        )));
    }
    let read_limit = expected_len
        .checked_add(1)
        .ok_or_else(|| SyzygyError::new("buffered table read limit overflows"))?;
    let capacity = usize::try_from(read_limit)
        .map_err(|_| SyzygyError::new("buffered table exceeds address space"))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(capacity).map_err(|error| {
        SyzygyError::retryable(format!(
            "reserve buffered table {}: {error}",
            path.display()
        ))
    })?;
    reader
        .take(read_limit)
        .read_to_end(&mut bytes)
        .map_err(|error| file_io_error(format_args!("read {}", path.display()), &error))?;
    let actual_len = u64::try_from(bytes.len())
        .map_err(|_| SyzygyError::new("buffered table length exceeds address space"))?;
    if actual_len != expected_len {
        return Err(SyzygyError::retryable(format!(
            "table {} changed length while opening: expected {expected_len} bytes, read {actual_len}",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Used for creating a zeroed positional-read destination fallibly.
///
/// A successful exact reservation ensures the subsequent resize performs no
/// allocation, so allocation refusal is returned as a tablebase error rather
/// than surfacing from `vec![0; length]`.
///
/// # Arguments
///
/// * `length` - exact destination length in bytes
///
/// # Returns
///
/// A zero-filled vector of `length` bytes.
///
/// # Errors
///
/// Returns [`SyzygyError`] when the requested capacity cannot be represented
/// or allocated.
pub(super) fn zeroed_read_buffer(length: usize) -> Result<Vec<u8>, SyzygyError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|error| {
        SyzygyError::retryable(format!(
            "reserve table read buffer of {length} bytes: {error}"
        ))
    })?;
    bytes.resize(length, 0);
    Ok(bytes)
}

/// Maximum number of disk-backed handles, including active and reserved slots.
pub(super) const FILE_POOL_LIMIT: usize = 16;

#[cfg(any(unix, windows))]
type ReadHandle = fs::File;
#[cfg(not(any(unix, windows)))]
type ReadHandle = Mutex<fs::File>;

#[cfg(any(unix, windows))]
fn handle_len(file: &ReadHandle) -> io::Result<u64> {
    Ok(file.metadata()?.len())
}

#[cfg(not(any(unix, windows)))]
fn handle_len(file: &ReadHandle) -> io::Result<u64> {
    Ok(file
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .metadata()?
        .len())
}

/// Descriptor pool scoped to a single registry and keyed by physical file ID.
#[derive(Default)]
pub(super) struct HandlePool {
    state: Mutex<PoolState>,
    changed: Condvar,
    #[cfg(test)]
    open_attempts: AtomicUsize,
    #[cfg(test)]
    positional_reads: AtomicUsize,
}

#[derive(Default)]
struct PoolState {
    // Most recently leased first. An Arc in this list with no other owners
    // is eligible for replacement.
    files: VecDeque<(u32, Arc<ReadHandle>)>,
    // Each reservation owns one slot, including any handle it is retiring.
    // A file ID appears at most once across the files and reservations.
    opening: Vec<u32>,
}

impl HandlePool {
    fn acquire(&self, id: u32, path: &Path, expected: Option<u64>) -> io::Result<FileLease<'_>> {
        self.acquire_with(id, || {
            let file = crate::regular_file::open_regular_file(path)?;
            #[cfg(not(any(unix, windows)))]
            let file = Mutex::new(file);
            if let Some(length) = expected {
                if handle_len(&file)? != length {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "table length changed",
                    ));
                }
            }
            Ok(file)
        })
    }

    /// Acquires a cached handle or reserves room for the only opener for this
    /// ID. The retiring descriptor closes before its replacement opens.
    fn acquire_with(
        &self,
        id: u32,
        open: impl FnOnce() -> io::Result<ReadHandle>,
    ) -> io::Result<FileLease<'_>> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let retired = loop {
            if let Some(index) = state.files.iter().position(|(number, _)| *number == id) {
                if let Some((_, file)) = state.files.remove(index) {
                    let lease = FileLease {
                        pool: self,
                        file: Some(Arc::clone(&file)),
                    };
                    state.files.push_front((id, file));
                    return Ok(lease);
                }
            }
            if !state.opening.contains(&id) {
                if state.files.len() + state.opening.len() < FILE_POOL_LIMIT {
                    break None;
                }
                if let Some(idle) = state
                    .files
                    .iter()
                    .rposition(|(_, file)| Arc::strong_count(file) == 1)
                {
                    break state.files.remove(idle);
                }
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        };
        state.opening.push(id);
        drop(state);
        drop(retired);

        #[cfg(test)]
        self.open_attempts.fetch_add(1, Ordering::Relaxed);
        let opened = open();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.opening.retain(|number| *number != id);
        let lease = opened.map(|file| {
            let file = Arc::new(file);
            state.files.push_front((id, Arc::clone(&file)));
            FileLease {
                pool: self,
                file: Some(file),
            }
        });
        // A successful open unblocks the waiters for this ID. A failed
        // open frees a slot for any ID. One arbitrary waiter may miss both.
        self.changed.notify_all();
        lease
    }

    /// Clear an idle handle after a failed initial load so a repaired path
    /// can be reopened. The table's load mutex excludes other initial loads.
    pub(super) fn forget(&self, id: u32) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let previous = state.files.len();
        state
            .files
            .retain(|(number, file)| *number != id || Arc::strong_count(file) != 1);
        if state.files.len() != previous {
            self.changed.notify_all();
        }
    }

    #[cfg(test)]
    pub(super) fn open_count(&self) -> usize {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.files.len() + state.opening.len()
    }

    #[cfg(test)]
    pub(super) fn open_attempts(&self) -> usize {
        self.open_attempts.load(Ordering::Relaxed)
    }

    /// Logical positional reads from disk-backed tables in this pool.
    #[cfg(test)]
    pub(super) fn read_count(&self) -> usize {
        self.positional_reads.load(Ordering::Relaxed)
    }
}

/// Releases the strong reference under the pool lock before waking readers.
/// This prevents a waiter from missing the transition to an idle handle.
struct FileLease<'a> {
    pool: &'a HandlePool,
    file: Option<Arc<ReadHandle>>,
}

impl FileLease<'_> {
    fn file(&self) -> io::Result<&ReadHandle> {
        self.file
            .as_deref()
            .ok_or_else(|| io::Error::other("released table file"))
    }
}

impl Drop for FileLease<'_> {
    fn drop(&mut self) {
        let _guard = self
            .pool
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let became_idle = self
            .file
            .as_ref()
            .is_some_and(|file| Arc::strong_count(file) == 2);
        self.file = None;
        if became_idle {
            self.pool.changed.notify_all();
        }
    }
}

#[cfg(unix)]
fn read_at(file: &ReadHandle, offset: u64, buffer: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buffer, offset)
}

#[cfg(windows)]
fn read_at(file: &ReadHandle, offset: u64, buffer: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buffer, offset)
}

#[cfg(not(any(unix, windows)))]
fn read_at(file: &ReadHandle, offset: u64, buffer: &mut [u8]) -> io::Result<usize> {
    let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
    file.seek(SeekFrom::Start(offset))?;
    file.read(buffer)
}

struct PositionalReader<'a> {
    file: &'a ReadHandle,
    offset: u64,
}

impl Read for PositionalReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let read = read_at(self.file, self.offset, buffer)?;
        self.offset += read as u64;
        Ok(read)
    }
}

/// Backing storage of one opened table.
enum Backing {
    Memory(Vec<u8>),
    Disk {
        path: Arc<Path>,
        id: u32,
        pool: Arc<HandlePool>,
    },
}

/// One opened tablebase file with strictly bounded positional reads.
///
/// The length is captured at open time and every access is validated
/// against it; the file is treated as immutable for the lifetime of this
/// value, matching how tablebase sets are deployed.
pub(crate) struct BoundedFile {
    /// Used for storing the memory or disk backing.
    backing: Backing,
    /// Used for validating every read against the byte length at open time.
    len: u64,
}

impl BoundedFile {
    /// Opens an admitted regular file. Small files fit the configured
    /// whole-file allowance; larger ones keep only their path and length.
    pub(super) fn open(
        path: &Arc<Path>,
        id: u32,
        pool: &Arc<HandlePool>,
        buffer_limit: usize,
    ) -> Result<Self, SyzygyError> {
        let lease = pool
            .acquire(id, path, None)
            .map_err(|error| file_io_error("open", &error))?;
        let file = lease
            .file()
            .map_err(|error| file_io_error("open", &error))?;
        let len = handle_len(file).map_err(|error| file_io_error("stat", &error))?;
        if len <= FULL_BUFFER_LIMIT.min(buffer_limit as u64) {
            let bytes = read_buffered_exact(&mut PositionalReader { file, offset: 0 }, len, path)?;
            drop(lease);
            pool.forget(id);
            return Ok(Self::from_bytes(bytes));
        }
        Ok(Self {
            backing: Backing::Disk {
                path: Arc::clone(path),
                id,
                pool: Arc::clone(pool),
            },
            len,
        })
    }

    /// Allocation charge of the whole-file buffer, if this table owns one.
    pub(super) fn buffer_bytes(&self) -> usize {
        match &self.backing {
            Backing::Memory(bytes) => bytes.capacity(),
            Backing::Disk { .. } => 0,
        }
    }

    /// Used for wrapping fully in-memory table bytes.
    ///
    /// This constructor backs both fully buffered small files and the
    /// synthetic tables used by unit tests.
    ///
    /// # Arguments
    ///
    /// * `bytes` - complete table content
    ///
    /// # Returns
    ///
    /// A memory-backed file wrapper.
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Self {
        let len = bytes.len() as u64;
        Self {
            backing: Backing::Memory(bytes),
            len,
        }
    }

    /// Used for reading the recorded file length.
    ///
    /// # Returns
    ///
    /// Total byte length captured at open time.
    pub(crate) fn byte_len(&self) -> u64 {
        self.len
    }

    /// Used for borrowing a validated in-memory range when the backing is
    /// memory.
    ///
    /// # Arguments
    ///
    /// * `offset` - absolute byte offset of the range start
    /// * `length` - exact number of bytes requested
    ///
    /// # Returns
    ///
    /// `Some` slice for a memory backing whose range is fully inside the
    /// file, `None` for a disk backing or an out-of-range request.
    pub(crate) fn memory_slice(&self, offset: u64, length: usize) -> Option<&[u8]> {
        match &self.backing {
            Backing::Memory(bytes) => {
                let start = usize::try_from(offset).ok()?;
                let end = start.checked_add(length)?;
                bytes.get(start..end)
            }
            Backing::Disk { .. } => None,
        }
    }

    /// Used for reading an exact byte range at an absolute offset.
    ///
    /// The range is validated against the recorded length before any I/O;
    /// disk reads use the admitted handle at the requested offset.
    ///
    /// # Arguments
    ///
    /// * `offset` - absolute byte offset of the range start
    /// * `buffer` - destination filled completely on success
    ///
    /// # Returns
    ///
    /// `Ok(())` once `buffer` holds exactly the requested range.
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] when the range extends past the end of the
    /// file or on any I/O failure.
    pub(crate) fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), SyzygyError> {
        self.check_range(offset, buffer.len())?;
        self.read_validated_at(offset, buffer)
    }

    /// Rejects any span outside the length captured when the file opened.
    /// Call before allocating an owned destination or touching the backing.
    pub(super) fn check_range(&self, offset: u64, length: usize) -> Result<(), SyzygyError> {
        let length = u64::try_from(length)
            .map_err(|_| SyzygyError::new("table read length exceeds address space"))?;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| SyzygyError::new("table read range overflows"))?;
        if end > self.len {
            return Err(SyzygyError::new(format!(
                "table read of {length} bytes at offset {offset} exceeds file length {}",
                self.len
            )));
        }
        Ok(())
    }

    /// Fills a destination whose full range has passed `check_range`.
    /// A disk backing can still fail if the file changes or I/O fails.
    fn read_validated_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), SyzygyError> {
        match &self.backing {
            Backing::Memory(bytes) => {
                let start = usize::try_from(offset)
                    .map_err(|_| SyzygyError::new("table offset exceeds address space"))?;
                let source = start
                    .checked_add(buffer.len())
                    .and_then(|stop| bytes.get(start..stop))
                    .ok_or_else(|| SyzygyError::new("table read exceeds the in-memory table"))?;
                buffer.copy_from_slice(source);
                Ok(())
            }
            Backing::Disk { path, id, pool } => {
                #[cfg(test)]
                pool.positional_reads.fetch_add(1, Ordering::Relaxed);
                let lease = pool
                    .acquire(*id, path, Some(self.len))
                    .map_err(|error| file_io_error("reopen", &error))?;
                PositionalReader {
                    file: lease
                        .file()
                        .map_err(|error| file_io_error("table read", &error))?,
                    offset,
                }
                .read_exact(buffer)
                .map_err(|error| file_io_error("table read", &error))
            }
        }
    }

    /// Used for reading an owned byte vector at an absolute offset.
    ///
    /// # Arguments
    ///
    /// * `offset` - absolute byte offset of the range start
    /// * `length` - exact number of bytes requested
    ///
    /// # Returns
    ///
    /// Owned bytes of exactly `length` on success.
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] under the same conditions as
    /// [`Self::read_exact_at`]; the destination is only allocated after the
    /// range has been validated against the file length, and allocation
    /// refusal is returned as an error.
    pub(crate) fn read_vec_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, SyzygyError> {
        self.check_range(offset, length)?;
        let mut bytes = zeroed_read_buffer(length)?;
        self.read_validated_at(offset, &mut bytes)?;
        Ok(bytes)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // Test assertions and setup.
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn pending_open_allows_cached_reads_and_coalesces_same_id() {
        let pool = HandlePool::default();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let leases: Vec<_> = (0_u32..)
            .take(FILE_POOL_LIMIT - 1)
            .map(|id| pool.acquire(id, &path, None).unwrap())
            .collect();
        let id = u32::MAX;
        let timeout = Duration::from_secs(10);
        std::thread::scope(|scope| {
            let (started, reserved) = mpsc::channel();
            let (proceed, unblock_open) = mpsc::channel();
            let (release, unblock_drop) = mpsc::channel();
            let pool = &pool;
            let path = &path;
            scope.spawn(move || {
                let lease = pool
                    .acquire_with(id, || {
                        started.send(()).unwrap();
                        unblock_open.recv().unwrap();
                        let file = crate::regular_file::open_regular_file(path)?;
                        #[cfg(not(any(unix, windows)))]
                        let file = Mutex::new(file);
                        Ok(file)
                    })
                    .unwrap();
                unblock_drop.recv().unwrap();
                drop(lease);
            });
            reserved.recv_timeout(timeout).unwrap();
            let (cached, cached_read) = mpsc::channel();
            scope.spawn(move || {
                let lease = pool.acquire(0, path, None).unwrap();
                cached.send(pool.open_count()).unwrap();
                drop(lease);
            });
            let (same_id, same_id_read) = mpsc::channel();
            scope.spawn(move || {
                let lease = pool.acquire(id, path, None).unwrap();
                same_id.send(()).unwrap();
                drop(lease);
            });
            let count_during_open = cached_read.recv_timeout(timeout);
            proceed.send(()).unwrap();
            let read_after_open = same_id_read.recv_timeout(timeout);
            release.send(()).unwrap();
            assert_eq!(count_during_open.unwrap(), FILE_POOL_LIMIT);
            read_after_open.unwrap();
        });
        assert_eq!(pool.open_attempts(), FILE_POOL_LIMIT);
        drop(leases);
    }

    #[test]
    fn failed_open_returns_its_reservation() {
        let pool = HandlePool::default();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let leases: Vec<_> = (0_u32..)
            .take(FILE_POOL_LIMIT - 1)
            .map(|id| pool.acquire(id, &path, None).unwrap())
            .collect();
        let id = u32::MAX;
        let failed_open = pool.acquire_with(id, || Err(io::ErrorKind::Interrupted.into()));
        assert!(matches!(failed_open, Err(error) if error.kind() == io::ErrorKind::Interrupted));
        assert_eq!(pool.open_count(), FILE_POOL_LIMIT - 1);
        let recovered = pool.acquire(id, &path, None).unwrap();
        assert_eq!(pool.open_count(), FILE_POOL_LIMIT);
        assert_eq!(pool.open_attempts(), FILE_POOL_LIMIT + 1);
        drop((recovered, leases));
    }

    #[test]
    fn filesystem_errors_distinguish_path_failures_from_retryable_errors() {
        for kind in [
            io::ErrorKind::NotFound,
            io::ErrorKind::PermissionDenied,
            io::ErrorKind::InvalidInput,
        ] {
            assert!(!file_io_error("open", &kind.into()).retryable);
        }
        for kind in [
            io::ErrorKind::Interrupted,
            io::ErrorKind::InvalidData,
            io::ErrorKind::UnexpectedEof,
        ] {
            assert!(file_io_error("read", &kind.into()).retryable);
        }
    }
}
