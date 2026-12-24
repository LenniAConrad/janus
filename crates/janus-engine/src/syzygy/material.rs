//! Material keys, table naming, and the tablebase registry.
//!
//! Every table is identified by a nibble-packed material key counting the
//! pieces of each color and kind. At initialization the registry enumerates
//! every canonical material configuration of three to seven men, checks the
//! configured directories for the corresponding `.rtbw` (and `.rtbz`) file,
//! and records the ones that exist. Table metadata is parsed lazily on
//! first probe and retained in the shared byte-budgeted cache.

// Table probing must not panic: failures are `Err`, indexing and slicing are
// checked. Tests keep their unwraps.
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)
)]

use super::cache::LruCache;
use super::encode::EncodeTables;
use super::file::{BoundedFile, HandlePool};
use super::table::{load_table, LoadedTable, TableKind, TableMeta, DTZ_MAGIC, WDL_MAGIC};
use super::SyzygyError;
use janus_core::{Color, Piece, PieceKind, Position};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Used for the maximum number of distinct directories admitted from one tablebase path list.
///
/// Ordinary installations use one or a few roots. This generous ceiling
/// keeps discovery bounded because every admitted root is checked against
/// every canonical three-to-seven-man table name.
pub(crate) const MAX_SYZYGY_DIRECTORIES: usize = 64;

/// Used for computing the nibble-packed material key of a position.
///
/// Each of the twelve (color, kind) piece classes contributes its count to
/// one hexadecimal nibble, so two positions share a key exactly when they
/// share a material distribution.
///
/// # Arguments
///
/// * `position` - position whose material is summarized
///
/// # Returns
///
/// Material key with white piece counts in the low six nibbles.
pub(crate) fn position_material_key(position: &Position) -> u64 {
    let mut key = 0u64;
    for color in [Color::White, Color::Black] {
        for kind in PieceKind::ALL {
            let count = u64::from(
                position
                    .piece_bitboard(Piece::new(color, kind))
                    .count_ones(),
            );
            key += count << nibble_shift(color, kind);
        }
    }
    key
}

/// Used for computing the material key of two explicit piece lists.
///
/// Kings are implicit: each side contributes one king in addition to the
/// listed pieces.
///
/// # Arguments
///
/// * `white` - white's non-king pieces
/// * `black` - black's non-king pieces
///
/// # Returns
///
/// Material key matching [`position_material_key`] for the same material.
pub(crate) fn side_lists_key(white: &[PieceKind], black: &[PieceKind]) -> u64 {
    let mut key = 1u64 << nibble_shift(Color::White, PieceKind::King);
    key += 1u64 << nibble_shift(Color::Black, PieceKind::King);
    for kind in white {
        key += 1u64 << nibble_shift(Color::White, *kind);
    }
    for kind in black {
        key += 1u64 << nibble_shift(Color::Black, *kind);
    }
    key
}

/// Summarizes one stored piece sequence, including both kings. The Syzygy
/// codes put the one-based kind in the low three bits and black in bit 3.
/// An undefined kind has no material key.
pub(super) fn table_pieces_key(pieces: &[u8]) -> Option<u64> {
    let mut key = 0;
    for &piece in pieces {
        let kind = *PieceKind::ALL.get(usize::from((piece & 7).checked_sub(1)?))?;
        let color = if piece & 8 == 0 {
            Color::White
        } else {
            Color::Black
        };
        key += 1 << nibble_shift(color, kind);
    }
    Some(key)
}

/// Used for locating a piece class's nibble inside the material key.
///
/// # Arguments
///
/// * `color` - piece color
/// * `kind` - piece kind
///
/// # Returns
///
/// Bit shift of the class's four-bit counter.
fn nibble_shift(color: Color, kind: PieceKind) -> u64 {
    // The class index is below twelve, so the shift is below 48.
    ((color.index() * 6 + kind.index()) * 4) as u64
}

/// Used for rendering one side's pieces as table-name letters.
///
/// # Arguments
///
/// * `pieces` - the side's non-king pieces sorted by descending strength
///
/// # Returns
///
/// `K` followed by one uppercase letter per piece.
pub(crate) fn side_code(pieces: &[PieceKind]) -> String {
    let mut code = String::from("K");
    for kind in pieces {
        code.push(match kind {
            PieceKind::Queen => 'Q',
            PieceKind::Rook => 'R',
            PieceKind::Bishop => 'B',
            PieceKind::Knight => 'N',
            _ => 'P',
        });
    }
    code
}

/// Used for ordering piece kinds by conventional table-name strength.
///
/// # Arguments
///
/// * `kind` - piece kind to weigh
///
/// # Returns
///
/// Higher values for stronger pieces (queen five down to pawn one).
fn strength(kind: PieceKind) -> u8 {
    match kind {
        PieceKind::Queen => 5,
        PieceKind::Rook => 4,
        PieceKind::Bishop => 3,
        PieceKind::Knight => 2,
        PieceKind::Pawn => 1,
        PieceKind::King => 6,
    }
}

/// Used for enumerating every canonical material configuration up to seven men.
///
/// Each configuration pairs the two sides' non-king piece multisets, both
/// sorted by descending strength. The pair is canonical when the first side
/// has more pieces, or equally many pieces and the lexicographically
/// stronger multiset; symmetric configurations appear once.
///
/// # Returns
///
/// Owned `(first, second)` piece lists in stable multiset traversal order;
/// callers may consume each canonical pair independently.
pub(crate) fn canonical_material_sets() -> Vec<(Vec<PieceKind>, Vec<PieceKind>)> {
    let kinds = [
        PieceKind::Queen,
        PieceKind::Rook,
        PieceKind::Bishop,
        PieceKind::Knight,
        PieceKind::Pawn,
    ];
    // Multisets sorted by descending strength, grouped by size 0..=5.
    let mut multisets: Vec<Vec<PieceKind>> = vec![Vec::new()];
    let mut frontier: Vec<Vec<PieceKind>> = vec![Vec::new()];
    for _ in 0..5 {
        let mut next = Vec::new();
        for prefix in &frontier {
            let start = prefix.last().map_or(0, |last| {
                // Every prefix element is drawn from `kinds`, so the lookup hits.
                kinds.iter().position(|k| k == last).unwrap_or(0)
            });
            for kind in kinds.iter().skip(start) {
                let mut extended = prefix.clone();
                extended.push(*kind);
                next.push(extended);
            }
        }
        multisets.extend(next.iter().cloned());
        frontier = next;
    }

    let mut sets = Vec::new();
    for first in &multisets {
        for second in &multisets {
            let men = first.len() + second.len();
            if men == 0 || men > 5 {
                continue;
            }
            let first_ranks = first.iter().map(|kind| strength(*kind));
            let second_ranks = second.iter().map(|kind| strength(*kind));
            let canonical = match first.len().cmp(&second.len()) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => first_ranks.ge(second_ranks),
            };
            if canonical {
                sets.push((first.clone(), second.clone()));
            }
        }
    }
    sets
}

/// Source of one physical table's bytes.
///
/// Disk paths cover the normal case; the memory variant backs synthetic
/// tables assembled by unit tests without touching the filesystem.
pub(crate) enum TableSource {
    /// Used for on-disk `.rtbw`/`.rtbz` files.
    Path(Arc<Path>),
    /// Used for synthetic in-memory tables in tests.
    #[cfg(test)]
    Memory(Vec<u8>),
}

impl TableSource {
    /// Used for opening the source as a bounded file.
    ///
    /// # Returns
    ///
    /// The opened bounded file.
    ///
    /// # Errors
    ///
    /// Returns [`super::SyzygyError`] when a disk source cannot be opened.
    fn open(&self, id: u32, storage: &Storage) -> Result<BoundedFile, SyzygyError> {
        match self {
            Self::Path(path) => {
                let buffer_limit = storage.cache().budget() / 16;
                BoundedFile::open(path, id, &storage.handles, buffer_limit)
            }
            #[cfg(test)]
            Self::Memory(bytes) => Ok(BoundedFile::from_bytes(bytes.clone())),
        }
    }
}

/// Delivery state of a diagnostic for one physical table.
#[derive(Default)]
enum LoadNotice {
    /// The file has never failed a load.
    #[default]
    Unseen,
    /// A diagnostic is waiting for the protocol coordinator.
    Pending(String),
    /// The coordinator has already received this file's diagnostic.
    Reported,
}

impl LoadNotice {
    fn record(&mut self, source: &TableSource, operation: &str, error: &SyzygyError) {
        if matches!(self, Self::Unseen) {
            let message = match source {
                TableSource::Path(path) => {
                    format!("{operation} failed: {}: {error}", path.display())
                }
                #[cfg(test)]
                TableSource::Memory(_) => format!("{operation} failed: table fixture: {error}"),
            };
            *self = Self::Pending(message);
        }
    }

    fn take(&mut self) -> Option<String> {
        let Self::Pending(message) = self else {
            return None;
        };
        let message = std::mem::take(message);
        *self = Self::Reported;
        Some(message)
    }
}

/// A registry retries a transient load at most twice after the original failure.
const MAX_LOAD_ATTEMPTS: u8 = 3;

struct FailedLoad {
    error: SyzygyError,
    generation: u64,
    attempts: u8,
}

#[derive(Default)]
struct LoadState {
    failure: Option<FailedLoad>,
    load_notice: LoadNotice,
    probe_notice: LoadNotice,
}

/// One physical file. Its lock serializes header loads across workers.
/// Successful probes acquire their cached table without taking this lock.
struct LazyTable {
    source: TableSource,
    state: Mutex<LoadState>,
}

impl LazyTable {
    fn new(source: TableSource) -> Self {
        Self {
            source,
            state: Mutex::default(),
        }
    }

    /// A retryable failure permits another attempt in a later search.
    fn load(
        &self,
        id: u32,
        kind: TableKind,
        meta: TableMeta,
        tables: &Tablebases,
    ) -> Result<Arc<LoadedTable>, SyzygyError> {
        let storage = &tables.storage;
        if let Some(loaded) = storage.table(id) {
            return Ok(loaded);
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(loaded) = storage.table(id) {
            return Ok(loaded);
        }
        let generation = tables.generation.load(Ordering::Relaxed);
        let mut attempts = 0;
        if let Some(failure) = &state.failure {
            if !failure.error.retryable
                || failure.attempts >= MAX_LOAD_ATTEMPTS
                || failure.generation == generation
            {
                return Err(failure.error.clone());
            }
            attempts = failure.attempts;
        }
        let result = self
            .source
            .open(id, storage)
            .and_then(|file| load_table(file, kind, meta, &tables.encode));
        match result {
            Ok(loaded) => {
                state.failure = None;
                let bytes = loaded.cache_bytes() + CACHE_ENTRY_BYTES;
                let loaded = Arc::new(loaded);
                storage.cache().insert(
                    CacheKey::Table(id),
                    Cached::Table(Arc::clone(&loaded)),
                    bytes,
                );
                Ok(loaded)
            }
            Err(error) => {
                storage.handles.forget(id);
                state.load_notice.record(&self.source, "load", &error);
                state.failure = Some(FailedLoad {
                    error: error.clone(),
                    generation,
                    attempts: attempts + 1,
                });
                Err(error)
            }
        }
    }

    fn take_notices(&self) -> [Option<String>; 2] {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        [state.load_notice.take(), state.probe_notice.take()]
    }
}

/// One registered material configuration and its lazily loaded tables.
pub(crate) struct TableEntry {
    /// Used for storing shared shape facts consumed by header parsing and probing.
    pub(crate) meta: TableMeta,
    /// The WDL block-cache identifier is `2 * index`, and DTZ uses the next slot.
    pub(crate) index: u32,
    /// Registered WDL source and its load state.
    wdl: LazyTable,
    /// Registered DTZ source and its load state, when discovery found a file.
    dtz: Option<LazyTable>,
}

impl TableEntry {
    /// Records a failure after successful header loading against the file probed.
    pub(super) fn record_probe_error(&self, kind: TableKind, error: &SyzygyError) {
        let slot = match kind {
            TableKind::Wdl => Some(&self.wdl),
            TableKind::Dtz => self.dtz.as_ref(),
        };
        if let Some(slot) = slot {
            let mut state = slot.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.probe_notice.record(&slot.source, "probe", error);
        }
    }

    /// Leases the parsed WDL file from the shared entry.
    ///
    /// # Errors
    ///
    /// Returns the underlying error if the file cannot be loaded.
    pub(crate) fn wdl_table(&self, tables: &Tablebases) -> Result<Arc<LoadedTable>, SyzygyError> {
        self.wdl
            .load(self.index * 2, TableKind::Wdl, self.meta, tables)
    }

    /// Leases the parsed DTZ file from the shared entry.
    ///
    /// # Errors
    ///
    /// Returns an error when DTZ was absent at discovery or could not load.
    pub(crate) fn dtz_table(&self, tables: &Tablebases) -> Result<Arc<LoadedTable>, SyzygyError> {
        self.dtz
            .as_ref()
            .ok_or_else(|| SyzygyError::new("no registered DTZ file for this material"))?
            .load(self.index * 2 + 1, TableKind::Dtz, self.meta, tables)
    }
}

/// Default aggregate budget for table buffers, parsed metadata and cached ranges.
pub const DEFAULT_CACHE_MIB: usize = 64;

/// Disk pages are shared by sparse indexes, length entries and compressed blocks.
const PAGE_BYTES: usize = 4096;

/// Account for the shared allocation, recency slot and lookup index even
/// when a valid compressed block holds only a few bytes.
const CACHE_ENTRY_BYTES: usize = 256;

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum CacheKey {
    Table(u32),
    Range {
        file: u32,
        start: u64,
        length: usize,
    },
}

enum Cached {
    Table(Arc<LoadedTable>),
    Range(Arc<[u8]>),
}

/// Shared cache and handle pool. Cache mutexes protect lookup and recency
/// only. File I/O and decoding run after the guard has been released.
pub(super) struct Storage {
    cache: Mutex<LruCache<CacheKey, Cached>>,
    handles: Arc<HandlePool>,
}

/// Page offset, byte within the page, and length (short at EOF).
/// The caller checks the complete requested range before paging.
fn page_at(file: &BoundedFile, offset: u64) -> Result<(u64, usize, usize), SyzygyError> {
    let page = offset / PAGE_BYTES as u64 * PAGE_BYTES as u64;
    let within = usize::try_from(offset - page)
        .map_err(|_| SyzygyError::new("page offset exceeds address space"))?;
    let length = usize::try_from((file.byte_len() - page).min(PAGE_BYTES as u64))
        .map_err(|_| SyzygyError::new("page length exceeds address space"))?;
    Ok((page, within, length))
}

impl Storage {
    fn cache(&self) -> MutexGuard<'_, LruCache<CacheKey, Cached>> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn table(&self, file: u32) -> Option<Arc<LoadedTable>> {
        let mut cache = self.cache();
        match cache.get(CacheKey::Table(file))? {
            Cached::Table(table) => Some(Arc::clone(table)),
            Cached::Range(_) => None,
        }
    }

    fn fetch_range(
        &self,
        file: &BoundedFile,
        id: u32,
        start: u64,
        length: usize,
    ) -> Result<Arc<[u8]>, SyzygyError> {
        let key = CacheKey::Range {
            file: id,
            start,
            length,
        };
        let bytes: Arc<[u8]> = file.read_vec_at(start, length)?.into();
        self.cache().insert(
            key,
            Cached::Range(Arc::clone(&bytes)),
            bytes.len() + CACHE_ENTRY_BYTES,
        );
        Ok(bytes)
    }

    /// Lends exactly one compressed block to the decoder without holding a lock.
    pub(super) fn with_block<T>(
        &self,
        file: &BoundedFile,
        id: u32,
        start: u64,
        length: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, SyzygyError>,
    ) -> Result<T, SyzygyError> {
        if let Some(bytes) = file.memory_slice(start, length) {
            return decode(bytes);
        }
        file.check_range(start, length)?;
        let (page, within, page_len) = page_at(file, start)?;
        // Large blocks use one exact range. Short blocks that cross a page
        // boundary need a contiguous buffer for the bit decoder.
        if length <= PAGE_BYTES && length > page_len - within {
            let mut bytes = super::file::zeroed_read_buffer(length)?;
            self.read_paged(file, id, start, &mut bytes)?;
            return decode(&bytes);
        }
        let (offset, skip, size) = if length > PAGE_BYTES {
            (start, 0, length)
        } else {
            (page, within, page_len)
        };
        let mut cache = self.cache();
        if cache.budget() < size + CACHE_ENTRY_BYTES {
            drop(cache);
            return decode(&file.read_vec_at(start, length)?);
        }
        let key = CacheKey::Range {
            file: id,
            start: offset,
            length: size,
        };
        let cached = match cache.get(key) {
            Some(Cached::Range(bytes)) => Some(Arc::clone(bytes)),
            _ => None,
        };
        drop(cache);
        let bytes = match cached {
            Some(bytes) => bytes,
            None => self.fetch_range(file, id, offset, size)?,
        };
        let block = bytes
            .get(skip..skip + length)
            .ok_or_else(|| SyzygyError::new("compressed block outside cached range"))?;
        decode(block)
    }

    /// Copies an index entry or a block that straddles two cache pages.
    pub(super) fn read_paged(
        &self,
        file: &BoundedFile,
        id: u32,
        mut offset: u64,
        mut dest: &mut [u8],
    ) -> Result<(), SyzygyError> {
        if let Some(bytes) = file.memory_slice(offset, dest.len()) {
            dest.copy_from_slice(bytes);
            return Ok(());
        }
        file.check_range(offset, dest.len())?;
        while !dest.is_empty() {
            let (page, start, length) = page_at(file, offset)?;
            let available = (length - start).min(dest.len());
            let mut cache = self.cache();
            if cache.budget() < length + CACHE_ENTRY_BYTES {
                drop(cache);
                return file.read_exact_at(offset, dest);
            }
            let (chunk, rest) = dest.split_at_mut(available);
            let key = CacheKey::Range {
                file: id,
                start: page,
                length,
            };
            let copy = |bytes: &[u8], chunk: &mut [u8]| {
                let source = bytes
                    .get(start..start + available)
                    .ok_or_else(|| SyzygyError::new("table read outside page"))?;
                chunk.copy_from_slice(source);
                Ok(())
            };
            if let Some(Cached::Range(bytes)) = cache.get(key) {
                copy(bytes, chunk)?;
            } else {
                drop(cache);
                copy(&self.fetch_range(file, id, page, length)?, chunk)?;
            }
            dest = rest;
            offset += available as u64;
        }
        Ok(())
    }
}

/// Registry and shared storage of every discovered tablebase file.
///
/// Built from the UCI `SyzygyPath` value and shared across search workers.
/// Probe accounting and limits belong to each [`super::Prober`].
pub struct Tablebases {
    /// Shared by all workers. The per-file mutex protects the retry decision;
    /// the generation only distinguishes searches and publishes no other data.
    generation: AtomicU64,
    pub(super) storage: Storage,
    /// Used for sharing the deterministic position-encoding tables.
    pub(crate) encode: EncodeTables,
    /// Used for owning every registered material configuration.
    pub(crate) entries: Vec<TableEntry>,
    /// Used for point lookups from a material key to its entry.
    by_key: HashMap<u64, usize>,
    /// Used for reporting the largest man count with a WDL file present.
    max_cardinality: usize,
    /// Used for reporting the number of WDL files found.
    wdl_files: usize,
    /// Used for reporting the number of DTZ files found.
    dtz_files: usize,
}

impl Tablebases {
    /// Used for scanning the configured directories for tablebase files.
    ///
    /// The path list uses the platform's conventional separator (`:` on
    /// Unix, `;` on Windows). Every canonical material configuration up to
    /// seven men is checked; a configuration is registered when its `.rtbw`
    /// file exists in any directory, and its `.rtbz` file is recorded when
    /// present. Discovery checks regular-file metadata and magic in each
    /// directory and takes the first file that passes both; full parsing is
    /// lazy. Missing candidates reuse scan-local path storage; each found
    /// file receives its own path, transferred to the registry when accepted.
    ///
    /// # Arguments
    ///
    /// * `paths` - separator-joined list of directories
    ///
    /// # Returns
    ///
    /// The populated registry; a path without any table files yields an
    /// empty registry with zero cardinality.
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] when the directory list contains more than 64
    /// distinct entries or its bounded directory vector or a candidate path
    /// cannot be reserved.
    pub fn new(paths: &str) -> Result<Self, SyzygyError> {
        let directories = syzygy_directories(paths)?;
        let mut tablebases = Self::empty();
        let mut candidate = PathBuf::new();
        for (first, second) in canonical_material_sets() {
            let code = format!("{}v{}", side_code(&first), side_code(&second));
            // Counted only if the prober would accept it. Matching by name
            // alone reported four kilobytes of random bytes named `KQvK.rtbw`
            // as "found 1 WDL file (up to 3-man)", which tells an operator
            // tablebases are active when every probe will silently fail
            // (`FIX-20260914-653`). This cannot reject a usable file: the
            // prober checks the same magic before reading anything else.
            // The magic is checked per directory, so a wrong-magic file in
            // an earlier directory does not hide a table in a later one.
            let Some(wdl_path) = find_in(
                &directories,
                &format!("{code}.rtbw"),
                WDL_MAGIC,
                &mut candidate,
            )?
            else {
                continue;
            };
            let dtz_path = find_in(
                &directories,
                &format!("{code}.rtbz"),
                DTZ_MAGIC,
                &mut candidate,
            )?;
            tablebases.wdl_files += 1;
            if dtz_path.is_some() {
                tablebases.dtz_files += 1;
            }
            tablebases.register(
                &first,
                &second,
                TableSource::Path(wdl_path.into()),
                dtz_path.map(|path| TableSource::Path(path.into())),
            );
        }
        Ok(tablebases)
    }

    /// Used for registering one material configuration with its sources.
    ///
    /// Both material keys (as-is and color-swapped) map to the entry;
    /// symmetric configurations register a single key.
    ///
    /// # Arguments
    ///
    /// * `first` - first-named side's non-king pieces
    /// * `second` - second-named side's non-king pieces
    /// * `wdl_source` - WDL byte source
    /// * `dtz_source` - optional DTZ byte source
    pub(crate) fn register(
        &mut self,
        first: &[PieceKind],
        second: &[PieceKind],
        wdl_source: TableSource,
        dtz_source: Option<TableSource>,
    ) {
        let meta = TableMeta::from_sides(first, second);
        let [key, key2] = meta.material_keys;
        self.max_cardinality = self.max_cardinality.max(usize::from(meta.piece_count));
        // The registry holds a few hundred tables; saturate rather than panic.
        let index = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        let entry_index = self.entries.len();
        self.entries.push(TableEntry {
            meta,
            index,
            wdl: LazyTable::new(wdl_source),
            dtz: dtz_source.map(LazyTable::new),
        });
        self.by_key.insert(key, entry_index);
        self.by_key.insert(key2, entry_index);
    }

    /// Used for looking up the entry covering a material key.
    ///
    /// # Arguments
    ///
    /// * `key` - material key from [`position_material_key`]
    ///
    /// # Returns
    ///
    /// The matching entry, or `None` when no table covers the material.
    pub(crate) fn entry_for(&self, key: u64) -> Option<&TableEntry> {
        self.by_key
            .get(&key)
            .and_then(|index| self.entries.get(*index))
    }

    /// Sets the aggregate resident cache budget in bytes.
    ///
    /// Shrinking evicts the least recently used entries immediately. Active
    /// probes may finish using their leases. A budget of zero disables
    /// retention. Callers can change the budget without clearing search state.
    pub fn set_cache_bytes(&self, bytes: usize) {
        self.storage.cache().resize(bytes);
    }

    /// Allows another attempt on tables with a transient load failure. The
    /// search coordinator calls this once before workers probe for a new search.
    pub(crate) fn begin_search(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn open_attempts(&self) -> usize {
        self.storage.handles.open_attempts()
    }

    /// Drains diagnostics in registry order, WDL before DTZ. Each physical
    /// file reports its first load failure and its first probe failure once.
    pub fn take_load_warnings(&self) -> Vec<String> {
        self.entries
            .iter()
            .flat_map(|entry| std::iter::once(&entry.wdl).chain(entry.dtz.iter()))
            .flat_map(LazyTable::take_notices)
            .flatten()
            .collect()
    }

    /// Used for reporting the largest man count with a WDL file present.
    ///
    /// # Returns
    ///
    /// Maximum piece count across registered configurations; zero when the
    /// registry is empty.
    #[must_use]
    pub fn max_cardinality(&self) -> usize {
        self.max_cardinality
    }

    /// Used for reporting the number of WDL files found at scan time.
    ///
    /// # Returns
    ///
    /// Count of registered `.rtbw` files.
    #[must_use]
    pub fn wdl_file_count(&self) -> usize {
        self.wdl_files
    }

    /// Used for reporting the number of DTZ files found at scan time.
    ///
    /// # Returns
    ///
    /// Count of registered `.rtbz` files.
    #[must_use]
    pub fn dtz_file_count(&self) -> usize {
        self.dtz_files
    }

    /// Used for building an empty registry around fresh encode tables: the
    /// starting point of [`Self::new`], and of synthetic tests that register
    /// in-memory tables explicitly.
    ///
    /// # Returns
    ///
    /// A registry with no entries and zero cardinality.
    pub(crate) fn empty() -> Self {
        Self {
            generation: AtomicU64::default(),
            storage: Storage {
                cache: Mutex::new(LruCache::new(DEFAULT_CACHE_MIB * 1024 * 1024)),
                handles: Arc::new(HandlePool::default()),
            },
            encode: EncodeTables::new(),
            entries: Vec::new(),
            by_key: HashMap::new(),
            max_cardinality: 0,
            wdl_files: 0,
            dtz_files: 0,
        }
    }
}

/// Used for parsing and de-duplicating one separator-delimited tablebase path
/// list before filesystem discovery begins.
///
/// The first occurrence of each exact path is retained, preserving lookup
/// precedence. Empty components are ignored as before. Borrowing the path
/// components from the option string avoids copying attacker-controlled path
/// bytes.
///
/// # Arguments
///
/// * `paths` - separator-delimited directory list
///
/// # Returns
///
/// At most [`MAX_SYZYGY_DIRECTORIES`] distinct borrowed paths in input order.
///
/// # Errors
///
/// Returns [`SyzygyError`] when the bounded directory vector cannot be
/// reserved or the distinct-entry ceiling would be exceeded.
pub(crate) fn syzygy_directories(paths: &str) -> Result<Vec<&Path>, SyzygyError> {
    let separator = if cfg!(windows) { ';' } else { ':' };
    let mut directories = Vec::new();
    directories
        .try_reserve_exact(MAX_SYZYGY_DIRECTORIES)
        .map_err(|error| SyzygyError::new(format!("reserve SyzygyPath directories: {error}")))?;
    for part in paths.split(separator).filter(|part| !part.is_empty()) {
        let path = Path::new(part);
        if directories.contains(&path) {
            continue;
        }
        if directories.len() == MAX_SYZYGY_DIRECTORIES {
            return Err(SyzygyError::new(format!(
                "SyzygyPath contains more than {MAX_SYZYGY_DIRECTORIES} unique directories"
            )));
        }
        directories.push(path);
    }
    Ok(directories)
}

/// Used for reporting whether a file begins with a table family's magic.
///
/// A read failure, a path that does not name a regular file (a FIFO there
/// would otherwise block the open), or a short file reads as "not this
/// family", which is the same answer the prober reaches and one step earlier.
///
/// # Arguments
///
/// * `path` - candidate table file
/// * `magic` - the four bytes the family must begin with
///
/// # Returns
///
/// `true` only when the first four bytes match.
fn has_magic(path: &Path, magic: [u8; 4]) -> bool {
    let mut prefix = [0_u8; 4];
    crate::regular_file::open_regular_file(path)
        .and_then(|mut file| std::io::Read::read_exact(&mut file, &mut prefix))
        .is_ok()
        && prefix == magic
}

/// Used for locating one table file inside the configured directories.
///
/// Directories are checked in configuration order and the first match
/// wins, keeping discovery deterministic. A file of the right name without
/// the family's magic is not a match: discovery goes on to the next
/// directory, so it cannot hide a usable table of the same name there.
///
/// # Arguments
///
/// * `directories` - configured search directories in order
/// * `name` - bare file name to look for
/// * `magic` - the four bytes a matching file must begin with
/// * `candidate` - scan-local scratch, cleared before each candidate; storage
///   transfers to the returned path on a hit and stays reusable on a miss
///
/// # Returns
///
/// Full path of the first candidate that is an existing regular file
/// (symlinks followed) beginning with `magic`, or `None`.
///
/// # Errors
///
/// Returns [`SyzygyError`] when a complete candidate path cannot be
/// represented or reserved.
fn find_in(
    directories: &[&Path],
    name: &str,
    magic: [u8; 4],
    candidate: &mut PathBuf,
) -> Result<Option<PathBuf>, SyzygyError> {
    for directory in directories {
        let capacity = directory
            .as_os_str()
            .len()
            .checked_add(name.len())
            .and_then(|length| length.checked_add(2))
            .ok_or_else(|| SyzygyError::new("Syzygy candidate path length overflows"))?;
        candidate.clear();
        candidate
            .try_reserve_exact(capacity)
            .map_err(|error| SyzygyError::new(format!("reserve Syzygy candidate path: {error}")))?;
        candidate.push(directory);
        candidate.push(name);
        if candidate.is_file() && has_magic(candidate.as_path(), magic) {
            return Ok(Some(std::mem::take(candidate)));
        }
    }
    Ok(None)
}

/// Adjacent WDL blocks share the same pages as their index entries.
#[cfg(test)]
#[test]
#[allow(clippy::unwrap_used)] // Assertions and fixture setup.
fn disk_blocks_share_pages_with_index_reads() {
    let directory = super::tests::Directory::new("block-pages");
    let path: Arc<Path> = directory.0.join("blocks").into();
    let contents: Vec<_> = (0_u8..130).flat_map(|byte| [byte; 64]).collect();
    std::fs::write(&path, &contents).unwrap();
    let tables = Tablebases::empty();
    let storage = &tables.storage;
    let file = BoundedFile::open(&path, 1, &storage.handles, 0).unwrap();
    for block in 1_u8..=64 {
        storage
            .with_block(&file, 1, u64::from(block) * 64, 64, |bytes| {
                assert_eq!(bytes, [block; 64]);
                Ok(())
            })
            .unwrap();
    }
    let reads = storage.handles.read_count();
    let mut index = [0; 6];
    storage.read_paged(&file, 1, 4094, &mut index).unwrap();
    assert_eq!(index, [63, 63, 64, 64, 64, 64]);
    assert_eq!(reads, 2, "64 adjacent blocks spanning two pages");
    assert_eq!(storage.handles.read_count(), reads);
    let read = |start: usize, length: usize| {
        storage.with_block(&file, 1, start as u64, length, |bytes| {
            assert_eq!(bytes, &contents[start..start + length]);
            Ok(())
        })
    };
    read(4090, 64).unwrap();
    assert_eq!(storage.handles.read_count(), reads);
    read(8192, 128).unwrap();
    assert_eq!(storage.handles.read_count(), reads + 1);
    assert!(read(8192, 129).is_err());
    assert!(storage
        .with_block(&file, 1, u64::MAX, 2, |_| Ok(()))
        .is_err());
    assert_eq!(storage.handles.read_count(), reads + 1);
    read(32, 8192).unwrap();
    read(32, 8192).unwrap();
    assert_eq!(storage.handles.read_count(), reads + 2);

    tables.set_cache_bytes(0);
    read(64, 64).unwrap();
    read(64, 64).unwrap();
    storage.read_paged(&file, 1, 4094, &mut index).unwrap();
    assert_eq!(storage.handles.read_count(), reads + 5);
    assert_eq!(storage.cache().used_bytes(), 0);
}

/// Exercises disk reads beyond the pool limit while a parsed table and page
/// compete for capacity in the same cache.
#[cfg(test)]
#[test]
#[allow(clippy::unwrap_used)] // Assertions and fixture setup.
fn storage_evicts_tables_and_pages_and_limits_open_files() {
    use super::file::{FILE_POOL_LIMIT, FULL_BUFFER_LIMIT};

    let directory = std::env::temp_dir().join(format!("janus-table-pool-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let names: Vec<_> = (0..=FILE_POOL_LIMIT)
        .map(|id| directory.join(id.to_string()))
        .collect();
    for (id, path) in (0_u8..).zip(&names) {
        let bytes: Vec<_> = (0..8).map(|offset| id + offset).collect();
        std::fs::write(path, bytes).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(FULL_BUFFER_LIMIT + 16)
            .unwrap();
    }

    let mut tables = Tablebases::empty();
    let mut wdl = WDL_MAGIC.to_vec();
    wdl.extend_from_slice(&[1, 0, 0x55, 0x66, 0xee, 0, 0x80, 4, 0x80, 0, 0, 0]);
    tables.register(&[PieceKind::Queen], &[], TableSource::Memory(wdl), None);
    let entry = &tables.entries[0];
    let table = entry.wdl_table(&tables).unwrap();
    let budget = PAGE_BYTES + CACHE_ENTRY_BYTES;
    tables.set_cache_bytes(budget);

    let first: Arc<Path> = names[0].clone().into();
    let first_file = BoundedFile::open(&first, 1, &tables.storage.handles, 0).unwrap();
    let mut bytes = [u8::MAX; 6];
    tables
        .storage
        .read_paged(&first_file, 1, PAGE_BYTES as u64 - 2, &mut bytes)
        .unwrap();
    assert_eq!(bytes, [0; 6]);
    assert!(tables.storage.table(0).is_none());
    assert_eq!(table.pairs_for(0, 0).min_sym_len, 4);
    let reloaded = entry.wdl_table(&tables).unwrap();
    assert!(!Arc::ptr_eq(&table, &reloaded));
    assert_eq!(
        tables.storage.cache().used_bytes(),
        reloaded.cache_bytes() + CACHE_ENTRY_BYTES
    );

    std::thread::scope(|scope| {
        for (id, path) in (1_u32..).zip(&names) {
            let pool = &tables.storage.handles;
            let shared = &first_file;
            scope.spawn(move || {
                let path: Arc<Path> = path.clone().into();
                let file = BoundedFile::open(&path, id, pool, 0).unwrap();
                for offset in [3_u8, 0, 4, 1] {
                    let mut bytes = [0; 4];
                    file.read_exact_at(u64::from(offset), &mut bytes).unwrap();
                    let start = u8::try_from(id - 1).unwrap() + offset;
                    assert_eq!(bytes, [start, start + 1, start + 2, start + 3]);
                    shared.read_exact_at(u64::from(offset), &mut bytes).unwrap();
                    assert_eq!(bytes, [offset, offset + 1, offset + 2, offset + 3]);
                    assert!(pool.open_count() <= FILE_POOL_LIMIT);
                }
            });
        }
    });
    drop(first_file);
    drop(tables);
    std::fs::remove_dir_all(directory).unwrap();
}
