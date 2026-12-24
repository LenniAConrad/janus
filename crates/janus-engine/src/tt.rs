//! Compact local and race-safe shared direct-mapped transposition tables.
//!
//! The payload uses 13 depth bits and a was-PV bit. Compare decoded fields
//! with the ChessRTK Java table, which uses a 14-bit depth field.
//! [`TranspositionTable`] is the exact single-thread reference path.
//! [`SharedTranspositionTable`] uses a bounded per-bucket sequence lock built
//! only from standard-library atomics, allowing Lazy-SMP workers to exchange
//! bounds without accepting a torn key, payload, or generation.
//!
//! Both tables compare the caller's full 64-bit key, not the originating board.
//! This rejects bucket-index collisions but cannot distinguish two positions
//! with the same full hash. Neither table includes evaluator/model identity,
//! search options, or path history in an entry: callers own that cache domain
//! and must clear incompatible scores. Generation controls replacement and
//! occupancy telemetry; a probe may return an older generation.

// The probe path must not panic; only the documented `new` constructors may.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use crate::threading::spawn_scoped_or_run;
use janus_core::{Move, NO_MOVE};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};

/// Used for locating the two-bit [`Bound`] field in a packed payload word.
///
/// The bound bits sit immediately above the 16-bit raw move field.
const FLAG_SHIFT: u32 = 16;
/// Used for locating the remaining-depth field in a packed payload word.
///
/// The depth bits sit immediately above the two-bit [`Bound`] field.
const DEPTH_SHIFT: u32 = 18;
/// Used for locating the signed 32-bit score field in a packed payload word.
///
/// The score occupies the upper half of the 64-bit payload.
const SCORE_SHIFT: u32 = 32;
/// Used for sizing the remaining-depth field of a packed payload.
///
/// Depth values are stored modulo `2^13`; no search depth approaches that.
const DEPTH_BITS: u32 = 13;
/// Depth occupies the low 13 bits after shifting out the move and bound.
const DEPTH_MASK: u64 = (1 << DEPTH_BITS) - 1;
/// Used for locating the was-PV flag, the bit above the depth field.
///
/// Set when the stored position was searched as a principal-variation node,
/// or carried such an entry forward; see [`TtPayload::with_pv`].
const PV_SHIFT: u32 = DEPTH_SHIFT + DEPTH_BITS;
/// Used for bounding the prefix length inspected by UCI `hashfull` telemetry.
///
/// Sampling at most 1,000 buckets keeps the occupancy estimate's cost
/// independent of the configured hash size.
const HASHFULL_SAMPLE_BUCKETS: usize = 1_000;
/// Shared entries keep a nonzero reset epoch above the 16 generation bits.
/// Epoch zero denotes untouched or physically cleared storage.
const EPOCH_STEP: u32 = 1 << u16::BITS;
/// Extract just the reset epoch, independent of the search generation.
const EPOCH_MASK: u32 = !(EPOCH_STEP - 1);
/// Used for limiting non-blocking writer-lock attempts on the search hot
/// path.
///
/// After this many failed acquisition attempts a store is dropped instead of
/// blocking the searching thread.
const SHARED_STORE_ATTEMPTS: usize = 4;

/// Used for mixing both halves of `key` and masking it into a table
/// allocation, for the local and the shared table alike.
///
/// The mixed key is masked with the full bucket mask rather than being
/// truncated to 32 bits first. Truncation was equivalent for tables up to
/// 2^32 buckets but silently capped every larger allocation onto the first
/// four gibi-entries, which a competition-sized hash exceeds.
///
/// # Arguments
///
/// * `key` - full 64-bit position hash key
/// * `mask` - bucket count minus one; the bucket count is a power of two
///
/// # Returns
///
/// Bucket index in `0..=mask`.
#[inline]
#[allow(clippy::cast_possible_truncation)] // The mask bounds the result.
fn bucket_index(key: u64, mask: usize) -> usize {
    let mixed = key ^ (key >> 32);
    // Truncating to `usize` before masking is exact: the mask is a `usize`.
    (mixed as usize) & mask
}

/// Extract a packed move or generation, discarding the fields above it.
#[allow(clippy::cast_possible_truncation)] // Only the low 16 bits belong to this field.
const fn low_u16(word: u64) -> u16 {
    word as u16
}

/// Both tables sample at most 1,000 buckets from a nonempty allocation.
#[allow(clippy::cast_possible_truncation)] // The fraction scaled by 1,000 fits in u16.
fn occupancy_per_mille(current: usize, sample_size: usize) -> u16 {
    debug_assert!((1..=HASHFULL_SAMPLE_BUCKETS).contains(&sample_size) && current <= sample_size);
    (current * 1_000 / sample_size) as u16
}

/// Alpha-beta bound represented by a table entry.
///
/// The variant is packed into two bits of a [`TtPayload`]; the fourth bit
/// pattern (`3`) is reserved and rejected during decoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Bound {
    /// Used for indicating an exact score inside the original search window.
    Exact = 0,
    /// Used for indicating a lower bound produced by a beta cutoff.
    Lower = 1,
    /// Used for indicating an upper bound produced by a fail-low.
    Upper = 2,
}

impl Bound {
    /// Read the two bound bits from a payload, rejecting the reserved value 3.
    const fn from_payload(raw: u64) -> Option<Self> {
        match (raw >> FLAG_SHIFT) & 3 {
            0 => Some(Self::Exact),
            1 => Some(Self::Lower),
            2 => Some(Self::Upper),
            _ => None,
        }
    }
}

/// Packed transposition payload.
///
/// The low 16 bits hold a raw move, followed by a two-bit [`Bound`], a 13-bit
/// remaining depth, a one-bit was-PV flag, and a signed 32-bit score. Position
/// keys and replacement generations live in the surrounding
/// [`TranspositionTable`] entry. The was-PV flag never affects replacement.
/// Packing preserves every `i32` bit pattern and does not validate score
/// bounds or rebase mate/tablebase distances. Search callers perform those
/// conversions through [`crate::score_to_tt`] and [`crate::score_from_tt`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub struct TtPayload(u64);

impl TtPayload {
    /// Used for packing move, bound, depth, and signed score into one 64-bit
    /// word.
    ///
    /// Depth is stored modulo 2^13. `best_move` may be [`NO_MOVE`] or the raw
    /// representation of a valid [`Move`]. The was-PV flag starts clear; set it
    /// with [`Self::with_pv`].
    ///
    /// # Arguments
    ///
    /// * `depth` - remaining search depth in plies, stored modulo `2^13`
    /// * `score` - signed position-relative search score
    /// * `bound` - bound classification of `score`
    /// * `best_move` - raw move bits, or [`NO_MOVE`] when no move is known
    ///
    /// # Returns
    ///
    /// Packed 64-bit payload word.
    #[must_use]
    pub fn new(depth: u16, score: i32, bound: Bound, best_move: u16) -> Self {
        let score_bits = u32::from_ne_bytes(score.to_ne_bytes());
        Self(
            u64::from(best_move)
                | (u64::from(bound as u8) << FLAG_SHIFT)
                | ((u64::from(depth) & DEPTH_MASK) << DEPTH_SHIFT)
                | (u64::from(score_bits) << SCORE_SHIFT),
        )
    }

    /// Used for reconstructing a payload from its wire representation.
    ///
    /// Invalid move bits remain representable and are filtered later by
    /// [`Self::best_move`].
    ///
    /// # Arguments
    ///
    /// * `raw` - packed 64-bit payload word
    ///
    /// # Returns
    ///
    /// The wrapped payload; `None` only when the bound field contains its
    /// reserved bit pattern.
    #[must_use]
    pub fn from_raw(raw: u64) -> Option<Self> {
        Bound::from_payload(raw)?;
        Some(Self(raw))
    }

    /// Used for retrieving the packed 64-bit representation.
    ///
    /// # Returns
    ///
    /// Raw payload bits exactly as stored in a table entry.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Used for retrieving the packed remaining search depth in plies.
    ///
    /// # Returns
    ///
    /// The 13-bit depth field as an unsigned ply count.
    #[must_use]
    pub fn depth(self) -> u16 {
        low_u16((self.0 >> DEPTH_SHIFT) & DEPTH_MASK)
    }

    /// Used for retrieving the packed signed search score.
    ///
    /// The upper 32 payload bits are reinterpreted bitwise as a signed
    /// integer.
    ///
    /// # Returns
    ///
    /// Signed 32-bit score in its stored position-relative frame.
    #[must_use]
    pub fn score(self) -> i32 {
        #[allow(clippy::cast_possible_truncation)] // The upper half is exactly 32 bits.
        let bits = (self.0 >> SCORE_SHIFT) as u32;
        i32::from_ne_bytes(bits.to_ne_bytes())
    }

    /// Used for marking whether the stored position was ever searched as a
    /// principal-variation node.
    ///
    /// Stockfish 19 (`ttPv`) and Reckless (`tt_pv`) both keep this bit: a
    /// node that was once on the principal variation is searched less
    /// selectively when it comes back as a cut node.
    ///
    /// # Arguments
    ///
    /// * `pv` - whether the position has been a principal-variation node
    ///
    /// # Returns
    ///
    /// The payload with the flag set to `pv` and every other field unchanged.
    #[must_use]
    pub const fn with_pv(self, pv: bool) -> Self {
        let cleared = self.0 & !(1_u64 << PV_SHIFT);
        Self(cleared | ((pv as u64) << PV_SHIFT))
    }

    /// Used for reading the was-PV flag.
    ///
    /// # Returns
    ///
    /// Whether the entry records a principal-variation visit.
    #[must_use]
    pub const fn was_pv(self) -> bool {
        (self.0 >> PV_SHIFT) & 1 == 1
    }

    /// Used for retrieving the stored bound classification.
    ///
    /// # Returns
    ///
    /// The decoded [`Bound`]. [`Self::from_raw`] rejects the reserved pattern.
    #[must_use]
    pub fn bound(self) -> Bound {
        Bound::from_payload(self.0).unwrap_or_else(|| {
            debug_assert!(false, "reserved bound in validated payload");
            Bound::Upper
        })
    }

    /// Used for retrieving the stored move bit pattern, including
    /// [`NO_MOVE`].
    ///
    /// # Returns
    ///
    /// The low 16 payload bits without validity filtering.
    #[must_use]
    pub fn best_move_raw(self) -> u16 {
        low_u16(self.0)
    }

    /// Used for retrieving a valid stored move, if present.
    ///
    /// [`NO_MOVE`] and malformed raw encodings both produce `None`.
    /// Decoding establishes only a valid move representation; the caller must
    /// still establish legality in the position being searched.
    ///
    /// # Returns
    ///
    /// The decoded move-ordering hint, or `None` when absent or malformed.
    #[must_use]
    pub fn best_move(self) -> Option<Move> {
        let raw = self.best_move_raw();
        if raw == NO_MOVE {
            None
        } else {
            Move::from_raw(raw).ok()
        }
    }
}

/// Used for the bucket count above which clearing is worth spreading across
/// threads.
///
/// A competition-sized table is tens of gibibytes, and a single-threaded fill
/// of that much memory takes long enough for a host to time out the
/// `ucinewgame` that triggered it.
const PARALLEL_CLEAR_THRESHOLD: usize = 1 << 22;

/// Bounds maintenance parallelism by the caller's budget and CPU availability.
fn maintenance_workers(configured: usize, available: usize) -> usize {
    configured.min(available).max(1)
}

/// Small tables and single-worker callers can skip querying the host entirely.
fn workers_for_table(entries: usize, configured: usize) -> usize {
    if entries < PARALLEL_CLEAR_THRESHOLD || configured <= 1 {
        return 1;
    }
    let available = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    maintenance_workers(configured, available)
}

/// Resets a bucket slice within the caller's worker budget.
///
/// Below [`PARALLEL_CLEAR_THRESHOLD`] the slice is filled directly, so small
/// tables and tests keep their existing single-threaded behaviour exactly.
///
/// # Arguments
///
/// * `entries` - bucket slice to reset
/// * `reset` - clears one disjoint span of buckets
/// * `configured` - maximum number of workers performing the fill
fn clear_in_parallel<T: Send>(
    entries: &mut [T],
    configured: usize,
    reset: impl Fn(&mut [T]) + Sync,
) {
    let workers = workers_for_table(entries.len(), configured);
    if workers == 1 {
        reset(entries);
        return;
    }
    let chunk = entries.len().div_ceil(workers);
    let reset = &reset;
    std::thread::scope(|scope| {
        for slice in entries.chunks_mut(chunk) {
            spawn_scoped_or_run(scope, "janus-tt-clear", move || reset(slice));
        }
    });
}

/// Used for spacing the writes of [`prefault_in_parallel`]: the smallest
/// memory page of the supported targets, so one write per stride reaches
/// every page.
const PREFAULT_STRIDE_BYTES: usize = 4096;

/// Used for making a freshly allocated table resident before its first
/// search, within the caller's worker budget.
///
/// A large allocation arrives as untouched address space, and the operating
/// system supplies each page, zeroed, on the first write to it. Left to the
/// search, those page faults would fall on the game clock: one per store into
/// a new page, millions for a large `Hash`. Writing one slot per page takes the
/// same faults before `readyok`, spread across threads, without writing the
/// rest of the table (`JAN-PERF-003`). Below [`PARALLEL_CLEAR_THRESHOLD`] the
/// current thread does it.
///
/// The written value must equal what the slot already holds, so the table's
/// contents do not change; it passes through [`std::hint::black_box`] so the
/// compiler cannot drop a store of zero into memory it knows is zeroed.
///
/// # Arguments
///
/// * `slots` - freshly allocated buckets
/// * `configured` - maximum number of workers touching pages
/// * `fill` - produces the value every bucket already holds
fn prefault_in_parallel<T: Send>(slots: &mut [T], configured: usize, fill: impl Fn() -> T + Sync) {
    let stride = (PREFAULT_STRIDE_BYTES / std::mem::size_of::<T>().max(1)).max(1);
    let touch = |part: &mut [T]| {
        for slot in part.iter_mut().step_by(stride) {
            *slot = std::hint::black_box(fill());
        }
    };
    let workers = workers_for_table(slots.len(), configured);
    if workers == 1 {
        touch(slots);
        return;
    }
    let chunk = slots.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for part in slots.chunks_mut(chunk) {
            let touch = &touch;
            spawn_scoped_or_run(scope, "janus-tt-prefault", move || touch(part));
        }
    });
}

/// One direct-mapped bucket protected by an XOR key/data consistency check.
///
/// The decoded form of a [`Slot`]. An empty bucket is unoccupied; the
/// explicit flag keeps the all-zero key and payload representable as real
/// data.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// Used for validating probes: full key XOR packed data, so recombining
    /// with the payload must reproduce the probing key.
    key_xor_data: u64,
    /// Used for holding the packed [`TtPayload`] bits.
    data: u64,
    /// Used for replacement decisions and occupancy telemetry: the
    /// search generation that stored the entry.
    generation: u16,
    /// Used for explicit occupancy so key and payload zero remain
    /// representable.
    occupied: bool,
}

/// The three-word form of a local bucket is `[key_xor_data, data, metadata]`. The
/// metadata word holds the generation in its low 16 bits and
/// [`LOCAL_OCCUPIED`] above them.
///
/// Plain integers rather than an [`Entry`] because `vec![[0; 3]; n]` is the
/// standard library's one safe request for zeroed memory, which a large
/// allocation receives from the operating system without anything writing
/// it; a vector of structs is written element by element. An empty bucket is
/// all zero, so a zeroed allocation is already a cleared table.
type Slot = [u64; 3];

/// Used for the stored value of an empty local bucket.
const EMPTY_SLOT: Slot = [0; 3];

/// Used for marking occupancy in a local slot's metadata word.
///
/// The flag sits above the low 16 generation bits, so an all-zero slot reads
/// as unoccupied.
const LOCAL_OCCUPIED: u64 = 1 << 16;

impl Entry {
    /// Used for reading one stored bucket.
    ///
    /// # Arguments
    ///
    /// * `slot` - stored bucket words
    ///
    /// # Returns
    ///
    /// The bucket's key check, payload, generation and occupancy.
    #[inline]
    fn from_slot(slot: Slot) -> Self {
        Self {
            key_xor_data: slot[0],
            data: slot[1],
            generation: low_u16(slot[2]),
            occupied: slot[2] & LOCAL_OCCUPIED != 0,
        }
    }

    /// Used for writing the bucket back in its stored form.
    ///
    /// # Returns
    ///
    /// The slot [`Self::from_slot`] decodes to `self`.
    #[inline]
    fn to_slot(self) -> Slot {
        let occupied = if self.occupied { LOCAL_OCCUPIED } else { 0 };
        [
            self.key_xor_data,
            self.data,
            u64::from(self.generation) | occupied,
        ]
    }
}

/// Validated table hit.
///
/// Produced only after the XOR consistency check matched the probing key and
/// the payload's bound field decoded successfully. This is storage validation,
/// not a proof of move legality, score range, evaluator identity, or a
/// sufficiently deep bound for the caller's current search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TtHit {
    /// Used for carrying the packed move, bound, depth, and score.
    pub payload: TtPayload,
    /// Used for reporting the search generation that stored the entry; it
    /// need not equal the probing search's generation.
    pub generation: u16,
}

/// Validated hit in a shared table's line section: a position's entry and
/// the moves its principal variation went on with.
///
/// The continuation was read between the same two sequence samples as the
/// entry, so it always comes from the store that wrote `hit`. Like the
/// entry's move it is storage, not proof: each move's legality is the
/// caller's to establish, one position after another.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LineHit {
    /// Used for carrying the position's validated entry, whose move is the
    /// line's first.
    pub hit: TtHit,
    /// Used for carrying at most eight moves the storing node's principal
    /// variation played after the entry's own, in playing order.
    pub continuation: Vec<Move>,
}

/// Used for bounding the moves a line entry keeps after its own: four raw
/// moves fill one word.
const LINE_CONTINUATION_MOVES: usize = 8;

/// Used for sizing a line entry's continuation in words of four raw moves.
const LINE_CONTINUATION_WORDS: usize = LINE_CONTINUATION_MOVES / 4;

/// Used for packing the moves a line entry keeps after its own into words.
///
/// # Arguments
///
/// * `continuation` - moves after the entry's own, in playing order; those
///   past [`LINE_CONTINUATION_MOVES`] are dropped
///
/// # Returns
///
/// The words, each holding four raw moves from its low half up, with
/// [`NO_MOVE`] in every slot after the last move.
fn pack_continuation(continuation: &[Move]) -> [u64; LINE_CONTINUATION_WORDS] {
    let empty = u64::from(NO_MOVE) * 0x0001_0001_0001_0001;
    let mut words = [empty; LINE_CONTINUATION_WORDS];
    for (index, mv) in continuation
        .iter()
        .take(LINE_CONTINUATION_MOVES)
        .enumerate()
    {
        let shift = (index % 4) * 16;
        words[index / 4] = (words[index / 4] & !(0xffff << shift)) | (u64::from(mv.raw()) << shift);
    }
    words
}

/// Used for decoding the words [`pack_continuation`] wrote back into moves.
///
/// # Arguments
///
/// * `words` - one line entry's continuation words
///
/// # Returns
///
/// The moves up to the first [`NO_MOVE`] or undecodable slot.
fn unpack_continuation(words: [u64; LINE_CONTINUATION_WORDS]) -> Vec<Move> {
    words
        .iter()
        .flat_map(|&word| (0..4).map(move |slot| low_u16(word >> (slot * 16))))
        .map_while(|raw| {
            if raw == NO_MOVE {
                None
            } else {
                Move::from_raw(raw).ok()
            }
        })
        .collect()
}

/// The smallest compact table can fit the generation and one occupancy bit.
const COMPACT_MIN_ENTRIES: usize = 1 << 17;
const _: () = assert!((LOCAL_OCCUPIED | u16::MAX as u64) == (COMPACT_MIN_ENTRIES - 1) as u64);

/// Compact slots use the low bits of the first word for metadata.
type CompactSlot = [u64; 2];

/// Bits of the compact tag that can be recovered from the bucket index.
///
/// The index fixes the low bits of `key ^ (key >> 32)`. Retaining at least
/// the high 32 key bits therefore lets us recover all omitted key bits.
/// The first 16 available bits hold the generation. The rest store a nonzero
/// reset epoch, with zero reserved for a physically empty slot.
#[derive(Debug)]
struct CompactLayout {
    /// Low bits replaced by the generation and reset epoch.
    metadata_mask: u64,
    /// Current reset epoch, shifted above the generation.
    epoch: u64,
}

impl CompactLayout {
    /// Even a table with more than 2^32 buckets retains the full high word.
    fn new(count: usize) -> Self {
        debug_assert!(count.is_power_of_two() && count >= COMPACT_MIN_ENTRIES);
        Self {
            metadata_mask: (count - 1) as u64 & u64::from(u32::MAX),
            epoch: LOCAL_OCCUPIED,
        }
    }

    /// Advance the epoch and report whether it wrapped. The caller must
    /// sweep on wrap, which happens every time at the smallest size.
    fn advance_and_check_wrap(&mut self) -> bool {
        let next = self.epoch + LOCAL_OCCUPIED;
        if next > self.metadata_mask {
            self.epoch = LOCAL_OCCUPIED;
            true
        } else {
            self.epoch = next;
            false
        }
    }

    /// Combine the independent key bits and the current epoch for a probe
    /// or store. The generation is ignored by probes.
    #[inline]
    fn tag(&self, key_xor_data: u64) -> u64 {
        (key_xor_data & !self.metadata_mask) | self.epoch
    }
}

/// Local storage uses two words per slot when the bucket index encodes
/// enough key bits. Small tables keep a separate metadata word.
#[derive(Debug)]
enum LocalSlots {
    /// Between 17 and 32 bits of the first word hold metadata.
    Compact(Box<[CompactSlot]>, CompactLayout),
    /// The original three-word representation for small tables.
    Full(Box<[Slot]>),
}

/// Allocate zeroed slots and fault them in with the requested worker limit.
fn allocate_slots<const WORDS: usize>(
    count: usize,
    configured: usize,
) -> Option<Box<[[u64; WORDS]]>> {
    let mut reservation: Vec<[u64; WORDS]> = Vec::new();
    reservation.try_reserve_exact(count).ok()?;
    drop(reservation);
    let mut slots = vec![[0; WORDS]; count].into_boxed_slice();
    prefault_in_parallel(&mut slots, configured, || [0; WORDS]);
    Some(slots)
}

impl LocalSlots {
    /// Decode one entry, recovering the full key check from the index.
    ///
    /// The low bits of `key ^ (key >> 32)` equal the index's low bits.
    /// The stored high bits of `key ^ data` thus suffice to recover the
    /// omitted low bits for every occupant of this particular bucket.
    #[inline]
    fn read(&self, index: usize) -> Entry {
        match self {
            Self::Compact(slots, layout) => {
                let [tag, data] = slots[index];
                let low = (index as u64) ^ ((tag ^ data) >> 32) ^ data;
                let mask = layout.metadata_mask;
                Entry {
                    key_xor_data: (tag & !mask) | (low & mask),
                    data,
                    generation: low_u16(tag),
                    occupied: tag & mask & !u64::from(u16::MAX) == layout.epoch,
                }
            }
            Self::Full(slots) => Entry::from_slot(slots[index]),
        }
    }

    /// Keep all payload bits and all key bits independent of the index.
    #[inline]
    fn write(&mut self, index: usize, entry: Entry) {
        match self {
            Self::Compact(slots, layout) => {
                let tag = if entry.occupied {
                    layout.tag(entry.key_xor_data)
                } else {
                    entry.key_xor_data & !layout.metadata_mask
                };
                slots[index] = [tag | u64::from(entry.generation), entry.data];
            }
            Self::Full(slots) => slots[index] = entry.to_slot(),
        }
    }
}

/// Single-threaded direct-mapped transposition table.
///
/// Exactly one entry maps to each bucket. A full-key XOR check rejects a
/// different key that maps to the same bucket. Within one generation, a
/// shallower entry cannot replace a deeper entry; a different generation may
/// replace it. Equal-depth stores replace regardless of key or bound type.
/// Mutation requires exclusive access through `&mut self`.
#[derive(Debug)]
pub struct TranspositionTable {
    /// Used for storing the power-of-two direct-mapped bucket allocation.
    entries: LocalSlots,
    /// The bucket count minus one, used for mixed-key indexing.
    mask: usize,
    /// Used for skipping a clear that would change nothing: `true` from the
    /// allocation or the last clear until the next store, while every bucket
    /// is known to be empty.
    known_empty: bool,
}

impl TranspositionTable {
    /// Conservative bytes per local bucket for sizing the hash allocation.
    /// Using the same upper bound keeps bucket counts stable for a given
    /// hash setting. Compact tables spend only 16 of those 24 bytes.
    pub const ENTRY_BYTES: usize = std::mem::size_of::<Slot>();

    /// Bytes occupied by the slots of a local table with this bucket count.
    ///
    /// This excludes the table header and allocator overhead. The UCI
    /// admission budget uses [`Self::ENTRY_BYTES`] for every bucket to keep
    /// the same capacity and collisions at a fixed hash setting.
    #[must_use]
    pub const fn storage_bytes(entry_count: usize) -> usize {
        let width = if entry_count >= COMPACT_MIN_ENTRIES {
            std::mem::size_of::<CompactSlot>()
        } else {
            Self::ENTRY_BYTES
        };
        entry_count.saturating_mul(width)
    }

    /// Used for creating a table with a fixed direct-mapped allocation.
    ///
    /// # Arguments
    ///
    /// * `entry_count` - number of buckets; must be a nonzero power of two
    ///
    /// # Returns
    ///
    /// An empty table with `entry_count` buckets.
    ///
    /// # Panics
    ///
    /// Panics when `entry_count` is zero or not a power of two.
    #[must_use]
    #[allow(clippy::expect_used)] // Invariant: callers pass a power-of-two size (see `try_new`).
    pub fn new(entry_count: usize) -> Self {
        Self::try_new(entry_count).expect("transposition allocation succeeds")
    }

    /// Used for allocating a table without aborting when memory runs out.
    ///
    /// A competition host may request a hash far larger than the machine can
    /// provide. The infallible allocator would abort the process, which
    /// forfeits the game, so callers that accept an operator-supplied size use
    /// this and shrink their request instead.
    ///
    /// The zeroed allocation `vec!` makes cannot fail softly, so a fallible
    /// reservation of the same size decides first and is released at once.
    /// Only memory taken by another process between the two can still abort.
    /// The table is then made resident by `prefault_in_parallel`, which
    /// costs a fraction of writing every bucket on one thread.
    ///
    /// # Arguments
    ///
    /// * `entry_count` - number of buckets; must be a nonzero power of two
    ///
    /// # Returns
    ///
    /// `Some(table)` when the allocation succeeded, `None` when it failed.
    ///
    /// # Panics
    ///
    /// Panics when `entry_count` is zero or not a power of two.
    #[must_use]
    pub fn try_new(entry_count: usize) -> Option<Self> {
        Self::try_new_with_workers(entry_count, usize::MAX)
    }

    /// Allocates as in [`Self::try_new`], limiting prefault to the given worker
    /// count and available CPUs. A budget of zero or one runs on the caller.
    ///
    /// # Panics
    ///
    /// Panics when `entry_count` is zero or not a power of two.
    #[must_use]
    pub fn try_new_with_workers(entry_count: usize, configured: usize) -> Option<Self> {
        assert!(
            entry_count.is_power_of_two(),
            "TT size must be a power of two"
        );
        let entries = if entry_count >= COMPACT_MIN_ENTRIES {
            LocalSlots::Compact(
                allocate_slots(entry_count, configured)?,
                CompactLayout::new(entry_count),
            )
        } else {
            LocalSlots::Full(allocate_slots(entry_count, configured)?)
        };
        Some(Self {
            entries,
            mask: entry_count - 1,
            known_empty: true,
        })
    }

    /// Used for retrieving the number of direct-mapped buckets.
    ///
    /// # Returns
    ///
    /// Total bucket count of the allocation.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.mask + 1
    }

    /// Used for checking whether the table has no buckets.
    ///
    /// # Returns
    ///
    /// `true` when the allocation contains zero buckets.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Used for discarding all entries while retaining allocated storage.
    ///
    /// Every bucket is reset to empty. A table nothing has been stored in
    /// since its allocation or last clear is left as it is: a GUI sends
    /// `ucinewgame` right after the `Hash` that built the table, and sweeping
    /// a large one again would delay `readyok` for no change.
    pub fn clear(&mut self) {
        self.clear_with_workers(usize::MAX);
    }

    /// Clears the table as in [`Self::clear`]. Compact tables advance their
    /// reset epoch when possible. Any sweep uses at most the configured
    /// workers and available CPUs. Zero or one runs on the caller.
    pub fn clear_with_workers(&mut self, configured: usize) {
        if !self.known_empty {
            match &mut self.entries {
                LocalSlots::Compact(slots, layout) => {
                    if layout.advance_and_check_wrap() {
                        clear_in_parallel(slots, configured, |s| s.fill([0; 2]));
                    }
                }
                LocalSlots::Full(slots) => {
                    clear_in_parallel(slots, configured, |s| s.fill(EMPTY_SLOT));
                }
            }
            self.known_empty = true;
        }
    }

    /// Used for estimating current-generation occupancy in per mille for UCI
    /// telemetry.
    ///
    /// At most the first 1,000 buckets are sampled, keeping the cost bounded
    /// independently of the configured hash size. Tables smaller than the
    /// sample are scaled to the same `0..=1000` range.
    ///
    /// # Arguments
    ///
    /// * `generation` - search generation counted as current
    ///
    /// # Returns
    ///
    /// Estimated occupancy in the range `0..=1000`.
    #[must_use]
    pub fn hashfull_per_mille(&self, generation: u16) -> u16 {
        let sample_size = self.len().min(HASHFULL_SAMPLE_BUCKETS);
        let current = (0..sample_size)
            .map(|index| self.entries.read(index))
            .filter(|entry| entry.occupied && entry.generation == generation)
            .count();
        occupancy_per_mille(current, sample_size)
    }

    /// Used for looking up `key`, treating any inconsistent XOR pair as a
    /// miss.
    ///
    /// The returned score remains in its stored position-relative frame; the
    /// alpha-beta caller is responsible for mate/tablebase distance conversion
    /// and for checking the stored depth and bound against its search window.
    /// Generation is returned as metadata and never filters a probe.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    ///
    /// # Returns
    ///
    /// A validated hit, or `None` for an empty, mismatched, or undecodable
    /// bucket.
    #[must_use]
    #[inline]
    pub fn probe(&self, key: u64) -> Option<TtHit> {
        let index = self.index(key);
        let (data, generation) = match &self.entries {
            LocalSlots::Compact(slots, layout) => {
                let [tag, data] = slots[index];
                // The index already matches the omitted bits of key ^ (key >> 32).
                // Matching the remaining key bits also fixes key >> 32, so the
                // low bits need no reconstruction. Check occupancy in the same
                // comparison, ignoring only the generation.
                let expected = layout.tag(key ^ data);
                if tag & !u64::from(u16::MAX) != expected {
                    return None;
                }
                (data, low_u16(tag))
            }
            LocalSlots::Full(slots) => {
                let entry = Entry::from_slot(slots[index]);
                if !entry.occupied || entry.key_xor_data ^ entry.data != key {
                    return None;
                }
                (entry.data, entry.generation)
            }
        };
        Some(TtHit {
            payload: TtPayload::from_raw(data)?,
            generation,
        })
    }

    /// Used for retrieving only the table's validated move-ordering hint.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    ///
    /// # Returns
    ///
    /// The stored move of a validated hit, or `None`.
    #[must_use]
    pub fn best_move(&self, key: u64) -> Option<Move> {
        self.probe(key).and_then(|hit| hit.payload.best_move())
    }

    /// Used for storing an entry using depth-preserving same-generation
    /// replacement.
    ///
    /// A different generation always replaces the colliding bucket. Within the
    /// same generation, an existing strictly deeper payload is retained.
    /// This applies to same-key and different-key collisions equally; exact
    /// bounds receive no additional replacement priority.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    /// * `payload` - packed move, bound, depth, and score
    /// * `generation` - replacement generation of the storing search
    pub fn store(&mut self, key: u64, payload: TtPayload, generation: u16) {
        let index = self.index(key);
        let current = self.entries.read(index);
        if current.occupied
            && current.generation == generation
            && TtPayload::from_raw(current.data).is_some_and(|old| old.depth() > payload.depth())
        {
            return;
        }
        let data = payload.raw();
        self.entries.write(
            index,
            Entry {
                key_xor_data: key ^ data,
                data,
                generation,
                occupied: true,
            },
        );
        self.known_empty = false;
    }

    /// Used for mapping `key` to its bucket; see [`bucket_index`].
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    ///
    /// # Returns
    ///
    /// Bucket index in `0..self.len()`.
    #[inline]
    fn index(&self, key: u64) -> usize {
        bucket_index(key, self.mask)
    }
}

impl Default for TranspositionTable {
    /// Used for creating the standard table with 2^20 direct-mapped buckets.
    ///
    /// # Returns
    ///
    /// A cleared table containing `1 << 20` entries.
    fn default() -> Self {
        Self::new(1 << 20)
    }
}

/// One atomically published direct-mapped bucket.
///
/// Even sequence values denote a stable snapshot and odd values denote an
/// in-progress writer. Writers serialize through a compare-and-exchange on
/// `sequence`; readers accept data only when equal even sequence samples
/// surround all payload loads and the metadata carries the current reset epoch.
/// The next publication replaces every payload word.
#[derive(Debug, Default)]
struct SharedEntry {
    /// Used for the per-bucket sequence and writer-lock word.
    sequence: AtomicU64,
    /// Used for validating probes: full position key XOR packed payload.
    key_xor_data: AtomicU64,
    /// Used for holding the packed [`TtPayload`] bits.
    data: AtomicU64,
    /// Reset epoch in the upper half, search generation in the lower half.
    metadata: AtomicU32,
}

impl SharedEntry {
    /// Used for acquiring the writer lock without unbounded search-path
    /// waiting.
    ///
    /// At most [`SHARED_STORE_ATTEMPTS`] acquisition attempts are made; an
    /// odd (locked) sequence or a lost compare-and-exchange race spins and
    /// retries.
    ///
    /// # Returns
    ///
    /// The even sequence value observed before locking, or `None` when the
    /// bucket stayed contended.
    fn try_lock(&self) -> Option<u64> {
        for _ in 0..SHARED_STORE_ATTEMPTS {
            let sequence = self.sequence.load(Ordering::Acquire);
            if sequence & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            if self
                .sequence
                .compare_exchange_weak(
                    sequence,
                    sequence.wrapping_add(1),
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return Some(sequence);
            }
            std::hint::spin_loop();
        }
        None
    }

    /// Used for acquiring the writer lock for an administrative operation
    /// such as clear.
    ///
    /// Retries [`Self::try_lock`] indefinitely, yielding the thread between
    /// bounded rounds of failed attempts.
    ///
    /// # Returns
    ///
    /// The even sequence value observed before locking.
    fn lock(&self) -> u64 {
        loop {
            if let Some(sequence) = self.try_lock() {
                return sequence;
            }
            std::thread::yield_now();
        }
    }

    /// Used for publishing all writes performed while holding `sequence`'s
    /// odd successor.
    ///
    /// Release-stores the next even value, `sequence + 2`, so readers that
    /// observe it also observe the protected payload writes.
    ///
    /// # Arguments
    ///
    /// * `sequence` - even value returned by the matching lock acquisition
    fn unlock(&self, sequence: u64) {
        self.sequence
            .store(sequence.wrapping_add(2), Ordering::Release);
    }
}

/// One bucket of a shared table's line section: an entry published and
/// validated exactly like a main bucket, plus the moves the storing node's
/// principal variation went on with.
///
/// The continuation words are written only while `entry`'s sequence is odd,
/// and every publication writes all of them, so no word survives from an
/// earlier store into a later one. A probe loads them between the same two
/// sequence samples as the entry, which ties an accepted continuation to the
/// store that wrote the accepted key and payload. A clear empties `entry`
/// alone: an unoccupied entry is never accepted, so its stale words are never
/// returned.
#[derive(Debug, Default)]
struct SharedLineEntry {
    /// Used for the bucket's sequence lock, key check, payload and generation.
    entry: SharedEntry,
    /// Used for the continuation, as [`pack_continuation`] lays it out.
    continuation: [AtomicU64; LINE_CONTINUATION_WORDS],
}

/// Atomic direct-mapped table shared by Lazy-SMP search workers.
///
/// The table contains one entry per bucket. A writer first changes the bucket's
/// sequence from even to odd with compare-and-exchange, writes the key, payload,
/// and generation, then release-publishes the next even sequence. A reader
/// samples the sequence before and after its loads and treats contention as a
/// miss. This is a search cache, so bounded misses are preferable to blocking.
///
/// Generation ownership is also shared: a parallel-search coordinator calls
/// [`Self::advance_generation`] once, and every worker stores with the returned
/// generation. Advancing it does not invalidate older hits. [`Self::clear`]
/// resets entries individually and then the generation; it is not an atomic
/// whole-table reset and belongs between searches.
///
/// Probes make one snapshot attempt and stores make at most four lock
/// attempts. Either may lose a cache opportunity under contention. Successful
/// publication protects one bucket's key, payload, and generation together;
/// it does not fix worker ordering or make a parallel search deterministic.
/// The sequence counter wraps, so snapshot validation assumes fewer than
/// `2^63` completed bucket lock cycles between a reader's two sequence loads.
#[derive(Debug)]
pub struct SharedTranspositionTable {
    /// Used for storing the power-of-two atomic bucket allocation.
    entries: Box<[SharedEntry]>,
    /// Used for mixed-key indexing; always `entries.len() - 1`.
    mask: usize,
    /// Used for the search generation shared by every worker using this
    /// allocation.
    generation: AtomicU16,
    /// Already shifted into the upper half of the metadata word. Only
    /// exclusive access can advance this, so workers share an immutable tag.
    epoch: u32,
    /// Used for skipping a sweep that would change nothing: `true` from the
    /// allocation or the start of the last clear until a store publishes an
    /// entry. Read-mostly, so search threads only load it once it is `false`.
    known_empty: AtomicBool,
    /// Used for keeping exact principal-variation results where the search
    /// cannot evict them: only [`Self::store_line`] writes these buckets and
    /// only [`Self::probe_line`] reads them, so a reported line can still be
    /// continued through a position whose main bucket a worker has since
    /// reused for another position (`JAN-UCI-035`). Each bucket also keeps
    /// the line's next moves, so one surviving entry carries a whole tail
    /// (`JAN-UCI-035B`).
    lines: Box<[SharedLineEntry]>,
    /// Used for indexing `lines`; always `lines.len() - 1`.
    line_mask: usize,
}

/// Used for bounding the line section of a shared table: at most this many
/// buckets (3 MiB, outside the `Hash` budget), and never more than the main
/// section holds.
const SHARED_LINE_BUCKETS: usize = 1 << 16;

impl SharedTranspositionTable {
    /// Used for sizing an allocation before making it: the bytes one atomic
    /// bucket occupies, so a caller can keep a table within a memory budget.
    pub const ENTRY_BYTES: usize = std::mem::size_of::<SharedEntry>();

    /// Used for creating a shared table with a fixed atomic allocation.
    ///
    /// # Arguments
    ///
    /// * `entry_count` - number of buckets; must be a nonzero power of two
    ///
    /// # Returns
    ///
    /// An empty shared table with `entry_count` buckets and generation zero.
    ///
    /// # Panics
    ///
    /// Panics when `entry_count` is zero or not a power of two.
    #[must_use]
    #[allow(clippy::expect_used)] // Invariant: callers pass a power-of-two size (see `try_new`).
    pub fn new(entry_count: usize) -> Self {
        Self::try_new(entry_count).expect("shared transposition allocation succeeds")
    }

    /// Used for allocating a shared table without aborting when memory runs
    /// out.
    ///
    /// # Arguments
    ///
    /// * `entry_count` - number of buckets; must be a nonzero power of two
    ///
    /// # Returns
    ///
    /// `Some(table)` when the allocation succeeded, `None` when it failed.
    /// The line section takes `min(entry_count, 65,536)` further buckets.
    ///
    /// # Panics
    ///
    /// Panics when `entry_count` is zero or not a power of two.
    #[must_use]
    pub fn try_new(entry_count: usize) -> Option<Self> {
        Self::try_new_with_workers(entry_count, usize::MAX)
    }

    /// Allocates as in [`Self::try_new`], limiting prefault to the given worker
    /// count and available CPUs. A budget of zero or one runs on the caller.
    ///
    /// # Panics
    ///
    /// Panics when `entry_count` is zero or not a power of two.
    #[must_use]
    pub fn try_new_with_workers(entry_count: usize, configured: usize) -> Option<Self> {
        assert!(
            entry_count.is_power_of_two(),
            "TT size must be a power of two"
        );
        let mut entries: Vec<SharedEntry> = Vec::new();
        entries.try_reserve_exact(entry_count).ok()?;
        // Atomics have no zeroed constructor, so every bucket is written on
        // this thread; faulting the pages in first, in parallel, leaves that
        // pass the memory bandwidth alone (`JAN-PERF-003`).
        prefault_in_parallel(
            &mut entries.spare_capacity_mut()[..entry_count],
            configured,
            || MaybeUninit::new(SharedEntry::default()),
        );
        entries.resize_with(entry_count, SharedEntry::default);
        let line_count = entry_count.min(SHARED_LINE_BUCKETS);
        let mut lines: Vec<SharedLineEntry> = Vec::new();
        lines.try_reserve_exact(line_count).ok()?;
        lines.resize_with(line_count, SharedLineEntry::default);
        Some(Self {
            entries: entries.into_boxed_slice(),
            mask: entry_count - 1,
            generation: AtomicU16::new(0),
            epoch: EPOCH_STEP,
            known_empty: AtomicBool::new(true),
            lines: lines.into_boxed_slice(),
            line_mask: line_count - 1,
        })
    }

    /// Used for retrieving the number of direct-mapped buckets.
    ///
    /// # Returns
    ///
    /// Total bucket count of the allocation.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Used for checking whether the table has no buckets.
    ///
    /// # Returns
    ///
    /// `true` when the allocation contains zero buckets.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Used for advancing and returning the shared nonzero search generation.
    ///
    /// A parallel coordinator must call this exactly once before starting its
    /// workers. Wrapping skips zero, which is reserved as the cleared age.
    /// Ages repeat after `u16::MAX` advances; they are replacement hints, not
    /// unique search identifiers or cache-invalidation tokens.
    ///
    /// # Returns
    ///
    /// The newly assigned generation in `1..=u16::MAX`.
    #[must_use]
    pub fn advance_generation(&self) -> u16 {
        loop {
            let current = self.generation.load(Ordering::Acquire);
            let next = current.wrapping_add(1).max(1);
            if self
                .generation
                .compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return next;
            }
        }
    }

    /// Used for reading the generation most recently assigned by the
    /// coordinator.
    ///
    /// # Returns
    ///
    /// The current shared generation; zero denotes a cleared table.
    #[must_use]
    pub fn generation(&self) -> u16 {
        self.generation.load(Ordering::Acquire)
    }

    /// Invalidate both sections of an idle pool's uniquely owned table.
    /// Changing the epoch makes old entries invisible to probes and depth
    /// comparisons. Sweep the metadata before reusing the first epoch.
    pub(crate) fn clear_exclusive(&mut self, configured: usize) {
        *self.generation.get_mut() = 0;
        if *self.known_empty.get_mut() {
            return;
        }
        if let Some(next) = self.epoch.checked_add(EPOCH_STEP) {
            self.epoch = next;
        } else {
            for line in self.lines.iter_mut() {
                *line.entry.metadata.get_mut() = 0;
            }
            clear_in_parallel(&mut self.entries, configured, |entries| {
                for entry in entries {
                    *entry.metadata.get_mut() = 0;
                }
            });
            self.epoch = EPOCH_STEP;
        }
        *self.known_empty.get_mut() = true;
    }

    /// Used for discarding all entries and resetting the shared generation to
    /// zero.
    ///
    /// UCI invokes this only while workers are idle. Bucket locking still makes
    /// the operation memory-safe if an external caller clears concurrently.
    /// Such a call does not establish an empty-table barrier: another worker
    /// can repopulate a bucket already cleared, and generation advancement can
    /// race with the final reset. Administrative locking may wait without the
    /// search-path retry bound.
    ///
    /// A table no store has published to since its allocation or the start of
    /// its last clear is not swept; the generation is reset either way. The
    /// flag is claimed before the sweep and released by a store only after
    /// its entry is published, so an entry a concurrent store leaves behind
    /// is swept by the next clear instead of being skipped. A line store
    /// releases the same flag, and the line section is swept with the rest.
    pub fn clear(&self) {
        self.clear_with_workers(usize::MAX);
    }

    /// Clears the table as in [`Self::clear`], limiting the sweep to the given
    /// worker count and available CPUs. A budget of zero or one runs on the caller.
    pub fn clear_with_workers(&self, configured: usize) {
        if self.known_empty.swap(true, Ordering::AcqRel) {
            self.generation.store(0, Ordering::Release);
            return;
        }
        Self::clear_slice(self.lines.iter().map(|line| &line.entry));
        let workers = workers_for_table(self.entries.len(), configured);
        if workers == 1 {
            Self::clear_slice(self.entries.iter());
        } else {
            let chunk = self.entries.len().div_ceil(workers);
            std::thread::scope(|scope| {
                for slice in self.entries.chunks(chunk) {
                    spawn_scoped_or_run(scope, "janus-shared-tt-clear", move || {
                        Self::clear_slice(slice.iter());
                    });
                }
            });
        }
        self.generation.store(0, Ordering::Release);
    }

    /// Used for invalidating one disjoint span of shared buckets under their writer locks.
    ///
    /// Each bucket carries its own sequence lock, so disjoint spans are
    /// independent and may be reset concurrently. Empty metadata rejects all
    /// probes and disables depth-based preservation at the next store, which
    /// replaces every payload word. Stale keys, payloads and continuations need
    /// no zeroing. Lock acquisition and release still bracket invalidation so
    /// a reader cannot accept words from opposite sides of a clear or store.
    ///
    /// # Arguments
    ///
    /// * `entries` - disjoint span of buckets to reset; for the line section,
    ///   the buckets' entries, whose continuations need no reset
    fn clear_slice<'a>(entries: impl Iterator<Item = &'a SharedEntry>) {
        for entry in entries {
            let sequence = entry.lock();
            entry.metadata.store(0, Ordering::Release);
            entry.unlock(sequence);
        }
    }

    /// Used for estimating current-generation occupancy in per mille for UCI
    /// telemetry.
    ///
    /// Each sampled bucket is read through the same consistency protocol as a
    /// probe. Contended buckets count as empty, keeping telemetry bounded.
    ///
    /// # Arguments
    ///
    /// * `generation` - shared search generation counted as current
    ///
    /// # Returns
    ///
    /// Estimated occupancy in the range `0..=1000`.
    #[must_use]
    pub fn hashfull_per_mille(&self, generation: u16) -> u16 {
        let sample_size = self.entries.len().min(HASHFULL_SAMPLE_BUCKETS);
        let current = self.entries[..sample_size]
            .iter()
            .filter(|entry| {
                self.snapshot(entry, || ())
                    .is_some_and(|(_, _, age, ())| age == generation)
            })
            .count();
        occupancy_per_mille(current, sample_size)
    }

    /// Used for looking up `key`, rejecting contended, torn, and colliding
    /// snapshots.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    ///
    /// # Returns
    ///
    /// A validated hit, or `None` for an empty, contended, mismatched, or
    /// undecodable bucket. A hit may belong to an older generation, and its
    /// score still needs the caller's root-distance conversion and bound checks.
    #[must_use]
    pub fn probe(&self, key: u64) -> Option<TtHit> {
        self.probe_entry(&self.entries[self.index(key)], key, || ())
            .map(|(hit, ())| hit)
    }

    /// Used for looking up `key` in the line section, which holds only what
    /// [`Self::store_line`] published there.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    ///
    /// # Returns
    ///
    /// A validated hit with the continuation stored beside it, or `None` on
    /// the same terms as [`Self::probe`].
    #[must_use]
    pub fn probe_line(&self, key: u64) -> Option<LineHit> {
        let line = &self.lines[bucket_index(key, self.line_mask)];
        let (hit, words) = self.probe_entry(&line.entry, key, || {
            std::array::from_fn(|word| line.continuation[word].load(Ordering::Acquire))
        })?;
        Some(LineHit {
            hit,
            continuation: unpack_continuation(words),
        })
    }

    /// Used for validating one bucket of either section against `key`.
    ///
    /// # Arguments
    ///
    /// * `entry` - bucket `key` indexes in the section being probed
    /// * `key` - full 64-bit position hash key
    /// * `read_more` - loads the bucket's further words, if any, inside the
    ///   snapshot (see [`Self::snapshot`])
    ///
    /// # Returns
    ///
    /// A validated hit and what `read_more` loaded, or `None` for an empty,
    /// contended, mismatched, or undecodable bucket.
    fn probe_entry<T>(
        &self,
        entry: &SharedEntry,
        key: u64,
        read_more: impl FnOnce() -> T,
    ) -> Option<(TtHit, T)> {
        let (key_xor_data, data, generation, more) = self.snapshot(entry, read_more)?;
        if key_xor_data ^ data != key {
            return None;
        }
        let hit = TtHit {
            payload: TtPayload::from_raw(data)?,
            generation,
        };
        Some((hit, more))
    }

    /// Used for retrieving only the table's validated move-ordering hint.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    ///
    /// # Returns
    ///
    /// The stored move of a validated hit, or `None`.
    #[must_use]
    pub fn best_move(&self, key: u64) -> Option<Move> {
        self.probe(key).and_then(|hit| hit.payload.best_move())
    }

    /// Used for attempting to store an entry with same-generation depth
    /// preference.
    ///
    /// Contention after a bounded number of compare-and-exchange attempts drops
    /// the cache write. Missing an entry is permitted: callers must support a
    /// normal search without it. Cache availability can still change move
    /// ordering, node counts, and a budget-limited result. Replacement after
    /// acquisition follows the local table's depth/generation rule.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    /// * `payload` - packed move, bound, depth, and score
    /// * `generation` - shared search generation of the storing worker
    pub fn store(&self, key: u64, payload: TtPayload, generation: u16) {
        self.publish(
            &self.entries[self.index(key)],
            key,
            payload,
            generation,
            || {},
        );
    }

    /// Used for recording an exact principal-variation result and the moves
    /// its line went on with in the line section, under the same locking and
    /// replacement rule as [`Self::store`].
    ///
    /// The search never reads the line section, so storing here changes no
    /// move ordering, node count or result. Its only reader is the reported
    /// line, which continues through it where a position's main bucket has
    /// been reused for another position. The continuation is replaced
    /// together with the entry or not at all.
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    /// * `payload` - packed move, bound, depth, and score
    /// * `continuation` - moves the node's principal variation played after
    ///   the payload's move; only the first eight are kept
    /// * `generation` - shared search generation of the storing worker
    pub fn store_line(&self, key: u64, payload: TtPayload, continuation: &[Move], generation: u16) {
        let line = &self.lines[bucket_index(key, self.line_mask)];
        let words = pack_continuation(continuation);
        self.publish(&line.entry, key, payload, generation, || {
            for (slot, word) in line.continuation.iter().zip(words) {
                slot.store(word, Ordering::Release);
            }
        });
    }

    /// Used for publishing one entry into a bucket of either section with
    /// same-generation depth preference, and marking the table non-empty.
    ///
    /// # Arguments
    ///
    /// * `entry` - bucket `key` indexes in the section being written
    /// * `key` - full 64-bit position hash key
    /// * `payload` - packed move, bound, depth, and score
    /// * `generation` - shared search generation of the storing worker
    /// * `write_more` - release-stores the bucket's further words, if any; it
    ///   runs only when the entry is replaced, while the bucket is locked
    fn publish(
        &self,
        entry: &SharedEntry,
        key: u64,
        payload: TtPayload,
        generation: u16,
        write_more: impl FnOnce(),
    ) {
        let Some(sequence) = entry.try_lock() else {
            return;
        };
        let metadata = self.epoch | u32::from(generation);
        let preserve = entry.metadata.load(Ordering::Relaxed) == metadata
            && TtPayload::from_raw(entry.data.load(Ordering::Relaxed))
                .is_some_and(|old| old.depth() > payload.depth());
        if !preserve {
            let data = payload.raw();
            entry.key_xor_data.store(key ^ data, Ordering::Release);
            entry.data.store(data, Ordering::Release);
            entry.metadata.store(metadata, Ordering::Release);
            write_more();
        }
        entry.unlock(sequence);
        if !preserve && self.known_empty.load(Ordering::Relaxed) {
            self.known_empty.store(false, Ordering::Release);
        }
    }

    /// Used for reading one stable occupied bucket snapshot or reporting a
    /// bounded miss.
    ///
    /// Equal even sequence samples must surround the three payload loads and
    /// whatever `read_more` loads; contended and unoccupied buckets both
    /// return `None`.
    /// Payload loads are acquire operations paired with the writer's release
    /// stores. The sequence check alone must not be used to justify weakening
    /// those orderings: observing any newly published word must also order the
    /// writer's earlier odd sequence before the final sequence sample.
    ///
    /// # Arguments
    ///
    /// * `entry` - shared bucket to sample
    /// * `read_more` - acquire-loads the bucket's further words, if any,
    ///   which the writer release-stored under the same lock
    ///
    /// # Returns
    ///
    /// `(key_xor_data, data, generation, more)` for a stable occupied bucket,
    /// or `None`.
    fn snapshot<T>(
        &self,
        entry: &SharedEntry,
        read_more: impl FnOnce() -> T,
    ) -> Option<(u64, u64, u16, T)> {
        let before = entry.sequence.load(Ordering::Acquire);
        if before & 1 != 0 {
            return None;
        }
        // Acquiring each payload word makes any newly observed word publish the
        // writer's earlier odd sequence. The final sequence sample must then
        // observe that odd value or its later even successor, so a mixed
        // snapshot cannot validate even under the language memory model.
        let metadata = entry.metadata.load(Ordering::Acquire);
        if metadata & EPOCH_MASK != self.epoch {
            return None;
        }
        let key_xor_data = entry.key_xor_data.load(Ordering::Acquire);
        let data = entry.data.load(Ordering::Acquire);
        let more = read_more();
        let after = entry.sequence.load(Ordering::Acquire);
        if before != after || after & 1 != 0 {
            return None;
        }
        let generation = low_u16(u64::from(metadata));
        Some((key_xor_data, data, generation, more))
    }

    /// Used for mapping `key` to its bucket; see [`bucket_index`].
    ///
    /// # Arguments
    ///
    /// * `key` - full 64-bit position hash key
    ///
    /// # Returns
    ///
    /// Bucket index in `0..self.len()`.
    #[inline]
    fn index(&self, key: u64) -> usize {
        bucket_index(key, self.mask)
    }
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
