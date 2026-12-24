//! Bounded parsing of `.rtbw` and `.rtbz` headers into owned metadata.
//!
//! A table file holds, per pawn file (`a..=d`, pawnless tables use one) and
//! per stored side, one compressed stream described by a
//! [`PairsData`] record. This module walks the header exactly once per
//! table, validating every offset against the file length before reading
//! and every structural size against fixed bounds, and leaves behind owned
//! decoding vectors and validated offsets for the sparse index, block lengths
//! and compressed data. Only the header prefix is read ahead on disk.

// Bytes from table files and the helper process are untrusted: parse errors
// are `Err`, never a panic. Tests keep their unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::encode::EncodeTables;
use super::file::BoundedFile;
use super::material::{side_lists_key, table_pieces_key};
use super::pairs::{
    build_base64, build_symlen, IndexRegion, LrEntry, PairsData, FLAG_MAPPED, FLAG_WIDE,
};
use super::{SyzygyError, TB_PIECES};
use janus_core::PieceKind;
use std::borrow::Cow;

/// Used for the magic prefix of every WDL (`.rtbw`) file.
pub(crate) const WDL_MAGIC: [u8; 4] = [0x71, 0xE8, 0x23, 0x5D];
/// Used for the magic prefix of every DTZ (`.rtbz`) file.
pub(crate) const DTZ_MAGIC: [u8; 4] = [0xD7, 0x66, 0x0C, 0xA5];
/// Used for the layout bit marking that the file stores both sides to move.
const LAYOUT_SPLIT: u8 = 1;
/// Used for the layout bit marking that the material configuration contains pawns.
const LAYOUT_HAS_PAWNS: u8 = 2;
/// Used for the largest accepted block-size exponent; reference generators use at most
/// 1024-byte blocks, so this bound only rejects corrupt headers.
const MAX_BLOCK_SIZE_LOG: u8 = 20;
/// Used for the largest accepted span exponent, bounding the sparse-index stride.
const MAX_SPAN_LOG: u8 = 40;
/// Used for the largest accepted Huffman code length in bits; the 32-bit refill decoder
/// requires this bound.
const MAX_SYM_LEN: u8 = 32;
/// Used for the largest accepted symbol count; symbols are 12-bit values.
const MAX_SYMBOLS: usize = 1 << 12;

/// Table family selecting the magic prefix and per-side layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TableKind {
    /// Used for win/draw/loss tables, storing up to two sides.
    Wdl,
    /// Used for distance-to-zeroing tables, storing exactly one side.
    Dtz,
}

/// Shape facts about one material configuration, derived from its piece
/// lists at registration time and consumed by header parsing and probing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableMeta {
    /// Material keys with the first-named side as white, then as black.
    pub(super) material_keys: [u64; 2],
    /// Used for counting all men including both kings.
    pub(crate) piece_count: u8,
    /// Used for recording whether either side has pawns.
    pub(crate) has_pawns: bool,
    /// Used for recording whether any non-king piece class has exactly one
    /// piece.
    pub(crate) has_unique_pieces: bool,
    /// Used for counting pawns: leading color first, other color second.
    pub(crate) pawn_count: [u8; 2],
    /// Used for recording whether both sides hold identical material.
    pub(crate) symmetric: bool,
}

impl TableMeta {
    /// Used for deriving the shape facts of a configuration.
    ///
    /// The first list plays the table's "white". The leading pawn color is
    /// the only side with pawns, or the side with fewer pawns when both have
    /// them; ties prefer the first side, including the pawnless case. This
    /// matches how generators choose the better-compressing orientation.
    /// Registration supplies at most five non-king pieces in total. Each
    /// list is counted once without allocation; piece order does not affect
    /// uniqueness, pawn orientation, or material symmetry.
    ///
    /// # Arguments
    ///
    /// * `first` - first-named side's non-king pieces
    /// * `second` - second-named side's non-king pieces
    ///
    /// # Returns
    ///
    /// The derived shape facts.
    pub(crate) fn from_sides(first: &[PieceKind], second: &[PieceKind]) -> Self {
        let counts = [first, second].map(|side| {
            let mut counts = [0_usize; PieceKind::ALL.len()];
            for kind in side {
                counts[kind.index()] += 1;
            }
            counts
        });
        let first_pawns = u8::try_from(counts[0][PieceKind::Pawn.index()]).unwrap_or(u8::MAX);
        let second_pawns = u8::try_from(counts[1][PieceKind::Pawn.index()]).unwrap_or(u8::MAX);
        let first_leads = second_pawns == 0 || (first_pawns > 0 && second_pawns >= first_pawns);
        let pawn_count = if first_leads {
            [first_pawns, second_pawns]
        } else {
            [second_pawns, first_pawns]
        };
        Self {
            material_keys: [side_lists_key(first, second), side_lists_key(second, first)],
            piece_count: u8::try_from(first.len() + second.len() + 2).unwrap_or(u8::MAX),
            has_pawns: first_pawns + second_pawns > 0,
            has_unique_pieces: counts
                .iter()
                .any(|side| side[..PieceKind::King.index()].contains(&1)),
            pawn_count,
            symmetric: counts[0] == counts[1],
        }
    }
}

/// Fully parsed metadata of one physical table file.
///
/// Owns the bounded file handle for later block reads plus one
/// [`PairsData`] per (pawn file, stored side) stream and the raw DTZ value
/// map. Shared read-only between workers behind an `Arc`.
pub(crate) struct LoadedTable {
    /// Used for reading compressed blocks later.
    pub(crate) file: BoundedFile,
    /// Used for recording whether this is a WDL or DTZ table.
    pub(crate) kind: TableKind,
    /// Material key in the physical file's color orientation.
    pub(super) material_key: u64,
    /// Used for counting stored sides (two only for asymmetric WDL).
    pub(crate) sides: usize,
    /// Used for counting pawn-file sub-tables (four with pawns, else one).
    pub(crate) files: usize,
    /// Used for storing one stream description per (file, side), indexed
    /// `file * sides + side`.
    pub(crate) pairs: Vec<PairsData>,
    /// Used for storing the raw DTZ value-map region; empty for WDL.
    pub(crate) map: Vec<u8>,
}

impl LoadedTable {
    /// Allocation charge for the parsed header and any whole-file buffer.
    pub(super) fn cache_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>()
            + self.file.buffer_bytes()
            + self.map.capacity()
            + self.pairs.capacity() * std::mem::size_of::<PairsData>();
        for pairs in &self.pairs {
            bytes += pairs.base64.capacity() * std::mem::size_of::<u64>()
                + pairs.lowest_sym.capacity() * std::mem::size_of::<u16>()
                + pairs.symlen.capacity()
                + pairs.btree.capacity() * std::mem::size_of::<LrEntry>();
        }
        bytes
    }

    /// Used for selecting the stream covering a side to move and pawn file.
    ///
    /// # Arguments
    ///
    /// * `stm` - side to move in the table's frame (`0` or `1`)
    /// * `file` - pawn file index `0..4`; ignored for pawnless tables
    ///
    /// # Returns
    ///
    /// The matching stream description.
    pub(crate) fn pairs_for(&self, stm: usize, file: usize) -> &PairsData {
        &self.pairs[self.pairs_index(stm, file)]
    }

    /// Maps the table-relative side and leading-pawn file to its stream
    /// index. Pawnless and single-side layouts reuse their sole slot.
    pub(super) fn pairs_index(&self, stm: usize, file: usize) -> usize {
        let file_index = if self.files == 4 { file } else { 0 };
        file_index * self.sides + (stm % self.sides)
    }
}

/// A transient prefix covers most disk headers, including the symbol trees.
const HEADER_PREFIX_BYTES: usize = 64 * 1024;

/// Cursor performing bounded sequential reads over a table file.
struct Reader<'a> {
    /// Used for issuing validated positional reads.
    file: &'a BoundedFile,
    /// Full borrowed memory backing or one bounded disk read.
    prefix: Cow<'a, [u8]>,
    /// Used for tracking the absolute offset of the next read.
    pos: u64,
}

impl<'a> Reader<'a> {
    fn new(file: &'a BoundedFile) -> Result<Self, SyzygyError> {
        let length = usize::try_from(file.byte_len()).unwrap_or(usize::MAX);
        let prefix = match file.memory_slice(0, length) {
            Some(bytes) => Cow::Borrowed(bytes),
            None => Cow::Owned(file.read_vec_at(0, length.min(HEADER_PREFIX_BYTES))?),
        };
        Ok(Self {
            file,
            prefix,
            pos: 0,
        })
    }

    fn buffered(prefix: &[u8], offset: u64, length: usize) -> Option<&[u8]> {
        let start = usize::try_from(offset).ok()?;
        prefix.get(start..start.checked_add(length)?)
    }

    /// Used for reading a fixed-width stack buffer and advancing only after success.
    /// The file validates the entire range before reading; an invalid range
    /// or I/O failure leaves the cursor unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] when fewer than `N` bytes remain or I/O fails.
    fn array<const N: usize>(&mut self) -> Result<[u8; N], SyzygyError> {
        let mut bytes = [0; N];
        if let Some(source) = Self::buffered(&self.prefix, self.pos, N) {
            bytes.copy_from_slice(source);
        } else {
            self.file.read_exact_at(self.pos, &mut bytes)?;
        }
        self.pos += N as u64;
        Ok(bytes)
    }

    /// Used for reading one byte under [`Self::array`]'s cursor and error contract.
    fn u8(&mut self) -> Result<u8, SyzygyError> {
        Ok(self.array::<1>()?[0])
    }

    /// Used for reading one little-endian word under [`Self::array`]'s cursor contract.
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] when fewer than two bytes remain or I/O fails.
    fn u16_le(&mut self) -> Result<u16, SyzygyError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    /// Used for reading one little-endian word under [`Self::array`]'s cursor contract.
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] when fewer than four bytes remain or I/O fails.
    fn u32_le(&mut self) -> Result<u32, SyzygyError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    /// Used for reading a checked byte run and advancing only after a successful read.
    ///
    /// Reads beyond the prefix still use a bounded, fallible positional read.
    ///
    /// # Arguments
    ///
    /// * `length` - exact number of bytes to read
    ///
    /// # Returns
    ///
    /// Borrowed buffered bytes or owned disk bytes, exactly `length` long.
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] for an invalid range, allocation refusal or I/O
    /// failure, with the cursor unchanged.
    fn bytes(&mut self, length: usize) -> Result<Cow<'_, [u8]>, SyzygyError> {
        let bytes = match Self::buffered(&self.prefix, self.pos, length) {
            Some(bytes) => Cow::Borrowed(bytes),
            None => Cow::Owned(self.file.read_vec_at(self.pos, length)?),
        };
        self.pos += length as u64;
        Ok(bytes)
    }

    /// Records a validated index span and advances without allocating or reading it.
    fn index_region<const WIDTH: usize>(
        &mut self,
        count: usize,
    ) -> Result<IndexRegion, SyzygyError> {
        let start = self.pos;
        let bytes = count
            .checked_mul(WIDTH)
            .ok_or_else(|| SyzygyError::new("table index region overflows"))?;
        self.file.check_range(start, bytes)?;
        self.pos += bytes as u64;
        Ok(IndexRegion { start, count })
    }

    /// Used for skipping to the next even file offset.
    fn align_even(&mut self) {
        self.pos += self.pos & 1;
    }

    /// Used for skipping to the next 64-byte-aligned file offset, matching
    /// the cache-line alignment of data blocks.
    fn align64(&mut self) {
        self.pos = (self.pos + 0x3F) & !0x3F;
    }
}

/// The stream grid a table's header describes, fixed by the table family and
/// the registered material before a byte of the header is read.
#[derive(Clone, Copy)]
struct Shape {
    /// Used for counting pawn-file sub-tables: four with pawns, else one.
    files: usize,
    /// Used for counting stored sides per pawn file: two only for an
    /// asymmetric WDL table.
    sides: usize,
    /// Used for recording whether both colours hold pawns, which adds a
    /// second order byte to every pawn file's block.
    pawns_on_both: bool,
    /// Used for counting the men one stream's piece sequence names.
    piece_count: usize,
}

impl Shape {
    /// Used for deriving the grid of a table family over a material shape.
    ///
    /// # Arguments
    ///
    /// * `kind` - table family
    /// * `meta` - registration-time shape facts
    ///
    /// # Returns
    ///
    /// The stream grid.
    fn of(kind: TableKind, meta: TableMeta) -> Self {
        Self {
            files: if meta.has_pawns { 4 } else { 1 },
            sides: if kind == TableKind::Wdl && !meta.symmetric {
                2
            } else {
                1
            },
            pawns_on_both: meta.has_pawns && meta.pawn_count[1] > 0,
            piece_count: usize::from(meta.piece_count),
        }
    }
}

/// Used for parsing one complete table header into owned metadata.
///
/// The regions are read in file order through one cursor: magic and layout,
/// the per-file piece blocks, every stream's compression header, the DTZ value
/// map, then the sparse indices, block lengths and data-block placement of all
/// streams, each as its own pass over the streams in (file, side) order.
///
/// # Arguments
///
/// * `file` - opened table file
/// * `kind` - expected table family (checked against the magic)
/// * `meta` - registered material (checked against the layout and piece lists)
/// * `encode` - shared encoding tables for group-size computation
///
/// # Returns
///
/// The fully parsed table.
///
/// # Errors
///
/// Returns [`SyzygyError`] on a wrong magic, a layout contradicting the
/// registered material, inconsistent piece lists, any offset leaving the
/// file, or any structural size outside its documented bound.
pub(crate) fn load_table(
    file: BoundedFile,
    kind: TableKind,
    meta: TableMeta,
    encode: &EncodeTables,
) -> Result<LoadedTable, SyzygyError> {
    if file.byte_len() % 64 != 16 {
        return Err(SyzygyError::new("table length is not 64k+16 bytes"));
    }
    let mut reader = Reader::new(&file)?;
    check_magic_and_layout(&mut reader, kind, meta)?;

    let shape = Shape::of(kind, meta);
    let mut pairs: Vec<PairsData> = (0..shape.files * shape.sides)
        .map(|_| PairsData::default())
        .collect();
    let material_key = read_piece_blocks(&mut reader, meta, encode, shape, &mut pairs)?;
    // `counts[i]` records how many sparse and block-length entries stream `i`
    // owns in the shared regions below.
    let counts = pairs
        .iter_mut()
        .map(|data| read_sizes(&mut reader, data))
        .collect::<Result<Vec<_>, _>>()?;
    let map = if kind == TableKind::Dtz {
        read_dtz_map(&mut reader, shape, &mut pairs)?
    } else {
        Vec::new()
    };
    for (data, &(count, _)) in pairs.iter_mut().zip(&counts) {
        data.sparse_index = reader.index_region::<6>(count)?;
    }
    for (data, &(_, count)) in pairs.iter_mut().zip(&counts) {
        data.block_length = reader.index_region::<2>(count)?;
    }
    place_data_blocks(&mut reader, &mut pairs)?;
    if reader.pos > file.byte_len() {
        return Err(SyzygyError::new("table data region exceeds file length"));
    }

    Ok(LoadedTable {
        file,
        kind,
        material_key,
        sides: shape.sides,
        files: shape.files,
        pairs,
        map,
    })
}

/// Fields spanning the prefix boundary must be read as a whole. A failed
/// fallback must leave the cursor in place and never try a disk read.
#[cfg(test)]
#[test]
#[allow(clippy::unwrap_used)]
fn disk_header_fields_crossing_the_prefix_are_bounded() {
    use super::file::HandlePool;
    use std::sync::Arc;
    let dir = super::tests::Directory::new("header-boundary");
    let path = dir.0.join("header");
    let mut bytes = vec![0; HEADER_PREFIX_BYTES - 2];
    bytes.extend_from_slice(&[11, 12, 13, 14, 15, 16]);
    std::fs::write(&path, bytes).unwrap();
    let pool = Arc::new(HandlePool::default());
    let file = BoundedFile::open(&path.into(), 1, &pool, 0).unwrap();
    let mut reader = Reader::new(&file).unwrap();
    reader.pos = HEADER_PREFIX_BYTES as u64 - 2;
    assert_eq!(reader.array::<4>().unwrap(), [11, 12, 13, 14]);
    assert_eq!(reader.u16_le().unwrap(), u16::from_le_bytes([15, 16]));
    reader.pos = HEADER_PREFIX_BYTES as u64 - 1;
    assert_eq!(&*reader.bytes(4).unwrap(), &[12, 13, 14, 15]);
    let before = reader.pos;
    assert!(reader.u16_le().is_err());
    assert!(reader.bytes(usize::MAX).is_err());
    assert_eq!(reader.pos, before);
    assert_eq!(pool.read_count(), 4);
}

/// Used for checking the four magic bytes and the layout byte against the
/// expected family and the registered material.
///
/// # Arguments
///
/// * `reader` - cursor at the start of the file; left after the layout byte
/// * `kind` - expected table family
/// * `meta` - registration-time shape facts
///
/// # Errors
///
/// Returns [`SyzygyError`] on a wrong magic or a layout contradicting the
/// registered material.
fn check_magic_and_layout(
    reader: &mut Reader<'_>,
    kind: TableKind,
    meta: TableMeta,
) -> Result<(), SyzygyError> {
    let magic = reader.array()?;
    let expected = match kind {
        TableKind::Wdl => WDL_MAGIC,
        TableKind::Dtz => DTZ_MAGIC,
    };
    if magic != expected {
        return Err(SyzygyError::new("table magic mismatch"));
    }

    let layout = reader.u8()?;
    if (layout & LAYOUT_HAS_PAWNS != 0) != meta.has_pawns {
        return Err(SyzygyError::new("table pawn layout contradicts material"));
    }
    if (layout & LAYOUT_SPLIT != 0) == meta.symmetric {
        return Err(SyzygyError::new("table split layout contradicts material"));
    }
    // A zero high nibble leaves the count unspecified.
    let piece_count = layout >> 4;
    if piece_count != 0 && piece_count != meta.piece_count {
        return Err(SyzygyError::new("table piece count contradicts material"));
    }
    Ok(())
}

/// Used for reading the piece sequences and group orders, one block per pawn
/// file, and filling each stream's pieces and groups.
///
/// # Arguments
///
/// * `reader` - cursor after the layout byte; left on the next even offset
/// * `meta` - registration-time shape facts
/// * `encode` - shared encoding tables for group-size computation
/// * `shape` - the stream grid
/// * `pairs` - one empty record per (file, side) stream, indexed
///   `file * sides + side`
///
/// # Returns
///
/// The material key in the file's color orientation. All streams share
/// this orientation because probing selects the side and pawn file before
/// choosing the stream.
///
/// # Errors
///
/// Returns [`SyzygyError`] on a read past end of file, a piece list
/// contradicting registered material or another stream, or a group layout
/// out of bounds.
fn read_piece_blocks(
    reader: &mut Reader<'_>,
    meta: TableMeta,
    encode: &EncodeTables,
    shape: Shape,
    pairs: &mut [PairsData],
) -> Result<u64, SyzygyError> {
    let mut material_key = None;
    let mut leading_pawn = None;
    for file_index in 0..shape.files {
        let order_low = reader.u8()?;
        let order_high = if shape.pawns_on_both {
            reader.u8()?
        } else {
            0xFF
        };
        let orders = [
            [order_low & 0x0F, order_high & 0x0F],
            [order_low >> 4, order_high >> 4],
        ];
        let mut piece_bytes = [0u8; TB_PIECES];
        for byte in piece_bytes.iter_mut().take(shape.piece_count) {
            *byte = reader.u8()?;
        }
        for side in 0..shape.sides {
            let data = &mut pairs[file_index * shape.sides + side];
            for (piece, byte) in data
                .pieces
                .iter_mut()
                .zip(&piece_bytes)
                .take(shape.piece_count)
            {
                *piece = if side == 1 { byte >> 4 } else { byte & 0x0F };
            }
            let stream_key = table_pieces_key(&data.pieces[..shape.piece_count])
                .filter(|key| meta.material_keys.contains(key))
                .ok_or_else(|| SyzygyError::new("table pieces contradict material"))?;
            if *material_key.get_or_insert(stream_key) != stream_key {
                return Err(SyzygyError::new(
                    "table streams disagree on material colors",
                ));
            }
            if meta.has_pawns {
                // Every stream must begin with the same white or black pawn code.
                let piece = data.pieces[0];
                if !matches!(piece, 1 | 9) || *leading_pawn.get_or_insert(piece) != piece {
                    return Err(SyzygyError::new("table leading pawn is inconsistent"));
                }
            }
            set_groups(data, meta, encode, orders[side], file_index)?;
        }
    }
    reader.align_even();
    material_key.ok_or_else(|| SyzygyError::new("table has no piece streams"))
}

/// Used for reading the DTZ value map and recording where each outcome's
/// sequence starts.
///
/// # Arguments
///
/// * `reader` - cursor after the compression headers; left on the next even
///   offset after the map
/// * `shape` - the stream grid
/// * `pairs` - the streams, whose `map_idx` the mapped ones receive
///
/// # Returns
///
/// The raw map bytes.
///
/// # Errors
///
/// Returns [`SyzygyError`] on a misaligned or overflowing wide map, an index
/// past 16 bits, or a read past end of file.
fn read_dtz_map(
    reader: &mut Reader<'_>,
    shape: Shape,
    pairs: &mut [PairsData],
) -> Result<Vec<u8>, SyzygyError> {
    let map_start = reader.pos;
    for file_index in 0..shape.files {
        let flags = pairs[file_index * shape.sides].flags;
        if flags & FLAG_MAPPED == 0 {
            continue;
        }
        let mut map_idx = [0u16; 4];
        if flags & FLAG_WIDE != 0 {
            reader.align_even();
            for slot in &mut map_idx {
                let relative = reader.pos - map_start;
                if relative % 2 != 0 {
                    return Err(SyzygyError::new("wide DTZ map is misaligned"));
                }
                *slot = u16::try_from(relative / 2 + 1)
                    .map_err(|_| SyzygyError::new("DTZ map index exceeds 16 bits"))?;
                let count = u64::from(reader.u16_le()?);
                reader.pos = reader
                    .pos
                    .checked_add(count * 2)
                    .ok_or_else(|| SyzygyError::new("DTZ map length overflows"))?;
            }
        } else {
            for slot in &mut map_idx {
                *slot = u16::try_from(reader.pos - map_start + 1)
                    .map_err(|_| SyzygyError::new("DTZ map index exceeds 16 bits"))?;
                let count = u64::from(reader.u8()?);
                reader.pos += count;
            }
        }
        pairs[file_index * shape.sides].map_idx = map_idx;
    }
    let map_length = usize::try_from(reader.pos - map_start)
        .map_err(|_| SyzygyError::new("DTZ map exceeds address space"))?;
    let map = if let Some(bytes) = Reader::buffered(&reader.prefix, map_start, map_length) {
        let mut map = super::file::zeroed_read_buffer(map_length)?;
        map.copy_from_slice(bytes);
        map
    } else {
        reader.file.read_vec_at(map_start, map_length)?
    };
    reader.align_even();
    Ok(map)
}

/// Used for locating each compressed stream's data blocks: the regions are
/// 64-byte aligned and follow one another, and are skipped rather than read.
///
/// # Arguments
///
/// * `reader` - cursor after the block lengths; left after the last block
/// * `pairs` - the streams, whose `data_offset` the compressed ones receive
///
/// # Errors
///
/// Returns [`SyzygyError`] when a region size or the running offset
/// overflows.
fn place_data_blocks(reader: &mut Reader<'_>, pairs: &mut [PairsData]) -> Result<(), SyzygyError> {
    for data in pairs {
        if data.is_single_value() {
            continue;
        }
        reader.align64();
        data.data_offset = reader.pos;
        let span = u64::from(data.blocks_num)
            .checked_mul(data.block_size as u64)
            .ok_or_else(|| SyzygyError::new("data-block region overflows"))?;
        reader.pos = reader
            .pos
            .checked_add(span)
            .ok_or_else(|| SyzygyError::new("data-block region overflows"))?;
    }
    Ok(())
}

/// Used for computing one stream's piece groups and index multipliers.
///
/// Groups collect adjacent identical pieces; the leading group is the king
/// pair or the unique-piece triple for pawnless tables and the leading
/// pawns otherwise. The header's `order` nibbles say where the leading
/// group and the second-side pawns sit in the multiplier chain. Each must
/// name an existing group ordinal, distinct when both pawn groups are present,
/// so every group receives exactly one multiplier.
///
/// # Arguments
///
/// * `data` - stream record whose `pieces` are already filled
/// * `meta` - shape facts of the configuration
/// * `encode` - shared encoding tables
/// * `order` - the stream's two order nibbles
/// * `file_index` - pawn file `0..4` selecting the leading-pawn size
///
/// # Returns
///
/// `Ok(())` with `group_len`/`group_idx` populated.
///
/// # Errors
///
/// Returns [`SyzygyError`] for inconsistent group ordinals, a group larger
/// than the encoding tables support, or an overflowing multiplier.
fn set_groups(
    data: &mut PairsData,
    meta: TableMeta,
    encode: &EncodeTables,
    order: [u8; 2],
    file_index: usize,
) -> Result<(), SyzygyError> {
    let piece_count = usize::from(meta.piece_count);
    let mut n = 0usize;
    let mut first_len: i32 = if meta.has_pawns {
        0
    } else if meta.has_unique_pieces {
        3
    } else {
        2
    };
    data.group_len = [0; TB_PIECES + 1];
    data.group_len[0] = 1;
    for i in 1..piece_count {
        first_len -= 1;
        if first_len > 0 || data.pieces[i] == data.pieces[i - 1] {
            data.group_len[n] += 1;
        } else {
            n += 1;
            data.group_len[n] = 1;
        }
    }
    n += 1;
    data.group_len[n] = 0;

    let pawns_on_both = meta.has_pawns && meta.pawn_count[1] > 0;
    if usize::from(order[0]) >= n
        || (pawns_on_both && (usize::from(order[1]) >= n || order[0] == order[1]))
    {
        return Err(SyzygyError::new("group order nibbles are inconsistent"));
    }
    let mut next = if pawns_on_both { 2 } else { 1 };
    let mut free_squares = 64usize
        .saturating_sub(usize::from(data.group_len[0]))
        .saturating_sub(if pawns_on_both {
            usize::from(data.group_len[1])
        } else {
            0
        });
    let mut idx = 1u64;
    let mut k = 0u8;
    while next < n || k == order[0] || k == order[1] {
        let factor = if k == order[0] {
            data.group_idx[0] = idx;
            let lead_len = usize::from(data.group_len[0]);
            if meta.has_pawns {
                if lead_len >= 6 {
                    return Err(SyzygyError::new("leading pawn group too large"));
                }
                encode.lead_pawns_size[lead_len][file_index]
            } else if meta.has_unique_pieces {
                31_332
            } else {
                462
            }
        } else if k == order[1] {
            data.group_idx[1] = idx;
            let len = usize::from(data.group_len[1]);
            if len >= 6 || usize::from(data.group_len[0]) > 48 {
                return Err(SyzygyError::new("second pawn group too large"));
            }
            encode.binomial[len][48 - usize::from(data.group_len[0])]
        } else {
            data.group_idx[next] = idx;
            let len = usize::from(data.group_len[next]);
            if len >= 6 || free_squares >= 64 {
                return Err(SyzygyError::new("piece group too large"));
            }
            let factor = encode.binomial[len][free_squares];
            free_squares -= len.min(free_squares);
            next += 1;
            factor
        };
        idx = idx
            .checked_mul(factor)
            .ok_or_else(|| SyzygyError::new("group multiplier overflows"))?;
        k += 1;
    }
    data.group_idx[n] = idx;
    Ok(())
}

/// Used for parsing one stream's compression header.
///
/// Fills the Huffman shape, pairing tree, and expansion counts. Sparse-index
/// and block-length counts are returned for the caller's later region reads;
/// this stage does not allocate those regions.
///
/// # Arguments
///
/// * `reader` - cursor positioned at the stream's flags byte
/// * `data` - stream record whose groups are already computed
///
/// # Returns
///
/// The stream's sparse-index and block-length entry counts, with the
/// record's compression fields populated.
///
/// # Errors
///
/// Returns [`SyzygyError`] on structural sizes outside their bounds or a
/// malformed pairing tree.
fn read_sizes(
    reader: &mut Reader<'_>,
    data: &mut PairsData,
) -> Result<(usize, usize), SyzygyError> {
    data.flags = reader.u8()?;
    if data.is_single_value() {
        data.min_sym_len = reader.u8()?;
        data.blocks_num = 0;
        data.span = 0;
        return Ok((0, 0));
    }

    let table_size = data.group_idx[data
        .group_len
        .iter()
        .position(|len| *len == 0)
        .unwrap_or(TB_PIECES)];

    let block_size_log = reader.u8()?;
    if block_size_log > MAX_BLOCK_SIZE_LOG {
        return Err(SyzygyError::new("block size exponent out of range"));
    }
    data.block_size = 1usize << block_size_log;
    let span_log = reader.u8()?;
    if span_log > MAX_SPAN_LOG {
        return Err(SyzygyError::new("span exponent out of range"));
    }
    data.span = 1u64 << span_log;
    let sparse_count = usize::try_from(table_size.div_ceil(data.span))
        .map_err(|_| SyzygyError::new("sparse index exceeds address space"))?;
    let padding = reader.u8()?;
    data.blocks_num = reader.u32_le()?;
    let block_length_count = usize::try_from(data.blocks_num)
        .ok()
        .and_then(|count| count.checked_add(usize::from(padding)))
        .ok_or_else(|| SyzygyError::new("block count exceeds address space"))?;

    data.max_sym_len = reader.u8()?;
    data.min_sym_len = reader.u8()?;
    if data.max_sym_len < data.min_sym_len
        || data.max_sym_len > MAX_SYM_LEN
        || data.min_sym_len == 0
    {
        return Err(SyzygyError::new("Huffman code lengths out of range"));
    }
    let length_count = usize::from(data.max_sym_len - data.min_sym_len) + 1;
    let raw_lowest = reader.bytes(length_count * 2)?;
    data.lowest_sym = raw_lowest
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    data.base64 = build_base64(&data.lowest_sym, data.min_sym_len)?;

    let symbol_count = usize::from(reader.u16_le()?);
    if symbol_count > MAX_SYMBOLS {
        return Err(SyzygyError::new("symbol count out of range"));
    }
    let raw_tree = reader.bytes(symbol_count * 3)?;
    data.btree = raw_tree
        .chunks_exact(3)
        .map(|entry| LrEntry([entry[0], entry[1], entry[2]]))
        .collect();
    if symbol_count % 2 == 1 {
        reader.pos += 1;
    }
    data.symlen = build_symlen(&data.btree)?;

    Ok((sparse_count, block_length_count))
}
