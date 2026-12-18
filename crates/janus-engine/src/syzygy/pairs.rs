//! RE-Pair plus canonical-Huffman decoding of tablebase values.
//!
//! Tablebase values are compressed in two layers: Recursive Pairing maps
//! runs of values onto a binary tree of symbols, and a canonical Huffman
//! code stores the resulting symbol stream in fixed-size blocks. This
//! module owns the per-table decoding metadata ([`PairsData`]) and the
//! decoder itself; block bytes are supplied by the caller so that cache
//! policy stays outside the decoding layer. All loops are explicitly
//! bounded so corrupt data yields a [`SyzygyError`] rather than divergence.

// Bytes from table files and the helper process are untrusted: parse errors
// are `Err`, never a panic. Tests keep their unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use super::{SyzygyError, TB_PIECES};

/// Used for flagging the stored side to move (DTZ tables only).
pub(crate) const FLAG_STM: u8 = 1;
/// Used for flagging that DTZ values pass through an explicit value map.
pub(crate) const FLAG_MAPPED: u8 = 2;
/// Used for flagging that DTZ win values are stored in plies rather than moves.
pub(crate) const FLAG_WIN_PLIES: u8 = 4;
/// Used for flagging that DTZ loss values are stored in plies rather than moves.
pub(crate) const FLAG_LOSS_PLIES: u8 = 8;
/// Used for flagging that the DTZ value map holds 16-bit entries.
pub(crate) const FLAG_WIDE: u8 = 16;
/// Used for flagging that every position of this table stores one identical value.
pub(crate) const FLAG_SINGLE_VALUE: u8 = 128;

/// One three-byte Recursive Pairing tree entry.
///
/// Twelve bits name the left child symbol and twelve bits the right child;
/// a right child of `0xFFF` marks a leaf whose left field stores the value.
#[derive(Clone, Copy)]
pub(crate) struct LrEntry(pub(crate) [u8; 3]);

impl LrEntry {
    /// Used for extracting the left child symbol or leaf value.
    ///
    /// # Returns
    ///
    /// The low twelve bits of the packed entry.
    pub(crate) fn left(self) -> u16 {
        (u16::from(self.0[1] & 0x0F) << 8) | u16::from(self.0[0])
    }

    /// Used for extracting the right child symbol.
    ///
    /// # Returns
    ///
    /// The high twelve bits of the packed entry; `0xFFF` marks a leaf.
    pub(crate) fn right(self) -> u16 {
        (u16::from(self.0[2]) << 4) | u16::from(self.0[1] >> 4)
    }
}

/// Validated file region of fixed-width entries.
#[derive(Default)]
pub(super) struct IndexRegion {
    pub(super) start: u64,
    pub(super) count: usize,
}

impl IndexRegion {
    /// Returns the file offset only for a complete entry inside the region.
    fn offset<const WIDTH: usize>(&self, index: usize) -> Option<u64> {
        if index >= self.count {
            return None;
        }
        self.start.checked_add(index.checked_mul(WIDTH)? as u64)
    }
}

/// Owned decoding metadata for one (side, pawn-file) sub-table.
///
/// Mirrors the on-disk header of one compressed stream: the canonical
/// Huffman shape (`base64`, `lowest_sym`, symbol lengths), the Recursive
/// Pairing tree, the sparse block index, and the piece grouping used by the
/// position encoder. Populated once at table load and immutable afterwards.
/// The default is an unpopulated record with empty vectors and zeroed
/// scalars and arrays; header parsing must populate it before probing.
#[derive(Default)]
pub(crate) struct PairsData {
    /// Used for storing the sub-table flag byte (`FLAG_*`).
    pub(crate) flags: u8,
    /// Used for storing the shortest Huffman code length in bits; for
    /// single-value tables this field stores the value itself.
    pub(crate) min_sym_len: u8,
    /// Used for storing the longest Huffman code length in bits.
    pub(crate) max_sym_len: u8,
    /// Used for counting the compressed blocks of this sub-table.
    pub(crate) blocks_num: u32,
    /// Used for sizing each compressed block in bytes.
    pub(crate) block_size: usize,
    /// Used for spacing the sparse index: one entry per `span` values.
    pub(crate) span: u64,
    /// Used for jumping near a value index: `(block, offset)` pairs.
    pub(super) sparse_index: IndexRegion,
    /// Used for storing the number of values (minus one) in each block.
    pub(super) block_length: IndexRegion,
    /// Used for storing the 64-bit padded lowest code of each length.
    pub(crate) base64: Vec<u64>,
    /// Used for storing the lowest symbol of each code length.
    pub(crate) lowest_sym: Vec<u16>,
    /// Used for storing the number of values (minus one) each symbol
    /// expands to.
    pub(crate) symlen: Vec<u8>,
    /// Used for storing the Recursive Pairing expansion tree.
    pub(crate) btree: Vec<LrEntry>,
    /// Used for storing the table's piece sequence in on-disk nibble
    /// encoding (type in bits `0..3`, color in bit `3`).
    pub(crate) pieces: [u8; TB_PIECES],
    /// Used for storing each encoding group's index multiplier.
    pub(crate) group_idx: [u64; TB_PIECES + 1],
    /// Used for storing each encoding group's piece count, zero terminated.
    pub(crate) group_len: [u8; TB_PIECES + 1],
    /// Used for locating the four per-outcome DTZ map sequences.
    pub(crate) map_idx: [u16; 4],
    /// Used for locating the first compressed block in the file.
    pub(crate) data_offset: u64,
}

impl PairsData {
    /// Used for testing whether every position stores one identical value.
    ///
    /// # Returns
    ///
    /// `true` when the single-value flag is set.
    pub(crate) fn is_single_value(&self) -> bool {
        self.flags & FLAG_SINGLE_VALUE != 0
    }

    /// Used for locating the block and in-block offset of a value index.
    ///
    /// Starts from the sparse index entry nearest the requested index and
    /// walks the per-block value counts to the exact block.
    ///
    /// # Arguments
    ///
    /// * `idx` - position index produced by the position encoder
    /// * `read` - bounded reader for sparse-index and block-length entries
    ///
    /// # Returns
    ///
    /// The block number and the value offset inside that block.
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] when the sparse index or block lengths are
    /// inconsistent with the requested index.
    pub(super) fn locate(
        &self,
        idx: u64,
        mut read: impl FnMut(u64, &mut [u8]) -> Result<(), SyzygyError>,
    ) -> Result<(u32, u32), SyzygyError> {
        if self.span == 0 {
            return Err(SyzygyError::new("zero span in pairs data"));
        }
        let sparse = usize::try_from(idx / self.span)
            .map_err(|_| SyzygyError::new("sparse index exceeds address space"))?;
        let (block, offset) = self.sparse_entry(sparse, &mut read)?;
        let mut block = i64::from(block);
        // Signed distance from the sparse entry's reference value index.
        let in_span = i64::try_from(idx % self.span)
            .map_err(|_| SyzygyError::new("span residue exceeds i64"))?;
        let half_span =
            i64::try_from(self.span / 2).map_err(|_| SyzygyError::new("span exceeds i64"))?;
        let mut offset = i64::from(offset) + in_span - half_span;

        // Walk backward or forward until the offset lies inside the block.
        // Each step consumes at least one value, so the walk is bounded by
        // the number of blocks.
        loop {
            if offset < 0 {
                block -= 1;
                let length = self.block_value_count(block, &mut read)?;
                offset += length;
            } else {
                let length = self.block_value_count(block, &mut read)?;
                if offset >= length {
                    offset -= length;
                    block += 1;
                } else {
                    break;
                }
            }
        }
        let block =
            u32::try_from(block).map_err(|_| SyzygyError::new("block walk left the table"))?;
        let offset =
            u32::try_from(offset).map_err(|_| SyzygyError::new("negative block offset"))?;
        Ok((block, offset))
    }

    /// Reads the nearest block and offset entry from its six on-disk bytes.
    pub(super) fn sparse_entry(
        &self,
        index: usize,
        read: impl FnOnce(u64, &mut [u8]) -> Result<(), SyzygyError>,
    ) -> Result<(u32, u16), SyzygyError> {
        let offset = self
            .sparse_index
            .offset::<6>(index)
            .ok_or_else(|| SyzygyError::new("sparse index out of range"))?;
        let mut bytes = [0; 6];
        read(offset, &mut bytes)?;
        let [block_lo, block_mid_lo, block_mid_hi, block_hi, offset_lo, offset_hi] = bytes;
        Ok((
            u32::from_le_bytes([block_lo, block_mid_lo, block_mid_hi, block_hi]),
            u16::from_le_bytes([offset_lo, offset_hi]),
        ))
    }

    /// Reads the stored value count minus one for a compressed or padding block.
    pub(super) fn block_length_at(
        &self,
        index: usize,
        read: impl FnOnce(u64, &mut [u8]) -> Result<(), SyzygyError>,
    ) -> Result<u16, SyzygyError> {
        let offset = self
            .block_length
            .offset::<2>(index)
            .ok_or_else(|| SyzygyError::new("block walk ran past the last block"))?;
        let mut bytes = [0; 2];
        read(offset, &mut bytes)?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn block_value_count(
        &self,
        block: i64,
        read: impl FnOnce(u64, &mut [u8]) -> Result<(), SyzygyError>,
    ) -> Result<i64, SyzygyError> {
        let index =
            usize::try_from(block).map_err(|_| SyzygyError::new("block walk went below zero"))?;
        Ok(i64::from(self.block_length_at(index, read)?) + 1)
    }

    /// Used for decoding the value at a given offset inside one block.
    ///
    /// Reads the canonical Huffman stream big-endian from the start of the
    /// block, skips whole symbols until the requested offset falls inside
    /// one, and then expands that symbol through the Recursive Pairing tree
    /// down to the stored leaf value.
    ///
    /// # Arguments
    ///
    /// * `block` - raw bytes of exactly one compressed block
    /// * `offset` - value offset inside the block from [`Self::locate`]
    ///
    /// # Returns
    ///
    /// The decoded raw value (a WDL code or an unmapped DTZ value).
    ///
    /// # Errors
    ///
    /// Returns [`SyzygyError`] when the stream is exhausted, inconsistent
    /// with the declared Huffman shape, or yields an unrepresentable symbol.
    pub(crate) fn decode(&self, block: &[u8], offset: u32) -> Result<u16, SyzygyError> {
        let mut offset = i64::from(offset);
        let mut position = 0usize;
        let mut buffer = u64::from_be_bytes(read_block_word(block, &mut position)?);
        let mut buffer_bits = 64i32;
        let min_len = u32::from(self.min_sym_len);

        // Skip whole symbols until `offset` falls inside the next one. Each
        // iteration consumes at least one stream bit, so the loop is bounded
        // by the bit length of the block.
        let max_iterations = block.len().saturating_mul(8) + 64;
        let mut symbol = 0u16;
        let mut found = false;
        for _ in 0..=max_iterations {
            let mut len = 0usize;
            while len < self.base64.len() && buffer < self.base64[len] {
                len += 1;
            }
            let shift = 64u32
                .checked_sub(u32::try_from(len).map_err(|_| SyzygyError::new("length overflow"))?)
                .and_then(|value| value.checked_sub(min_len))
                .filter(|value| *value < 64 && len < self.base64.len())
                .ok_or_else(|| SyzygyError::new("symbol length exceeds Huffman table"))?;
            let consumed = i32::try_from(len).map_err(|_| SyzygyError::new("length overflow"))?
                + i32::from(self.min_sym_len);
            if consumed > buffer_bits {
                return Err(SyzygyError::new("block stream exhausted"));
            }
            symbol = u16::try_from((buffer.wrapping_sub(self.base64[len])) >> shift)
                .map_err(|_| SyzygyError::new("decoded symbol exceeds 16 bits"))?;
            symbol = symbol
                .checked_add(
                    *self
                        .lowest_sym
                        .get(len)
                        .ok_or_else(|| SyzygyError::new("lowest-symbol table too short"))?,
                )
                .ok_or_else(|| SyzygyError::new("decoded symbol exceeds 16 bits"))?;
            let expansion = i64::from(
                *self
                    .symlen
                    .get(usize::from(symbol))
                    .ok_or_else(|| SyzygyError::new("symbol outside symlen table"))?,
            ) + 1;
            if offset < expansion {
                found = true;
                break;
            }
            offset -= expansion;
            buffer <<= consumed;
            buffer_bits -= consumed;
            // The last word may still contain the requested symbol. Refilling
            // beyond the block rejects valid tail values; the bit-count check
            // above separately refuses a symbol whose bits are unavailable.
            if buffer_bits <= 32 && position < block.len() {
                buffer_bits += 32;
                let refill = u32::from_be_bytes(read_block_word(block, &mut position)?);
                let held = u32::try_from(buffer_bits)
                    .map_err(|_| SyzygyError::new("bit buffer underflows"))?;
                buffer |= u64::from(refill) << (64 - held);
            }
        }
        if !found {
            return Err(SyzygyError::new("block ended before the requested value"));
        }

        // Expand the symbol down the pairing tree; each step strictly
        // reduces the symbol's expansion count, so the walk is bounded.
        for _ in 0..=usize::from(u8::MAX) + 1 {
            let entry = *self
                .btree
                .get(usize::from(symbol))
                .ok_or_else(|| SyzygyError::new("symbol outside pairing tree"))?;
            if self.symlen[usize::from(symbol)] == 0 {
                return Ok(entry.left());
            }
            let left = entry.left();
            let left_expansion = i64::from(
                *self
                    .symlen
                    .get(usize::from(left))
                    .ok_or_else(|| SyzygyError::new("left child outside symlen table"))?,
            ) + 1;
            if offset < left_expansion {
                symbol = left;
            } else {
                offset -= left_expansion;
                symbol = entry.right();
            }
        }
        Err(SyzygyError::new("pairing tree walk did not terminate"))
    }
}

/// Used for copying one fixed-width word from a compressed block without advancing on error.
///
/// The decoder chooses the word width through its integer conversion. Bounds
/// are checked against the remaining slice before advancing the byte cursor.
///
/// # Arguments
///
/// * `block` - raw block bytes
/// * `position` - stream cursor, advanced by `N` on success
///
/// # Returns
///
/// The next `N` bytes in on-disk order.
///
/// # Errors
///
/// Returns [`SyzygyError`] when the cursor is outside the block or fewer
/// than `N` bytes remain.
fn read_block_word<const N: usize>(
    block: &[u8],
    position: &mut usize,
) -> Result<[u8; N], SyzygyError> {
    let bytes = block
        .get(*position..)
        .and_then(|remaining| remaining.get(..N))
        .ok_or_else(|| SyzygyError::new("block stream exhausted"))?;
    let mut word = [0; N];
    word.copy_from_slice(bytes);
    *position += N;
    Ok(word)
}

/// Used for computing the padded canonical-code boundaries per code length.
///
/// Rebuilds the `base64` table from the per-length lowest symbols: shorter
/// codes receive numerically higher 64-bit padded boundaries, so the decoder
/// can find a code's length by comparing the padded stream against the
/// boundaries in ascending length order.
///
/// # Arguments
///
/// * `lowest_sym` - lowest symbol per code length, shortest first
/// * `min_sym_len` - length in bits of the shortest code
///
/// # Returns
///
/// One padded boundary per code length.
///
/// # Errors
///
/// Returns [`SyzygyError`] when the declared lengths cannot form a
/// canonical code or padding would discard nonzero boundary bits.
pub(crate) fn build_base64(lowest_sym: &[u16], min_sym_len: u8) -> Result<Vec<u64>, SyzygyError> {
    let mut base64 = vec![0u64; lowest_sym.len()];
    if base64.is_empty() {
        return Ok(base64);
    }
    for i in (0..base64.len().saturating_sub(1)).rev() {
        let sum = base64[i + 1]
            .checked_add(u64::from(lowest_sym[i]))
            .and_then(|value| value.checked_sub(u64::from(lowest_sym[i + 1])))
            .ok_or_else(|| SyzygyError::new("canonical code boundaries underflow"))?;
        base64[i] = sum / 2;
        if base64[i].checked_mul(2).map_or(true, |x| x < base64[i + 1]) {
            return Err(SyzygyError::new("canonical code boundaries not monotone"));
        }
    }
    for (i, boundary) in base64.iter_mut().enumerate() {
        let shift = 64u32
            .checked_sub(u32::try_from(i).map_err(|_| SyzygyError::new("code length overflow"))?)
            .and_then(|value| value.checked_sub(u32::from(min_sym_len)))
            .ok_or_else(|| SyzygyError::new("code length exceeds 64 bits"))?;
        if shift >= 64 {
            return Err(SyzygyError::new("code length underflows the pad"));
        }
        if *boundary > (u64::MAX >> shift) {
            return Err(SyzygyError::new("canonical code boundary exceeds 64 bits"));
        }
        *boundary <<= shift;
    }
    Ok(base64)
}

/// Used for computing every symbol's expansion count iteratively.
///
/// Walks the Recursive Pairing graph in postorder with one reusable stack,
/// so disconnected roots share scratch capacity and hostile trees cannot
/// overflow the call stack. Completed symbols retain their expansion counts
/// for shared children; cycles and out-of-range children surface as errors.
///
/// # Arguments
///
/// * `btree` - packed pairing-tree entries, one per symbol
///
/// # Returns
///
/// The number of values (minus one) each symbol expands to.
///
/// # Errors
///
/// Returns [`SyzygyError`] on child indices outside the tree, on cyclic
/// trees, or when an expansion count exceeds 255.
pub(crate) fn build_symlen(btree: &[LrEntry]) -> Result<Vec<u8>, SyzygyError> {
    let count = btree.len();
    let mut symlen = vec![0u8; count];
    let mut state = vec![WalkState::Unvisited; count];
    let mut stack = Vec::new();

    for root in 0..count {
        if state[root] != WalkState::Unvisited {
            continue;
        }
        stack.push(root);
        while let Some(symbol) = stack.pop() {
            match state[symbol] {
                WalkState::Done => {}
                WalkState::InProgress => {
                    // Both children resolved; combine them.
                    let entry = btree[symbol];
                    let left = usize::from(entry.left());
                    let right = usize::from(entry.right());
                    let combined = u16::from(symlen[left]) + u16::from(symlen[right]) + 1;
                    symlen[symbol] = u8::try_from(combined)
                        .map_err(|_| SyzygyError::new("symbol expansion exceeds 255"))?;
                    state[symbol] = WalkState::Done;
                }
                WalkState::Unvisited => {
                    let entry = btree[symbol];
                    if entry.right() == 0x0FFF {
                        symlen[symbol] = 0;
                        state[symbol] = WalkState::Done;
                        continue;
                    }
                    let left = usize::from(entry.left());
                    let right = usize::from(entry.right());
                    if left >= count || right >= count {
                        return Err(SyzygyError::new("pairing tree child out of range"));
                    }
                    state[symbol] = WalkState::InProgress;
                    stack.push(symbol);
                    for child in [left, right] {
                        match state[child] {
                            WalkState::Unvisited => stack.push(child),
                            WalkState::InProgress => {
                                return Err(SyzygyError::new("pairing tree contains a cycle"));
                            }
                            WalkState::Done => {}
                        }
                    }
                }
            }
        }
    }
    Ok(symlen)
}

/// Traversal state of one symbol during the iterative expansion walk.
#[derive(Clone, Copy, Eq, PartialEq)]
enum WalkState {
    /// Used for marking symbols not yet reached.
    Unvisited,
    /// Used for marking symbols whose children are being resolved; seeing
    /// one as a child again proves a cycle.
    InProgress,
    /// Used for marking symbols with a final expansion count.
    Done,
}
