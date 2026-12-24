//! Characterization of the table-header parser, `load_table`.
//!
//! The header is read in file order through one moving cursor, and every
//! offset and size check depends on what was read before it, so a change to
//! how the parser is structured must not change which tables it accepts, what
//! it parses them into, or which diagnostic a damaged one produces. These
//! tests pin all three over nine structured seeds (pawnless and pawn tables,
//! one- and two-sided, single-value and compressed, narrow and wide DTZ maps)
//! and a deterministic corruption sweep over them: every truncation, every
//! single-byte change in the header region, and seeded multi-bit mutants.
//! Material and group-order validation precede compression metadata parsing;
//! the resulting rejection precedence is included in the pinned sweeps.

use super::{mutated_table, one_block_kqvk_wdl, pad_table, single_value_kqvk_dtz, Sweep};
use super::{single_value_kqvk_wdl, DTZ_MAGIC, WDL_MAGIC};
use crate::syzygy::encode::EncodeTables;
use crate::syzygy::file::BoundedFile;
use crate::syzygy::pairs::{FLAG_MAPPED, FLAG_WIDE};
use crate::syzygy::table::{load_table, LoadedTable, TableKind, TableMeta};
use crate::syzygy::SyzygyError;
use janus_core::PieceKind;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Force the disk path even though this eight-stream table fits in memory.
#[test]
fn disk_header_load_has_bounded_read_count() {
    use crate::syzygy::file::HandlePool;
    use std::sync::Arc;
    let directory = super::Directory::new("kpvk-header");
    let path = directory.0.join("KPvK.rtbw");
    std::fs::write(&path, compressed_kpvk_wdl()).unwrap();
    let pool = Arc::new(HandlePool::default());
    let file = BoundedFile::open(&path.into(), 1, &pool, 0).unwrap();
    let meta = TableMeta::from_sides(&[PieceKind::Pawn], &[]);
    load_table(file, TableKind::Wdl, meta, &EncodeTables::new()).unwrap();
    assert_eq!(pool.read_count(), 1);
}

/// One structured table the sweeps start from.
struct Seed {
    /// Used for naming the seed in assertion messages.
    name: &'static str,
    /// Used for choosing the magic the parser expects.
    kind: TableKind,
    /// Used for the registration-time shape the parser checks the layout
    /// against.
    meta: TableMeta,
    /// Used for the undamaged table bytes.
    bytes: Vec<u8>,
}

/// Used for building a synthetic `KPvK` WDL table: pawn layout, four pawn
/// files, two stored sides, every stream single-valued.
fn single_value_kpvk_wdl() -> Vec<u8> {
    let mut bytes = WDL_MAGIC.to_vec();
    bytes.push(0x03); // Split layout with pawns.
    for _ in 0..4 {
        bytes.extend([0x00, 0x11, 0x66, 0xEE]); // Order nibbles, then WP, WK, BK.
    }
    bytes.push(0); // Even alignment before the size headers.
    for stream in 0..8u8 {
        bytes.extend([0x80, stream % 5]); // Single value, raw WDL 0..=4.
    }
    pad_table(bytes)
}

/// Used for building a synthetic `KPvKP` WDL table: a symmetric pawn layout
/// with pawns on both sides, one stored side, every stream single-valued.
fn single_value_kpvkp_wdl() -> Vec<u8> {
    let mut bytes = WDL_MAGIC.to_vec();
    bytes.push(0x02); // Unsplit layout with pawns.
    for _ in 0..4 {
        // Leading-group and second-pawn-group order nibbles, then WP, BP, WK, BK.
        bytes.extend([0x00, 0x01, 0x01, 0x09, 0x06, 0x0E]);
    }
    bytes.push(0); // Even alignment.
    for stream in 0..4u8 {
        bytes.extend([0x80, stream]);
    }
    pad_table(bytes)
}

/// Used for building a synthetic `KPvK` WDL table whose eight streams are all
/// compressed one-block streams, so the sparse-index, block-length and
/// data-block regions are read for every pawn file and both sides.
fn compressed_kpvk_wdl() -> Vec<u8> {
    let mut bytes = WDL_MAGIC.to_vec();
    bytes.push(0x03);
    for _ in 0..4 {
        bytes.extend([0x00, 0x11, 0x66, 0xEE]);
    }
    bytes.push(0);
    for _ in 0..8 {
        bytes.push(0x00); // Flags: compressed stream.
        bytes.push(6); // Block size 64.
        bytes.push(20); // Span 2^20: one sparse entry.
        bytes.push(0); // No block-length padding.
        bytes.extend(1u32.to_le_bytes()); // One block.
        bytes.push(1); // Maximum symbol length.
        bytes.push(1); // Minimum symbol length.
        bytes.extend(0u16.to_le_bytes()); // Lowest symbol of length one.
        bytes.extend(2u16.to_le_bytes()); // Two symbols.
        bytes.extend([2, 0xF0, 0xFF, 4, 0xF0, 0xFF]); // Leaves storing 2 and 4.
    }
    for stream in 0..8u16 {
        bytes.extend(0u32.to_le_bytes()); // Sparse entry: block zero.
        bytes.extend((stream * 8).to_le_bytes()); // ... at an offset per stream.
    }
    for _ in 0..8 {
        bytes.extend(7u16.to_le_bytes()); // Block lengths: eight values each.
    }
    while bytes.len() % 64 != 0 {
        bytes.push(0);
    }
    bytes.extend([0xA5; 8 * 64]); // Eight 64-byte data blocks.
    pad_table(bytes)
}

/// Used for building a synthetic mapped `KQvK` DTZ table whose value maps
/// carry entries for the first win, a draw-side and a loss outcome.
///
/// # Arguments
///
/// * `wide` - whether the maps hold 16-bit entries
///
/// # Returns
///
/// The padded table bytes.
fn mapped_kqvk_dtz(wide: bool) -> Vec<u8> {
    let mut bytes = DTZ_MAGIC.to_vec();
    bytes.extend([0x01, 0x00, 0x05, 0x06, 0x0E, 0x00]);
    bytes.extend([0x80 | FLAG_MAPPED | if wide { FLAG_WIDE } else { 0 }, 0]);
    let maps: [&[u16]; 4] = [&[7, 9], &[4], &[], &[8, 6, 5]];
    for values in maps {
        if wide {
            bytes.extend(u16::try_from(values.len()).unwrap().to_le_bytes());
            for value in values {
                bytes.extend(value.to_le_bytes());
            }
        } else {
            bytes.push(u8::try_from(values.len()).unwrap());
            bytes.extend(values.iter().map(|&value| u8::try_from(value).unwrap()));
        }
    }
    pad_table(bytes)
}

/// Used for the nine seeds every test below starts from.
fn seeds() -> Vec<Seed> {
    let queen_meta = TableMeta::from_sides(&[PieceKind::Queen], &[]);
    let lone_pawn_meta = TableMeta::from_sides(&[PieceKind::Pawn], &[]);
    let pawn_pair_meta = TableMeta::from_sides(&[PieceKind::Pawn], &[PieceKind::Pawn]);
    let block: Vec<u8> = (0..4096_u32)
        .map(|index| u8::try_from(index % 251).unwrap())
        .collect();
    vec![
        Seed {
            name: "kqvk wdl single 4,0",
            kind: TableKind::Wdl,
            meta: queen_meta,
            bytes: single_value_kqvk_wdl(4, 0),
        },
        Seed {
            name: "kqvk wdl single 2,3",
            kind: TableKind::Wdl,
            meta: queen_meta,
            bytes: single_value_kqvk_wdl(2, 3),
        },
        Seed {
            name: "kqvk wdl one block",
            kind: TableKind::Wdl,
            meta: queen_meta,
            bytes: one_block_kqvk_wdl(&block),
        },
        Seed {
            name: "kqvk dtz single",
            kind: TableKind::Dtz,
            meta: queen_meta,
            bytes: single_value_kqvk_dtz(),
        },
        Seed {
            name: "kqvk dtz mapped narrow",
            kind: TableKind::Dtz,
            meta: queen_meta,
            bytes: mapped_kqvk_dtz(false),
        },
        Seed {
            name: "kqvk dtz mapped wide",
            kind: TableKind::Dtz,
            meta: queen_meta,
            bytes: mapped_kqvk_dtz(true),
        },
        Seed {
            name: "kpvk wdl single",
            kind: TableKind::Wdl,
            meta: lone_pawn_meta,
            bytes: single_value_kpvk_wdl(),
        },
        Seed {
            name: "kpvk wdl compressed",
            kind: TableKind::Wdl,
            meta: lone_pawn_meta,
            bytes: compressed_kpvk_wdl(),
        },
        Seed {
            name: "kpvkp wdl single",
            kind: TableKind::Wdl,
            meta: pawn_pair_meta,
            bytes: single_value_kpvkp_wdl(),
        },
    ]
}

/// Used for running the parser over owned bytes.
///
/// # Arguments
///
/// * `bytes` - the whole table image
/// * `kind` - the table family expected
/// * `meta` - the registered material shape
///
/// # Returns
///
/// The parser's verdict.
fn load(bytes: Vec<u8>, kind: TableKind, meta: TableMeta) -> Result<LoadedTable, SyzygyError> {
    load_table(
        BoundedFile::from_bytes(bytes),
        kind,
        meta,
        &EncodeTables::new(),
    )
}

/// Used for rendering everything a parsed table exposes to the prober, so a
/// field the parser stopped filling shows as a different outcome.
///
/// # Arguments
///
/// * `table` - the parsed table
///
/// # Returns
///
/// One line of text covering the table's shape, value map and every stream.
fn fingerprint(table: &LoadedTable) -> String {
    let mut text = format!(
        "{:?} sides={} files={} len={} map={:?}",
        table.kind,
        table.sides,
        table.files,
        table.file.byte_len(),
        table.map
    );
    for pairs in &table.pairs {
        let read = |offset, buffer: &mut [u8]| table.file.read_exact_at(offset, buffer);
        let sparse: Vec<_> = (0..pairs.sparse_index.count)
            .map(|i| pairs.sparse_entry(i, read).unwrap())
            .collect();
        let lengths: Vec<_> = (0..pairs.block_length.count)
            .map(|i| pairs.block_length_at(i, read).unwrap())
            .collect();
        let tree: Vec<[u8; 3]> = pairs.btree.iter().map(|entry| entry.0).collect();
        // Writing to a String cannot fail.
        let _ = write!(
            text,
            " [flags={} min={} max={} blocks={} size={} span={} sparse={:?} lengths={:?} \
             base64={:?} lowest={:?} symlen={:?} tree={:?} pieces={:?} idx={:?} len={:?} \
             map_idx={:?} data={}]",
            pairs.flags,
            pairs.min_sym_len,
            pairs.max_sym_len,
            pairs.blocks_num,
            pairs.block_size,
            pairs.span,
            sparse,
            lengths,
            pairs.base64,
            pairs.lowest_sym,
            pairs.symlen,
            tree,
            pairs.pieces,
            pairs.group_idx,
            pairs.group_len,
            pairs.map_idx,
            pairs.data_offset
        );
    }
    text
}

/// Used for folding text into a running FNV-1a 64-bit hash.
///
/// # Arguments
///
/// * `hash` - the hash so far
/// * `text` - the text to fold in
///
/// # Returns
///
/// The updated hash.
fn fold(mut hash: u64, text: &str) -> u64 {
    for byte in text.bytes().chain(std::iter::once(0xFF)) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

/// Used for grouping diagnostics that differ only in the offsets and lengths
/// they quote, such as the bounded file's read-past-end message.
///
/// # Arguments
///
/// * `message` - a diagnostic
///
/// # Returns
///
/// The message with every run of ASCII digits replaced by one `#`.
fn collapse_digits(message: &str) -> String {
    let mut collapsed = String::with_capacity(message.len());
    let mut in_digits = false;
    for character in message.chars() {
        if character.is_ascii_digit() {
            if !in_digits {
                collapsed.push('#');
            }
            in_digits = true;
        } else {
            collapsed.push(character);
            in_digits = false;
        }
    }
    collapsed
}

/// Every verdict of one sweep, in order.
struct Tally {
    /// Used for counting the loads performed.
    total: u32,
    /// Used for counting the loads that parsed.
    parsed: u32,
    /// Used for counting each rejection diagnostic, with the numbers it
    /// quotes collapsed; the exact text is in `chain`.
    rejected: BTreeMap<String, u32>,
    /// Used for chaining every verdict, in order, into one hash.
    chain: u64,
}

impl Tally {
    /// Used for starting an empty tally.
    fn new() -> Self {
        Self {
            total: 0,
            parsed: 0,
            rejected: BTreeMap::new(),
            chain: 0xCBF2_9CE4_8422_2325,
        }
    }

    /// Used for recording one verdict.
    ///
    /// # Arguments
    ///
    /// * `result` - what the parser returned
    fn record(&mut self, result: &Result<LoadedTable, SyzygyError>) {
        self.total += 1;
        match result {
            Ok(table) => {
                self.parsed += 1;
                self.chain = fold(self.chain, &format!("ok {}", fingerprint(table)));
            }
            Err(error) => {
                let message = error.to_string();
                self.chain = fold(self.chain, &format!("err {message}"));
                *self.rejected.entry(collapse_digits(&message)).or_insert(0) += 1;
            }
        }
    }

    /// Used for rendering the tally as the text the tests pin.
    fn render(&self) -> String {
        let mut text = format!(
            "loads={} parsed={} chain={:016x}\n",
            self.total, self.parsed, self.chain
        );
        for (message, count) in &self.rejected {
            // Writing to a String cannot fail.
            let _ = writeln!(text, "{count:6} {message}");
        }
        text
    }
}

/// Used for loading every seed unchanged under every kind and shape, so the
/// magic, layout-bit and group checks each see a table that is wrong for them.
fn cross_loads() -> Tally {
    let metas = [
        TableMeta::from_sides(&[PieceKind::Queen], &[]),
        TableMeta::from_sides(&[PieceKind::Pawn], &[]),
        TableMeta::from_sides(&[PieceKind::Pawn], &[PieceKind::Pawn]),
        TableMeta::from_sides(&[PieceKind::Rook], &[PieceKind::Rook]),
    ];
    let mut tally = Tally::new();
    for seed in seeds() {
        for kind in [TableKind::Wdl, TableKind::Dtz] {
            for meta in metas {
                tally.record(&load(seed.bytes.clone(), kind, meta));
            }
        }
    }
    tally
}

/// Used for loading every prefix of every seed, raw and padded back to the
/// `64k + 16` length so parsing gets past the length check.
fn truncations() -> Tally {
    let mut tally = Tally::new();
    for seed in seeds() {
        for cut in 0..=seed.bytes.len() {
            let prefix = seed.bytes[..cut].to_vec();
            tally.record(&load(prefix.clone(), seed.kind, seed.meta));
            tally.record(&load(pad_table(prefix), seed.kind, seed.meta));
        }
    }
    tally
}

/// Used for changing each of the first 260 bytes of every seed four ways and
/// loading the result.
fn byte_changes() -> Tally {
    let mut tally = Tally::new();
    for seed in seeds() {
        for at in 0..seed.bytes.len().min(260) {
            for mask in [0x01, 0x10, 0x80, 0xFF] {
                let mut bytes = seed.bytes.clone();
                bytes[at] ^= mask;
                tally.record(&load(bytes, seed.kind, seed.meta));
            }
        }
    }
    tally
}

/// Used for loading 6,000 seeded multi-bit and cut mutants.
fn mutants() -> Tally {
    let mut sweep = Sweep(0x5441_424C_4548_4452);
    let seeds = seeds();
    let mut tally = Tally::new();
    for _ in 0..6_000 {
        let seed = &seeds[sweep.below(seeds.len())];
        let bytes = mutated_table(&mut sweep, &seed.bytes);
        tally.record(&load(bytes, seed.kind, seed.meta));
    }
    tally
}

/// Used for proving every unchanged seed parses under its own kind and shape,
/// so each sweep below starts from a table the parser accepts.
#[test]
fn every_seed_parses_unchanged() {
    for seed in seeds() {
        let table = load(seed.bytes.clone(), seed.kind, seed.meta)
            .unwrap_or_else(|error| panic!("{}: {error}", seed.name));
        assert_eq!(table.kind, seed.kind, "{}", seed.name);
        assert_eq!(
            table.material_key, seed.meta.material_keys[0],
            "{}",
            seed.name
        );
    }
}

#[test]
fn cross_material_file_is_rejected() {
    let meta = TableMeta::from_sides(&[PieceKind::Rook], &[]);
    for (bytes, kind) in [
        (single_value_kqvk_wdl(4, 0), TableKind::Wdl),
        (single_value_kqvk_dtz(), TableKind::Dtz),
    ] {
        let error = load(bytes, kind, meta)
            .err()
            .expect("KQvK file accepted as KRvK");
        assert_eq!(error.to_string(), "table pieces contradict material");
    }
}

#[test]
fn conflicting_piece_count_is_rejected() {
    let meta = TableMeta::from_sides(&[PieceKind::Queen], &[]);
    let mut bytes = single_value_kqvk_wdl(4, 0);
    for count in [0, 3] {
        bytes[4] = (count << 4) | 0x01;
        assert!(load(bytes.clone(), TableKind::Wdl, meta).is_ok());
    }
    bytes[4] = 0x41;
    let error = load(bytes, TableKind::Wdl, meta)
        .err()
        .expect("four-man layout accepted as KQvK");
    assert_eq!(error.to_string(), "table piece count contradicts material");
}

#[test]
fn material_is_checked_in_each_pawn_file_and_side() {
    let meta = TableMeta::from_sides(&[PieceKind::Pawn], &[]);
    for file in 0..4 {
        for side in 0..2 {
            let mut bytes = single_value_kpvk_wdl();
            let first_piece = 6 + file * 4;
            // Replace the pawn with a knight while preserving the header layout.
            bytes[first_piece] ^= 0x03 << (side * 4);
            let error = load(bytes, TableKind::Wdl, meta)
                .err()
                .unwrap_or_else(|| panic!("wrong material accepted in file {file} side {side}"));
            assert_eq!(error.to_string(), "table pieces contradict material");
        }
    }
}

#[test]
fn a_file_can_store_color_swapped_material() {
    let meta = TableMeta::from_sides(&[PieceKind::Queen], &[]);
    let mut bytes = single_value_kqvk_wdl(4, 0);
    for byte in &mut bytes[6..9] {
        *byte ^= 0x88;
    }
    let table = load(bytes, TableKind::Wdl, meta).unwrap();
    assert_eq!(table.material_key, meta.material_keys[1]);
    assert_eq!(&table.pairs[0].pieces[..3], &[13, 14, 6]);
    assert_eq!(&table.pairs[1].pieces[..3], &[13, 14, 6]);
}

#[test]
fn streams_must_agree_on_material_colors() {
    let meta = TableMeta::from_sides(&[PieceKind::Queen], &[]);
    let mut bytes = single_value_kqvk_wdl(4, 0);
    for byte in &mut bytes[6..9] {
        *byte ^= 0x80;
    }
    let error = load(bytes, TableKind::Wdl, meta)
        .err()
        .expect("WDL streams with different orientations accepted");
    assert_eq!(
        error.to_string(),
        "table streams disagree on material colors"
    );
}

#[test]
fn pawn_files_must_agree_on_which_color_leads() {
    let meta = TableMeta::from_sides(&[PieceKind::Pawn], &[PieceKind::Pawn]);
    let mut bytes = single_value_kpvkp_wdl();
    // Let black lead for one pawn file. Both files still list the same pieces.
    bytes.swap(13, 14);
    let error = load(bytes, TableKind::Wdl, meta)
        .err()
        .expect("different leading colors accepted in the same file");
    assert_eq!(error.to_string(), "table leading pawn is inconsistent");
}

/// Used for verifying that every stored side and pawn file places its leading group;
/// a second pawn group must occupy a different, existing ordinal.
#[test]
fn inconsistent_group_orders_are_rejected() {
    for seed in seeds() {
        let files = if seed.meta.has_pawns { 4 } else { 1 };
        let sides = if seed.kind == TableKind::Wdl && !seed.meta.symmetric {
            2
        } else {
            1
        };
        let both_pawns = seed.meta.pawn_count[1] > 0;
        let stride = usize::from(seed.meta.piece_count) + 1 + usize::from(both_pawns);
        for file in 0..files {
            for side in 0..sides {
                let order_at = 5 + file * stride;
                let shift = side * 4;
                let mut bytes = seed.bytes.clone();
                bytes[order_at] |= 0x0F << shift;
                let error = load(bytes, seed.kind, seed.meta).err().unwrap_or_else(|| {
                    panic!(
                        "{} file {file} side {side}: missing leading group accepted",
                        seed.name
                    )
                });
                assert_eq!(error.to_string(), "group order nibbles are inconsistent");
                if both_pawns {
                    for second_order in [0, 0x0F] {
                        let mut bytes = seed.bytes.clone();
                        bytes[order_at + 1] = second_order;
                        let error = load(bytes, seed.kind, seed.meta).err().unwrap_or_else(|| {
                            panic!(
                                "{} file {file}: invalid second pawn group accepted",
                                seed.name
                            )
                        });
                        assert_eq!(error.to_string(), "group order nibbles are inconsistent");
                    }
                }
            }
        }
    }
}

/// Used for verifying that either pawn group may lead the multiplier chain when their
/// ordinals are distinct; validation must preserve this supported header ordering.
#[test]
fn pawn_groups_can_exchange_order() {
    let mut bytes = single_value_kpvkp_wdl();
    for file in 0..4 {
        bytes[5 + file * 6] = 1;
        bytes[6 + file * 6] = 0;
    }
    let meta = TableMeta::from_sides(&[PieceKind::Pawn], &[PieceKind::Pawn]);
    let table = load(bytes, TableKind::Wdl, meta).unwrap();
    for pairs in &table.pairs {
        assert_eq!(pairs.group_idx[1], 1);
        assert_eq!(pairs.group_idx[0], 47);
    }
}

/// Used for pinning the stream layout of the compressed pawn seed: four pawn
/// files by two sides, each stream with its own sparse index, block length and
/// 64-byte-aligned data block, laid out one after another.
#[test]
fn compressed_pawn_table_locates_every_stream() {
    let table = load(
        compressed_kpvk_wdl(),
        TableKind::Wdl,
        TableMeta::from_sides(&[PieceKind::Pawn], &[]),
    )
    .unwrap();
    assert_eq!((table.files, table.sides, table.pairs.len()), (4, 2, 8));
    let first = table.pairs[0].data_offset;
    assert_eq!(first % 64, 0);
    for (stream, pairs) in (0_u16..).zip(&table.pairs) {
        let context = format!("stream {stream}");
        let offset = first + 64 * u64::from(stream);
        assert_eq!(pairs.data_offset, offset, "{context}");
        let read = |offset, buffer: &mut [u8]| table.file.read_exact_at(offset, buffer);
        assert_eq!(pairs.sparse_index.count, 1);
        assert_eq!(
            pairs.sparse_entry(0, read).unwrap(),
            (0, stream * 8),
            "{context}"
        );
        assert_eq!(pairs.block_length.count, 1);
        assert_eq!(pairs.block_length_at(0, read).unwrap(), 7, "{context}");
    }
}

/// Used for comparing a sweep's rendered tally with its pinned lines.
///
/// # Arguments
///
/// * `tally` - the sweep just run
/// * `pinned` - recorded verdicts, including intentional admission corrections
fn assert_pinned(tally: &Tally, pinned: &[&str]) {
    let rendered = tally.render();
    let lines: Vec<&str> = rendered.lines().collect();
    assert_eq!(lines, pinned);
}

/// Used for refusing a wide DTZ value map whose later outcome sequences start
/// past what a 16-bit index can address: the first two outcomes hold 40,000
/// entries each, so the third sequence starts at index 80,003.
#[test]
fn wide_dtz_map_index_past_sixteen_bits_is_rejected() {
    let mut bytes = DTZ_MAGIC.to_vec();
    bytes.extend([0x01, 0x00, 0x05, 0x06, 0x0E, 0x00]);
    bytes.extend([0x80 | FLAG_MAPPED | FLAG_WIDE, 0]);
    for count in [40_000_u16, 40_000, 0, 0] {
        bytes.extend(count.to_le_bytes());
        bytes.extend(vec![0; usize::from(count) * 2]);
    }
    let meta = TableMeta::from_sides(&[PieceKind::Queen], &[]);
    let error = load(pad_table(bytes), TableKind::Dtz, meta).err().unwrap();
    assert_eq!(error.to_string(), "DTZ map index exceeds 16 bits");
}

/// Used for pinning the outcome of loading each seed under every kind and shape.
#[test]
fn cross_kind_and_shape_loads_are_pinned() {
    assert_pinned(&cross_loads(), PINNED_CROSS);
}

/// Used for pinning the outcome of loading every prefix of every seed.
#[test]
fn truncated_headers_are_pinned() {
    assert_pinned(&truncations(), PINNED_TRUNCATIONS);
}

/// Used for pinning the outcome of changing each header byte of every seed.
#[test]
fn changed_header_bytes_are_pinned() {
    assert_pinned(&byte_changes(), PINNED_BYTE_CHANGES);
}

/// Used for pinning the outcome of the seeded multi-bit mutants.
#[test]
fn seeded_mutants_are_pinned() {
    assert_pinned(&mutants(), PINNED_MUTANTS);
}

/// Used for the pinned outcome of `cross_loads`.
const PINNED_CROSS: &[&str] = &[
    "loads=72 parsed=9 chain=b3264a16b5b3414a",
    "    36 table magic mismatch",
    "    18 table pawn layout contradicts material",
    "     9 table split layout contradicts material",
];

/// Used for the pinned outcome of `truncations`.
const PINNED_TRUNCATIONS: &[&str] = &[
    "loads=11058 parsed=369 chain=ecc7ebf8f5a9e6e4",
    "   130 Huffman code lengths out of range",
    "    33 pairing tree child out of range",
    "    16 pairing tree contains a cycle",
    "  4680 table data region exceeds file length",
    "  5436 table length is not #k+# bytes",
    "    36 table magic mismatch",
    "     3 table pawn layout contradicts material",
    "    66 table pieces contradict material",
    "   283 table read of # bytes at offset # exceeds file length #",
    "     6 table split layout contradicts material",
];

/// Used for the pinned outcome of `byte_changes`.
const PINNED_BYTE_CHANGES: &[&str] = &[
    "loads=3552 parsed=2559 chain=59763543ae6008be",
    "    89 Huffman code lengths out of range",
    "    27 block size exponent out of range",
    "     9 canonical code boundaries underflow",
    "    50 group order nibbles are inconsistent",
    "   154 pairing tree child out of range",
    "    42 span exponent out of range",
    "    27 symbol count out of range",
    "    71 table data region exceeds file length",
    "   144 table magic mismatch",
    "     9 table pawn layout contradicts material",
    "    18 table piece count contradicts material",
    "   171 table pieces contradict material",
    "   162 table read of # bytes at offset # exceeds file length #",
    "     9 table split layout contradicts material",
    "    11 table streams disagree on material colors",
];

/// Used for the pinned outcome of `mutants`.
const PINNED_MUTANTS: &[&str] = &[
    "loads=6000 parsed=1845 chain=ae7171afd217a182",
    "   158 Huffman code lengths out of range",
    "    15 block size exponent out of range",
    "     9 canonical code boundaries underflow",
    "   107 group order nibbles are inconsistent",
    "    82 pairing tree child out of range",
    "     7 pairing tree contains a cycle",
    "    16 span exponent out of range",
    "    10 symbol count out of range",
    "   453 table data region exceeds file length",
    "  1012 table length is not #k+# bytes",
    "  1008 table magic mismatch",
    "    29 table pawn layout contradicts material",
    "    69 table piece count contradicts material",
    "   708 table pieces contradict material",
    "   355 table read of # bytes at offset # exceeds file length #",
    "    98 table split layout contradicts material",
    "    19 table streams disagree on material colors",
];
