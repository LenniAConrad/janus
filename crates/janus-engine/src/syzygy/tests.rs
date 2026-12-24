//! Unit tests for the Syzygy prober.
//!
//! The default suite runs without any real tablebase download: encoding
//! tables are pinned against independently computed golden values, the
//! decoder layers are exercised through handcrafted inputs, and complete
//! synthetic `.rtbw`/`.rtbz` fixtures drive the full
//! header-parse/encode/decode path. Probes against a real three-to-five-men
//! set are `#[ignore]`d and keyed to the `JANUS_SYZYGY_PATH` environment
//! variable; run without it, each reports a `fixture skipped:` line and
//! returns.

use super::cache::LruCache;
use super::encode::EncodeTables;
use super::file::{read_buffered_exact, zeroed_read_buffer, BoundedFile, FULL_BUFFER_LIMIT};
use super::material::{
    canonical_material_sets, position_material_key, side_code, side_lists_key, syzygy_directories,
    TableSource, Tablebases, MAX_SYZYGY_DIRECTORIES,
};
use super::pairs::{build_base64, build_symlen, LrEntry};
use super::probe::{dtz_before_zeroing, syzygy_square, tb_piece, Prober};
use super::root::{rank_from_dtz, rank_from_wdl};
use super::table::{load_table, TableKind, TableMeta, DTZ_MAGIC, WDL_MAGIC};
use super::{SyzygyConfig, Wdl};
use crate::{AlphaBeta, Classical, SearchLimits, MATE_SCORE, TB_WIN_SCORE};
use janus_core::{Color, Move, Piece, PieceKind, Position};
use std::io::{Cursor, Seek};
use std::path::Path;
use std::sync::Arc;

mod golden;
mod probe_warning;
mod real_ci;
#[cfg(unix)]
mod search_generation;
mod table_header;

/// Isolated on-disk fixture that is cleaned up even after a failed assertion.
pub(super) struct Directory(pub(super) std::path::PathBuf);

impl Directory {
    pub(super) fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("janus-syzygy-{name}-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Used for building a shared config over a registry with default gates.
fn config(tables: Tablebases) -> SyzygyConfig {
    SyzygyConfig {
        tables: Arc::new(tables),
        probe_limit: 7,
        probe_depth: 1,
        rule50: true,
    }
}

/// Used for padding a synthetic table to the mandated `64k + 16` length.
fn pad_table(mut bytes: Vec<u8>) -> Vec<u8> {
    while bytes.len() % 64 != 16 {
        bytes.push(0);
    }
    bytes
}

/// Used for building a synthetic two-sided single-value `KQvK` WDL table.
///
/// Side zero (white to move) stores `side0_value` and side one stores
/// `side1_value`, both in the raw `0..=4` WDL encoding.
fn single_value_kqvk_wdl(side0_value: u8, side1_value: u8) -> Vec<u8> {
    let mut bytes = vec![0x71, 0xE8, 0x23, 0x5D]; // WDL magic.
    bytes.push(0x01); // Split layout, no pawns.
    bytes.push(0x00); // Order nibbles: leading group first for both sides.
    bytes.extend([0x55, 0x66, 0xEE]); // Pieces WQ, WK, BK for both sides.
    bytes.push(0); // Even alignment before the size headers.
    bytes.extend([0x80, side0_value]); // Side 0: single value.
    bytes.extend([0x80, side1_value]); // Side 1: single value.
    pad_table(bytes)
}

/// Used for building a synthetic single-value `KQvK` DTZ table.
///
/// The stored side is white to move with raw value zero, mapping to a
/// one-ply distance for wins.
fn single_value_kqvk_dtz() -> Vec<u8> {
    let mut bytes = vec![0xD7, 0x66, 0x0C, 0xA5]; // DTZ magic.
    bytes.push(0x01); // Split layout, no pawns.
    bytes.push(0x00); // Order nibbles.
    bytes.extend([0x05, 0x06, 0x0E]); // Pieces WQ, WK, BK (one side).
    bytes.push(0); // Even alignment.
    bytes.extend([0x80, 0x00]); // Single value zero, stored side white.
    pad_table(bytes)
}

/// Used for building a synthetic one-block compressed `KQvK` WDL table.
///
/// Side zero stores one 4096-byte block holding one bit per position
/// (most significant bit first): bit zero decodes to a draw and bit one to
/// a win. Side one stays single-value loss.
fn one_block_kqvk_wdl(block: &[u8]) -> Vec<u8> {
    assert_eq!(block.len(), 4096, "test block must fill one block");
    let mut bytes = vec![0x71, 0xE8, 0x23, 0x5D];
    bytes.push(0x01); // Split layout, no pawns.
    bytes.push(0x00); // Order nibbles.
    bytes.extend([0x55, 0x66, 0xEE]); // Pieces WQ, WK, BK.
    bytes.push(0); // Even alignment.

    // Side 0 compression header.
    bytes.push(0x00); // Flags: compressed stream.
    bytes.push(12); // Block size 4096.
    bytes.push(10); // Span 1024.
    bytes.push(0); // No block-length padding.
    bytes.extend(1u32.to_le_bytes()); // One block.
    bytes.push(1); // Maximum symbol length.
    bytes.push(1); // Minimum symbol length.
    bytes.extend(0u16.to_le_bytes()); // Lowest symbol of length one.
    bytes.extend(2u16.to_le_bytes()); // Two symbols.
    bytes.extend([2, 0xF0, 0xFF]); // Symbol 0: leaf storing draw (2).
    bytes.extend([4, 0xF0, 0xFF]); // Symbol 1: leaf storing win (4).

    // Side 1: single-value loss.
    bytes.extend([0x80, 0x00]);

    // Sparse index for side 0: KQvK has 31332 positions, span 1024.
    for k in 0..31u32 {
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(u16::try_from(1024 * k + 512).unwrap().to_le_bytes());
    }
    // Block lengths for side 0: one block holding all 31332 values.
    bytes.extend(31_331u16.to_le_bytes());

    // Data blocks start 64-byte aligned.
    while bytes.len() % 64 != 0 {
        bytes.push(0);
    }
    bytes.extend_from_slice(block);
    pad_table(bytes)
}

/// Used for opening the downloaded Syzygy set the `real_set_*` tests probe.
///
/// # Arguments
///
/// * `rule50` - whether probes honour the fifty-move rule.
///
/// # Returns
///
/// A seven-man prober over the set named by `JANUS_SYZYGY_PATH`, or `None`
/// when the variable is unset or not valid Unicode, after the calling test's
/// `fixture skipped:` line has been written, so an ignored test run without a
/// set passes and says so.
///
/// # Panics
///
/// Panics when the path holds no `.rtbw` files or cannot be read.
fn real_set_prober(rule50: bool) -> Option<Prober> {
    let path = crate::test_fixtures::env_or_skip(
        "JANUS_SYZYGY_PATH",
        "set it to a directory of three- to five-man Syzygy .rtbw and .rtbz files",
    )?;
    let tables = Tablebases::new(&path).unwrap();
    assert!(tables.wdl_file_count() > 0, "no .rtbw files under {path}");
    Some(Prober::new(&SyzygyConfig {
        tables: Arc::new(tables),
        probe_limit: 7,
        probe_depth: 1,
        rule50,
    }))
}

/// Used for registering a synthetic `KQvK` table set into a fresh registry.
fn kqvk_registry(wdl: Vec<u8>, dtz: Option<Vec<u8>>) -> Tablebases {
    let mut tables = Tablebases::empty();
    tables.register(
        &[PieceKind::Queen],
        &[],
        TableSource::Memory(wdl),
        dtz.map(TableSource::Memory),
    );
    tables
}

/// Both public probes check eligibility before any table access.
#[test]
fn public_probes_refuse_out_of_contract_positions() {
    // The compressed values are constant. Replace the queen nibbles to make
    // valid rook tables with the same layout for the castling position.
    let mut wdl = single_value_kqvk_wdl(4, 0);
    let mut dtz = single_value_kqvk_dtz();
    wdl[6] = 0x44;
    dtz[6] = 0x04;
    let mut tables = Tablebases::empty();
    tables.register(
        &[PieceKind::Rook],
        &[],
        TableSource::Memory(wdl),
        Some(TableSource::Memory(dtz)),
    );
    let mut settings = config(tables);
    let mut results = Vec::new();
    for (rights, limit) in [("Q", 3), ("-", 2), ("-", 3)] {
        settings.probe_limit = limit;
        let mut prober = Prober::new(&settings);
        let fen = format!("4k3/8/8/8/8/8/8/R3K3 w {rights} - 0 1");
        let mut position = Position::from_fen(&fen).unwrap();
        let wdl = prober.probe_wdl(&mut position);
        let dtz = prober.probe_dtz(&mut position);
        results.push((wdl, dtz, prober.hits() > 0));
        assert_eq!(position.to_fen(), fen);
    }
    assert_eq!(
        results,
        [
            (None, None, false),
            (None, None, false),
            (Some(Wdl::Win), Some(1), true)
        ]
    );
}

/// Used for verifying binomial coefficients against a direct product
/// formula on representative golden entries.
#[test]
fn encode_binomial_matches_direct_computation() {
    let tables = EncodeTables::new();
    let choose = |n: u64, k: u64| -> u64 {
        let mut result = 1u64;
        for i in 0..k {
            result = result * (n - i) / (i + 1);
        }
        result
    };
    assert_eq!(tables.binomial[0][0], 1);
    assert_eq!(tables.binomial[1][47], 47);
    assert_eq!(tables.binomial[2][62], choose(62, 2));
    assert_eq!(tables.binomial[3][61], choose(61, 3));
    assert_eq!(tables.binomial[5][63], choose(63, 5));
}

/// Used for verifying the triangle, below-diagonal, king-pair, and
/// leading-pawn golden values that pin the whole encoding scheme.
#[test]
fn encode_tables_match_known_golden_values() {
    let tables = EncodeTables::new();

    // a1-d1-d4 triangle: below-diagonal squares first, diagonal last.
    assert_eq!(tables.map_a1d1d4[1], 0); // b1
    assert_eq!(tables.map_a1d1d4[3], 2); // d1
    assert_eq!(tables.map_a1d1d4[19], 5); // d3
    assert_eq!(tables.map_a1d1d4[0], 6); // a1 (diagonal)
    assert_eq!(tables.map_a1d1d4[27], 9); // d4 (diagonal)

    // Below-diagonal map covers exactly 28 squares, ending at h7.
    assert_eq!(tables.map_b1h1h7[1], 0); // b1
    assert_eq!(tables.map_b1h1h7[7], 6); // h1
    assert_eq!(tables.map_b1h1h7[55], 27); // h7

    // 462 legal canonical king pairs; the first assigned pair is b1/d1.
    let max_kk = tables
        .map_kk
        .iter()
        .flat_map(|row| row.iter())
        .copied()
        .max()
        .unwrap();
    assert_eq!(max_kk, 461);
    assert_eq!(tables.map_kk[0][3], 0);
    assert_eq!(tables.map_kk[0][4], 1);

    // Pawn map: a2 ranks highest, then its mirror h2.
    assert_eq!(tables.map_pawns[8], 47); // a2
    assert_eq!(tables.map_pawns[15], 46); // h2
    assert_eq!(tables.map_pawns[48], 37); // a7

    // Leading-pawn sizes: one lead pawn has six slots per file; two lead
    // pawns on file a sum the pawn-map codes of a2..a7.
    for file in 0..4 {
        assert_eq!(tables.lead_pawns_size[1][file], 6);
    }
    assert_eq!(tables.lead_pawns_size[2][0], 47 + 45 + 43 + 41 + 39 + 37);
}

/// Used for verifying the square-layout and piece-nibble conversions
/// between `janus_core` and the tablebase convention.
#[test]
fn square_and_piece_conversions_match_the_tb_layout() {
    assert_eq!(syzygy_square(0), 56); // a8
    assert_eq!(syzygy_square(56), 0); // a1
    assert_eq!(syzygy_square(63), 7); // h1
    assert_eq!(syzygy_square(52), 12); // e2
    assert_eq!(tb_piece(Piece::new(Color::White, PieceKind::Pawn)), 1);
    assert_eq!(tb_piece(Piece::new(Color::White, PieceKind::King)), 6);
    assert_eq!(tb_piece(Piece::new(Color::Black, PieceKind::Queen)), 13);
}

/// Used for verifying that out-of-range and overflowing reads are rejected
/// while exact in-range reads succeed.
#[test]
fn bounded_file_rejects_out_of_range_reads() {
    let file = BoundedFile::from_bytes(vec![7u8; 32]);
    let mut buffer = [0u8; 4];
    assert!(file.read_exact_at(28, &mut buffer).is_ok());
    assert!(file.read_exact_at(29, &mut buffer).is_err());
    assert!(file.read_exact_at(u64::MAX, &mut buffer).is_err());
    assert!(file.read_vec_at(0, 33).is_err());
    assert!(file.memory_slice(30, 4).is_none());
    assert_eq!(file.memory_slice(30, 2), Some(&[7u8, 7][..]));
}

/// Used for proving buffered admission accepts only the metadata-recorded
/// length and never reads more than one sentinel byte past it.
#[test]
fn buffered_file_read_is_exact_and_capped() {
    let path = Path::new("synthetic.rtbw");
    let mut exact = Cursor::new(vec![1u8, 2, 3, 4]);
    assert_eq!(
        read_buffered_exact(&mut exact, 4, path).unwrap(),
        vec![1u8, 2, 3, 4]
    );

    let mut truncated = Cursor::new(vec![1u8, 2, 3]);
    assert!(read_buffered_exact(&mut truncated, 4, path).is_err());
    assert_eq!(truncated.stream_position().unwrap(), 3);

    let mut grown = Cursor::new(vec![9u8; 64]);
    assert!(read_buffered_exact(&mut grown, 4, path).is_err());
    assert_eq!(grown.stream_position().unwrap(), 5);
}

/// Used for proving positional-read allocation is fallible and still returns
/// exact zeroed storage for ordinary requests.
#[test]
fn owned_table_read_buffer_is_fallible() {
    assert_eq!(zeroed_read_buffer(4).unwrap(), vec![0u8; 4]);
    assert!(zeroed_read_buffer(usize::MAX).is_err());
}

/// Used for verifying canonical-Huffman boundary reconstruction and its
/// rejection of impossible length declarations.
#[test]
fn base64_reconstruction_matches_hand_computation() {
    // One symbol of length one, two of length two: base64 = [1 << 63, 0].
    let base64 = build_base64(&[2, 0], 1).unwrap();
    assert_eq!(base64, vec![1u64 << 63, 0]);

    // A single code length yields the all-accepting zero boundary.
    assert_eq!(build_base64(&[0], 1).unwrap(), vec![0]);

    // Underflowing boundaries are rejected instead of wrapping.
    assert!(build_base64(&[0, 5], 1).is_err());
}

/// Used for verifying the iterative symbol-expansion builder on leaves,
/// pairs, deep chains, and cyclic corruption.
#[test]
fn symlen_builder_is_iterative_and_detects_cycles() {
    let leaf = |value: u8| LrEntry([value, 0xF0, 0xFF]);
    let pair = |left: u16, right: u16| {
        LrEntry([
            u8::try_from(left & 0xFF).unwrap(),
            u8::try_from((left >> 8) | ((right & 0xF) << 4)).unwrap(),
            u8::try_from(right >> 4).unwrap(),
        ])
    };

    // Two leaves and their pair.
    let symlen = build_symlen(&[leaf(5), leaf(7), pair(0, 1)]).unwrap();
    assert_eq!(symlen, vec![0, 0, 1]);

    // A 202-symbol left-leaning chain must not recurse on the call stack.
    let mut chain = Vec::new();
    for i in 0..201u16 {
        chain.push(pair(i + 1, 201));
    }
    chain.push(leaf(0));
    let symlen = build_symlen(&chain).unwrap();
    assert_eq!(symlen[0], 201);
    assert_eq!(symlen[200], 1);
    assert_eq!(symlen[201], 0);

    // Cyclic trees are rejected.
    assert!(build_symlen(&[pair(1, 1), pair(0, 0)]).is_err());
}

/// Used for verifying that the block cache evicts in exact LRU order under
/// its byte budget and reproduces the same state for the same sequence.
#[test]
fn block_cache_eviction_is_deterministic_lru() {
    let run = || {
        let mut cache = LruCache::new(100);
        for key in 0..3 {
            cache.insert(key, [0u8; 40], 40);
        }
        // Loading A, B, C at 40 bytes each keeps only the newest two.
        assert_eq!(cache.recency_order(), vec![2, 1]);
        assert_eq!(cache.used_bytes(), 80);
        // Touching B, then loading D, evicts C.
        assert_eq!(cache.get(1), Some(&[0u8; 40]));
        cache.insert(3, [0u8; 40], 40);
        assert_eq!(cache.recency_order(), vec![3, 1]);
        // A miss and oversized value leave the resident cache alone.
        assert_eq!(cache.get(9), None);
        cache.insert(4, [0u8; 40], 300);
        assert_eq!(cache.recency_order(), vec![3, 1]);
        // Shrinking retains the most recent value that fits.
        cache.resize(50);
        assert_eq!(cache.recency_order(), vec![3]);
        assert_eq!(cache.used_bytes(), 40);
        cache.recency_order()
    };
    assert_eq!(run(), run());
}

/// Used for verifying the WDL value algebra and the WDL/DTZ mapping
/// tables used by probing and root ranking.
#[test]
fn wdl_and_dtz_mapping_tables_are_correct() {
    assert_eq!(Wdl::from_value(-2), Some(Wdl::Loss));
    assert_eq!(Wdl::from_value(3), None);
    assert_eq!(Wdl::Win.negate(), Wdl::Loss);
    assert_eq!(Wdl::CursedWin.negate(), Wdl::BlessedLoss);
    assert_eq!(Wdl::Draw.negate(), Wdl::Draw);
    assert!(Wdl::Win > Wdl::CursedWin && Wdl::CursedWin > Wdl::Draw);

    assert_eq!(dtz_before_zeroing(Wdl::Win), 1);
    assert_eq!(dtz_before_zeroing(Wdl::CursedWin), 101);
    assert_eq!(dtz_before_zeroing(Wdl::Draw), 0);
    assert_eq!(dtz_before_zeroing(Wdl::BlessedLoss), -101);
    assert_eq!(dtz_before_zeroing(Wdl::Loss), -1);

    let max = 1 << 18;
    assert_eq!(rank_from_dtz(1, 0, false), max);
    assert_eq!(rank_from_dtz(99, 0, false), max);
    assert_eq!(rank_from_dtz(99, 1, false), max / 2 - 100);
    assert_eq!(rank_from_dtz(0, 30, false), 0);
    assert_eq!(rank_from_dtz(-1, 0, false), -max);
    assert_eq!(rank_from_dtz(-60, 0, false), -max / 2 + 60);
    assert_eq!(rank_from_wdl(Wdl::Win), max);
    assert_eq!(rank_from_wdl(Wdl::CursedWin), max - 101);
    assert_eq!(rank_from_wdl(Wdl::Draw), 0);
    assert_eq!(rank_from_wdl(Wdl::Loss), -max);
}

/// Used for verifying material keys, table naming, and the canonical
/// material enumeration.
#[test]
fn material_keys_and_canonical_sets_are_consistent() {
    let kqvk = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    assert_eq!(
        position_material_key(&kqvk),
        side_lists_key(&[PieceKind::Queen], &[])
    );
    let kvkq = Position::from_fen("4k3/q7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(
        position_material_key(&kvkq),
        side_lists_key(&[], &[PieceKind::Queen])
    );
    assert_ne!(position_material_key(&kqvk), position_material_key(&kvkq));

    assert_eq!(side_code(&[PieceKind::Queen, PieceKind::Pawn]), "KQP");

    let sets = canonical_material_sets();
    assert_eq!(sets.len(), 1_511, "bounded material configurations");
    let codes: Vec<String> = sets
        .iter()
        .map(|(first, second)| format!("{}v{}", side_code(first), side_code(second)))
        .collect();
    // Exactly the five three-men configurations, canonical side first.
    assert_eq!(
        codes.iter().filter(|code| code.len() == 4).count(),
        5,
        "three-men configurations"
    );
    assert!(codes.contains(&"KQvK".to_owned()));
    assert!(codes.contains(&"KNNvKQ".to_owned()));
    assert!(!codes.contains(&"KvKQ".to_owned()));
    // No duplicates anywhere in the enumeration.
    let mut sorted = codes.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), codes.len());
}

/// Used for proving tablebase path discovery preserves first-occurrence order,
/// removes exact duplicates, and rejects a sixty-fifth distinct directory.
#[test]
fn syzygy_path_directories_are_deduplicated_and_bounded() {
    let separator = if cfg!(windows) { ';' } else { ':' };
    let repeated = format!("first{separator}second{separator}first{separator}third");
    assert_eq!(
        syzygy_directories(&repeated).unwrap(),
        [Path::new("first"), Path::new("second"), Path::new("third")]
    );

    let at_limit = (0..MAX_SYZYGY_DIRECTORIES)
        .map(|index| format!("directory-{index}"))
        .collect::<Vec<_>>()
        .join(&separator.to_string());
    assert_eq!(
        syzygy_directories(&at_limit).unwrap().len(),
        MAX_SYZYGY_DIRECTORIES
    );

    let over_limit = format!("{at_limit}{separator}directory-over-limit");
    let error = syzygy_directories(&over_limit).unwrap_err();
    assert!(error.to_string().contains(&format!(
        "more than {MAX_SYZYGY_DIRECTORIES} unique directories"
    )));
}

/// Used for verifying that a file is counted only if the prober would accept
/// it.
///
/// Matching by name alone reported four kilobytes of random bytes named
/// `KQvK.rtbw` as "found 1 WDL file (up to 3-man)", which tells an operator
/// that tablebases are active when every probe will silently fail
/// (`FIX-20260914-653`). The magic is the same one `load_table` checks, so the
/// gate cannot reject a file the prober would have used.
#[test]
fn only_files_the_prober_would_accept_are_counted() {
    let directory = std::env::temp_dir().join(format!(
        "janus-syzygy-magic-{}-{}",
        std::process::id(),
        line!()
    ));
    std::fs::create_dir_all(&directory).unwrap();

    let write = |name: &str, magic: Option<[u8; 4]>| {
        let mut bytes = magic.map_or_else(|| vec![0x00; 4], |magic| magic.to_vec());
        bytes.extend(std::iter::repeat(0x5A).take(4_092));
        std::fs::write(directory.join(name), bytes).unwrap();
    };
    // Wrong magic: not a table, however it is named.
    write("KQvK.rtbw", None);
    // Right magic for both halves: one WDL and one DTZ.
    write("KPvK.rtbw", Some(WDL_MAGIC));
    write("KPvK.rtbz", Some(DTZ_MAGIC));
    // A usable WDL whose DTZ is not one: the pair must not be counted whole.
    write("KRvK.rtbw", Some(WDL_MAGIC));
    write("KRvK.rtbz", None);

    let tables = Tablebases::new(directory.to_str().unwrap()).unwrap();
    assert_eq!(tables.wdl_file_count(), 2, "KQvK must not be counted");
    assert_eq!(tables.dtz_file_count(), 1, "KRvK's DTZ must not be counted");

    // And a directory of nothing but noise counts nothing.
    let noise = directory.join("noise");
    std::fs::create_dir_all(&noise).unwrap();
    std::fs::write(noise.join("KQvK.rtbw"), vec![0x11; 4_096]).unwrap();
    let empty = Tablebases::new(noise.to_str().unwrap()).unwrap();
    assert_eq!(empty.wdl_file_count(), 0);
    assert_eq!(empty.max_cardinality(), 0);

    std::fs::remove_dir_all(&directory).ok();
}

/// Used for verifying that a wrong-magic file in an earlier `SyzygyPath`
/// directory does not hide a usable table of the same name in a later one.
///
/// Discovery took the first file of the right name and only then checked its
/// magic, so noise named `KQvK.rtbw` in the first directory dropped `KQvK`
/// from the registry, and noise named `KRvK.rtbz` dropped that DTZ, although
/// the second directory held usable files. Probing `KQvK` proves the second
/// directory's bytes are the ones registered.
#[test]
fn a_wrong_magic_file_does_not_hide_a_later_directory() {
    let root = std::env::temp_dir().join(format!(
        "janus-syzygy-shadow-{}-{}",
        std::process::id(),
        line!()
    ));
    let (first, second) = (root.join("first"), root.join("second"));
    std::fs::create_dir_all(&first).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    let noise = [0x11_u8; 4_096];
    let magic_then_noise = |magic: [u8; 4]| {
        let mut bytes = magic.to_vec();
        bytes.extend(std::iter::repeat(0x5A).take(4_092));
        bytes
    };
    // Both `KQvK` files are noise first and real synthetic tables second.
    std::fs::write(first.join("KQvK.rtbw"), noise).unwrap();
    std::fs::write(first.join("KQvK.rtbz"), noise).unwrap();
    std::fs::write(second.join("KQvK.rtbw"), single_value_kqvk_wdl(4, 0)).unwrap();
    std::fs::write(second.join("KQvK.rtbz"), single_value_kqvk_dtz()).unwrap();
    // `KRvK` keeps a WDL first, so only its DTZ has to fall through.
    std::fs::write(first.join("KRvK.rtbw"), magic_then_noise(WDL_MAGIC)).unwrap();
    std::fs::write(first.join("KRvK.rtbz"), noise).unwrap();
    std::fs::write(second.join("KRvK.rtbz"), magic_then_noise(DTZ_MAGIC)).unwrap();

    let separator = if cfg!(windows) { ';' } else { ':' };
    let paths = format!(
        "{}{separator}{}",
        first.to_str().unwrap(),
        second.to_str().unwrap()
    );
    let tables = Tablebases::new(&paths).unwrap();
    assert_eq!(tables.wdl_file_count(), 2, "second KQvK.rtbw hidden");
    assert_eq!(tables.dtz_file_count(), 2, "second .rtbz hidden");
    let mut prober = Prober::new(&config(tables));
    let mut wtm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut wtm), Some(Wdl::Win));
    assert_eq!(prober.probe_dtz(&mut wtm), Some(1));

    std::fs::remove_dir_all(&root).ok();
}

/// Used for verifying that a missing directory yields an empty registry
/// that disables probing entirely.
#[test]
fn missing_path_disables_probing() {
    let tables = Tablebases::new("/nonexistent-janus-syzygy-path").unwrap();
    assert_eq!(tables.max_cardinality(), 0);
    assert_eq!(tables.wdl_file_count(), 0);
    let mut prober = Prober::new(&config(tables));
    assert_eq!(prober.cardinality(), 0);
    let root = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    let moves = root.legal_moves();
    assert!(prober.filter_root_moves(&root, &moves).is_none());
}

/// Used for verifying the full parse-and-probe path over the synthetic
/// single-value `KQvK` WDL table, including capture resolution and the
/// color-flip for the swapped material key.
#[test]
fn single_value_synthetic_wdl_probes_all_orientations() {
    let tables = kqvk_registry(single_value_kqvk_wdl(4, 0), None);
    let mut prober = Prober::new(&config(tables));

    // White to move: table side 0 stores a win.
    let mut wtm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut wtm), Some(Wdl::Win));

    // Black to move: table side 1 stores a loss.
    let mut btm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 b - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut btm), Some(Wdl::Loss));

    // A safe queen capture resolves to the KvK draw and dominates the
    // stored "don't care" loss.
    let mut capture = Position::from_fen("8/8/8/3k4/3Q4/8/8/1K6 b - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut capture), Some(Wdl::Draw));

    // Swapped colors probe the same table through the second key.
    let mut flipped = Position::from_fen("4k3/q7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut flipped), Some(Wdl::Loss));
    let mut flipped_btm = Position::from_fen("4k3/q7/8/8/8/8/8/4K3 b - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut flipped_btm), Some(Wdl::Win));

    assert!(prober.hits() > 0);
}

/// WDL and DTZ can independently name either color as the queen's side.
#[test]
fn probes_follow_each_files_material_orientation() {
    for reverse_wdl in [false, true] {
        let mut wdl = single_value_kqvk_wdl(4, 0);
        let mut dtz = single_value_kqvk_dtz();
        if reverse_wdl {
            for byte in &mut wdl[6..9] {
                *byte ^= 0x88; // Flip the colors in both piece lists.
            }
            wdl.swap(11, 13); // Black to move now holds the win.
        } else {
            for byte in &mut dtz[6..9] {
                *byte ^= 0x08; // DTZ stores a single piece list.
            }
            dtz[10] |= super::pairs::FLAG_STM; // Store black to move.
        }
        let mut prober = Prober::new(&config(kqvk_registry(wdl, Some(dtz))));
        for (board, stronger) in [("4k3/8/8/8/8/8/8/Q3K3", "w"), ("4k3/q7/8/8/8/8/8/4K3", "b")] {
            for turn in ["w", "b"] {
                let fen = format!("{board} {turn} - - 0 1");
                let mut position = Position::from_fen(&fen).unwrap();
                let expected = if turn == stronger {
                    (Some(Wdl::Win), Some(1))
                } else {
                    (Some(Wdl::Loss), Some(-2))
                };
                assert_eq!(
                    (
                        prober.probe_wdl(&mut position),
                        prober.probe_dtz(&mut position)
                    ),
                    expected,
                    "{fen}, reverse_wdl={reverse_wdl}"
                );
            }
        }
    }
}

/// Used for verifying the compressed one-block synthetic table: sparse
/// location, canonical-Huffman decoding, and pairing-tree expansion all
/// the way from a position probe.
#[test]
fn one_block_synthetic_wdl_decodes_planted_values() {
    // All-ones block: every position decodes to a win.
    let winning = kqvk_registry(one_block_kqvk_wdl(&[0xFF; 4096]), None);
    let mut prober = Prober::new(&config(winning));
    let mut wtm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut wtm), Some(Wdl::Win));
    let mut far = Position::from_fen("k7/8/8/8/8/8/8/6QK w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut far), Some(Wdl::Win));

    // All-zero block: every position decodes to a draw.
    let drawn = kqvk_registry(one_block_kqvk_wdl(&[0x00; 4096]), None);
    let mut prober = Prober::new(&config(drawn));
    let mut wtm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut wtm), Some(Wdl::Draw));
}

/// Runs the normal registry, header and compressed-block reads through a
/// small synthetic table with a sparse tail beyond the buffering threshold.
#[test]
fn disk_backed_wdl_reads_compressed_blocks_and_fails_closed_on_short_read() {
    let directory = std::env::temp_dir().join(format!(
        "janus-syzygy-disk-{}-{}",
        std::process::id(),
        line!()
    ));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("KQvK.rtbw");
    std::fs::write(&path, one_block_kqvk_wdl(&[0xff; 4096])).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(FULL_BUFFER_LIMIT + 16).unwrap();

    let tables = config(Tablebases::new(directory.to_str().unwrap()).unwrap());
    let entry = tables
        .tables
        .entry_for(side_lists_key(&[PieceKind::Queen], &[]))
        .unwrap();
    let table = entry.wdl_table(&tables.tables).unwrap();
    assert!(
        table.file.memory_slice(0, 4).is_none(),
        "table was buffered"
    );

    let fen = "4k3/8/8/8/8/8/8/Q3K3 w - - 37 1";
    let mut position = Position::from_fen(fen).unwrap();
    assert_eq!(
        Prober::new(&tables).probe_wdl(&mut position),
        Some(Wdl::Win)
    );
    assert_eq!(position.to_fen(), fen);

    // Retain the parsed header and disable cache retention so the original
    // data range hits a short disk read after the file is truncated.
    tables.tables.set_cache_bytes(0);
    file.set_len(0).unwrap();
    let data = table.pairs_for(0, 0);
    assert!(tables
        .tables
        .storage
        .with_block(
            &table.file,
            entry.index * 2,
            data.data_offset,
            data.block_size,
            |_| Ok(())
        )
        .is_err());
    assert_eq!(Prober::new(&tables).probe_wdl(&mut position), None);
    assert_eq!(position.to_fen(), fen);

    drop(table);
    drop(tables);
    drop(file);
    std::fs::remove_dir_all(directory).unwrap();
}

/// Used for verifying the pairs layer directly against planted bit
/// positions, independent of the position encoder.
#[test]
fn pairs_locate_and_decode_read_exact_bit_offsets() {
    let mut block = vec![0u8; 4096];
    block[5000 / 8] |= 1 << (7 - (5000 % 8) as u32); // Value index 5000 wins.
    let tables = kqvk_registry(one_block_kqvk_wdl(&block), None);
    let entry = tables
        .entry_for(side_lists_key(&[PieceKind::Queen], &[]))
        .unwrap();
    let loaded = entry.wdl_table(&tables).unwrap();
    let pairs = loaded.pairs_for(0, 0);

    let read = |offset, buffer: &mut [u8]| loaded.file.read_exact_at(offset, buffer);
    assert_eq!(pairs.locate(5000, read).unwrap(), (0, 5000));
    assert_eq!(pairs.locate(31_331, read).unwrap(), (0, 31_331));
    assert!(pairs.locate(64_000, read).is_err());

    assert_eq!(pairs.decode(&block, 5000).unwrap(), 4);
    assert_eq!(pairs.decode(&block, 4999).unwrap(), 2);
    assert_eq!(pairs.decode(&block, 5001).unwrap(), 2);
}

/// Used for verifying that the final buffered bits remain decodable without reading
/// another word.
#[test]
fn pairs_decode_keeps_tail_bits_and_refuses_missing_bits() {
    let tables = kqvk_registry(one_block_kqvk_wdl(&[0; 4096]), None);
    let entry = tables
        .entry_for(side_lists_key(&[PieceKind::Queen], &[]))
        .unwrap();
    let loaded = entry.wdl_table(&tables).unwrap();
    let pairs = loaded.pairs_for(0, 0);
    for bytes in [8, 12, 16] {
        for (byte, expected) in [(0, 2), (0xff, 4)] {
            let block = vec![byte; bytes];
            for offset in 0..u32::try_from(bytes * 8).unwrap() {
                assert_eq!(pairs.decode(&block, offset).unwrap(), expected);
            }
            assert!(pairs
                .decode(&block, u32::try_from(bytes * 8).unwrap())
                .is_err());
        }
    }
}

/// Used for verifying that corrupt canonical-code metadata cannot wrap a decoded symbol
/// back into the valid pairing tree and silently return a stored value.
#[test]
fn pairs_decode_rejects_symbol_addition_overflow() {
    for lowest in [u16::MAX - 1, u16::MAX] {
        let mut block = vec![0; 4096];
        let code = u16::MAX - lowest + 1;
        block[..2].copy_from_slice(&code.to_be_bytes());
        let mut bytes = one_block_kqvk_wdl(&block);
        bytes[18] = 16; // Maximum code length.
        bytes[19] = 16; // Minimum code length.
        bytes[20..22].copy_from_slice(&lowest.to_le_bytes());
        let tables = kqvk_registry(bytes, None);
        let entry = tables
            .entry_for(side_lists_key(&[PieceKind::Queen], &[]))
            .unwrap();
        let loaded = entry.wdl_table(&tables).unwrap();
        let pairs = loaded.pairs_for(0, 0);
        let error = pairs.decode(&block, 0).unwrap_err();
        assert_eq!(error.to_string(), "decoded symbol exceeds 16 bits");
    }
}

/// Used for verifying that oversubscribed Huffman codes do not truncate a padded
/// boundary to zero and silently decode a corrupt table as a draw.
#[test]
fn compressed_header_rejects_padded_boundary_overflow() {
    let block = [0; 4096];
    let original = one_block_kqvk_wdl(&block);
    let mut bytes = original[..18].to_vec();
    bytes.extend([2, 1]); // Maximum/minimum code lengths.
    bytes.extend(4u16.to_le_bytes()); // One short code after four long codes.
    bytes.extend(0u16.to_le_bytes());
    bytes.extend(5u16.to_le_bytes());
    for _ in 0..5 {
        bytes.extend([2, 0xF0, 0xFF]); // Leaves storing draw.
    }
    bytes.push(0); // Even alignment after the odd symbol count.
    bytes.extend_from_slice(&original[30..220]); // Other side, index and lengths.
    bytes.resize(256, 0); // Keep the original data-block alignment.
    bytes.extend_from_slice(&original[256..]);
    match load_table(
        BoundedFile::from_bytes(bytes),
        TableKind::Wdl,
        TableMeta::from_sides(&[PieceKind::Queen], &[]),
        &EncodeTables::new(),
    ) {
        Ok(table) => panic!(
            "corrupt header decoded as {:?}",
            table.pairs_for(0, 0).decode(&block, 0)
        ),
        Err(error) => assert_eq!(error.to_string(), "canonical code boundary exceeds 64 bits"),
    }
}

/// Used for verifying DTZ probing over the synthetic tables: the stored
/// side answers directly and the other side resolves through the one-ply
/// side-to-move search.
#[test]
fn synthetic_dtz_probes_both_sides_to_move() {
    let tables = kqvk_registry(single_value_kqvk_wdl(4, 0), Some(single_value_kqvk_dtz()));
    let mut prober = Prober::new(&config(tables));

    // Stored side (white to move): raw zero maps to one ply for the win.
    let mut wtm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_dtz(&mut wtm), Some(1));

    // Black to move is not stored: the one-ply search flips the stored
    // side's answer and accounts for the passed ply.
    let mut btm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 b - - 0 1").unwrap();
    assert_eq!(prober.probe_dtz(&mut btm), Some(-2));
}

/// Used for verifying root filtering: with the tables claiming every
/// non-capture line lost, only the drawing queen capture survives, and
/// interior probing is disabled once DTZ has spoken.
#[test]
fn root_filter_keeps_only_outcome_preserving_moves() {
    let tables = kqvk_registry(single_value_kqvk_wdl(4, 0), Some(single_value_kqvk_dtz()));
    let mut prober = Prober::new(&config(tables));
    let root = Position::from_fen("8/8/8/3k4/3Q4/8/8/1K6 b - - 0 1").unwrap();
    let legal = root.legal_moves();
    assert!(legal.len() > 1);
    let filter = prober.filter_root_moves(&root, &legal).unwrap();
    assert_eq!(filter.moves.len(), 1);
    assert_eq!(filter.moves[0].to_string(), "d5d4");
    assert_eq!(filter.search_cardinality, 0);

    // Rank the capture before hitting the missing DTZ file on a quiet move.
    // The fallback must discard that partial rank and start from the root.
    let mut legal = legal;
    legal.sort_by_key(|&mv| !root.is_capture(mv));
    assert_eq!(legal[0].to_string(), "d5d4");
    let tables = kqvk_registry(single_value_kqvk_wdl(4, 0), None);
    let mut prober = Prober::new(&config(tables));
    let filter = prober.filter_root_moves(&root, &legal).unwrap();
    assert_eq!(filter.moves.len(), 1);
    assert_eq!(filter.moves[0].to_string(), "d5d4");
}

/// Used for proving a quiet checkmate at the hundred-halfmove boundary ranks
/// above rule-drawn root alternatives in both Syzygy ranking paths.
#[test]
fn root_filter_keeps_checkmate_ahead_of_the_fifty_move_draw() {
    let root = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 99 1").unwrap();
    let legal = root.legal_moves();
    let mate = root.parse_uci_move("g6g7").unwrap();
    let mut child = root.clone();
    let mating_moves: Vec<_> = legal
        .iter()
        .copied()
        .filter(|mv| {
            let undo = child.make_move(*mv).unwrap();
            let is_mate = child.halfmove_clock() == 100
                && child.in_check(child.side_to_move())
                && child.legal_moves().is_empty();
            child.unmake_move(*mv, undo);
            is_mate
        })
        .collect();
    assert_eq!(mating_moves, vec![mate]);

    let tables = kqvk_registry(single_value_kqvk_wdl(4, 0), Some(single_value_kqvk_dtz()));
    let mut prober = Prober::new(&config(tables));
    let filter = prober.filter_root_moves(&root, &legal).unwrap();
    assert_eq!(filter.moves, vec![mate]);
    assert_eq!(filter.search_cardinality, 0);

    let tables = kqvk_registry(single_value_kqvk_wdl(4, 0), None);
    let mut prober = Prober::new(&config(tables));
    let mut wdl_ranks = Vec::new();
    prober
        .rank_with_wdl(&mut root.clone(), &legal, &[], &mut wdl_ranks)
        .unwrap();
    for (mv, rank) in legal.iter().zip(wdl_ranks) {
        assert_eq!(
            rank,
            rank_from_wdl(if *mv == mate { Wdl::Win } else { Wdl::Draw })
        );
    }
    let filter = prober.filter_root_moves(&root, &legal).unwrap();
    assert_eq!(filter.moves, vec![mate]);
    assert_eq!(filter.search_cardinality, 0);
}

#[test]
fn syzygy_search_avoids_a_third_occurrence_in_a_won_root() {
    struct Pessimistic;

    impl crate::SearchEvaluator for Pessimistic {}

    impl crate::Evaluator for Pessimistic {
        fn evaluate(&mut self, position: &Position) -> i32 {
            if position.side_to_move() == Color::White {
                -500
            } else {
                500
            }
        }
    }

    let mut root = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 b - - 0 1").unwrap();
    let mut history = Vec::new();
    for notation in ["e8f8", "a1b1", "f8e8", "b1a1", "e8f8", "a1b1", "f8e8"] {
        history.push(root.key());
        let mv = root.parse_uci_move(notation).unwrap();
        root.make_move(mv).unwrap();
    }
    let repeats = root.parse_uci_move("b1a1").unwrap();
    let progresses = root.parse_uci_move("b1c1").unwrap();
    let tables = config(kqvk_registry(
        single_value_kqvk_wdl(4, 0),
        Some(single_value_kqvk_dtz()),
    ));
    assert_eq!(Prober::new(&tables).probe_wdl(&mut root), Some(Wdl::Win));
    let mut searcher = AlphaBeta::with_tt_entries(Pessimistic, 1 << 12);
    searcher.set_syzygy(Some(&tables));
    let result = searcher
        .search_request(
            crate::SearchRequest {
                history: &history,
                root_moves: Some(&[repeats, progresses]),
                ..crate::SearchRequest::new(
                    &root,
                    SearchLimits::depth(1),
                    &std::sync::atomic::AtomicBool::new(false),
                )
            },
            |_| {},
        )
        .map(|mut lines| lines.remove(0))
        .unwrap();
    assert_eq!(result.depth, 1);
    assert!(result.tb_hits > 0);
    assert_eq!(result.best_move, Some(progresses), "{result:?}");

    let mut wdl = Prober::new(&config(kqvk_registry(single_value_kqvk_wdl(4, 0), None)));
    let legal = [repeats, progresses];
    let twofold = wdl.filter_root_moves_with_history(&root, &legal, &history[4..]);
    assert_eq!(twofold.unwrap().moves, legal);
    let threefold = wdl.filter_root_moves_with_history(&root, &legal, &history);
    assert_eq!(threefold.unwrap().moves, [progresses]);
}

#[test]
fn syzygy_dtz_prefers_the_shorter_win_after_a_reversible_cycle() {
    let mut root = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1").unwrap();
    let first_key = root.key();
    let mut history = Vec::new();
    for notation in ["g6h5", "h8g8", "h5g6", "g8h8"] {
        history.push(root.key());
        let mv = root.parse_uci_move(notation).unwrap();
        root.make_move(mv).unwrap();
    }
    assert_eq!(root.key(), first_key);
    let mate = root.parse_uci_move("g6g7").unwrap();
    let slower = root.parse_uci_move("g6g5").unwrap();
    let tables = config(kqvk_registry(
        single_value_kqvk_wdl(4, 0),
        Some(single_value_kqvk_dtz()),
    ));
    let mut prober = Prober::new(&tables);
    let legal = [slower, mate];
    assert_eq!(
        prober.filter_root_moves(&root, &legal).unwrap().moves,
        legal
    );
    let filter = prober
        .filter_root_moves_with_history(&root, &legal, &history)
        .unwrap();
    assert_eq!(filter.moves, [mate]);
}

#[test]
fn missing_table_is_not_reopened_on_every_probe() {
    let directory = std::env::temp_dir().join(format!(
        "janus-syzygy-retry-{}-{}",
        std::process::id(),
        line!()
    ));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("KQvK.rtbw");
    let dtz_path = directory.join("KQvK.rtbz");
    let saved = directory.join("saved");
    std::fs::write(&path, single_value_kqvk_wdl(4, 0)).unwrap();
    std::fs::write(&dtz_path, single_value_kqvk_dtz()).unwrap();
    let tables = config(Tablebases::new(directory.to_str().unwrap()).unwrap());
    assert_eq!(tables.tables.wdl_file_count(), 1);
    assert_eq!(tables.tables.dtz_file_count(), 1);
    let mut prober = Prober::new(&tables);
    let mut root = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    std::fs::rename(&path, &saved).unwrap();
    let missing = prober.probe_wdl(&mut root);
    let mut helper = Prober::new(&tables);
    for _ in 1..1_000 {
        assert_eq!(helper.probe_wdl(&mut root), None);
    }
    assert_eq!(tables.tables.open_attempts(), 1);
    tables.tables.begin_search();
    std::fs::rename(&saved, &path).unwrap();
    assert_eq!(prober.probe_wdl(&mut root), None);
    assert_eq!(tables.tables.open_attempts(), 1);
    let restored = config(Tablebases::new(directory.to_str().unwrap()).unwrap());
    let mut restored_prober = Prober::new(&restored);
    assert_eq!(restored_prober.probe_wdl(&mut root), Some(Wdl::Win));

    std::fs::rename(&dtz_path, &saved).unwrap();
    let missing_dtz = restored_prober.probe_dtz(&mut root);
    std::fs::rename(&saved, &dtz_path).unwrap();
    let cached_missing_dtz = restored_prober.probe_dtz(&mut root);

    // A new registry sees a malformed header. Replacing the bytes must not
    // retry the parse until another registry is installed.
    std::fs::write(&path, WDL_MAGIC).unwrap();
    let malformed = config(Tablebases::new(directory.to_str().unwrap()).unwrap());
    let mut malformed_prober = Prober::new(&malformed);
    let invalid = malformed_prober.probe_wdl(&mut root);
    std::fs::write(&path, single_value_kqvk_wdl(4, 0)).unwrap();
    let cached_invalid = malformed_prober.probe_wdl(&mut root);
    std::fs::remove_dir_all(directory).unwrap();
    assert_eq!(missing, None);
    assert_eq!(missing_dtz, None);
    assert_eq!(cached_missing_dtz, None);
    assert_eq!(invalid, None);
    assert_eq!(cached_invalid, None);
    let warnings = tables.tables.take_load_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("KQvK.rtbw"), "{warnings:?}");
    let warnings = restored.tables.take_load_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("KQvK.rtbz"), "{warnings:?}");
    assert!(tables.tables.take_load_warnings().is_empty());
    assert_eq!(malformed.tables.take_load_warnings().len(), 1);
}

/// Used for verifying end-to-end search integration: with tablebases
/// installed the searcher plays the only outcome-preserving root move and
/// reports its table hits.
#[test]
fn search_uses_tablebases_at_the_root_and_reports_hits() {
    let tables = kqvk_registry(single_value_kqvk_wdl(4, 0), Some(single_value_kqvk_dtz()));
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    searcher.set_syzygy(Some(&config(tables)));
    let position = Position::from_fen("8/8/8/3k4/3Q4/8/8/1K6 b - - 0 1").unwrap();
    let result = searcher
        .search(&position, SearchLimits::depth(3).with_nodes(50_000))
        .unwrap();
    assert_eq!(result.best_move.unwrap().to_string(), "d5d4");
    assert!(result.tb_hits > 0);

    // Removing the tables restores the tablebase-free configuration.
    searcher.set_syzygy(None);
    let result = searcher
        .search(&position, SearchLimits::depth(3).with_nodes(50_000))
        .unwrap();
    assert_eq!(result.tb_hits, 0);
}

/// Used for verifying corrupt-table rejection: a wrong magic, a bad
/// length, and a truncated header all fail cleanly and disable the entry.
#[test]
fn corrupt_synthetic_tables_fail_closed() {
    let mut wtm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();

    // Wrong magic.
    let mut bad_magic = single_value_kqvk_wdl(4, 0);
    bad_magic[0] ^= 0xFF;
    let tables = kqvk_registry(bad_magic, None);
    let mut prober = Prober::new(&config(tables));
    assert_eq!(prober.probe_wdl(&mut wtm), None);

    // Length not congruent to 16 modulo 64.
    let mut bad_length = single_value_kqvk_wdl(4, 0);
    bad_length.push(0);
    let tables = kqvk_registry(bad_length, None);
    let mut prober = Prober::new(&config(tables));
    assert_eq!(prober.probe_wdl(&mut wtm), None);

    // Header truncated inside the size records.
    let truncated = pad_table(vec![0x71, 0xE8, 0x23, 0x5D, 0x01, 0x00]);
    let tables = kqvk_registry(truncated, None);
    let mut prober = Prober::new(&config(tables));
    assert_eq!(prober.probe_wdl(&mut wtm), None);
}

/// Used for damaging a synthetic table: one to four bit flips, three in four
/// of them in the first 256 bytes (header, size records, symbol tables), a
/// cut at a random offset, or both. A cut table is usually padded back to the
/// `64k + 16` length so parsing gets past the length check.
fn mutated_table(sweep: &mut Sweep, seed: &[u8]) -> Vec<u8> {
    let mut bytes = seed.to_vec();
    let kind = sweep.below(3);
    if kind != 1 {
        for _ in 0..=sweep.below(4) {
            let span = if sweep.below(4) == 0 {
                bytes.len()
            } else {
                bytes.len().min(256)
            };
            let at = sweep.below(span);
            bytes[at] ^= 1 << sweep.below(8);
        }
    }
    if kind != 0 {
        bytes.truncate(sweep.below(bytes.len()));
        if sweep.below(4) != 0 {
            bytes = pad_table(bytes);
        }
    }
    bytes
}

/// Used for building legal `KQvK` positions with both sides to move, every
/// placement the sweep draws that the FEN parser accepts.
fn kqvk_positions(sweep: &mut Sweep, count: usize) -> Vec<Position> {
    let mut positions = Vec::new();
    while positions.len() < count {
        let mut board = ['.'; 64];
        for piece in ['K', 'Q', 'k'] {
            let mut square = sweep.below(64);
            while board[square] != '.' {
                square = sweep.below(64);
            }
            board[square] = piece;
        }
        let ranks: Vec<String> = board
            .chunks(8)
            .rev()
            .map(|rank| {
                let mut text = String::new();
                let mut empty = 0;
                for &cell in rank {
                    if cell == '.' {
                        empty += 1;
                    } else {
                        if empty > 0 {
                            text.push_str(&empty.to_string());
                            empty = 0;
                        }
                        text.push(cell);
                    }
                }
                if empty > 0 {
                    text.push_str(&empty.to_string());
                }
                text
            })
            .collect();
        let side = if sweep.below(2) == 0 { 'w' } else { 'b' };
        if let Ok(position) = Position::from_fen(&format!("{} {side} - - 0 1", ranks.join("/"))) {
            positions.push(position);
        }
    }
    positions
}

/// Used for proving a damaged table never panics the prober, even with
/// overflow checks on (`JAN-FUZZ-07`): 20,000 seeded mutants of the
/// single-value and one-block `KQvK` WDL tables and the single-value DTZ
/// table, each probed through the table it damaged (WDL or DTZ) on a random
/// legal `KQvK` position and, every hundredth, asked to filter a root (a root filter probes every child,
/// so it costs about as much as a hundred plain probes). A probe may fail closed (`None`) or
/// answer, but must leave the position exactly as it found it, and a root
/// filter may only keep legal moves.
#[test]
fn mutated_synthetic_tables_never_panic_and_fail_closed() {
    let mut sweep = Sweep(0x5359_5A59_4755_5A5A);
    let block: Vec<u8> = (0..4096)
        .map(|_| u8::try_from(sweep.below(256)).unwrap())
        .collect();
    let wdl_seeds = [
        single_value_kqvk_wdl(4, 0),
        single_value_kqvk_wdl(2, 3),
        one_block_kqvk_wdl(&block),
    ];
    let dtz_seed = single_value_kqvk_dtz();
    let positions = kqvk_positions(&mut sweep, 24);
    // Probes that failed closed and probes that answered.
    let mut verdicts = [0_u32; 2];
    for mutant in 0..20_000 {
        let wdl_seed = &wdl_seeds[sweep.below(wdl_seeds.len())];
        let damaged_dtz = sweep.below(3) == 0;
        let (wdl, dtz) = if damaged_dtz {
            (wdl_seed.clone(), Some(mutated_table(&mut sweep, &dtz_seed)))
        } else {
            let dtz = (sweep.below(2) == 0).then(|| dtz_seed.clone());
            (mutated_table(&mut sweep, wdl_seed), dtz)
        };
        let mut prober = Prober::new(&config(kqvk_registry(wdl, dtz)));
        let mut position = positions[sweep.below(positions.len())].clone();
        let fen = position.to_fen();
        // Each mutant is probed through the table it damaged.
        let answered = if damaged_dtz {
            prober.probe_dtz(&mut position).is_some()
        } else {
            prober.probe_wdl(&mut position).is_some()
        };
        verdicts[usize::from(answered)] += 1;
        assert_eq!(position.to_fen(), fen, "mutant {mutant} moved the position");
        if mutant % 100 == 0 {
            let legal = position.legal_moves();
            if let Some(filter) = prober.filter_root_moves(&position, &legal) {
                assert!(
                    filter.moves.iter().all(|kept| legal.contains(kept)),
                    "mutant {mutant} kept an illegal root move"
                );
            }
        }
    }
    // Both outcomes must be common, or the mutants never reached the decoder.
    assert!(verdicts.iter().all(|&count| count >= 2_000), "{verdicts:?}");
}

/// Used for drawing deterministic pseudo-random numbers in the sweep below.
struct Sweep(u64);

impl Sweep {
    /// Used for the next value below `bound`.
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(self.0 >> 33).unwrap_or(0) % bound
    }
}

/// Used for the game-theoretic value of a verdict, ignoring the fifty-move rule.
///
/// A cursed win is a win and a blessed loss is a loss once the rule is set
/// aside, which is what makes the negamax identity below exact.
fn outcome(wdl: Wdl) -> i32 {
    match wdl {
        Wdl::Win | Wdl::CursedWin => 1,
        Wdl::Draw => 0,
        Wdl::Loss | Wdl::BlessedLoss => -1,
    }
}

/// Serializes the drawn pieces as the board field for the core FEN parser.
fn endgame_board_fen(board: &[Option<Piece>; 64]) -> String {
    let mut fen = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match board[rank * 8 + file] {
                None => empty += 1,
                Some(piece) => {
                    if empty > 0 {
                        fen.push_str(&empty.to_string());
                        empty = 0;
                    }
                    let letter = match piece.kind {
                        PieceKind::Pawn => 'p',
                        PieceKind::Knight => 'n',
                        PieceKind::Bishop => 'b',
                        PieceKind::Rook => 'r',
                        PieceKind::Queen => 'q',
                        PieceKind::King => 'k',
                    };
                    fen.push(if piece.color == Color::White {
                        letter.to_ascii_uppercase()
                    } else {
                        letter
                    });
                }
            }
        }
        if empty > 0 {
            fen.push_str(&empty.to_string());
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    fen
}

/// Draws a legal three-to-five-man position. En-passant samples come from
/// played double pushes with a legal capture, and quiet samples vary the clock.
///
/// # Arguments
///
/// * `sweep` - the generator
///
/// # Returns
///
/// A position without castling rights, or `None` for a rejected sample.
fn random_endgame(sweep: &mut Sweep) -> Option<Position> {
    let mut board = [None; 64];
    let kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
    ];
    let white_king = sweep.below(64);
    let black_king = sweep.below(64);
    if white_king == black_king {
        return None;
    }
    let (white_rank, white_file) = (white_king / 8, white_king % 8);
    let (black_rank, black_file) = (black_king / 8, black_king % 8);
    if white_rank.abs_diff(black_rank) <= 1 && white_file.abs_diff(black_file) <= 1 {
        return None;
    }
    board[white_king] = Some(Piece::new(Color::White, PieceKind::King));
    board[black_king] = Some(Piece::new(Color::Black, PieceKind::King));
    let mover = if sweep.below(2) == 0 {
        Color::White
    } else {
        Color::Black
    };
    let double_push = if sweep.below(8) == 0 {
        let file = sweep.below(8);
        let other = match file {
            0 => 1,
            7 => 6,
            _ => file - 1 + 2 * sweep.below(2),
        };
        let (start, finish) = if mover == Color::White {
            (2, 4)
        } else {
            (7, 5)
        };
        for (square, color) in [
            ((start - 1) * 8 + file, mover),
            ((finish - 1) * 8 + other, mover.opposite()),
        ] {
            if board[square]
                .replace(Piece::new(color, PieceKind::Pawn))
                .is_some()
            {
                return None;
            }
        }
        let file = char::from(b'a' + u8::try_from(file).unwrap());
        Some(format!("{file}{start}{file}{finish}"))
    } else {
        None
    };
    let extra = if double_push.is_some() {
        sweep.below(2)
    } else {
        1 + sweep.below(3)
    };
    for _ in 0..extra {
        let square = sweep.below(64);
        if board[square].is_some() {
            return None;
        }
        let kind = kinds[sweep.below(kinds.len())];
        let color = if sweep.below(2) == 0 {
            Color::White
        } else {
            Color::Black
        };
        if kind == PieceKind::Pawn && !(8..56).contains(&square) {
            return None;
        }
        board[square] = Some(Piece::new(color, kind));
    }

    let fen = endgame_board_fen(&board);
    let side = if mover == Color::White { 'w' } else { 'b' };
    // Keep the one-ply roots below the fifty-move boundary so the raw WDL
    // identities hold. Dedicated clock-boundary tests cover adjudication.
    let clock = if sweep.below(2) == 0 {
        0
    } else {
        1 + sweep.below(40)
    };
    let mut position = Position::from_fen(&format!("{fen} {side} - - {clock} 1")).ok()?;
    // The side that just moved may not be left in check.
    if position.in_check(mover.opposite()) {
        return None;
    }
    if let Some(push) = double_push {
        let mv = position.parse_uci_move(&push).ok()?;
        position.make_move(mv).ok()?;
        let ep = position.en_passant_square()?;
        if !position.legal_moves().into_iter().any(|mv| {
            mv.to() == ep
                && position.is_capture(mv)
                && position.piece_at(mv.from())
                    == Some(Piece::new(mover.opposite(), PieceKind::Pawn))
        }) {
            return None;
        }
    }
    Some(position)
}

/// Requires a WDL answer for every position the sweep admits.
fn required_wdl(prober: &mut Prober, position: &mut Position) -> Wdl {
    prober
        .probe_wdl(position)
        .unwrap_or_else(|| panic!("WDL probe failed for {}", position.to_fen()))
}

/// Requires a DTZ answer independently of the WDL fallback used in search.
fn required_dtz(prober: &mut Prober, position: &mut Position) -> i32 {
    prober
        .probe_dtz(position)
        .unwrap_or_else(|| panic!("DTZ probe failed for {}", position.to_fen()))
}

/// Requires DTZ to rank every offered move before checking the public filter.
fn required_root_filter(
    prober: &mut Prober,
    position: &Position,
    moves: &[Move],
) -> super::RootFilter {
    assert!(
        prober
            .rank_with_dtz(&mut position.clone(), moves, &[], &mut Vec::new())
            .is_some(),
        "root DTZ probe failed for {}",
        position.to_fen()
    );
    prober
        .filter_root_moves(position, moves)
        .unwrap_or_else(|| panic!("root filter failed for {}", position.to_fen()))
}

/// Used for verifying the real tables against the one identity that needs no
/// oracle: a position's value is the best its moves can do.
///
/// `real_set_probes_match_known_endgame_theory` checks four textbook positions,
/// which pins the orientation but not the decoder. This walks random three- to
/// five-man positions and requires `WDL(p) == max over legal moves of
/// -WDL(child)`, with a checkmate losing and a stalemate drawing. Ignoring the
/// fifty-move rule — cursed wins counted as wins, blessed losses as losses —
/// makes that identity exact, and every index, symmetry, mirroring or
/// block-decode error breaks it somewhere.
#[test]
#[ignore = "requires a downloaded Syzygy set via JANUS_SYZYGY_PATH"]
fn real_set_wdl_is_the_negamax_of_its_children() {
    let Some(mut prober) = real_set_prober(false) else {
        return;
    };

    let mut sweep = Sweep(0x5379_7a79_6779_0001);
    let (mut checked, mut terminal, mut children) = (0, 0, 0);
    let mut en_passant = [0; 2];
    let mut nonzero_clock = 0;
    let mut drawn = 0;
    for _ in 0..200_000 {
        if checked >= 2_000 {
            break;
        }
        let Some(mut position) = random_endgame(&mut sweep) else {
            continue;
        };
        let parent = required_wdl(&mut prober, &mut position);
        if position.en_passant_square().is_some() {
            en_passant[position.side_to_move().index()] += 1;
        }
        nonzero_clock += usize::from(position.halfmove_clock() != 0);
        let moves = position.legal_moves();
        if moves.is_empty() {
            let expected = if position.in_check(position.side_to_move()) {
                -1
            } else {
                0
            };
            assert_eq!(
                outcome(parent),
                expected,
                "terminal position {} probed {parent:?}",
                position.to_fen()
            );
            terminal += 1;
            checked += 1;
            continue;
        }
        let mut best = i32::MIN;
        for mv in &moves {
            let undo = position.make_move(*mv).expect("a legal move must apply");
            let child = required_wdl(&mut prober, &mut position);
            position.unmake_move(*mv, undo);
            children += 1;
            best = best.max(-outcome(child));
        }
        assert_eq!(
            outcome(parent),
            best,
            "{} probed {parent:?} but its moves reach {best}",
            position.to_fen()
        );
        if outcome(parent) == 0 {
            drawn += 1;
        }
        checked += 1;
    }

    // The sweep has to have covered real work, not just drawn king walks.
    assert!(checked >= 2_000, "only {checked} positions were probed");
    assert!(children >= 10_000, "only {children} child probes were made");
    assert!(terminal >= 1, "no terminal position was drawn");
    assert!(
        drawn < checked,
        "every position was a draw, so nothing distinguished the tables"
    );
    assert!(
        en_passant.iter().all(|&count| count >= 20),
        "{en_passant:?}"
    );
    assert!(nonzero_clock >= 500, "{nonzero_clock} nonzero clocks");
    println!("Syzygy WDL: {checked} positions, {children} children, {en_passant:?} en passant by side, {nonzero_clock} nonzero clocks");
}

/// Used for verifying that DTZ and the root filter agree with WDL on real
/// tables.
///
/// Three properties, over the same sweep as the negamax test. DTZ's sign is the
/// verdict; the hundred-ply boundary is exactly where a win becomes cursed and a
/// loss blessed; and every move the root filter keeps preserves the outcome,
/// which is the property the search actually relies on.
#[test]
#[ignore = "requires a downloaded Syzygy set via JANUS_SYZYGY_PATH"]
fn real_set_dtz_and_root_filter_agree_with_wdl() {
    let Some(mut prober) = real_set_prober(false) else {
        return;
    };

    let mut sweep = Sweep(0x4454_5a5f_726f_6f74);
    let (mut checked, mut filtered, mut decisive) = (0, 0, 0);
    for _ in 0..200_000 {
        if checked >= 2_000 {
            break;
        }
        let Some(mut position) = random_endgame(&mut sweep) else {
            continue;
        };
        let wdl = required_wdl(&mut prober, &mut position);
        let dtz = required_dtz(&mut prober, &mut position);
        let fen = position.to_fen();
        match wdl {
            Wdl::Win => assert!(0 < dtz && dtz <= 100, "{fen}: win with dtz {dtz}"),
            Wdl::CursedWin => {
                assert!(dtz > 100, "{fen}: cursed win with dtz {dtz}");
            }
            Wdl::Draw => assert_eq!(dtz, 0, "{fen}: draw with dtz {dtz}"),
            Wdl::BlessedLoss => {
                assert!(dtz < -100, "{fen}: blessed loss with dtz {dtz}");
            }
            Wdl::Loss => assert!((-100..=-1).contains(&dtz), "{fen}: loss with dtz {dtz}"),
        }
        if outcome(wdl) != 0 {
            decisive += 1;
        }

        let legal = position.legal_moves();
        if !legal.is_empty() {
            let filter = required_root_filter(&mut prober, &position, &legal);
            assert!(!filter.moves.is_empty(), "{fen}: filter kept no move");
            for mv in &filter.moves {
                let undo = position.make_move(*mv).expect("a legal move must apply");
                let child = required_wdl(&mut prober, &mut position);
                position.unmake_move(*mv, undo);
                assert_eq!(
                    outcome(wdl),
                    -outcome(child),
                    "{fen}: kept {mv} into a {child:?} from a {wdl:?}"
                );
            }
            filtered += 1;
        }
        checked += 1;
    }

    assert!(checked >= 2_000, "only {checked} positions were probed");
    assert!(
        filtered >= 1_500,
        "the root filter ran on only {filtered} positions"
    );
    assert!(decisive >= 250, "only {decisive} positions were decisive");
    golden::check(&mut prober, golden::FULL);
    golden::check(&mut prober, golden::EN_PASSANT);
    println!("Syzygy DTZ: {checked} positions, {filtered} roots, {decisive} decisive");
}

/// Used for verifying that the root filter never leaves the move list it was
/// handed, and never changes its mind about a move because of one it was not
/// offered.
///
/// The search applies `go searchmoves` **before** tablebase filtering: the
/// whitelist becomes `legal_moves`, and the filter ranks that subset. So an
/// operator who excludes a move can only be obeyed if the filter respects its
/// argument. A filter that re-generated the legal moves, or fell back to all of
/// them when the subset ranked badly, would play a move the operator ruled out
/// — silently, and only in positions inside the tables.
///
/// Two properties, over the same sweep as the tests above:
///
/// * every kept move was offered, and at least one is kept;
/// * when the subset contains a move the unrestricted filter kept, the
///   restricted filter keeps **exactly** those — restricting the input to a
///   superset of the winners cannot change which of them win. Rank maximality
///   says that must hold; a filter that ignored its argument would not.
#[test]
#[ignore = "requires a downloaded Syzygy set via JANUS_SYZYGY_PATH"]
fn real_set_root_filter_stays_inside_the_moves_it_was_given() {
    let Some(mut prober) = real_set_prober(false) else {
        return;
    };

    let mut sweep = Sweep(0x5375_6273_6574_0001);
    let (mut checked, mut agreed, mut singletons) = (0, 0, 0);
    for _ in 0..200_000 {
        if checked >= 1_000 {
            break;
        }
        let Some(position) = random_endgame(&mut sweep) else {
            continue;
        };
        let legal = position.legal_moves();
        if legal.len() < 2 {
            continue;
        }
        let full = required_root_filter(&mut prober, &position, &legal);
        // A whitelist a GUI could plausibly send: a random non-empty subset,
        // sometimes a single move, which is the case an operator uses to force
        // a line and the one where an ignored argument is most visible.
        let subset: Vec<Move> = if sweep.below(4) == 0 {
            vec![legal[sweep.below(legal.len())]]
        } else {
            let kept: Vec<Move> = legal
                .iter()
                .copied()
                .filter(|_| sweep.below(2) == 0)
                .collect();
            if kept.is_empty() {
                continue;
            }
            kept
        };
        if subset.len() == 1 {
            singletons += 1;
        }
        let fen = position.to_fen();
        let spell = |moves: &[Move]| {
            moves
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<String>>()
                .join(" ")
        };
        let restricted = required_root_filter(&mut prober, &position, &subset);
        assert!(!restricted.moves.is_empty(), "{fen}: filter kept no move");
        for mv in &restricted.moves {
            assert!(
                subset.contains(mv),
                "{fen}: kept {mv}, which was not among {}",
                spell(&subset)
            );
        }
        let offered_winners: Vec<Move> = full
            .moves
            .iter()
            .copied()
            .filter(|mv| subset.contains(mv))
            .collect();
        if !offered_winners.is_empty() {
            assert_eq!(
                restricted.moves,
                offered_winners,
                "{fen}: restricting to {} changed which of {} are kept",
                spell(&subset),
                spell(&full.moves)
            );
            agreed += 1;
        }
        checked += 1;
    }

    assert!(checked >= 1_000, "only {checked} positions were filtered");
    assert!(singletons >= 100, "only {singletons} one-move whitelists");
    assert!(
        agreed >= 500,
        "only {agreed} subsets contained an unrestricted winner"
    );
    println!("Syzygy root: {checked} restrictions, {singletons} singletons, {agreed} containing a winner");
}

/// Used for probing a real three-to-five-men set when one is available.
///
/// Requires `JANUS_SYZYGY_PATH` to name the directory holding the
/// `.rtbw`/`.rtbz` files; run with
/// `JANUS_SYZYGY_PATH=/path/to/tables cargo test -p janus-engine --release -- --ignored syzygy`.
#[test]
#[ignore = "requires a downloaded Syzygy set via JANUS_SYZYGY_PATH"]
fn real_set_probes_match_known_endgame_theory() {
    let Some(mut prober) = real_set_prober(true) else {
        return;
    };
    golden::check(&mut prober, golden::CI);
    golden::check(&mut prober, golden::EN_PASSANT);

    // KQvK is a win for the queen's side and a loss for the bare king.
    let mut wtm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut wtm), Some(Wdl::Win));
    let dtz = prober.probe_dtz(&mut wtm).unwrap();
    assert!(dtz > 0, "winning DTZ must be positive, got {dtz}");
    let mut btm = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 b - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut btm), Some(Wdl::Loss));

    // KRvK wins; a lone minor piece cannot force a win.
    let mut rook_endgame = Position::from_fen("8/8/4k3/8/8/8/8/R3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut rook_endgame), Some(Wdl::Win));
    let mut knight = Position::from_fen("8/8/4k3/8/8/8/8/N3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut knight), Some(Wdl::Draw));
    let mut bishop = Position::from_fen("8/8/4k3/8/8/8/8/B3K3 w - - 0 1").unwrap();
    assert_eq!(prober.probe_wdl(&mut bishop), Some(Wdl::Draw));

    // Root filtering in a drawn capture position keeps the capture.
    let root = Position::from_fen("8/8/8/3k4/3Q4/8/8/1K6 b - - 0 1").unwrap();
    let legal = root.legal_moves();
    let filter = prober.filter_root_moves(&root, &legal).unwrap();
    assert!(filter.moves.iter().any(|mv| mv.to_string() == "d5d4"));
}

/// A decisive WDL probe constrains the score even inside the PV window.
#[test]
fn interior_tablebase_bound_survives_an_open_window() {
    // The four-man root is outside the registry. QxP reaches a zero-clock
    // KQvK child with Black to move and no way to capture the queen.
    let position = Position::from_fen("4k3/8/8/8/8/8/p7/Q3K3 w - - 0 1").unwrap();
    let capture = position
        .legal_moves()
        .into_iter()
        .find(|mv| mv.to_string() == "a1a2")
        .unwrap();
    for (white_wdl, black_wdl, expected) in [(4, 0, TB_WIN_SCORE - 1), (0, 4, -TB_WIN_SCORE + 1)] {
        // The reversed synthetic values exercise a lower bound at the child.
        let tables = config(kqvk_registry(
            single_value_kqvk_wdl(white_wdl, black_wdl),
            None,
        ));
        for depth in [3, 6] {
            let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 12);
            searcher.set_syzygy(Some(&tables));
            let result = searcher
                .search_request(
                    crate::SearchRequest {
                        root_moves: Some(&[capture]),
                        ..crate::SearchRequest::new(
                            &position,
                            SearchLimits::depth(depth),
                            &std::sync::atomic::AtomicBool::new(false),
                        )
                    },
                    |_| {},
                )
                .map(|mut lines| lines.remove(0))
                .unwrap();
            assert_eq!(result.depth, depth);
            assert!(result.tb_hits > 0);
            assert_eq!(result.best_move, Some(capture));
            assert_eq!(result.principal_variation.first().copied(), Some(capture));
            let mut replay = position.clone();
            for mv in result.principal_variation {
                assert!(replay.legal_moves().contains(&mv), "illegal PV move {mv}");
                replay.make_move(mv).unwrap();
            }
            assert_eq!(
                result.score, expected,
                "depth {depth}, raw WDL ({white_wdl}, {black_wdl})"
            );
        }
    }
}

/// A searched mate can improve on a WDL win inside the PV window.
#[test]
fn interior_tablebase_bound_yields_to_searched_mate() {
    // Kxa8 leaves a zero-clock KQvK child in which White can mate in one.
    let position = Position::from_fen("Nk6/8/1K6/2Q5/8/8/8/8 b - - 0 1").unwrap();
    let capture = position
        .legal_moves()
        .into_iter()
        .find(|mv| mv.to_string() == "b8a8")
        .unwrap();
    let tables = config(kqvk_registry(single_value_kqvk_wdl(4, 0), None));
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    searcher.set_syzygy(Some(&tables));
    let result = searcher
        .search_request(
            crate::SearchRequest {
                root_moves: Some(&[capture]),
                ..crate::SearchRequest::new(
                    &position,
                    SearchLimits::depth(3),
                    &std::sync::atomic::AtomicBool::new(false),
                )
            },
            |_| {},
        )
        .map(|mut lines| lines.remove(0))
        .unwrap();
    assert!(result.tb_hits > 0);
    assert_eq!(result.score, -MATE_SCORE + 2);
    assert_eq!(result.best_move, Some(capture));
    assert_eq!(result.principal_variation.len(), 2);
    assert_eq!(result.principal_variation[0], capture);
    let mut replay = position;
    for mv in result.principal_variation {
        assert!(replay.legal_moves().contains(&mv), "illegal PV move {mv}");
        replay.make_move(mv).unwrap();
    }
    assert!(replay.in_check(Color::Black));
    assert!(replay.legal_moves().is_empty());
}

/// Used for checking that tablebase reconfiguration discards prior verdicts.
#[test]
fn syzygy_reconfiguration_discards_cached_verdicts() {
    let drawn = config(kqvk_registry(single_value_kqvk_wdl(2, 2), None));
    let winning = config(kqvk_registry(single_value_kqvk_wdl(4, 0), None));
    let cursed = config(kqvk_registry(single_value_kqvk_wdl(3, 1), None));
    let mut ignore_rule50 = cursed.clone();
    ignore_rule50.rule50 = false;
    let mut disabled_limit = drawn.clone();
    disabled_limit.probe_limit = 0;
    let mut deeper = drawn.clone();
    deeper.probe_depth = 20;
    // The four-man root is outside the synthetic registry. The capture
    // reaches a zero-clock child eligible for an interior tablebase probe.
    let position = Position::from_fen("4k3/8/8/8/8/8/p7/Q3K3 w - - 0 1").unwrap();
    let capture = position
        .legal_moves()
        .into_iter()
        .find(|mv| mv.to_string() == "a1a2")
        .unwrap();
    for (initial, replacement) in [
        (&drawn, None),
        (&drawn, Some(&winning)),
        (&cursed, Some(&ignore_rule50)),
        (&drawn, Some(&disabled_limit)),
        (&drawn, Some(&deeper)),
    ] {
        let mut searcher = AlphaBeta::with_tt_entries(Classical, 1 << 12);
        searcher.set_syzygy(Some(initial));
        let warm = searcher
            .search_request(
                crate::SearchRequest {
                    root_moves: Some(&[capture]),
                    ..crate::SearchRequest::new(
                        &position,
                        SearchLimits::depth(3),
                        &std::sync::atomic::AtomicBool::new(false),
                    )
                },
                |_| {},
            )
            .map(|mut lines| lines.remove(0))
            .unwrap();
        assert!(warm.tb_hits > 0);
        assert!(warm.score.abs() <= 2);
        searcher.set_syzygy(replacement);
        let actual = searcher
            .search_request(
                crate::SearchRequest {
                    root_moves: Some(&[capture]),
                    ..crate::SearchRequest::new(
                        &position,
                        SearchLimits::depth(3),
                        &std::sync::atomic::AtomicBool::new(false),
                    )
                },
                |_| {},
            )
            .map(|mut lines| lines.remove(0))
            .unwrap();
        let mut fresh = AlphaBeta::with_tt_entries(Classical, 1 << 12);
        fresh.set_syzygy(replacement);
        let expected = fresh
            .search_request(
                crate::SearchRequest {
                    root_moves: Some(&[capture]),
                    ..crate::SearchRequest::new(
                        &position,
                        SearchLimits::depth(3),
                        &std::sync::atomic::AtomicBool::new(false),
                    )
                },
                |_| {},
            )
            .map(|mut lines| lines.remove(0))
            .unwrap();
        assert!(expected.score > 500);
        assert_eq!(actual.score, expected.score);
        assert_eq!(actual.nodes, expected.nodes);
        assert_eq!(actual.principal_variation, expected.principal_variation);
        assert_eq!(actual.tb_hits, expected.tb_hits);
    }
}

/// Used for checking that a DTZ lookup stays inside its outcome's value map.
fn assert_mapped_dtz_sequence_length(wide: bool) {
    let root = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    for valid_win in [false, true] {
        let mut bytes = vec![0xD7, 0x66, 0x0C, 0xA5, 1, 0, 5, 6, 14, 0];
        bytes.extend([0x82 | if wide { 0x10 } else { 0 }, 0]);
        // Raw DTZ zero selects the first win value. An empty selected
        // map must not read the following loss map's count as that value.
        // Unused empty outcome maps are valid and must remain accepted.
        let maps: [&[u16]; 4] = if valid_win {
            [&[7], &[], &[], &[]]
        } else {
            [&[], &[4], &[6], &[8]]
        };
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
        let tables = kqvk_registry(single_value_kqvk_wdl(4, 0), Some(pad_table(bytes)));
        let mut prober = Prober::new(&config(tables));
        let mut position = root.clone();
        assert_eq!(
            prober.probe_dtz(&mut position),
            valid_win.then_some(15),
            "wide={wide}, valid_win={valid_win}"
        );
        assert_eq!(position, root);
    }
}

/// Used for refusing a narrow DTZ map lookup beyond its outcome sequence.
#[test]
fn mapped_dtz_respects_each_outcome_sequence_length_narrow() {
    assert_mapped_dtz_sequence_length(false);
}

/// Used for refusing a wide DTZ map lookup beyond its outcome sequence.
#[test]
fn mapped_dtz_respects_each_outcome_sequence_length_wide() {
    assert_mapped_dtz_sequence_length(true);
}

/// Never send a move from a different board to `make_move` or the move scorer.
#[test]
fn prepared_syzygy_root_rechecks_the_position() {
    let tables = config(kqvk_registry(single_value_kqvk_wdl(4, 0), None));
    let first = Position::from_fen("8/8/8/3k4/3Q4/8/8/1K6 b - - 0 1").unwrap();
    let second = Position::from_fen("8/8/8/4k3/4Q3/8/8/1K6 b - - 0 1").unwrap();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1024);
    searcher.set_syzygy(Some(&tables));
    let prepared = searcher
        .prepare_syzygy_root(&crate::SearchRequest::new(
            &first,
            SearchLimits::depth(2),
            &stop,
        ))
        .unwrap()
        .unwrap();
    let result = searcher
        .search_request_with_syzygy_root(
            crate::SearchRequest::new(&second, SearchLimits::depth(2), &stop),
            Some(&prepared),
            |_| {},
        )
        .unwrap();
    assert_eq!(
        result[0].best_move,
        Some(second.parse_uci_move("e5e4").unwrap())
    );
}

/// A helper can be restricted to a different subset of the same legal moves.
#[test]
fn prepared_syzygy_root_respects_worker_whitelist() {
    let tables = config(kqvk_registry(single_value_kqvk_wdl(4, 0), None));
    let position = Position::from_fen("8/8/8/3k4/3Q4/8/8/1K6 b - - 0 1").unwrap();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 1024);
    searcher.set_syzygy(Some(&tables));
    let mut request = crate::SearchRequest::new(&position, SearchLimits::depth(3), &stop);
    let prepared = searcher.prepare_syzygy_root(&request).unwrap().unwrap();
    let allowed = [position.parse_uci_move("d5e6").unwrap()];
    request.worker_index = 1;
    request.root_moves = Some(&allowed);
    let result = searcher
        .search_request_with_syzygy_root(request, Some(&prepared), |_| {})
        .unwrap();
    assert_eq!(result[0].best_move, Some(allowed[0]));
}

/// A repetition turns the quiet alternative into a draw. Replacing the
/// tables can change its outcome even if every input move stays legal.
#[test]
fn prepared_syzygy_root_rechecks_history_and_registry() {
    let tables = config(kqvk_registry(single_value_kqvk_wdl(4, 0), None));
    let reversed = config(kqvk_registry(single_value_kqvk_wdl(0, 4), None));
    let position = Position::from_fen("8/8/8/3k4/3Q4/8/8/1K6 b - - 4 3").unwrap();
    let capture = position.parse_uci_move("d5d4").unwrap();
    let quiet = position.parse_uci_move("d5e6").unwrap();
    let mut child = position.clone();
    child.make_move(quiet).unwrap();
    let repetition = [child.key(), 0, child.key()];
    let stop = std::sync::atomic::AtomicBool::new(false);
    let moves = [capture, quiet];
    let request = |history| crate::SearchRequest {
        root_moves: Some(&moves),
        history,
        ..crate::SearchRequest::new(&position, SearchLimits::depth(3), &stop)
    };
    let mut leader = AlphaBeta::with_tt_entries(Classical, 1024);
    leader.set_syzygy(Some(&tables));
    let prepared = leader.prepare_syzygy_root(&request(&[])).unwrap().unwrap();
    for (config, history) in [(&tables, &repetition[..]), (&reversed, &[][..])] {
        let run = |root| {
            let mut worker = AlphaBeta::with_tt_entries(Classical, 1024);
            worker.set_syzygy(Some(config));
            worker
                .search_request_with_syzygy_root(request(history), root, |_| {})
                .unwrap()
                .remove(0)
        };
        let expected = run(None);
        let actual = run(Some(&prepared));
        assert_eq!(actual.best_move, expected.best_move);
        assert_eq!(actual.nodes, expected.nodes);
        assert_eq!(actual.tb_hits, expected.tb_hits);
        assert_eq!(actual.principal_variation, expected.principal_variation);
    }
}

/// A prepared ranking preserves the leader's result and credits the root
/// probes once when a helper uses the same filtered move list.
#[test]
fn prepared_syzygy_root_reports_root_probes_once() {
    let tables = config(kqvk_registry(
        single_value_kqvk_wdl(4, 0),
        Some(single_value_kqvk_dtz()),
    ));
    let position = Position::from_fen("8/8/8/3k4/3Q4/8/8/1K6 b - - 0 1").unwrap();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let request = || crate::SearchRequest::new(&position, SearchLimits::depth(3), &stop);
    let mut baseline = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    baseline.set_syzygy(Some(&tables));
    let standalone = baseline
        .search_request(request(), |_| {})
        .unwrap()
        .remove(0);

    let mut leader = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    leader.set_syzygy(Some(&tables));
    let prepared = leader.prepare_syzygy_root(&request()).unwrap().unwrap();
    let main = leader
        .search_request_with_syzygy_root(request(), Some(&prepared), |_| {})
        .unwrap()
        .remove(0);
    assert_eq!(standalone.tb_hits, main.tb_hits);
    assert_eq!(standalone.best_move, main.best_move);
    assert_eq!(standalone.principal_variation, main.principal_variation);
    assert_eq!(standalone.nodes, main.nodes);

    let mut helper = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    helper.set_syzygy(Some(&tables));
    let worker = crate::SearchRequest {
        worker_index: 1,
        ..request()
    };
    let result = helper
        .search_request_with_syzygy_root(worker, Some(&prepared), |_| {})
        .unwrap()
        .remove(0);
    assert_eq!(result.best_move, main.best_move);
    assert_eq!(result.tb_hits, 0);
}
