//! Once-only diagnostics for failures after a table has loaded.

use super::{
    config, one_block_kqvk_wdl, pad_table, side_lists_key, single_value_kqvk_wdl, PieceKind,
    Position, Prober, Tablebases, Wdl, DTZ_MAGIC, FULL_BUFFER_LIMIT,
};
use crate::syzygy::pairs::{FLAG_MAPPED, FLAG_SINGLE_VALUE};
use std::fs;
use std::path::PathBuf;

/// Isolated on-disk fixture that is cleaned up even after a failed assertion.
struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("janus-syzygy-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn damaged_block_is_reported_once() {
    let directory = Directory::new("damaged-block");
    let path = directory.0.join("KQvK.rtbw");
    let mut bytes = one_block_kqvk_wdl(&[0xFF; 4096]);
    // Keep only symbol zero. The compressed block's ones now reference a
    // missing symbol, which cannot be detected from the header alone.
    let block_start = bytes.len() - 4096 - 16;
    bytes[22] = 1; // Symbol count.
    bytes[27] = 0; // Odd symbol counts end with a pad byte.
    bytes.copy_within(30..block_start, 28);
    fs::write(&path, bytes).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(FULL_BUFFER_LIMIT + 16)
        .unwrap();

    let tables = config(Tablebases::new(directory.0.to_str().unwrap()).unwrap());
    let entry = tables
        .tables
        .entry_for(side_lists_key(&[PieceKind::Queen], &[]))
        .unwrap();
    let table = entry.wdl_table(&tables.tables).unwrap();
    assert!(table.file.memory_slice(0, 4).is_none());
    assert!(tables.tables.take_load_warnings().is_empty());

    let mut position = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    let original = position.clone();
    let mut first = Prober::new(&tables);
    let mut second = Prober::new(&tables);
    assert_eq!(first.probe_wdl(&mut position), None);
    assert_eq!(second.probe_wdl(&mut position), None);
    assert_eq!(position, original);
    assert_eq!((first.hits(), second.hits()), (0, 0));
    let warnings = tables.tables.take_load_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains(path.to_str().unwrap()), "{warnings:?}");
    assert!(
        warnings[0].contains("symbol outside symlen table"),
        "{warnings:?}"
    );
    assert_eq!(second.probe_wdl(&mut position), None);
    assert!(tables.tables.take_load_warnings().is_empty());
}

#[test]
fn root_dtz_map_error_names_only_the_dtz_file() {
    let directory = Directory::new("dtz-map-warning");
    let wdl_path = directory.0.join("KQvK.rtbw");
    let dtz_path = directory.0.join("KQvK.rtbz");
    fs::write(&wdl_path, single_value_kqvk_wdl(4, 0)).unwrap();
    let mut dtz = DTZ_MAGIC.to_vec();
    dtz.extend([1, 0, 5, 6, 14, 0]);
    // Store white to move, with a raw distance of zero that cannot be
    // resolved against the empty outcome maps.
    dtz.extend([FLAG_SINGLE_VALUE | FLAG_MAPPED, 0]);
    dtz.extend([0; 4]);
    fs::write(&dtz_path, pad_table(dtz)).unwrap();

    let tables = config(Tablebases::new(directory.0.to_str().unwrap()).unwrap());
    let root = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
    let mut prober = Prober::new(&tables);
    let legal = root.legal_moves();
    // The DTZ probe of a black-to-move child reaches the file through its
    // one-ply side-to-move recovery. WDL can still rank the root moves.
    let ranking = prober.filter_root_moves(&root, &legal).unwrap();
    assert!(!ranking.moves.is_empty());
    assert_eq!(ranking.search_cardinality, 3);
    let mut position = root.clone();
    assert_eq!(prober.probe_wdl(&mut position), Some(Wdl::Win));
    let warnings = tables.tables.take_load_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains(dtz_path.to_str().unwrap()),
        "{warnings:?}"
    );
    assert!(
        warnings[0].contains("DTZ value exceeds its outcome map length"),
        "{warnings:?}"
    );
    assert_eq!(prober.probe_dtz(&mut position), None);
    assert_eq!(position, root);
    assert!(tables.tables.take_load_warnings().is_empty());
}
