//! Retry generations at the ordinary alpha-beta worker entry points.

use super::{
    config, single_value_kqvk_wdl, AlphaBeta, Classical, Position, Prober, Tablebases, Wdl,
};
use crate::{SearchLimits, SearchRequest};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

const TABLE_NAME: &str = "KQvK.rtbw";
const KQVK_FEN: &str = "4k3/8/8/8/8/8/8/Q3K3 w - - 0 1";

struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("janus-syzygy-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn table_path(&self) -> PathBuf {
        self.0.join(TABLE_NAME)
    }

    fn write_table(&self) {
        fs::write(self.table_path(), single_value_kqvk_wdl(4, 0)).unwrap();
    }

    fn replace_with_loop(&self) {
        fs::remove_file(self.table_path()).unwrap();
        // Looking up the registered path now fails with a retryable loop error.
        symlink(TABLE_NAME, self.table_path()).unwrap();
    }

    fn repair(&self) {
        fs::remove_file(self.table_path()).unwrap();
        self.write_table();
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn prepared_workers_share_one_retry_generation() {
    let directory = Directory::new("prepared-generation");
    directory.write_table();
    let tables = config(Tablebases::new(directory.0.to_str().unwrap()).unwrap());
    directory.replace_with_loop();
    let position = Position::from_fen(KQVK_FEN).unwrap();
    let mut prober = Prober::new(&tables);
    assert_eq!(prober.probe_wdl(&mut position.clone()), None);
    assert_eq!(tables.tables.open_attempts(), 1);

    let stop = AtomicBool::new(false);
    let request = || SearchRequest::new(&position, SearchLimits::depth(2), &stop);
    let mut leader = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    let mut helper = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    leader.set_syzygy(Some(&tables));
    helper.set_syzygy(Some(&tables));
    let prepared = leader.prepare_syzygy_root(&request()).unwrap().unwrap();
    assert_eq!(tables.tables.open_attempts(), 2);
    directory.repair();

    let helper_result = helper
        .search_request_with_syzygy_root(
            SearchRequest {
                worker_index: 1,
                ..request()
            },
            Some(&prepared),
            |_| {},
        )
        .unwrap();
    assert_eq!(helper_result[0].tb_hits, 0);
    assert_eq!(prober.probe_wdl(&mut position.clone()), None);
    assert_eq!(tables.tables.open_attempts(), 2);

    let leader_result = leader
        .search_request_with_syzygy_root(request(), Some(&prepared), |_| {})
        .unwrap();
    assert_eq!(leader_result[0].tb_hits, 0);
    assert_eq!(prober.probe_wdl(&mut position.clone()), None);
    assert_eq!(tables.tables.open_attempts(), 2);

    let standalone = leader.search_request(request(), |_| {}).unwrap();
    assert!(standalone[0].tb_hits > 0);
    assert_eq!(tables.tables.open_attempts(), 3);
    assert_eq!(prober.probe_wdl(&mut position.clone()), Some(Wdl::Win));
}

#[test]
fn unranked_preparation_also_advances_retry_generation() {
    let kqvk = Position::from_fen(KQVK_FEN).unwrap();
    for (name, root, multi_pv) in [
        ("outside-tables", Position::start(), 1),
        ("multipv", kqvk.clone(), 2),
    ] {
        let directory = Directory::new(name);
        directory.write_table();
        let tables = config(Tablebases::new(directory.0.to_str().unwrap()).unwrap());
        directory.replace_with_loop();
        let mut prober = Prober::new(&tables);
        assert_eq!(prober.probe_wdl(&mut kqvk.clone()), None);
        directory.repair();

        let stop = AtomicBool::new(false);
        let mut leader = AlphaBeta::with_tt_entries(Classical, 1 << 12);
        leader.set_syzygy(Some(&tables));
        let request = SearchRequest {
            multi_pv,
            ..SearchRequest::new(&root, SearchLimits::depth(2), &stop)
        };
        assert!(leader.prepare_syzygy_root(&request).unwrap().is_some());
        assert_eq!(tables.tables.open_attempts(), 1, "{name}");
        assert_eq!(
            prober.probe_wdl(&mut kqvk.clone()),
            Some(Wdl::Win),
            "{name}"
        );
        assert_eq!(tables.tables.open_attempts(), 2, "{name}");
    }
}

#[test]
fn further_searches_do_not_retry_an_exhausted_table() {
    let directory = Directory::new("exhausted-generation");
    directory.write_table();
    let tables = config(Tablebases::new(directory.0.to_str().unwrap()).unwrap());
    directory.replace_with_loop();
    let position = Position::from_fen(KQVK_FEN).unwrap();
    let stop = AtomicBool::new(false);
    let request = || SearchRequest::new(&position, SearchLimits::depth(2), &stop);
    let mut leader = AlphaBeta::with_tt_entries(Classical, 1 << 12);
    leader.set_syzygy(Some(&tables));

    for attempts in 1..=3 {
        let result = leader.search_request(request(), |_| {}).unwrap();
        assert_eq!(result[0].tb_hits, 0);
        assert_eq!(tables.tables.open_attempts(), attempts);
    }

    directory.repair();
    let result = leader.search_request(request(), |_| {}).unwrap();
    assert_eq!(result[0].tb_hits, 0);
    assert_eq!(tables.tables.open_attempts(), 3);
}
