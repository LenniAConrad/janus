//! Public per-searcher cache sizing must reach fallible admission even for extreme inputs.

use janus_core::Position;
use janus_engine::{eval_cache_size_for_threads, AlphaBeta, Classical, SearchError, SearchLimits};

/// A change of bucket count or layout can only turn a hit into a recomputation.
#[test]
fn worker_cache_tiers_preserve_fixed_work_search_results() {
    let mut reference = None;
    for threads in [1, 17, 33, 65] {
        let mut engine = AlphaBeta::with_tt_entries(Classical, 1024);
        let entries = eval_cache_size_for_threads(threads);
        engine.set_eval_cache_size(entries);
        let mut result = engine
            .search(&Position::start(), SearchLimits::depth(12).with_nodes(5000))
            .unwrap();
        assert_eq!(engine.eval_cache_entries(), Some(entries));
        result.elapsed = std::time::Duration::ZERO;
        if let Some(first) = &reference {
            assert_eq!(first, &result);
        } else {
            reference = Some(result);
        }
    }
}

/// Used for verifying that a refused resize preserves resident storage and allows a later
/// valid search.
#[test]
fn oversized_cache_request_refuses_admission_and_recovers() {
    let mut searcher = AlphaBeta::with_tt_entries(Classical, 16);
    searcher.set_eval_cache_size(0);
    searcher
        .prepare_search_memory()
        .expect("small cache admits");
    let resident = searcher.eval_cache_entries();

    searcher.set_eval_cache_size(usize::MAX);
    assert_eq!(
        searcher.prepare_search_memory(),
        Err(SearchError::ResourceExhausted)
    );
    assert_eq!(searcher.eval_cache_entries(), resident);

    searcher.set_eval_cache_size(eval_cache_size_for_threads(1));
    searcher
        .prepare_search_memory()
        .expect("valid size recovers");
    let result = searcher
        .search(&Position::start(), SearchLimits::depth(1))
        .expect("search works after refused resize");
    assert!(result.best_move.is_some());
}
