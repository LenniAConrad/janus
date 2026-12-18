//! Public per-searcher cache sizing must reach fallible admission even for extreme inputs.

use janus_core::Position;
use janus_engine::{eval_cache_size_for_threads, AlphaBeta, Classical, SearchError, SearchLimits};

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
