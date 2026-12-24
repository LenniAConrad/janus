//! Convenience calls for single-line searches.
//! All search preparation and iterative deepening belong to [`AlphaBeta::search_request`].

use super::{
    AlphaBeta, AtomicBool, Position, SearchError, SearchEvaluator, SearchInfo, SearchLimits,
    SearchRequest, SearchResult,
};

impl<E: SearchEvaluator> AlphaBeta<E> {
    /// Used for searching without an externally shared stop token or
    /// iteration callback.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `limits` - depth, node, and time budgets for the search
    ///
    /// # Returns
    ///
    /// The completed search result.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidLimits`] when `limits` is inconsistent or
    /// [`SearchError::ResourceExhausted`] when workspace admission fails.
    pub fn search(
        &mut self,
        position: &Position,
        limits: SearchLimits,
    ) -> Result<SearchResult, SearchError> {
        let stop = AtomicBool::new(false);
        self.search_with_stop(position, limits, &stop)
    }

    /// Used for searching with repetition keys for every game position
    /// preceding `position`.
    ///
    /// The keys must be chronological and use [`Position::key`]. Only entries
    /// inside the root's reversible halfmove window can affect adjudication.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    ///
    /// # Returns
    ///
    /// The completed search result.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidLimits`] when `limits` is inconsistent or
    /// [`SearchError::ResourceExhausted`] when workspace admission fails.
    pub fn search_with_history(
        &mut self,
        position: &Position,
        history: &[u64],
        limits: SearchLimits,
    ) -> Result<SearchResult, SearchError> {
        let stop = AtomicBool::new(false);
        self.search_single(
            SearchRequest {
                history,
                ..SearchRequest::new(position, limits, &stop)
            },
            |_| {},
        )
    }

    /// Used for searching while polling a caller-owned atomic stop token.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `limits` - depth, node, and time budgets for the search
    /// * `stop` - cancellation flag polled at safe search boundaries
    ///
    /// # Returns
    ///
    /// The completed search result.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidLimits`] when `limits` is inconsistent or
    /// [`SearchError::ResourceExhausted`] when workspace admission fails.
    pub fn search_with_stop(
        &mut self,
        position: &Position,
        limits: SearchLimits,
        stop: &AtomicBool,
    ) -> Result<SearchResult, SearchError> {
        self.search_single(SearchRequest::new(position, limits, stop), |_| {})
    }

    /// Adapts a single-rank request to one result and one report per callback.
    pub(super) fn search_single<F>(
        &mut self,
        request: SearchRequest<'_>,
        mut observer: F,
    ) -> Result<SearchResult, SearchError>
    where
        F: FnMut(&SearchInfo),
    {
        debug_assert_eq!(request.multi_pv, 1);
        self.search_request(request, |batch| observer(&batch[0]))
            .map(|mut results| results.remove(0))
    }
}
