//! Convenience calls for existing single-line, restricted and ranked callers.
//! All search preparation and iterative deepening belong to [`AlphaBeta::search_request`].

use super::{
    AlphaBeta, AtomicBool, Move, Position, SearchError, SearchEvaluator, SearchInfo, SearchLimits,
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
        self.search_with_history_and_observer(position, &[], limits, &stop, |_| {})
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
        self.search_with_history_and_observer(position, history, limits, &stop, |_| {})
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
        self.search_with_history_and_observer(position, &[], limits, stop, |_| {})
    }

    /// Used for searching and reporting every fully completed depth to
    /// `observer`.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `limits` - depth, node, and time budgets for the search
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `observer` - callback receiving one report per completed depth
    ///
    /// # Returns
    ///
    /// The completed search result.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidLimits`] when `limits` is inconsistent or
    /// [`SearchError::ResourceExhausted`] when workspace admission fails.
    pub fn search_with_observer<F>(
        &mut self,
        position: &Position,
        limits: SearchLimits,
        stop: &AtomicBool,
        observer: F,
    ) -> Result<SearchResult, SearchError>
    where
        F: FnMut(&SearchInfo),
    {
        self.search_with_history_and_observer(position, &[], limits, stop, observer)
    }

    /// Used for searching with game history and reporting every completed
    /// depth.
    ///
    /// When [`SearchLimits::progress_interval`] is set, the observer also
    /// receives progress reports: [`SearchInfo`] values whose `current_move` is
    /// set, produced while an iteration is still running and never before the
    /// first one completes. They repeat the last completed iteration's score
    /// and line and must not be presented as a new result. This changes
    /// neither the search nor its result.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `observer` - callback receiving one report per completed depth
    ///
    /// # Returns
    ///
    /// The completed search result.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidLimits`] when `limits` is inconsistent or
    /// [`SearchError::ResourceExhausted`] when workspace admission fails.
    pub fn search_with_history_and_observer<F>(
        &mut self,
        position: &Position,
        history: &[u64],
        limits: SearchLimits,
        stop: &AtomicBool,
        observer: F,
    ) -> Result<SearchResult, SearchError>
    where
        F: FnMut(&SearchInfo),
    {
        self.search_single(
            SearchRequest {
                history,
                ..SearchRequest::new(position, limits, stop)
            },
            observer,
        )
    }

    /// Used for searching as an independent parallel helper with a
    /// diversified iterative-deepening schedule and no iteration callback.
    ///
    /// `worker_index` is one-based. Helpers skip deterministic depth bands so a
    /// parallel pool covers different horizons instead of repeating the main
    /// worker exactly. Shared-table helpers publish bounds but never replace
    /// the main worker's authoritative root result.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `limits` - depth, node, and time budgets for the search
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `worker_index` - one-based helper index selecting a skip schedule
    ///
    /// # Returns
    ///
    /// The completed helper search result.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidLimits`] when `limits` is inconsistent or
    /// [`SearchError::ResourceExhausted`] when workspace admission fails.
    pub fn search_as_helper(
        &mut self,
        position: &Position,
        limits: SearchLimits,
        stop: &AtomicBool,
        worker_index: usize,
    ) -> Result<SearchResult, SearchError> {
        self.search_as_helper_with_history(position, &[], limits, stop, worker_index)
    }

    /// Used for searching as a diversified helper with game repetition
    /// history.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `worker_index` - one-based helper index selecting a skip schedule
    ///
    /// # Returns
    ///
    /// The completed helper search result.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidLimits`] when `limits` is inconsistent or
    /// [`SearchError::ResourceExhausted`] when workspace admission fails.
    pub fn search_as_helper_with_history(
        &mut self,
        position: &Position,
        history: &[u64],
        limits: SearchLimits,
        stop: &AtomicBool,
        worker_index: usize,
    ) -> Result<SearchResult, SearchError> {
        self.search_single(
            SearchRequest {
                history,
                worker_index: worker_index.max(1),
                ..SearchRequest::new(position, limits, stop)
            },
            |_| {},
        )
    }

    /// Used for searching only moves in `root_moves` without an external stop
    /// token.
    ///
    /// Whitelist order and duplicates do not affect search order: legal moves
    /// retain the deterministic order produced by `janus-core`.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `limits` - depth, node, and time budgets for the search
    /// * `root_moves` - whitelist restricting the searched root moves
    ///
    /// # Returns
    ///
    /// The completed restricted search result.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidLimits`] for inconsistent limits,
    /// [`SearchError::EmptyRootMoves`] for an empty whitelist, or
    /// [`SearchError::IllegalRootMove`] when a listed move is not legal, or
    /// [`SearchError::ResourceExhausted`] when workspace admission fails.
    pub fn search_root_moves(
        &mut self,
        position: &Position,
        limits: SearchLimits,
        root_moves: &[Move],
    ) -> Result<SearchResult, SearchError> {
        let stop = AtomicBool::new(false);
        self.search_root_moves_with_observer(position, limits, root_moves, &stop, |_| {})
    }

    /// Used for searching only moves in `root_moves` and reporting completed
    /// iterations.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `limits` - depth, node, and time budgets for the search
    /// * `root_moves` - whitelist restricting the searched root moves
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `observer` - callback receiving one report per completed depth
    ///
    /// # Returns
    ///
    /// The completed restricted search result.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::search_root_moves`].
    pub fn search_root_moves_with_observer<F>(
        &mut self,
        position: &Position,
        limits: SearchLimits,
        root_moves: &[Move],
        stop: &AtomicBool,
        observer: F,
    ) -> Result<SearchResult, SearchError>
    where
        F: FnMut(&SearchInfo),
    {
        self.search_root_moves_with_history_and_observer(
            position,
            &[],
            limits,
            root_moves,
            stop,
            observer,
        )
    }

    /// Used for searching a root whitelist with game history and iteration
    /// reporting.
    ///
    /// When [`SearchLimits::progress_interval`] is set, the observer also
    /// receives progress reports: [`SearchInfo`] values whose `current_move` is
    /// set, produced while an iteration is still running and never before the
    /// first one completes. They repeat the last completed iteration's score
    /// and line and must not be presented as a new result. This changes
    /// neither the search nor its result.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    /// * `root_moves` - whitelist restricting the searched root moves
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `observer` - callback receiving one report per completed depth
    ///
    /// # Returns
    ///
    /// The completed restricted search result.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::search_root_moves`].
    pub fn search_root_moves_with_history_and_observer<F>(
        &mut self,
        position: &Position,
        history: &[u64],
        limits: SearchLimits,
        root_moves: &[Move],
        stop: &AtomicBool,
        observer: F,
    ) -> Result<SearchResult, SearchError>
    where
        F: FnMut(&SearchInfo),
    {
        self.search_single(
            SearchRequest {
                history,
                root_moves: Some(root_moves),
                ..SearchRequest::new(position, limits, stop)
            },
            observer,
        )
    }

    /// Used for searching only moves in `root_moves` as an independent
    /// parallel helper.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `limits` - depth, node, and time budgets for the search
    /// * `root_moves` - whitelist restricting the searched root moves
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `worker_index` - one-based helper index selecting a skip schedule
    ///
    /// # Returns
    ///
    /// The completed restricted helper search result.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::search_root_moves`].
    pub fn search_root_moves_as_helper(
        &mut self,
        position: &Position,
        limits: SearchLimits,
        root_moves: &[Move],
        stop: &AtomicBool,
        worker_index: usize,
    ) -> Result<SearchResult, SearchError> {
        self.search_root_moves_as_helper_with_history(
            position,
            &[],
            limits,
            root_moves,
            stop,
            worker_index,
        )
    }

    /// Used for searching a root whitelist as a helper with game repetition
    /// history.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    /// * `root_moves` - whitelist restricting the searched root moves
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `worker_index` - one-based helper index selecting a skip schedule
    ///
    /// # Returns
    ///
    /// The completed restricted helper search result.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::search_root_moves`].
    pub fn search_root_moves_as_helper_with_history(
        &mut self,
        position: &Position,
        history: &[u64],
        limits: SearchLimits,
        root_moves: &[Move],
        stop: &AtomicBool,
        worker_index: usize,
    ) -> Result<SearchResult, SearchError> {
        self.search_single(
            SearchRequest {
                history,
                worker_index: worker_index.max(1),
                root_moves: Some(root_moves),
                ..SearchRequest::new(position, limits, stop)
            },
            |_| {},
        )
    }

    /// Used for searching a complete, rank-ordered `MultiPV` batch at every
    /// finished depth.
    ///
    /// All lines share one node counter, clock, stop token, and transposition
    /// table. A depth is reported only after every requested line at that depth
    /// finishes, so observers never receive a mixture of old and new ranks.
    /// `requested_root_moves` uses the same deterministic whitelist semantics as
    /// [`Self::search_root_moves`]. When more lines are requested than there are
    /// candidate moves, the result is capped to the available move count.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `limits` - depth, node, and time budgets for the search
    /// * `requested_root_moves` - optional whitelist restricting root moves
    /// * `multi_pv` - number of ranked lines to search per depth
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `observer` - callback receiving one complete ranked batch per depth
    ///
    /// # Returns
    ///
    /// One result per ranked line. An interrupted batch keeps any ranks that
    /// finished at the new depth and fills the remaining slots with distinct
    /// previous lines or depth-zero fallbacks.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidMultiPv`] when `multi_pv` is zero and the
    /// same failures as [`Self::search_root_moves`] for limits, resources, and an
    /// optional root whitelist.
    pub fn search_multi_pv_with_observer<F>(
        &mut self,
        position: &Position,
        limits: SearchLimits,
        requested_root_moves: Option<&[Move]>,
        multi_pv: usize,
        stop: &AtomicBool,
        observer: F,
    ) -> Result<Vec<SearchResult>, SearchError>
    where
        F: FnMut(&[SearchInfo]),
    {
        self.search_multi_pv_with_history_and_observer(
            position,
            &[],
            limits,
            requested_root_moves,
            multi_pv,
            stop,
            observer,
        )
    }

    /// Used for searching a complete ranked batch with game repetition
    /// history.
    ///
    /// With [`SearchLimits::progress_interval`] set, the observer also receives
    /// progress reports as batches of exactly one [`SearchInfo`] whose
    /// `current_move` is set; complete ranked batches never carry one. A
    /// report's move number counts the lines already ranked above the line
    /// under search. Reports repeat the last completed iteration's first line
    /// and must not be presented as a new result.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    /// * `requested_root_moves` - optional whitelist restricting root moves
    /// * `multi_pv` - number of ranked lines to search per depth
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `observer` - callback receiving one complete ranked batch per depth
    ///
    /// # Returns
    ///
    /// One result per ranked line, including any ranks that finished in an
    /// interrupted batch as in [`Self::search_multi_pv_with_observer`].
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::search_multi_pv_with_observer`].
    // Public entry point; each argument is a distinct caller input (position,
    // history, budgets, root whitelist, line count, stop flag, observer).
    #[allow(clippy::too_many_arguments)]
    pub fn search_multi_pv_with_history_and_observer<F>(
        &mut self,
        position: &Position,
        history: &[u64],
        limits: SearchLimits,
        requested_root_moves: Option<&[Move]>,
        multi_pv: usize,
        stop: &AtomicBool,
        observer: F,
    ) -> Result<Vec<SearchResult>, SearchError>
    where
        F: FnMut(&[SearchInfo]),
    {
        self.search_request(
            SearchRequest {
                history,
                root_moves: requested_root_moves,
                multi_pv,
                ..SearchRequest::new(position, limits, stop)
            },
            observer,
        )
    }

    /// Used for searching a ranked helper batch with game repetition
    /// history.
    ///
    /// # Arguments
    ///
    /// * `position` - root position to search
    /// * `history` - chronological repetition keys preceding the root
    /// * `limits` - depth, node, and time budgets for the search
    /// * `requested_root_moves` - optional whitelist restricting root moves
    /// * `multi_pv` - number of ranked lines to search per depth
    /// * `stop` - cancellation flag polled at safe search boundaries
    /// * `worker_index` - one-based helper index selecting a skip schedule
    ///
    /// # Returns
    ///
    /// One result per ranked line, including any ranks that finished in an
    /// interrupted batch as in [`Self::search_multi_pv_with_observer`].
    ///
    /// # Errors
    ///
    /// Returns the same failures as
    /// [`Self::search_multi_pv_with_observer`].
    #[allow(clippy::too_many_arguments)]
    pub fn search_multi_pv_as_helper_with_history(
        &mut self,
        position: &Position,
        history: &[u64],
        limits: SearchLimits,
        requested_root_moves: Option<&[Move]>,
        multi_pv: usize,
        stop: &AtomicBool,
        worker_index: usize,
    ) -> Result<Vec<SearchResult>, SearchError> {
        self.search_request(
            SearchRequest {
                history,
                root_moves: requested_root_moves,
                multi_pv,
                worker_index: worker_index.max(1),
                ..SearchRequest::new(position, limits, stop)
            },
            |_| {},
        )
    }

    /// Adapts a single-rank request to the legacy callback and result shapes.
    fn search_single<F>(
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
