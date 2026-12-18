//! The evaluator the UCI process searches with.
//!
//! One enum, `JanusEvaluator`, holds whichever evaluator family is active
//! (classical, the NNUE variants, CNN or BT4) behind the single
//! search-facing interface both search modes use, together with the `Eval`
//! option's request type and the model loader that recognises a file's family
//! from its header. The classical entry point stays in `main.rs` for the
//! release exporter.

#[cfg(any(feature = "cnn", feature = "bt4"))]
use super::lock::lock_unpoisoned;
use super::{classical_evaluate_position, SearchMode};
use janus_core::{Move, Position};
#[cfg(feature = "cnn")]
use janus_engine::CnnModel;
#[cfg(feature = "bt4")]
use janus_engine::{Bt4Backend, Bt4Network};
use janus_engine::{
    Classical, CompactNnue, Evaluator, PolicyValue, SearchEvaluator, SearchStateError, Sf19Nnue,
    Sf19NnueEvaluator, SmallNnue, UpstreamNnue, UpstreamNnueEvaluator,
};
use std::io::{self, Read, Seek, Write};
use std::sync::Arc;
#[cfg(any(feature = "cnn", feature = "bt4"))]
use std::sync::Mutex;
use std::time::Duration;

/// Concrete evaluator families exposed through the UCI `Eval` option.
///
/// Each variant names one loadable backend; [`JanusEvaluator::kind`] reports
/// which family a constructed evaluator belongs to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EvaluatorKind {
    /// Used for naming the dependency-free handcrafted evaluation.
    Classical,
    /// Used for naming Janus' compact floating-point NNUE format.
    CompactNnue,
    /// Used for naming supported Stockfish `CURRENT/BIG` NNUE containers.
    UpstreamNnue,
    /// Used for naming Stockfish 19 NNUE containers.
    ///
    /// A distinct family from [`Self::UpstreamNnue`]: different stream
    /// version, three feature sets instead of two, and different layer
    /// widths. The two share no loader.
    Sf19Nnue,
    /// Used for naming Stockfish's small `HalfKAv2_hm`-only network.
    SmallNnue,
    /// Used for naming CRTK's `LC0J` residual convolutional network.
    #[cfg(feature = "cnn")]
    Cnn,
    /// Used for naming CRTK's executable `BT4J` attention policy/value
    /// network.
    #[cfg(feature = "bt4")]
    Bt4,
}

impl EvaluatorKind {
    /// Used for retrieving the stable UCI spelling of this family in
    /// diagnostics.
    ///
    /// # Returns
    ///
    /// Static family name, e.g. `"CompactNNUE"` for [`Self::CompactNnue`].
    pub(super) const fn uci_name(self) -> &'static str {
        match self {
            Self::Classical => "Classical",
            Self::CompactNnue => "CompactNNUE",
            Self::UpstreamNnue => "UpstreamNNUE",
            Self::Sf19Nnue => "SF19NNUE",
            Self::SmallNnue => "SMALLNNUE",
            #[cfg(feature = "cnn")]
            Self::Cnn => "CNN",
            #[cfg(feature = "bt4")]
            Self::Bt4 => "BT4",
        }
    }

    /// Used for checking whether this evaluator can execute the selected
    /// search safely.
    ///
    /// BT4 and CNN require MCTS. This checks family compatibility; whether
    /// MCTS was compiled in is handled separately by the UCI coordinator.
    ///
    /// # Arguments
    ///
    /// * `mode` - search algorithm requested for the next `go`
    ///
    /// # Returns
    ///
    /// `false` for BT4 and CNN with
    /// [`SearchMode::AlphaBeta`], otherwise `true`.
    pub(super) const fn supports_search(self, mode: SearchMode) -> bool {
        !matches!(mode, SearchMode::AlphaBeta)
            || matches!(
                self,
                Self::Classical
                    | Self::CompactNnue
                    | Self::UpstreamNnue
                    | Self::Sf19Nnue
                    | Self::SmallNnue
            )
    }
}

/// Parsed evaluator request, including the backwards-compatible generic NNUE
/// alias.
///
/// Produced by [`parse_evaluator_selection`](super::options::parse_evaluator_selection) from the UCI `Eval` combo value
/// and matched against the family of the currently loaded model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EvaluatorSelection {
    /// Used for selecting the loaded file's family, or Classical when no file is loaded.
    Auto,
    /// Used for selecting one exact model family.
    Exact(EvaluatorKind),
    /// Used for selecting the loaded compact, upstream, SF19 or small NNUE model.
    AnyNnue,
}

impl EvaluatorSelection {
    /// Used for checking whether a loaded evaluator implements this
    /// selection.
    ///
    /// # Arguments
    ///
    /// * `kind` - family of the loaded evaluator
    ///
    /// # Returns
    ///
    /// `true` for [`Self::Auto`], an exact family match, or an NNUE family
    /// under [`Self::AnyNnue`]. Failed file requests are checked separately.
    pub(super) fn accepts(self, kind: EvaluatorKind) -> bool {
        match self {
            Self::Auto => true,
            Self::Exact(expected) => expected == kind,
            Self::AnyNnue => matches!(
                kind,
                EvaluatorKind::CompactNnue
                    | EvaluatorKind::UpstreamNnue
                    | EvaluatorKind::Sf19Nnue
                    | EvaluatorKind::SmallNnue
            ),
        }
    }

    /// Used for retrieving the user-facing family name for a mismatch
    /// diagnostic.
    ///
    /// # Returns
    ///
    /// The family's UCI spelling, `"Auto"`, or `"NNUE"` for [`Self::AnyNnue`].
    pub(super) const fn uci_name(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Exact(kind) => kind.uci_name(),
            Self::AnyNnue => "NNUE",
        }
    }
}

/// Used for setting the percent of a raw NNUE evaluation the search is given.
///
/// Lowering the score supplied to search raises the effective size of
/// its absolute pruning margins. A change to this scale also changes
/// search selectivity.
pub(super) const NNUE_SEARCH_SCALE_PERCENT: i32 = 100;

/// Used for converting a raw NNUE evaluation into the search's score units.
///
/// # Arguments
///
/// * `raw` - evaluator output in its own internal units
///
/// # Returns
///
/// The score the search should reason about, scaled by
/// [`NNUE_SEARCH_SCALE_PERCENT`]. The product is widened before division so
/// the current 100 % scale preserves every `i32` backend score, including
/// extreme model outputs, without overflow or a sign change. A future scale
/// outside that range saturates at the destination's limits.
pub(super) fn nnue_search_score(raw: i32) -> i32 {
    let scaled = i64::from(raw) * i64::from(NNUE_SEARCH_SCALE_PERCENT) / 100;
    i32::try_from(scaled).unwrap_or(if scaled < 0 { i32::MIN } else { i32::MAX })
}

/// Cloneable evaluator configuration shared when constructing search workers.
///
/// Clones share immutable weights through [`Arc`]. Upstream NNUE and SF19 NNUE
/// clones start without an open search path, keeping worker-local state
/// independent. CNN and BT4 instead serialize mutable inference scratch behind
/// a shared [`std::sync::Mutex`]. Loading a model only into the cache needs no clone;
/// installation and search-worker construction retain their own evaluators.
#[derive(Clone)]
pub(super) enum JanusEvaluator {
    /// Used for evaluating with the dependency-free handcrafted evaluation.
    Classical,
    /// Used for evaluating with the Janus compact NNUE network behind
    /// immutable shared weights.
    CompactNnue(Arc<CompactNnue>),
    /// Used for evaluating with a supported upstream NNUE network behind
    /// immutable shared weights.
    UpstreamNnue(UpstreamNnueEvaluator),
    /// Used for evaluating with a Stockfish 19 network behind immutable
    /// shared weights.
    ///
    /// Worker-local lazy slots maintain `HalfKA` and pawn-pair sums;
    /// `FullThreats` is rebuilt per evaluation. Cloning shares only the model.
    Sf19Nnue(Sf19NnueEvaluator),
    /// Used for evaluating with Stockfish's small network behind immutable
    /// shared weights.
    SmallNnue(Arc<SmallNnue>),
    /// Used for evaluating with the CNN model serialized behind a mutex for
    /// mutable inference scratch.
    #[cfg(feature = "cnn")]
    Cnn(Arc<Mutex<CnnModel>>),
    /// Used for evaluating with the BT4 network serialized behind a mutex
    /// for mutable inference scratch.
    #[cfg(feature = "bt4")]
    Bt4(Arc<Mutex<Bt4Network>>),
}

impl JanusEvaluator {
    /// Used for evaluating once and returning `(search_score, raw_score)` for
    /// UCI diagnostics.
    ///
    /// Stockfish-format NNUE backends supply their unscaled result directly;
    /// apply the search conversion to that value without rerunning inference.
    /// Other backends use their ordinary search evaluation for both fields.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Search score followed by the backend's unscaled score from the same call.
    pub(super) fn evaluate_with_raw(&mut self, position: &Position) -> (i32, i32) {
        let raw = match self {
            Self::UpstreamNnue(evaluator) => SearchEvaluator::evaluate(evaluator, position),
            Self::Sf19Nnue(evaluator) => SearchEvaluator::evaluate(evaluator, position),
            Self::SmallNnue(network) => network.predict(position),
            other => {
                let score = SearchEvaluator::evaluate(other, position);
                return (score, score);
            }
        };
        (nnue_search_score(raw), raw)
    }

    /// Used for retrieving the concrete model family represented by this
    /// evaluator.
    ///
    /// # Returns
    ///
    /// Matching [`EvaluatorKind`] variant.
    pub(super) const fn kind(&self) -> EvaluatorKind {
        match self {
            Self::Classical => EvaluatorKind::Classical,
            Self::CompactNnue(_) => EvaluatorKind::CompactNnue,
            Self::UpstreamNnue(_) => EvaluatorKind::UpstreamNnue,
            Self::Sf19Nnue(_) => EvaluatorKind::Sf19Nnue,
            Self::SmallNnue(_) => EvaluatorKind::SmallNnue,
            #[cfg(feature = "cnn")]
            Self::Cnn(_) => EvaluatorKind::Cnn,
            #[cfg(feature = "bt4")]
            Self::Bt4(_) => EvaluatorKind::Bt4,
        }
    }

    /// Used for running `visit` on the locked network of a neural backend.
    ///
    /// # Arguments
    ///
    /// * `visit` - closure handed the CNN or BT4 network as an
    ///   [`Evaluator`]
    ///
    /// # Returns
    ///
    /// The closure's result, or [`None`] for a backend that holds no shared
    /// network.
    fn with_network<R>(&self, visit: impl FnOnce(&mut dyn Evaluator) -> R) -> Option<R> {
        match self {
            #[cfg(feature = "cnn")]
            Self::Cnn(network) => Some(visit(&mut *lock_unpoisoned(network))),
            #[cfg(feature = "bt4")]
            Self::Bt4(network) => Some(visit(&mut *lock_unpoisoned(network))),
            Self::Classical
            | Self::CompactNnue(_)
            | Self::UpstreamNnue(_)
            | Self::Sf19Nnue(_)
            | Self::SmallNnue(_) => {
                let _ = visit;
                None
            }
        }
    }
}

impl SearchEvaluator for JanusEvaluator {
    /// Used for restricting persistent static-score reuse to audited board-only
    /// backends. History-aware policy/value networks retain the conservative
    /// default.
    fn evaluation_cache_policy(&self) -> janus_engine::evaluator::EvaluationCachePolicy {
        use janus_engine::evaluator::EvaluationCachePolicy;
        if self.kind().supports_search(SearchMode::AlphaBeta) {
            EvaluationCachePolicy::PersistentPosition
        } else {
            EvaluationCachePolicy::Disabled
        }
    }
    /// Used for evaluating a position with the currently selected backend.
    ///
    /// CNN and BT4 lock their shared network, recovering from a poisoned
    /// mutex by taking the inner value; compact NNUE output is rounded
    /// through [`compact_score`].
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Backend evaluation score as an `i32`.
    fn evaluate(&mut self, position: &Position) -> i32 {
        match self {
            Self::Classical => classical_evaluate_position(position),
            Self::CompactNnue(network) => compact_score(network.evaluate_centipawns(position)),
            Self::UpstreamNnue(evaluator) => {
                nnue_search_score(SearchEvaluator::evaluate(evaluator, position))
            }
            Self::Sf19Nnue(evaluator) => {
                nnue_search_score(SearchEvaluator::evaluate(evaluator, position))
            }
            Self::SmallNnue(network) => nnue_search_score(network.predict(position)),
            #[cfg(feature = "cnn")]
            Self::Cnn(network) => {
                let mut network = lock_unpoisoned(network);
                Evaluator::evaluate(&mut *network, position)
            }
            #[cfg(feature = "bt4")]
            Self::Bt4(network) => {
                let mut network = lock_unpoisoned(network);
                Evaluator::evaluate(&mut *network, position)
            }
        }
    }

    /// Used for initializing worker-local incremental state for `UpstreamNNUE`
    /// and `SF19NNUE`.
    ///
    /// Other backends need no search initialization and return success.
    ///
    /// # Arguments
    ///
    /// * `root` - root position of the upcoming search
    /// * `max_plies` - deepest ply the search may reach
    ///
    /// # Returns
    ///
    /// Success after the selected backend's incremental state is ready.
    ///
    /// # Errors
    ///
    /// Propagates the selected backend's search-state admission error unchanged.
    fn begin_search(&mut self, root: &Position, max_plies: usize) -> Result<(), SearchStateError> {
        match self {
            Self::UpstreamNnue(evaluator) => evaluator.begin_search(root, max_plies),
            Self::Sf19Nnue(evaluator) => evaluator.begin_search(root, max_plies),
            _ => Ok(()),
        }
    }

    /// Used for reporting whether the selected evaluator opened move-aligned
    /// state.
    ///
    /// # Returns
    ///
    /// `true` only when `UpstreamNNUE` or `SF19NNUE` reports active incremental state.
    fn uses_incremental_search_state(&self) -> bool {
        match self {
            Self::UpstreamNnue(evaluator) => evaluator.uses_incremental_search_state(),
            Self::Sf19Nnue(evaluator) => evaluator.uses_incremental_search_state(),
            _ => false,
        }
    }

    /// Used for forwarding already-made moves to worker-local `UpstreamNNUE` or
    /// `SF19NNUE` state.
    ///
    /// Other backends ignore the notification; the caller retains the board.
    ///
    /// # Arguments
    ///
    /// * `child` - resulting child position
    /// * `mv` - move that was played
    /// * `undo` - undo record produced by making the move
    /// * `ply` - search ply at which the move was made
    fn move_played(&mut self, child: &Position, mv: Move, undo: janus_core::Undo, ply: usize) {
        match self {
            Self::UpstreamNnue(evaluator) => evaluator.move_played(child, mv, undo, ply),
            Self::Sf19Nnue(evaluator) => evaluator.move_played(child, mv, undo, ply),
            _ => {}
        }
    }

    /// Used for forwarding search-only null moves to `UpstreamNNUE` or
    /// `SF19NNUE` state.
    ///
    /// Other backends ignore the notification.
    ///
    /// # Arguments
    ///
    /// * `ply` - search ply at which the null move was made
    fn null_move_played(&mut self, ply: usize) {
        match self {
            Self::UpstreamNnue(evaluator) => evaluator.null_move_played(ply),
            Self::Sf19Nnue(evaluator) => evaluator.null_move_played(ply),
            _ => {}
        }
    }

    /// Used for evaluating `UpstreamNNUE` or `SF19NNUE` with root-relative
    /// incremental state.
    ///
    /// Every other backend falls back to the plain
    /// [`SearchEvaluator::evaluate`] path.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `ply` - search ply of the position relative to the root
    ///
    /// # Returns
    ///
    /// Backend evaluation score as an `i32`.
    fn evaluate_at(&mut self, position: &Position, ply: usize) -> i32 {
        match self {
            Self::UpstreamNnue(evaluator) => {
                nnue_search_score(evaluator.evaluate_at(position, ply))
            }
            Self::Sf19Nnue(evaluator) => nnue_search_score(evaluator.evaluate_at(position, ply)),
            _ => SearchEvaluator::evaluate(self, position),
        }
    }

    /// Used for supplying classical quiet ordering priors only for the
    /// classical backend.
    ///
    /// Neural backends return zero so move ordering does not consult them.
    ///
    /// # Arguments
    ///
    /// * `position` - position containing the quiet move
    /// * `mv` - quiet move to rank
    ///
    /// # Returns
    ///
    /// Classical ordering prior, or `0` for every non-classical backend.
    fn quiet_move_order_prior(&self, position: &Position, mv: Move) -> i32 {
        match self {
            Self::Classical => SearchEvaluator::quiet_move_order_prior(&Classical, position, mv),
            _ => 0,
        }
    }
}

impl Evaluator for JanusEvaluator {
    /// Used for adapting the search evaluator to the generic value-evaluator
    /// contract.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    ///
    /// # Returns
    ///
    /// Score from [`SearchEvaluator::evaluate`].
    fn evaluate(&mut self, position: &Position) -> i32 {
        SearchEvaluator::evaluate(self, position)
    }

    /// Used for resetting a temporal neural evaluator at the start of one
    /// MCTS path.
    ///
    /// Only CNN and BT4 maintain per-path state; other backends ignore the
    /// call.
    ///
    /// # Arguments
    ///
    /// * `root` - root position of the new selection path
    fn begin_mcts_path(&mut self, root: &Position) {
        self.with_network(|network| network.begin_mcts_path(root));
    }

    /// Used for appending one selected descendant to a temporal neural
    /// evaluator.
    ///
    /// Only CNN and BT4 maintain per-path state; other backends ignore the
    /// call.
    ///
    /// # Arguments
    ///
    /// * `position` - descendant position appended to the current path
    fn mcts_path_position(&mut self, position: &Position) {
        self.with_network(|network| network.mcts_path_position(position));
    }

    /// Used for retrieving neural policy/value output or a value-only
    /// fallback for other backends.
    ///
    /// CNN and BT4 run full policy/value inference under their shared
    /// network lock. Other backends wrap scalar evaluation through
    /// [`PolicyValue::from_centipawns`], without supplying move logits.
    ///
    /// # Arguments
    ///
    /// * `position` - position to evaluate
    /// * `legal_moves` - legal moves receiving policy mass
    ///
    /// # Returns
    ///
    /// Policy/value pair for the position.
    fn evaluate_policy_value(&mut self, position: &Position, legal_moves: &[Move]) -> PolicyValue {
        self.with_network(|network| network.evaluate_policy_value(position, legal_moves))
            .unwrap_or_else(|| {
                PolicyValue::from_centipawns(SearchEvaluator::evaluate(self, position))
            })
    }

    /// Starts invocation-local diagnostics on the underlying neural evaluator.
    fn begin_mcts_search(&mut self) {
        self.with_network(|network| network.begin_mcts_search());
    }

    /// Forwards the live MCTS clock through the shared neural evaluator lock.
    fn evaluate_mcts_leaf(
        &mut self,
        position: &Position,
        legal_moves: &[Move],
        remaining: &dyn Fn() -> Option<Duration>,
    ) -> Option<PolicyValue> {
        self.with_network(|network| network.evaluate_mcts_leaf(position, legal_moves, remaining))
            .unwrap_or_else(|| {
                Some(PolicyValue::from_centipawns(SearchEvaluator::evaluate(
                    self, position,
                )))
            })
    }

    /// Used for keeping BT4 inference out of recursive MCTS
    /// quiescence.
    ///
    /// # Returns
    ///
    /// `false` for BT4; `true` for every other backend.
    #[cfg(feature = "bt4")]
    fn allows_mcts_quiescence(&self) -> bool {
        !matches!(self, Self::Bt4(_))
    }
}

/// A validated model and, for Stockfish formats, the digest of its parsed bytes.
pub(super) struct LoadedEvaluator {
    /// Evaluator to cache or install in a search pool.
    pub(super) evaluator: JanusEvaluator,
    /// SHA-256 computed during loading for the Stockfish formats.
    pub(super) digest: Option<[u8; 32]>,
}

/// Used for detecting and loading a supported evaluator model from its
/// binary header.
///
/// Backend and device selection are consulted only for BT4 files; all other
/// evaluator families preserve their format-specific CPU implementation.
///
/// # Arguments
///
/// * `path` - file-system path of the model
/// * `bt4_backend` - requested BT4 execution backend
/// * `bt4_device` - requested zero-based BT4 device ordinal
/// * `threads` - CPU inference team size for BT4 helper admission
///
/// # Returns
///
/// Loaded evaluator matching the header, with a digest for Stockfish formats.
///
/// # Errors
///
/// Returns a formatted message when the path does not name a regular file,
/// when the file cannot be opened or read, when the header is unsupported, or
/// when the format-specific loader fails.
pub(super) fn load_evaluator(
    path: &str,
    #[cfg(feature = "bt4")] bt4_backend: Bt4Backend,
    #[cfg(feature = "bt4")] bt4_device: usize,
    #[cfg(feature = "bt4")] threads: usize,
) -> Result<LoadedEvaluator, String> {
    // A FIFO opened for reading would block the coordinator until a writer
    // appeared, so the path must name a regular file before it is opened.
    let mut file = janus_engine::open_regular_file(std::path::Path::new(path))
        .map_err(|error| format!("{path}: {error}"))?;
    // Eight bytes, not four: the CURRENT/BIG and small Stockfish containers
    // share a stream version, so only the architecture hash in the second word
    // separates them. The four-byte magics below are compared against the
    // leading four.
    let mut header = [0_u8; 8];
    file.read_exact(&mut header)
        .map_err(|error| format!("{path}: cannot read model header: {error}"))?;
    let magic = &header[..4];
    // Reuse the open handle for Stockfish loads. Rewinding only the small
    // header lets the size-capped reader hash the complete serialized model.
    let sf19 = Sf19Nnue::has_sf19_header(&header);
    let small = SmallNnue::has_small_header(&header);
    let upstream = UpstreamNnue::has_upstream_header(&header);
    if sf19 || small || upstream {
        file.rewind()
            .map_err(|error| format!("{path}: cannot rewind model: {error}"))?;
    }
    // Checked before the upstream family because the two are distinct
    // containers with distinct stream versions, and naming the newer one first
    // keeps the reading order the same as the architecture's history.
    if sf19 {
        return Sf19Nnue::load_with_digest(file)
            .map(|(network, digest)| LoadedEvaluator {
                evaluator: JanusEvaluator::Sf19Nnue(Sf19NnueEvaluator::new(Arc::new(network))),
                digest: Some(digest),
            })
            .map_err(|error| error.to_string());
    }
    // Ordered before the CURRENT/BIG test because the two share a stream
    // version and only the architecture hash separates them; a version-only
    // test would route a small network to the wrong loader.
    if small {
        return SmallNnue::load_with_digest(file)
            .map(|(network, digest)| LoadedEvaluator {
                evaluator: JanusEvaluator::SmallNnue(Arc::new(network)),
                digest: Some(digest),
            })
            .map_err(|error| error.to_string());
    }
    if upstream {
        return UpstreamNnue::load_with_digest(file)
            .map(|(network, digest)| LoadedEvaluator {
                evaluator: JanusEvaluator::UpstreamNnue(UpstreamNnueEvaluator::new(Arc::new(
                    network,
                ))),
                digest: Some(digest),
            })
            .map_err(|error| error.to_string());
    }
    if magic == b"LC0J" {
        #[cfg(not(feature = "cnn"))]
        return Err(format!(
            "{path}: LC0J support requires the cnn Cargo feature"
        ));
        #[cfg(feature = "cnn")]
        return CnnModel::load(path)
            .map(|network| LoadedEvaluator {
                evaluator: JanusEvaluator::Cnn(Arc::new(Mutex::new(network))),
                digest: None,
            })
            .map_err(|error| error.to_string());
    }
    if magic == b"BT4J" {
        #[cfg(not(feature = "bt4"))]
        return Err(format!(
            "{path}: BT4J support requires the bt4 Cargo feature"
        ));
        #[cfg(feature = "bt4")]
        {
            let mut network = Bt4Network::load(path).map_err(|error| error.to_string())?;
            network.set_inference_threads(threads);
            network
                .configure_backend(bt4_backend, bt4_device)
                .map_err(|error| error.to_string())?;
            return Ok(LoadedEvaluator {
                evaluator: JanusEvaluator::Bt4(Arc::new(Mutex::new(network))),
                digest: None,
            });
        }
    }
    if magic == b"NNUE" {
        return CompactNnue::load(path)
            .map(|network| LoadedEvaluator {
                evaluator: JanusEvaluator::CompactNnue(Arc::new(network)),
                digest: None,
            })
            .map_err(|error| error.to_string());
    }
    Err(format!("{path}: unsupported model header"))
}

/// Used for reporting the SHA-256 of a Stockfish-format network that loaded,
/// and whether its file name states the same digest.
///
/// Stockfish names a network `nn-` and the first twelve hexadecimal digits of
/// its SHA-256, so the line lets a user check the file against its name or a
/// published digest, and a damaged or renamed download is reported before a
/// game rather than discovered in one. Only the three Stockfish-format
/// families are hashed; other families return without accessing the path.
/// Names outside the `nn-<digest>` convention are not compared.
///
/// # Arguments
///
/// * `path` - the `Eval File` value that loaded
/// * `digest` - SHA-256 captured from the bytes validated by the loader
/// * `output` - protocol sink
///
/// # Errors
///
/// Returns any error the sink reports.
pub(super) fn report_network_digest(
    path: &str,
    digest: Option<[u8; 32]>,
    output: &mut impl Write,
) -> io::Result<()> {
    let Some(digest) = digest else {
        return Ok(());
    };
    let digest = janus_engine::sha256::hex(&digest);
    writeln!(output, "info string Eval File sha256 {digest}")?;
    if let Some(named) = network_name_digest(path) {
        if !digest.starts_with(named) {
            writeln!(
                output,
                "info string warning: Eval File is named for sha256 {named}, but its sha256 \
                 begins {}: the file is damaged or is not the network its name says",
                &digest[..12]
            )?;
        }
    }
    Ok(())
}

/// Used for the digest prefix a Stockfish network name states.
///
/// # Arguments
///
/// * `path` - a network path such as `/nets/nn-fcf986aea78a.nnue`
///
/// # Returns
///
/// The twelve lowercase hexadecimal digits after `nn-` in the file name, or
/// `None` when the name does not start that way.
pub(super) fn network_name_digest(path: &str) -> Option<&str> {
    let name = std::path::Path::new(path).file_name()?.to_str()?;
    let digits = name.strip_prefix("nn-")?.get(..12)?;
    digits
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        .then_some(digits)
}

/// Used for converting a compact floating-point NNUE score using the Java
/// rounding contract.
///
/// NaN maps to zero; other values add one half and floor, saturating at the
/// `i32` bounds through the float-to-int cast.
///
/// # Arguments
///
/// * `value` - raw floating-point score from the compact network
///
/// # Returns
///
/// Rounded integer score.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn compact_score(value: f32) -> i32 {
    if value.is_nan() {
        0
    } else {
        // Float-to-int casts saturate at the integer bounds. The explicit
        // floor preserves the compact Java NNUE rounding contract.
        (value + 0.5).floor() as i32
    }
}
