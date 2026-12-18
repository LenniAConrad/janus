#![warn(missing_docs)]
// No production path may panic through `unwrap` or `expect` unannotated: an
// invariant that must stay an assertion carries a visible, justified `allow`
// at its statement. The level is unconditional here because the public-tree
// export audit rejects any inner conditional attribute on this module-chain
// owner, so each `#[cfg(test)]` item carries its own `allow` instead.
#![deny(clippy::unwrap_used, clippy::expect_used)]
#![deny(rustdoc::broken_intra_doc_links)]
// A `pub` item no path from the crate root reaches is a promise nobody can use:
// write `pub(crate)` or `pub(super)` and let the compiler say when that was wrong.
#![deny(unreachable_pub)]

//! Search and evaluation for the Janus chess engine.
//!
//! The crate is dependency-free. Every searcher consumes the one rules
//! implementation in [`janus_core`] and meets the rest of the engine through a
//! small set of contracts, so alpha-beta, MCTS, the hand-crafted evaluator and
//! the neural backends combine without duplicating chess rules.
//!
//! # Entry points
//!
//! - [`AlphaBeta`] is the default searcher. It owns an evaluator, a
//!   transposition table and its history tables; [`AlphaBeta::search`] runs one
//!   iterative-deepening search under [`SearchLimits`] and returns a
//!   [`SearchResult`].
//! - [`Mcts`] (feature `mcts`) searches with a policy/value evaluator.
//! - Evaluators implement [`SearchEvaluator`] (alpha-beta) or [`Evaluator`]
//!   (policy and value). [`Classical`] is the hand-crafted evaluator;
//!   [`UpstreamNnueEvaluator`], [`Sf19Nnue`], [`SmallNnue`] and [`CompactNnue`]
//!   read NNUE files; `Bt4Network` and `CnnModel` are policy/value
//!   networks for MCTS.
//!
//! # Example
//!
//! A search under a node budget alone is deterministic: the same position,
//! limits and table size give the same move, score and node count on every
//! host, which is what `bench` and every fixed-node measurement rely on.
//!
//! ```
//! use janus_core::Position;
//! use janus_engine::{AlphaBeta, Classical, SearchLimits};
//!
//! let position = Position::start();
//! let limits = SearchLimits::depth(20).with_nodes(20_000);
//! let first = AlphaBeta::new(Classical).search(&position, limits.clone())?;
//! let again = AlphaBeta::new(Classical).search(&position, limits)?;
//! assert_eq!(first.nodes, 20_000);
//! assert_eq!(first.best_move, again.best_move);
//! assert_eq!((first.score, first.depth), (again.score, again.depth));
//! let best = first.best_move.expect("the start position has legal moves");
//! assert!(position.legal_moves().contains(&best));
//! # Ok::<(), janus_engine::SearchError>(())
//! ```
//!
//! # Architecture
//!
//! A search is a pipeline of four layers, each owning one concern:
//!
//! 1. **Rules** live outside this crate, in [`janus_core`]: legal move
//!    generation, make/unmake and repetition keys. Nothing here re-implements
//!    them.
//! 2. **Search** is `alpha_beta` (iterative deepening, aspiration windows,
//!    quiescence, the pruning and reduction stack) or `Mcts`. The numeric
//!    policies they apply, such as late-move reductions and time-budget
//!    scaling, are factored into `search_math` so each can be tested without
//!    a tree; `limits` carries the depth, node and clock budgets and `score`
//!    the mate and tablebase score bands.
//! 3. **Memory** is `tt`: [`TranspositionTable`] is the exact single-thread
//!    reference, and [`SharedTranspositionTable`] is the sequence-locked table
//!    that Lazy-SMP helper threads share. The helper threads themselves are
//!    spawned by the `janus-uci` coordinator, which stops adding workers when
//!    the host refuses a thread. `threading` is narrower: it admits scoped
//!    helpers for table clearing and network inference (`tt`, `cnn`,
//!    `bt4_inference`) through a fallible spawn with an exact synchronous
//!    fallback, so a refusal runs the task on the caller instead of
//!    panicking. The `syzygy` module probes endgame tablebases for root and in-tree
//!    results.
//! 4. **Evaluation** is behind the [`SearchEvaluator`] and [`Evaluator`]
//!    traits in `evaluator`. `classical` is the hand-crafted evaluator and
//!    needs no file. The NNUE readers (`nnue` for the compact CRTK format,
//!    `upstream_nnue`, `sf19_nnue` and `small_nnue` for Stockfish-family
//!    networks) are dependency-free loaders with integer inference; their
//!    vector kernels are the scalar reference plus the audited SIMD leaves under
//!    `janus-simd`. The policy/value networks `cnn` and `bt4*` feed `Mcts` only.
//!
//! The UCI binary in `janus-uci` is the only consumer that composes these
//! layers into a player. The crate itself performs no network or terminal I/O:
//! it reads model and tablebase files, and `bt4_gpu` may spawn the optional
//! `OpenCL` helper subprocess and talk to it over piped standard streams.
//!
//! # Score units
//!
//! Alpha-beta scores are integers from the side to move's point of view, **in
//! the selected evaluator's own unit**. Nothing converts between units: a pawn
//! is roughly 70-100 with [`Classical`] and roughly 180 with
//! [`UpstreamNnueEvaluator`] (Stockfish's internal unit), and the ratio varies
//! with the position. Every pruning margin is compared against the same unit
//! it was tuned with, so the unit matters for display, not for play. Forced
//! mates and tablebase results use the bands around [`MATE_SCORE`] and
//! [`TB_WIN_SCORE`], far outside any static score. MCTS values use the
//! bounded `[-1, 1]` convention of [`PolicyValue`].
//!
//! # Determinism
//!
//! With one thread, a node-, depth- or simulation-limited search is
//! reproducible bit for bit: same position, same options, same result, on
//! every backend. Wall-clock limits are machine dependent by design. With
//! several threads, helpers share one transposition table and the reported
//! move is the main worker's, so node counts and occasionally the move vary
//! between runs.
//!
//! # Features
//!
//! `mcts` is on by default. The `bt4` and `cnn` features enable CRTK
//! policy/value engines, and `gpu` enables BT4 with the `OpenCL` helper client.
//! `--no-default-features` gives the portable alpha-beta engine used for
//! WebAssembly. Research features opt into offline tools and instrumentation.
//!
//! # Stability
//!
//! This crate is workspace-internal: the workspace manifest sets
//! `publish = false`, and its Rust API carries no semantic-versioning
//! guarantee. Any commit may rename, narrow or remove an item, and the sibling
//! crates are changed with it. The supported contract is the UCI and
//! command-line interface of the `janus` binary, documented in
//! `docs/COMMANDS.md`.

/// Iterative-deepening alpha-beta search and its result types.
///
/// Re-exported at the crate root as [`AlphaBeta`], [`SearchError`],
/// [`SearchInfo`], [`CurrentRootMove`], and [`SearchResult`].
mod alpha_beta;
/// Count of real board positions retained for the CRTK 112-plane input.
pub const POLICY_VALUE_HISTORY: usize = 8;

/// Safe parser for CRTK's dependency-free BT4 containers.
///
/// Key items such as [`Bt4Model`] and [`Bt4Error`] are also re-exported at
/// the crate root.
#[cfg(feature = "bt4")]
pub mod bt4;
/// Shared CRTK board encoding and, with `bt4`, attention-policy encoding.
///
/// Its encoding helpers are re-exported at the crate root under
/// `bt4`-prefixed names such as `encode_bt4_position` when BT4 is enabled.
#[cfg(any(feature = "bt4", feature = "cnn"))]
pub mod bt4_encoding;
/// Safe process boundary for optional BT4 OpenCL acceleration.
///
/// Re-exported at the crate root as [`Bt4Backend`] and [`Bt4BackendStatus`].
#[cfg(feature = "bt4")]
pub mod bt4_gpu;
/// Safe scalar inference for the pinned full BT4 v2 model.
///
/// Provides [`Bt4Network`] and its [`Bt4Prediction`] output, both re-exported
/// at the crate root.
#[cfg(feature = "bt4")]
pub mod bt4_inference;
/// Dependency-free tapered classical evaluation.
///
/// Re-exported at the crate root as [`Classical`] and [`ClassicalBreakdown`].
mod classical;
/// LCZero-style convolutional model reader and evaluator.
///
/// Provides [`CnnModel`] and [`CnnPrediction`], both re-exported at the crate
/// root.
#[cfg(feature = "cnn")]
pub mod cnn;
/// Shared value and policy evaluation contracts.
///
/// Defines [`Evaluator`], [`SearchEvaluator`], [`SearchStateError`],
/// [`PolicyValue`], and the fallback [`MaterialEvaluator`].
pub mod evaluator;
/// Sliding position-history window shared by the CNN and BT4 MCTS evaluators.
#[cfg(any(feature = "cnn", feature = "bt4"))]
mod history_window;
/// Search resource limits and clock allocation.
///
/// Defines [`SearchLimits`], the one-shot [`SearchClock`], and the `clock_*`
/// budget allocators re-exported at the crate root.
mod limits;
/// Shared model-loader errors, fallible buffers and test corruption sweeps.
mod loader_error;
/// Deterministic single-thread PUCT Monte Carlo tree search.
///
/// Re-exported at the crate root as [`Mcts`], [`MctsConfig`], [`MctsLimits`],
/// and their related result types. Compiled only with the default `mcts`
/// feature.
#[cfg(feature = "mcts")]
pub mod mcts;
/// Compact Janus NNUE model reader and evaluator.
///
/// Provides [`CompactNnue`], re-exported at the crate root alongside its
/// feature helpers.
pub mod nnue;
/// Opening an operator-named model or table file only when the path names a
/// regular file, re-exported as [`open_regular_file`].
mod regular_file;
/// Shared score, mate and tablebase conventions.
///
/// Defines the mate encoding around [`MATE_SCORE`] and the score-conversion
/// helpers re-exported at the crate root.
mod score;
/// Small search-reduction and time-stability formulas.
///
/// Provides [`lmr_reduction`], [`null_move_reduction`],
/// [`late_move_prune_threshold`], and [`stability_budget_millis`].
mod search_math;
/// Loader and evaluator for the Stockfish small (`HalfKAv2_hm`-only) NNUE
/// evaluation-file format.
///
/// Provides [`SmallNnue`], re-exported at the crate root. Shares its stream
/// version, header layout and dense-stack topology with [`upstream_nnue`] and
/// reuses that module's cursor, affine layer and `HalfKAv2_hm` index; it
/// differs in its dimensions and carries one feature family instead of two.
pub mod small_nnue;

/// Loader (no inference) for the Stockfish 19 `CURRENT` NNUE evaluation-file
/// format.
///
/// Provides [`Sf19Nnue`] and its [`Sf19NnueError`], both re-exported at the
/// crate root. Reuses the sibling [`upstream_nnue`] module's bounded byte
/// cursor and LEB128 decoding rather than duplicating them.
pub mod sf19_nnue;
/// SHA-256, which names Stockfish networks: [`sha256::file_digest`] lets the
/// engine report the digest of the `Eval File` it loaded.
pub mod sha256;
/// The one shared seeded generator, [`split_mix::SplitMix64`], whose
/// sequence is a stable contract: a seed names the same synthetic probe
/// weights and the same from-scratch network starting point on every host.
/// Hidden like the trainers it serves: it is engine plumbing, not part of
/// the engine's supported library surface.
#[doc(hidden)]
pub mod split_mix;
/// The framing every exact training-state image shares: [`StateError`]
/// (public as `small_nnue::training::StateError` and through the
/// `CURRENT/BIG` checkpoint), streamed little-endian tensors, SHA-256 seals
/// and atomic file replacement.
///
/// [`StateError`]: state_image::StateError
#[cfg(janus_research_tools)]
#[rustfmt::skip]
mod state_image;
/// Safe, deterministic Syzygy endgame tablebase probing.
///
/// Key items such as [`syzygy::Tablebases`], [`syzygy::Prober`], and
/// [`syzygy::SyzygyConfig`] configure alpha-beta's optional endgame-table
/// integration.
pub mod syzygy;
/// Fallible scoped-worker admission with exact caller-thread fallback.
mod threading;
/// Compact direct-mapped transposition table.
///
/// Re-exported at the crate root as [`TranspositionTable`],
/// [`SharedTranspositionTable`], and their support types.
mod tt;
/// Reader and evaluator for supported upstream NNUE containers.
///
/// Provides [`UpstreamNnue`] and [`UpstreamNnueEvaluator`], both re-exported
/// at the crate root.
pub mod upstream_nnue;

/// Build-only search counters, re-exported so diagnostic examples can read
/// them. Present only under the `search-stats` feature.
#[cfg(janus_search_stats)]
pub use alpha_beta::search_stats;

pub use alpha_beta::{
    eval_cache_size_for_threads, AlphaBeta, CurrentRootMove, PreparedSyzygyRoot, SearchError,
    SearchInfo, SearchRequest, SearchResult, DEFAULT_ROOT_FAIL_HIGH_REDUCTION,
};
#[cfg(feature = "bt4")]
pub use bt4::{
    Bt4Activation, Bt4Architecture, Bt4Error, Bt4ErrorKind, Bt4InputEmbedding, Bt4InputFormat,
    Bt4Model, Bt4TensorInfo, Bt4V2Extensions, MAX_MODEL_BYTES as MAX_BT4_MODEL_BYTES,
    MAX_MODEL_PARAMETERS as MAX_BT4_MODEL_PARAMETERS,
};
#[cfg(feature = "bt4")]
pub use bt4_encoding::{
    compressed_by_internal_map as bt4_compressed_by_internal_map,
    encode_history as encode_bt4_history, encode_history_into as encode_bt4_history_into,
    encode_lc0_fen_position as encode_bt4_lc0_fen_position,
    encode_lc0_fen_position_into as encode_bt4_lc0_fen_position_into,
    encode_position as encode_bt4_position, encode_position_into as encode_bt4_position_into,
    gather_legal_internal_logits as gather_bt4_legal_internal_logits,
    internal_policy_index as bt4_internal_policy_index, Bt4EncodedInput, Bt4EncodingError,
};
#[cfg(feature = "bt4")]
pub use bt4_gpu::{Bt4Backend, Bt4BackendStatus};
#[cfg(feature = "bt4")]
pub use bt4_inference::{
    Bt4Info, Bt4Network, Bt4Prediction, INPUT_CHANNELS as BT4_INPUT_CHANNELS,
    MAX_INFERENCE_THREADS as MAX_BT4_INFERENCE_THREADS, POLICY_SIZE as BT4_POLICY_SIZE,
    TOKENS as BT4_TOKENS,
};
/// Research-only parameterized twin of the classical evaluation for offline
/// HCE tuning; hidden from the documented API surface.
#[doc(hidden)]
#[cfg(janus_research_tools)]
pub use classical::tuning as classical_tuning;
/// Features computed by the released king-pressure scorer.
#[doc(hidden)]
pub use classical::KingDangerFeatures;
pub use classical::{Classical, ClassicalBreakdown};
#[cfg(feature = "cnn")]
pub use cnn::{
    encode_position as encode_cnn_position, raw_policy_index, CnnError, CnnErrorKind, CnnInfo,
    CnnModel, CnnPrediction, INPUT_CHANNELS as CNN_INPUT_CHANNELS,
    MAX_INFERENCE_THREADS as MAX_CNN_INFERENCE_THREADS, RAW_POLICY_SIZE as CNN_RAW_POLICY_SIZE,
};
pub use evaluator::{Evaluator, MaterialEvaluator, PolicyValue, SearchEvaluator, SearchStateError};
pub use limits::{
    clock_budget_millis, clock_budgets, clock_hard_budget_millis, SearchClock, SearchLimits,
    CLOCK_MOVES_TO_GO, CLOCK_RESERVE_MILLIS, CLOCK_SPEND_FIFTHS,
};
#[cfg(feature = "mcts")]
pub use mcts::{
    GameOutcome, Mcts, MctsConfig, MctsError, MctsLimits, MctsResult, RootMove,
    DEFAULT_MCTS_TREE_NODE_LIMIT,
};
pub use nnue::{active_features, CompactNnue, NnueError, NnueErrorKind, NnueInfo, FEATURE_COUNT};
pub use regular_file::open_regular_file;
pub use score::{
    clamp_static_score, is_mate_score, mate_moves, score_from_tt, score_to_tt, terminal_score,
    INFINITY, MATE_SCORE, MATE_THRESHOLD, MAX_DEPTH, MAX_STATIC_SCORE, TB_WIN_SCORE,
    TB_WIN_THRESHOLD,
};
pub use search_math::{
    late_move_prune_threshold, lmr_reduction, null_move_reduction, stability_budget_millis,
};
pub use sf19_nnue::{
    Sf19Nnue, Sf19NnueError, Sf19NnueErrorKind, Sf19NnueEvaluator, Sf19NnueInfo, SF19_FEATURE_HASH,
    SF19_LAYER_STACK_HASH, SF19_NETWORK_HASH, SF19_VERSION,
};
pub use small_nnue::{SmallNnue, SmallNnueInfo};
pub use tt::{Bound, LineHit, SharedTranspositionTable, TranspositionTable, TtHit, TtPayload};
pub use upstream_nnue::{
    UpstreamNnue, UpstreamNnueError, UpstreamNnueErrorKind, UpstreamNnueEvaluator,
    UpstreamNnueInfo, UpstreamPrediction, UPSTREAM_NNUE_BACKEND, UPSTREAM_VERSION,
};

/// Used for giving tests the fixtures a source checkout does not carry, and
/// for reporting every test that returns early without one.
///
/// Networks, Syzygy tables and the development fixture directory are not in
/// the repository. A test that needs one asks this module for it; when the
/// fixture is absent the test writes one
/// `fixture skipped: <test>: <what is missing> (<how to supply it>)` line and
/// passes without checking anything. The line goes straight to the process's
/// standard error rather than through `eprintln!`, which libtest captures and
/// discards for a passing test, so a default `cargo test` run shows it and a
/// log of that run lists every test that did not really run.
///
/// Public and compiled in every build so that the `janus-uci` tests report
/// through the same line as this crate's own;
/// `#[cfg(test)]` items are invisible to a dependent crate's tests. It is
/// test support, not engine API: nothing outside a test calls it, and the
/// linker drops it from the engine binary.
#[doc(hidden)]
pub mod test_fixtures {
    use std::env::VarError;
    use std::io::Write;
    use std::path::{Component, Path, PathBuf};

    /// Used for handing a test the fixture file it reads, or reporting the
    /// skip when the file is absent.
    ///
    /// # Arguments
    ///
    /// * `path` - the file the test reads; a path inside this repository,
    ///   such as one built from any crate's `CARGO_MANIFEST_DIR`, is reported
    ///   relative to the repository root
    /// * `how` - how a developer supplies the file, such as
    ///   `set JANUS_CNN_MODEL or place the file there`
    ///
    /// # Returns
    ///
    /// `path` when it names a regular file; otherwise `None`, after the skip
    /// line has been written.
    #[must_use]
    #[track_caller]
    pub fn fixture_or_skip(path: PathBuf, how: &str) -> Option<PathBuf> {
        if path.is_file() {
            return Some(path);
        }
        let repository = lexical(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
        let full = lexical(&path);
        let shown = full.strip_prefix(&repository).unwrap_or(&full);
        skip(&format!("no file at {}", shown.display()), how);
        None
    }

    /// Used for comparing fixture paths built from different crates'
    /// manifest directories, by removing their `.` and `..` components
    /// without touching the file system, which may lack the path.
    ///
    /// # Arguments
    ///
    /// * `path` - the path to fold; a `..` removes the component before it
    ///
    /// # Returns
    ///
    /// The folded path. A `..` with nothing before it to remove is kept.
    fn lexical(path: &Path) -> PathBuf {
        let mut folded = PathBuf::new();
        for component in path.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir
                    if matches!(folded.components().next_back(), Some(Component::Normal(_))) =>
                {
                    folded.pop();
                }
                other => folded.push(other),
            }
        }
        folded
    }

    /// Used for reading the environment variable that names a fixture, or
    /// reporting the skip when it is not set.
    ///
    /// # Arguments
    ///
    /// * `variable` - the variable's name, such as `JANUS_SYZYGY_PATH`
    /// * `how` - what the variable must name
    ///
    /// # Returns
    ///
    /// The variable's value; otherwise `None`, after the skip line has been
    /// written, when it is unset or not valid Unicode.
    #[must_use]
    #[track_caller]
    pub fn env_or_skip(variable: &str, how: &str) -> Option<String> {
        match std::env::var(variable) {
            Ok(value) => Some(value),
            Err(VarError::NotPresent) => {
                skip(&format!("{variable} is not set"), how);
                None
            }
            Err(VarError::NotUnicode(_)) => {
                skip(&format!("{variable} is not valid Unicode"), how);
                None
            }
        }
    }

    /// Used for writing the one `fixture skipped:` line of a test that returns
    /// early for want of a fixture.
    ///
    /// libtest runs each test on a thread named after the test's path, under
    /// `--test-threads=1` too, so that name identifies the test. A caller on
    /// another thread -- the main thread, or one a test spawned -- is
    /// identified by its source location instead. The whole line is one write
    /// under the standard error lock, so lines from tests running in parallel
    /// cannot interleave with each other, although libtest's own progress text
    /// can still precede one on the same terminal line.
    ///
    /// # Arguments
    ///
    /// * `missing` - what the test needed and did not find
    /// * `how` - how a developer supplies it
    #[track_caller]
    pub fn skip(missing: &str, how: &str) {
        let caller = std::panic::Location::caller();
        let current = std::thread::current();
        let test = match current.name() {
            Some(name) if name != "main" => name.to_owned(),
            _ => format!("{}:{}", caller.file(), caller.line()),
        };
        let line = format!("fixture skipped: {test}: {missing} ({how})\n");
        // A report that cannot be written changes nothing about the test,
        // which passes exactly as it did before skips were reported.
        let _ = std::io::stderr().lock().write_all(line.as_bytes());
    }

    /// Used for giving a test a FIFO (named pipe) at `path`, or reporting the
    /// skip when the `mkfifo` utility cannot make one.
    ///
    /// A FIFO shows that a path naming something other than a regular file is
    /// refused before it is opened: opening one for reading blocks until a
    /// writer appears. The engine has no dependency that could call
    /// `mkfifo(3)`, so the POSIX utility makes it.
    ///
    /// # Arguments
    ///
    /// * `path` - where the FIFO is made; nothing may exist there yet
    ///
    /// # Returns
    ///
    /// `true` when the FIFO was made; otherwise `false`, after the skip line
    /// has been written.
    #[cfg(unix)]
    #[must_use]
    #[track_caller]
    pub fn make_fifo_or_skip(path: &Path) -> bool {
        let made = std::process::Command::new("mkfifo")
            .arg(path)
            .status()
            .is_ok_and(|status| status.success());
        if !made {
            skip(
                &format!("mkfifo could not make {}", path.display()),
                "install the POSIX mkfifo utility",
            );
        }
        made
    }

    // Test code asserts with unwrap and expect.
    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    mod tests {
        use super::*;

        /// Used for pinning that a fixture path built from another crate's
        /// manifest directory folds onto the repository root this crate
        /// computes, so every crate reports `models/...`.
        #[test]
        fn paths_from_any_crate_fold_onto_the_repository_root() {
            let repository = lexical(Path::new("/r/crates/janus-engine/../.."));
            assert_eq!(repository, Path::new("/r"));
            for built in [
                "/r/crates/janus-uci/../../models/n.nnue",
                "/r/tools/janus-datagen/../../models/n.nnue",
                "/r/./crates/../models/n.nnue",
            ] {
                let folded = lexical(Path::new(built));
                assert_eq!(
                    folded.strip_prefix(&repository).unwrap(),
                    Path::new("models/n.nnue")
                );
            }
            assert_eq!(lexical(Path::new("../a/./b/..")), Path::new("../a"));
        }

        /// Used for pinning that a present fixture is handed back unchanged
        /// without a skip line.
        #[test]
        fn a_present_fixture_is_returned_as_given() {
            let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
            assert_eq!(fixture_or_skip(manifest.clone(), "unused"), Some(manifest));
        }
    }
}
