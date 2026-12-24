//! The advertised UCI options and `setoption` handling.
//!
//! The `uci_options!` table declares every option Janus advertises once: its
//! spelling, type, default and range. The `uci` handshake is written from that
//! declaration and `setoption` finds its option through it, so the range a GUI
//! is shown is the range that is enforced. This is also the one place an
//! option value becomes engine state: every range check, alias spelling and
//! refusal diagnostic, and the side effects that follow a change (rebuilding
//! the worker pools, reloading a network, re-applying thread and tablebase
//! configuration). A rejected value leaves the previous setting in place and
//! says so with an `info string`; none of it ever panics on controller input.

#[cfg(feature = "bt4")]
use super::backend::apply_bt4_selection;
#[cfg(any(feature = "bt4", feature = "cnn"))]
use super::backend::configure_inference_threads;
#[cfg(feature = "mcts")]
use super::backend::note_configured_threading;
use super::backend::{install_evaluator, sanitize_uci_text};
use super::evaluator::{load_evaluator, report_network_digest, LoadedEvaluator};
#[cfg(feature = "bt4")]
use super::MAX_BT4_DEVICE_INDEX;
use super::{
    EngineState, EvaluatorKind, EvaluatorSelection, JanusEvaluator, SearchMode, DEFAULT_HASH_MB,
    DEFAULT_MOVE_OVERHEAD_MS, DEFAULT_SYZYGY_PROBE_DEPTH, ENGINE_ABOUT, MAX_HASH_MB,
    MAX_MOVE_OVERHEAD_MS, MAX_MULTI_PV, MAX_SEARCH_THREADS, MAX_SYZYGY_PROBE_DEPTH,
    MAX_SYZYGY_PROBE_LIMIT,
};
#[cfg(janus_uci_tuning)]
#[rustfmt::skip]
#[path = "tuning/options.rs"]
mod tuning;
use janus_engine::syzygy::{Tablebases, DEFAULT_CACHE_MIB};
#[cfg(feature = "bt4")]
use janus_engine::Bt4Backend;
#[cfg(feature = "mcts")]
use janus_engine::DEFAULT_MCTS_TREE_NODE_LIMIT;
use std::io::{self, Write};
use std::str::FromStr;
use std::sync::Arc;
#[cfg(janus_uci_tuning)]
use tuning::{MAX_CLOCK_MOVES_TO_GO, MAX_FALLING_EVAL_PERCENT, MAX_ROOT_FAIL_HIGH_REDUCTION};

/// A standalone build uses the same lazy loading path as an external default.
#[cfg(janus_embedded_nnue)]
pub(super) const DEFAULT_EVAL_FILE: &str = "<embedded>";

/// Path recorded by the Make build for the UCI session to open at runtime.
/// An empty value leaves Auto on Classical until given an explicit model.
#[cfg(not(janus_embedded_nnue))]
pub(super) const DEFAULT_EVAL_FILE: &str = match option_env!("JANUS_DEFAULT_EVAL_FILE") {
    Some(path) => path,
    None => "",
};

/// Used for the standard UCI options Janus accepts and ignores without
/// advertising them: GUIs send `UCI_Opponent` and `UCI_RatingAdv` before a
/// game, and neither changes how Janus searches. Accepting them silently keeps
/// an `info string unknown option` from reading as a fault (`JAN-UCI-020`).
const IGNORED_OPTIONS: [&str; 2] = ["UCI_Opponent", "UCI_RatingAdv"];

/// Reserve room for the root and all 218 legal moves at maximum branching.
#[cfg(feature = "mcts")]
const MIN_MCTS_TREE_NODES: u64 = 219;

/// Used for the type, default and range of one advertised option.
#[derive(Clone, Copy)]
enum OptionKind {
    /// A combo whose advertised names also drive request parsing.
    Combo(ComboKind),
    /// Used for `string` options: the default text.
    Text(&'static str),
    /// Used for `spin` options: the default, minimum and maximum, all non-negative.
    Spin(u64, u64, u64),
    /// Used for `check` options: the default flag.
    Check(bool),
    /// Used for `button` options, which carry no value.
    Button,
}

use OptionKind::{Button, Check, Combo, Spin, Text};

/// Canonical UCI request for alpha-beta.
const ALPHA_BETA: &str = "AlphaBeta";
/// Canonical UCI request for MCTS, also recognised by builds that refuse it.
const MCTS: &str = "MCTS";
/// Search modes this build can advertise, in handshake order.
const SEARCH_VARS: &[&str] = &[
    ALPHA_BETA,
    #[cfg(feature = "mcts")]
    MCTS,
];

/// Canonical evaluator selections in handshake order.
const EVAL_VARS: &[EvaluatorSelection] = &[
    EvaluatorSelection::Auto,
    EvaluatorSelection::Exact(EvaluatorKind::Classical),
    EvaluatorSelection::Exact(EvaluatorKind::CompactNnue),
    EvaluatorSelection::Exact(EvaluatorKind::UpstreamNnue),
    EvaluatorSelection::Exact(EvaluatorKind::Sf19Nnue),
    EvaluatorSelection::Exact(EvaluatorKind::SmallNnue),
    #[cfg(feature = "cnn")]
    EvaluatorSelection::Exact(EvaluatorKind::Cnn),
    #[cfg(feature = "bt4")]
    EvaluatorSelection::Exact(EvaluatorKind::Bt4),
];

/// Compatibility spellings accepted outside the advertised evaluator list.
const EVAL_ALIASES: [(&str, EvaluatorSelection); 7] = [
    (
        "compact-nnue",
        EvaluatorSelection::Exact(EvaluatorKind::CompactNnue),
    ),
    (
        "upstream-nnue",
        EvaluatorSelection::Exact(EvaluatorKind::UpstreamNnue),
    ),
    (
        "sf19-nnue",
        EvaluatorSelection::Exact(EvaluatorKind::Sf19Nnue),
    ),
    ("sf19", EvaluatorSelection::Exact(EvaluatorKind::Sf19Nnue)),
    (
        "small-nnue",
        EvaluatorSelection::Exact(EvaluatorKind::SmallNnue),
    ),
    ("small", EvaluatorSelection::Exact(EvaluatorKind::SmallNnue)),
    ("nnue", EvaluatorSelection::AnyNnue),
];

/// The three choice lists rendered by the UCI handshake.
#[derive(Clone, Copy)]
enum ComboKind {
    /// Search choices compiled into the binary.
    Search,
    /// Canonical evaluator selections.
    Eval,
    /// BT4 backend selections shared with the command-line tools.
    #[cfg(feature = "bt4")]
    Bt4Backend,
}

/// Used for declaring every advertised option once, as
/// `(Variant => "Spelling", kind);`.
///
/// Each row groups the spelling and kind so release projection of a gated
/// option consumes the entire row through its semicolon.
///
/// Generates the [`UciOption`] enum, [`UciOption::ALL`] in declaration order,
/// which is the order of the `uci` handshake, and [`UciOption::spec`]. A
/// variant can only be advertised through its row, and
/// [`handle_set_option`] must route every variant.
macro_rules! uci_options {
    ($($(#[$meta:meta])* ($variant:ident => $name:literal, $kind:expr);)*) => {
        /// Used for naming every option Janus advertises.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum UciOption {
            $($(#[$meta])* $variant,)*
        }

        impl UciOption {
            /// Used for listing every option in the order the `uci`
            /// handshake advertises them.
            const ALL: &'static [Self] = &[$($(#[$meta])* Self::$variant,)*];

            /// Used for the canonical spelling and the type, default and
            /// range of this option.
            ///
            /// # Returns
            ///
            /// The spelling, as advertised and as quoted in diagnostics, with
            /// its [`OptionKind`].
            // Every spin bound is a non-negative constant, so the widening
            // casts in the rows are exact.
            #[allow(clippy::cast_sign_loss)]
            fn spec(self) -> (&'static str, OptionKind) {
                match self {
                    $($(#[$meta])* Self::$variant => ($name, $kind),)*
                }
            }
        }
    };
}

uci_options! {
    (Search => "Search", Combo(ComboKind::Search));
    (Eval => "Eval", Combo(ComboKind::Eval));
    (EvalFile => "Eval File", Text("<empty>"));
    #[cfg(feature = "bt4")]
    (Bt4Backend => "BT4 Backend", Combo(ComboKind::Bt4Backend));
    #[cfg(feature = "bt4")]
    (Bt4Device => "BT4 Device", Spin(0, 0, MAX_BT4_DEVICE_INDEX as u64));
    (Threads => "Threads", Spin(1, 1, MAX_SEARCH_THREADS as u64));
    (Hash => "Hash", Spin(DEFAULT_HASH_MB as u64, 1, MAX_HASH_MB as u64));
    (ClearHash => "Clear Hash", Button);
    #[cfg(janus_uci_tuning)]
    (ClockMovesToGo => "Clock Moves To Go", Spin(
        u64::from(janus_engine::CLOCK_MOVES_TO_GO),
        1,
        u64::from(MAX_CLOCK_MOVES_TO_GO),
    ));
    #[cfg(janus_uci_tuning)]
    (FallingEvalPercent => "Falling Eval Percent", Spin(0, 0, MAX_FALLING_EVAL_PERCENT as u64));
    #[cfg(janus_uci_tuning)]
    (RootFailHighReduction => "Root Fail High Reduction", Spin(
        janus_engine::DEFAULT_ROOT_FAIL_HIGH_REDUCTION as u64,
        0,
        MAX_ROOT_FAIL_HIGH_REDUCTION as u64,
    ));
    #[cfg(feature = "mcts")]
    (MctsTreeNodes => "MCTS Tree Nodes", Spin(
        DEFAULT_MCTS_TREE_NODE_LIMIT as u64,
        MIN_MCTS_TREE_NODES,
        DEFAULT_MCTS_TREE_NODE_LIMIT as u64,
    ));
    (MultiPv => "MultiPV", Spin(1, 1, MAX_MULTI_PV as u64));
    (Chess960 => "UCI_Chess960", Check(false));
    (ShowWdl => "UCI_ShowWDL", Check(true));
    (AnalyseMode => "UCI_AnalyseMode", Check(false));
    (EngineAbout => "UCI_EngineAbout", Text(ENGINE_ABOUT));
    (Ponder => "Ponder", Check(false));
    (SyzygyPath => "SyzygyPath", Text("<empty>"));
    (SyzygyCache => "SyzygyCache", Spin(DEFAULT_CACHE_MIB as u64, 0, 1024));
    (SyzygyProbeDepth => "SyzygyProbeDepth", Spin(
        u64::from(DEFAULT_SYZYGY_PROBE_DEPTH),
        1,
        u64::from(MAX_SYZYGY_PROBE_DEPTH),
    ));
    (SyzygyProbeLimit => "SyzygyProbeLimit", Spin(
        u64::from(MAX_SYZYGY_PROBE_LIMIT),
        0,
        u64::from(MAX_SYZYGY_PROBE_LIMIT),
    ));
    (Syzygy50MoveRule => "Syzygy50MoveRule", Check(true));
    (MoveOverhead => "Move Overhead", Spin(DEFAULT_MOVE_OVERHEAD_MS, 0, MAX_MOVE_OVERHEAD_MS));
}

impl UciOption {
    /// Used for finding the advertised option a `setoption` name selects.
    ///
    /// Matching is case-insensitive; `EvalFile` is the one-word spelling of
    /// `Eval File` some GUIs send.
    ///
    /// # Arguments
    ///
    /// * `name` - option name from `setoption`
    ///
    /// # Returns
    ///
    /// The option, or [`None`] for a name Janus does not advertise.
    fn from_name(name: &str) -> Option<Self> {
        let name = if name.eq_ignore_ascii_case("evalfile") {
            "Eval File"
        } else {
            name
        };
        Self::ALL
            .iter()
            .copied()
            .find(|option| option.spec().0.eq_ignore_ascii_case(name))
    }
}

/// Used for writing advertised options in declaration order directly to the
/// protocol sink.
///
/// Combo choices retain their declared order. Formatting borrows static option
/// metadata without building temporary lines or joined choice strings.
///
/// # Arguments
///
/// * `output` - sink receiving one line per advertised option
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_option_lines<W: Write>(output: &mut W) -> io::Result<()> {
    for option in UciOption::ALL {
        let (name, kind) = option.spec();
        write!(output, "option name {name} type ")?;
        match kind {
            Combo(ComboKind::Search) => {
                write_combo(output, ALPHA_BETA, SEARCH_VARS.iter().copied())?;
            }
            Combo(ComboKind::Eval) => {
                write_combo(
                    output,
                    EvaluatorSelection::Auto.uci_name(),
                    EVAL_VARS.iter().copied().map(EvaluatorSelection::uci_name),
                )?;
            }
            #[cfg(feature = "bt4")]
            Combo(ComboKind::Bt4Backend) => {
                write_combo(
                    output,
                    Bt4Backend::Cpu.option_name(),
                    Bt4Backend::OPTIONS.into_iter().map(Bt4Backend::option_name),
                )?;
            }
            Text(_) if matches!(option, UciOption::EvalFile) && !DEFAULT_EVAL_FILE.is_empty() => {
                write!(
                    output,
                    "string default {}",
                    sanitize_uci_text(DEFAULT_EVAL_FILE)
                )?;
            }
            Text(default) => write!(output, "string default {default}")?,
            Spin(default, min, max) => {
                write!(output, "spin default {default} min {min} max {max}")?;
            }
            Check(default) => write!(output, "check default {default}")?,
            Button => write!(output, "button")?,
        }
        writeln!(output)?;
    }
    Ok(())
}

/// Write the canonical default and ordered choices of a combo. Returns the
/// first sink error and leaves the terminating newline to the caller.
fn write_combo<W: Write>(
    output: &mut W,
    default: &str,
    values: impl Iterator<Item = &'static str>,
) -> io::Result<()> {
    write!(output, "combo default {default}")?;
    for value in values {
        write!(output, " var {value}")?;
    }
    Ok(())
}

/// Used for the name and bounds of the spin option a value is checked
/// against.
struct SpinRange {
    /// Used for quoting the canonical option name in the refusal.
    name: &'static str,
    /// Used for the smallest accepted value.
    min: u64,
    /// Used for the largest accepted value.
    max: u64,
}

impl SpinRange {
    /// Used for parsing one spin value as the option's own integer type and
    /// accepting it only inside the advertised range.
    ///
    /// Parsing as the option's type keeps each option's own spellings: a
    /// signed type reads `-0` as zero where an unsigned one refuses it.
    ///
    /// # Arguments
    ///
    /// * `value` - option value from `setoption`
    ///
    /// # Returns
    ///
    /// The parsed number, or [`None`] when it is not an integer of type `T` or
    /// lies outside `min..=max`.
    fn parse<T>(&self, value: &str) -> Option<T>
    where
        T: FromStr + Copy,
        u64: TryFrom<T>,
    {
        let parsed = value.parse::<T>().ok()?;
        let widened = u64::try_from(parsed).ok()?;
        (self.min..=self.max).contains(&widened).then_some(parsed)
    }

    /// Used for reporting a refused value as one UCI record without changing
    /// the setting.
    ///
    /// # Arguments
    ///
    /// * `output` - sink receiving the diagnostic
    /// * `value` - the refused text
    /// * `previous` - the setting that stays in force, for the options whose
    ///   refusal names it
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] when writing to `output` fails.
    fn refuse<W: Write>(
        &self,
        output: &mut W,
        value: &str,
        previous: Option<usize>,
    ) -> io::Result<()> {
        let value = sanitize_uci_text(value);
        write!(
            output,
            "info string invalid {} value: {value} (expected {}..={})",
            self.name, self.min, self.max
        )?;
        if let Some(previous) = previous {
            write!(output, "; keeping previous value {previous}")?;
        }
        writeln!(output)
    }
}

/// Used for validating and applying one UCI option without partially
/// mutating on failure.
///
/// Option names are matched case-insensitively. Invalid values leave the
/// existing configuration untouched and emit one `info string` diagnostic.
/// Invalid `Threads`, `Hash` and `MultiPV` values leave search usable; failed
/// search-algorithm, evaluator or model requests remain explicit refusals.
/// Names and values are validated verbatim; diagnostics and stored refusals
/// replace control characters with spaces before they reach the UCI sink.
///
/// # Arguments
///
/// * `state` - engine state receiving the accepted option
/// * `name` - option name from `setoption`
/// * `value` - option value from `setoption`
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn handle_set_option<W: Write>(
    state: &mut EngineState,
    name: &str,
    value: &str,
    output: &mut W,
) -> io::Result<()> {
    let Some(option) = UciOption::from_name(name) else {
        if !IGNORED_OPTIONS
            .iter()
            .any(|ignored| name.eq_ignore_ascii_case(ignored))
        {
            writeln!(
                output,
                "info string unknown option: {}",
                sanitize_uci_text(name)
            )?;
        }
        return Ok(());
    };
    match option {
        UciOption::Search => set_search(state, value, output),
        UciOption::Eval => set_eval(state, value, output),
        UciOption::EvalFile => {
            state.pending_default_eval_file = None;
            set_eval_file(state, value, output)
        }
        #[cfg(feature = "bt4")]
        UciOption::Bt4Backend => match value.parse() {
            Ok(backend) => {
                let device = state.bt4_device;
                apply_bt4_selection(state, backend, device, "BT4 Backend", value, output)
            }
            Err(error) => writeln!(
                output,
                "info string invalid BT4 Backend value: {} ({error})",
                sanitize_uci_text(value)
            ),
        },
        UciOption::ClearHash => {
            state.clear_alpha_beta();
            Ok(())
        }
        UciOption::SyzygyPath => set_syzygy_path(state, value, output),
        UciOption::EngineAbout => Ok(()),
        UciOption::Chess960
        | UciOption::ShowWdl
        | UciOption::AnalyseMode
        | UciOption::Ponder
        | UciOption::Syzygy50MoveRule => set_check_option(state, option, value, output),
        #[cfg(feature = "bt4")]
        UciOption::Bt4Device => {
            let range = SpinRange {
                name: option.spec().0,
                min: 0,
                max: MAX_BT4_DEVICE_INDEX as u64,
            };
            let Some(device) = range.parse::<usize>(value) else {
                return range.refuse(output, value, None);
            };
            apply_bt4_selection(state, state.bt4_backend, device, range.name, value, output)
        }
        UciOption::Threads
        | UciOption::Hash
        | UciOption::MultiPv
        | UciOption::SyzygyCache
        | UciOption::SyzygyProbeDepth
        | UciOption::SyzygyProbeLimit
        | UciOption::MoveOverhead => set_spin_option(state, option, value, output),
        #[cfg(janus_uci_tuning)]
        UciOption::ClockMovesToGo
        | UciOption::FallingEvalPercent
        | UciOption::RootFailHighReduction => set_spin_option(state, option, value, output),
        #[cfg(feature = "mcts")]
        UciOption::MctsTreeNodes => set_spin_option(state, option, value, output),
    }
}

/// Used for deciding whether a `setoption` line the reader refused must still
/// reach the engine state.
///
/// Only an option whose failed request refuses to search does. Every other
/// option keeps its previous value after a refused line, as it does after an
/// invalid value, and the line's own diagnostic already says so.
///
/// # Arguments
///
/// * `name` - option name read from the refused line
///
/// # Returns
///
/// Whether `name` selects `Search`, `Eval` or `Eval File`.
pub(super) fn refuses_search_when_refused(name: &str) -> bool {
    matches!(
        UciOption::from_name(name),
        Some(UciOption::Search | UciOption::Eval | UciOption::EvalFile)
    )
}

/// Used for recording the refusal a refused `setoption` line leaves for an
/// option whose failed request refuses to search.
///
/// The option keeps its previous value, which is not the one the caller sent,
/// so `go` and `bench` (and `eval`, for the evaluator options) refuse as they
/// do after an invalid `Search` or `Eval` value or an `Eval File` that did not
/// load. The request that clears that failure clears this one: a supported
/// `Search`, a valid `Eval`, or an `Eval File` that loads or is cleared;
/// explicit `Eval=Classical` leaves a refused `Eval File` unenforced, as it
/// leaves a failed load. The stored text is the option's canonical spelling
/// and the reader's reason, never the refused bytes.
///
/// # Arguments
///
/// * `state` - engine state receiving the refusal
/// * `name` - option name read from the refused line; any other option is
///   ignored
/// * `reason` - why the reader refused the line
pub(super) fn record_refused_set_option(state: &mut EngineState, name: &str, reason: &str) {
    let Some(option) = UciOption::from_name(name) else {
        return;
    };
    let (failure, consequence) = match option {
        UciOption::Search => (
            &mut state.option_failures.search,
            "this would not be the search requested",
        ),
        UciOption::Eval => (
            &mut state.option_failures.eval,
            "the active evaluator is whatever was configured before",
        ),
        UciOption::EvalFile => {
            state.pending_default_eval_file = None;
            (
                &mut state.option_failures.eval_file,
                "the active evaluator is not the one configured",
            )
        }
        _ => return,
    };
    let spelling = option.spec().0;
    *failure = Some(format!(
        "setoption name {spelling} was refused ({reason}), so {consequence}. Refusing to search."
    ));
}

/// Used for applying the `Search` combo.
///
/// An unrecognised value, or MCTS in a build without that feature, records a
/// refusal while retaining the active algorithm. A later supported selection
/// clears only the search refusal; readiness and non-search commands remain
/// available while the request is unsatisfied. Family restrictions name the
/// active evaluator and keep MCTS selected when it is compiled in. An
/// `AlphaBeta` request clears the search refusal even then: it replaces the
/// refused request, so what follows is the same as with no earlier refusal.
///
/// # Arguments
///
/// * `state` - engine state receiving the accepted value
/// * `value` - option value from `setoption`
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
fn set_search<W: Write>(state: &mut EngineState, value: &str, output: &mut W) -> io::Result<()> {
    if value.eq_ignore_ascii_case(ALPHA_BETA)
        || value.eq_ignore_ascii_case("alpha-beta")
        || value.eq_ignore_ascii_case("ab")
    {
        state.option_failures.search = None;
        let kind = state.active_evaluator.kind();
        if kind.supports_search(SearchMode::AlphaBeta) {
            state.search_mode = SearchMode::AlphaBeta;
        } else {
            #[cfg(feature = "mcts")]
            {
                state.search_mode = SearchMode::Mcts;
                writeln!(
                    output,
                    "info string {} evaluation supports MCTS only; Search remains MCTS",
                    kind.uci_name()
                )?;
            }
            #[cfg(not(feature = "mcts"))]
            writeln!(
                output,
                "info string {} evaluation supports MCTS only, which was not compiled into this build",
                kind.uci_name()
            )?;
        }
    } else if value.eq_ignore_ascii_case(MCTS) || value.eq_ignore_ascii_case("puct") {
        #[cfg(feature = "mcts")]
        {
            state.option_failures.search = None;
            state.search_mode = SearchMode::Mcts;
        }
        #[cfg(not(feature = "mcts"))]
        {
            state.option_failures.search = Some(
                "MCTS search was not compiled into this build, so this would not be the \
                 search requested. Refusing to search."
                    .to_owned(),
            );
            writeln!(
                output,
                "info string MCTS search was not compiled into this build; Search remains AlphaBeta"
            )?;
        }
    } else {
        let value = sanitize_uci_text(value);
        writeln!(output, "info string invalid Search value: {value}")?;
        state.option_failures.search = Some(format!(
            "Search value {value} names no search, so this would not be the search requested. \
             Refusing to search."
        ));
    }
    Ok(())
}

/// Used for recording an evaluator selection and installing it when its model
/// is available.
///
/// An unavailable or invalid selection leaves the active evaluator and cached
/// model intact, but records a refusal to search. Only an accepted selection
/// clones the cached evaluator for installation; a family mismatch borrows it
/// for diagnostics. `Auto` reuses the cached model or falls back to Classical
/// without clearing an earlier file-load failure.
/// An active neural evaluator always owns the current cached model: file loads
/// install both together unless explicit Classical is active. Selecting that
/// same family therefore only corrects the request, retaining warm search state.
/// `Eval File` still loads its path again, so replacing a file can replace its
/// weights even when the path and family stay the same.
///
/// # Arguments
///
/// * `state` - engine state receiving the accepted request
/// * `value` - option value from `setoption`
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
fn set_eval<W: Write>(state: &mut EngineState, value: &str, output: &mut W) -> io::Result<()> {
    let Some(selection) = parse_evaluator_selection(value) else {
        let value = sanitize_uci_text(value);
        state.option_failures.eval = Some(format!(
            "Eval value {value} names no evaluator, so the active one is whatever was \
             configured before. Refusing to search."
        ));
        return writeln!(output, "info string invalid Eval value: {value}");
    };
    state.requested_evaluator = selection;
    state.option_failures.eval = None;
    apply_default_eval_file(state, output)?;
    match selection {
        // Auto changes the selection only; a failed file request must still
        // refuse rather than play the older cached model.
        EvaluatorSelection::Auto => {
            let kind = state
                .loaded_evaluator
                .as_ref()
                .map_or(EvaluatorKind::Classical, JanusEvaluator::kind);
            if state.active_evaluator.kind() == kind {
                return Ok(());
            }
            let evaluator = state
                .loaded_evaluator
                .clone()
                .unwrap_or(JanusEvaluator::Classical);
            install_evaluator(state, evaluator, output)
        }
        // A failed file request stays recorded: explicit Classical leaves it
        // unenforced, and a later neural selection enforces it again instead
        // of accepting an older cached model.
        EvaluatorSelection::Exact(EvaluatorKind::Classical) => {
            if state.active_evaluator.kind() == EvaluatorKind::Classical {
                return Ok(());
            }
            install_evaluator(state, JanusEvaluator::Classical, output)
        }
        selection => match state.loaded_evaluator.as_ref() {
            Some(evaluator) if selection.accepts(evaluator.kind()) => {
                if state.active_evaluator.kind() == evaluator.kind() {
                    return Ok(());
                }
                let evaluator = evaluator.clone();
                install_evaluator(state, evaluator, output)
            }
            Some(evaluator) => writeln!(
                output,
                "info string loaded Eval File is {}, not {}; load a compatible model first",
                evaluator.kind().uci_name(),
                selection.uci_name()
            ),
            None => writeln!(
                output,
                "info string neural evaluation requires setoption name Eval File value PATH"
            ),
        },
    }
}

/// Used for applying `Eval File`: loading a network from the exact path, or
/// clearing the cached one on an empty value. Only displayed text is
/// sanitized: filesystem paths stay intact.
///
/// A load that fails preserves the cached and active evaluators and records a
/// refusal. Explicit Classical keeps the newly loaded model in the cache only;
/// otherwise installation owns the loaded evaluator and the cache retains a
/// clone for later selections. Digest reporting needs only the model's family.
/// Model errors and the stored refusal replace control characters with spaces
/// so neither immediate diagnostics nor later scoring refusals forge UCI lines.
///
/// # Arguments
///
/// * `state` - engine state receiving the loaded network
/// * `value` - network path, or an empty / `<empty>` value to clear
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
fn set_eval_file<W: Write>(state: &mut EngineState, value: &str, output: &mut W) -> io::Result<()> {
    if value.is_empty() || value.eq_ignore_ascii_case("<empty>") {
        state.loaded_evaluator = None;
        state.loaded_evaluator_path = None;
        state.option_failures.eval_file = None;
        // Keep the explicit selection: a neural request must still refuse
        // scoring until its network is loaded again.
        if state.active_evaluator.kind() != EvaluatorKind::Classical {
            install_evaluator(state, JanusEvaluator::Classical, output)?;
        }
        return writeln!(
            output,
            "info string cleared Eval File; active evaluator Classical"
        );
    }
    load_eval_file(state, value, output)
}

/// Resolve the build's model once when the session needs an evaluator. An
/// explicit file request supersedes it, and Classical can defer it until
/// the controller selects a neural evaluator or Auto.
///
/// # Errors
///
/// Returns an I/O error if the result cannot be written to the UCI sink.
pub(super) fn apply_default_eval_file<W: Write>(
    state: &mut EngineState,
    output: &mut W,
) -> io::Result<()> {
    if !state.classical_requested() {
        if let Some(path) = state.pending_default_eval_file.take() {
            load_eval_file(state, &path, output)?;
        }
    }
    Ok(())
}

/// Install a network from the embedded image or a literal path and record
/// a refusal on load failure.
///
/// # Errors
///
/// Returns an I/O error if the result cannot be written to the UCI sink.
fn load_eval_file<W: Write>(
    state: &mut EngineState,
    value: &str,
    output: &mut W,
) -> io::Result<()> {
    let displayed_path = sanitize_uci_text(value);
    match load_evaluator(
        value,
        #[cfg(feature = "bt4")]
        state.bt4_backend,
        #[cfg(feature = "bt4")]
        state.bt4_device,
        #[cfg(feature = "bt4")]
        state.search_threads,
    ) {
        Ok(LoadedEvaluator { evaluator, digest }) => {
            state.loaded_evaluator_path = Some(value.to_owned());
            // Preserve explicit Classical while caching the model. Other
            // selections install the new family, with a mismatched explicit
            // neural request still rejected at the scoring boundary.
            if state.classical_requested() {
                state.loaded_evaluator = Some(evaluator);
                writeln!(
                    output,
                    "info string loaded Eval File: {displayed_path}; Eval=Classical remains active"
                )?;
            } else {
                state.loaded_evaluator = Some(evaluator.clone());
                install_evaluator(state, evaluator, output)?;
                writeln!(output, "info string loaded evaluator: {displayed_path}")?;
            }
            report_network_digest(value, digest, output)?;
            state.option_failures.eval_file = None;
        }
        Err(error) => {
            writeln!(
                output,
                "info string failed to load Eval File: {}",
                sanitize_uci_text(&error)
            )?;
            if state.classical_requested() {
                writeln!(
                    output,
                    "info string Eval=Classical remains active; a neural Eval refuses until a file loads"
                )?;
            }
            state.option_failures.eval_file = Some(format!(
                "Eval File {displayed_path} did not load, so the active evaluator is not the one \
                 configured -- a relative path resolves against the engine's working \
                 directory, not yours. Refusing to search."
            ));
        }
    }
    Ok(())
}

/// Used for applying `SyzygyPath`: opening the tablebase directories, or
/// disabling probing on an empty value.
///
/// A path list that fails to open leaves the previous tablebases in place.
///
/// # Arguments
///
/// * `state` - engine state receiving the tablebases
/// * `value` - directory list, or an empty / `<empty>` value to disable
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
fn set_syzygy_path<W: Write>(
    state: &mut EngineState,
    value: &str,
    output: &mut W,
) -> io::Result<()> {
    let path = value.trim();
    if path.is_empty() || path.eq_ignore_ascii_case("<empty>") {
        if state.syzygy.take().is_some() {
            state.apply_syzygy_to_workers();
        }
        return writeln!(output, "info string Syzygy tablebases disabled");
    }
    match Tablebases::new(path) {
        Ok(tables) => {
            let separator = if cfg!(windows) { ';' } else { ':' };
            for directory in path.split(separator).filter(|part| !part.is_empty()) {
                if let Err(error) = std::fs::read_dir(directory) {
                    return writeln!(
                        output,
                        "info string failed to set SyzygyPath: {}: {error}",
                        sanitize_uci_text(directory)
                    );
                }
            }
            if tables.wdl_file_count() == 0 {
                writeln!(
                    output,
                    "info string Syzygy warning: no usable WDL files; probing unavailable"
                )?;
            }
            writeln!(
                output,
                "info string Syzygy: found {} WDL and {} DTZ files (up to {}-man)",
                tables.wdl_file_count(),
                tables.dtz_file_count(),
                tables.max_cardinality()
            )?;
            tables.set_cache_bytes(state.syzygy_cache_mib * 1024 * 1024);
            state.syzygy = Some(Arc::new(tables));
            state.apply_syzygy_to_workers();
            Ok(())
        }
        Err(error) => writeln!(output, "info string failed to set SyzygyPath: {error}"),
    }
}

/// Used for applying one spin option's value.
///
/// `Threads`, `Hash` and `MultiPV` name the setting that stays in force when
/// their value is refused; the others state the range alone. A refused value
/// changes nothing.
///
/// # Arguments
///
/// * `state` - engine state receiving the accepted number
/// * `option` - the spin option being set; other named kinds are ignored
/// * `value` - option value from `setoption`
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
fn set_spin_option<W: Write>(
    state: &mut EngineState,
    option: UciOption,
    value: &str,
    output: &mut W,
) -> io::Result<()> {
    let (name, OptionKind::Spin(_, min, max)) = option.spec() else {
        return Ok(());
    };
    let range = SpinRange { name, min, max };
    match option {
        UciOption::Threads => return set_threads(state, &range, value, output),
        UciOption::Hash => {
            let Some(megabytes) = range.parse::<usize>(value) else {
                return range.refuse(output, value, Some(state.hash_mb));
            };
            if state.hash_mb != megabytes {
                state.hash_mb = megabytes;
                state.alpha_beta_dirty = true;
            }
        }
        UciOption::MultiPv => {
            let Some(multi_pv) = range.parse::<usize>(value) else {
                return range.refuse(output, value, Some(state.multi_pv));
            };
            state.multi_pv = multi_pv;
        }
        #[cfg(feature = "mcts")]
        UciOption::MctsTreeNodes => {
            let Some(nodes) = range.parse::<usize>(value) else {
                return range.refuse(output, value, None);
            };
            state.mcts_tree_nodes = nodes;
        }
        UciOption::MoveOverhead => {
            let Some(milliseconds) = range.parse::<u64>(value) else {
                return range.refuse(output, value, None);
            };
            state.move_overhead_ms = milliseconds;
        }
        UciOption::SyzygyCache => {
            let Some(mebibytes) = range.parse::<usize>(value) else {
                return range.refuse(output, value, Some(state.syzygy_cache_mib));
            };
            if state.syzygy_cache_mib != mebibytes {
                state.syzygy_cache_mib = mebibytes;
                if let Some(tables) = &state.syzygy {
                    tables.set_cache_bytes(mebibytes * 1024 * 1024);
                }
            }
        }
        UciOption::SyzygyProbeDepth => {
            let Some(depth) = range.parse::<u8>(value) else {
                return range.refuse(output, value, None);
            };
            if state.syzygy_probe_depth != depth {
                state.syzygy_probe_depth = depth;
                if state.syzygy.is_some() {
                    state.apply_syzygy_to_workers();
                }
            }
        }
        UciOption::SyzygyProbeLimit => {
            let Some(limit) = range.parse::<u8>(value) else {
                return range.refuse(output, value, None);
            };
            if state.syzygy_probe_limit != limit {
                state.syzygy_probe_limit = limit;
                if state.syzygy.is_some() {
                    state.apply_syzygy_to_workers();
                }
            }
        }
        #[cfg(feature = "bt4")]
        UciOption::Bt4Backend | UciOption::Bt4Device => {}
        #[cfg(janus_uci_tuning)]
        UciOption::ClockMovesToGo
        | UciOption::FallingEvalPercent
        | UciOption::RootFailHighReduction => {
            return tuning::set_option(state, option, &range, value, output);
        }
        // These named kinds are routed elsewhere; additions must update this match.
        UciOption::Search
        | UciOption::Eval
        | UciOption::EvalFile
        | UciOption::ClearHash
        | UciOption::Chess960
        | UciOption::ShowWdl
        | UciOption::AnalyseMode
        | UciOption::EngineAbout
        | UciOption::Ponder
        | UciOption::SyzygyPath
        | UciOption::Syzygy50MoveRule => {}
    }
    Ok(())
}

/// Applies a validated thread count, deferring worker allocation until readiness.
/// Equal requests preserve the installed search tables and heuristic state.
///
/// # Arguments
///
/// * `state` - worker configuration to update
/// * `range` - advertised bounds and refusal wording
/// * `value` - requested decimal worker count
/// * `output` - diagnostics for refusal or evaluator threading limits
///
/// # Errors
///
/// Returns an error if the diagnostic sink fails.
fn set_threads<W: Write>(
    state: &mut EngineState,
    range: &SpinRange,
    value: &str,
    output: &mut W,
) -> io::Result<()> {
    let Some(threads) = range.parse::<usize>(value) else {
        return range.refuse(output, value, Some(state.search_threads));
    };
    if state.search_threads == threads {
        return Ok(());
    }
    state.search_threads = threads;
    state.helper_threads.truncate(threads);
    #[cfg(any(feature = "bt4", feature = "cnn"))]
    configure_inference_threads(&state.active_evaluator, threads);
    state.alpha_beta_dirty = true;
    #[cfg(feature = "mcts")]
    note_configured_threading(state, output)?;
    Ok(())
}

/// Used for applying one check option's value.
///
/// # Arguments
///
/// * `state` - engine state receiving the accepted flag
/// * `option` - the check option being set; any other option is ignored
/// * `value` - option value from `setoption`
/// * `output` - sink receiving diagnostics
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
fn set_check_option<W: Write>(
    state: &mut EngineState,
    option: UciOption,
    value: &str,
    output: &mut W,
) -> io::Result<()> {
    let Some(enabled) = parse_check_option(value) else {
        return writeln!(
            output,
            "info string invalid {} value: {}",
            option.spec().0,
            sanitize_uci_text(value)
        );
    };
    match option {
        UciOption::Chess960 => state.uci_chess960 = enabled,
        UciOption::ShowWdl => state.show_wdl = enabled,
        UciOption::Ponder => state.ponder_enabled = enabled,
        UciOption::Syzygy50MoveRule => {
            if state.syzygy_rule50 != enabled {
                state.syzygy_rule50 = enabled;
                if state.syzygy.is_some() {
                    state.apply_syzygy_to_workers();
                }
            }
        }
        // `UCI_AnalyseMode` is accepted and ignored (`JAN-UCI-020`).
        UciOption::AnalyseMode => {}
        #[cfg(feature = "bt4")]
        UciOption::Bt4Backend | UciOption::Bt4Device => {}
        UciOption::Search
        | UciOption::Eval
        | UciOption::EvalFile
        | UciOption::ClearHash
        | UciOption::EngineAbout
        | UciOption::SyzygyPath
        | UciOption::Threads
        | UciOption::Hash
        | UciOption::MultiPv
        | UciOption::SyzygyCache
        | UciOption::SyzygyProbeDepth
        | UciOption::SyzygyProbeLimit
        | UciOption::MoveOverhead => {}
        #[cfg(janus_uci_tuning)]
        UciOption::ClockMovesToGo
        | UciOption::FallingEvalPercent
        | UciOption::RootFailHighReduction => {}
        #[cfg(feature = "mcts")]
        UciOption::MctsTreeNodes => {}
    }
    Ok(())
}

/// Used for parsing documented evaluator names and narrow
/// backwards-compatible aliases.
///
/// Matching is case-insensitive; `nnue` maps to the generic
/// [`EvaluatorSelection::AnyNnue`] alias.
///
/// # Arguments
///
/// * `value` - UCI `Eval` combo value
///
/// # Returns
///
/// Parsed selection, or [`None`] for an unrecognized name.
pub(super) fn parse_evaluator_selection(value: &str) -> Option<EvaluatorSelection> {
    EVAL_VARS
        .iter()
        .copied()
        .find(|selection| selection.uci_name().eq_ignore_ascii_case(value))
        .or_else(|| {
            EVAL_ALIASES
                .into_iter()
                .find(|(alias, _)| alias.eq_ignore_ascii_case(value))
                .map(|(_, selection)| selection)
        })
}

/// Used for parsing common textual and numeric forms of a UCI check option.
///
/// Accepts `true`/`false`, `1`/`0`, and `on`/`off`, matching text
/// case-insensitively.
///
/// # Arguments
///
/// * `value` - check option value
///
/// # Returns
///
/// Parsed flag, or [`None`] for an unrecognized value.
pub(super) fn parse_check_option(value: &str) -> Option<bool> {
    if value.eq_ignore_ascii_case("true") || value == "1" || value.eq_ignore_ascii_case("on") {
        Some(true)
    } else if value.eq_ignore_ascii_case("false")
        || value == "0"
        || value.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

/// Check the actual handshake against a fresh session. The exhaustive match
/// makes each new option declare how its initial value can be observed.
#[test]
fn advertised_defaults_are_the_initial_state() {
    let mut handshake = Vec::new();
    write_option_lines(&mut handshake).unwrap();
    let handshake = String::from_utf8(handshake).unwrap();
    let mut lines = handshake.lines();
    for &option in UciOption::ALL {
        let (name, kind) = option.spec();
        let line = lines.next().unwrap();
        let text = line
            .strip_prefix(&format!("option name {name} type "))
            .unwrap();
        let default = match kind {
            Spin(..) => {
                text.strip_prefix("spin default ")
                    .unwrap()
                    .split_once(" min ")
                    .unwrap()
                    .0
            }
            Combo(_) => {
                text.strip_prefix("combo default ")
                    .unwrap()
                    .split_once(" var ")
                    .unwrap()
                    .0
            }
            Check(_) => text.strip_prefix("check default ").unwrap(),
            Text(_) => text.strip_prefix("string default ").unwrap(),
            Button => {
                assert_eq!(text, "button");
                continue;
            }
        };
        let mut state = EngineState::new();
        let current = |state: &EngineState| match option {
            UciOption::Search => match state.search_mode {
                SearchMode::AlphaBeta => ALPHA_BETA.to_owned(),
                #[cfg(feature = "mcts")]
                SearchMode::Mcts => MCTS.to_owned(),
            },
            UciOption::Eval => state.requested_evaluator.uci_name().to_owned(),
            UciOption::EvalFile => state
                .loaded_evaluator_path
                .as_deref()
                .unwrap_or("<empty>")
                .to_owned(),
            #[cfg(feature = "bt4")]
            UciOption::Bt4Backend => state.bt4_backend.option_name().to_owned(),
            #[cfg(feature = "bt4")]
            UciOption::Bt4Device => state.bt4_device.to_string(),
            UciOption::Threads => state.search_threads.to_string(),
            UciOption::Hash => state.hash_mb.to_string(),
            UciOption::ClearHash => unreachable!("button has no default"),
            #[cfg(janus_uci_tuning)]
            UciOption::ClockMovesToGo => state.clock_moves_to_go.to_string(),
            #[cfg(janus_uci_tuning)]
            UciOption::FallingEvalPercent => state.tuning.falling_eval_percent.to_string(),
            #[cfg(janus_uci_tuning)]
            UciOption::RootFailHighReduction => state.tuning.root_fail_high_reduction.to_string(),
            #[cfg(feature = "mcts")]
            UciOption::MctsTreeNodes => state.mcts_tree_nodes.to_string(),
            UciOption::MultiPv => state.multi_pv.to_string(),
            UciOption::Chess960 => state.uci_chess960.to_string(),
            UciOption::ShowWdl => state.show_wdl.to_string(),
            // These two protocol values carry no mutable setting.
            UciOption::AnalyseMode => "false".to_owned(),
            UciOption::EngineAbout => ENGINE_ABOUT.to_owned(),
            UciOption::Ponder => state.ponder_enabled.to_string(),
            UciOption::SyzygyPath => {
                assert!(state.syzygy.is_none());
                "<empty>".to_owned()
            }
            UciOption::SyzygyCache => state.syzygy_cache_mib.to_string(),
            UciOption::SyzygyProbeDepth => state.syzygy_probe_depth.to_string(),
            UciOption::SyzygyProbeLimit => state.syzygy_probe_limit.to_string(),
            UciOption::Syzygy50MoveRule => state.syzygy_rule50.to_string(),
            UciOption::MoveOverhead => state.move_overhead_ms.to_string(),
        };
        // The coordinator defers a configured network until the first request.
        if option == UciOption::EvalFile && !DEFAULT_EVAL_FILE.is_empty() {
            assert_eq!(default, sanitize_uci_text(DEFAULT_EVAL_FILE));
            assert!(state.loaded_evaluator.is_none());
            continue;
        }
        assert_eq!(current(&state), default, "{line}");
        let mut output = Vec::new();
        handle_set_option(&mut state, name, default, &mut output).unwrap();
        assert_eq!(current(&state), default, "{line}");
        assert!(
            crate::commands::unsatisfied_option_request(&state).is_none(),
            "{line}"
        );
    }
    assert!(lines.next().is_none());
}
