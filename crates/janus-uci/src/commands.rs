//! Command handling between searches.
//!
//! What the coordinator does with a command that arrives while no job is
//! running, or that must wait for the running one: applying `position`,
//! `setoption`, `ucinewgame`, `eval`, `d` and `bench` in arrival order, and
//! replaying a `position` command to install the root and its history.
//! Starting a `go` is delegated to the search and perft modules.

#[cfg(feature = "mcts")]
use super::backend::note_mcts_threading;
use super::backend::sanitize_uci_text;
use super::bench;
use super::memory::table_entry_bytes;
use super::options::{apply_default_eval_file, handle_set_option, record_refused_set_option};
use super::perft;
use super::protocol::{Command, GoOptions, PerftOptions, PositionSource, PositionSpec};
use super::report::{write_display, write_uci_identity};
use super::search::{prepare_search_threads, start_search};
use super::state::{ActiveJob, CoordinatorEvent, EngineState, SearchMode};
use super::workers::prepare_alpha_beta_workers;
#[cfg(test)]
use super::workers::{with_worker_spawner, WorkerSpawner};
use janus_core::{Move, Position, MAX_PERFT_DEPTH};
use janus_engine::MAX_DEPTH;
use janus_engine::POLICY_VALUE_HISTORY as HISTORY;
use std::borrow::Cow;
use std::io::{self, Write};
use std::sync::mpsc::SyncSender as Sender;

/// Used for applying one command while no search owns the engine state.
///
/// Accepted `go`, `go perft` and `bench` commands start a background job; every other
/// command mutates state or writes diagnostics directly.
///
/// # Arguments
///
/// * `command` - parsed protocol command
/// * `state` - engine state to read and mutate
/// * `sender` - coordinator channel handed to new background jobs
/// * `next_search_id` - monotonic identifier source for new jobs
/// * `output` - sink receiving diagnostics and responses
///
/// # Returns
///
/// Newly started job for an accepted `go`, `go perft` or `bench` command, [`None`]
/// otherwise.
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn handle_idle_command<W: Write>(
    command: Command,
    state: &mut EngineState,
    sender: &Sender<CoordinatorEvent>,
    next_search_id: &mut u64,
    output: &mut W,
) -> io::Result<Option<ActiveJob>> {
    if matches!(
        command,
        Command::IsReady | Command::Go(_) | Command::Bench | Command::Eval
    ) {
        apply_default_eval_file(state, output)?;
    }
    match command {
        Command::NewGame => start_new_game(state),
        Command::Position(spec) => apply_position(state, &spec, output)?,
        Command::RejectedPosition(message) => {
            let message = sanitize_uci_text(&message);
            writeln!(output, "info string invalid command: {message}")?;
            state.rejected_position = Some(position_refusal(&message));
        }
        Command::RefusedGo(message) => {
            let message = sanitize_uci_text(&message);
            writeln!(output, "info string invalid command: {message}")?;
            writeln!(output, "bestmove 0000")?;
        }
        Command::RefusedPerft(message) => {
            let message = sanitize_uci_text(&message);
            writeln!(output, "info string invalid command: {message}")?;
        }
        Command::SetOption { name, value } => handle_set_option(state, &name, &value, output)?,
        Command::RefusedSetOption { name, reason } => {
            record_refused_set_option(state, &name, reason);
        }
        Command::Go(options) => {
            return start_go(state, &options, sender, next_search_id, output);
        }
        Command::Perft(options) => {
            return start_perft(state, options, sender, next_search_id, output);
        }
        Command::IsReady => {
            state.ensure_alpha_beta(output)?;
            prepare_alpha_beta_workers(&mut state.alpha_beta);
            prepare_search_threads(state);
            if let (true, Some(first)) = (state.debug, state.alpha_beta.first()) {
                let entry_bytes = table_entry_bytes(state.alpha_beta.len());
                let table_kib = first.transposition_entries() * entry_bytes / 1024;
                writeln!(
                    output,
                    "info string hash requested {} MiB, main table {table_kib} KiB",
                    state.hash_mb
                )?;
            }
            writeln!(output, "readyok")?;
        }
        Command::Display => {
            if state.rejected_position.is_some() {
                writeln!(
                    output,
                    "info string d note: the last position command was refused. Showing the previous board."
                )?;
            }
            write_display(&state.position, output)?;
        }
        Command::Bench => return start_bench(state, sender, next_search_id, output),
        // One machine-readable line rather than Stockfish's table: the
        // consumer is a script, and this cannot be confused with a search
        // score. Reported for the position the latest `position` command
        // installed, through whichever evaluator `Eval` selected.
        //
        // Reached only when no search is active -- the coordinator defers
        // commands while a worker runs -- so this never evaluates a position
        // a search is mutating.
        Command::Eval => report_eval(state, output)?,
        Command::Uci => {
            write_uci_identity(output, !state.uci_identified)?;
            state.uci_identified = true;
        }
        Command::Debug(enabled) => {
            state.debug = enabled;
            writeln!(
                output,
                "info string debug {}",
                if enabled { "on" } else { "off" }
            )?;
        }
        Command::Unknown(name) => {
            writeln!(
                output,
                "info string unknown command: {}",
                sanitize_uci_text(&name)
            )?;
        }
        Command::Stop | Command::PonderHit | Command::Quit => {}
    }
    Ok(None)
}

/// Runs the ordinary idle command path with a supplied test spawn result.
#[cfg(test)]
pub(super) fn handle_idle_command_with_spawner<W: Write>(
    command: Command,
    state: &mut EngineState,
    sender: &Sender<CoordinatorEvent>,
    next_search_id: &mut u64,
    output: &mut W,
    worker_spawner: WorkerSpawner,
) -> io::Result<Option<ActiveJob>> {
    with_worker_spawner(worker_spawner, || {
        handle_idle_command(command, state, sender, next_search_id, output)
    })
}

/// Used for allocating the next background-job identifier.
///
/// The counter starts at one and wraps past zero back to one, so an identifier
/// is never zero.
///
/// # Arguments
///
/// * `next_job_id` - monotonic identifier source, advanced past the returned id
///
/// # Returns
///
/// The identifier to stamp on the job about to start.
fn take_job_id(next_job_id: &mut u64) -> u64 {
    let id = *next_job_id;
    *next_job_id = id.wrapping_add(1).max(1);
    id
}

/// Used for `ucinewgame`: the start position in the configured dialect with
/// every game-scoped cache and history cleared, and the emptied evaluation
/// caches admitted again before the game's first clock starts.
/// Installing this known board also clears a rejected position; option failures
/// remain recorded until the corresponding configuration is corrected.
///
/// # Arguments
///
/// * `state` - engine state whose position, history and worker pools reset
fn start_new_game(state: &mut EngineState) {
    state.position = Position::start_in_variant(state.uci_chess960);
    state.rejected_position = None;
    state.previous_keys.clear();
    state.position_history.clear();
    state.position_history.push(state.position.clone());
    state.clear_alpha_beta();
    prepare_alpha_beta_workers(&mut state.alpha_beta);
}

/// Used for the refusal a later `go` or `go perft` reports after a `position`
/// the engine could not install.
///
/// # Arguments
///
/// * `cause` - what the position command was refused for
///
/// # Returns
///
/// The message stored in `EngineState::rejected_position`. Callers sanitize
/// the diagnostic before storing it, so later refusals remain single UCI lines.
fn position_refusal(cause: &str) -> String {
    format!(
        "position was rejected ({cause}), so the board is not the one requested \
         and this search would be of a different position. Refusing to search."
    )
}

/// Used for installing the position a `position` command names.
///
/// A position that cannot be replayed leaves the previous one in place but is
/// recorded as rejected, so a following search refuses rather than answering a
/// question nobody asked.
///
/// # Arguments
///
/// * `state` - engine state receiving the root, its key history and positions
/// * `spec` - parsed `position` command
/// * `output` - sink receiving the refusal diagnostic
///
/// # Errors
///
/// Returns an [`io::Error`] only when writing the diagnostic fails.
fn apply_position<W: Write>(
    state: &mut EngineState,
    spec: &PositionSpec,
    output: &mut W,
) -> io::Result<()> {
    let mut repairs = Vec::new();
    match replay_position(spec, state.uci_chess960, &mut repairs) {
        Ok((position, keys, positions)) => {
            state.position = position;
            state.previous_keys = keys;
            state.position_history = positions;
            state.rejected_position = None;
            for repair in repairs {
                writeln!(output, "info string repaired FEN: {repair}")?;
            }
        }
        Err(error) => {
            // The caller asked for a different position and did not get
            // it. Keeping the old one and searching it answers a question
            // nobody asked, with a move that does not belong to the board
            // in front of the operator (`FIX-20260914-630`).
            let error = sanitize_uci_text(&error);
            writeln!(output, "info string invalid position: {error}")?;
            state.rejected_position = Some(position_refusal(&error));
        }
    }
    Ok(())
}

/// Used for starting the search a `go` command asks for.
///
/// Refusals (unsatisfied options, a mate target MCTS cannot honor, malformed
/// `searchmoves`, or worker exhaustion) produce a diagnostic and `bestmove 0000`
/// without starting work. MCTS has no mate-distance target, even when another
/// resource field would bound the search; only alpha-beta honors `go mate`.
/// External spawn errors are sanitized before entering the line-oriented stream.
///
/// # Arguments
///
/// * `state` - engine state the search takes its pools and position from
/// * `options` - parsed `go` fields
/// * `sender` - coordinator channel handed to the started job
/// * `next_search_id` - monotonic identifier source
/// * `output` - sink receiving diagnostics and refusals
///
/// # Returns
///
/// The started search, or [`None`] after a refusal.
///
/// # Errors
///
/// Returns an [`io::Error`] only when writing protocol output fails.
fn start_go<W: Write>(
    state: &mut EngineState,
    options: &GoOptions,
    sender: &Sender<CoordinatorEvent>,
    next_search_id: &mut u64,
    output: &mut W,
) -> io::Result<Option<ActiveJob>> {
    if !options.ignored.is_empty() {
        writeln!(
            output,
            "info string ignored unsupported go tokens: {}",
            sanitize_uci_text(&options.ignored.join(" "))
        )?;
    }
    if let Some(message) = unsatisfied_option_request(state) {
        writeln!(output, "info string {message}")?;
        writeln!(output, "bestmove 0000")?;
        return Ok(None);
    }
    #[cfg(feature = "mcts")]
    if state.search_mode == SearchMode::Mcts && options.mate.is_some() {
        writeln!(
            output,
            "info string invalid go mate: MCTS cannot honor a mate-distance target; select Search AlphaBeta"
        )?;
        writeln!(output, "bestmove 0000")?;
        return Ok(None);
    }
    let kind = state.active_evaluator.kind();
    if !kind.supports_search(state.search_mode) {
        writeln!(
            output,
            "info string {} evaluation supports MCTS only; select Search MCTS",
            kind.uci_name()
        )?;
        writeln!(output, "bestmove 0000")?;
        return Ok(None);
    }
    #[cfg(feature = "mcts")]
    if state.search_mode == SearchMode::Mcts && state.search_threads > 1 {
        note_mcts_threading(&state.active_evaluator, output)?;
    }
    let root_moves = match resolve_search_moves(&state.position, &options.search_moves) {
        Ok(restriction) => {
            if !restriction.ignored.is_empty() {
                writeln!(
                    output,
                    "info string searchmoves ignores moves not legal in this position: {}",
                    sanitize_uci_text(&restriction.ignored.join(" "))
                )?;
            }
            restriction.moves
        }
        Err(error) => {
            let error = sanitize_uci_text(&error);
            writeln!(output, "info string invalid searchmoves: {error}")?;
            writeln!(output, "bestmove 0000")?;
            return Ok(None);
        }
    };
    if options.ponder && state.debug && !state.ponder_enabled {
        writeln!(
            output,
            "info string go ponder accepted despite Ponder=false; command is authoritative"
        )?;
    }
    if let Some(depth) = options.depth {
        if depth > u64::from(MAX_DEPTH) {
            writeln!(output, "info string go depth clamped to {MAX_DEPTH}")?;
        } else if depth == 0 {
            writeln!(output, "info string go depth clamped to 1")?;
        }
    }
    if state.search_mode == SearchMode::AlphaBeta {
        state.ensure_alpha_beta(output)?;
    }
    let search_id = take_job_id(next_search_id);
    match start_search(state, options, root_moves, sender.clone(), search_id) {
        Ok(search) => Ok(Some(ActiveJob::Search(Box::new(search)))),
        Err(error) => {
            let error = error.to_string();
            let error = sanitize_uci_text(&error);
            writeln!(output, "info string search worker could not start: {error}")?;
            writeln!(output, "bestmove 0000")?;
            Ok(None)
        }
    }
}

/// Used for starting the node count a `go perft` command asks for.
///
/// Refusals (depth past the bound, `Threads` other than one, a rejected
/// position, a worker that cannot start) are reported on one `info string`
/// line and produce no job. External spawn errors cannot create extra records.
///
/// # Arguments
///
/// * `state` - engine state supplying the position and dialect
/// * `options` - parsed `go perft` fields
/// * `sender` - coordinator channel handed to the started job
/// * `next_search_id` - monotonic identifier source
/// * `output` - sink receiving refusals
///
/// # Returns
///
/// The started perft job, or [`None`] after a refusal.
///
/// # Errors
///
/// Returns an [`io::Error`] only when writing protocol output fails.
fn start_perft<W: Write>(
    state: &EngineState,
    options: PerftOptions,
    sender: &Sender<CoordinatorEvent>,
    next_search_id: &mut u64,
    output: &mut W,
) -> io::Result<Option<ActiveJob>> {
    if options.depth > MAX_PERFT_DEPTH {
        writeln!(
            output,
            "info string invalid go perft depth: {} (expected 0..={MAX_PERFT_DEPTH})",
            options.depth
        )?;
        return Ok(None);
    }
    if state.search_threads != 1 {
        writeln!(
            output,
            "info string go perft requires Threads=1 (configured {})",
            state.search_threads
        )?;
        return Ok(None);
    }
    if let Some(message) = &state.rejected_position {
        writeln!(output, "info string perft refused: {message}")?;
        return Ok(None);
    }
    let job_id = take_job_id(next_search_id);
    match perft::start_perft(
        &state.position,
        options,
        state.uci_chess960,
        sender.clone(),
        job_id,
    ) {
        Ok(perft) => Ok(Some(ActiveJob::Perft(Box::new(perft)))),
        Err(error) => {
            let error = error.to_string();
            let error = sanitize_uci_text(&error);
            writeln!(output, "info string perft worker could not start: {error}")?;
            Ok(None)
        }
    }
}

/// Used for the `bench` command: the fixed benchmark corpus, unless a refused
/// configuration would fingerprint the wrong settings.
///
/// The corpus is independent of the installed game position, but a refused
/// configuration must not fingerprint the old settings.
///
/// # Arguments
///
/// * `state` - installed evaluator, hash budget and option refusals
/// * `sender` - completion channel handed to the worker
/// * `next_job_id` - source of nonzero background job identifiers
/// * `output` - sink receiving configuration or spawn refusals
///
/// # Errors
///
/// Returns an [`io::Error`] only when writing protocol output fails.
fn start_bench<W: Write>(
    state: &EngineState,
    sender: &Sender<CoordinatorEvent>,
    next_job_id: &mut u64,
    output: &mut W,
) -> io::Result<Option<ActiveJob>> {
    let refusal = state
        .option_failures
        .first(state.classical_requested())
        .map(Cow::Borrowed)
        .or_else(|| unsatisfied_evaluator_request(state));
    let kind = state.active_evaluator.kind();
    if let Some(message) = refusal {
        writeln!(output, "info string bench refused: {message}")?;
        Ok(None)
    } else if !kind.supports_search(SearchMode::AlphaBeta) {
        writeln!(
            output,
            "info string bench refused: {} evaluation requires MCTS",
            kind.uci_name()
        )?;
        Ok(None)
    } else {
        let job_id = take_job_id(next_job_id);
        match bench::start_bench(state, sender.clone(), job_id) {
            Ok(job) => Ok(Some(ActiveJob::Bench(Box::new(job)))),
            Err(error) => {
                writeln!(
                    output,
                    "info string bench worker could not start: {}",
                    sanitize_uci_text(&error.to_string())
                )?;
                Ok(None)
            }
        }
    }
}

/// Used for refusing a search that would run under an evaluator nobody asked for.
///
/// An `Eval File` that cannot be read, or an `Eval` named before any file is
/// loaded, leaves the engine holding the Classical evaluator while the
/// operator believes a network is playing. Report the failure and refuse
/// to search while the requested evaluator remains unavailable.
///
/// # Arguments
///
/// * `state` - the engine state
///
/// # Returns
///
/// The message to print, or `None` when every request is satisfied. Stored
/// failures borrow the state until reporting ends; only a newly formatted
/// evaluator mismatch owns its text. Option failures precede position failures.
pub(super) fn unsatisfied_option_request(state: &EngineState) -> Option<Cow<'_, str>> {
    state
        .option_failures
        .first(state.classical_requested())
        .or(state.rejected_position.as_deref())
        .map(Cow::Borrowed)
        .or_else(|| unsatisfied_evaluator_request(state))
}

/// Used for rejecting an evaluator selection that the active model cannot
/// satisfy, independently of the installed game position or option failures.
/// The fixed-corpus benchmark shares this check with ordinary search.
/// A mismatch formats one owned message; a satisfied request allocates nothing.
fn unsatisfied_evaluator_request(state: &EngineState) -> Option<Cow<'_, str>> {
    let requested = state.requested_evaluator;
    let active = state.active_evaluator.kind();
    if requested.accepts(active) {
        return None;
    }
    Some(Cow::Owned(format!(
        "Eval was set to {} but {} is active, so this search would not be the one requested; \
         check that Eval File loaded -- a relative path resolves against the engine's working \
         directory, not yours. Refusing to search.",
        requested.uci_name(),
        active.uci_name()
    )))
}

/// Used for the `eval` command: the search score and the evaluator's raw
/// output for the installed position, on one machine-readable line.
///
/// # Arguments
///
/// * `state` - installed evaluator, position and option refusals
/// * `output` - sink receiving the refusal or the evaluation line
///
/// # Errors
///
/// Returns an [`io::Error`] only when writing protocol output fails.
fn report_eval<W: Write>(state: &mut EngineState, output: &mut W) -> io::Result<()> {
    let refusal = state
        .rejected_position
        .as_deref()
        .or(state.option_failures.eval.as_deref())
        .or(state
            .option_failures
            .enforced_eval_file(state.classical_requested()))
        .map(Cow::Borrowed)
        .or_else(|| unsatisfied_evaluator_request(state));
    if let Some(message) = refusal {
        return writeln!(output, "info string eval refused: {message}");
    }
    let EngineState {
        active_evaluator,
        position,
        ..
    } = state;
    let (score, raw) = active_evaluator.evaluate_with_raw(position);
    writeln!(
        output,
        "info string eval {score} raw {raw} evaluator {}",
        active_evaluator.kind().uci_name()
    )
}

/// Used for carrying the root restriction a `go searchmoves` list resolves
/// to, together with the entries it left out. Legal moves are owned; rejected
/// text borrows the command until its diagnostic has been written.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct SearchMoveRestriction<'a> {
    /// Used for listing the legal root moves in request order without duplicates, or
    /// [`None`] when the `go` named no `searchmoves` and every legal move is searched.
    pub(super) moves: Option<Vec<Move>>,
    /// Used for listing entries that are not a legal move at the root, in request
    /// order, as the GUI wrote them. Reported once on an `info string`, never searched.
    pub(super) ignored: Vec<&'a str>,
}

/// Used for parsing, validating, and de-duplicating `go searchmoves` at the
/// current root.
///
/// An entry that is not a legal move here is left out rather than refusing
/// the search, as Stockfish does (JAN-UCI-029); the caller reports it. A list
/// with no legal entry at all is refused instead, because searching every
/// move would answer a question the GUI did not ask.
///
/// # Arguments
///
/// * `position` - root against which move text is parsed
/// * `requested` - raw `searchmoves` tokens
///
/// # Returns
///
/// The de-duplicated legal moves and borrowed ignored entries; `moves` is
/// [`None`] when no restriction was requested. The result cannot outlive
/// `requested`; no copy of a rejected token is retained by the search.
/// Shared-core resolution generates root legal moves at most once and releases
/// its local buffer on return; request order and per-token errors are retained.
///
/// # Errors
///
/// Returns a diagnostic naming every entry when none of them is a legal UCI
/// move at the root.
pub(super) fn resolve_search_moves<'a>(
    position: &Position,
    requested: &'a [String],
) -> Result<SearchMoveRestriction<'a>, String> {
    if requested.is_empty() {
        return Ok(SearchMoveRestriction {
            moves: None,
            ignored: Vec::new(),
        });
    }
    let mut moves = Vec::with_capacity(requested.len());
    let mut ignored = Vec::new();
    let resolved = position.parse_uci_moves(requested.iter().map(String::as_str));
    for (text, result) in requested.iter().zip(resolved) {
        match result {
            Ok(mv) if !moves.contains(&mv) => moves.push(mv),
            Ok(_) => {}
            Err(_) => ignored.push(text.as_str()),
        }
    }
    if moves.is_empty() {
        return Err(format!(
            "no legal move in this position among {}",
            ignored.join(" ")
        ));
    }
    Ok(SearchMoveRestriction {
        moves: Some(moves),
        ignored,
    })
}

/// Used for replaying a UCI position and returning its root, repetition
/// keys, and recent real positions.
///
/// The returned key list contains the key of every position before its move
/// was applied. The position list retains only the newest [`HISTORY`] boards,
/// ending at the root, matching the shared CNN/BT4 temporal input window.
/// Every move is still validated; boards outside that window are never cloned
/// or retained, while repetition detection keeps the complete key history.
/// Legal-move scratch storage is reused throughout replay and released on return.
///
/// The source is parsed in the dialect `UCI_Chess960` selects. A Chess960
/// session prints castles king-to-rook, so its positions must be Chess960 even
/// when the GUI writes `KQkq` or `startpos`; parsed as orthodox they would
/// refuse the session's own castles and the next search would be refused with
/// them (`FIX-20260915-671`).
///
/// # Arguments
///
/// * `spec` - parsed `position` command
/// * `uci_chess960` - whether the session plays Chess960
/// * `repairs` - accepted FEN repairs; emit only after the whole replay succeeds
///
/// # Returns
///
/// `(root, previous_keys, positions)` triple described above.
///
/// # Errors
///
/// Returns the error text when the FEN is invalid or any move fails to
/// parse or apply.
pub(super) fn replay_position(
    spec: &PositionSpec,
    uci_chess960: bool,
    repairs: &mut Vec<String>,
) -> Result<(Position, Vec<u64>, Vec<Position>), String> {
    let mut position = match &spec.source {
        PositionSource::StartPos => Position::start_in_variant(uci_chess960),
        PositionSource::Fen(fen) => {
            let (position, notes) = Position::from_fen_tolerant_in_variant(fen, uci_chess960)
                .map_err(|error| error.to_string())?;
            repairs.extend(notes);
            position
        }
    };
    let mut previous_keys = Vec::with_capacity(spec.moves.len());
    let mut legal = Vec::new();
    let mut positions = Vec::with_capacity(spec.moves.len().saturating_add(1).min(HISTORY));
    let history_start = spec.moves.len().saturating_sub(HISTORY - 1);
    if history_start == 0 {
        positions.push(position.clone());
    }
    for (index, text) in spec.moves.iter().enumerate() {
        previous_keys.push(position.key());
        let mv: Move = position
            .parse_uci_move_with_buffer(text, &mut legal)
            .map_err(|error| error.to_string())?;
        position.make_move(mv).map_err(|error| error.to_string())?;
        if index + 1 >= history_start {
            positions.push(position.clone());
        }
    }
    Ok((position, previous_keys, positions))
}
