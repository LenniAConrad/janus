//! Bounded, allocation-conscious parsing for the UCI command surface.
//!
//! Input lines are read through [`crate::protocol::read_line_bounded`], which
//! enforces the [`crate::protocol::MAX_LINE_BYTES`] limit before any buffer
//! can grow and refuses an over-long or non-UTF-8 line without ending the
//! stream, and are converted into [`Command`](crate::protocol::Command) values by
//! [`crate::protocol::parse`]. Unknown command names are preserved as
//! [`Command::Unknown`](crate::protocol::Command::Unknown) rather than rejected so the shell can emit
//! diagnostics without breaking the protocol stream.

// Parses untrusted input: failures are `Err`, never a panic. Tests keep their
// unwraps.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::borrow::Cow;
use std::fmt;
use std::io::{self, BufRead};
use std::time::Instant;

/// Used for bounding the accepted input line length in bytes, excluding the
/// LF or CRLF terminator. Whitespace within the content counts toward the limit.
///
/// Both [`read_line_bounded`] and [`parse`] reject longer input, so an
/// attacker-controlled stream can never force unbounded buffering. The figure
/// leaves room for any legal game as `position startpos moves ...`: the
/// 75-move rule allows at most 126 captures and pawn moves, with at most 150
/// plies before each and after the last, so at most 19,050 plies of at most
/// six bytes each with their separator, 114,300 bytes (`JAN-REVIEW-UCI-BOUNDS`).
pub(crate) const MAX_LINE_BYTES: usize = 128 * 1024;

// The line limit must admit the longest legal game (`JAN-REVIEW-UCI-LONG-GAME`)
// as one `position startpos moves ...` line. Under the 75-move rule a game has
// at most 127 * 150 plies: 126 captures and pawn moves, each preceded by at
// most 150 plies, and 150 more after the last. Each move takes at most six
// bytes, a promotion and its separator. The figures are spelled out inside the
// assertion because Rust 1.75 reports constants used only by an anonymous
// `const _` as dead code (`JAN-LINT-MSRV-DEADCONST`).
const _: () = assert!(MAX_LINE_BYTES >= "position startpos moves".len() + 127 * 150 * 6);

/// Used for the diagnostic every over-long input line produces, whichever of
/// the bounded readers notices it first; a test pins that the number quoted is
/// [`MAX_LINE_BYTES`].
const LINE_TOO_LONG: &str = "UCI input line exceeds 131072 bytes";

/// Used for the diagnostic of a line that is not UTF-8, such as a path a
/// Windows GUI sends in its ANSI code page.
const LINE_NOT_UTF8: &str = "UCI input line is not UTF-8";

/// What one call to [`read_line_bounded`] found.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LineRead {
    /// Used for reporting that a complete UTF-8 line is in the output string.
    Line,
    /// Used for reporting that the line was refused for the reason given and consumed
    /// through its terminator, so the next call reads the line after it. The output
    /// string holds a lossy decoding of at most the first [`MAX_LINE_BYTES`] bytes
    /// plus terminator, enough to name the refused command. A token the limit cut
    /// short is left out, so the prefix holds only whole tokens.
    Rejected(&'static str),
    /// Used for reporting that the input ended with nothing left to read.
    End,
}

/// A UCI command or an ordered position-admission failure.
///
/// One value corresponds to one input line accepted by [`parse`]. Commands
/// carrying structured arguments wrap them in dedicated payload types such as
/// [`PositionSpec`], [`GoOptions`], and [`PerftOptions`]. The reader also creates
/// [`Command::RejectedPosition`] when position syntax fails, preserving that
/// failed update's ordering relative to other state-changing commands.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Command {
    /// Used for starting UCI identification and option discovery.
    Uci,
    /// Used for requesting an immediate readiness acknowledgement.
    IsReady,
    /// Used for announcing that the GUI has started a new game.
    NewGame,
    /// Used for changing one named engine option.
    SetOption {
        /// Used for carrying the option name after UCI whitespace
        /// normalization.
        name: String,
        /// Used for carrying the option value, or an empty string for button
        /// options.
        value: String,
    },
    /// Used for replacing the current position and move history.
    Position(PositionSpec),
    /// Used for refusing a syntactically invalid position update in command order.
    ///
    /// Constructed by the input reader from a parse error, never by [`parse`].
    RejectedPosition(String),
    /// Reports why a `go` was refused, followed by its `bestmove 0000`,
    /// in command order behind any job still running when it arrived.
    ///
    /// The null move lets the controller distinguish refusal from a search
    /// that has yet to reply (`FIX-20260914-630`).
    ///
    /// Constructed by the input reader from a parse error, never by [`parse`].
    RefusedGo(String),
    /// Used for recording, in command order, that a `setoption` line was
    /// refused for its length or encoding, so the option it names kept a
    /// value the caller did not ask for.
    ///
    /// Constructed by the input reader after reporting the refusal, never by
    /// [`parse`].
    RefusedSetOption {
        /// Used for carrying the option name the line's kept prefix spells,
        /// joined as [`parse`] joins it.
        name: String,
        /// Used for carrying why the reader refused the line.
        reason: &'static str,
    },
    /// Used for starting a search with the supplied constraints.
    Go(GoOptions),
    /// Used for starting one bounded developer perft enumeration.
    Perft(PerftOptions),
    /// Reports a malformed developer perft in order without owing a move.
    RefusedPerft(String),
    /// Used for requesting termination of the active search.
    Stop,
    /// Used for converting an active ponder search into a normal search.
    PonderHit,
    /// Used for running the fixed developer benchmark.
    ///
    /// Not a UCI command in the specification; Stockfish carries the same
    /// extension. It searches a versioned corpus at a fixed node budget and
    /// prints a correctness fingerprint separately from the timing, so two
    /// builds on one host can be compared without a harness -- and so a
    /// comparison between builds that searched differently is visibly invalid
    /// rather than quietly wrong.
    Bench,
    /// Used for printing the installed position as a board and a FEN.
    ///
    /// Not a UCI command in the specification; Stockfish carries the same
    /// extension. Every field it prints is formatted from
    /// `janus_core::Position::to_fen`, so this crate holds no second board or
    /// FEN representation to drift from the one the search uses -- which is
    /// what the command is for.
    Display,
    /// Used for reporting the installed position's static evaluation.
    ///
    /// UCI extension that exposes static scores for network parity checks.
    Eval,
    /// Used for terminating the engine process.
    Quit,
    /// Used for enabling or disabling protocol diagnostics.
    Debug(bool),
    /// Used for preserving the first token of an unsupported command for
    /// diagnostics.
    Unknown(String),
}

/// Root position and optional move history from a UCI `position` command.
///
/// The board described by [`PositionSpec::source`] is constructed first and
/// the moves in [`PositionSpec::moves`] are then applied in order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PositionSpec {
    /// Used for describing the initial board, either `startpos` or a
    /// complete FEN string.
    pub(crate) source: PositionSource,
    /// Used for holding the UCI moves applied in order after constructing
    /// `source`.
    pub(crate) moves: Vec<String>,
}

/// Position source selected by UCI.
///
/// Distinguishes the implicit standard starting position from an explicit
/// FEN description supplied on the `position` command line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum PositionSource {
    /// Used for selecting the standard chess starting position.
    StartPos,
    /// Used for carrying complete FEN text exactly as reconstructed from
    /// command tokens.
    Fen(String),
}

/// Search constraints accepted by UCI `go`.
///
/// All limits are optional and compose; the default value places no
/// constraint on the search. Unset numeric limits are `None`, and unset flag
/// fields are `false`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct GoOptions {
    /// Used for requesting a raw nonnegative depth, saturated at `u64::MAX` by the
    /// bounded decimal parser. Search-mode admission applies its supported ceiling.
    pub(crate) depth: Option<u64>,
    /// Used for capping the aggregate number of visited nodes.
    pub(crate) nodes: Option<u64>,
    /// Used for requesting an exact per-move search time in milliseconds.
    pub(crate) move_time_ms: Option<u64>,
    /// Used for reporting White's remaining clock time in milliseconds.
    pub(crate) white_time_ms: Option<u64>,
    /// Used for reporting Black's remaining clock time in milliseconds.
    pub(crate) black_time_ms: Option<u64>,
    /// Used for reporting White's per-move increment in milliseconds.
    pub(crate) white_increment_ms: Option<u64>,
    /// Used for reporting Black's per-move increment in milliseconds.
    pub(crate) black_increment_ms: Option<u64>,
    /// Used for estimating the moves remaining until the next time control.
    ///
    /// Saturated at `u32::MAX`; zero and negative counts are absent.
    pub(crate) moves_to_go: Option<u32>,
    /// Used for requesting a mate target in full moves, saturated at `u8::MAX`.
    pub(crate) mate: Option<u8>,
    /// Used for indicating that search continues until an explicit
    /// [`Command::Stop`].
    pub(crate) infinite: bool,
    /// Used for indicating that the engine is thinking before the opponent
    /// has moved.
    pub(crate) ponder: bool,
    /// Used for restricting the search to an optional legal root-move
    /// whitelist in UCI notation.
    pub(crate) search_moves: Vec<String>,
    /// Alpha-beta clock origin. The reader stamps the line (`JAN-TM-03`).
    /// For a queued search, the coordinator advances this to the preceding
    /// finite job's natural completion if that came later.
    pub(crate) received_at: Option<Instant>,
    /// Used for holding the first `ponderhit` received while this search was still
    /// queued behind another job. The parser leaves this unset; the coordinator
    /// records it once. At admission the preceding finite job's natural
    /// completion supplies the same lower bound as for `received_at`.
    pub(crate) ponder_hit_at: Option<Instant>,
    /// Used for reporting, in line order, the tokens `go` did not recognise
    /// and skipped. The UCI specification asks an engine to ignore an unknown
    /// token and parse the rest of the line, so `go wtime 1000 foo 1` searches
    /// on the clock and the shell warns about `foo 1` (`JAN-UCI-018`).
    /// Tokens retain raw input; the shell sanitizes controls only for display.
    pub(crate) ignored: Vec<String>,
}

/// Output family selected for the developer perft command.
///
/// Chosen by the optional trailing token of `go perft <depth> [format]`;
/// the default is [`PerftFormat::Detail`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PerftFormat {
    /// Used for printing one aggregate with all seven deterministic counters
    /// and root status.
    Detail,
    /// Used for printing one all-counter row per root move followed by a
    /// checked total.
    Divide,
    /// Used for printing Stockfish-compatible node-only root rows and a
    /// final total.
    Stockfish,
}

/// Bounded arguments accepted after `go perft`.
///
/// Produced by [`parse`] for the developer perft extension; depth bounds are
/// enforced by the shell rather than the parser.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PerftOptions {
    /// Used for requesting the enumeration depth in plies.
    pub(crate) depth: u32,
    /// Used for requesting the deterministic output family.
    pub(crate) format: PerftFormat,
}

/// User-facing protocol parse error.
///
/// Fixed diagnostics borrow static text; generated messages own their text and
/// never borrow the input line. Messages can echo raw tokens, so the shell
/// sanitizes controls before display.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ParseError(Cow<'static, str>);

impl ParseError {
    /// Used for retaining an owned diagnostic or borrowing static text without
    /// allocating.
    fn new(message: impl Into<Cow<'static, str>>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for ParseError {
    /// Used for writing the human-readable parser diagnostic.
    ///
    /// # Arguments
    ///
    /// * `formatter` - destination formatter for the diagnostic text
    ///
    /// # Returns
    ///
    /// The formatter result of writing the wrapped message.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for ParseError {}

/// Used for reading one UTF-8 command line while never buffering more than
/// [`MAX_LINE_BYTES`] bytes plus an LF or CRLF line terminator.
///
/// The returned string excludes one LF or CRLF terminator. Other carriage
/// returns, including a final CR at EOF, remain content bytes. Both LF- and
/// CRLF-terminated lines may carry exactly [`MAX_LINE_BYTES`] content bytes.
/// A longer line is drained through its terminator without being stored past
/// that budget, less any token the budget cut short, and a line that is not
/// UTF-8 is refused whole; either way the stream stays in step, so one bad
/// line costs that line and not the session (`JAN-UCI-05`).
/// Interrupted reads retry in place, retaining the partial line and its size
/// budget rather than ending the command stream. UTF-8 prefixes reuse the
/// destination's allocation; invalid UTF-8 needs a replacement for lossy decoding.
///
/// # Arguments
///
/// * `reader` - buffered byte source to read one line from
/// * `output` - destination string, cleared first and then replaced with the
///   line content or, for a refused line, its lossy prefix
///
/// # Returns
///
/// [`LineRead::Line`] when a line was read into `output`,
/// [`LineRead::Rejected`] when one was refused, or [`LineRead::End`] at end
/// of input with no remaining data.
///
/// # Errors
///
/// Returns an I/O error from `reader` other than [`io::ErrorKind::Interrupted`].
pub(crate) fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    output: &mut String,
) -> io::Result<LineRead> {
    output.clear();
    let mut bytes = std::mem::take(output).into_bytes();
    let mut oversized = false;
    // Whether the budget fell inside a token, leaving a fragment at the end.
    let mut cut_inside_token = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            if bytes.is_empty() {
                return Ok(LineRead::End);
            }
            break;
        }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let take = newline.map_or(available.len(), |index| index + 1);
        // Past the budget the rest of the line is consumed, never stored.
        let room = (MAX_LINE_BYTES + 2).saturating_sub(bytes.len());
        if take > room && !oversized {
            oversized = true;
            // The first byte not kept says whether the last kept token is
            // whole; a line break or blank there ends it.
            cut_inside_token = available
                .get(room)
                .is_some_and(|byte| !byte.is_ascii_whitespace());
        }
        bytes.extend_from_slice(&available[..take.min(room)]);
        reader.consume(take);
        if newline.is_some() {
            break;
        }
    }
    if cut_inside_token {
        // A cut word must not name a command: `gopher` kept as `go` would
        // answer a search nobody asked for, and `quite` kept as `quit` would
        // end the session. Dropping the fragment leaves only whole tokens.
        let whole = bytes
            .iter()
            .rposition(u8::is_ascii_whitespace)
            .map_or(0, |index| index + 1);
        bytes.truncate(whole);
    }
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
    }
    let rejection = (oversized || bytes.len() > MAX_LINE_BYTES).then_some(LINE_TOO_LONG);
    match String::from_utf8(bytes) {
        Ok(line) => {
            *output = line;
            Ok(rejection.map_or(LineRead::Line, LineRead::Rejected))
        }
        Err(error) => {
            *output = String::from_utf8_lossy(error.as_bytes()).into_owned();
            Ok(LineRead::Rejected(rejection.unwrap_or(LINE_NOT_UTF8)))
        }
    }
}

/// Used for recognizing the first command name of a line; every name
/// [`parse`] dispatches on, and nothing else.
const COMMAND_NAMES: [&str; 14] = [
    "uci",
    "isready",
    "ucinewgame",
    "stop",
    "ponderhit",
    "quit",
    "eval",
    "d",
    "bench",
    "debug",
    "setoption",
    "position",
    "go",
    "register",
];

/// The first recognized command, with the text surrounding its name.
#[derive(Clone, Copy)]
pub(crate) struct CommandStart<'a> {
    /// Recognized command token.
    pub(crate) name: &'a str,
    /// Trimmed text before the command.
    pub(crate) prefix: &'a str,
    /// Unparsed text after the command name.
    pub(crate) arguments: &'a str,
}

impl CommandStart<'_> {
    /// Developer commands and `quit` require the first token. A misplaced
    /// command still ends discovery, so its trailing text has no effect.
    pub(crate) fn dispatchable(self) -> bool {
        self.prefix.is_empty() || !matches!(self.name, "d" | "eval" | "bench" | "quit")
    }
}

/// Finds the first recognized token, including in a refused line's kept text.
pub(crate) fn command_start(line: &str) -> Option<CommandStart<'_>> {
    let line = line.trim();
    let (offset, name) = token_spans(line).find(|(_, token)| COMMAND_NAMES.contains(token))?;
    Some(CommandStart {
        name,
        prefix: line[..offset].trim_end_matches(|ch: char| ch.is_ascii_whitespace()),
        arguments: &line[offset + name.len()..],
    })
}

/// Used for selecting a command that takes no arguments, which [`parse`]
/// returns whatever follows its name on the line, as the UCI specification
/// asks of unknown tokens.
///
/// The reader also runs one of them from a line refused for its length or
/// encoding: nothing after the name can change it, and dropping it would
/// withhold the `readyok` an `isready` owes, or leave a `stop` or `quit`
/// unobeyed.
///
/// # Arguments
///
/// * `name` - one command name, as [`command_start`] recognizes it
///
/// # Returns
///
/// The command `name` selects when it takes no arguments, or `None`.
pub(crate) fn argument_free_command(name: &str) -> Option<Command> {
    match name {
        "uci" => Some(Command::Uci),
        "isready" => Some(Command::IsReady),
        "ucinewgame" => Some(Command::NewGame),
        "stop" => Some(Command::Stop),
        "ponderhit" => Some(Command::PonderHit),
        "quit" => Some(Command::Quit),
        _ => None,
    }
}

/// Used for parsing one line without its trailing newline.
///
/// Empty or whitespace-only input returns `Ok(None)`. As the UCI
/// specification asks, unknown tokens before a UCI command are skipped, so
/// `joho debug on` is `debug on`. Developer commands and `quit` require the
/// first token. When discovery finds no eligible command, the parser returns
/// [`Command::Unknown`] with the first token. `register` returns `Ok(None)`: Janus
/// needs no registration (`JAN-UCI-10`).
/// Command discovery and argument parsing borrow tokens lazily; option values
/// remain raw text. Fixed-argument commands inspect only enough tokens to
/// enforce their existing trailing-token policy, without storing ignored or
/// refused text.
///
/// # Arguments
///
/// * `line` - one command line without its trailing newline
///
/// # Returns
///
/// `Ok(Some(command))` for a recognized or unknown command, or `Ok(None)`
/// for blank input.
///
/// # Errors
///
/// Returns [`ParseError`] when a recognized command has malformed structure,
/// an invalid numeric value, or excessive length. An unknown `go` token is not
/// an error; it is skipped and recorded in [`GoOptions::ignored`].
/// Developer commands `eval`, `d` and `bench` refuse arguments, so a mistyped
/// request cannot silently inspect the wrong board or change the benchmark.
pub(crate) fn parse(line: &str) -> Result<Option<Command>, ParseError> {
    parse_with_start(line).0
}

/// Parses a bounded line and carries the command discovery result back to
/// the reader, even when argument parsing fails. The reader uses that result
/// to report skipped tokens and route the refusal.
pub(crate) fn parse_with_start(
    line: &str,
) -> (
    Result<Option<Command>, ParseError>,
    Option<CommandStart<'_>>,
) {
    if line.len() > MAX_LINE_BYTES {
        return (Err(ParseError::new(LINE_TOO_LONG)), None);
    }
    let start = command_start(line);
    let parsed = match start {
        Some(start) if start.dispatchable() => parse_command(start),
        _ => Ok(line
            .trim()
            .split_ascii_whitespace()
            .next()
            .map(|first| Command::Unknown(first.to_owned()))),
    };
    (parsed, start)
}

/// Parses the arguments of a recognized command.
fn parse_command(start: CommandStart<'_>) -> Result<Option<Command>, ParseError> {
    let name = start.name;
    let mut tokens = start.arguments.split_ascii_whitespace();
    if let Some(command) = argument_free_command(name) {
        return Ok(Some(command));
    }
    let command = match name {
        "register" => return Ok(None),
        name @ ("eval" | "d" | "bench") if tokens.next().is_some() => {
            return Err(ParseError::new(format!("{name} takes no arguments")));
        }
        "eval" => Command::Eval,
        "d" => Command::Display,
        "bench" => Command::Bench,
        "setoption" => parse_set_option(start.arguments)?,
        "position" => Command::Position(parse_position(tokens)?),
        "debug" => Command::Debug(parse_debug(tokens)?),
        "go" if is_perft(tokens.clone().next()) => {
            tokens.next();
            Command::Perft(parse_perft(tokens)?)
        }
        "go" => Command::Go(parse_go(tokens)?),
        other => Command::Unknown(other.to_owned()),
    };
    Ok(Some(command))
}

/// Recognizes the first argument of the developer perft extension in both
/// normal parsing and refused-line routing.
pub(crate) fn is_perft(first_argument: Option<&str>) -> bool {
    first_argument == Some("perft")
}

/// Used for parsing the exact `go perft <depth> [format]` developer
/// extension.
///
/// The optional format token selects one of the three [`PerftFormat`]
/// families and defaults to `detail`.
///
/// # Arguments
///
/// * `tokens` - whitespace-split arguments after `go perft`
///
/// # Returns
///
/// The parsed perft depth and output format.
///
/// # Errors
///
/// Returns [`ParseError`] when the argument count is not one or two, the
/// depth is not a valid `u32`, or the format token is unsupported. Argument
/// count is checked first, so excess input retains its structural diagnostic.
fn parse_perft<'a>(mut tokens: impl Iterator<Item = &'a str>) -> Result<PerftOptions, ParseError> {
    let (Some(depth), format, None) = (tokens.next(), tokens.next(), tokens.next()) else {
        return Err(ParseError::new(
            "go perft expects <depth> [detail|divide|stockfish]",
        ));
    };
    let depth = depth
        .parse::<u32>()
        .map_err(|_| ParseError::new("invalid go perft depth"))?;
    let format = match format.unwrap_or("detail") {
        "detail" => PerftFormat::Detail,
        "divide" => PerftFormat::Divide,
        "stockfish" => PerftFormat::Stockfish,
        other => {
            return Err(ParseError::new(format!(
                "unsupported go perft format: {other}"
            )));
        }
    };
    Ok(PerftOptions { depth, format })
}

/// Used for parsing the required `on` or `off` argument of a `debug`
/// command.
///
/// # Arguments
///
/// * `tokens` - whitespace-split arguments after `debug`
///
/// # Returns
///
/// `true` for `debug on` and `false` for `debug off`.
///
/// # Errors
///
/// Returns [`ParseError`] when there is not exactly one argument, or it is
/// neither `on` nor `off`.
fn parse_debug<'a>(mut tokens: impl Iterator<Item = &'a str>) -> Result<bool, ParseError> {
    match (tokens.next(), tokens.next()) {
        (Some("on"), None) => Ok(true),
        (Some("off"), None) => Ok(false),
        _ => Err(ParseError::new("debug expects 'on' or 'off'")),
    }
}

/// Used for lazily locating ASCII-whitespace-separated tokens without storing
/// offsets.
///
/// The offsets preserve the skipped prefix and the raw text of option values.
/// Every split falls on an ASCII boundary, so multibyte UTF-8 within tokens stays intact;
/// Unicode whitespace within a token is content, as in `split_ascii_whitespace`.
///
/// # Arguments
///
/// * `line` - the command line to split
///
/// # Returns
///
/// Borrowed tokens with their starting byte offsets in `line`, in order.
fn token_spans(line: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut offset = 0;
    line.split_inclusive(|ch: char| ch.is_ascii_whitespace())
        .filter_map(move |segment| {
            let start = offset;
            offset += segment.len();
            let token = segment.trim_end_matches(|ch: char| ch.is_ascii_whitespace());
            (!token.is_empty()).then_some((start, token))
        })
}

/// Used for parsing multiword UCI option names and optional multiword
/// values.
///
/// Tokens between `name` and `value` are joined with single spaces to form
/// the option name. The value is the line's own text from the first token
/// after `value` to the end, trimmed, so a path keeps a run of spaces or a
/// tab (`JAN-UCI-19`). A missing `value` clause yields an empty value string.
/// Name tokens are consumed directly from their spans; only the first value
/// span is needed to copy the remaining raw text without tokenizing it.
///
/// # Arguments
///
/// * `arguments` - text after the `setoption` name
///
/// # Returns
///
/// A [`Command::SetOption`] carrying the normalized name and value.
///
/// # Errors
///
/// Returns [`ParseError`] when the `name` keyword is missing or the option
/// name is empty.
fn parse_set_option(arguments: &str) -> Result<Command, ParseError> {
    let mut tokens = token_spans(arguments);
    let name = parse_option_name(&mut tokens)?;
    let value = tokens.next().map_or_else(String::new, |(offset, _)| {
        arguments[offset..].trim_end().to_owned()
    });
    Ok(Command::SetOption { name, value })
}

/// Used for joining a `setoption` option name from the tokens after the
/// command name.
///
/// Tokens between `name` and `value` are joined with single spaces. The
/// `value` keyword is consumed, so the next token the caller reads is the
/// first of the value.
///
/// # Arguments
///
/// * `tokens` - token spans after `setoption`
///
/// # Returns
///
/// The normalized option name.
///
/// # Errors
///
/// Returns [`ParseError`] when the `name` keyword is missing or the option
/// name is empty.
fn parse_option_name<'a>(
    tokens: &mut impl Iterator<Item = (usize, &'a str)>,
) -> Result<String, ParseError> {
    if tokens.next().map(|(_, token)| token) != Some("name") {
        return Err(ParseError::new("setoption expects 'name'"));
    }
    let mut name = String::new();
    for (_, token) in tokens {
        if token == "value" {
            break;
        }
        if !name.is_empty() {
            name.push(' ');
        }
        name.push_str(token);
    }
    if name.is_empty() {
        return Err(ParseError::new("setoption has an empty name"));
    }
    Ok(name)
}

/// Used for naming the option a refused `setoption` line sets, read from the
/// line's kept prefix the way [`parse`] reads a whole line, so the line can
/// still leave the refusal that option's failure records.
///
/// The name ends at `value`, or with the kept text when no `value` follows.
/// A line cut for its length can have lost the end of such a name; what was
/// kept is then read as the name. Only a refusal is recorded from it, so a
/// misread name can never set an option.
///
/// # Arguments
///
/// * `start` - the command and arguments found in the refused line's kept text
///
/// # Returns
///
/// The option name when the first command the line names is `setoption` with
/// a nonempty name, or `None`.
pub(crate) fn refused_option_name(start: CommandStart<'_>) -> Option<String> {
    if start.name != "setoption" {
        return None;
    }
    parse_option_name(&mut token_spans(start.arguments)).ok()
}

/// Used for parsing a start position or FEN followed by an optional move
/// history.
///
/// FEN fields between `fen` and `moves` are rejoined with single spaces to
/// reconstruct the original FEN text; tokens after `moves` become the move
/// history verbatim. The source fields consume the first `moves` delimiter;
/// the remaining iterator owns no intermediate collection of history tokens.
///
/// # Arguments
///
/// * `tokens` - whitespace-split tokens after the `position` command name
///
/// # Returns
///
/// The parsed position source and move list.
///
/// # Errors
///
/// Returns [`ParseError`] when the source keyword is neither `startpos` nor
/// `fen`, when `startpos` is followed by unexpected fields before `moves`,
/// or when `fen` has no FEN fields.
fn parse_position<'a>(
    mut tokens: impl Iterator<Item = &'a str>,
) -> Result<PositionSpec, ParseError> {
    let mut fields = tokens.by_ref().take_while(|token| *token != "moves");
    let source = match (fields.next(), fields.next()) {
        (Some("startpos"), None) => PositionSource::StartPos,
        (Some("fen"), Some(first)) => {
            let mut fen = first.to_owned();
            for field in fields {
                fen.push(' ');
                fen.push_str(field);
            }
            PositionSource::Fen(fen)
        }
        (Some("startpos"), Some(_)) => {
            return Err(ParseError::new(
                "position startpos has unexpected fields before moves",
            ));
        }
        _ => return Err(ParseError::new("position expects startpos or fen")),
    };
    let moves = tokens.map(str::to_owned).collect();
    Ok(PositionSpec { source, moves })
}

/// Used for parsing supported `go` flags, numeric constraints, and root
/// moves.
///
/// Tokens are consumed left to right, so keywords may come in any order;
/// `searchmoves` collects following tokens until the next recognized `go`
/// keyword. Each occurrence must supply at least one move; nonempty lists
/// accumulate across occurrences. A token that is no keyword is skipped and
/// recorded in [`GoOptions::ignored`]; a recognised keyword whose value is missing or
/// malformed still refuses the line. One-token lookahead leaves each keyword
/// after a `searchmoves` list available to the outer loop; only final owned
/// move strings and ignored-token diagnostics are collected.
///
/// # Arguments
///
/// * `tokens` - whitespace-split arguments after the `go` command name
///
/// # Returns
///
/// The accumulated search constraints; a bare `go` yields the default
/// (unconstrained) options.
///
/// # Errors
///
/// Returns [`ParseError`] on a missing or invalid numeric value, or a
/// `searchmoves` clause with no moves.
fn parse_go<'a>(tokens: impl Iterator<Item = &'a str>) -> Result<GoOptions, ParseError> {
    let mut options = GoOptions::default();
    let mut tokens = tokens.peekable();
    while let Some(token) = tokens.next() {
        match token {
            "infinite" => options.infinite = true,
            "ponder" => options.ponder = true,
            "depth" => options.depth = Some(parse_go_number(tokens.next(), token, false)?),
            "nodes" => options.nodes = Some(parse_go_number(tokens.next(), token, false)?),
            "movetime" => {
                options.move_time_ms = Some(parse_go_number(tokens.next(), token, true)?);
            }
            "wtime" => options.white_time_ms = Some(parse_go_number(tokens.next(), token, true)?),
            "btime" => options.black_time_ms = Some(parse_go_number(tokens.next(), token, true)?),
            "winc" => {
                options.white_increment_ms = Some(parse_go_number(tokens.next(), token, true)?);
            }
            "binc" => {
                options.black_increment_ms = Some(parse_go_number(tokens.next(), token, true)?);
            }
            "movestogo" => {
                let moves = parse_go_number(tokens.next(), token, true)?;
                options.moves_to_go = u32::try_from(moves.min(u64::from(u32::MAX)))
                    .ok()
                    .filter(|moves| *moves > 0);
            }
            "mate" => {
                let moves = parse_go_number(tokens.next(), token, false)?;
                options.mate = Some(u8::try_from(moves.min(u64::from(u8::MAX))).unwrap_or(u8::MAX));
            }
            "searchmoves" => {
                let moves_start = options.search_moves.len();
                while let Some(mv) = tokens.next_if(|next| !is_go_keyword(next)) {
                    options.search_moves.push(mv.to_owned());
                }
                if options.search_moves.len() == moves_start {
                    return Err(ParseError::new("go searchmoves expects at least one move"));
                }
            }
            unknown => options.ignored.push(unknown.to_owned()),
        }
    }
    Ok(options)
}

/// Read a decimal `go` limit, saturating at `u64::MAX` without allocating.
///
/// An optional leading plus is accepted. With `negative_is_zero`, a negative
/// integer means zero; depth, nodes and mate instead refuse negative input.
/// Every digit is checked even after saturation, so overflow cannot hide a
/// malformed suffix. The caller narrows mate and moves-to-go to their storage
/// ceilings. The input line is bounded by [`MAX_LINE_BYTES`].
///
/// # Errors
///
/// Returns [`ParseError`] naming the keyword when its token is missing, has no
/// digits, contains non-ASCII decimal text, or has a disallowed minus sign.
fn parse_go_number(
    value: Option<&str>,
    name: &str,
    negative_is_zero: bool,
) -> Result<u64, ParseError> {
    let value = value.ok_or_else(|| ParseError::new(format!("go {name} expects a value")))?;
    let negative = value.starts_with('-');
    let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
    if digits.is_empty() || (negative && !negative_is_zero) {
        return Err(ParseError::new(format!("invalid go {name} value")));
    }
    let number = digits.bytes().try_fold(0_u64, |number, digit| {
        if !digit.is_ascii_digit() {
            return Err(ParseError::new(format!("invalid go {name} value")));
        }
        Ok(number
            .saturating_mul(10)
            .saturating_add(u64::from(digit - b'0')))
    })?;
    Ok(if negative { 0 } else { number })
}

/// Used for deciding whether `token` starts another supported `go` option.
///
/// Terminates the greedy `searchmoves` token collection in [`parse_go`].
///
/// # Arguments
///
/// * `token` - candidate token from the `go` command line
///
/// # Returns
///
/// `true` when the token is one of the recognized `go` keywords.
fn is_go_keyword(token: &str) -> bool {
    matches!(
        token,
        "searchmoves"
            | "ponder"
            | "wtime"
            | "btime"
            | "winc"
            | "binc"
            | "movestogo"
            | "depth"
            | "nodes"
            | "mate"
            | "movetime"
            | "infinite"
    )
}

/// Unit tests for the bounded line reader and the UCI command parser.
#[cfg(test)]
mod tests;

/// Seeded property tests for the parser and the bounded reader.
#[cfg(test)]
mod fuzz_tests;
