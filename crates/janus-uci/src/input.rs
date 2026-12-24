//! The reader thread owns line framing and command timestamps.
//! Input can run ahead of dispatch within the deferred-command byte budget.

use super::backend::sanitize_uci_text;
use super::options;
use super::pending::{command_bytes, decorated_command_bytes, MAX_PENDING_BYTES};
use super::protocol::{self, Command, CommandStart, LineRead};
use super::state::CoordinatorEvent;
use std::io::{self, BufRead, Write};
use std::sync::mpsc::{Receiver, SyncSender};
use std::time::Instant;

/// Notices that belong to a line even when its command recovers or is deferred.
#[derive(Default)]
pub(super) struct InputDiagnostics {
    skipped: Option<String>,
    recovered_refusal: Option<&'static str>,
}

impl InputDiagnostics {
    fn new(start: Option<CommandStart<'_>>, recovered_refusal: Option<&'static str>) -> Self {
        let skipped = start
            .filter(|start| start.dispatchable() && !start.prefix.is_empty())
            .map(|start| {
                let mut message = format!("ignored unknown tokens before {}:", start.name);
                for token in start.prefix.split_ascii_whitespace() {
                    message.push(' ');
                    message.push_str(token);
                }
                message
            });
        Self {
            skipped,
            recovered_refusal,
        }
    }

    fn is_empty(&self) -> bool {
        self.skipped.is_none() && self.recovered_refusal.is_none()
    }

    /// Heap capacity retained by these notices while the command is pending.
    pub(super) fn retained_bytes(&self) -> usize {
        self.skipped.as_ref().map_or(0, String::capacity)
    }

    /// Writes each notice once, before the associated command's output.
    pub(super) fn write_to(self, output: &mut impl Write) -> io::Result<()> {
        if let Some(message) = self.skipped {
            writeln!(output, "info string {}", sanitize_uci_text(&message))?;
        }
        if let Some(reason) = self.recovered_refusal {
            writeln!(output, "info string invalid command: {reason}")?;
        }
        Ok(())
    }
}

/// The storage this input event can need if the coordinator defers it.
/// Job events never reserve bytes.
pub(super) fn deferred_bytes(event: &CoordinatorEvent) -> usize {
    match event {
        CoordinatorEvent::Command(command) => command_bytes(command),
        CoordinatorEvent::DecoratedCommand {
            command,
            diagnostics,
            ..
        } => decorated_command_bytes(command, diagnostics),
        _ => 0,
    }
}

/// Credit covers both reader events in flight and commands already deferred.
/// Only the reader waits. The coordinator returns released bytes without blocking.
pub(super) struct ReaderCredits {
    available: usize,
    returned: Receiver<usize>,
}

impl ReaderCredits {
    /// Starts with the full budget. Tests can reserve part of it in advance.
    pub(super) fn new(available: usize, returned: Receiver<usize>) -> Self {
        Self {
            available,
            returned,
        }
    }

    fn reserve(&mut self, bytes: usize) -> bool {
        while self.available < bytes {
            let Ok(returned) = self.returned.recv() else {
                return false;
            };
            self.available += returned;
        }
        self.available -= bytes;
        true
    }
}

/// Used for reading, bounding, and parsing input lines on the dedicated
/// reader thread.
///
/// Every parsed command, refused or unparsable line, and the final
/// end-of-input condition is forwarded as a [`CoordinatorEvent`]; the thread
/// exits after `quit`, a closed channel, end of input, or a read error. A line
/// that is too long or not UTF-8 is refused like one that does not parse, so
/// the session continues (`JAN-UCI-05`). When such a line names an
/// argument-free command first, that command still follows its refusal, as
/// it would have followed any other tokens; a `setoption` for `Search`,
/// `Eval` or `Eval File` still records the refusal its failure would.
///
/// # Arguments
///
/// * `input` - buffered command source
/// * `sender` - coordinator channel receiving reader events
/// * `credits` - deferred storage allowance, omitted by standalone parser tests
pub(super) fn read_commands<R: BufRead>(
    mut input: R,
    sender: &SyncSender<CoordinatorEvent>,
    mut credits: Option<ReaderCredits>,
) {
    let mut line = String::new();
    loop {
        let result = protocol::read_line_bounded(&mut input, &mut line);
        let received_at = Instant::now();
        let (event, diagnostics) = match result {
            Ok(LineRead::Line) => {
                let (parsed, start) = protocol::parse_with_start(&line);
                let event = match parsed {
                    Ok(command) => command.map(CoordinatorEvent::Command),
                    Err(error) => Some(refused_line_event(start, error.to_string())),
                };
                (event, InputDiagnostics::new(start, None))
            }
            Ok(LineRead::Rejected(reason)) => {
                let start = protocol::command_start(&line);
                if let Some(command) = refused_line_command(start, reason) {
                    (
                        Some(CoordinatorEvent::Command(command)),
                        InputDiagnostics::new(start, Some(reason)),
                    )
                } else {
                    (
                        Some(refused_line_event(start, reason.to_owned())),
                        InputDiagnostics::new(start, None),
                    )
                }
            }
            Ok(LineRead::End) => {
                let _ = sender.send(CoordinatorEvent::InputClosed(None));
                return;
            }
            Err(error) => {
                let _ = sender.send(CoordinatorEvent::InputClosed(Some(error)));
                return;
            }
        };
        if !forward_input(event, diagnostics, received_at, sender, &mut credits) {
            return;
        }
    }
}

/// Reserve capacity before sending. With an exhausted budget, controls and EOF
/// still pass until the reader encounters an ordinary command that cannot fit.
fn send_input_event(
    sender: &SyncSender<CoordinatorEvent>,
    event: CoordinatorEvent,
    credits: &mut Option<ReaderCredits>,
) -> bool {
    if let Some(credits) = credits {
        let bytes = deferred_bytes(&event);
        if bytes > MAX_PENDING_BYTES {
            let error = std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "command exceeds deferred input byte budget",
            );
            let _ = sender.send(CoordinatorEvent::InputClosed(Some(error)));
            return false;
        }
        if !credits.reserve(bytes) {
            return false;
        }
    }
    sender.send(event).is_ok()
}

/// Stamps commands at read time and keeps their notices with them when they
/// can be deferred. A notice without a command has no ordered work to await.
fn forward_input(
    event: Option<CoordinatorEvent>,
    diagnostics: InputDiagnostics,
    received_at: Instant,
    sender: &SyncSender<CoordinatorEvent>,
    credits: &mut Option<ReaderCredits>,
) -> bool {
    if let Some(CoordinatorEvent::Command(mut command)) = event {
        if let Command::Go(options) = &mut command {
            options.received_at = Some(received_at);
        }
        let quitting = matches!(command, Command::Quit);
        let event = if !diagnostics.is_empty() {
            CoordinatorEvent::DecoratedCommand {
                command,
                diagnostics,
                received_at,
            }
        } else if matches!(command, Command::PonderHit) {
            CoordinatorEvent::PonderHit { received_at }
        } else {
            CoordinatorEvent::Command(command)
        };
        return send_input_event(sender, event, credits) && !quitting;
    }
    if !diagnostics.is_empty()
        && !send_input_event(
            sender,
            CoordinatorEvent::InputDiagnostics(diagnostics),
            credits,
        )
    {
        return false;
    }
    match event {
        Some(event) => send_input_event(sender, event, credits),
        None => true,
    }
}

/// Used for the command a refused line still runs after its refusal.
///
/// An argument-free command qualifies (`uci`, `isready`, `ucinewgame`,
/// `stop`, `ponderhit`, `quit`): the parser ignores whatever follows its name,
/// so the bytes that got the line refused cannot change it. Dropping it left
/// a controller waiting for a `readyok`, or for the `bestmove` of an infinite
/// search it had stopped, that never came.
///
/// A `setoption` for an option whose failed request refuses to search
/// (`Search`, `Eval`, `Eval File`) qualifies too, as a refusal recorded in
/// command order: the option kept a value the caller did not ask for.
/// Dropping it let a later `go` play Classical, silently, after a Windows GUI
/// sent a network path in its ANSI code page. Any other option keeps its
/// previous value, as it does after an invalid value, so nothing follows.
///
/// # Arguments
///
/// * `start` - the command and arguments found in the refused line's kept text
/// * `reason` - why the reader refused the line
///
/// # Returns
///
/// The argument-free command or option refusal the line names first, or
/// `None` when its first command is neither or it names none.
fn refused_line_command(start: Option<CommandStart<'_>>, reason: &'static str) -> Option<Command> {
    let start = start.filter(|start| start.dispatchable())?;
    if let Some(name) = protocol::refused_option_name(start) {
        return options::refuses_search_when_refused(&name)
            .then_some(Command::RefusedSetOption { name, reason });
    }
    protocol::argument_free_command(start.name)
}

/// Used for turning a line that was refused or did not parse into the event
/// that keeps the protocol in order.
///
/// # Arguments
///
/// * `start` - the command and arguments found in the line's available text
/// * `message` - why it was refused
///
/// # Returns
///
/// A rejected `position` update, refused search, or refused perft stays in
/// command order. A malformed search still owes the caller a `bestmove`.
/// If no recognized command survives in the kept prefix, treat the line as
/// a rejected position:
/// the truncated part may have carried a position update. Other parse errors
/// can be reported immediately.
fn refused_line_event(start: Option<CommandStart<'_>>, message: String) -> CoordinatorEvent {
    let command = match start {
        None
        | Some(CommandStart {
            name: "position", ..
        }) => Command::RejectedPosition(message),
        Some(CommandStart {
            name: "go",
            arguments,
            ..
        }) => {
            if protocol::is_perft(arguments.split_ascii_whitespace().next()) {
                Command::RefusedPerft(message)
            } else {
                Command::RefusedGo(message)
            }
        }
        _ => return CoordinatorEvent::ParseError(message),
    };
    CoordinatorEvent::Command(command)
}
