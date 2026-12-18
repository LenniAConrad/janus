//! Byte-bounded deferred UCI commands and their ordered control markers.

use super::input::InputDiagnostics;
use super::limits::is_unbounded_uci_search;
use super::protocol::{Command, PositionSource};
use std::collections::VecDeque;
use std::io;
use std::mem::size_of;

/// Logical limit for retained command rows and their owned buffer capacities.
pub(super) const MAX_PENDING_BYTES: usize = 4 * 1024 * 1024;

/// Charges one deferred row and the buffers the command will retain. Control
/// commands use inline coordinator state and require no byte credit.
pub(super) fn command_bytes(command: &Command) -> usize {
    fn strings_bytes(strings: &Vec<String>) -> usize {
        strings
            .iter()
            .fold(strings.capacity() * size_of::<String>(), |bytes, string| {
                bytes.saturating_add(string.capacity())
            })
    }

    let heap = match command {
        Command::Stop | Command::IsReady | Command::PonderHit | Command::Quit => return 0,
        Command::SetOption { name, value } => name.capacity().saturating_add(value.capacity()),
        Command::Position(position) => {
            let fen = match &position.source {
                PositionSource::StartPos => 0,
                PositionSource::Fen(fen) => fen.capacity(),
            };
            fen.saturating_add(strings_bytes(&position.moves))
        }
        Command::RejectedPosition(text)
        | Command::RefusedGo(text)
        | Command::RefusedPerft(text)
        | Command::RefusedSetOption { name: text, .. }
        | Command::Unknown(text) => text.capacity(),
        Command::Go(go) => {
            strings_bytes(&go.search_moves).saturating_add(strings_bytes(&go.ignored))
        }
        Command::Uci
        | Command::NewGame
        | Command::Perft(_)
        | Command::Bench
        | Command::Display
        | Command::Eval
        | Command::Debug(_) => 0,
    };
    size_of::<PendingCommand>().saturating_add(heap)
}

/// Adds the payload of the notices that follow an ordinary command to its
/// admission. Controls print notices as they are handled and need no credit.
pub(super) fn decorated_command_bytes(command: &Command, diagnostics: &InputDiagnostics) -> usize {
    let bytes = command_bytes(command);
    if bytes == 0 {
        return 0;
    }
    bytes.saturating_add(diagnostics.retained_bytes())
}

/// Controls following a single ordered command. The first stop after an
/// unmarked controller-dependent `go` can be followed by more readiness
/// requests, and another retained stop requires another ordered `go`.
#[derive(Default)]
struct ControlTail {
    ready: usize,
    stop_then_ready: Option<usize>,
}

impl ControlTail {
    fn is_empty(&self) -> bool {
        self.ready == 0 && self.stop_then_ready.is_none()
    }

    fn pop_front(&mut self) -> Option<Command> {
        if self.ready != 0 {
            self.ready -= 1;
            return Some(Command::IsReady);
        }
        self.ready = self.stop_then_ready.take()?;
        Some(Command::Stop)
    }

    fn mark_ready(&mut self) -> io::Result<()> {
        let count = self.stop_then_ready.as_mut().unwrap_or(&mut self.ready);
        *count = count.checked_add(1).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "too many deferred readiness requests",
            )
        })?;
        Ok(())
    }
}

struct PendingCommand {
    command: Command,
    diagnostics: InputDiagnostics,
    controls: ControlTail,
}

/// Ordered commands waiting for the active job to return. Attached controls
/// preserve their place between commands without a separate allocation per
/// input line. Once a row is popped, its controls move to `front_controls`.
#[derive(Default)]
pub(super) struct Pending {
    rows: VecDeque<PendingCommand>,
    front_controls: ControlTail,
    bytes: usize,
    /// Index in `rows` of the last controller-dependent `go` after the last
    /// retained stop. A single stop at the tail covers every earlier `go`.
    unmarked_go: Option<usize>,
}

impl Pending {
    /// Appends a command without notices in queue policy tests.
    #[cfg(test)]
    pub(super) fn push(&mut self, command: Command) -> io::Result<()> {
        self.push_decorated(command, InputDiagnostics::default())
    }

    /// Appends an ordered command and its notices, leaving the queue intact on refusal.
    pub(super) fn push_decorated(
        &mut self,
        command: Command,
        diagnostics: InputDiagnostics,
    ) -> io::Result<()> {
        let bytes = decorated_command_bytes(&command, &diagnostics);
        if bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "control command cannot occupy a deferred queue row",
            ));
        }
        if bytes > MAX_PENDING_BYTES - self.bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "pending command queue full; ending session to avoid searching with lost state",
            ));
        }
        self.rows
            .try_reserve(1)
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
        if matches!(&command, Command::Go(go) if go.ponder || is_unbounded_uci_search(go)) {
            self.unmarked_go = Some(self.rows.len());
        }
        self.rows.push_back(PendingCommand {
            command,
            diagnostics,
            controls: ControlTail::default(),
        });
        self.bytes += bytes;
        Ok(())
    }

    /// Takes the first command in queue policy tests.
    #[cfg(test)]
    pub(super) fn pop_front(&mut self) -> Option<Command> {
        self.pop_decorated().map(|(command, _)| command)
    }

    /// Takes the first command and its notices, or synthesizes a control in arrival order.
    pub(super) fn pop_decorated(&mut self) -> Option<(Command, InputDiagnostics)> {
        if let Some(control) = self.front_controls.pop_front() {
            return Some((control, InputDiagnostics::default()));
        }
        let PendingCommand {
            command,
            diagnostics,
            controls,
        } = self.rows.pop_front()?;
        self.front_controls = controls;
        self.bytes -= decorated_command_bytes(&command, &diagnostics);
        self.unmarked_go = self.unmarked_go.and_then(|index| index.checked_sub(1));
        Some((command, diagnostics))
    }

    /// Reports whether the next logical command is a readiness barrier.
    pub(super) fn front_is_ready(&self) -> bool {
        self.front_controls.ready != 0
    }

    /// Reports whether all deferred commands and controls have drained.
    pub(super) fn is_empty(&self) -> bool {
        self.rows.is_empty() && self.front_controls.is_empty()
    }

    /// Returns the logical charge for the remaining rows and payloads.
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Retains a stop at the tail if any newly queued search needs one.
    pub(super) fn mark_stop(&mut self) {
        if let (Some(_), Some(row)) = (self.unmarked_go.take(), self.rows.back_mut()) {
            row.controls.stop_then_ready = Some(0);
        }
    }

    /// Retains another readiness barrier at the end of the deferred sequence.
    pub(super) fn mark_ready(&mut self) -> io::Result<()> {
        let controls = self
            .rows
            .back_mut()
            .map_or(&mut self.front_controls, |row| &mut row.controls);
        controls.mark_ready()
    }

    /// Inspects the ordered command rows, excluding synthesized controls.
    #[cfg(test)]
    pub(super) fn commands(&self) -> impl DoubleEndedIterator<Item = &Command> + ExactSizeIterator {
        self.rows.iter().map(|row| &row.command)
    }

    /// Visits queued commands for in-place clock updates. Since byte accounting
    /// and stop coverage are derived at insertion, callers only update inline
    /// metadata and leave the command kind, search limits, and buffer sizes intact.
    pub(super) fn commands_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut Command> {
        self.rows.iter_mut().map(|row| &mut row.command)
    }
}
