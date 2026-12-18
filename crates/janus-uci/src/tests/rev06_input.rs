//! Interactive regression for clock accounting behind a blocked idle command.

use super::{ChunkReader, SharedOutput, EVENT_WAIT};
use crate::cli::run;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;

/// Provides a script and signals when the reader moves on after `go`.
struct WatchedInput {
    /// Script chunks become available only when the test supplies them.
    input: BufReader<ChunkReader>,
    /// Total bytes before and including the search command's newline.
    unread: usize,
    /// Sent when the reader resumes framing after forwarding the search.
    go_read: Option<Sender<()>>,
}

impl Read for WatchedInput {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let bytes = self.fill_buf()?.read(buffer)?;
        self.consume(bytes);
        Ok(bytes)
    }
}

impl BufRead for WatchedInput {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.unread == 0 {
            if let Some(go_read) = self.go_read.take() {
                let _ = go_read.send(());
            }
        }
        self.input.fill_buf()
    }

    fn consume(&mut self, amount: usize) {
        self.input.consume(amount);
        self.unread -= amount;
    }
}

/// Holds the coordinator inside the debug command's final output write.
struct GatedOutput {
    /// Output collected for the final search assertions.
    output: SharedOutput,
    /// Last completed byte line, including split formatter writes.
    line: Vec<u8>,
    /// Signals that the idle command reached its gate.
    blocked: Option<Sender<()>>,
    /// Releases the idle command when sent to or disconnected.
    release: Receiver<()>,
}

impl Write for GatedOutput {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        for &byte in buffer {
            self.line.push(byte);
            if byte == b'\n' {
                if self.line == b"info string debug off\n" {
                    if let Some(blocked) = self.blocked.take() {
                        let _ = blocked.send(());
                        let _ = self.release.recv();
                    }
                }
                self.line.clear();
            }
        }
        self.output.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}

/// A go read while an idle command is still running spends its budget waiting.
#[test]
fn go_behind_a_slow_idle_command_keeps_its_read_instant() {
    let (commands, input) = mpsc::channel();
    let (go_read, read) = mpsc::channel();
    let (blocked, reached_gate) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let output = SharedOutput::new();
    let sink = GatedOutput {
        output: output.clone(),
        line: Vec::new(),
        blocked: Some(blocked),
        release: released,
    };
    let setup = b"setoption name Hash value 1\nsetoption name Eval value Classical\nisready\n\
                  debug off\n";
    let go = b"go movetime 250\n";
    let engine = thread::spawn(move || {
        run(
            WatchedInput {
                input: BufReader::new(ChunkReader {
                    receiver: input,
                    current: Cursor::new(Vec::new()),
                }),
                unread: setup.len() + go.len(),
                go_read: Some(go_read),
            },
            sink,
        )
    });

    commands.send(setup.to_vec()).unwrap();
    reached_gate.recv_timeout(EVENT_WAIT).unwrap();
    commands.send(go.to_vec()).unwrap();
    let receipt = read.recv_timeout(Duration::from_secs(2));
    if receipt.is_ok() {
        // The channel established receipt while the idle command was blocked.
        // Hold the gate past the move budget before allowing admission.
        thread::sleep(Duration::from_millis(300));
    }
    drop(release);
    drop(commands);
    output.wait_until(EVENT_WAIT, |text| super::count_bestmoves(text) == 1);
    engine.join().unwrap().unwrap();
    let text = output.text();
    assert!(
        receipt.is_ok(),
        "the reader failed to consume go while the idle command was blocked: {receipt:?}\n{text}"
    );
    let deepest = text
        .lines()
        .filter_map(|line| {
            line.strip_prefix("info depth ")?
                .split_ascii_whitespace()
                .next()?
                .parse::<u8>()
                .ok()
        })
        .max();
    assert_eq!(deepest, Some(1), "go received a fresh budget: {text}");
}
