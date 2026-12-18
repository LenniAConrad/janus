//! Seeded property tests for the UCI parser and the bounded line reader
//! (`JAN-FUZZ-04`).
//!
//! A grammar generator builds well-formed `go`, `position` and `setoption`
//! lines from the token lists `scripts/uci_fuzz.py` drives the process with,
//! spacing tokens with any mix of ASCII whitespace, and requires each to parse
//! to exactly the fields it was built from. Mutated copies of those lines and
//! of the fuzzer's other commands must parse or be refused, never panic. The
//! reader is fed streams mixing ordinary, CRLF, overlong and non-UTF-8 lines
//! and must return each one's verdict in order. Seeds are fixed, so a failure
//! names a reproducible case.

use super::*;
use std::io::Cursor;

/// Used for drawing reproducible pseudo-random values: `SplitMix64`, the same
/// generator `janus-core`'s fuzz kit uses, which this crate cannot import.
struct SplitMix64(u64);

impl SplitMix64 {
    /// Used for drawing the next 64 random bits.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Used for drawing an index below `bound`, which must be positive.
    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(bound).unwrap()).unwrap()
    }

    /// Used for drawing a copy of one element of a non-empty slice.
    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

/// Used for supplying FENs from `scripts/uci_fuzz.py`, single-spaced as `parse`
/// rejoins them.
const FENS: [&str; 5] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 99 80",
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    "8/8/8 w - - 0 1",
];
/// Used for supplying move tokens, legal and not: `parse` keeps them verbatim
/// either way.
const MOVES: [&str; 8] = [
    "e2e4", "e7e5", "g1f3", "e1g1", "a7a8q", "0000", "zz99", "e1h1",
];
/// Used for supplying option-name and value words; none is the `value` keyword.
const WORDS: [&str; 8] = [
    "Hash",
    "Threads",
    "Move",
    "Overhead",
    "Eval",
    "File",
    "/tmp/a b.nnue",
    "true",
];
/// Used for supplying tokens that are no `go` keyword (nor `perft`, which would
/// make the line a different command), so `go` skips them (`JAN-UCI-018`).
const UNKNOWN: [&str; 4] = ["foo", "1", "garbage", "ﬁve"];
/// Used for supplying the fuzzer's other commands, the mutation seeds besides
/// generated lines.
const OTHER: [&str; 10] = [
    "isready",
    "ucinewgame",
    "stop",
    "ponderhit",
    "d",
    "eval",
    "debug on",
    "go\tdepth\t2",
    "setoption name",
    "position fen",
];

/// Used for supplying runs of ASCII whitespace the generator puts between tokens.
const GAPS: [&str; 5] = [" ", "  ", "\t", " \t ", "\x0c"];

/// Used for joining tokens with random runs of ASCII whitespace, and
/// sometimes leading or trailing whitespace too.
fn spaced(rng: &mut SplitMix64, tokens: &[String]) -> String {
    let mut line = String::new();
    if rng.below(4) == 0 {
        line.push_str(rng.pick(&GAPS));
    }
    for (index, token) in tokens.iter().enumerate() {
        if index > 0 {
            line.push_str(rng.pick(&GAPS));
        }
        line.push_str(token);
    }
    if rng.below(4) == 0 {
        line.push_str(rng.pick(&GAPS));
    }
    line
}

/// Used for building a well-formed `go` with keywords in random order and
/// unknown tokens between them, and the options it must parse to.
fn generated_go(rng: &mut SplitMix64) -> (String, GoOptions) {
    let mut expected = GoOptions::default();
    let mut clauses: Vec<Vec<String>> = Vec::new();
    for keyword in [
        "depth",
        "nodes",
        "movetime",
        "wtime",
        "btime",
        "winc",
        "binc",
        "movestogo",
        "mate",
    ] {
        if rng.below(2) == 0 {
            continue;
        }
        let value = rng.next() % 40_000 + 1;
        match keyword {
            "depth" => expected.depth = Some(value),
            "nodes" => expected.nodes = Some(value),
            "movetime" => expected.move_time_ms = Some(value),
            "wtime" => expected.white_time_ms = Some(value),
            "btime" => expected.black_time_ms = Some(value),
            "winc" => expected.white_increment_ms = Some(value),
            "binc" => expected.black_increment_ms = Some(value),
            "movestogo" => expected.moves_to_go = Some(u32::try_from(value).unwrap()),
            _ => expected.mate = Some(u8::try_from(value % 200 + 1).unwrap()),
        }
        let shown = if keyword == "mate" {
            value % 200 + 1
        } else {
            value
        };
        clauses.push(vec![keyword.to_owned(), shown.to_string()]);
    }
    for flag in ["infinite", "ponder"] {
        if rng.below(5) == 0 {
            clauses.push(vec![flag.to_owned()]);
            if flag == "infinite" {
                expected.infinite = true;
            } else {
                expected.ponder = true;
            }
        }
    }
    for index in (1..clauses.len()).rev() {
        clauses.swap(index, rng.below(index + 1));
    }
    let mut tokens = vec!["go".to_owned()];
    for clause in clauses {
        if rng.below(6) == 0 {
            let unknown = rng.pick(&UNKNOWN).to_owned();
            expected.ignored.push(unknown.clone());
            tokens.push(unknown);
        }
        tokens.extend(clause);
    }
    (spaced(rng, &tokens), expected)
}

/// Used for building a well-formed `position` and the spec it must parse to.
fn generated_position(rng: &mut SplitMix64) -> (String, PositionSpec) {
    let mut tokens = vec!["position".to_owned()];
    let source = if rng.below(2) == 0 {
        tokens.push("startpos".to_owned());
        PositionSource::StartPos
    } else {
        let fen = rng.pick(&FENS);
        tokens.push("fen".to_owned());
        tokens.extend(fen.split(' ').map(str::to_owned));
        PositionSource::Fen(fen.to_owned())
    };
    let moves: Vec<String> = (0..rng.below(6))
        .map(|_| rng.pick(&MOVES).to_owned())
        .collect();
    if !moves.is_empty() || rng.below(3) == 0 {
        tokens.push("moves".to_owned());
        tokens.extend(moves.iter().cloned());
    }
    (spaced(rng, &tokens), PositionSpec { source, moves })
}

/// Used for building a well-formed `setoption` and the command it must parse
/// to.
fn generated_setoption(rng: &mut SplitMix64) -> (String, Command) {
    let name: Vec<String> = (0..=rng.below(3))
        .map(|_| rng.pick(&WORDS).to_owned())
        .collect();
    let value: Vec<String> = (0..rng.below(4))
        .map(|_| rng.pick(&WORDS).to_owned())
        .collect();
    let mut tokens = vec!["setoption".to_owned(), "name".to_owned()];
    tokens.extend(name.iter().cloned());
    // The value comes back as written, its own whitespace included
    // (`JAN-UCI-19`), so it is built here rather than by `spaced`.
    let mut raw_value = String::new();
    if !value.is_empty() || rng.below(2) == 0 {
        tokens.push("value".to_owned());
        for (index, word) in value.iter().enumerate() {
            if index > 0 {
                raw_value.push_str(rng.pick(&GAPS));
            }
            raw_value.push_str(word);
        }
    }
    let mut line = spaced(rng, &tokens);
    if !raw_value.is_empty() {
        line.push_str(rng.pick(&GAPS));
        line.push_str(&raw_value);
        if rng.below(4) == 0 {
            line.push_str(rng.pick(&GAPS));
        }
    }
    // A name word with an inner space is two tokens, joined by one space.
    let name = name
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let expected = Command::SetOption {
        name,
        value: raw_value,
    };
    (line, expected)
}

/// Used for damaging a line: deleting, duplicating or swapping tokens,
/// inserting arbitrary characters, or cutting it short.
fn mutated(rng: &mut SplitMix64, line: &str) -> String {
    const INSERTS: [char; 8] = ['\0', '\r', '\u{2003}', 'é', '-', '9', ' ', '♔'];
    let mut chars: Vec<char> = line.chars().collect();
    for _ in 0..=rng.below(3) {
        let at = rng.below(chars.len() + 1);
        match rng.below(4) {
            0 if at < chars.len() => {
                chars.remove(at);
            }
            1 => chars.insert(at, rng.pick(&INSERTS)),
            2 => chars.truncate(at),
            _ => {
                let copy: Vec<char> = chars[at..].iter().copied().take(rng.below(12)).collect();
                chars.splice(at..at, copy);
            }
        }
    }
    chars.into_iter().collect()
}

/// Used for verifying that generated `go`, `position` and `setoption` lines
/// parse to the fields they were built from, and that 100,000 lines in all,
/// mutated ones included, parse or are refused without a panic.
#[test]
fn generated_lines_parse_to_their_fields_and_mutants_never_panic() {
    let mut rng = SplitMix64(0x4A41_4E55_535F_4634);
    for case in 0..25_000 {
        let (line, expected) = generated_go(&mut rng);
        assert_eq!(
            parse(&line).unwrap(),
            Some(Command::Go(expected)),
            "case {case}: {line:?}"
        );
        let (line, expected) = generated_position(&mut rng);
        assert_eq!(
            parse(&line).unwrap(),
            Some(Command::Position(expected)),
            "case {case}: {line:?}"
        );
        let (line, expected) = generated_setoption(&mut rng);
        assert_eq!(
            parse(&line).unwrap(),
            Some(expected),
            "case {case}: {line:?}"
        );
        let seed = match rng.below(4) {
            0 => generated_go(&mut rng).0,
            1 => generated_position(&mut rng).0,
            2 => generated_setoption(&mut rng).0,
            _ => rng.pick(&OTHER).to_owned(),
        };
        let _ = parse(&mutated(&mut rng, &seed));
    }
}

/// Used for verifying that a stream of ordinary, CRLF, overlong, non-UTF-8 and
/// empty lines reads back line by line with each one's verdict, and that
/// `parse` refuses any string over [`MAX_LINE_BYTES`] however it arrived.
#[test]
fn the_bounded_reader_returns_every_lines_verdict_in_order() {
    let mut rng = SplitMix64(0x4C49_4E45_535F_4634);
    for _ in 0..40 {
        let mut stream = Vec::new();
        let mut expected: Vec<Result<String, &str>> = Vec::new();
        for _ in 0..=rng.below(12) {
            let line = generated_go(&mut rng).0;
            let ending: &[u8] = if rng.below(2) == 0 { b"\n" } else { b"\r\n" };
            match rng.below(5) {
                0 => {
                    let long = "x".repeat(MAX_LINE_BYTES + 1 + rng.below(3));
                    assert!(parse(&long).is_err());
                    stream.extend_from_slice(long.as_bytes());
                    expected.push(Err(LINE_TOO_LONG));
                }
                1 => {
                    stream.extend_from_slice(line.as_bytes());
                    stream.push(0xE9);
                    expected.push(Err(LINE_NOT_UTF8));
                }
                2 => expected.push(Ok(String::new())),
                _ => {
                    stream.extend_from_slice(line.as_bytes());
                    expected.push(Ok(line));
                }
            }
            stream.extend_from_slice(ending);
        }
        let mut reader = Cursor::new(stream);
        let mut text = String::new();
        for verdict in expected {
            match (read_line_bounded(&mut reader, &mut text).unwrap(), verdict) {
                (LineRead::Line, Ok(line)) => assert_eq!(text, line),
                (LineRead::Rejected(reason), Err(expected)) => assert_eq!(reason, expected),
                (read, verdict) => panic!("read {read:?} where {verdict:?} was due"),
            }
        }
        assert_eq!(
            read_line_bounded(&mut reader, &mut text).unwrap(),
            LineRead::End
        );
    }
}
