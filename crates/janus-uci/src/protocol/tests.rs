//! Unit tests for the bounded line reader and the UCI command parser.

use super::*;
use std::io::{Cursor, Read};

/// Byte source that fails every other read, including before EOF.
struct AlternatingReadErrors {
    /// Used for supplying the bytes delivered unchanged between injected errors.
    input: Cursor<Vec<u8>>,
    /// Used for choosing whether the next call reports the injected error instead of bytes.
    fail_next: bool,
    /// Used for injecting the error whose retry or propagation the bounded reader must decide.
    error_kind: io::ErrorKind,
}

impl Read for AlternatingReadErrors {
    /// Used for alternating one injected error with an ordinary read, without
    /// consuming bytes when returning the error.
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        if self.fail_next {
            self.fail_next = false;
            return Err(io::Error::from(self.error_kind));
        }
        self.fail_next = true;
        self.input.read(output)
    }
}

/// Used for verifying that interruptions in the input thread must leave the
/// complete UCI handshake and following readiness command available to the
/// coordinator.
#[test]
fn bounded_reader_interrupted_session_remains_responsive() {
    let reader = io::BufReader::with_capacity(
        2,
        AlternatingReadErrors {
            input: Cursor::new(b"uci\r\nisready\r\nquit\n".to_vec()),
            fail_next: true,
            error_kind: io::ErrorKind::Interrupted,
        },
    );
    let mut output = Vec::new();
    crate::cli::run(reader, &mut output).unwrap();
    let output = String::from_utf8(output).unwrap();
    assert_eq!(output.lines().filter(|line| *line == "uciok").count(), 1);
    assert_eq!(output.lines().filter(|line| *line == "readyok").count(), 1);
    assert!(!output.contains("invalid command"), "{output}");
}

/// Used for verifying that an interrupted refill must retain partial UTF-8/CRLF
/// content and the over-length flag, then resume at the next command after a
/// rejected line.
#[test]
fn bounded_reader_retries_interrupted_fragments() {
    for (content, expected_result, expected_line) in [
        (b"uci".to_vec(), LineRead::Line, "uci".to_owned()),
        (
            "setoption name Eval File value J\u{fc}rgen.nnue"
                .as_bytes()
                .to_vec(),
            LineRead::Line,
            "setoption name Eval File value J\u{fc}rgen.nnue".to_owned(),
        ),
        (
            vec![b'x'; MAX_LINE_BYTES],
            LineRead::Line,
            "x".repeat(MAX_LINE_BYTES),
        ),
        (
            vec![b'x'; 2 * MAX_LINE_BYTES + 10],
            LineRead::Rejected(LINE_TOO_LONG),
            // The budget cut the line's only token, so none of it is kept.
            String::new(),
        ),
        (
            b"go depth 1\xff".to_vec(),
            LineRead::Rejected(LINE_NOT_UTF8),
            "go depth 1\u{fffd}".to_owned(),
        ),
    ] {
        for capacity in [1, 7, 4096] {
            let mut input = content.clone();
            input.extend_from_slice(b"\r\nisready");
            let mut reader = io::BufReader::with_capacity(
                capacity,
                AlternatingReadErrors {
                    input: Cursor::new(input),
                    fail_next: true,
                    error_kind: io::ErrorKind::Interrupted,
                },
            );
            let mut line = String::from("stale");
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                expected_result
            );
            assert_eq!(line, expected_line);
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                LineRead::Line
            );
            assert_eq!(line, "isready");
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                LineRead::End
            );
            assert!(line.is_empty());
        }
    }
}

/// Used for verifying that non-interruption errors remain fatal even after part
/// of a command was read.
#[test]
fn bounded_reader_propagates_other_refill_errors() {
    for error_kind in [
        io::ErrorKind::Other,
        io::ErrorKind::UnexpectedEof,
        io::ErrorKind::WouldBlock,
    ] {
        let mut reader = io::BufReader::with_capacity(
            2,
            AlternatingReadErrors {
                input: Cursor::new(b"uci\n".to_vec()),
                fail_next: false,
                error_kind,
            },
        );
        let mut line = String::new();
        assert_eq!(
            read_line_bounded(&mut reader, &mut line)
                .unwrap_err()
                .kind(),
            error_kind
        );
    }
}

/// Used for verifying that `position startpos` with a move history and
/// `position fen` without moves both parse into the expected
/// [`PositionSpec`].
///
/// Confirms that FEN fields are rejoined verbatim and that the move list
/// defaults to empty when `moves` is absent.
#[test]
fn parses_position_and_history() {
    assert_eq!(
        parse("position startpos moves e2e4 e7e5").unwrap(),
        Some(Command::Position(PositionSpec {
            source: PositionSource::StartPos,
            moves: vec!["e2e4".to_owned(), "e7e5".to_owned()],
        }))
    );
    assert_eq!(
        parse("position fen 8/8/8/8/8/8/4K3/7k w - - 12 90").unwrap(),
        Some(Command::Position(PositionSpec {
            source: PositionSource::Fen("8/8/8/8/8/8/4K3/7k w - - 12 90".to_owned()),
            moves: Vec::new(),
        }))
    );
}

/// Used for verifying that a `go` command combining clock times,
/// increments, moves-to-go, depth, and node limits populates every
/// corresponding [`GoOptions`] field.
#[test]
fn parses_complete_go_command() {
    let Some(Command::Go(options)) =
        parse("go wtime 10000 btime 9000 winc 50 binc 25 movestogo 20 depth 12 nodes 50000")
            .unwrap()
    else {
        panic!("expected go command");
    };
    assert_eq!(options.white_time_ms, Some(10_000));
    assert_eq!(options.black_time_ms, Some(9_000));
    assert_eq!(options.white_increment_ms, Some(50));
    assert_eq!(options.black_increment_ms, Some(25));
    assert_eq!(options.moves_to_go, Some(20));
    assert_eq!(options.depth, Some(12));
    assert_eq!(options.nodes, Some(50_000));
}

/// Used for verifying that `go perft` parses its depth argument, defaults
/// to [`PerftFormat::Detail`], and accepts the explicit `divide` and
/// `stockfish` format selectors.
#[test]
fn parses_bounded_perft_extension() {
    assert_eq!(
        parse("go perft 4").unwrap(),
        Some(Command::Perft(PerftOptions {
            depth: 4,
            format: PerftFormat::Detail,
        }))
    );
    assert_eq!(
        parse("go perft 3 divide").unwrap(),
        Some(Command::Perft(PerftOptions {
            depth: 3,
            format: PerftFormat::Divide,
        }))
    );
    assert_eq!(
        parse("go perft 0 stockfish").unwrap(),
        Some(Command::Perft(PerftOptions {
            depth: 0,
            format: PerftFormat::Stockfish,
        }))
    );
}

/// Used for verifying that `setoption` joins a multiword option name
/// back together with single spaces and captures the value that follows
/// the `value` keyword.
#[test]
fn parses_multiword_option() {
    assert_eq!(
        parse("setoption name Eval File value models/crtk-halfkp.nnue").unwrap(),
        Some(Command::SetOption {
            name: "Eval File".to_owned(),
            value: "models/crtk-halfkp.nnue".to_owned(),
        })
    );
}

/// Used for verifying that a `setoption` value is the line's own text after
/// `value`: a run of spaces or a tab inside a path survives, while the
/// whitespace around the value and a trailing CR do not (`JAN-UCI-19`).
#[test]
fn a_setoption_value_keeps_its_inner_whitespace() {
    for (line, value) in [
        (
            "setoption name Eval File value /tmp/a  b/net.nnue",
            "/tmp/a  b/net.nnue",
        ),
        (
            "setoption name SyzygyPath value \tC:\\tb\tone  \r",
            "C:\\tb\tone",
        ),
        ("setoption  name   Eval   File   value   x", "x"),
        ("setoption name Clear Hash value", ""),
        (
            "joho setoption name Eval File value my value dir/n.nnue",
            "my value dir/n.nnue",
        ),
    ] {
        let Ok(Some(Command::SetOption {
            name,
            value: parsed,
        })) = parse(line)
        else {
            panic!("{line:?} did not parse");
        };
        assert!(!name.contains("  "), "{name:?}");
        assert_eq!(parsed, value, "{line:?}");
    }
}

/// Used for verifying that a refused line names the option of the
/// `setoption` it starts with, read as `parse` reads a whole line, unknown
/// leading tokens skipped, and names none when its first command is another
/// one or its `name` clause is missing or empty.
#[test]
fn a_refused_setoption_line_names_its_option() {
    for (line, name) in [
        (
            "setoption name Eval File value C:\\J\u{fffd}rgen.nnue",
            Some("Eval File"),
        ),
        ("noise\tsetoption name  EvalFile value", Some("EvalFile")),
        ("setoption name Eval File", Some("Eval File")),
        ("setoption name Search value", Some("Search")),
        ("setoption name value x", None),
        ("setoption Eval File value x", None),
        ("go setoption name Eval File value x", None),
        ("isready setoption name Eval value x", None),
        ("", None),
    ] {
        assert_eq!(
            command_start(line).and_then(refused_option_name).as_deref(),
            name,
            "{line:?}"
        );
    }
}

/// Used for verifying that token offsets match `split_ascii_whitespace` and
/// point at each token's first byte, multibyte text included.
#[test]
fn token_spans_match_ascii_whitespace_splitting() {
    for line in [
        "",
        "  ",
        "a",
        " go  depth\t3 ",
        "é ♔\x0cx\r\ny",
        "a\u{2003}b c",
    ] {
        let spans: Vec<_> = token_spans(line).collect();
        let tokens: Vec<&str> = spans.iter().map(|&(_, token)| token).collect();
        assert_eq!(
            tokens,
            line.split_ascii_whitespace().collect::<Vec<_>>(),
            "{line:?}"
        );
        for (offset, token) in spans {
            assert!(line[offset..].starts_with(token), "{line:?}");
        }
    }
}

/// Used for pinning that the over-long-line diagnostic quotes the limit it
/// enforces, so the message cannot drift from [`MAX_LINE_BYTES`].
#[test]
fn line_limit_diagnostic_quotes_the_enforced_limit() {
    assert_eq!(
        LINE_TOO_LONG,
        format!("UCI input line exceeds {MAX_LINE_BYTES} bytes")
    );
}

#[test]
fn developer_commands_are_not_found_behind_unknown_tokens() {
    for command in ["d", "eval", "bench", "quit"] {
        assert_eq!(
            parse(&format!("show {command}")),
            Ok(Some(Command::Unknown("show".to_owned()))),
        );
    }
}

/// Used for verifying the UCI rule that unknown tokens before the first
/// command name are ignored, that a line without any command name stays
/// unknown under its first token, and that `register` is a silent no-op
/// (`JAN-UCI-10`).
#[test]
fn leading_unknown_tokens_are_skipped_and_register_is_ignored() {
    assert_eq!(parse("joho debug on"), Ok(Some(Command::Debug(true))));
    assert_eq!(parse("a b c isready"), Ok(Some(Command::IsReady)));
    let Ok(Some(Command::Go(options))) = parse("xyzzy go depth 3") else {
        panic!("a go after an unknown token did not parse");
    };
    assert_eq!(options, parse_go(["depth", "3"].into_iter()).unwrap());
    assert_eq!(parse("joho"), Ok(Some(Command::Unknown("joho".to_owned()))));
    assert_eq!(
        parse("garbage line"),
        Ok(Some(Command::Unknown("garbage".to_owned())))
    );
    for register in [
        "register",
        "register later",
        "register name Lennart code 42",
        "x register later",
    ] {
        assert_eq!(parse(register), Ok(None), "{register}");
    }
    // A malformed command after skipped tokens is still refused.
    assert!(parse("joho debug sideways").is_err());
}

/// Used for verifying that `go` keywords parse in any order and that a token
/// which is no keyword is skipped, recorded, and does not hide the keywords
/// around it (`JAN-UCI-018`).
#[test]
fn go_takes_keywords_in_any_order_and_skips_unknown_tokens() {
    let Ok(Some(Command::Go(canonical))) =
        parse("go wtime 800 btime 900 winc 7 binc 5 movestogo 3 depth 4")
    else {
        panic!("the canonical go did not parse");
    };
    let Ok(Some(Command::Go(shuffled))) =
        parse("go binc 5 movestogo 3 btime 900 depth 4 wtime 800 winc 7")
    else {
        panic!("the shuffled go did not parse");
    };
    assert_eq!(shuffled, canonical);
    assert!(canonical.ignored.is_empty());

    let Ok(Some(Command::Go(options))) = parse("go wtime 1000 btime 1000 winc 0 binc 0 foo 1")
    else {
        panic!("an unknown go token refused the line");
    };
    assert_eq!(options.white_time_ms, Some(1_000));
    assert_eq!(options.black_increment_ms, Some(0));
    assert_eq!(options.ignored, ["foo", "1"]);

    let Ok(Some(Command::Go(options))) = parse("go bogus depth 3 extra nodes 50") else {
        panic!("leading and inner unknown tokens refused the line");
    };
    assert_eq!(options.depth, Some(3));
    assert_eq!(options.nodes, Some(50));
    assert_eq!(options.ignored, ["bogus", "extra"]);

    // A keyword with a bad value is still refused, unknown token or not.
    assert!(parse("go foo depth nope").is_err());
}

/// Used for verifying that a clock or increment keeps any value up to
/// `u64::MAX` and reads any negative integer as a spent clock, however large
/// its magnitude. Positive overflow saturates; a sign without digits is still
/// refused by name.
#[test]
fn clock_values_span_u64_and_any_overrun_reads_as_zero() {
    let line = "go wtime 18446744073709551615 btime -99999999999999999999 \
                winc 9223372036854775808 binc -9223372036854775809";
    let Ok(Some(Command::Go(options))) = parse(line) else {
        panic!("integer clock values were refused: {line}");
    };
    assert_eq!(options.white_time_ms, Some(u64::MAX));
    assert_eq!(options.black_time_ms, Some(0));
    assert_eq!(options.white_increment_ms, Some(9_223_372_036_854_775_808));
    assert_eq!(options.black_increment_ms, Some(0));
    let Some(Command::Go(overflow)) = parse("go wtime 18446744073709551616").unwrap() else {
        panic!("positive clock overflow was refused");
    };
    assert_eq!(overflow.white_time_ms, Some(u64::MAX));
    for (refused, diagnostic) in [
        ("go btime -", "invalid go btime value"),
        ("go winc --1", "invalid go winc value"),
        ("go binc -+1", "invalid go binc value"),
        ("go wtime -1x", "invalid go wtime value"),
    ] {
        assert_eq!(
            parse(refused).unwrap_err().to_string(),
            diagnostic,
            "{refused}"
        );
    }
}

/// Used for verifying that oversized lines and malformed `position`,
/// `go`, and `go perft` arguments are rejected with a parse error.
///
/// Covers the length bound, an unknown position source, non-numeric
/// values, an empty `searchmoves` clause, a missing or negative perft
/// depth, an unknown perft format, and trailing perft tokens.
#[test]
fn rejects_oversized_and_malformed_input() {
    assert!(parse(&"x".repeat(MAX_LINE_BYTES + 1)).is_err());
    assert!(parse("position nope").is_err());
    assert!(parse("go depth nope").is_err());
    assert!(parse("go searchmoves").is_err());
    assert!(parse("go perft").is_err());
    assert!(parse("go perft -1").is_err());
    assert!(parse("go perft 3 nope").is_err());
    assert!(parse("go perft 3 detail extra").is_err());
    assert!(parse("debug on trailing").is_err());
    assert!(parse("debug off trailing").is_err());
}

/// Used for verifying that each root-list clause needs its own moves, even
/// after an earlier valid list.
#[test]
fn empty_repeated_searchmoves_clauses_are_rejected() {
    for line in [
        "go searchmoves e2e4 searchmoves",
        "go searchmoves e2e4 searchmoves depth 1",
        "go searchmoves e2e4 searchmoves searchmoves d2d4 depth 1",
    ] {
        let error = parse(line).unwrap_err();
        assert_eq!(
            error.to_string(),
            "go searchmoves expects at least one move",
            "{line}"
        );
    }
}

/// Used for verifying that multiple nonempty clauses still accumulate moves and
/// retain other limits.
#[test]
fn nonempty_repeated_searchmoves_clauses_preserve_all_moves() {
    let Some(Command::Go(options)) =
        parse("go searchmoves e2e4 d2d4 depth 3 searchmoves g1f3 nodes 50").unwrap()
    else {
        panic!("nonempty root lists were refused");
    };
    assert_eq!(options.search_moves, ["e2e4", "d2d4", "g1f3"]);
    assert_eq!(options.depth, Some(3));
    assert_eq!(options.nodes, Some(50));
}

#[test]
fn parser_counts_whitespace_before_normalization() {
    for padding in [" ", "\t", "\r", "\u{2003}"] {
        let oversized = padding.repeat(MAX_LINE_BYTES / padding.len() + 1);
        assert!(parse(&oversized).is_err());
        assert!(parse(&format!("{oversized}uci")).is_err());
        assert!(parse(&format!("uci{oversized}")).is_err());
    }
    let exact = format!("uci{}", " ".repeat(MAX_LINE_BYTES - 3));
    assert_eq!(parse(&exact).unwrap(), Some(Command::Uci));
    assert_eq!(parse(&" ".repeat(MAX_LINE_BYTES)).unwrap(), None);
}

#[test]
fn bounded_reader_preserves_content_carriage_returns() {
    for (input, expected) in [
        ("uci\r\r\n", "uci\r"),
        ("uci\r", "uci\r"),
        ("\r\r\n", "\r"),
        ("\r\n", ""),
        ("\n", ""),
    ] {
        for capacity in [1, 2, 7] {
            let mut reader = io::BufReader::with_capacity(capacity, input.as_bytes());
            let mut line = String::new();
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                LineRead::Line
            );
            assert_eq!(line, expected);
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                LineRead::End
            );
            assert!(line.is_empty());
        }
    }
}

#[test]
fn bounded_reader_checks_fragmented_content_byte_limits() {
    for capacity in [1, 7, MAX_LINE_BYTES + 3] {
        for terminator in ["", "\n", "\r\n"] {
            for suffix in ["x", "\r", "\r\r", "\u{00e9}"] {
                for extra in [0, 1] {
                    let content = format!(
                        "{}{}",
                        "x".repeat(MAX_LINE_BYTES + extra - suffix.len()),
                        suffix
                    );
                    // A CR immediately before LF belongs to the terminator.
                    let expected = if terminator == "\n" && suffix.ends_with('\r') {
                        &content[..content.len() - 1]
                    } else {
                        &content
                    };
                    let input = format!("{content}{terminator}");
                    let mut reader = io::BufReader::with_capacity(capacity, input.as_bytes());
                    let mut line = String::new();
                    let result = read_line_bounded(&mut reader, &mut line);
                    if expected.len() <= MAX_LINE_BYTES {
                        assert_eq!(result.unwrap(), LineRead::Line);
                        assert_eq!(line, expected);
                    } else {
                        assert_eq!(result.unwrap(), LineRead::Rejected(LINE_TOO_LONG));
                    }
                    // Either way the line is consumed whole.
                    assert_eq!(
                        read_line_bounded(&mut reader, &mut line).unwrap(),
                        LineRead::End
                    );
                }
            }
        }
    }
}

#[test]
fn bounded_reader_rejects_invalid_utf8_across_fragments() {
    for input in [b"uci\xff\n".as_slice(), b"uci\xc3\n", b"uci\xc3"] {
        for capacity in [1, 2, 64] {
            let mut reader = io::BufReader::with_capacity(capacity, input);
            let mut line = String::new();
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                LineRead::Rejected(LINE_NOT_UTF8)
            );
            assert_eq!(line, "uci\u{fffd}");
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                LineRead::End
            );
        }
    }
    let mut reader = io::BufReader::with_capacity(1, "unknown-\u{00e9}\r\nisready\n".as_bytes());
    let mut line = String::new();
    assert_eq!(
        read_line_bounded(&mut reader, &mut line).unwrap(),
        LineRead::Line
    );
    assert_eq!(line, "unknown-\u{00e9}");
    assert_eq!(
        read_line_bounded(&mut reader, &mut line).unwrap(),
        LineRead::Line
    );
    assert_eq!(parse(&line).unwrap(), Some(Command::IsReady));
}

/// Used for verifying that [`read_line_bounded`] strips CRLF, returns the
/// final unterminated line, signals end of input, and rejects oversized
/// lines.
#[test]
fn bounded_reader_handles_crlf_eof_and_limits() {
    let mut input = Cursor::new(b"uci\r\nisready".to_vec());
    let mut line = String::new();
    assert_eq!(
        read_line_bounded(&mut input, &mut line).unwrap(),
        LineRead::Line
    );
    assert_eq!(line, "uci");
    assert_eq!(
        read_line_bounded(&mut input, &mut line).unwrap(),
        LineRead::Line
    );
    assert_eq!(line, "isready");
    assert_eq!(
        read_line_bounded(&mut input, &mut line).unwrap(),
        LineRead::End
    );

    let mut oversized = Cursor::new(vec![b'x'; MAX_LINE_BYTES + 2]);
    assert_eq!(
        read_line_bounded(&mut oversized, &mut line).unwrap(),
        LineRead::Rejected(LINE_TOO_LONG)
    );
}

/// Used for proving an over-long line is drained without being stored and
/// costs only itself: the next line is read normally (`JAN-UCI-05`,
/// `JAN-REVIEW-UCI-BOUNDS`).
#[test]
fn bounded_reader_drains_an_over_long_line_and_reads_the_next() {
    for capacity in [1, 4096, 1 << 20] {
        let junk = io::repeat(b'x').take(10 * MAX_LINE_BYTES as u64);
        let input = (&b"noise go "[..]).chain(junk).chain(&b"\nisready\n"[..]);
        let mut reader = io::BufReader::with_capacity(capacity, input);
        let mut line = String::from("stale");
        assert_eq!(
            read_line_bounded(&mut reader, &mut line).unwrap(),
            LineRead::Rejected(LINE_TOO_LONG)
        );
        // Only the budget was kept, enough to name the command; the run of
        // `x` the budget cut is left out.
        assert!(line.len() <= MAX_LINE_BYTES + 2, "{}", line.len());
        assert_eq!(line, "noise go ");
        assert_eq!(
            read_line_bounded(&mut reader, &mut line).unwrap(),
            LineRead::Line
        );
        assert_eq!(line, "isready");
        assert_eq!(
            read_line_bounded(&mut reader, &mut line).unwrap(),
            LineRead::End
        );
    }
}

/// Used for verifying that a token the line budget cuts short is left out of
/// an over-long line's prefix, so `gopher` kept as `go` cannot name a
/// command, while a token the budget ends exactly is kept whole.
#[test]
fn bounded_reader_leaves_out_a_token_the_budget_cut() {
    for (tail, kept) in [("gopher depth 1", ""), ("go depth 1", "go")] {
        let input = format!("{}{tail}\n", " ".repeat(MAX_LINE_BYTES));
        for capacity in [1, 4096, MAX_LINE_BYTES + 16] {
            let mut reader = io::BufReader::with_capacity(capacity, input.as_bytes());
            let mut line = String::new();
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                LineRead::Rejected(LINE_TOO_LONG)
            );
            assert_eq!(line.trim(), kept, "{tail}");
            assert_eq!(
                read_line_bounded(&mut reader, &mut line).unwrap(),
                LineRead::End
            );
        }
    }
}

/// Used for proving a line in a Windows ANSI code page, such as a CP1252
/// path, is refused alone and its command still named (`JAN-UCI-05`).
#[test]
fn bounded_reader_refuses_a_cp1252_line_and_reads_the_next() {
    let input = b"setoption name SyzygyPath value C:\\J\xfcrgen\r\nisready\n";
    let mut reader = io::BufReader::with_capacity(3, &input[..]);
    let mut line = String::new();
    assert_eq!(
        read_line_bounded(&mut reader, &mut line).unwrap(),
        LineRead::Rejected(LINE_NOT_UTF8)
    );
    assert_eq!(line.split_whitespace().next(), Some("setoption"));
    assert_eq!(
        read_line_bounded(&mut reader, &mut line).unwrap(),
        LineRead::Line
    );
    assert_eq!(line, "isready");
}

/// Used for proving the output is cleared before anything is read, so a
/// caller never sees the previous line at end of input.
#[test]
fn bounded_reader_clears_the_output_first() {
    let mut line = String::from("stale");
    assert_eq!(
        read_line_bounded(&mut Cursor::new(Vec::new()), &mut line).unwrap(),
        LineRead::End
    );
    assert!(line.is_empty());
}

/// Used for verifying that the content-byte ceiling is independent of
/// whether a command uses LF or CRLF termination.
///
/// Exactly [`MAX_LINE_BYTES`] content bytes must be accepted and one more
/// content byte must be rejected under both supported terminators.
#[test]
fn bounded_reader_applies_the_same_content_limit_to_lf_and_crlf() {
    for terminator in [b"\n".as_slice(), b"\r\n".as_slice()] {
        let mut exact = vec![b'x'; MAX_LINE_BYTES];
        exact.extend_from_slice(terminator);
        let mut input = Cursor::new(exact);
        let mut line = String::new();
        assert_eq!(
            read_line_bounded(&mut input, &mut line).unwrap(),
            LineRead::Line
        );
        assert_eq!(line.len(), MAX_LINE_BYTES);
        assert!(line.bytes().all(|byte| byte == b'x'));
        assert_eq!(
            read_line_bounded(&mut input, &mut line).unwrap(),
            LineRead::End
        );

        let mut oversized = vec![b'x'; MAX_LINE_BYTES + 1];
        oversized.extend_from_slice(terminator);
        let mut input = Cursor::new(oversized);
        assert_eq!(
            read_line_bounded(&mut input, &mut line).unwrap(),
            LineRead::Rejected(LINE_TOO_LONG)
        );
    }
}
