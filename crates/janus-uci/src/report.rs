//! Protocol rendering for identity, board display, and search results.
//!
//! The `info` and `bestmove` lines of both search modes, with the score, WDL
//! and principal-variation text they carry. Every function here writes to the
//! coordinator's sink and performs no other I/O.

#[cfg(target_arch = "x86_64")]
use super::cpu_tier::{fastest_cpu_tier, CpuTier, TIER_NAMES};
use super::options::write_option_lines;
use super::win_rate::{game_ply, ScoreScale};
use janus_core::{Move, Position};
use janus_engine::{mate_moves, SearchInfo, TB_WIN_SCORE, TB_WIN_THRESHOLD, UPSTREAM_NNUE_BACKEND};
#[cfg(feature = "mcts")]
use janus_engine::{GameOutcome, MctsResult};
use std::fmt;
use std::io::{self, Write};
use std::time::Duration;

/// Used for prefixing the `info string` that names the NNUE backend.
///
/// The prefix is stable so `scripts/check.sh` and any harness can read the
/// backend out of a plain UCI handshake without parsing the rest of the
/// identity block. It is emitted after the two `id` lines, which keeps
/// `id name Janus` the first response to `uci`.
pub(super) const BACKEND_INFO_STRING_PREFIX: &str = "info string NNUE backend: ";

/// Writes the startup advisory when a faster release build can run.
/// An unrecognized backend provides no basis for a recommendation.
#[cfg(target_arch = "x86_64")]
fn write_faster_nnue_build_tier(
    output: &mut impl Write,
    built_backend: &str,
    host: CpuTier,
) -> io::Result<()> {
    let built = TIER_NAMES
        .iter()
        .find(|(_, _, backend)| *backend == Some(built_backend));
    if built.is_some_and(|(tier, _, _)| host > *tier) {
        writeln!(
            output,
            "info string Faster NNUE build tier available: {host}"
        )?;
    }
    Ok(())
}

/// Checks every host/build pairing independently of the test machine.
#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn faster_tier_advisory_never_repeats_the_running_backend_name() {
    let hosts = [
        (CpuTier::BelowScalar, "none", ""),
        (CpuTier::Scalar, "scalar", "scalar"),
        (CpuTier::Avx2, "avx2", "avx2"),
        (CpuTier::Avx512, "avx512-novnni", "avx512"),
        (CpuTier::Avx512Vnni, "avx512", "avx512-vnni"),
    ];
    for (built_index, (_, _, built_backend)) in hosts.into_iter().enumerate().skip(1).rev() {
        for (host_index, (host, tier, backend)) in hosts.into_iter().enumerate() {
            let mut advisory = Vec::new();
            assert!(write_faster_nnue_build_tier(&mut advisory, built_backend, host).is_ok());
            if host_index > built_index {
                assert_ne!(backend, built_backend);
                assert_eq!(
                    String::from_utf8_lossy(&advisory),
                    format!(
                        "info string Faster NNUE build tier available: {tier} (NNUE backend: {backend})\n"
                    ),
                    "built backend {built_backend}, host tier {tier}",
                );
            } else {
                assert!(
                    advisory.is_empty(),
                    "built backend {built_backend}, host tier {tier}"
                );
            }
        }
    }
    let mut advisory = Vec::new();
    assert!(write_faster_nnue_build_tier(&mut advisory, "unknown", CpuTier::Avx512Vnni).is_ok());
    assert!(advisory.is_empty());
}

/// Used for writing engine identity, supported options, and the terminating
/// `uciok`.
///
/// # Arguments
///
/// * `output` - sink receiving the identity block
/// * `first_handshake` - whether this session may emit its startup advisory
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_uci_identity<W: Write>(
    output: &mut W,
    first_handshake: bool,
) -> io::Result<()> {
    writeln!(output, "id name Janus")?;
    writeln!(output, "id author Lennart A. Conrad")?;
    writeln!(
        output,
        "{BACKEND_INFO_STRING_PREFIX}{UPSTREAM_NNUE_BACKEND}"
    )?;
    // Architectures without tiered builds have no startup advisory.
    #[cfg(target_arch = "x86_64")]
    if first_handshake {
        write_faster_nnue_build_tier(output, UPSTREAM_NNUE_BACKEND, fastest_cpu_tier())?;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = first_handshake;
    write_option_lines(output)?;
    writeln!(output, "uciok")
}

/// Used for printing one position as a board diagram, its state, and its FEN.
///
/// Every field comes from `Position::to_fen`, which is the representation the
/// search itself round-trips through. Formatting that string rather than
/// walking the board again is what keeps this crate from holding a second FEN
/// implementation that could disagree with `janus-core` about castling rights
/// or an en-passant target -- the two things a display is most used to check.
///
/// Lines are `info string` because that is the protocol's diagnostic channel
/// and the one `eval` already uses, so a GUI that sees this command by
/// accident is unaffected.
///
/// # Arguments
///
/// * `position` - the installed position
/// * `output` - protocol sink
///
/// # Errors
///
/// Returns any error the sink reports.
pub(super) fn write_display(position: &Position, output: &mut impl Write) -> io::Result<()> {
    let fen = position.to_fen();
    let mut fields = fen.split_whitespace();
    let placement = fields.next().unwrap_or_default();
    for (rank, row) in placement.split('/').enumerate() {
        let mut squares = String::with_capacity(16);
        for character in row.chars() {
            if let Some(empty) = character.to_digit(10) {
                for _ in 0..empty {
                    squares.push_str(" .");
                }
            } else {
                squares.push(' ');
                squares.push(character);
            }
        }
        // `to_fen` writes rank 8 first, so the label counts down from 8.
        let label = 8_usize.saturating_sub(rank);
        writeln!(output, "info string d {label}{squares}")?;
    }
    writeln!(output, "info string d files a b c d e f g h")?;
    let side = match fields.next() {
        Some("b") => "black",
        _ => "white",
    };
    writeln!(output, "info string d side {side}")?;
    for (name, value) in [
        ("castling", fields.next()),
        ("en-passant", fields.next()),
        ("halfmove", fields.next()),
        ("fullmove", fields.next()),
    ] {
        writeln!(output, "info string d {name} {}", value.unwrap_or("-"))?;
    }
    writeln!(output, "info string d fen {fen}")
}

/// Used for formatting one alpha-beta UCI `info` line with score, work, and
/// PV fields.
///
/// Mate scores are written as `mate <moves>`; other scores as `cp`, converted
/// by `scale` and bounded by [`reported_centipawns`], with an optional WDL
/// triplet derived from the unbounded score and the root's game ply. A terminal
/// stalemate reports a certain draw instead of a fitted estimate.
///
/// # Arguments
///
/// * `output` - sink receiving the line
/// * `info` - completed-depth snapshot to format
/// * `multipv` - one-based rank of the line
/// * `root` - root position used to format the PV
/// * `uci_chess960` - whether castling uses Chess960 rook-source notation
/// * `show_wdl` - whether the WDL triplet is included
/// * `scale` - conversion of the job's evaluator ([`ScoreScale::for_evaluator`])
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_search_info<W: Write>(
    output: &mut W,
    info: &SearchInfo,
    multipv: usize,
    root: &Position,
    uci_chess960: bool,
    show_wdl: bool,
    scale: ScoreScale,
) -> io::Result<()> {
    write!(
        output,
        "info depth {} seldepth {} multipv {} score ",
        info.depth,
        info.selective_depth.max(u16::from(info.depth)),
        multipv
    )?;
    if let Some(moves) = mate_moves(info.score) {
        write!(output, "mate {moves}")?;
    } else {
        write!(output, "cp {}", reported_centipawns(info.score, scale))?;
    }
    if show_wdl {
        let [win, draw, loss] = if info.score == 0
            && info.principal_variation.is_empty()
            && !root.in_check(root.side_to_move())
            && !root.has_legal_move()
        {
            [0, 1000, 0]
        } else if mate_moves(info.score).is_some() {
            score_wdl(info.score)
        } else {
            scale.wdl(info.score, game_ply(root))
        };
        write!(output, " wdl {win} {draw} {loss}")?;
    }
    write_search_work(output, info)?;
    if !info.principal_variation.is_empty() {
        write!(output, " pv")?;
        write_pv(output, root, &info.principal_variation, uci_chess960)?;
    }
    writeln!(output)
}

/// Used for formatting one alpha-beta progress `info` line for an iteration
/// that is still running (`JAN-UCI-011`).
///
/// The line carries `depth`, `currmove`, `currmovenumber` and the work
/// counters, and deliberately no `score`, `pv`, `multipv` or `seldepth`
/// token: a GUI must not read it as a new evaluation. The root move is
/// written with the same formatter the `pv` of
/// [`write_search_info`] uses, so Chess960 castling notation matches.
/// Work counters use the same [`write_search_work`] suffix as completed depths.
///
/// # Arguments
///
/// * `output` - sink receiving the line
/// * `info` - progress snapshot; nothing is written when its `current_move`
///   is `None`
/// * `root` - root position used to format the move
/// * `uci_chess960` - whether castling uses Chess960 rook-source notation
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_progress_info<W: Write>(
    output: &mut W,
    info: &SearchInfo,
    root: &Position,
    uci_chess960: bool,
) -> io::Result<()> {
    let Some(current) = info.current_move else {
        return Ok(());
    };
    write!(
        output,
        "info depth {} currmove {} currmovenumber {}",
        info.depth,
        root.uci_move_display(current.mv, uci_chess960),
        current.number
    )?;
    write_search_work(output, info)?;
    writeln!(output)
}

/// Used for appending alpha-beta work counters without ending the caller's
/// `info` line.
///
/// Both elapsed milliseconds and the node-rate numerator saturate at `u64::MAX`;
/// sub-millisecond snapshots use a one-millisecond divisor. Hash occupancy and
/// tablebase hits come from the same snapshot as the node count.
///
/// # Errors
///
/// Propagates sink errors; an already-written record prefix remains in the sink.
fn write_search_work<W: Write>(output: &mut W, info: &SearchInfo) -> io::Result<()> {
    let elapsed_ms = duration_millis(info.elapsed);
    let nps = info.nodes.saturating_mul(1_000) / elapsed_ms.max(1);
    write!(
        output,
        " nodes {} nps {} hashfull {} tbhits {} time {}",
        info.nodes, nps, info.hashfull_per_mille, info.tb_hits, elapsed_ms
    )
}

/// Used for writing either search mode's final move and optional legal ponder
/// reply.
///
/// A supplied best move must be legal at `root`; when absent, use its first legal
/// move. Only a root without legal moves produces `bestmove 0000`. Deliberate
/// search refusals write their own null move without calling this formatter.
///
/// Report a ponder reply only when the variation starts with the selected move
/// and its second ply is legal after that move. Both moves use the castling
/// notation of the position in which they are played (`FIX-20260914-649`).
///
/// # Arguments
///
/// * `output` - sink receiving the line
/// * `best_move` - final move selected by the search, when available
/// * `principal_variation` - search line supplying a possible ponder reply
/// * `root` - root position used to format the move
/// * `uci_chess960` - whether castling uses Chess960 rook-source notation
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_bestmove<W: Write>(
    output: &mut W,
    best_move: Option<Move>,
    principal_variation: &[Move],
    root: &Position,
    uci_chess960: bool,
) -> io::Result<()> {
    // Avoid a false no-legal-move signal after an interrupted search
    // (`BUG-20260803-270`, `FIX-20260914-647`).
    let Some(best) = best_move.or_else(|| root.legal_moves().first().copied()) else {
        return writeln!(output, "bestmove 0000");
    };
    write!(
        output,
        "bestmove {}",
        root.uci_move_display(best, uci_chess960)
    )?;
    if let Some(ponder) = ponder_move_display(principal_variation, root, best, uci_chess960) {
        write!(output, " ponder {ponder}")?;
    }
    writeln!(output)
}

/// Used for validating and formatting the variation's reply in the position
/// after `best`.
///
/// The child position is cloned and advanced once, then used for both
/// legality and castling notation; the caller's root remains unchanged.
/// The returned notation owns its snapshot and allocates no move string.
///
/// # Arguments
///
/// * `principal_variation` - line returned by either search mode
/// * `root` - the searched position
/// * `best` - the move being reported
/// * `uci_chess960` - whether castling uses Chess960 rook-source notation
///
/// # Returns
///
/// The variation's second move as UCI text when it is legal after `best`, and `None`
/// otherwise -- a variation of one move, or one whose head is not the move
/// being reported, names nothing to ponder.
fn ponder_move_display(
    principal_variation: &[Move],
    root: &Position,
    best: Move,
    uci_chess960: bool,
) -> Option<impl fmt::Display> {
    let mut variation = principal_variation.iter();
    if variation.next() != Some(&best) {
        return None;
    }
    let ponder = *variation.next()?;
    let mut after = root.clone();
    after.make_move(best).ok()?;
    after
        .legal_moves()
        .contains(&ponder)
        .then(|| after.uci_move_display(ponder, uci_chess960))
}

#[cfg(feature = "mcts")]
/// Used for formatting one internally consistent MCTS snapshot as a UCI
/// `info` line.
///
/// Each line reports its own proof when available. Mate distance comes from
/// the proof found, which may extend beyond the PV. Unsolved lines report
/// estimated centipawns. Secondary lines use the ranked visited prefix.
/// Depth is the first PV's length and nodes count completed simulations.
///
/// # Arguments
///
/// * `output` - sink receiving the line
/// * `result` - complete tree snapshot to format
/// * `elapsed` - wall-clock time since the job began
/// * `root` - root position used to format the PV
/// * `uci_chess960` - whether castling uses Chess960 rook-source notation
/// * `show_wdl` - whether the WDL triplet is included
/// * `multi_pv` - maximum ranked lines for a searched or terminal root
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_mcts_info<W: Write>(
    output: &mut W,
    result: &MctsResult,
    elapsed: Duration,
    root: &Position,
    uci_chess960: bool,
    show_wdl: bool,
    multi_pv: usize,
) -> io::Result<()> {
    if result.simulations == 0 && result.outcome.is_none() {
        return Ok(());
    }
    let elapsed_ms = duration_millis(elapsed);
    let nps = result.simulations.saturating_mul(1_000) / elapsed_ms.max(1);
    let best = result.root_moves.first();
    let value = best
        .filter(|entry| entry.visits > 0)
        .map_or(result.value, |entry| entry.value);
    // A terminal root has no move and its proof has distance zero.
    let proof = best.map_or_else(
        || result.outcome.map(|outcome| (outcome, 0)),
        |entry| entry.proof,
    );
    let first = (value, proof, result.principal_variation.as_slice());
    let secondary = result
        .root_moves
        .iter()
        .skip(1)
        .take(multi_pv.saturating_sub(1))
        .take_while(|entry| entry.visits > 0)
        .map(|entry| (entry.value, entry.proof, std::slice::from_ref(&entry.mv)));
    for (index, (value, proof, variation)) in std::iter::once(first).chain(secondary).enumerate() {
        write!(
            output,
            "info depth {} multipv {} score ",
            result.principal_variation.len(),
            index + 1,
        )?;
        let wdl = match proof {
            Some((GameOutcome::Win, plies)) => {
                write!(output, "mate {}", plies.div_ceil(2))?;
                [1000, 0, 0]
            }
            Some((GameOutcome::Loss, plies)) => {
                write!(output, "mate {}", -i32::from(plies.div_ceil(2)))?;
                [0, 0, 1000]
            }
            Some((GameOutcome::Draw, _)) => {
                write!(output, "cp 0")?;
                [0, 1000, 0]
            }
            None => {
                let cp = value_to_centipawns(value);
                write!(output, "cp {cp}")?;
                score_wdl(cp)
            }
        };
        if show_wdl {
            let [win, draw, loss] = wdl;
            write!(output, " wdl {win} {draw} {loss}")?;
        }
        write!(
            output,
            " nodes {} nps {nps} hashfull 0 tbhits 0 time {elapsed_ms}",
            result.simulations,
        )?;
        if !variation.is_empty() {
            write!(output, " pv")?;
            write_pv(output, root, variation, uci_chess960)?;
        }
        writeln!(output)?;
    }
    Ok(())
}

/// Used for replaying and formatting a legal PV so castling notation uses
/// each ply's state.
///
/// Formatting stops before the first move that is not legal in the replayed
/// position, leaving the already-written prefix intact: `make_move` applies
/// pseudo-legal moves without testing legality, so a line that left its own
/// king in check would otherwise reach the GUI (`JAN-UCI-15`).
/// One local legal-move buffer is cleared and refilled for each ply; its
/// allocation is reused within the report and released when formatting ends.
///
/// # Arguments
///
/// * `output` - sink receiving the space-prefixed move list
/// * `root` - position the variation starts from
/// * `moves` - principal variation to format
/// * `uci_chess960` - whether castling uses Chess960 rook-source notation
///
/// # Errors
///
/// Returns an [`io::Error`] when writing to `output` fails.
pub(super) fn write_pv<W: Write>(
    output: &mut W,
    root: &Position,
    moves: &[Move],
    uci_chess960: bool,
) -> io::Result<()> {
    let mut position = root.clone();
    let mut legal_moves = Vec::new();
    for mv in moves {
        position.legal_moves_into(&mut legal_moves);
        if !legal_moves.contains(mv) {
            break;
        }
        write!(output, " {}", position.uci_move_display(*mv, uci_chess960))?;
        if position.make_move(*mv).is_err() {
            break;
        }
    }
    Ok(())
}

/// Used for mapping a bounded MCTS value to a logistic centipawn
/// approximation.
///
/// The value is clamped just inside the open interval `(-1, 1)` before the
/// transform `300 * ln((1 + v) / (1 - v))` is rounded to an integer.
///
/// # Arguments
///
/// * `value` - tree value in `[-1, 1]`
///
/// # Returns
///
/// Approximate centipawn score.
#[cfg(feature = "mcts")]
// The value is clamped to about +-0.999999 first, so the logarithm stays near 14.5 and
// the scaled result near 4,350, well inside i32; the cast cannot truncate.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn value_to_centipawns(value: f64) -> i32 {
    let bounded = value.clamp(-0.999_999, 0.999_999);
    (300.0 * ((1.0 + bounded) / (1.0 - bounded)).ln()).round() as i32
}

/// Used for converting a score into an approximate win/draw/loss triplet
/// summing to 1000.
///
/// Mate scores collapse to a certain win or loss. Other scores pass through
/// `tanh(score / 600)` and quadratic shaping, with clamping that keeps the
/// three parts non-negative and summing to exactly 1000. MCTS lines and
/// evaluators without a fitted win-rate model use it; a fitted evaluator's
/// alpha-beta line uses [`ScoreScale::wdl`] instead.
///
/// # Arguments
///
/// * `score` - evaluator-unit or mate-encoded score
///
/// # Returns
///
/// `[win, draw, loss]` in per-mille.
// win and loss are clamped into 0..=1000, with loss capped at 1000 - win, so draw is
// non-negative and every part is at most 1000 and fits u16 after the cast.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn score_wdl(score: i32) -> [u16; 3] {
    if mate_moves(score).is_some() {
        return if score > 0 {
            [1_000, 0, 0]
        } else {
            [0, 0, 1_000]
        };
    }
    let value = (f64::from(score) / 600.0).tanh();
    let win = (((1.0 + value) * (1.0 + value) * 250.0).round() as i32).clamp(0, 1_000);
    let loss = (((1.0 - value) * (1.0 - value) * 250.0).round() as i32).clamp(0, 1_000 - win);
    let draw = 1_000 - win - loss;
    [win as u16, draw as u16, loss as u16]
}

/// Used for the `cp` value a tablebase win proven at the root is reported
/// as (`JAN-UCI-04`).
///
/// A win the tables prove `d` plies from the root scores [`TB_WIN_SCORE`]
/// `- d` inside the search; printed unchanged it would read as about 8,000
/// pawns. It is reported as `cp (20000 - d)` instead, and a loss as the
/// negation: above every ordinary score, below every `mate` line, and with no
/// mate distance the tables did not prove.
const TB_REPORTED_CENTIPAWNS: i32 = 20_000;

/// Used for the largest magnitude an ordinary score is reported with.
///
/// Tablebase distances stay within the `TB_WIN_SCORE - TB_WIN_THRESHOLD` band,
/// so every reported verdict lies strictly above this limit and two printed
/// scores keep the order the search gave them.
const ORDINARY_REPORTED_CENTIPAWNS: i32 =
    TB_REPORTED_CENTIPAWNS - (TB_WIN_SCORE - TB_WIN_THRESHOLD) - 1;

/// Used for bounding a non-mate search score to the `cp` range GUIs expect.
///
/// A tablebase verdict, `|score|` of at least [`TB_WIN_THRESHOLD`], becomes
/// `±(TB_REPORTED_CENTIPAWNS - distance)`, whatever the scale; every other
/// score is converted by `scale` (`JAN-UCI-012`) and clamped to
/// `±ORDINARY_REPORTED_CENTIPAWNS`, which no evaluation reaches in practice.
/// The mapping is monotonic, so it never reorders two lines. Callers write
/// mate scores through [`mate_moves`] first; a mate score passed here reports
/// as a distance-zero verdict. No search today ends an iteration on a
/// tablebase score, since a probed win only ever cuts a node off as a bound,
/// so this pins the output contract rather than changing current output.
///
/// # Arguments
///
/// * `score` - root-relative search score, not a window sentinel
/// * `scale` - conversion of the job's evaluator
///
/// # Returns
///
/// The centipawn value to print, within `±TB_REPORTED_CENTIPAWNS`.
pub(super) fn reported_centipawns(score: i32, scale: ScoreScale) -> i32 {
    let magnitude = score.saturating_abs();
    let reported = if magnitude >= TB_WIN_THRESHOLD {
        let distance = (TB_WIN_SCORE - magnitude).clamp(0, TB_WIN_SCORE - TB_WIN_THRESHOLD);
        TB_REPORTED_CENTIPAWNS - distance
    } else {
        scale
            .centipawns(magnitude)
            .min(ORDINARY_REPORTED_CENTIPAWNS)
    };
    if score < 0 {
        -reported
    } else {
        reported
    }
}

/// Used for converting elapsed time to milliseconds, saturating values
/// wider than `u64`.
///
/// # Arguments
///
/// * `duration` - elapsed wall-clock time
///
/// # Returns
///
/// Milliseconds, saturating at [`u64::MAX`].
pub(super) fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}
