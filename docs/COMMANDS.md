# Developer commands

Four commands beyond the UCI standard exist for people who build, test or
benchmark Janus rather than play it: `bench`, `d`, `eval` and `go perft`. Their
output is a contract for the tools that parse it (an OpenBench worker reads the
`bench` totals, a perft script reads the `go perft` rows), so each line shape
is written out below and a gate check compares this page with the format
strings in the source.

Every line goes to standard output. All of them except the Stockfish-style
perft rows and the final two `bench` totals are UCI `info string` lines, which
a GUI that sees them by accident ignores. Fields are separated by single
spaces; numbers are decimal; `<word>` below is one token and `<n>` an unsigned
integer unless a type is given.

## Process arguments

With no argument, `janus` reads UCI commands from standard input; `--help` or
`-h` prints the usage below and exits with status 0.

```console
Usage: janus [--version | --help | bench | <UCI command>]
With no arguments, read UCI commands from standard input.
--version  Print engine and build identification.
-h, --help Print this usage information.
bench      Run the fixed Classical benchmark and exit.
Other words form one UCI command, run before exiting: janus go depth 12
```

`--version`, `--help`, `-h` and `bench` are modes and must stand alone: an
argument after one is refused. `--version` prints the build identification
(version, source commit, NNUE backend, target architecture and features) and
`bench` is described next. Modes are matched as exact operating-system
strings, so no spelling variant selects one.

Any other words are joined by single spaces into one UCI command line, as
Stockfish does with its arguments: `janus go depth 12` and
`janus "go depth 12"` are the same command. The engine runs that one line
without reading standard input, and a job it starts runs to its own limit, so
`janus go depth 12` prints the search and its `bestmove`, and
`janus go perft 5` its perft report, before the process exits with
status 0. Only one command fits: options keep their defaults, and the
position is the start position unless the command is the `position` itself.

A command that cannot work this way is refused with
``janus: cannot run `<line>` from the command line: <reason>``, the usage text
on standard error and status 2, before the engine starts: a `go` that only
`stop` ends (`go infinite`, `go ponder`, or a `go` with no depth, positive node count,
movetime or clock, including `go nodes 0` alone), a word the parser does not know, or a line it
refuses. `go mate N` counts as one of those `go`s unless one of the four
bounds it too: it searches until it proves a mate in `N`, and the start
position has none (`go mate 0` alone searches one ply and is accepted). The words themselves are refused as `janus: unsupported argument:
<argument>` with status 2 when they cannot form one line: invalid UTF-8, an
empty word, a word holding a line break, or a first word starting with `-`,
which is a mistyped option rather than a command.

When standard output fails in any mode (a GUI that exits mid-search, a closed
pipe such as `janus --version | true`, a full disk), the engine writes
`janus: <operation> failed: <error>` to standard error (`<operation>` is
`version output`, `help output`, `benchmark output`, `UCI command output` or
`UCI input/output`) and exits with status 2; if
standard error fails too, it exits with status 2 silently. It never ends on a
panic or `SIGABRT` because a stream closed. In UCI mode the failure is noticed
at the next line the engine writes; an alpha-beta search writes at least one
line a second, so a search whose reader is gone ends within about a second.

## `bench`

A fixed workload: twelve positions, 60,000 nodes each, one freshly built worker
per position, `Hash` as configured. Because the search is reproducible at a
fixed node budget, the signature is a correctness fingerprint: two builds with
equal signatures searched identically. There are two entry points.

- `janus bench` on the command line runs the Classical evaluator at the default
  hash, prints the report, searches the same corpus again to depth 12 (the
  `depth` row), prints two totals, and exits.
- `bench` on a running engine's standard input prints the report for the
  evaluator and `Hash` currently configured. It takes no argument (a trailing
  token is answered with `info string invalid command: bench takes no arguments`)
  and refuses a rejected evaluator configuration or an MCTS-only evaluator.
  It runs in the background, so `isready` remains responsive. Queued commands
  wait for the complete report, including at EOF. `stop` or `quit` cancels
  it without a partial signature. A cancelled job reports `bench cancelled`,
  and a recovered worker panic reports `bench worker panicked`.

```text
info string bench position <index> move <uci-move> score <cp> depth <n> nodes <n>
info string bench signature <hex16> corpus <n> budget <n> positions <n> nodes <n> evaluator <name>
info string bench timing elapsed_ms <n> nps <n>
info string bench depth <n> corpus <n> positions <n> nodes <n> evaluator <name>
Nodes searched: <n>
Nodes/second: <n>
info string bench refused: <reason>
info string bench refused: <evaluator> evaluation requires MCTS
info string bench worker could not start: <reason>
```

- One `position` row per corpus position, `<index>` counting from 0. `<uci-move>`
  is `0000` when the search returned no move; `<cp>` is the search score as a
  signed integer in the evaluator's internal unit, not the calibrated `info`
  centipawn; `depth` is the last completed
  iteration. A position that cannot be parsed or searched is skipped, so a bad
  entry never ends the run, and its row is one of:

```text
info string bench position <index> unparsable
info string bench position <index> no worker
info string bench position <index> search refused
```

- The `signature` row follows the `position` rows and stands alone, ahead of
  the timing: `<hex16>` is 16 lowercase
  hexadecimal digits, a hash over every row's index, move, score and node
  count. `corpus` identifies the position list and node budget; two signatures
  compare only when `corpus`, `evaluator` **and** `Hash` match, because the
  table size reaches the search. `budget` is the per-position node limit,
  `positions` the number actually searched and `nodes` their total.
- The `timing` row is separate because it is the part that is not reproducible.
  `nps` is total nodes over search-only time and is `0` for zero elapsed time.
- The `depth` row appears only for `janus bench`: the corpus searched to a
  fixed depth (`BENCH_DEPTH`, 12), each position with a fresh worker, and the
  total of nodes that took. The fixed-node total is the same in every build;
  this one moves with any change to what the search visits, so it identifies
  a build. It is frozen with the signatures in
  `oracle/golden/v1/bench-signature.txt` and checked by CI on every runner.
- `Nodes searched` and `Nodes/second` appear only for `janus bench`. They repeat
  the `depth` row's `nodes` and that pass's search-only throughput, so a
  caller need not parse the report: OpenBench reads `Nodes searched` as the
  build's bench number and `Nodes/second` as its speed.
- `<name>` is the evaluator's UCI name (`Classical`, ...).

Compare builds on the `signature` row and the `evaluator` field; a throughput
number from runs with different signatures is not a measurement of the same
work. `janus --version` prints the build identity (version, source commit,
NNUE backend, target architecture and features, fastest tier for the host
CPU).

## `d`

Prints the installed position. It takes no argument.

If the most recent `position` command was refused, `d` prints this line
before displaying the position that is still installed:

```text
info string d note: the last position command was refused. Showing the previous board.
```

The board display has this format:

```text
info string d <rank><squares>
info string d files a b c d e f g h
info string d side <white|black>
info string d <field> <value>
info string d fen <fen>
```

The eight board rows run from rank 8 down to rank 1. `<rank>` is the digit and
`<squares>` is eight fields, file a to file h, each preceded by one space: `.`
for an empty square, otherwise the piece letter (uppercase White, lowercase
Black). The `<field> <value>` rows come in this order: `castling` (the FEN's
castling-rights field, `-` when none), `en-passant` (the target square or `-`),
`halfmove` and `fullmove`. The last row is the position's FEN as the engine would write it, which is the
canonical form to compare against another engine's.

## `eval`

Prints the static evaluation of the installed position from the side to move's
point of view. It takes no argument.

```text
info string eval <score> raw <raw> evaluator <name>
```

`<score>` is the value the search compares margins against; `<raw>` is the
evaluator's own output before the search's score handling, which for the
network evaluators is the number to compare with the engine that produced the
network. Both are signed integers. A refused configuration (a rejected
position or evaluator setting) prints this instead:

```text
info string eval refused: <reason>
```

## `go perft`

A checked move-generation count: `go perft <depth> [detail|divide|stockfish]`.
`<depth>` is 0 to 12 plies, the format defaults to `detail`, and the search
must be single-threaded (`Threads=1`). The count runs in the background from
the installed position. `isready` stays responsive and queued commands wait
for the complete report, including at EOF. `stop` or `quit` cancels the count.
It produces either a complete report in one of the three formats below or
exactly one of these lines:

```text
info string invalid go perft depth: <n> (expected 0..=<max-depth>)
info string go perft requires Threads=1 (configured <n>)
info string perft refused: <reason>
info string invalid command: <reason>
info string perft cancelled; no complete totals
info string perft failed: counter overflow; no complete totals
info string perft worker panicked; no complete totals
info string perft worker could not start: <reason>
```

`<max-depth>` is 12. A depth-0 count is the root itself: one node, every other
counter zero.

### `detail`

```text
info string perft fen <fen>
info string perft root <normal|check|checkmate|stalemate>
info string perft depth <n>
info string perft nodes <n>
info string perft captures <n>
info string perft en_passant <n>
info string perft castles <n>
info string perft promotions <n>
info string perft checks <n>
info string perft checkmates <n>
info string perft time_ms <n>
info string perft nps <n>
info string perft complete
```

One aggregate over the whole tree at `<depth>`. `root` classifies the side to
move at the root. Each counter counts the leaves at `<depth>`: `nodes` all of
them, `captures` those entered by a capture (en passant included),
`en_passant`, `castles` and `promotions` those entered by that kind of move,
`checks` those where the side to move is in check and `checkmates` those where
it has no legal move. `time_ms` is wall-clock and `nps` is `nodes` over it.

### `divide`

```text
info string perft divide <uci-move> nodes <n> captures <n> en_passant <n> castles <n> promotions <n> checks <n> checkmates <n>
info string perft total nodes <n> captures <n> en_passant <n> castles <n> promotions <n> checks <n> checkmates <n>
info string perft summary depth <n> moves <n> nodes <n> time_ms <n> nps <n>
info string perft complete
```

One `divide` row per legal root move, sorted by the move's text, then the total
over all of them and a summary. `moves` is the number of root rows. Moves are in
UCI notation, with the king-takes-own-rook form for castling when `UCI_Chess960`
is on.

### `stockfish`

```text
<uci-move>: <n>
Nodes searched: <n>
```

The format other engines print for `go perft`, without the `info string`
prefix: one `<move>: <nodes>` row per legal root move sorted by the move's text,
then the total. Use it to diff Janus against another engine's divide output.
At depth 0 no move rows are printed and the total is 1.

## Refusals and comparing builds

A command that cannot give a trustworthy answer says so on a `refused` line and
prints no totals, so a script never reads a number from a half-configured engine.

- `bench` refuses an unresolved option request, or an evaluator selection whose
  model has not loaded, and emits no signature or timing. Its fixed corpus does
  not depend on the game position, so a rejected `position` does not affect it.
  While `Eval=Classical` is the explicit request, a failed model-file request is
  recorded but not enforced, so a Classical bench works in either option order;
  a later neural `Eval` enforces it again until a load succeeds.
- `eval` refuses a rejected position or an unresolved evaluator or model
  request and emits no score until those are corrected. Search-only options such
  as `Hash` do not gate it.
- `go perft` refuses a rejected position until a valid `position` update
  arrives. It needs neither an evaluator nor a loaded model.

After its single-worker searches `bench` restores the installed pool's
evaluation-cache sizing policy, including when writing the report fails, so a
`bench` in the middle of a session does not change later searches.

A timing comparison is valid only between runs whose `signature`, moves,
scores, depths and nodes all match, because only then did the two builds do the
same work. Check the `evaluator` field too: two matching fallbacks to
`Classical` must not be reported as the NNUE benchmark that was requested.
`bench` emits no principal variations; `scripts/simd_search_parity.py` compares
whole search transcripts, PV included.
