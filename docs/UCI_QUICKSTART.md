# UCI setup and command lifecycle

The [README](../README.md) covers installation and GUI options.
This guide describes the coordinator in
[`main.rs`](../crates/janus-uci/src/main.rs) and the bounded grammar in
[`protocol.rs`](../crates/janus-uci/src/protocol.rs). It is a source contract,
not a certification of a particular GUI or release binary.

## Start without a model

Launch the executable from a terminal, or register its absolute path as a UCI
engine in your GUI. From a terminal:

```sh
/path/to/janus
```

Use the executable's actual path: `scripts/build/install.sh` puts it in `bin/` under
its install prefix (`~/.local/bin/janus` by default), a release archive
contains it at the top, and a source build leaves it at `target/release/janus`
(`janus.exe` on Windows). Janus
reads UCI commands on stdin and writes responses on stdout. A plain launch
does not start a game or print a graphical board. The default configuration is
`Search=AlphaBeta`, `Eval=Auto`, `Threads=1`, `Hash=32`. Auto uses Classical
until a network is loaded, then selects that file’s family.

Send `uci` and read through `uciok`; the intervening `option` lines are the
capabilities of **that binary**. For example, a build without the `mcts`
feature does not advertise `Search=MCTS`. Then send:

```text
setoption name Threads value 1
setoption name Hash value 32
setoption name Eval value Classical
isready
```

Wait for `readyok`, retaining any diagnostics. Janus answers `isready` only
once every search thread's evaluation cache is allocated, so the first `go`
of a game does not spend its clock on that memory. To start a fresh game, send
`ucinewgame`, then `isready`, and wait for the next `readyok`. Supply the
position and start one bounded search:

```text
position startpos moves e2e4 e7e5
go depth 6
```

Read `info` lines until `bestmove ...`. Only then send another position/search,
or `quit` to leave. The exact move, score and node count depend on build,
evaluator and retained search state. With `Classical` and `UpstreamNNUE` under
alpha-beta, `score cp 100` means the side to move wins half its games at game
ply 64 in Janus's own 10+0.10 games and `wdl` is fitted on the same games;
other evaluators report their internal unit. MCTS estimates centipawns from
its tree value. For a proven line it reports certain WDL and a draw or mate
score. An interactive controller should wait for response tokens. For a batch of bounded searches, pipe the commands into
Janus and let standard input reach EOF. Janus prints the results in order
before it exits.

## Streaming analysis

For an external game-analysis or puzzle-mining pipeline, the small
[driver example](../scripts/uci_analyse.py) reuses one engine process and streams
one six-field ASCII FEN per input line into JSON Lines:

```sh
python3 scripts/uci_analyse.py --engine target/release/janus \
  --eval Classical --threads 1 --hash-mib 32 --nodes 10000 \
  < positions.fen > analysis.jsonl
```

Python 3.10 or newer is required. Use `--depth 6` instead of `--nodes` for a
depth limit, `--multipv 3` for more lines, and `--timeout 60` to bound each
setup, readiness or search exchange in seconds. The default timeout is 60.
Node budgets must fit an unsigned 64-bit integer; larger counts fail before
input files are hashed or the engine starts.
The example selects `Search=AlphaBeta` and `UCI_ShowWDL=true`; for a supported
NNUE evaluator, give its exact `--eval` value and `--model path/to/network`.
CNN/BT4/MCTS and Chess960 are outside this example's scope.

The `session` record gives schema `janus-analysis/v1`, engine/model paths and
SHA-256 hashes, requested option payloads, search limit and actual UCI handshake
and setup responses. Keep those files immutable for the whole run. Each
`position` record assigns a one-based input index and FEN. Following `uci`
records preserve raw `info` and `bestmove` lines, including PV, MultiPV, score,
bound and mate fields, without rounding or conversion. Scores are relative to
the side to move; their evaluator-specific units are described above. Consumers
must honour the UCI fields, including `info string` as free-form text.

Only `complete` commits a position's result: it follows a syntactically valid
`bestmove` and a readiness barrier that rejects queued duplicate/stale search
output. A depth-clamp diagnostic fails the position rather than recording
completion under a changed budget. `bestmove 0000` can complete a terminal
position; the engine validates legality. An `end` record requires the engine
to exit zero with its output reader finished and no transport framing failure.
It records the completed input count, including zero for empty input. A nonzero
exit, forced shutdown, unfinished output reader or malformed final output retains
completed positions but emits no `end`.
Failure exits nonzero with a diagnostic on stderr, leaving no
`complete` for unfinished work and no `end`. Consumers should retain the input
and session provenance and resume from their last committed input index. UCI
has no request IDs: these checks rely on Janus's ordered-response contract,
and cannot authenticate arbitrary delayed output from a broken foreign engine.

Every FEN starts a fresh `ucinewgame`, then waits for readiness and validates
the position before searching. This clears retained search state while keeping
the loaded model/process. There is no game history beyond the FEN. Input is
bounded to 1,024 characters per record; blank lines, control characters and the
UCI `moves` delimiter fail, so a corpus record cannot append replay history.
The shared transport bounds output line length, read-ahead and exchange size;
the example streams reports without storing a corpus or search transcript.
Deadlines apply while reading engine output; input and downstream output can
apply backpressure, so external supervisors should bound stalled pipelines.
Failures close the child rather than reusing an ambiguous session. If shutdown
also fails, the original analysis error or cancellation remains the reported
failure; a shutdown failure after otherwise successful analysis still fails
the session.
Ctrl-C and POSIX SIGTERM also run bounded child cleanup, exit 130 and 143
respectively, and emit no `end`. Repeated SIGTERM during cleanup is ignored;
positions completed before interruption remain usable.

External tools can partition input across a bounded process pool and retain
partition IDs alongside local indices. Budget total engine threads and hash
memory across the pool. This example does not choose pool size, provide retry
orchestration, or establish corpus throughput; those require measurements at
stated analysis budgets and quality.

## Add Janus to a GUI

Janus has no graphical interface; any UCI GUI can run it. Every GUI needs the
same three things: the executable's **absolute path** as the engine command,
the protocol set to **UCI**, and, if the GUI offers it, the engine's own
directory as the working directory. Menu names move between GUI versions, so
treat the steps below as a map, not a transcript. After adding the engine, open
its option dialog and confirm you see `Hash`, `Threads` and `Eval`; those lines
come from the binary itself (see "Start without a model"). Then set `Threads`
and `Hash` and, for a neural evaluator, the options in the next section.

| GUI | 1. Add the engine | 2. Check the protocol | 3. Set options |
|---|---|---|---|
| [Cute Chess](https://github.com/cutechess/cutechess) | *Tools, Settings, Engines*, then `+`; give a name, browse to the executable as the command | Protocol `UCI` (the default) | Select the engine and press *Configure* |
| [En Croissant](https://encroissant.org) | *Engines*, then *Add new* with the *Local* source; choose the executable | Nothing to choose; En Croissant speaks UCI | The engine's settings page lists the UCI options |
| [Arena](http://www.playwitharena.de) | *Engines, Install New Engine...*; choose the executable | Choose *UCI* when asked for the type | *Engines, Manage*, the *Details* tab, *Engine Options* |
| [BanksiaGUI](https://github.com/BanksiaGui/BanksiaGui) | *Engines* tab, then add an engine; choose the executable | Select `UCI` if it asks | Open the engine's options from its entry in the engine list |

Windows paths such as `C:\Engines\Janus\janus.exe` work as given; do not
quote a path with spaces twice. A GUI that starts the engine from a different
directory is the reason `Eval File` should be absolute. If the GUI shows no
output after `go` and then quits, it sent `quit` before the search ended; give
it a time control or a depth.

## Add a neural evaluator

Choose a compatible network and verify its digest before loading it:
`scripts/fetch_network.sh` downloads the named CURRENT/BIG network and checks
its size and SHA-256 against the recorded digests in [NETWORKS.md](NETWORKS.md).
Stop any active search and wait for its `bestmove` before reconfiguring. For
the named CURRENT/BIG model:

```text
setoption name Eval File value /absolute/path/to/nn-fcf986aea78a.nnue
setoption name Eval value UpstreamNNUE
isready
```

The path must exist from the engine process's working directory. A GUI can
choose a different working directory from your terminal, so use an absolute
path. `Eval File` loads the network while `setoption` is handled, so a large
network delays the following `readyok` until it has been read; wait for it
rather than assuming the engine has hung. `readyok` is an acknowledgement,
**not a model-load success flag**. Read the `info string` load messages.
All four NNUE families report the file's SHA-256 after a successful load
(`info string Eval File sha256 ...`). A mismatch between an `nn-<digits>`
name and that digest draws a warning. See [NETWORKS.md](NETWORKS.md). The
developer command `eval` reports a static score with the active evaluator name
when the position and evaluator request are valid; it refuses to score an
unresolved request.

Auto works whether the GUI sends `Eval` or `Eval File` first. Explicit
Classical remains active when a file is loaded, with the model cached
for later selection. Other successful loads install the file's family. A
previous explicit neural selection still has to match that family, or scoring
is refused.

To unload the network, send `setoption name Eval File value <empty>` (the
placeholder is case-insensitive), or leave out the value. `EvalFile` is also
accepted. This releases the cached model, clears a failed file-load request,
and reports Classical as the active evaluator. If Classical was already active,
its search state is preserved; otherwise the searchers are rebuilt to release
the old model. An explicit neural `Eval` selection still refuses
scoring until a compatible network is loaded or `Eval=Auto` or `Eval=Classical`
is selected.
GUIs may safely send the advertised empty file default at startup.

## Command ordering and recovery

The coordinator owns stdout, applies state changes in command order and runs
one job at a time. A bounded non-ponder search (`depth`, `nodes`, `movetime`,
clock or `mate 0`), perft or `bench` finishes and prints its result before
queued commands run. `isready` answers immediately during such a job, even
with pending changes. It acknowledges receipt of commands. Wait for `bestmove`
or the developer command's completion line for the result. `stop`, `quit`
and `ponderhit` act immediately. Infinite and ponder searches retain their
command-triggered stop policy and ordered readiness barriers.

For a queued AlphaBeta search, the clock starts at the later of two instants,
when Janus read its `go` and when the preceding bounded search, perft or `bench`
finished on its own. If the controller stopped the preceding job, the clock
runs from the queued command’s read time.

If a controller sends `go infinite`, bare `go` or `go ponder` while a bounded
search, perft or `bench` is running, a subsequent `stop` cancels the active
job and releases the queued search. Each search returns one `bestmove` in
command order. A queued bounded non-ponder search still runs to its own limit.
A `ponderhit` belongs to the most recently queued job if that job is a ponder
search. Its clock starts at the first hit or the natural completion of the
preceding bounded search, perft or `bench`, whichever came later.

Multiple resource bounds apply together: `go nodes 1000 movetime 250` and
`go movetime 250 nodes 1000` stop at whichever bound is reached first, in
both AlphaBeta and MCTS. `Move Overhead` still reduces the movetime budget.
AlphaBeta completes depth one before honoring an early `stop` or expired clock.
An explicit node cap still takes precedence: if it cannot complete an iteration,
a legal fallback is accompanied by the notice that the move is unsearched.

`go mate N` requires `Search=AlphaBeta`. MCTS cannot honor a mate-distance
target and refuses it with a diagnostic and `bestmove 0000`, including when
other limits or `ponder`/`infinite` are present. A later MCTS request without
`mate` works normally. With AlphaBeta, `go mate N` for `N > 0` may keep running
if the target cannot be proven. EOF stops a mate-only search that is still
running. Add a depth, node or time limit to a batch command to let it finish
at its own limit.

`ponder` delays the time budget until `ponderhit`; a node or depth cap can
finish the work earlier, but the answer stays deferred. `infinite` suppresses
the time budget and holds the answer until `stop` or EOF, including for
`go infinite ponder nodes 1000 movetime 250` after `ponderhit`. Explicit node
or depth caps still limit the work. Reversing `infinite` and `ponder` does not
change this behavior; repeated `ponderhit` or `stop` does not repeat the move.

| Situation | Observable behavior | Recovery |
|---|---|---|
| `stop` during a search | Requests cancellation; completion supplies `bestmove`. Stopped before depth 1 completes, the move is legal but unsearched: no `info depth` line, and an `info string` says so | Wait for completion before replacing position/options |
| `go infinite`, including `infinite ponder` | Final answer remains deferred even after completed work or `ponderhit` | Send `stop` |
| Completed bounded ponder work | Final answer remains deferred | Send `ponderhit` for the matching continuation, or `stop` |
| Clean EOF | Drains queued commands in order, waiting for bounded non-ponder searches, perft and `bench`. Stops all other searches, including those started with `ponder` even after `ponderhit` | End a piped batch with EOF to collect its finite results |
| `quit` | Stops active work and discards queued commands | Send it after receiving the results you need |
| Invalid FEN or illegal replay move | Old position is retained, but `go` refuses with a diagnostic and `bestmove 0000` | Send a valid complete `position` command, or `ucinewgame` to install the starting board |
| `searchmoves` entries that are not legal in the position | One `info string` names them and the search runs on the legal entries; a list with no legal entry refuses with `bestmove 0000` | Send moves legal in the current position |
| Failed model load or unsatisfied neural selection | `go` refuses with `bestmove 0000`; `eval`/`bench` emit no score/fingerprint | Load a compatible file and select its family, or explicitly choose `Classical`, which plays while the failed request stays recorded; a later neural `Eval` refuses again until a load succeeds |
| Invalid `Threads`, `Hash` or `MultiPV` value | Diagnostic reports the retained value; readiness and search remain usable | Send an in-range integer to change the setting; measurement harnesses should treat any invalid-option diagnostic as setup failure |
| Rejected `Search` or `Eval` selection, including MCTS in a build without it | `go` refuses with `bestmove 0000`; `bench` emits no fingerprint. Later `position` and `ucinewgame` do not clear the option failure | Correct the named option using a choice advertised by `uci`; inspect its diagnostic |
| A bug makes the engine panic | The shipped build is compiled with `panic = "abort"`: the process ends at once (`SIGABRT` on Unix) without a `bestmove`, and the GUI sees the engine exit. The `release-checked` and debug builds unwind instead: a panicking search or perft worker is reported as `info string search worker panicked` and `bestmove 0000` (perft: `info string perft worker panicked; no complete totals`), the workers are rebuilt and the session goes on, which lets `scripts/uci_fuzz.py` record the panic and keep fuzzing | Restart the engine and report the commands that led to the panic |

`ucinewgame` resets the board to the standard start in the selected variant,
game histories and search state, while retaining options and the loaded model.
`Clear Hash` clears the same search state (the transposition table, correction
history and score cache) but keeps the board, as Stockfish's button does. After
either one, a `Threads 1` search with a node limit reports exactly what a fresh
process reports for the same search.
It does **not** clear a previous rejected-position marker or unresolved option
request. `Clear Hash` also does not repair rejected input. If `bestmove 0000`
appears, inspect preceding diagnostics: it can indicate refused configuration
or inability to start a worker as well as a position with no legal move.

Changed `Threads`, `Hash` or active evaluator settings rebuild the alpha-beta
workers and their transposition table once at the next idle `isready` or
alpha-beta `go`. Repeating the current configuration preserves warm search
state. Syzygy settings clear it only when their value changes while a registry
is installed; removing a registry also clears it. `Eval File` explicitly reloads
the file even at the same path. Position updates retain the workers;
`Clear Hash` and `ucinewgame` clear their learned state. `Hash` is the aggregate
table budget shared by multiple search workers, with models and worker scratch
consuming additional memory.

Janus accepts unknown words before a standard UCI command and reports the
skipped words once. For example, `joho debug on` enables debug output.
The commands `d`, `eval`, `bench` and `quit` must be the first word on the line.
When a search is queued, its diagnostic appears with its answer.

Input lines are limited to 128 KiB (131,072 bytes) of UTF-8 content, including
leading and trailing whitespace: room for any legal game as `position startpos
moves ...`, since the 75-move rule allows at most 19,050 plies. One LF or
CRLF terminator is excluded from that limit; other carriage returns count as
content, including a final CR at EOF. A longer line, or one that is not UTF-8
(such as a path a Windows GUI sends in its ANSI code page), is refused with
`info string invalid command: ...` and otherwise ignored, like a line that does
not parse: a refused `position` makes the next `go` answer `bestmove 0000`, and
a refused search `go` is answered with `bestmove 0000`. A malformed
`go perft` prints only its diagnostic. A refused `setoption` for
`Search`, `Eval` or `Eval File` leaves that option's refusal, as an invalid
value or a failed load does: `go` answers `bestmove 0000` until the option is
set again (an `Eval File` path a Windows GUI sends in its ANSI code page is
the usual case). Any other refused `setoption` keeps the previous value. A
refused line whose first
command takes no arguments (`uci`, `isready`, `ucinewgame`, `stop`, `ponderhit`
or `quit`) still runs it after the refusal, since nothing after the name can
change it: `isready` is answered and `stop` stops. The session continues. A `go`
token that is no keyword is skipped rather than refused, as the UCI
specification asks: `go wtime 1000 btime 1000 foo 1` prints
`info string ignored unsupported go tokens: foo 1` and searches on the clock.
A keyword with a missing or malformed value (`go depth abc`) still refuses the
line.
Decimal `go` values accept a leading `+` and saturate on overflow. Depth,
nodes and millisecond values saturate at `u64::MAX`; search admission then
clamps depth to the range from 1 to the engine ceiling. A zero node count
leaves the search without a node limit. Mate targets saturate at 255 moves and
`movestogo` at `u32::MAX`. Negative times and increments become zero;
`movestogo` of zero or less is absent. Negative depth, nodes and mate targets,
non-decimal text and signs without digits are refused. Even an overflowing
value with trailing text is refused.
The reader timestamps each complete `go` or `ponderhit` line before parsing
or waiting for queue space. It can read ahead of a slow idle command. Commands
that may be deferred share 4 MiB of credit for queue entries and owned
arguments. `stop`, `quit`, `isready`, `ponderhit` and EOF require no credit.
If an ordinary command needs more space than remains, the reader waits with
that command in hand. Later lines and EOF on the same stream then wait for
space too. Job progress and completion continue while the reader waits.

## Positions, history and Chess960

`position startpos moves ...` and `position fen <four to six FEN fields> moves ...`
reconstruct the root transactionally. Send the known played moves from the
chosen starting position so repetition detection and history-aware networks
receive that history. A final FEN alone cannot recover earlier repetitions.
The engine does not append its own `bestmove` to the game state; the controller
sends the next complete position update.

For GUI input, missing clock fields default to halfmove 0 and fullmove 1;
fullmove 0 becomes 1. Castling flags may appear in any order, including
Shredder rook-file letters such as `AHah`. Rights whose king or rook is no
longer at home are dropped. A syntactically valid en-passant square is cleared
when no legal capture can use it, including a wrong-rank target or a pinned
pawn. Each repair is reported once as `info string repaired FEN: ...` after
the position and its moves are accepted. Invalid boards (including missing
kings or the side not to move in check), malformed fields, duplicate castling
sides and illegal replay moves remain refused. Core tests and oracle tools
continue to use the strict FEN parser.

Set `UCI_Chess960=true` before supplying a Chess960 FEN. This changes castling
rules/notation; `startpos` still means the standard piece arrangement, not a
random Chess960 start. The canonical Chess960 castling move encodes king source
to rook source, including in output. Ordinary chess output encodes king source
to king destination. The core also accepts king-destination castle aliases;
controllers should use the canonical dialect. If the FEN specifies Chess960
by rook-file letter and the option is off, Janus still prints king-to-rook
for castles where the king stays put or moves one file. This lets a controller
replay the reported move.

## Developer commands are separate response protocols

| Command | Completion/output contract |
|---|---|
| `d` | Prints the installed board and FEN on `info string d ...` lines |
| `eval` | Prints static score and evaluator, or a refusal; no `bestmove` |
| `bench` | Fixed corpus independent of the installed position; signature and timing on separate `info string` lines; no signature when configuration is refused |
| `go perft N [detail\|divide\|stockfish]` | Core legal-move counts, depth 0–12, `Threads=1`; no `bestmove`; invalid position refuses totals |

Perft needs no neural model. Perft and `bench` run as background jobs.
`isready` stays responsive, and `stop` or `quit` cancels the active job without
printing partial totals or a partial signature. `eval` runs synchronously once
idle.

For a reproducible perft check, pipe these commands into a scalar or
host-compatible binary:

```sh
printf '%s\n' 'setoption name Threads value 1' 'position startpos' \
  'go perft 3 divide' | janus
```

The engine emits one `info string perft divide ...` line per root move, then
`info string perft total nodes 8902 ...` and a
`info string perft summary depth 3 moves 20 nodes 8902 ...` line for the
standard position at depth 3. Bare `go perft 3` defaults to the detailed
format, which includes the checked FEN, root status, counters and timing.
`go perft 3 stockfish` prints Stockfish's format for differential tools: one
bare `move: nodes` line per root move and a final `Nodes searched: 8902`, with
no `info string` prefix and no counters. `readyok` can arrive before perft
output ends, so a controller waits for the last line (`info string perft
complete` or `Nodes searched:`) rather than for `readyok`. Perft refuses a
depth outside 0--12 or a non-idle worker.

For Chess960, select the dialect before installing the position and preserve
the rook-source castling notation in the move history. For example, a legal
white castle from king `e1` toward the rook on `h1` is sent as `e1h1`:

```text
setoption name UCI_Chess960 value true
position fen 4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1 moves e1h1
go depth 1
```

The output uses the same king-to-rook form. Do not mix this with orthodox
king-destination `e1g1` notation in the same session.
