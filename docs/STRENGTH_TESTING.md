# Testing strength

How to measure whether a Janus change, build or network is stronger, and what
counts as evidence. Nothing here needs more than a command-line match runner
([cutechess-cli](https://github.com/cutechess/cutechess) or
[fastchess](https://github.com/Disservin/fastchess)), two Janus binaries and an
opening book. The rules are the ones the project applies to its own changes.

## What counts as evidence

A strength claim is a **paired-opening match** between two binaries: every
opening is played twice with the colours reversed, and the result is judged
either by a sequential probability ratio test (SPRT) whose bounds were declared
before the first game, or by a game budget declared before the first game.
Nothing else counts. In particular:

- A **fixed-node** match (`nodes=N`, no clock) ranks candidates cheaply because
  both sides do the same work, but it never establishes a gain: a change that
  adds nodes per second or spends time differently looks identical there.
  Fixed-node screens may rank and may close an idea; they never promote one.
- A **speed-only** change needs a [maintenance match](#maintenance-matches),
  unchanged [`bench` results](COMMANDS.md#bench) and a timed A/B comparison
  of nodes per second.
- A number nobody has audited is not evidence. Before quoting a result, count
  the **distinct games and distinct openings** in the PGN, and read the options
  each engine really ran with out of the recorded command line. A harness once
  replayed one opening while reporting two hundred games; the result looked
  fine.
- A **saturated or suspiciously round score** (`200-0-0`, `100-100-0`) is a
  prompt to check the sample, not a result.
- **No peeking.** A fixed game budget is read once, at the end. A sequential
  test is read at the boundaries it was designed for. Stopping a fixed-budget
  run the first time it looks good inflates the false-positive rate.

## Maintenance matches

Before changing the engine, reproduce the issue or measure the cost on
the current build. Write down what would count as an improvement and
what would cause rejection. Build a separate candidate and repeat the
measurement under the same conditions. For example, count allocation
requests for an allocator change. A claim about peak memory needs a
peak memory measurement.

Before adopting the candidate, play at least **200 clocked games** against
the previous build. Use at least **100 distinct openings**, each played
with both colours. Declare the game budget, book range, settings, clock
and rejection criteria before starting. Keep the binaries or their
digests, commands and PGN. Verify the openings, moves and results. Report
wins, draws, losses, any crashes or clock losses, and an interval that
keeps opening pairs together.

This match screens for regressions. An inconclusive score cannot establish
a benefit or prove equal strength. Require independent evidence for the
maintenance change. Changes to playing strength still follow the reference
control below.

## The reference control

A search or network change is compared against the current `main` build at
**10+0.10** (ten seconds plus a tenth of a second per move), **one match
worker**, one search thread per engine, and a **pentanomial SPRT** with bounds
declared beforehand, or at least **400 pairs** (800 games) when no SPRT is
declared. Report the result with its interval.

One worker matters: the clock is part of the experiment, and two games running
at once on a shared cache and memory bus move each other's results. Only
fixed-node screens may use several workers.

A mechanism aimed at short controls may also be measured at **1+0** (one second
a side, no increment) under the same rules, declared before the run. A
statistically supported 1+0 gain is a real gain at 1+0. It does not establish a
gain at the reference control, and an inconclusive reference result is stated as
inconclusive, never as proof of zero harm. A significant gain at one control and
a significant loss at the other is a decision for the maintainer, not an
improvement.

## What you need

| | |
|---|---|
| Two Janus binaries | The baseline (current `main`) and the candidate. Copy them somewhere the build cannot overwrite: rebuilding the tree mid-match must not change what plays. `janus --version` names each build. |
| A match runner | cutechess-cli or fastchess, one worker. |
| An opening book | A balanced PGN or EPD book of short, even lines with at least as many distinct entries as pairs: each entry is played twice per match, so a 400-pair match needs 400 different entries. The project's own matches use the Stockfish project's `8moves_v3.pgn` (34,700 lines, CC0-1.0) from its `books` repository at commit `65815ccdbc77`. `python3 scripts/setup_stockfish_openings.py` downloads that archive, checks the archive, the PGN and the licence against their pinned SHA-256 digests and every entry against the book's header contract, and prints the PGN's path (under the repository's ignored opponent cache, or `--cache DIR`). `--offline` re-checks a copy already fetched, and `--print-config` shows the pins without fetching anything. A copy from elsewhere is the same book when its SHA-256 is `5835239f88cc2c7511b177c32392a69f3ede21819cf0616f80a7f907cd21d17e`. |
| A network, for the NNUE lane | The release network, fetched with `scripts/fetch_network.sh` (the README names it; the script prints the path to use), and the same file for both sides unless the network is the variable under test. |
| A quiet machine | See [Machine hygiene](#machine-hygiene). |

## Engine options

Give both engines identical options except the one under test. Use:

| UCI option | Value | Why |
|---|---|---|
| `Search` | `AlphaBeta` | The searcher the reference control measures. |
| `Threads` | `1` (the default) | `Threads=1` is the deterministic reference path. Thread-scaling is its own experiment with its own A/B options. |
| `Hash` | `64` | Equal and small enough that two engines never swap. |
| `Move Overhead` | `10` | Absorbs match-runner latency so a game is decided by play and not by a flag. |
| `Eval` | `UpstreamNNUE` | The evaluator the README recommends with a network; use `Classical` for the hand-crafted lane. |
| `Eval File` | absolute path of the `.nnue` | A relative path resolves against the engine's working directory, which the match runner chooses. |

`readyok` does not prove a network loaded. Before the match, start each binary
by hand, send the same `setoption` lines the match will, then `isready`,
`position startpos` and `eval`: the `info string eval … evaluator <name>` reply
([COMMANDS.md](COMMANDS.md)) names the evaluator that is actually installed, and
a baseline that silently stayed on `Classical` turns an NNUE comparison into
nonsense. Afterwards read the options back out of the recorded command line.

## Run a match with cutechess-cli

Paired openings are `-games 2 -repeat` (two games per round, the second with the
colours and the opening of the first reversed) together with a sequential book,
so that round *k* always uses book entry *k*. Replace the bracketed values:

```sh
cutechess-cli \
  -engine name=candidate cmd=/path/to/candidate/janus proto=uci restart=on \
    option.Search=AlphaBeta option.Hash=64 "option.Move Overhead=10" \
    option.Eval=UpstreamNNUE "option.Eval File=/path/to/nn.nnue" \
  -engine name=baseline cmd=/path/to/baseline/janus proto=uci restart=on \
    option.Search=AlphaBeta option.Hash=64 "option.Move Overhead=10" \
    option.Eval=UpstreamNNUE "option.Eval File=/path/to/nn.nnue" \
  -each tc=10+0.10 timemargin=250 \
  -games 2 -rounds 400 -repeat -concurrency 1 \
  -openings file=/path/to/8moves_v3.pgn format=pgn order=sequential start=1 policy=round \
  -srand 20261005 -maxmoves 300 -recover \
  -ratinginterval 10 -outcomeinterval 10 \
  -pgnout /path/to/run/games.pgn
```

Choices worth keeping:

- `restart=on` gives each game a fresh process, so no state leaks between games.
- `timemargin=250` tolerates 250 ms of scheduling noise before a flag is
  called; `0` is strict. Whatever you choose, apply it to both sides and report
  it.
- `-maxmoves 300` adjudicates a game that has gone 300 moves as a draw.
- `start=1` begins at the first book entry. A second experiment must start
  where the first one stopped (`start=401`) rather than replaying the same
  openings; confirming a candidate on openings it was screened on is not
  independent evidence.
- Keep `-concurrency 1` for every timed lane.
- Save the exact command line beside the PGN. It is what you read the options
  back from later.

The 1+0 lane replaces `tc=10+0.10` with `tc=1+0`. A fixed-node screen replaces
it with `tc=inf nodes=N` on both engines and may raise `-concurrency`.

## Run a match with fastchess

fastchess takes the same ingredients under different spellings: `-engine
name=… cmd=… option.Hash=64 …`, `-each tc=10+0.10`, `-rounds 400 -games 2
-repeat`, `-openings file=… format=pgn order=sequential`, `-concurrency 1` and a
`-pgnout` for the games. Its `-sprt elo0=… elo1=… alpha=0.05 beta=0.05` option
stops the match when the test decides, and fastchess evaluates it on the
pentanomial pair statistics. Flag spellings, and which SPRT model is the
default, differ between releases; read `fastchess --help` for the one you
installed and record the version with the result.

cutechess-cli's own `-sprt` option works on single games, not pairs. With
cutechess-cli, play a fixed number of pairs and evaluate the pentanomial test on
the finished PGN from its pair counts, as the next section explains, or use
fastchess for a sequential run.

## Reading the result

### Pentanomial counts

For each opening the candidate's two games sum to 0, ½, 1, 1½ or 2 points. The
**pentanomial** result is the count of pairs in each of those five categories,
for example `[3, 31, 190, 142, 34]`. Because both games of a pair share an
opening, the pair is the unit of independence, and the pentanomial interval is
tighter and more honest than treating 800 games as 800 independent coin flips.

### SPRT

An SPRT tests *H0*: the candidate is `elo0` Elo better than the baseline
against *H1*: it is `elo1` better. Declare `elo0`, `elo1` and the error rates
before the first game. The usual choices are `alpha = beta = 0.05`, so that the
log-likelihood ratio (LLR) is compared with the Wald bounds
ln(β/(1−α)) ≈ −2.944 and ln((1−β)/α) ≈ +2.944: at the upper bound the
candidate is accepted as at least `elo1` better, at the lower bound it is
accepted as not better than `elo0`, and in between the test continues.

Pick `elo1` as the smallest gain that would justify the change; the expected
length of a test grows roughly with the square of the inverse of
`elo1 − elo0`, so a [0, 2] test is several times longer than a [0, 5] test.
Pick `elo0` = 0 for a strength change and a small negative value for a
simplification that is allowed to cost a little (a "non-regression" test).

### Without an SPRT

If you declared a game budget instead, play exactly that many pairs, read the
pentanomial counts once, and quote the Elo estimate with its 95% interval. At
the reference control a result is not called a gain unless the interval excludes
zero. An interval narrows as one over the square root of the pairs: 400
clocked pairs measure about ±10–14 Elo, so 100 pairs give about ±20–28 and
fewer are wider. Such a budget cannot resolve a 5–20 Elo effect; a small screen
only closes a mechanism at that resolution, not below it.

## Checklist before quoting a result

1. The baseline binary is current `main` (or the stated predecessor) and its
   `--version` is recorded.
2. Both engines ran with the options you intended, read back from the recorded
   command, including `Eval` and `Eval File`.
3. Pairs played equals pairs declared; no run was stopped early (a run
   stopped when it looked good is an outcome-dependent sample).
4. Distinct openings equals pairs, and none were reused from a run that already
   judged the same candidate.
5. One match worker and one search thread per engine for every timed lane.
6. Bounds, error rates, time control, hash, opening book, runner version and
   machine are written next to the number.
7. Both controls (reference and, if declared, 1+0) are reported, separately.

## Machine hygiene

Timed results are only as clean as the machine they ran on.

- Pin the match to a fixed set of cores with your operating system's affinity
  tool (`numactl --physcpubind=0-3 cutechess-cli …` on Linux, `start /affinity`
  on Windows) and leave the **SMT sibling** of every busy core idle. Two hyperthreads
  of one core do not search at the speed of two cores.
- Run nothing else heavy meanwhile: no builds, no second match. Check the load
  average before you start and after you finish; a result gathered while the
  load was far above the number of free cores is suspect.
- Use the performance CPU governor, and do not run on battery.
- Keep the baseline and the candidate on the same machine in the same session.
  Compare relative strength inside a match, never an Elo number between
  machines.
- Windows and macOS builds are measured the same way on their own hardware;
  results from different operating systems are not pooled.
