# Syzygy tablebases

Janus reads standard-chess Syzygy endgame tablebases through an independent,
safe-Rust prober (`crates/janus-engine/src/syzygy/`). It is modelled on
Stockfish's prober and follows the public Syzygy file format; see
[ACKNOWLEDGEMENTS.md](../ACKNOWLEDGEMENTS.md) for the credit. This page says what
the options do, what the engine probes and when, and what it deliberately does
not do.

## Setup

1. Download the tables you want: `.rtbw` files (win/draw/loss, "WDL") and, for
   exact conversion play, the matching `.rtbz` files (distance to zeroing,
   "DTZ"). As a rough size guide, the 3-4-5-man set is about a gigabyte, the
   6-man set on the order of 150 GB, and the 7-man set several terabytes.
2. Point the engine at the directories:

   ```text
   setoption name SyzygyPath value /path/to/syzygy
   ```

   Give an absolute path; a relative one resolves against the working directory
   the GUI chose. Several directories are separated by `;` on Windows and `:`
   everywhere else. Empty entries are skipped, repeated entries are read once,
   and at most 64 distinct directories (`MAX_SYZYGY_DIRECTORIES` 64) are accepted.
3. Read the reply. A successful scan prints
   `info string Syzygy: found <N> WDL and <M> DTZ files (up to <K>-man)`. A
   directory that does not exist is not an error: it gives
   `found 0 WDL and 0 DTZ files (up to 0-man)` and probing stays off. An empty
   value, or the literal `<empty>`, prints `info string Syzygy tablebases disabled`.

Tables are looked up by file name in the standard form (`KQvK.rtbw`,
`KRPvKR.rtbw`), in the directories given, in order, first match wins. The scan
does not descend into subdirectories, and the extension must be exactly
`.rtbw` or `.rtbz`. A file whose first four bytes are not the Syzygy magic is
ignored and not counted, so a truncated download or a misnamed file shows up as
a smaller count; the lookup goes on to the next directory, so such a file does
not hide a good table of the same name there. A `.rtbz` without its `.rtbw` is
ignored.

Janus supports tables for up to **7 men** (kings included). The count in the
`found ...` line is the largest WDL table that was found, not what the options
allow.

## CI coverage

The default Rust suite exercises the compressed decoder using a synthetic
table forced onto disk by a sparse tail. It checks the verdict with the intact
file and a clean probe failure after truncation.

CI authenticates a checksum-pinned 16-file subset using
`scripts/fetch_syzygy_ci.py`. It includes WDL and DTZ for every three-man
material plus KQvKQ, KPvKP and KPPvK, totaling 382,656 bytes. Exact WDL and
signed DTZ fixtures from python-chess 1.11.2 cover en passant for both sides.
The sweep checks 2,000 three-man positions and 100 per four-man material for
WDL negamax, DTZ sign and root filter agreement, including restricted move
lists. The pawn sweep excludes positions with pawns about to promote into
four-man materials outside the subset. Missing fixtures fail this leg. The
full local sweeps require a complete three-to-five-man installation.

The optional six- and seven-man check pins exact WDL and DTZ for both sides to
move. Supply the WDL and DTZ files for KQQQQvK and KQQQQQvK, plus the lower
tables, through `JANUS_SYZYGY_LARGE_PATH`. It accepts the same directory list
syntax as `SyzygyPath`.

```sh
JANUS_SYZYGY_LARGE_PATH=/path/to/large:/path/to/3-4-5 \
  cargo test -p janus-engine --lib -- --ignored --exact \
  syzygy::tests::golden::real_large_tables_match_exact_distances
```

Download the real test tables separately from the release archives.

## Options

| Option | Default | Range | Meaning |
|---|---|---|---|
| `SyzygyPath` | empty | path list | Directories to read, as above. Changing it replaces the installed set; a rejected value keeps the previous one. |
| `SyzygyCache` | 64 | 0–1024 MiB | Shared budget for table buffers, parsed headers and cached disk ranges. Zero disables retention. |
| `SyzygyProbeDepth` | 4 | 1-100 | Smallest remaining depth at which the search probes. Higher values probe less often and cost less speed. |
| `SyzygyProbeLimit` | 7 | 0-7 | Largest piece count to probe. `0` turns probing off. The effective limit is also capped by the largest WDL table installed, so the default needs no tuning. |
| `Syzygy50MoveRule` | true | true/false | Respect the fifty-move rule: a win that cannot be converted in time is reported as a draw-ish "cursed win". With `false`, such results count as full wins and losses. |

An out-of-range or malformed value prints a diagnostic that names the accepted
range (for example `invalid SyzygyProbeDepth value: 0 (expected 1..=100)`) and
keeps the previous setting. Every one of these options clears the shared
transposition table and each worker's search state, because scores cached under
one tablebase configuration are not valid under another; `Hash` and `Threads`
changes re-install the tables for the same reason. Configure the tables while
the engine is idle; the engine applies `setoption` between searches.

## What is probed, and when

**At the root**, if the position has no more men than the limit and no castling
rights, Janus ranks every legal move by its DTZ value and keeps only the moves
that share the best rank. Safe wins rank equally until a position has repeated
in the reversible segment, when shorter safe wins rank higher. A win that the
fifty-move clock would spoil ranks lower according to its distance, and losing
moves rank by how long the loss can be dragged out.
The search then chooses among the kept moves. `searchmoves` is applied first;
the ranking works on what is left. If any DTZ probe fails (a missing `.rtbz`,
say) the root falls back to ranking by WDL alone, and if that also fails the
search runs unchanged. When DTZ ranked the root, or the best result is a draw or
a loss, probing inside that search is switched off, since the answer is already
known; after a WDL-only ranking of a win, in-search probes continue so the win
is still steered home.

**Inside the search**, one WDL probe is made at each interior node
(not at the root, not in quiescence) that satisfies all of: at most
`SyzygyProbeLimit` men, remaining depth at least `SyzygyProbeDepth`, a halfmove
clock of zero (the table answer then holds without a clock adjustment) and no
castling rights. A decisive answer that falls outside the current window is not
used; one that fits is returned and stored in the transposition table. Only WDL
is read here, never DTZ.

`MultiPV` searches are not filtered at the root, but the in-search probes still
run.

**Scores.** A tablebase win proven at ply `d` scores `800000 - d` internally.
UCI reports it as `score cp` with value `20000 - d`. A loss uses the negative
value. A forced mate found by search outranks a tablebase win. With
`Syzygy50MoveRule` enabled, cursed wins and blessed losses score slightly above
and below zero, respectively.

**`tbhits`** in each `info` line counts raw reads of a table entry, and the
capture resolution a probe performs counts every table it touches, so one probe
can add more than one hit. The counter resets at the start of each search and is
summed over the search threads.

## Limits and edge cases

- Positions with **castling rights** are never probed; Syzygy tables do not
  cover them. Chess960 positions without castling rights probe like any other.
  `UCI_Chess960` changes only how castling moves are written.
- **En passant** is not stored in the tables. A position with a possible en
  passant capture is resolved by a small capture search before a table is
  trusted, which can need the table of the smaller material that results.
- A position whose material has **no table** returns no answer and the search
  carries on without tablebase information; it never aborts. Two bare kings are
  scored a draw without a table.
- The single-PV root filter uses reversible game history to rank
  **threefold repetition** as a draw. Checkmate takes precedence at draw
  boundaries.
- The reader checks every offset against the recorded file length and verifies
  that every stored piece list matches the material in the filename. WDL and
  DTZ files can use opposite color orientations. Janus remembers malformed,
  missing, inaccessible and non-regular files until the GUI sets `SyzygyPath` again. For transient
  I/O or allocation failures it tries once per search, up to three consecutive
  failed loads per file. Each file reports its first load error and its first
  error encountered while probing a loaded table.

## Memory and threads

All workers share the `SyzygyCache` budget. Janus buffers small tables
(up to 256 KiB, also capped at one sixteenth of the budget) and reads larger
tables by offset. When parsing a disk-backed table, Janus reads up to
64 KiB once and fetches any remaining header fields as needed. The temporary
buffer is released after parsing.

Parsed headers, whole-file buffers and disk ranges compete in the same
least-recently-used cache. Sparse indexes, block lengths and compressed
blocks share 4 KiB pages. Blocks larger than a page use their own range.
With a zero budget, probes read the requested data without retaining it.
The registry keeps at most 16 tablebase files open. Active probes can
finish using entries evicted from the cache. Each worker reuses its own
move lists while resolving captures and pawn moves.

The first access to a table can still perform I/O during search. Keep the
installed files immutable while the engine is using them and reconfigure
`SyzygyPath` after replacing a set. Alpha-beta ranks an eligible single-line
root once and shares the ranking with helpers. The leader counts those
probes in `tbhits`. Before using the ranking, a worker checks the board
and clocks, reversible history, allowed moves, line count, table registry
and probe settings. On a mismatch it searches its own legal subset and
probes it if eligible. With `Threads=1`, the search remains deterministic.
