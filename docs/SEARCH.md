# Search

What the released alpha-beta search does, feature by feature, with the
parameters as they are written in the code and the function that implements
each. It describes the default configuration of the `janus` binary. For
where this fits in the engine see
[ARCHITECTURE.md](ARCHITECTURE.md).

Unless a path is given, names live in
[`alpha_beta.rs`](../crates/janus-engine/src/alpha_beta.rs) (the searcher state
and root timing) or one of its child modules under `alpha_beta/`: `root.rs` (the
search entry points), `negamax.rs` (the main node, pruning and reductions),
`quiescence.rs`, `history.rs` (move ordering), `static_eval.rs` (the evaluation
cache and correction history), `storage.rs` (search-owned memory),
[`exchange.rs`](../crates/janus-engine/src/alpha_beta/exchange.rs) (SEE and the
material scales) and
[`params.rs`](../crates/janus-engine/src/alpha_beta/params.rs) (runtime
settings and effective margins). Formulas kept free of tree state are in
[`search_math.rs`](../crates/janus-engine/src/search_math.rs), budgets in
[`limits.rs`](../crates/janus-engine/src/limits.rs), score bands in
[`score.rs`](../crates/janus-engine/src/score.rs). Constants are quoted by
name; line numbers are deliberately omitted because they drift.

Scores are in the selected evaluator's own unit (see the engine crate
documentation), so a margin is only meaningful against the evaluator it was
tuned with.

## Driver

| Feature | Implementation | Parameters and rules |
|---|---|---|
| Iterative deepening | `run_root_iterations` | Depth 1 up to the limit, `MAX_DEPTH` 118 (the 126 plies a path may use of the 128-ply search stack, less an 8-ply quiescence tail). Stop checks happen between iterations (`should_stop_before_iteration`); one iteration is always completed (`guaranteed_depth`). |
| Mate in one | `find_mate_in_one` | Answered at depth 1 with `MATE_SCORE - 1` and no nodes searched. |
| Aspiration windows | `run_root_iterations`, `aspiration_grow` | From `ASPIRATION_START_DEPTH` (4), window `ASPIRATION_WINDOW` 37 around the previous score, full window before that. A failed bound doubles the window and only ever widens it. |
| Root fail-high reduction | `root_research_depth` | After a fail high the re-search depth drops by one ply by default. |
| Partial iterations | `accepted_partial_root` | An aborted iteration's new best move is kept only if it beats the previous best move's score in that same iteration; never for mate scores or at completed depth 0. |
| PVS | `negamax` | First move full window; later moves a null window at reduced depth, re-searched at full depth and then with the full window when they beat alpha. |
| MultiPV | `search_ranked_iteration` | `MultiPV` 1 to 256, at most one line per legal root move. Line *k* is searched with the better lines excluded from the root list and its own aspiration window. The root is not tablebase-filtered. |

## Quiescence (`quiescence`)

At depth zero or below, `negamax` transfers its counted node and clipped
mate window directly to `quiescence_node`. That function records the
repetition key and checks for draws once. Checkmate takes priority over
a draw claim. Recursive tactical moves and the initial `ProbCut` probe
enter through `quiescence` and count their own nodes.

- The search considers captures and promotions (`legal_tactical_moves_into`).
  It adds no quiet checks. In check it searches every evasion with no
  pruning. Depth is capped at `QUIESCENCE_MAX_PLY` (8).
- Each ply keeps its legal and ordered move buffers. The search borrows
  the scoring buffer only for a nonempty list and returns it before
  searching any child, including one that stops at the node limit.
- Stand-pat returns on `stand_pat >= beta` after a stalemate check
  (`has_legal_move`). Outside check, a pawn can safely push into an
  empty square when its departure cannot expose the king. If move
  generation has already identified pins, Janus excludes pinned pawns.
  Otherwise it excludes all pawns on slider lines through the king.
  If this test finds no push, the usual legality checks still apply.
  The search reads the correction-adjusted evaluation
  without updating the correction history here.
- Delta pruning skips a non-promotion capture when `stand_pat + victim +
  margin <= alpha`, `DELTA_MARGIN` 150, with the victim valued
  in the evaluator's units (`evaluator_material_value`) and `|alpha|` below
  `TB_WIN_THRESHOLD`. When `beta = alpha + 1` after stand pat, an
  improvement immediately ends the search at this node. The threshold
  therefore stays fixed while moves remain. Janus can discard these
  captures before scoring exchanges and sorting the list. Wider windows
  check each move against the latest alpha during iteration.
- The losing-capture test skips captures with negative SEE. It exempts
  promotions and en passant. The delta test above still counts an
  en-passant victim as a pawn.
- The transposition table is probed and stored only at the first quiescence
  ply, with no depth requirement for the cutoff.

## Transposition table use

Table layout and the sequence-lock protocol are documented in
[`tt.rs`](../crates/janus-engine/src/tt.rs).

| Rule | Implementation | Behaviour |
|---|---|---|
| Key | `transposition_key`, `bucketed_transposition_key` | With a clock below `TT_CLOCK_FREE_BELOW` (16) the plain repetition key is used. Otherwise it is mixed with `((clock - 16) / 8 + 1)` so positions far into the fifty-move counter do not share entries (`TT_CLOCK_BUCKET_PLIES` 8). Used when the evaluator's cache policy is not `Disabled` (Classical and the NNUE families); the network evaluators use the exact-clock key. |
| Score reuse guard | `bucketed_score_reusable`, `transposition_score` | No score reuse at a clock of `TT_SCORE_REUSE_MAX_HALFMOVE` (88) or more; a mate or tablebase score is withheld when its distance exceeds what the fifty-move rule leaves. The stored move stays usable for ordering. |
| Cutoff | `negamax` | Needs `ply > 0`, no singular exclusion and a stored depth at least the requested depth. The PV flag is not consulted, so cutoffs also occur at PV nodes. A quiet table move that causes a beta cutoff is rewarded in the history tables. |
| Store | `negamax` | Stores the post-reduction depth, the bound derived from `alpha`/`beta`, and the was-PV bit. Skipped under singular exclusion and when the root list is restricted. |
| Estimate | `bound_aligned_tt_estimate` | A bound-consistent table score replaces the static evaluation in reverse futility and null move only; mate-range scores are ignored. |
| Generation | `begin_search_generation` | Advanced once per search. An evaluator that does not keep position-keyed state across roots also has the table, correction history and evaluation cache cleared. |
| Shared table reset | `clear_exclusive`, `clear_with_workers` | An idle pool with exclusive ownership invalidates scores and saved lines by changing the reset epoch. A sweep clears the metadata before an epoch is reused. Other holders require a locked clear. |
| Local table reset | `CompactLayout`, `clear_with_workers` | Compact tables use bits recoverable from the bucket index for the reset epoch. Small full-width tables still sweep on each nonempty clear. |

In the shared table the reset epoch and search generation each occupy 16 bits of the same
metadata word. A hit from an earlier search can still help within a game.
A hit from an earlier epoch is always ignored, even when deciding whether
to keep a deeper entry or counting occupied buckets for `hashfull`.

In the compact local table, the low index bits encode the corresponding
bits of `key ^ (key >> 32)`. The stored tag retains at least the upper
32 bits of `key ^ data`, so the index, tag and payload together identify
the entire key. The tag uses the recovered space for 16 generation bits
and a nonzero epoch. For example, a table with 2,097,152 buckets has five
epoch bits and sweeps on every 31st reset of a nonempty table. An empty
reset consumes no epoch.

## Pruning (`negamax`)

All of these are skipped when the node is in check or a singular verification
is excluding a move; "non-PV" means `pv_node` is false.

For each quiet move, the search checks futility first, including its
score update. It then tries late-move pruning. Only a move that survives
both tests can require an exchange calculation. The direct-check
exemption applies only to futility.

| Feature | Implementation | Parameters |
|---|---|---|
| Mate-distance pruning | `negamax` | Clamps alpha and beta to `-MATE + ply` and `MATE - ply - 1` at every node. |
| Reverse futility | `negamax` | `REVERSE_FUTILITY_MARGIN` 90, depth at most `REVERSE_FUTILITY_MAX_DEPTH` 4. Returns the estimate when `estimate - 90 * (depth - improving) >= beta` and a legal move exists. Non-PV, not `tt_pv`, `abs(beta)` below `MATE_THRESHOLD`. |
| Null move | `negamax`, `null_move_reduction` | Depth at least `NULL_MOVE_MIN_DEPTH` 3, estimate at least beta, the side owns a knight, bishop, rook or queen (`has_null_move_material`), no null move on the previous ply. Reduction `3 + depth / 4 + clamp((eval - beta) / 200, 0, 3)`. Accepted on a non-mate fail high. |
| Null-move verification | `requires_null_move_verification`, `verify_null_move` | From depth `NULL_MOVE_VERIFICATION_MIN_DEPTH` 16 the node is searched again at the reduced depth with window `(beta - 1, beta)` before the cutoff is trusted; null pruning is disabled in that subtree until `null_move_verification_min_ply`. |
| ProbCut | `probcut_trigger_allowed`, `probcut` | Depth at least `PROBCUT_MIN_DEPTH` 5, margin `PROBCUT_MARGIN` 135, reduction `PROBCUT_REDUCTION` 4. Tactical moves whose SEE reaches `probcut_beta - static_eval` are verified by quiescence and then a null-window search; success stores a lower bound and returns the shifted value. |
| Futility | `negamax` | Quiet moves at depth at most `FUTILITY_MAX_DEPTH` 3 are skipped when `static_eval + 112 * depth <= alpha` (`FUTILITY_MARGIN` 112). Not for killers, the first move, or a quiet that gives direct check (`STR-20261020-929`); late-move and quiet-exchange pruning still apply to that move. A pruned quiet raises a non-mate best score to `static_eval + 112 * depth`, so a node that fails low reports that bound rather than only the moves it searched (`STR-20261021-941`). |
| Late-move pruning | `negamax`, `late_move_prune_threshold` | Depth at most `LATE_MOVE_PRUNING_MAX_DEPTH` 5, threshold `3 + depth^2` moves searched, and only if the move's butterfly history is at most `depth^2` and the futility condition also holds. |
| Quiet SEE pruning | `negamax`, `quiet_exchange_eval` | Depth at most `QUIET_SEE_PRUNE_MAX_DEPTH` 8. A quiet move whose destination exchange is below `-10 * depth^2` (search material units) is skipped. |
| Losing-capture pruning | `main_search_losing_capture_pruning_allowed` | Depth 1 to 3, non-PV, `ply > 0`: captures with negative SEE (victim worth less than attacker) are skipped unless they give check. |

## Reductions and extensions

| Feature | Implementation | Rule |
|---|---|---|
| Late-move reductions | `lmr_reduction`, `late_move_reduction_for` | Base `round(0.75 + ln(depth) * ln(move_number) / 2.25)` with both inputs clamped to 63 and the result capped at `depth - 1`. Adjusted by −1 for PV or `tt_pv` nodes, −1 when butterfly history is at least `depth^2`, +1 when not improving, −1 or +1 when the continuation score is at least +4096 or at most −4096. Not applied when in check, to tactical moves, below depth 3 or until three siblings have been searched. A reduced move that beats alpha is re-searched at full depth. |
| Internal iterative reduction | `negamax` | At depth at least `IIR_MIN_DEPTH` 4 with no table move, depth drops by one. |
| Hindsight depth | `hindsight_depth_change` | If the parent reduced this node by 3 or more plies and the two static evaluations sum to at most 0, depth +1; if reduced by 2 or more, depth at least 2 and the sum is above 100, depth −1. |
| Singular extension | `singular_trigger_allowed`, `singular_verification_value` | Depth at least `SINGULAR_MIN_DEPTH` 8, table depth within `SINGULAR_TT_DEPTH_MARGIN` 3, lower-bound entry, non-mate score. Verification searches every other move to depth `(depth - 1) / 2` against `singular_beta = tt_score - 72 * depth / 64` (`SINGULAR_MARGIN` 72). If all fail low the table move is extended by two plies at a non-PV node and by one at a PV node (`STR-20261020-929`). |
| Multi-cut | `negamax` | If the verification itself reaches beta and is not a mate score, it is returned. |
| Check extension | `negamax` | One ply for any checking move at any depth. With a singular extension the edge is capped at two plies. |
| ttPv | `negamax` | `tt_pv = pv_node || entry.was_pv()`; it exempts the node from reverse futility, lowers its reductions and is stored back in the entry. |

There are no negative singular extensions and no other extensions (no
passed-pawn, recapture or one-reply extension).

## Move ordering

`score_moves` scores all legal moves before the first child can change
history. It selects the one-, two- and four-ply continuation rows once
per move list. A missing predecessor contributes a zero row. Each
eight-byte entry stores the move, its exchange result and
a signed sort key. The low 11 bits of the key break ties in generation order.

Janus encodes the table move once per list for 16-bit comparisons.
The code includes promotion choice. A missing move uses `NO_MOVE`,
which no legal move can encode. When scoring a quiet move, Janus selects
the mask of attacks by cheaper pieces once for the mover. It tests both
squares against that mask so a move between two attacked squares
earns the same zero adjustment as a move between two safe squares.

The main search uses `OrderedMove::best_first` to select the highest-scoring
move. The minimum key also gives its original slot, so a freshly
scored row needs only one integer minimum. If the row has been
reordered, Janus finds that key in its current slot instead.
A cutoff on the first move saves sorting the rest. If the search
continues, it sorts the remaining entries using their original scores. Quiescence and
ProbCut sort their shorter lists up front with `order_moves`.

| Class | Score |
|---|---|
| Table move | 1,000,000 |
| Capture with SEE at least 0 | 100,000 + victim value × 16 − mover value + promotion + capture history |
| Non-capture promotion | 80,000 + promoted piece value |
| First / second killer | 70,000 / 69,000 + quiet score |
| Quiet | butterfly history + 1-ply, 2-ply and 4-ply continuation history (the 4-ply table in ordering only, `STR-20261021-941`) + a lesser-threat term: a knight or bishop, rook or queen gains half, three quarters or all of the butterfly bound below for leaving a square a cheaper enemy piece attacks, and loses as much for entering one from safety (`STR-20261020-929`) |
| Capture with negative SEE | −20,000 + the capture terms |

## History and correction

| Table | Implementation | Rule |
|---|---|---|
| Butterfly | `update_history` | Indexed from-to, not coloured. Bonus `clamp(depth^2, 1, 2048)`, gravity bound `HISTORY_MAX` 16384. Rewarded on a quiet beta cutoff and a quiet table cutoff; there is no malus on tried quiets. |
| Continuation | `continuation_score`, `ordering_rows`, `update_continuation` | Quiet ordering reads the 1-ply, 2-ply and 4-ply piece-square tables. Reductions read the 1-ply and 2-ply sum (`STR-20261021-941`). The cutoff move is rewarded and the quiets tried before it are penalised. |
| Capture | `update_capture_history` | Piece × destination × victim. Bound `CAPTURE_HISTORY_MAX` 8192; the best capture is rewarded and other tried captures penalised. Ordering only. A Chess960 castle, encoded as the king landing on its own rook, is not a capture and has no cell here (`captured_piece` returns none). |
| Killers | `record_killer` | Two per ply from quiet beta cutoffs. |
| Correction history | `correction_keys`, `apply_correction`, `update_correction_history` | Three tables of `CORRECTION_ENTRIES` 16384 per side: pawn structure, White non-pawn placement, Black non-pawn placement. The static evaluation is adjusted by `sum / CORRECTION_GRAIN` (32); updates are `clamp(residual × 32 × depth / 4, ±256)` with limit `CORRECTION_LIMIT` 1024, written only for quiet best moves at non-mate scores with a consistent bound. |

Every search starts with empty butterfly, continuation, capture and killer
tables. Workers keep their buffers and clear only the continuation rows they
wrote during the previous search. Correction history, transposition entries
and cached evaluations can survive between moves of a game.

Each continuation table has 768 rows and 384 columns. A row records the
earlier mover's colour, piece type and destination. The distance fixes the
responding colour, so a column needs only a piece type and destination.
A null move switches sides and supplies no row. The three arrays together
use 1,728 KiB per worker.

## Exchanges, repetition and the fifty-move rule

- **Static exchange evaluation (SEE)** uses the least valuable attacker
  at each step. The search values are 100/300/300/500/900. Ties go to the
  lowest square index, and the simulation ignores pins. Either player may
  stop instead of recapturing. The best stopping score seen for the mover
  gives a lower bound and the opponent's gives an upper bound. When the
  bounds meet, further captures cannot change the result. Removing an
  attacker can reveal a slider along its line to the target. Janus updates
  just that family of rays and retains the other visible attackers. See
  `static_exchange_eval` and `exchange_after_move`.
- For quiet pruning, `QuietThreats` completes the attack maps from ordering
  with the enemy king and queens. If neither endpoint was attacked, the
  move is safe. When only the origin was attacked, moving away can uncover
  a slider, so Janus checks the destination again under the new occupancy.
  Away from the back ranks either player can stop after a capture. Losing
  the moving piece sets a lower bound. If a pawn can take it, winning back
  that pawn sets an upper bound. Back ranks need special care because a
  recapturing pawn could promote. Unresolved exchanges use a one-point
  window ending at the cutoff. A tie keeps the move.
- **Draws.** `is_search_draw` reports a draw at halfmove clock 100, for
  insufficient material, on the first repetition inside the search path and on
  the third occurrence counting game history. It is not applied at the root.
  Checkmate takes priority over a draw claim. Outside check, a draw
  needs no move list because stalemate scores zero too.
- **Stalemate before pruning.** Reverse futility and null-move pruning
  can run before normal move generation. Both check for a legal move
  before taking the shortcut. For example, White has an extra bishop in
  `k7/8/8/8/8/5p1p/5P1P/6BK w - - 0 1`, but the blocked pawns trap it
  and neither the king nor the pawns can move.
- **Stack limit.** At the last usable ply, both search entry points clear
  the old principal variation and resolve mate, stalemate and applicable
  draws before falling back to static evaluation. The child of a search-only
  null move still skips draw claims.
- **Contempt.** None.

## Tablebases

Syzygy support is active only when `SyzygyPath` is set. In the tree
(`tablebase_bound`) a WDL probe fires when the piece count is within both the
loaded tables and `SyzygyProbeLimit`, depth is at least `SyzygyProbeDepth`
(default 4), the halfmove clock is 0, no castling rights remain and
`ply > 0`. A verdict that closes the window returns immediately. At a PV node,
a win raises the lower bound and a loss caps the returned score. Search can
still resolve a forced mate. When WDL supplies the score, the transposition
table records its bound at depth + 6 without a best move. At the root
(`filter_root_moves` in [`syzygy/root.rs`](../crates/janus-engine/src/syzygy/root.rs))
single-PV searches keep only the moves sharing the best DTZ rank, falling back
to WDL; when DTZ proves the result, interior probing is switched off.
`Syzygy50MoveRule` (default on) widens the draw band.

## Parallel search

`Threads` above 1 starts Lazy SMP; the mechanism and the pool are described in
[ARCHITECTURE.md](ARCHITECTURE.md). The search-side pieces are:

- Worker 0 is authoritative. Helpers submit a `SearchRequest` with a positive
  `worker_index`, the same history and the same prepared root. Workers share
  only the transposition table during search. Node budgets are
  split exactly (`per_worker_limits` in `janus-uci`).
- Helper *i* skips depth *d* when `((d + HELPER_SKIP_PHASE[i-1]) /
  HELPER_SKIP_SIZE[i-1]) % 2 == 1`, so helpers desynchronise across
  iterations (`helper_skips_iteration`). Each worker has its own history,
  killer, correction and evaluation-cache state.
- Helpers watch a search-local stop token that the main worker raises when it
  returns, so they can never delay `bestmove`.

## Time management

| Item | Implementation | Rule |
|---|---|---|
| Soft budget | `clock_budget_millis` | `remaining / moves_to_go + 3/4 × increment`, never more than `remaining − CLOCK_RESERVE_MILLIS` (50 ms) or four fifths of `remaining` (`CLOCK_SPEND_FIFTHS`; binds only near a control or when the increment is about three quarters of the clock or more). `moves_to_go` is the GUI's nonzero `movestogo`, or `CLOCK_MOVES_TO_GO` (30) by default. |
| Hard budget | `clock_hard_budget_millis` | At least the soft budget and at most 4× it, `remaining / 4 + 3/4 × increment`, `remaining − 50 ms`, and four fifths of `remaining`, so `movestogo 1` keeps a fifth of the clock. |
| Overhead | `alpha_beta_limits` in `janus-uci` | `Move Overhead` (default 10 ms, at most 5000) comes off the hard budget, and off the soft budget up to a quarter of it. |
| Fixed time and nodes | `alpha_beta_limits` | `movetime` is a hard limit only; `infinite` and `ponder` have no budget; `go mate N` deepens until a completed iteration proves a mate in at most `N` moves (`SearchLimits::with_mate_moves`), with no depth cap of its own. |
| Stability scaling | `stability_budget_millis` | The soft budget is scaled by how many completed iterations kept the same best move: ×1.7 for 0, ×1.0 for 1, ×0.75 for 2 to 3, ×0.55 for 4 or more. |
| Single reply | `SINGLE_REPLY_SOFT_CAP_MILLIS` | Before stability scaling, cap the soft target at 50 ms only if the board has exactly one legal move. Count replies before `searchmoves` and tablebase filtering. |
| Hard checks | `enter_node` | The clock is read on every node for the first 512 (`STOP_CHECK_EVERY_NODE_UNTIL`), then on a schedule timed per batch: the first batch is 64 nodes (`CLOCK_POLL_FIRST_INTERVAL`), and each next one halves after a batch slower than 1,000 microseconds (`CLOCK_POLL_TARGET_MICROS`) and doubles, up to 1,024 (`STOP_CHECK_INTERVAL`), after one taking at most half that, so reads stay about a millisecond apart whatever a node costs; the stop token and node limit are checked on every node. |
| Ponder | `SearchClock`, `transition_ponderhit` | `go ponder` runs unbudgeted and holds `bestmove` until `stop` or `ponderhit`; `ponderhit` starts the live clock with the clock-derived budgets. |

There is no time extension on a fail low and no node-fraction scaling.
