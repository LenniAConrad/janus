# Classical evaluation

The hand-crafted evaluator (`Eval=Classical`, the default when no network is
loaded). It needs no file and is dependency-free. This page lists every term
group in [`classical.rs`](../crates/janus-engine/src/classical.rs) and its
child modules `classical/{geometry,pawns,king,pieces}.rs`, how the terms are
combined, and where the numbers came from. The trait it implements is
described in [ARCHITECTURE.md](ARCHITECTURE.md).

All values are centipawns before the final scale below. A pair `(mg, eg)` is
tapered by game phase. Values are quoted as written in the source; the source
is the authority if they ever disagree with this page.

## Pipeline

`Classical::breakdown` builds a `ClassicalBreakdown` of eleven White-relative
groups (`material`, `piece_square`, `pawns`, `bishops`, `rooks`, `kings`,
`mobility`, `activity`, `threats`, `king_pressure`, `tempo`), and
`evaluate_position` turns it into a side-to-move score:

1. `breakdown_lazily` scans the position once: material and piece-square,
   bishop pair, rook files, king shelter, tempo, attack maps, pawn structure,
   mobility, activity, threats, king pressure.
2. `finalize_classical_white_score` applies the draw scalings and
   `side_to_move_score` negates for Black, multiplies by
   `SEARCH_SCORE_SCALE_PERCENT` (105) and clamps to ±100,000.

The released path always uses the rich attack state
(`RELEASE_RICH_ATTACK_STATE`), the king-danger pressure term, and two small
promoted deltas added after the scan (connected pawns into `pawns`, king to
pawn file into `kings`). A pawn is 99 internally and about 104 in search units.

## Tapering

`game_phase` counts non-pawn material for both colours: knight and bishop 1,
rook 2, queen 4, capped at `MAX_PHASE` 24. A tapered term is
`(mg * phase + eg * (24 - phase)) / 24`. The helpers differ only in rounding:
`tapered_piece_square` truncates per piece, `tapered_score` and `mobility_term`
round half away from zero, and the king shelter terms truncate.

## Term groups

### Material and placement

- **Material** (`MATERIAL`): pawn 99, knight 359, bishop 388, rook 608, queen
  1221. Not tapered.
- **Piece-square** (`piece_square_pair`, `PIECE_SQUARE`): a compile-time table
  of 2 × 6 × 64 `(mg, eg)` values built from a centrality/advancement formula
  per piece kind plus a fitted delta (`PLACEMENT_DELTA`, 6 kinds × 32 folded
  squares × 2 phases = 384 integers; files e to h mirror onto a to d). Knights
  lose 24 on a corner and 10 on an edge in the middlegame.
- **Bishop pair** (`pair_bonus`): +41 for two or more bishops.
- **Rooks on files** (`rook_files`): +22 on an open file (no pawns of either
  colour), +11 on a semi-open file (no own pawn, an enemy pawn present).

### Pawn structure (`pawn_structure_with_observer`)

- Doubled pawns −12 per extra pawn (`DOUBLED_PAWN_PENALTY`); isolated −12 per
  pawn.
- Passed pawns `6 + 5 * advance^2` (`PASSED_PAWN_QUADRATIC`), halved if the
  front square is occupied.
- Passed-pawn realization (`passed_pawn_realization`), from the fourth rank on:
  own king nearer the front square is rewarded and the enemy king's distance
  penalised, scaled by how far advanced the pawn is, plus a small outside-file
  term.
- Connected pawns (`connected_pawn_term`, `CONNECTED_PAWN_BONUS`): phalanx or
  supported pawns by relative rank, from (6, 3) on the second to (65, 62) on
  the seventh.
- King-to-pawn-file proximity (`king_pawn_file_proximity_term`): the difference
  in each king's file distance to the nearest pawn file, weighted (7, 2) and
  clamped to ±96.

### King (`king_term`, `side_king_pressure`)

- **Shelter**: +29 (fading with phase) for a castled king on c or g, and +10
  (fading) per king-adjacent file holding a pawn one to three ranks ahead.
- **Pressure** (`king_danger_features`, `king_danger_candidate_pressure`):
  attacker weights per piece kind (`KING_ATTACK_WEIGHT`: knight 11, bishop 6,
  rook 12, queen 20), attackers squared, attacked ring squares, weak king-zone
  squares, flank attack and defence, a pawnless-flank bonus, +35 when in check.
  Halved with a single attacker, ×55% without a queen, scaled by phase. A
  safe-check correction (weights 156/89/189/9 for knight, bishop, rook, queen,
  with shelter terms) is added when a safe check exists, and the total is
  clamped to ±1500.

### Mobility (`mobility_scores`, `mobility_term`)

Counts destinations on the safe area (not own pieces, not the enemy king, not
attacked by an enemy pawn) and looks the count up in per-piece `(mg, eg)`
tables of 9 (knight), 14 (bishop), 15 (rook) and 28 (queen) entries, clamping
to the last entry.

### Activity (`piece_activity`)

- Knight and bishop outposts (pawn-supported, ranks four to six, not
  attackable by a pawn): knight (28, 13), bishop (15, 8); smaller bonuses for
  attacking an outpost square. Minor behind an own pawn, and distance to the
  own king.
- Bishop: bad-bishop penalty from own pawns on its colour at low mobility, and
  a long-diagonal bonus.
- Rook: queen on its file, seventh rank with enemy pieces (19, 26), trapped
  rook penalty (−10 with castling rights, −16 without).
- Queen: bonus on the fifth rank or further when not attacked by a pawn.

### Threats (`side_threats`, `rich_threat_term`)

Minor and rook attacks on targets of each kind, hanging pieces (22, 25), safe
pawn attacks on non-pawns (45, 30), pawn-push threats (13, 7), restricted
squares, and knight or slider pressure on the queen. The queen terms fire only
when the opponent has exactly one queen.

### Tempo and drawishness

- **Tempo** `TEMPO` ±12 for the side to move.
- **Opposite-coloured bishops** (`opposite_colored_bishop_scale_percent`):
  with exactly one bishop each on opposite colours and no other pieces, the
  whole score is scaled by `10 + 40 * max(0, pawn difference - 1)` percent,
  capped at 100.
- There is no special endgame knowledge (no KPK, KRK or wrong-bishop code).
  Insufficient material is detected by the search
  (`Position::is_insufficient_material`), not here.

## Caching

`Classical` itself has **no pawn hash or other cache**. A pawn-key cache was
built and measured at a 0.9990 throughput ratio, so it was not kept. The only
cache is the search's static-evaluation cache in `alpha_beta/storage.rs`
(`EvaluationCache`): per worker, direct-mapped, keyed by the clock-free
repetition key, 2^20 16-byte entries (16 MiB) shrinking with high thread counts
down to 2^16, and kept across roots because Classical reports the
`PersistentPosition` cache policy. Correction history, which adjusts the
evaluation using pawn and non-pawn placement, lives in the search and is
described in [SEARCH.md](SEARCH.md).

Classical computes every term before returning a score. The public
`SearchEvaluator::evaluate_windowed` method also returns the exact
Classical score for every window.

## Inspecting an evaluation

- UCI `eval` prints `info string eval <score> raw <raw> evaluator <name>`;
  it does not print the breakdown.

## Tuning and provenance

What the repository records about where the numbers came from:

- The first Texel refit moved material to roughly 98/357/382/585/1211 and
  measured +60 Elo (SPRT, Classical lane). The current material row
  (99/359/388/608/1221) comes from a later fit; **the run that produced it is
  not recorded in the repository.**
- The 384 placement deltas were fitted on played games.
- The passed-pawn realization weights were fitted by direct search on played-game
  score, and the king-to-pawn-file pair on the unsealed development trace.
  The connected-pawn ramp and the king-danger constants are Janus's own.
- Texel-style regression, distillation from another engine's trace, and SPSA
  on the full weight set were each tried as objectives and falsified: held-out
  loss did not predict Elo, so another bulk refit needs a new objective.

- The rich attack-state tables and attacker weights follow the sibling
  ChessRTK evaluator; its source is not in this repository, so that lineage is
  not verifiable here.

## Present in the code but not in the release

These are implemented and unreachable (or null-valued) in the shipped
evaluator; they are listed so they are not mistaken for features.

- Absolute-pin and king-line exposure terms (both `(0, 0)`), shuffle damping
  and pawnless scaling (both 100%).
- Rejected candidate terms behind research constructors or const-generic
  flavours: pawn-count material, backward pawns, bad-bishop-pawn product,
  space, evaluation-scale variants, the compact (non-rich) attack state, and
  the pre-promotion king-pressure formula.
- The classical quiet-move ordering prior is implemented, but the search sets
  its weight to 0 (`quiet_order_prior_percent`).
