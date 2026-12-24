# Classical evaluation

Janus uses `Eval=Classical` by default when no network is loaded. It needs no
external files. This page describes how [`classical.rs`](../crates/janus-engine/src/classical.rs)
combines its terms and where their weights came from. See
[ARCHITECTURE.md](ARCHITECTURE.md) for the evaluator interface.

All values are centipawns before the final scale below. A pair `(mg, eg)` is
tapered by game phase. Values are quoted as written in the source; the source
is the authority if they ever disagree with this page.

## Pipeline

`Classical::breakdown` builds a `ClassicalBreakdown` of eleven White-relative
groups (`material`, `piece_square`, `pawns`, `bishops`, `rooks`, `kings`,
`mobility`, `activity`, `threats`, `king_pressure`, `tempo`), and
`evaluate_position` turns it into a side-to-move score.

1. `breakdown_prefix` counts material, builds the attack maps and scores
   placement, bishop pairs, rook files, king shelter and tempo. It returns
   the maps and both pawn-file masks alongside those scores.
2. `evaluate_terms` reuses the maps and masks to score pawn structure,
   mobility, activity, threats and king pressure. The released evaluator adds
   the connected-pawn bonus to `pawns` and king proximity to pawn files to
   `kings`.
3. `finalize_classical_white_score` applies opposite-coloured bishop scaling,
   negates for Black to move, multiplies by `SEARCH_SCORE_SCALE_PERCENT` (105)
   divided by 100 and clamps to ±100,000. A pawn is 99 internally and about
   104 in search units.

## Tapering

`game_phase` counts non-pawn material for both colours: knight and bishop 1,
rook 2, queen 4, capped at `MAX_PHASE` 24. A tapered term is
`(mg * phase + eg * (24 - phase)) / 24`. The helpers differ only in rounding:
`tapered_piece_square` truncates per piece, `tapered_score` and `mobility_term`
round half away from zero, and the king shelter terms truncate.

## Term groups

### Material and placement

The [attack scan](../crates/janus-engine/src/classical/attack_maps.rs)
scores [placement](../crates/janus-engine/src/classical/piece_square.rs)
once for each knight, bishop, rook and queen, including trapped pieces
with no moves. Janus reads each king's cached square directly. Pawns have
a separate placement loop because the attack scan handles their attacks
as a group. These rules also apply when extracting tuning coefficients.

- **Material** (`MATERIAL`): pawn 99, knight 359, bishop 388, rook 608, queen
  1221. Not tapered.
- **Piece-square** (`piece_square_pair`, `PIECE_SQUARE`) uses a compile-time
  table of 25 material phases × 6 piece kinds × 64 squares. Each score includes
  the fitted delta (6 kinds × 32 folded squares × 2 endpoints)
  before truncation. Black uses the same table with ranks reversed. The delta
  mirrors files e to h onto a to d. Knights lose 24 on a corner and 10 on an
  edge in the middlegame.
- **Bishop pair** (`pair_bonus`): +41 for two or more bishops.
- **Rooks on files** (`rook_files`): +22 on an open file (no pawns of either
  colour), +11 on a semi-open file (no own pawn, an enemy pawn present).

### Pawn structure (`score_pawns`)

- Doubled pawns cost 12 per extra pawn (`DOUBLED_PAWN_PENALTY`). Subtracting
  occupied files from the pawn count gives the number of extra pawns. Every
  pawn without a friendly pawn on either neighbouring file costs another 12.
  Rook scoring shares the same occupied-file masks.
- Passed pawns `6 + 5 * advance^2` (`PASSED_PAWN_QUADRATIC`), halved if the
  front square is occupied.
- Passed-pawn realization (`passed_pawn_realization`), from the fourth rank on:
  own king nearer the front square is rewarded and the enemy king's distance
  penalised, scaled by how far advanced the pawn is, plus a small outside-file
  term.
- Connected pawns (`connected_pawn_term`, `CONNECTED_PAWN_BONUS`) earn a
  bonus for standing abreast or having pawn support. It ranges from (6, 3)
  on the second rank to (65, 62) on the seventh. Each relative rank uses
  the difference in pawn counts times the rounded bonus for one pawn.
- King-to-pawn-file proximity (`king_pawn_file_proximity_term`) measures
  each king's distance to the nearest file with a pawn of either colour.
  A table covers all 256 file masks and eight king files. The difference
  is weighted (7, 2) and clamped to ±96.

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
repetition key, with 2^20 buckets (8 MiB) by default. The count shrinks with
high thread counts down to 2^16. Classical reports the `PersistentPosition`
cache policy and keeps these scores across roots.

At 2^18 buckets and above, each eight-byte entry stores the upper 46 key
bits and the clamped score. The index supplies the low 18 bits of
`key ^ (key >> 32)`. Once the upper key bits match, those index bits
also establish equality of the remaining key bits. The score is biased
so an empty word is distinct from a zero score, even for key zero.
Smaller caches use 16-byte entries with the full key and an occupancy flag.

Correction history, which adjusts the
evaluation using pawn and non-pawn placement, lives in the search and is
described in [SEARCH.md](SEARCH.md).

Classical computes every term before returning a score. The search uses
`Evaluator::evaluate` or the incremental `SearchEvaluator::evaluate_at`
at the current ply. Both return exact scores independent of the search window.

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
