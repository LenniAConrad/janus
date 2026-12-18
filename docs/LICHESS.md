# Running Janus as a Lichess bot

[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) connects a UCI
engine to a Lichess BOT account. It talks to the engine through
[python-chess](https://python-chess.readthedocs.io/), so Janus needs no
Lichess-specific code. This page covers what is specific to Janus. For
installation, the API token and the account upgrade, follow lichess-bot's own
wiki.

**Status.** The command sequence lichess-bot sends was traced from its source
(lichess-bot `df7e730`, python-chess 1.11.2) and is replayed against a release
binary by `scripts/uci_lichess_flow.py`, which continuous integration runs on
Linux, macOS and Windows and which you can run on your own build (see
[Checking a build](#checking-a-build-before-a-bot-uses-it)). No games have been
played on Lichess with this configuration yet, so treat it as untested against
the live server.

## Setting up

1. Install lichess-bot and its Python environment
   ([How to install](https://github.com/lichess-bot-devs/lichess-bot/wiki/How-to-Install)).
2. Create an API token with the `bot:play` scope
   ([OAuth token](https://github.com/lichess-bot-devs/lichess-bot/wiki/How-to-create-a-Lichess-OAuth-token)).
3. Copy `config.yml.default` to `config.yml` and edit the engine section as
   below.
4. Upgrade the account with `python3 lichess-bot.py -u`. **This cannot be
   undone**, and Lichess only upgrades an account that has not played a game.
5. Run `python3 lichess-bot.py`.

## The engine section

```yaml
engine:
  dir: "/absolute/path/to/janus-directory/"  # the directory holding the binary
  name: "janus"                              # "janus.exe" on Windows
  working_dir: ""
  protocol: "uci"
  ponder: true
  uci_options:
    Threads: 1
    Hash: 256
    Move Overhead: 100
    # With a network (see NETWORKS.md); otherwise Janus plays Classical.
    # Eval File: "/absolute/path/to/nn-fcf986aea78a.nnue"
    # SyzygyPath: "/absolute/path/to/syzygy"
```

Pick the binary for your CPU tier as the release notes describe;
`janus --version` prints the binary's backend and the fastest tier the CPU
supports.

lichess-bot runs the engine from its own directory, not from the directory
holding `janus`, so give `Eval File` and `SyzygyPath` as absolute paths. A
network that does not load makes Janus refuse to search: it says why in an
`info string` and answers `bestmove 0000`, which is no move at all.

`uci_options` may only name options the binary advertises, and lichess-bot
refuses to start otherwise. Do **not** list `Ponder`, `MultiPV` or
`UCI_Chess960`: lichess-bot sets those itself. `UCI_ShowWDL` is already on by
default.

`Threads` and `Hash` are per game. lichess-bot starts a new engine process for
every game, so `challenge.concurrency: 2` runs two Janus processes, each with
its own threads and table.

## Time

Two allowances apply, and they add up:

- lichess-bot's top-level `move_overhead` (2,000 ms in its default
  configuration) is subtracted from the clock it reports to the engine, along
  with the time it spent receiving the opponent's move.
- Janus's `Move Overhead` (10 ms by default, 100 ms above) is reserved inside
  the engine from that reported clock.

Raise either if the bot flags. For the bot's first move of a game
lichess-bot sends `go movetime 10000` instead of the clocks; Janus takes its
`Move Overhead` out of that too.

With `ponder: true` the engine thinks on the opponent's time. After
`bestmove X ponder Y`, lichess-bot sends `go ponder` for the position after
`Y`. If the opponent plays `Y` it sends `ponderhit`, and Janus finishes the
move on the clocks it received with `go ponder`. Otherwise it sends `stop`,
discards the answer and starts a new search. A deeper reported line means
Janus names a ponder move more often; a `bestmove` without one simply skips
pondering for that move.

## Draws

lichess-bot itself never claims a threefold repetition or the fifty-move
rule, so the engine can be asked to move in a position that is already drawn
by rule. Janus searches such a position like any other and plays a move
(`JAN-UCI-006`).

A draw offer and acceptance depend on `draw_or_resign.offer_draw_enabled` and
the `info score` lines Janus prints with every iteration.

## Variants

Janus plays standard chess, Chess960 and games from a given position. To
accept Chess960, add `chess960` to `challenge.variants`; python-chess sets
`UCI_Chess960` and sends the position as a FEN. Janus does not play
crazyhouse, atomic or the other Lichess variants, so keep them out of the
list.

## Checking a build before a bot uses it

Give it the values from `uci_options` in `config.yml`:

```sh
python3 scripts/uci_lichess_flow.py --binary /absolute/path/to/janus \
    --threads 1 --hash 256 \
    --eval-file /absolute/path/to/nn-fcf986aea78a.nnue
```

It first applies those options the way lichess-bot does and reads the
engine's replies: a network that does not load fails the check with the
engine's own `info string`, before any game, instead of in a live game as
`bestmove 0000`. Leave `--eval-file` out for a bot that plays Classical.

It then plays short games in which the opponent alternately plays the
predicted reply (a `ponderhit`) and another move (a `stop`), starting from a
position that has occurred three times. It requires exactly one legal
`bestmove` per command, none while the engine ponders, and every answer inside
the game clock.
