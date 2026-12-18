# Acknowledgements

Janus owes a great deal to others' published work. This file is the one
complete list; the README links here.

- **[Stockfish](https://github.com/official-stockfish/Stockfish)**: the NNUE
  network formats Janus reads, the networks it plays with, and much of the
  search design Janus studies. The Stockfish networks are distributed by the
  Stockfish project under the GPL-3.0; Stockfish notes that they are trained on
  data from the Leela Chess Zero project, made available under the Open
  Database License. Janus's NNUE loaders and its Syzygy prober were written
  with Stockfish's source (`src/nnue/`, `src/syzygy/tbprobe.cpp`) as their
  reference, and follow its structure and naming. Stockfish is copyright the
  Stockfish developers (see its `AUTHORS` file), under the GPL-3.0 or later.
- **[ChessRTK](https://github.com/LenniAConrad/chess-rtk)**, the author's Java
  chess toolkit, also under the GPL-3.0: Janus began in July 2026 as a Rust
  extraction of its Java engine, its move generator is a direct translation of
  ChessRTK's move-generation code, and the `LC0J` and `BT4J` network formats
  come from it. Both projects have the same author and copyright
  holder, Lennart A. Conrad.
- **[Leela Chess Zero](https://github.com/LeelaChessZero/lc0)**: the network
  architectures behind the `CNN` and `BT4` evaluators.
- **[Reckless](https://github.com/codedeliveryservice/Reckless)**,
  **[Ethereal](https://github.com/AndyGrant/Ethereal)**,
  **[Berserk](https://github.com/jhonnold/berserk)** and other open-source
  engines, studied for their search mechanisms. An idea Janus adopts is
  re-implemented, never copied, and its source is recorded where it was
  adopted.
- **Syzygy tablebases** by Ronald de Man, whose format Janus reads with a
  safe-Rust prober modelled on Stockfish's (see above).
- **[Cute Chess](https://github.com/cutechess/cutechess)**: Janus's strength
  measurements are paired-opening matches played with it.
- The **[Chess Programming Wiki](https://www.chessprogramming.org)**.
