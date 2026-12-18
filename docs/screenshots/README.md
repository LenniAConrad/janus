# Terminal image provenance

[`janus-terminal.svg`](janus-terminal.svg) is a rendering of a real, bounded
Janus Classical session recorded on 28 October 2026. It is not a native terminal
screenshot. [`janus-terminal.txt`](janus-terminal.txt) preserves every command
and output line; `> ` marks stdin. The image shows the last fifteen rows of the
session through bestmove, as a terminal window scrolled to that point would:
the handshake (author, NNUE build-backend diagnostic and option declarations)
and the three `setoption` commands have scrolled out of view, and no marker
stands in for them. Every row is a transcript line, in order. The final `quit`
remains in the transcript only. The backend
diagnostic describes compiled NNUE support, not the evaluator used by this
search. Displayed commands and output are unchanged, with long `info` lines
wrapped before `nps` (continuation indented four spaces) and colours added.
The slim, untitled rounded window chrome is decorative; its neutral grey
background leaves commands terracotta (`#C08472`, the accent of the
[Janus symbol](../../assets/janus-official-logo.svg)), output light grey and the
final move warm white.
[`janus-terminal.png`](janus-terminal.png) is the accessible raster fallback;
the SVG is the editable text/vector source.

The capture used source `fc371acf66c88599163007821fd3ba412c15a3a4`, Rust
1.97.1, default features and the development build profile on Linux x86-64
with POPCNT. The SHA-256 of the executable was
`4c6403d59a2b696d74973c55be52c7a21e9024523549fe2f99216dee6fdb5c48`.
`janus --version` reported `Janus 2026-09-09-dev+fc371acf66c8`,
source commit `fc371acf66c8` and NNUE build backend `scalar`.
The actual UCI handshake reported exactly `id name Janus`.
This development capture is independent of the dated public release.

At that source commit, build with the pinned toolchain:

```sh
CARGO_PROFILE_DEV_DEBUG=0 cargo build --locked --offline -p janus-uci
```

The captured executable was a byte-for-byte copy of this build's `debug/janus`
under the configured `CARGO_TARGET_DIR`. No model was loaded. A bounded
controller sent `uci`, waited for `uciok`, selected `Threads=1`, `Hash=32` and
`Eval=Classical`, sent `isready` and waited for `readyok`. It then installed the
position, sent `eval` and received an explicit `evaluator Classical` response
before sending `go depth 4`.

Each response step had a 15-second deadline. The controller waited for
`bestmove` before `quit`; the process exited with status 0. Timing and NPS are
incidental output of this development run, not benchmark or strength evidence.
A rebuild or rerun need not reproduce the executable digest or timings.

The 65 kB PNG preview uses a 128-colour palette with transparency and is twice
the width of the 2.8 kB SVG.
The 760 × 432 excerpt keeps the original 16-pixel type and 24-pixel line spacing; shortening
the transcript reduces page height without shrinking the text. Both have
transparent rounded corners and were inspected on 2026-11-04 at desktop and
narrow widths in light and dark surroundings. The [plain-text transcript](janus-terminal.txt)
is readable on narrow screens. Every row of the preview comes from the
transcript. Animation is omitted under the owner's
page-loading priority. DejaVu Sans Mono renders the terminal text where it is
installed and no font file ships, so the SVG names Liberation Mono, Menlo,
Consolas, Courier New and the generic `monospace` family as fallbacks; without
a monospace face the columns would not line up.
The artwork and transcript use the repository's
[licence](../../LICENSE.txt). The centered README header shows the
[Janus symbol](../../assets/janus-official-logo.svg) alone. Its SVG is the editable
source and ships with source and binary packages;
[acknowledgements](../../ACKNOWLEDGEMENTS.md) remain intact.
