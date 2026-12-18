# Network files: which to download, how to check them, and their licences

Janus plays with its built-in `Classical` evaluator and needs no files. A
neural network makes it far stronger, but Janus distributes none: neither this
tree nor the release archives contain weights, and the engine never downloads
one. `scripts/fetch_network.sh` fetches a named network when you run it, checks the size and SHA-256 against the table below, and prints the
absolute path to give the engine as `Eval File`.

## Networks you can download

All three come from Stockfish's network server and are Stockfish's work,
distributed under GPL-3.0 (see [Licence and provenance](#licence-and-provenance)).

| File | Bytes | SHA-256 | Architecture | Licence |
|---|---:|---|---|---|
| `nn-fcf986aea78a.nnue` | 89,153,567 | `fcf986aea78a22de420ec0f0d1f4cf5b2b8497896aa678ff1e1bee5922fab113` | `SFNNv13 CURRENT/BIG`: FullThreats (60,720) + HalfKAv2_hm (22,528) → 1,024, L2 31, L3 32, 8 buckets | GPL-3.0 |
| `nn-1a298aa575a0.nnue` | 98,511,183 | `1a298aa575a085434d29027978dc36867fe9c5bcea9376654b7a8eba1e52dfc2` | **Stockfish 19**: FullThreats (59,808) + PP_3Wide (4,560) + HalfKAv2_hm (22,528) = 86,896 → 1,024, L2 32, L3 32, 8 buckets. Stream `0x6a448afa`; `Eval=SF19NNUE`. | GPL-3.0 |
| `nn-37f18f62d772-small.nnue` | 3,519,630 | `37f18f62d772f3107e1d6aaca3898c130c3c86f2ab63e6555fbbca20635a899d` | Stockfish 17/18-era small net: HalfKAv2_hm (22,528) → 128, L2 15, L3 32, 8 buckets; `Eval=SMALLNNUE`. | GPL-3.0 |

| Network | `Eval` option | When to use it |
|---|---|---|
| `nn-fcf986aea78a.nnue` | `UpstreamNNUE` | The network the README recommends |
| `nn-1a298aa575a0.nnue` | `SF19NNUE` | Stockfish 19's network, which has its own loader and is larger |
| `nn-37f18f62d772-small.nnue` | `SMALLNNUE` | Stockfish's small 3.5 MB network; not the recommended one |

Fetch and use one:

```bash
bash scripts/fetch_network.sh nn-fcf986aea78a.nnue ~/janus-networks
```

then set `Eval File` to the printed absolute path and `Eval` to the value in the
table. A relative `Eval File` resolves against the engine's working directory,
which a GUI chooses, so use an absolute path. Janus never finds or loads a
network on its own.

Fetching by hand is equally valid. Download the file, then compare its size and
digest with the table; the first twelve hex digits in a file name are only an
abbreviation, and a successful load does not replace the comparison:

```bash
sha256sum /absolute/path/to/nn-fcf986aea78a.nnue        # Linux
shasum -a 256 /absolute/path/to/nn-fcf986aea78a.nnue    # macOS
stat -c '%s bytes' /absolute/path/to/nn-fcf986aea78a.nnue
```

```powershell
(Get-FileHash nn-fcf986aea78a.nnue -Algorithm SHA256).Hash   # Windows
```

The loaders check a file's architecture, not its identity: `UpstreamNNUE`
accepts one fixed `SFNNv13 CURRENT/BIG` architecture, `SF19NNUE` the
Stockfish 19 architecture, and `SMALLNNUE` Stockfish's small architecture. A
different network of the right architecture loads without complaint. What the
engine does instead is report the digest: after loading one of these three
families it prints

```text
info string Eval File sha256 <64 hex digits>
```

so the comparison with the table can be made from the GUI's engine log, and
when the file name has Stockfish's `nn-<12 hex digits>` form and those digits
are not the start of the digest, it adds

```text
info string warning: Eval File is named for sha256 <12 digits>, but its sha256 begins <12 digits>: the file is damaged or is not the network its name says
```

The network still loads; the comparison is yours to make. Hashing adds under a
second to loading the 89 MB network: 0.6 s was measured on a heavily loaded
machine.

## Licence and provenance

Stockfish and its networks are distributed under the GNU General Public License
version 3. Stockfish additionally records that its networks are trained on data
from the Leela Chess Zero project, made available under the Open Database
License; that applies to the training data, not to the network files, and is
reproduced here because Stockfish's own acknowledgement does.

`nn-fcf986aea78a.nnue` became Stockfish's main network in Stockfish commit
`5095cd16c97e7596f2d2a02eb05ed8e030af991f`, "Update main network to
nn-fcf986aea78a.nnue" (pull request #6790, authored 2026-04-30, merged
2026-05-04), after fishtest STC and LTC SPRTs (tests `69ef80071e5788938e86a302`
and `69f046ba1e5788938e86a42f`). Commit `dd321af5dfc0` replaced it with
`nn-83a0d6daf7e5.nnue` on 2026-05-10, so no Stockfish release ships it. Fishtest
serves it at `https://tests.stockfishchess.org/api/nn/nn-fcf986aea78a.nnue`;
downloaded on 2026-10-04 it was 89,153,567 bytes with the SHA-256 in the table.

CNN requires `--features cnn` and BT4 requires `--features bt4` (or `gpu`).
The CNN and BT4 model scope is described in the README's *Evaluation and model
scope* section; this page assigns those models no digest or licence.
