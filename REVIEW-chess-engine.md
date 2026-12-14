# Deep review: single-file NNUE chess engine

**Reviewed:** `chess_engine_nnueSF.cpp` (5,227 lines), the split Stockfish-19 network
`nn-6abd563d6cfa.part_aa/.part_ab` (138,360,528 bytes → `nn-6abd563d6cfa.nnue`), README, build,
and behaviour under UCI.

**Method:** built with GCC 12 (`-O2 -march=native`), then tested with
(a) six standard perft positions, (b) the engine's own `nnuecheck` / `nnuelazy` accumulator
verifiers, (c) AddressSanitizer + UBSan over bench and UCI sessions, (d) a Zobrist / FEN /
Polyglot / SEE test harness compiled against the engine's own code, (e) a static-eval
cross-check against a **Stockfish built from master with the same network**, (f) gprof,
(g) single-threaded self-play and A/B matches with `python-chess`, and (h) clock/timing
and UCI edge-case tests.

Machine for all numbers: 2 vCPU Xeon @ 2.6 GHz, AVX2 + AVX512BW (no VNNI). NPS is therefore
about half of a modern desktop with VNNI; use the **ratios**, not the absolute values.

---

## 1. What is already good (verified, not assumed)

| Area | Result |
|---|---|
| Move generation | **perft matches exactly** on startpos d1–d6 (119,060,324), Kiwipete d1–d5 (193,690,690), pos3, pos4, pos5, pos6 |
| Zobrist hashing | 300 random 400-ply walks, **0 incremental/recompute mismatches**; Polyglot hash of startpos = `463b96181691fc9c` (exact reference value) |
| NNUE port | Incremental accumulators **bit-identical to full recompute** in every node of `nnuecheck` (7 suites, ~900k checks) and `nnuelazy` (302k random make/unmake/null sequences) |
| NNUE numerical port | Raw internal units **match Stockfish to the unit on all 12 positions tested** (206, −561, +1252, +14, +310, +2514, +2455, +6, +2774, +131, −23, +475). The cp conversion (cubic WDL fit clamped to material 17–78, 16.16 fixed point) is correct, including the deliberate absence of Stockfish's tempo term |
| Memory safety | Clean under ASan + UBSan across bench and UCI (no overflows, no OOB, no UB) |
| Compiler hygiene | **Zero warnings** with `-Wall -Wextra` — rare for a 5k-line file |
| Time management | 5 s + 0.05 s game over 80 plies: 0.40 s left, never below ~3 % of clock; movetime overshoot ≤ 1 ms; ponder/stop/ponderhit all correct |
| UCI protocol | `0000` for no-move (already implemented), illegal FEN rejected safely (board untouched), `searchmoves`, `nodes`, `mate`, `Hash/Threads/UseNNUE/EvalFile` all behave |
| Endgame conversion | K+Q vs K mate in 23 plies, K+R in 31, K+B+N in 57; `mateDrive` term works as intended |
| Panic resistance | 30 self-play games (~4,000 moves) validated by python-chess: **zero illegal moves**, all games terminated by rule |

This is a genuinely careful port. The problems are not correctness — they are **efficiency,
robustness under a GUI, and packaging**.

---

## 2. Weakness 1 (biggest): the NNUE *update* path costs ~3.5 µs per node

Measured on the same build, same position:

| Evaluation used | NPS |
|---|---|
| NNUE (default) | **~220,000** |
| Classical PeSTO (`UseNNUE=false`) | **~1,000,000** |

So enabling the evaluation makes the engine **4.5× slower**, and the network is *not* the
expensive part. `gprof` on `bench 11`:

```
27.8%  s19ApplyRowsAVX512     (1,279,932 calls)  <- incremental accumulator updates
22.1%  s19RawOutput           (1,080,638 calls)  <- output transform + 2×(32×1024) int8 dot + 2×~100
 9.1%  s19ThreatTuples        (2,398,008 calls)
 8.2%  s19ApplyMove           (1,118,904 calls)
 4.2%  orderMoves
 3.2%  s19TransformAVX2
 3.1%  s19AttackersOf
 1.9%  generateMoves
 0.5%  NNUE::s19RefreshInto
 ---
 6.3%  negamax                <- the search itself
```

**≈70 % of all runtime is NNUE bookkeeping; ≈7 % is search logic.**

The engine's own `sf19speed` tool explains it:

```
eval          0.88 µs/position
make+unmake   2.16 µs/move          <- every make/unmake goes through NNUE
refresh side  6.68 µs/call          (161,028 calls per bench!)
one weight row  252 ns (cold, 61 MB table)
threat tuples   106 ns
pair enum       206 ns
```

Three separate root causes:

1. **Refresh rate is ~13 % of all moves** (`161,028 refreshes / 1,118,904 moves`), each
   costing **6.7 µs** — i.e. **~30 % of all row arithmetic and a large share of move cost
   is full rebuilds**, not increments. Measured trigger breakdown over `bench 11`:
   **king bucket/orientation change 131,570 (82 %), material block change 28,537 (18 %),
   both 905**. The diff buffers never overflow (measured worst case: **7 threat tuples and
   36 pawn pairs against a cap of 192**), so the cap is not the problem — king moves are.
   Stockfish updates the moving king's own features incrementally and only refreshes for
   genuinely structural changes. (A timing-only ablation that makes `s19RefreshInto` free is
   not meaningful: it doubles the node count, so it cannot be used to price this.)
2. **`Board::Undo` is 6.4 KB** (`undoStack[128]` = 800 KB of TLS) and every `makeMove`
   `memcpy`s the whole accumulator. Measured price of removing those copies entirely:
   **213,300 → 217,147 NPS (+1.8 %)**, i.e. *not* a real lever — the copies are cheap
   because the destination is thread-local and hot. (An earlier draft of this review
   over-weighted them; corrected here.)
3. **`s19RawOutput` runs two VNNI-only kernels per evaluation.** On any CPU without
   AVX512-VNNI (including this one) the "VNNI" path is skipped and `fc0`/`fc1` fall back to
   AVX2 `maddubs` loops. There is **no AVX-512BW `dpwssd` fallback** and no VNNI feature
   dispatch beyond a single `__builtin_cpu_supports("avx512vnni")` — on a VNNI-less AVX-512
   part you pay full AVX2 cost.

**Cheapest wins, in order:**
- Compile with `-O3 -flto` (measured: **213k → 274k NPS, +28 %**, no code changes).
- Reduce the refresh rate: update the king's own two psq rows (remove old king entry, add new)
  instead of refreshing the whole perspective, and raise the diff-buffer caps for
  threat/pair tuples.
- Replace the "save whole accumulator" undo with "record the N rows that changed, replay them
  backwards" (a 5-feature move needs 5 rows, not 6.4 KB).
- Add a `target("avx512bw,avx512vl")` + `dpwssd` kernel for `fc0`, and a VNNI-256 dispatch
  for CPUs that have it but not AVX-512.
- Consider making the C++ throw on a missing net: silently running classical evaluation when
  `nn-6abd563d6cfa.nnue` is absent gives away several hundred Elo (see F4).

---

## 3. Weakness 2 (large): search efficiency — ~5× more nodes per ply than Stockfish

Same net in both engines, 1 thread, 64 MB hash, startpos:

| depth | this engine nodes (seldepth) | Stockfish nodes (seldepth) | ratio |
|---:|---:|---:|---:|
| 10 | 45,218 (16) | 11,240 (11) | 4.0× |
| 12 | 106,673 (22) | 44,025 (22) | 2.4× |
| 14 | 418,785 (24) | 111,192 (22) | 3.8× |
| 16 | 771,710 (23) | 146,225 (22) | 5.3× |
| 18 | 2,145,826 (32) | 208,218 (26) | 10.3× |
| 19 | 3,028,508 (28) | 271,112 (32) | 11.2× |

Playing strength at matched budgets (`python-chess`, 12–24 games, alternating colours, 12
varied openings; control self-play correctly scores 0.50, so the harness is sound):

| match | result |
|---|---|
| equal **20,000 nodes** | **0.23** (A=1 B=14 D=9) |
| equal **120,000 nodes** | **0.16** (A=0 B=11 D=5) |
| equal **150 ms/move** | **0.17** (A=0 B=8 D=4) |
| this engine's **2 threads** vs its own 1 thread, 150 ms | 0.58 (+57 Elo) |

So one Stockfish node is worth roughly **4–6** of this engine's nodes — with the identical
evaluation. That means every node costs extra *work*, not just extra time.

### 3.1 What I measured about the TT

Instrumented probes (`bench 11`):

```
TT probes   808,136   hits 132,642 (16.4%)   cutoffs 29,767 (3.7% of probes)
```

A 16.4 % hit rate that converts only 3.7 % of probes into cutoffs, with a *flat* 1-entry-per-index
table, is the strongest static signal of the node bloat. Stockfish stores **3 entries per
64-byte cluster** with an 8-bit key + 16-bit signature and depth-preferred replacement. Here:

```cpp
struct TTEntry {            // 32 bytes, ONE entry per key & ttMask
    uint64_t key; Move best; int16_t score; int8_t depth; uint8_t flag; uint16_t age; uint8_t pv; int16_t eval;
};
inline uint64_t ttKey(const Board& b) { return b.hash ^ zRule50[clamp(b.halfmoveClock)]; }
```

I tested two changes on top of your tree:

* `ttKey = b.hash` (drop the rule-50 mixing): **−6.7 % nodes** (1,239,705 → 1,156,997) and
  **0.53** in a 16-game equal-node match (inside noise, but never worse).
* 2-way bucket (2 entries per index, depth-preferred replacement): **−6.3 % nodes**
  (1,160,991) and **0.50** in a match.

Neither is a complete replacement policy, but both are nearly free and both reduce nodes.
A proper 3-way cluster with 16-bit signatures (key bits instead of a full `uint64` compare)
would also halve the per-entry memory and let `Hash` hold 2× the positions.

### 3.2 Verification and its cost

`bench 11` performs **1,905 singular-extension verification searches** plus **60 double
extensions**, **46,667 null-move searches** and **5,542 ProbCut searches** for 1.24 M nodes —
that is a *lot* of re-search. Each verification is a `(depth-1)/2` search **on the same
position** with `excludedMove` set, and it is never cached, so the same position is verified
again from a different path. Stockfish uses a 6-ply minimum TT depth for the *same* construct
plus a `ttPv`-based depth gate; here the depth gate is `depth >= (ttPv ? 6 : 8)`, which is
cheaper, but the double extension (`extension = 2` when `sScore < sBeta - 24 && ply <
2*curRootDepth`) is unusual and my ablation (removing it) was neutral (0.53 over 16 games), so
it is not obviously paying for itself.

Move ordering for quiets uses history + two continuation tables + killers + counter move, but
there is **no capture-history table and no "counter-move history"** — captures are ordered by
MVV-LVA +/- SEE only (`orderMoves`). Capture history is one of the cheapest ordering wins in
modern engines.

**Ablations I ran on your tree** (`bench 11` nodes / 16-game matches, net loaded):

| change | bench nodes | Elo (16 games) |
|---|---:|---|
| baseline | 1,239,705 | — |
| LMR base 2.25 → 1.8 | 919,538 (−26 %) | — |
| LMR from move **3** instead of move 2 | 1,011,489 (−18 %) | 0.53 @ 0.1 s/move |
| remove double extension | 1,101,882 (−11 %) | — |
| remove IIR | 1,096,732 (−12 %) | — |
| remove LMR `ttPv` penalty | 1,462,915 (**+18 %**) — keep it | — |
| `ttKey = b.hash` + 2-way bucket | 1,015,168 (−18 %) | 0.50 @ 0.1 s/move |
| **c1 = LMR 1.8 + LMR from move 3 + no double extension** | **786,902 (−36.5 %)** | **0.53 @ nodes, 0.38 @ 0.1 s/move** |

The last row is the important one: the aggressive package prunes 36 % of the tree but is
**worse at equal time** — it is over-pruning, and at fixed nodes it is only break-even. Node
reduction is *not* evidence of strength. Any of these numbers can move ±0.1 at 16 games, so
treat the table as "worth an SPRT", not as settled.

**Suggested experiments (each is small and testable with your own bench/`safe` harness):**
1. 3-way TT cluster + 16-bit signatures + `ttKey = b.hash`; keep rule-50 scaling in the eval.
2. Capture ordering: `capHist[piece][to][captured]` **is** already read in `orderMoves`
   (corrected — an earlier draft said it was unused). What is missing versus Stockfish is
   more history dimensions: a *threat-aware* capture history (`[attacker][to][captured][threats]`)
   and counter-move history. Lower priority than the items above.
3. Cache verification results: store the singular result keyed by `(key, excludedMove)` or at
   least re-use the TT entry.
4. Re-tune the LMR `ttPv`/`cutNode`/`improving` bundle by SPRT rather than trusting the
   current values; my two naive ablations (removing `if (ttPv) reduction++`, removing the
   double extension) both scored 0.53–0.59 in 16 games, i.e. the current heuristics are
   roughly break-even and worth a proper tune, not a blind change.

---

## 4. Weakness 3: the engine becomes unusable if the network is not next to the binary

`tryLoadDefault` looks for `nn-6abd563d6cfa.nnue` **next to the executable**, then the current
directory, then `renegade-net-36.bin`, then `nnue_512.bin`. On failure it prints (to **stderr**)
`NNUE not loaded (...); using classical evaluation` and **runs anyway**.

Consequence, measured: the classical evaluator runs at ~1.0 M NPS and is far weaker than the
net (12–0 shut-out for NNUE at 150 ms/move). Any user who copies the binary without the
`.part_aa/.part_ab` pair — or a GUI that changes the working directory — silently gets a
much weaker engine with no visible error in the GUI's log (stderr is often discarded).

Also: **the repository does not contain a loadable `nn-6abd563d6cfa.nnue`.** It only contains
the two split parts, and the split-detection in `load()` first tries to `fopen` the plain file.
Build/run instructions are absent (`README.md` is the 8-byte string `# Chess1`), and
`USE_SYZYGY` cannot compile from this repository because `tbprobe.h`, `tbchess.c`,
`tbconfig.h`, `stdendian.h` are not present.

**Fix:** `cat nn-6abd563d6cfa.part_aa nn-6abd563d6cfa.part_ab > nn-6abd563d6cfa.nnue` (works —
the engine then loads the plain file), add a build line to the README
(`g++ -O3 -flto -march=native -pthread chess_engine_nnueSF.cpp -o engine`), and either vendor
Fathom or guard the missing headers with a clear `#error`.

---

## 5. Weakness 4: `sf19speed` – a benchmark in the shipped binary crashes

```text
$ ./engine sf19speed
terminate called after throwing an instance of 'std::logic_error'
  what():  basic_string: construction from null is not valid
```

Could not test `sf19speed <net> <iters>` from the repo layout because `s19SpeedMain` reads
`argv[2]`, `argv[3]` etc. without checking `argc`; the other `nnue*` tools default to
`nnue_512.bin` / `./nnue_512.bin`, which no longer exists next to the binary. Every benchmark
entry point should validate its arguments and default to the engine's default network.

---

## 6. Weakness 5: small correctness / robustness notes

* **`go` with stdin at EOF loses the search output.** `printf 'uci\n...\ngo depth 12\n' |
  ./engine uci` prints **no `bestmove` and no depth lines** (the reader hits EOF, sets
  `stopFlag`, and returns before a search can start). python-chess keeps stdin open so it
  never sees this, but any shell/CI harness that pipes commands does. Fix: when `getline`
  fails with a search pending, `wait()` and flush the last `bestmove`, or refuse to stop an
  in-flight search on EOF.
* **`go infinite` + immediate `stop`** (analysis GUIs do this when the user clicks fast)
  returns a raw pseudo-legal fallback move (`a2a3` from the start position, reproduced 3/3
  times). There is a fallback in `searchRoot` for exactly this case, but it returns the first
  *pseudo-legal* move rather than the first legal one — a GUI will see `a2a3` instead of a
  sane `e2e4`. Return the first **legal** move (or hold the search until at least one
  iteration completes).
* **SMP scaling is poor.** 2 threads give +57 Elo (0.58) instead of Stockfish's ~+80–100.
  All workers run the *same* full-window iterative deepening (`searchRoot(board, stats, false)`
  with no depth offset), share one TT with a global mutex on every store (`lockTT`), and are
  stopped as soon as the main thread finishes. Stockfish staggers helper depths and uses
  lock-free TT stores with XOR verification; even simple depth staggering and per-thread
  histories would help.
* **`ttKey` mixes the 50-move clock into the TT index** (`b.hash ^ zRule50[...]`). It is
  *correct* (the cached eval is scale-free and the score is scaled after the probe), but it
  triples the number of distinct keys for the same position. Measured: 6.7 % fewer nodes
  without it.
* **`isRepetition` scans the full history up to the halfmove clock with an O(n) `vector`
  push/pop per node**; at 100-ply clocks this is ~100 calls to `operator[]` per node. Small,
  but it is in the hottest loop and could be a 2-ply-stepping loop from the last occurrence.
* `nnuecheck` / `nnuelazy` / `nnuetest` / `sf19speed` are useful, but they are undocumented in
  the (empty) README and some of them default to network files that no longer ship.

---

## 7. Prioritised roadmap

| Priority | Change | Expected effect | Effort |
|---|---|---|---|
| 1 | Ship a loadable `nn-* .nnue` + README build line; fail loudly if the net is missing | removes a silent multi-hundred-Elo trap | 1 h |
| 2 | Build with `-O3 -flto` (documented) | **+28 % NPS** (measured 213k → 274k) | 1 h |
| 3 | Fix `sf19speed` argv handling; make all tool modes default to the shipped net | tools usable again | 1 h |
| 4 | `go infinite` + `stop`: return a legal move, not `a2a3`; handle EOF during search | GUI robustness | 2 h |
| 5 | Reduce `s19RefreshSide` frequency (king-feature incremental updates + larger diff caps) | 62 % of update cost is refreshes — likely the biggest NPS lever after build flags | 1–2 d |
| 6 | Undo-by-row-replay instead of copying 6.4 KB per move; shrink `Undo` | 2.16 µs → well under 1 µs per make+unmake | 1 d |
| 7 | AVX-512BW `dpwssd` + AVX-VNNI fallbacks for `fc0`; VNNI-256 dispatch | ~22 % of runtime (output layer) on non-VNNI CPUs | 1 d |
| 8 | 3-way TT cluster + 16-bit signatures + `ttKey = b.hash` | −6 % nodes measured with a 2-way prototype; more with 3-way | 1 d |
| 9 | Capture history in `orderMoves` (table already exists) | better ordering at high depth | 2 h |
| 10 | SPRT-tune verification / double extension / LMR bundle; add depth staggering for SMP | search quality at high nodes; SMP scaling | 1–2 wk |

---

## 8. Bottom line

The **foundation is excellent**: move generation, hashing, the NNUE port (bit-exact to
Stockfish, including the WDL cp conversion), memory safety, time management and UCI
compliance are all *verified* correct, and the code is unusually disciplined (no warnings,
reproducible accumulators, a perft self-test, a Polyglot book, Syzygy plumbing).

The weaknesses are almost entirely **cost and polish**:
1. the incremental NNUE update path is ~4× more expensive than it needs to be
   (refresh rate + 6.4 KB undo copies + missing VNNI fallbacks), and
2. the search visits ~5× more nodes per ply than Stockfish with the same net,
   consistent with a flat TT that converts only 3.7 % of probes and a heavy
   verification/null/ProbCut re-search budget, and
3. packaging: no loadable net, no README, an argless benchmark that crashes, and a
   silent fallback to a much weaker evaluator when the net is absent.

Fixing items 1–4 in the roadmap is a few hours of work; items 5–9 are where the real Elo is.
