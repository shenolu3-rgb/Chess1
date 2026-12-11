# Code review — `chess_engine_nnue.cpp`

**Scope:** `chess_engine_nnue.cpp` (3,192 lines), `renegade-net-36.bin` (34.5 MB), repo as of `6aa4c3d`.
**Method:** read the full source; built and ran the engine's own self-tests; independent perft suite;
NNUE incremental-vs-full differential tests; ASan+UBSan; 4.5k-search self-play legality harness;
microbenchmarks for the hot paths; UCI protocol probes.

**Verdict:** this is a genuinely good engine. Move generation is verified end-to-end (every
standard perft suite matches at depth 5–6), the NNUE adapter is exact, and the search is well
above hobby level (singular extensions, ProbCut, correction history, capture history, LMR, lazy
accumulator updates). I found **no correctness bug** in movegen, hashing, NNUE, or mate/draw
scoring.

## 0. Status — fixed in this branch

All findings below have been addressed, and every change was verified against the engine's own
regression gate (**`bench 12` must still report 2,378,871 nodes** — it does, bit-for-bit, so no
search behaviour changed).

| # | Status | What changed | Evidence |
|---|--------|--------------|----------|
| H1 | **Fixed** | `rowAdd`/`rowSub`/`rowSubAdd`/`rowSub2Add` helpers with explicit SSE2/NEON and `__restrict`, used by both network paths | `bench 11`: **108k → 283k nps at `-O2`** (2.5×); `-O3` unchanged. Node counts identical |
| H2 | **Fixed** | `Undo` moved to a per-ply `undoStack[MAXPLY+4]` | `negamax` frame **10,320 → 3,872 B**, `quiescence` **9,744 → 3,296 B**; worst case **2.5 MB → 0.87 MB**; Windows `/STACK` note added |
| M1 | **Fixed** | Runtime-sized TT + `Hash` option; `Ponder` advertised; `seldepth`, `hashfull`, full PV | `option name Hash type spin default 96 min 1 max 4096`; 12-move PVs printed |
| M2 | **Fixed** | Unchecked `parseFen` call sites guarded; contract documented | `-Wall -Wextra -Wshadow` now clean, ASan/UBSan clean |
| M3 | **Fixed** | `~LazyNN` clears `nnPend.valid` | one line; ASan clean across search + ponder sessions |
| L1 | **Fixed** | Real upstream `LICENSE-Renegade.txt`, real README, `Makefile`, `.gitignore` | file list |
| L2 | Partly | Shadowed variable renamed, `searchAge` reset in `ucinewgame`, book looks next to the executable first | warnings clean |
| P1 | **Fixed** | Evaluation hot path: king/phase bucket now read from bitboards (was a 64-square mailbox scan on every eval) and the output-layer dot product runs on AVX2 via a runtime-dispatched `target("avx2")` function, so no build flag is needed | `bench 12` median nps **383k → 428k (+11.9%)**, node counts identical on all 12 positions. Control build with the AVX2 kernel disabled: 390k, so ~10 points are the AVX2 kernel and ~2 the removed mailbox scan |

Re-verified after the changes: all perft suites, `nnuelazy` (302,492 moves, 0 mismatches),
`nnuecheck` (all positions), 4,514 searches over 30 random games with 0 illegal moves, and
ASan+UBSan over bench, a 12-ply search, and a ponder/`ponderhit`/`stop` session.

The remaining findings are deliberate non-changes (documented below): the duplicated movegen in
`quiescence` measured as noise, and the en-passant `Board` copy is a cold path I chose not to
re-plumb because it touches hash semantics.

The two things worth acting on were both *outside* the chess logic:

| # | Severity | Finding |
|---|----------|---------|
| H1 | **High (perf)** | Building at `-O2` (the natural default) makes the engine **2.7× slower** than `-O3`, because the hottest NNUE loop is not vectorized. |
| H2 | **High (portability)** | Worst-case search stack is **~2.5 MB**; a `std::thread` with the Windows default 1 MB stack will overflow. |
| M1 | Medium (UCI) | Only 2–3 UCI options; no `Hash`, `Threads`, `MultiPV`, `Ponder`; 1-move PV; no `seldepth`/`hashfull`/`tbhits`. |
| M2 | Medium (robustness) | `parseFen()` leaves the board **untouched on failure**; unchecked callers then evaluate uninitialized memory (I reproduced a segfault this way). |
| M3 | Medium (latent UB) | `LazyNN`'s destructor leaves `nnPend.valid == true` pointing at an expired stack `Undo`. Not armed by the current search path, but it is a landmine. |
| L1 | Low (repo) | `LICENSE-Renegade.txt` is referenced but absent; README is one line; no build script; `nnuetest` needs a vector file that isn't shipped. |
| L2 | Low | Small nits, listed at the end. |

---

## 1. What I verified (and how)

Everything below was actually executed against the checked-in sources.

| Check | Result |
|---|---|
| Build `g++ -O2 -std=c++17 -march=native -pthread` | clean, 0 warnings |
| Build `-Wall -Wextra -Wshadow` | 1 warning (shadow at line 2595) |
| Perft startpos d6 | 119,060,324 ✓ |
| Perft kiwipete d5 | 193,690,690 ✓ |
| Perft pos3 d6 / pos4 d5 / pos4-mirrored d5 | 11,030,083 / 15,833,292 / 15,833,292 ✓ |
| Perft pos5 d5 / pos6 d5 | 89,941,194 / 164,075,551 ✓ |
| Perft promotion-heavy d5, castling d4, EP-pin position | 3,605,103 / 1,274,206 / 8,288 ✓ (28–30 Mnps) |
| `./engine nnuelazy` | 302,492 moves, 34,527 nulls, 140,644 checks, **0 mismatches** |
| `./engine nnuecheck <net> 2` | all 7 positions PASS (incremental == full recompute at every make *and* unmake) |
| ASan + UBSan: `nnuecheck`, `nnuelazy`, `bench 6`, UCI session with castling/EP/50-move | **no findings** |
| 30 random games, 4,514 searches (`depth≤8`, 1,500 nodes) | every returned bestmove legal |
| KQK / KQK-black / KRK / KPvK | +794 / −793 (symmetric) / +420 / +854 |
| K vs K, KB vs K | 0 instantly; KBNK +140 |
| Mate in 1 / mate in 2 | found at depth 1 / depth 5 (`mate 3`) |
| KQK with `halfmoveClock=99` | correctly scored **0** (the 50-move rule kills the win) |
| `go movetime`, `movestogo 1`, `go infinite`+`stop`, `wtime 1`, 5× rapid `go` | all honoured, always emits a `bestmove` |
| Determinism: `bench 12` node count | **2,378,871 identical** at `-O2` and `-O3` (no UB manifesting) |
| Net file layout | weights start at offset 0 (the impossible "pawn on rank 1" feature rows are all zero); the trailing 48 bytes are the ASCII tag `"bullet"`×8, correctly ignored |
| Footprint | 136 MB RSS (96 MB TT + 34 MB net) |

The NNUE file-layout check is worth highlighting: the loader accepts the file purely by exact
byte size and reads straight from offset 0, so it would be silently wrong if the trainer had
written a header. It did not — row 0..7 of bucket 0 (own pawn on a1..h1, impossible squares)
are exactly zero and rows 8..15 (rank 2) are non-zero. The adapter is aligned correctly.

---

## 2. Findings

### H1 — `-O2` costs 2.7× NPS; the NNUE update loop is the reason  *(fixed)*

The repo has no build script, so the flags are whatever the builder picks. At the common default
(`-O2`) the engine runs at roughly a third of its capable speed. Interleaved, same-session
`bench 10`, three runs each:

```
-O2:  5.25 s / 5.24 s / 6.01 s     (~100k nps)
-O3:  1.89 s / 1.97 s / 2.22 s     (~270k nps)
```

Node counts are identical (`bench 12` → 2,378,871 in both builds), so this is pure speed,
worth roughly 1.5 plies — typically 50–100 Elo.

**Root cause.** The 512-net path has an SSE2 dot product (`rDotSSE2`, line 476) and the output
layer uses it, but the *accumulator update* is plain scalar C++:

* `rUpdate` line 458 — `b.nnAcc[p][i] = (int16_t)(b.nnAcc[p][i] - w1[i] - (w2?w2[i]:0) + wa[i]);`
* `rPiece` line 452, `rRefreshSide` line 444, `applyUpdate` line 560 (non-NEON branch)

GCC must assume `int16_t* a` may alias the `int16_t*` weight rows, so at `-O2` it does **not**
vectorize, and each element becomes 3 loads + 3 adds + a truncating store. Isolated measurement
of one 2×1600 int16 update:

```
scalar   (what ships at -O2)      1739 ns
SSE2     (same maths)              124 ns      <- 14x faster
```

A `flush()` happens about once per node (one 6.4 KB `memcpy` + one `applyUpdate`), so this loop
dominates the node budget — it explains the whole 2.7× gap.

**Fixes, in order of preference:**

1. **Build with `-O3`** — free, and verified to change nothing but speed. `-O2 -ftree-vectorize`
   is equivalent if you want to keep the `-O2` policy.
2. **Make the win flag-independent** by helping the compiler on the 5 loops, e.g.

   ```cpp
   int16_t* __restrict a = b.nnAcc[p];
   const int16_t* __restrict w1 = rWeight(...);
   ```

   With `__restrict` alone, `-O2` recovers to ~190k nps; `-O2 -ftree-vectorize` to ~456k.
   (GCC/Clang/MSVC all accept `__restrict`; or write the SSE2 loop explicitly, as `rDotSSE2`
   already does, and add a NEON twin next to the existing output-layer NEON code.)

Either way, keep the `bench` node count as a regression gate — it is identical across builds.

### H2 — ~2.5 MB of stack vs. 1 MB on Windows  *(fixed)*

`gcc -fstack-usage` on the real build:

| function | frame |
|---|---|
| `negamax` | **10,320 B** |
| `quiescence` | **9,744 B** |
| `searchRoot` | 9,696 B |

The driver is the per-move `Undo` (6,448 B — it holds a full `int16_t nnAcc[2][1600]` *copy*)
plus a `MoveList` (3,076 B) in every frame. With `MAXPLY = 128`:

* 126 × 10,320 ≈ 1.30 MB of `negamax`
* ~128 × 9,744 ≈ 1.25 MB of `quiescence` underneath it
* ≈ **2.5 MB worst case**

That is fine on Linux/macOS (8 MB pthread default) and fatal on Windows, where `std::thread`
gets 1 MB unless you pass a size — the engine has `_WIN32` code paths, so it is presumably
intended to run there. A `go movetime` that reaches ply ~100 will crash.

**Fixes:**
* Replace the per-frame `Undo` with a per-ply array (`Undo undoStack[MAXPLY+4];` — you already
  do exactly this for `pcUndo[MAXPLY+4]`), so `makeMove(b, m, undoStack[ply])`. Frame drops to
  ~3.5 KB, worst case to ~0.9 MB.
* And/or spawn with an explicit stack: `pthread_attr_setstacksize(&attr, 8<<20)`.
* Cheaper stopgap: lower `MAXPLY` to 64 (still need ~1.2 MB).

### M1 — UCI surface is thin for real GUIs  *(fixed)*

Advertised options are only `UseNNUE` and `EvalFile` (plus `SyzygyPath` with `-DUSE_SYZYGY`).
Consequences:

* **No `Hash` option.** The TT is hardcoded to `1<<22` entries × 24 B = **96 MiB**
  (line 1451). A GUI that asks for 16 MB still gets 96 MB; a host with many engines/tabs
  gets 96 MB each.
* **No `Threads`** and **no `MultiPV`**.
* **No `Ponder`** even though `go ponder` / `ponderhit` are implemented — so no GUI will
  actually use pondering.
* `info` prints `depth score time nodes nps pv`, but the **PV is a single move**
  (`cout << ... " pv " << moveToStr(globalBestMove)`), and there is no `seldepth`, `hashfull`,
  `multipv` or `tbhits`. Most GUIs will show a one-move PV and no hash occupancy.
* `option name EvalFile type string default nnue_512.bin`, but the shipped/preferred net is
  `renegade-net-36.bin`, and `nnue_512.bin` is not in the repo — a GUI that round-trips the
  default gets a load failure (handled gracefully, but confusing).

Also cosmetic but user-visible: `id name Single-File C++ Chess Engine` / `id author You` — no
version string.

### M2 — `parseFen()` fails without touching the board (footgun)  *(fixed)*

`parseFen(Board& b, ...)` builds a local `tmp`, validates it thoroughly (good!), and only does
`b = tmp` on success. On failure it returns `false` **and leaves `b` exactly as it was** — which,
for a fresh local, means uninitialized.

The engine's own callers check the return value, but two of them then march on regardless:

* `nnueTestMain` and friends use `Board b{};` → an all-empty board;
* in the UCI loop an invalid `position fen` prints `info string invalid FEN` and **keeps
  searching the previous position** (surprising, and hard to notice from the GUI side).

I hit this immediately in my own harness: a FEN I mis-typed was rejected, `parseFen` returned
`false`, I ignored it, and `kingSquare()` did `bsf(0)` → segfault.

**Fixes:** (a) `b = Board{};` on the failure path, or better, keep the assign-only-on-success
behaviour but make the signature force handling (`std::optional<Board>`/`bool` + explicit
`b = startpos`); (b) in the UCI handler, on a parse failure either reset to startpos and say so,
or emit `info string invalid FEN` *and* refuse the following `go` for that position.

### M3 — `LazyNN` leaves `nnPend` armed with a dangling pointer  *(fixed)*

```cpp
struct LazyNN { ... ~LazyNN() { b.nnLazy = false; } } lazyNN(board);   // line 2374
```

`b.nnPend` stores `int16_t (*save)[NN_H] = nullptr;` — a raw pointer into the `Undo` of the move
that created the pending update. When the scope exits, `nnLazy` goes false but a pending update
may still be marked `valid`. If anything later calls `NNUE::evaluateIncremental()` or
`makeMove()` on that board in eager mode, `flush()` does `memcpy(q.save, ...)` — a 6.4 KB write
**through a pointer into an already-returned stack frame**.

Today it is not armed: the last thing the search does is `unmakeMove`, and `unmakeMove` clears
`nnPend.valid` (line 873). But that is an invariant held by accident across three functions.

**Fix (one line):**

```cpp
~LazyNN() { b.nnLazy = false; b.nnPend.valid = false; }
```

### L1 — Repository hygiene  *(fixed)*

* Line 342 says *"Renegade (c) 2022-2026 Krisztian Peocz, MIT; see LICENSE-Renegade.txt"* —
  **that file does not exist.** The net is redistributed here; MIT wants the notice shipped.
  (`git ls-files` → `README.md`, `chess_engine_nnue.cpp`, `renegade-net-36.bin`.)
* `README.md` is the single line `# Chess1` — no build line, no usage, no test instructions,
  despite the engine having four useful test modes.
* No `Makefile`/`CMakeLists.txt`, and nothing records the flags the engine was tuned with
  (`-O2` vs `-O3` is a 2.7× difference — that belongs in the build script).
* `nnuetest` needs `nnue_test_vectors.txt`, which is not shipped, so that mode is unusable
  out of the box.

### L2 — Smaller nits

* **Line 2595** `void searchThreadFunc(Board board, long long timeLimitMs)` shadows the global
  `timeLimitMs` (line 1668) — the only `-Wshadow` warning in the file. Rename the parameter.
* **Book path inconsistency:** the net is looked up next to the executable first
  (`tryLoadDefault` uses `/proc/self/exe`), but `probeBook` hardcodes `fopen("book.bin")` in the
  CWD. A GUI's CWD is arbitrary, so the book half-works. Mirror the exe-dir lookup (and cache
  the file, since each root probe re-opens it).
* **`hasLegalEnPassant`** does `Board tmp = b;` (6,896 B, accumulators included) per candidate
  pawn, and `makeMove` can call it twice per move. Only paid in positions with a live EP square,
  but a mailbox/XOR-only check would avoid copying the NNUE state entirely.
* **`searchAge`** is incremented per search but never reset by `ucinewgame`; after 65,536
  searches it wraps and stale entries become "current". Practically unreachable, cheap to fix.
* **`quiescence`** calls `hasLegalMove(b)` (full movegen + trial makes) and then generates moves
  again. I benchmarked removing it: **no measurable gain** (7.97 s → 8.28 s, within noise), because
  the `flush` it triggers is idempotent and would happen anyway. Leave it alone — the stalemate
  guard is worth more than it costs. (Noting it so nobody "optimizes" it again.)
* `stats.nps` is a `double` printed via `(uint64_t)`; harmless, just inconsistent with the
  `long long` elsewhere.

---

## 3. Things that are notably well done (don't "fix" these)

* **FIDE-correct en-passant hashing.** `hasLegalEnPassant()` hashes the EP square only when an
  EP capture is actually legal *including the case where removing both pawns exposes the king*,
  and `makeMove` un-hashes with the same predicate. Most engines at this size get this wrong;
  it is also what makes `bench` deterministic across builds.
* **Two-tier repetition rule.** `isRepetition` treats a first repeat *inside the search tree* as
  a draw but requires two prior occurrences for positions from the actual game — plus the
  `repetitionFloor` reset across null moves. That is the correct distinction, and it is easy to
  get backwards.
* **TT/rule-50 separation.** `ttKey()` folds `zRule50[halfmoveClock]` into the key while
  repetition still uses the plain hash, and the cached static eval is stored *unscaled* and
  `scaleEval`'d at use. Mate scores are ply-adjusted on store and load.
* **Lazy accumulator updates** (`nnPend` + `flush`) that coalesce "made but pruned" moves into a
  single update — a real optimisation, and it is verified byte-exact against a full recompute at
  140k checkpoints.
* **Self-verification built in:** `nnuetest`, `nnuecheck` (differential accumulator check over a
  full legal tree, including after unmake and across null moves), `nnuelazy` (randomized
  make/unmake/null/eval), `bench`, and a perft self-test in interactive mode. Very few engines
  ship this.
* Qsearch handles in-check evasions, delta and SEE pruning, and correctly refuses to score a
  stalemate as mate; `insufficientMaterial` handles the same-colour-bishop dead position.

---

## 4. What was done, and what is deliberately left

Done (see §0 for measurements): the SIMD row helpers, the per-ply `Undo`, the `Hash` option with a
runtime-sized TT, `Ponder`, `seldepth`/`hashfull`/full PV, the `LazyNN` destructor, the
`parseFen` guards, the shadowed variable, `searchAge`, the book path, and the repo files
(`LICENSE-Renegade.txt` taken verbatim from upstream, README, Makefile, .gitignore).

Deliberately **not** changed:

* **Duplicated movegen in `quiescence`** — measured, not assumed: removing the upfront
  `hasLegalMove` scan changed the time by less than the run-to-run noise (7.97 s → 8.28 s). The
  `flush()` it triggers is idempotent and would happen anyway, and the stalemate guard is worth
  more than it costs.
* **`hasLegalEnPassant`'s `Board` copy** — it can be done with an occupancy-only check, but the
  predicate feeds the Zobrist key, so a subtle difference would silently corrupt repetition and
  transposition behaviour. The current code is correct and the path is cold (only when a live EP
  square exists). Not worth the risk without a dedicated exhaustive differential test.
* **`Threads` / `MultiPV`** — features rather than bugs, and both are substantial (Lazy SMP, a
  multi-PV root loop). They are no longer advertised as if they existed; adding them is the
  natural next step if the engine is to be used in tournaments.
* **`MAX_MOVES = 512`** — looks oversized against the 218-move legal maximum, but shrinking a
  fixed-size buffer is a silent-overflow risk for no real gain once `Undo` no longer dominates
  the frame.

---

## 5. How to make it stronger (measured plan)

Everything below is ordered by *measured* cost, not by folklore. The numbers come from instrumented
builds and microbenchmarks on this machine (2 vCPU Xeon @ 2.60 GHz, no `perf`, no `valgrind`), and
from the harness that now lives in `tools/`.

### 5.1 Where the time actually goes

| Component | Measured | Verdict |
|-----------|----------|---------|
| `make` + `unmake` alone | 25.8 ns | free, leave it |
| `make` + NNUE flush + `evaluateIncremental` + `unmake` | 990 ns | **62 % of node cost is the evaluator** |
| … of which the accumulator update | 124 ns per move | bandwidth-bound: weight rows are `RH = 1600` × int16 = **3.2 KB**, and a quiet move reads 2 rows × 2 perspectives |
| … of which the output layer | rest | 2 × 1600 int16 dot products, now AVX2 |
| `generateMoves` / `+orderMoves` | 114 / 119 ns | fine |
| `generateLegalMoves` | 1,386 ns | **root only** (2356, 2442, 2476, and the UCI/self-test call sites) — not in the node cost, don't optimise it |
| `seeGE`, `isInCheck`, `isSquareAttacked` | 6.4–16 ns, 4.5 ns, 0.6 ns | measured and cheap; already not a hotspot |
| TT | 2.38 M probes, **11 % hit**, 99.7 k cutoffs per `bench 12` | low hit rate, worth investigation |
| PGO (`-fprofile-generate` → `-fprofile-use`) | +3.5 % | not worth the build complexity |

Per-node counts for `bench 12` (2,378,871 nodes): 7.35 M makes, 2.63 M movegens, **2.02 M evals**,
2.20 M accumulator flushes, 823 k `orderMoves`, 7.28 M `seeGE`.

### 5.2 The ladder

**1. Tune the constants you already have — highest Elo per hour.**
The engine exposes only four UCI options, so none of the search/eval weights are reachable from a
tuner. The first step is a knob panel: ~12 `spin` options whose defaults reproduce today's values
exactly (gate: `bench 12` still 2,378,871 nodes). Candidates: null-move `R`, LMR base and divisor,
futility margin, reverse-futility margin, aspiration delta, delta-pruning margin, history bonus
caps, SEE pruning threshold, check extension, and the two time-management fractions. Then SPSA
(`tools/spsa.py`) tunes them against self-play and `tools/match.py` decides whether the result is
real. Expect **+30–80 Elo**; it is the only item on this list with no new code in the search.

**2. Evaluation speed — done, and one step left.**
Done: AVX2 output layer + bitboard bucket/phase, **+11.9 % nps** (`bench 12` median 383 k → 428 k,
identical node counts on all 12 positions). The same build with the AVX2 kernel compiled out runs at
390 k, so ~10 points are the 256-bit dot product and ~2 points the removed 64-square mailbox scan.
Left: the 124 ns accumulator update is limited by *bytes*, not instructions — it already streams
~19 KB per move at roughly the L2 load-port limit. The only real win is halving the row size with
**int8 feature-transformer weights** (3.2 KB → 1.6 KB per row), which is worth a further 10–20 %
of NPS but needs a converted net plus an accuracy check (`nnuecheck` verifies *incremental*
consistency, so it will not catch a quantisation error — compare old and new eval on a few thousand
positions, then confirm with a match).

**3. TT hit rate is only 11 % — free nodes.**
Every extra hit is a subtree you don't search. Two cheap experiments, in order: 2-way buckets with
depth-preferred replacement, and a store policy that never lets a depth-0 quiescence entry evict a
deep one. Measure with `bench 12` node counts (fewer nodes at the same depth = better) and confirm
with a match. *Not* on the table: removing rule-50 from the TT key — measured, only −8 % nodes, and
it risks rule-50 correctness.

**4. Fewer evaluation calls in the search.**
2.02 M evals for 2.38 M nodes means almost every node pays for a full forward pass. A raw-eval
cache already exists in the TT entry; the next step is to make sure nodes that are about to be
pruned anyway (futility, LMP) never compute the output layer. This is a search change, so it needs
a match, not a bench.

**5. A newer / bigger network.** The single largest possible jump (**+50–150 Elo**) and the only
item that is a project rather than a patch: it needs training data and a trainer, plus a loader for
whatever format the new net uses (today the loader accepts the exact Renegade file size and the
engine's own v2/v3 header format).

**6. Syzygy tablebases.** Already wired into the search (`tbProbeWDL` in `negamax`, `tbUsable`
gate) and built with `make syzygy`; it only needs a `SyzygyPath` pointing at real files. Cheap,
unless you count downloading the 3–5 piece set. Worth a few Elo at fast time controls, more at LTC,
mostly by removing endgame blunders.

**7. Search features, most promising last.**
Internal iterative reduction, singular extensions, capture history, a proper improving/IIR
heuristic, and a better LMR formula are each worth 5–20 Elo *if* validated — but each is a search
change with real regression risk, and none of them is measurable without the match harness.

### 5.3 The loop for every change

```bash
# 1. did the tree change?  (identical node count = pure speed change, no re-testing needed)
./engine bench 12                      # must stay 2,378,871 for speed-only work

# 2. is it faster?  (seconds, not hours)
python3 tools/timedepth.py ./engine --compare tools/baseline-depth12.json

# 3. is it stronger?  (this is the only thing that decides)
python3 tools/match.py --a ./engine_new --b ./engine_old --games 2000 --movetime 100 \
    --openings tools/openings.txt --sprt
```

`tools/match.py` reports W/D/L, an Elo estimate with a 95 % interval and an SPRT verdict, and it
scores a game as a loss for an engine that plays an illegal move, hangs, or fails to answer. It also
adjudicates long dead-drawn games (default: win once a side has been +18.00 for eight consecutive
plies), which matters because from a small opening set most self-play games otherwise end on the ply
cap.

### 5.4 Is the network the bottleneck? And could Stockfish's NNUE be used?

Short answer: **the network cannot be transplanted, and the measurements say the problem is how
this engine *uses* its network, not the network itself.**

**Why a Stockfish net cannot be dropped in.** `NNUE::load` accepts exactly two things: a file of
exactly 34,460,864 bytes in the Renegade layout (14 feature-transformer buckets × 768 inputs × 1600
int16, plus 8 output buckets), or this engine's own `NNUE` header format (768→512, v2/v3). An
`.nnue` file in Stockfish's format is rejected before anything else is read:

```
$ printf 'setoption name EvalFile value /tmp/fake-sf.nnue\n' | ./engine uci
info string NNUE load failed: bad magic (not an NNUE file)
```

The size check is not the real obstacle, only the first one. Stockfish's evaluator is a different
*feature set* (HalfKAv2_hm plus threat features) and a different *architecture* (two hidden layers
with squaring, larger L1, its own output normalisation and scale). Its net is only usable together
with its inference code, i.e. porting the largest single component of Stockfish — and that code and
those nets are GPLv3, so the whole binary becomes GPLv3 (this engine is MIT today, because the
Renegade net is MIT).

**Would it be better?** That question cannot be answered by a swap, and there is a strong argument
it is the wrong question: engines that already use Stockfish's *net architecture* (nets trained in
the SFNN style, which port freely between such engines) still sit a couple of hundred Elo behind
Stockfish. If the net were the whole story, they would be level with it. The residual is search. This
engine's search is much further from Stockfish than its evaluator is, so it would collect only part
of the eval gain while paying the entire porting cost.

**What is actually wrong with the evaluation here.** Static eval against known material
(`/tmp/ev/probe.cpp`, the engine's own `NNUE::evaluate`, no search involved):

| position | real material | static eval |
|---|---|---|
| startpos | 0 | +30 |
| black missing one pawn (a7) | +100 | **+131** |
| black missing two pawns (a7,b7) | +200 | **+255** |
| black missing a knight | +320 | **+386** |
| black missing a queen | +900 | **+564** |
| K+R vs K | +500 | **+150** |
| K+Q vs K | +900 | **+185** |

Small edges read ~1.25× high; a queen up reads 0.63×; a lone rook in a bare endgame reads 0.30×.
Whatever the cause, the cp scale is *compressed exactly where the search needs it to be linear* —
"is this trade into a won endgame still winning?" All the search's margins (futility, delta pruning,
aspiration windows, SEE thresholds, TT bounds) are expressed in cp, so a distorted cp scale silently
mistunes all of them. Two candidate causes, both cheap to test:

1. `rOutput` converts the network's output with a **hand-guessed constant**: `raw * 100 / 370`, plus
   a `(52 + min(24, phase)) / 64` phase multiplier. Nothing derived this 370 — it should be a
   parameter and be tuned (it is the first thing SPSA should touch, §5.2 item 1).
2. The quantised inference clips the accumulator at `QA = 255` (SCReLU), which saturates exactly
   where material differences are large.

Neither is a network-quality problem, and neither is fixed by a better network.

**The experiments that would actually settle it** (in the order worth doing):

1. *Tune the calibration* — expose `370` and the phase curve, SPSA them, confirm with a match.
   Free if the constant is wrong, and it is a guess today.
2. *Measure eval agreement*, not eval strength in the abstract: compare this engine's static eval
   against a strong reference on a few thousand positions and report mean/max absolute error. If
   the error is already close to the reference's own noise, the net has little headroom left.
3. *Compare nets that can actually load*, i.e. another net in the Renegade layout (or a
   same-architecture net trained on better data), with `tools/match.py`. That is the only net
   comparison this engine can run, and the same harness would judge a future ported evaluator.

---

## 6. Reproducing

```bash
# build (see H1: -O3 matters)
g++ -O3 -std=c++17 -march=native -pthread -o engine chess_engine_nnue.cpp

# the engine's own checks
./engine nnuecheck renegade-net-36.bin 2
./engine nnuelazy  renegade-net-36.bin
./engine bench 12                      # 2,378,871 nodes; compare across builds

# perft (independent harness: wrap the .cpp with #define main engine_main)
#   startpos d6 = 119060324, kiwipete d5 = 193690690, pos3 d6 = 11030083,
#   pos4 d5 = 15833292, pos5 d5 = 89941194, pos6 d5 = 164075551

# stack profile behind H2
g++ -O2 -std=c++17 -march=native -fstack-usage -c chess_engine_nnue.cpp -o /dev/null
```
