# Deep review — `chess_engine_nnueSF.cpp` (5,227 lines, single translation unit)

> **Update:** the first three roadmap items (§ roadmap) have since been implemented, one at a time,
> with the full suite re-run after each. Before/after numbers, the guard demonstrations and the
> reproduction commands are in `benchmarks/RESULTS.md`; the suite itself is `tests/run_suite.sh`.
> The rest of this review is unchanged and still describes the code as it was when reviewed.

Reviewer's note: this is a read-only review. No engine code was modified. Everything below that
says "measured" was measured by building your file in this sandbox against a freshly built Fathom
and against **Stockfish master** (commit `84eda06`, Dec 13 2026 — the same architecture as your net),
using your own 138 MB network split into `nn-6abd563d6cfa.part_aa/.part_ab`.

Sandbox used for the numbers: Intel Xeon @ 2.6 GHz, **2 vCPUs**, AVX2 (no AVX-512-VNNI),
3 GB RAM. Not your tablet — use the relative numbers, and re-measure with `sf19speed`/`bench` there.

---

## 1. Verdict

This is not "a hobby engine that happens to work". It is a *correct* engine with an unusually
careful, numerically exact implementation of the current Stockfish network architecture, a
complete modern alpha-beta search, working lazy SMP, working Syzygy, and a solid UCI layer — and
it is honest about its own costs (the in-file `sf19speed` micro-benchmark is a habit most engine
authors never acquire).

I found **no correctness bug that affects play**. What I found is: one design decision costing
~12 % of your node count, one architectural decision costing ~20 % of your nps, an x86-only set of
inference kernels that leaves most of your tablet's SIMD unused, and a search that is sound but
turns over ~1.3–1.4× more nodes per ply than Stockfish, which compounds to a large difference at
fixed depth.

Concretely, on identical positions at the same nominal depth 13:

| | nodes | time | nps |
|---|---|---|---|
| your engine | 3,545,569 | 17.1 s | 207 knps |
| Stockfish (same net) | 616,857 | 0.86 s | 717 knps |

That is 5.7× more nodes and 3.5× lower nps ⇒ ~20× slower to the same depth. For a single-file,
from-scratch engine with a 138 MB network on 2 cores, that is a respectable gap, not a
disqualifying one — but it is also exactly where the remaining Elo is.

---

## 2. What I verified (and how)

| Check | Result |
|---|---|
| `perft` startpos 1–5, kiwipete 1–4, CPW pos3/4/4b/5/6 1–4, castling/EP positions | **all exact** (e.g. startpos d5 = 4,865,609; pos3 d5 = 674,624) |
| `nnuecheck` (SF19 net, depth 3, 7 positions) | 862,406 accumulator comparisons + 266k null-move checks, **0 mismatches**, all perft counts still exact |
| `nnuelazy` (SF19 net) | 302,492 makes, 34,527 null moves, 140,644 random checks, **0 mismatches** |
| Static eval vs **Stockfish master on your net** | 41 / 41 positions **bit-identical** internal units (the 2 excluded positions were "side to move in check", where SF prints no internal-units number) |
| ASan + UBSan (`bench 10`, `nnuecheck 2`, `nnuelazy`, 4-thread UCI search) | **clean**, no reports |
| ThreadSanitizer, `Threads=4`, real search | **0 data races** |
| `-Wall -Wextra` | **clean** (only GCC-12's known AVX-512 false positive, which you already suppress) |
| UCI behaviour: `movetime`, `depth`, `nodes`, `mate`, `infinite`+`stop`, `ponder`+`ponderhit`+`stop`, `searchmoves`, `Hash`, `Threads`, `UseNNUE`, `EvalFile`, `SyzygyPath` (bad path), invalid FEN, invalid move | all behaved correctly |
| Stack: `-fstack-usage` = 3,904 B/frame (`negamax`), 3,328 B (`quiescence`); observed seldepth 47 | `bench 15` still runs with a **512 KB** stack rlimit |

The eval agreement with Stockfish is the headline result: it means the feature indices
(K32H3 + FullThreats + PP_3Wide), the 192-layer-stack selection, the `>>21`/`>>19` SqrClippedReLU
shifts, the `(l0[30]-l0[31])` skip term, the 600/16384 output scaling and the material-dependent
cp conversion are all right — including the parts that are almost impossible to get right by
reading code (the threat LUT folding, the `orient` mirroring, the pawn-pair triangular index).

---

## 3. What is genuinely good (in case you don't know which parts to protect)

**NNUE / SF19 port.** The threat-diff design is the best part of the file. Handing a move to the
accumulator as "dirty squares + everything that attacks a dirty square, targets filtered to dirty
squares, diff by sorted key lists" is correct *and* you wrote down why it is correct. The
`S19Before` snapshot (356 bytes) instead of an accumulator copy, the single-batch update of both
perspectives to get more independent cache misses in flight, the split-file streaming loader (your
2×<100 MB git trick), `hintHugePages` with the touch-one-byte-per-2 MB trick, the `(l0[30]-l0[31])`
verification against SF, and the AVX-512-VNNI path behind a runtime check — all of that is
well above hobby standard.

**Lazy accumulator updates.** "Record, don't apply" with one pending update, saved into the Undo of
the *parent* move, flushed only when an eval is actually needed, plus `LazyNN` clearing
`nnPend.valid` on scope exit — the reasoning in the comments is exactly right, and `nnuelazy`
proves it over 300k random make/unmake/null sequences.

**Search.** Aspiration windows, PVS, NMP with a TT-based skip, RFP, futility, razoring, LMP,
SEE pruning (captures and quiets), LMR with history/`cutNode`/`ttPv`/`improving` adjustments and
re-search, singular extensions with double extension and multi-cut, ProbCut, IIR, killers, counter
moves, 1st+2nd continuation history, capture history, correction history, TT refinement for `ttPv`,
delta+SEE pruning in qsearch, correct mate score encoding, mate-scores-to-TT adjustment. That is
the full modern feature list; almost nothing is missing.

**Correctness details that are usually wrong in engines at this level:**
- FIDE repetition identity: EP only counted when a legal EP capture exists *including the
  double-pawn-removal discovered check* — and you test the second case explicitly in
  `hasLegalEnPassant()`.
- Repetition: 1 repeat suffices inside the search, 2 for pre-root game history.
- 50-move draw checked *after* checkmate; stalemate before a qsearch stand-pat cutoff.
- `insufficientMaterial` treats K+NN vs K as *not* a draw (correct — mate is possible) but
  same-colour bishops only as a draw.
- Syzygy: WDL probing only when `halfmoveClock == 0` (identical to what Stockfish does), no
  castling rights, EP square only when legal, root DTZ ordering with a bounded mate proof, and the
  `reported()` split between "the search picks the move" and "the tablebase owns the score".

**Engineering hygiene.** Test modes as subcommands (`nnuecheck`, `nnuelazy`, `nnuetest`, `randfen`,
`sf19eval`, `sf19speed`, `bench`), `setbuf(stdout,NULL)`, banner on stderr, exec-dir-relative asset
loading, valid-but-illegal input rejected without touching the board, TT snapshotted under a lock
instead of returning a pointer, thread-local search state, atomic node budget for `go nodes`.

---

## 4. Bugs and real defects (all minor)

I could not find anything that mis-plays a move, corrupts an accumulator, or crashes. These are the
things I would still fix:

1. **`Hash` sizing rounds *down* to a power of two.** `ttResize()` (l.2787) picks the largest power
   of two entry count, so you throw away up to 48 % of the memory the user asked for, and small
   values collapse: measured `setoption name Hash value 1` → `info string Hash set to 0 MB`
   (the table is actually 768 KB, and every request under 2 MB reports 0); `Hash 512` → 384 MB;
   `Hash 256` → 192 MB. Either round *up* with a clamp, or (better) use 2–4 entry clusters so a
   non-power-of-two bucket count is fine — that also fixes item 2 in §6.
2. **`hashfullPerMille()` (l.3767) takes 1000 mutex locks per `info` line** when `Threads > 1`.
   Sample fewer entries, or read them unlocked (it is a cosmetic statistic).
3. **`hasLegalEnPassant()` (l.365) copies the whole `Board`** (≈7 KB with the accumulators and
   `nnS19Pre`) once per candidate pawn, and it is called twice per `makeMove` in every node whose
   parent had an EP square. It is cheap in aggregate (~1 % of nodes) but it is a 7 KB memcpy in a
   function that should be 20 lines of bitboard test.
4. **`S19_MAX_LOCAL = 192` truncation is silent.** If the local threat region ever exceeded it,
   `s19ThreatTuples()` would just stop emitting and the accumulator would be quietly wrong — the
   worst possible failure mode. Add a counter and a `debug` assert (or make the cap loud in
   `nnuecheck`). Same for `tuples[512]` in `s19RefreshInto`.
5. **Prefetch covers only ¼ of a row.** l.1354 and l.1216: `for (c = 0; c < 256; c += 64)` — a row
   is `S19_L` = 1024 bytes. I measured the effect of prefetching the whole row: **none**
   (205.5 → 204.9 knps, i.e. noise), the hardware prefetcher already picks up the sequential
   stream. So this is cosmetic — but the comment implies you think a row is 256 B, so fix the
   constant to avoid confusing your future self.
6. `README.md` is 8 bytes, and the Makefile's `FATHOM := third_party/fathom` (l.2) does not match
   your `fathom/` directory, so a plain `make` fails on your machine. Also your pasted build line
   reads `make -f fathom/Makefile …` — that is *Fathom's* Makefile, which builds Fathom, not your
   engine; I assume a typo for `make FATHOM=fathom ARCH=…`. Worth pinning the exact command in the
   README plus `make bench`/`make check` targets so you can reproduce a measurement a year later.

Non-issues I checked and cleared: `hasNonCheckMove()`'s fallback to a full legal-move loop looks
expensive but triggers **1,193 times in 8.7 M calls**; `Undo`/`nnPend` aliasing across the singular
verification search and ProbCut is safe (both run before the move loop that owns that ply's slot);
the worker-captured `Board` cannot carry a dangling `nnPend.save` because `LazyNN` clears it before
the search returns; the TT stripe lock covers every entry access, and TSan agrees.

---

## 5. Where the time actually goes (measured)

`sf19speed` on this box with your net:

```
eval (incremental)      0.80 µs
make+unmake             2.07 µs      (warm — same move repeated)
one weight row           241 ns      (cold, 61 MB threat table)
refresh one perspective  6.70 µs
threat tuples            116 ns
pair enum                252 ns
tuple→index (30 tuples)  215 ns
```

`bench 13`: 3,545,569 nodes in 16.4 s = 216 knps; **86.0 M weight rows for 3.19 M updates**
(27 rows/update *including* refreshes), **502,284 full refreshes = 15.8 % of all moves**.

Multiplying out, the search time is essentially all accumulator maintenance:

- incremental rows ≈ 41 M × 241 ns ≈ **9.9 s (60 %)**   (the ≈ is because a refresh's row count varies)
- full refreshes ≈ 502 k × 6.7 µs ≈ **3.4 s (21 %)**  (measured refresh cost, warm)
- threat/pair diffing, eval, movegen, TT ≈ 20 %

So the engine is a memory-latency machine that occasionally plays chess. Three consequences:

**(a) Refreshes are the cheapest big win.** A refresh is triggered by
`full[p] = king-offset changed || material block changed`. Measured breakdown: **king 410,622
(82 %)**, material block 94,897 (19 %). 6.4 % of perspective updates is a *king move* that changes
the bucket or the centre-line orientation, and you then re-add ~90 rows for a move that changed 2
squares. A **Finny/accumulator cache** (one accumulator per (perspective, king bucket, orientation,
material block), kept in a hash table of a few hundred entries) turns that into a memcpy plus the
handful of pieces that actually differ — this is what Stockfish does, and here it is worth roughly
**+20 % nps**. Note that the material-block case does *not* need a full refresh at all: threats and
pawn pairs don't depend on the block, only the psq indices do.

**(b) The threat diff costs ~0.6 µs per move on top of the rows.** `s19ApplyMove()` (l.1289)
rebuilds `S19Pos` for before and after from the bitboards, calls `s19AttackersOf()` on the dirty
squares, then sorts two key lists and re-sorts pair indices. If `Board` carried the current
`S19Pos` (it is 60 bytes) and `makeMove` updated it with the same add/remove code it uses for the
mailbox, `posBefore` would be free and `posAfter` would be a copy. Cheaper still: keep the previous
move's `keysAfter` list as the next move's `keysBefore` when the child is evaluated immediately
(the common case). Together I would expect 20–30 % off the per-move cost.

**(c) Per-node cost is 3.5× Stockfish's.** Same net, same positions, same depth: 207 vs 717 knps.
Part of that is SF's Finny tables, part is its 3-entry TT buckets, part is that SF is compiled with
`-O3 -flto -funroll-loops -mavx2 -mbmi` while your build uses `-O3` and `ARCH=""`.

---

## 6. Search quality: sound, but ~1.3–1.4× too many nodes per ply

At the same nominal depth your tree is 5.7× larger on the bench suite (3.55 M vs 617 k nodes) and
up to ~200× larger in sharp positions (36.8 M vs 283 k nodes at depth 20 in the promotion position),
which is a branching-factor gap of roughly 1.3–1.4× per ply compounding over 20 plies. At depth 20
on kiwipete you reach seldepth 42; SF reaches seldepth 25. That means your *extensions* are firing
more and your *reductions* less. You still
find the same moves (kiwipete: both `c4c5`; the promotion position: `d7c8q` vs SF's `d7c8r`, both
winning), so this is efficiency, not blindness. Ranked by expected value:

1. **The TT key includes the 50-move clock (l.2801).** `ttKey = b.hash ^ zRule50[halfmoveClock]`
   fragments the table: the same position reached with clock 3 and clock 5 lands in different slots.
   The stated reason (keeping the cached eval clock-independent) is already handled by
   `scaleEval()` *after* the lookup, so the only thing you buy is a cache you don't need. Measured
   with the factor removed: **11.47 M → 10.13 M nodes (−11.7 %), 58.0 s → 49.1 s (−15 %)** on
   `bench 15`. Do what Stockfish does instead: key on the position, and refuse to *store* a
   draw-ish score when `halfmoveClock > ~80` (or store it with a "clock-sensitive" flag).
2. **Single-slot TT with `depth >= e.depth` replacement (l.2822).** Every collision throws away a
   subtree's ordering information. 2–4 entries per bucket with depth+age replacement is ~50 lines
   and typically worth more than any pruning tweak.
3. **Futility pruning doesn't exempt moves that give check:** `eval + 120*depth <= alpha`
   (l.3409) → `continue` before you know whether the move is a check. Same for LMP. Cheap fix: test
   `givesCheck` before pruning quiet moves (or accept the risk; it's a strength vs speed trade).
4. **`if (ttPv) reduction++` (l.3480) is backwards relative to Stockfish**, which *decreases* the
   reduction on ttPv nodes (they are the ones most likely to be on the PV and most expensive to get
   wrong). You may have tuned this on purpose; if not, flip it and re-measure.
5. **Captures are barely reduced.** Only "bad captures" get `reduction = 1..3`; quiet moves get the
   full LMR table. SF reduces quiet *and* late captures/checks and re-searches more aggressively.
6. **Extension policy is unbounded.** `if (inCheck) depth++` at every node plus singular `+1/+2`
   with no per-line extension budget; that is where seldepth 42 at depth 20 comes from. A
   `extensionsThisLine < rootDepth/2` style cap (or only extending when the check is "safe") is the
   usual fix.
7. **No mate distance pruning.** I measured zero effect on your bench positions (they contain no
   mates), so this is not a priority — but it is 4 lines, it sharpens `mate N` reporting, and it
   stops wasted work in real tactical games.
8. **Correction history is pawn-structure-only** (`corrIndex`). SF keys it on pawns *and* material
   *and* minor pieces *and* non-pawn material. Yours will be ~4× noisier than it needs to be.
9. Two cosmetic ordering items: `hashfull` and `id author You`.

---

## 7. Your tablet (Termux / Android) — the part that matters most

1. **The SF19 inference kernels are x86-only.** `s19RowAdd`/`s19RowSub` (l.953) are
   `#if defined(__SSE2__)` else *scalar*; `s19TransformAVX2`, `s19Fc0AllVNNI/AVX2`,
   `s19Fc0RowSSSE3` are all x86. You wrote NEON for `rowAdd/rowSub/rowSubAdd` and `dotSCReLU`, but
   **the whole SF19 forward pass and the int8→int16 row widening are scalar on ARM**, relying on the
   compiler's auto-vectorizer. On a phone-class core that is the difference between ~4 and ~16 bytes
   per instruction in the hottest loops. A NEON version of:
   - `s19RowAdd/s19RowSub` (`vmovl_s8` + `vaddq_s16`, 128 lanes/iteration),
   - the transform (`vminq/vmaxq`, `vmull_s16`, `vshrn`/`vqmovn` pack),
   - `s19Fc0All` (`vmull_s8`/`vpadalq_s16` pairs, or `vdotq_s32` if you build for ARMv8.2+),
   is maybe 200 lines and, I would guess, 1.5–3× on the eval half. **Measure it with your own
   `sf19speed` before/after** — you already have the harness.
2. **`ARCH=""` throws away `-march=native`.** The Makefile default is `ARCH ?= -march=native`
   (l.3). On AArch64 that enables the core's dot-product / i8mm / LSE instructions, which the
   kernels above can use. If native detection failed for you (it can with some Termux clang
   versions), use `-mcpu=native`, or a concrete `-march=armv8.2-a+dotprod+i8mm`. Verify with
   `clang -E -dM -march=native - </dev/null | grep -E "ARM_FEATURE_(DOTPROD|MATMUL)"`.
3. **Memory.** 138 MB of weights is fine, but with `Hash 96` (default) plus a 5-man Syzygy cache you
   are at ~250–300 MB. `hintHugePages` pre-faults all 138 MB up front (good for TLB, but it makes
   startup allocate the whole thing). If you ever see the Android low-memory killer, that is where
   to look.
4. **`madvise(MADV_HUGEPAGE)` is a no-op on many Android kernels** (THP set to `never`/`madvise`
   and not always honoured). Check `/sys/kernel/mm/transparent_hugepage/enabled`; if THP is off,
   your random 1 KB row reads are paying full TLB cost and the refresh/Finny work in §5(a) becomes
   even more valuable.
5. **Threads.** On 2 big cores, `Threads=2` gave 1.8× here (219 → 427 knps). Worth it if the
   tablet has 2+ performance cores; `Threads=4` on a 2-core phone is usually a loss.

---

## 8. Suggestions for things I would have expected to see and didn't

- `perft N` as a UCI command (5 lines; you already have the function, and it is the single most
  useful debugging tool when a GUI reports a weird move).
- A `debug on/off` no-op, `MultiPV`, and `UCI_Chess960` (the last one is real work: castling
  rights, `Move` encoding, and the internal castle detection all assume standard chess).
- `bench` exposed over UCI so a GUI/round-robin tool can compare builds without a shell.
- `LICENSES.md`: you credit Renegade (MIT) in comments and Fathom is MIT — a 10-line file at the
  root makes the borrowing unambiguous, which matters if you ever publish it.
- A `.gitignore` (`engine`, `tbprobe.o`, `*.su`, `bench.txt`).
- The `nn-*.part_aa/.part_ab` trick is clever and works — but `README.md` should say *why* the
  file is split, and that `NNUE::load("nn-6abd563d6cfa.nnue")` will stream the two parts.

---

## 9. Prioritized roadmap (impact / effort)

| # | Change | Expected | Effort |
|---|---|---|---|
| 1 | TT key without the rule-50 clock (+ don't store near-draw scores) | **−12 % nodes, −15 % time** (measured) | 20 lines |
| 2 | Finny/accumulator cache for king-bucket/orientation refreshes | **+15–25 % nps** (82 % of refreshes are king moves) | 150 lines |
| 3 | NEON kernels for SqrClippedReLU transform, `fc0`, `s19RowAdd/Sub` + `-mcpu=native` | biggest win **on the tablet**, unknown until measured | 200 lines |
| 4 | Carry `S19Pos` on the `Board`; reuse the previous diff | −0.3…0.5 µs per make/unmake (~15 %) | 100 lines |
| 5 | TT: 2–4 entry buckets, depth+age replacement | −5–10 % nodes (guess) | 60 lines |
| 6 | Fix `Hash` rounding + `hashfull` locks + `S19_MAX_LOCAL` assert | correctness/papercuts | 20 lines |
| 7 | Search tuning: exempt checks from futility/LMP, LMR for captures, extension budget, flip `ttPv`, richer correction history | −10–20 % nodes (guess) | days of A/B |

Only #1 is both measured and free. #2 and #3 are the two big structural wins. #7 is where the
Elo is but it needs a match harness (you have `match_nnue.py` — use fixed nodes per position from
`randfen`, both colours, and require a ~1.5 σ result before believing anything).

---

## 10. Reproducing my measurements

```bash
# Fathom (the repo Makefile wants it at third_party/fathom)
git clone --depth 1 https://github.com/jdart1/Fathom /tmp/fathom

# your engine
gcc  -O3 -march=native -std=gnu11 -pthread -I/tmp/fathom -DTB_NO_HELPER_API -c /tmp/fathom/src/tbprobe.c -o tbprobe.o
g++  -O3 -march=native -std=c++17 -pthread -I/tmp/fathom -DTB_NO_HELPER_API -DUSE_SYZYGY \
     chess_engine_nnueSF.cpp tbprobe.o -o engine

./engine nnuecheck nn-6abd563d6cfa.nnue 3     # 862k accumulator comparisons
./engine nnuelazy  nn-6abd563d6cfa.nnue       # lazy path, 300k random sequences
./engine sf19speed nn-6abd563d6cfa.nnue       # per-piece cost breakdown
./engine bench 15                             # node count / nps / rows-per-update

# oracle: Stockfish master on the same net (rename the net to its own sha256 and patch
# src/evaluate.h's EvalFileDefaultName, since scripts/net.sh validates the filename)
./stockfish eval   # "NNUE evaluation +206 (side to move, internal units)" == ./engine sf19eval
```

Sanity numbers to expect on a 2-core AVX2 box: `bench 13` ≈ 3.5 M nodes / ~16 s / ~216 knps;
`sf19speed` ≈ eval 0.8 µs, make+unmake 2.1 µs, refresh 6.7 µs.
