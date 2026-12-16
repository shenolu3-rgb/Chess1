# SF19 switches, profiling and per-ply-stack estimate

Branch: `arena/10b60c0f-chess1`. No per-ply accumulator stack was implemented. The profiler is opt-in (`PROFILE=1`); normal builds keep empty instrumentation and unchanged search behavior. All new profiling timings below are from this sandbox, not the Lenovo tablet; tablet medians are explicitly labeled user-reported.

## Commit summaries

- `832f3fd` — Finny refresh cache: thread-local perspective/king-bucket/orientation/material-block entries reuse identical accumulators or apply only changed rows; `NN_FINNY=0` restores full rebuilds. The user-reported tablet medians (three runs each) were 55,065 NPS old NEON, 62,320 latest default (+13.2%), and 54,607 with Finny off (about +14.1% for Finny on versus off); sparse/prefetch showed no visible gain and were not separately measured on the tablet.
- `12a06c8` — `NN_SPARSE=0` forces dense fc0; `1` forces sparse and `auto` is the default. `NN_FC0_SPARSE` remains a legacy alias; when both are nonempty, `NN_SPARSE` wins. Defaults when unset: `NN_FINNY=1`, `NN_SPARSE=auto`, `NN_PREFETCH_MODE=split`, `NN_PREFETCH_LINES=4`. Prefetch modes are `off`, `batch`, `split`, `both`, `ahead4`, `ahead8`, `ahead16`; `NN_PREFETCH_LINES` accepts 4/8/16. ARM auto uses packed sparse when at least 64 of 256 aligned 4-byte groups are zero; x86 auto stays dense, and forced sparse there uses the portable packed reference.
- `70f1723` — `sf19profile` now separates Finny dispatch/delta/rebuild/identical hits, fc0 scan/sparse/dense, and row calls/actual/logical rows by parent. It also reports 4-KiB accumulator save/restore copies, actual make/eval/no-op flushes, unflushed children, and make-flush updates whose position was never evaluated before unmake. Finny paths and make-flush updates are timed exactly; copies are sampled. The reported stack upper bound excludes no-op checks and new stack costs.

## Tablet commands (three runs per setting; take the median)

```sh
make -f fathom/Makefile CC=clang CXX=clang++ FATHOM=fathom ARCH=""
NET=nn-6abd563d6cfa.nnue
export NN_FINNY=1 NN_PREFETCH_LINES=4
unset NN_SPARSE NN_FC0_SPARSE NN_PREFETCH_MODE
for round in 1 2 3; do
  echo "round=$round default"; ./engine bench 10 "$NET"
  echo "round=$round Finny off"; NN_FINNY=0 ./engine bench 10 "$NET"
  echo "round=$round dense"; NN_SPARSE=0 ./engine bench 10 "$NET"
  echo "round=$round sparse"; NN_SPARSE=1 ./engine bench 10 "$NET"
  for mode in off batch split both ahead4 ahead8 ahead16; do
    echo "round=$round prefetch=$mode dense"
    NN_SPARSE=0 NN_PREFETCH_MODE=$mode ./engine bench 10 "$NET"
  done
done
# Repeat the loop with NN_PREFETCH_LINES=8 and 16 to compare prefetch size.
```

Use a separate binary for diagnostics; do not use profiler NPS for speed comparisons:

```sh
make -f fathom/Makefile clean
make -f fathom/Makefile CC=clang CXX=clang++ FATHOM=fathom ARCH="" PROFILE=1
NET=nn-6abd563d6cfa.nnue
NN_FINNY_STATS=1 ./engine sf19profile 10 64 "$NET"
NN_SPARSE=0 ./engine sf19profile 10 64 "$NET"
NN_SPARSE=1 ./engine sf19profile 10 64 "$NET"
NN_FINNY=0 NN_FINNY_STATS=1 ./engine sf19profile 10 64 "$NET"
# Add NN_PREFETCH_MODE=off|batch|split|both|ahead4|ahead8|ahead16 to isolate it.
```

The network path also works with the repository’s split `.part_aa`/`.part_ab` files. Every `bench 10` must report exactly **492,891** nodes and these identical counters: `sf19 rows: 12216368 for 443813 updates + 60817 refreshes (27.5259 rows/update)` and `sf19 counters: evals 407097 full evals 0 refreshes 60817 moves 443813`. Evaluations must be bit-identical across switches. On the tablet, `sf19kernels` should also report `dotprod hardware: yes` and `RESULT: MATCH`.

## Sandbox profile and stack estimate

GCC 12.2, x86-64 Xeon @ 2.60 GHz, `-O3 -march=native`, CPU 0 pinned; three interleaved runs per mode, depth 10, stride 64. Profiler counts exclude FEN setup/TT reset; global counters include setup. Default medians: 52.37 ms for **887,626** 4-KiB copies (443,813 saves + 443,813 restores; 3,467.29 MiB), and 80.95 ms for **45,161** make-flush updates that were never evaluated before unmake (out of 45,184 make flushes; 398,365 flushes at eval). The 1/16 cross-check median was 57.04 ms for copies. The 657,402 unflushed children are not all wasted: the lazy design already avoids their updates; 14,590 were the immediate child of a make flush (23.99 ms), which is a subset, not the total. No-op flushes: 1,055,767 at make (8.98 ms median) and 8,732 at eval (0.18 ms); these are excluded from the stack upper bound.

The median upper bound was **8.82% of search-only wall / 9.67% NPS ceiling** (about 133 ms; formula `p/(1-p)`), assuming all copy time and never-evaluated make-update work disappear and the stack adds zero cost. If a stack still copies parent→child once per applied move, retaining roughly half of current copy cost, the ceiling is about **7–8% NPS**; bookkeeping, cache pressure and extra copies could lower it further. This is an estimate, not a tablet speedup claim.

Default Finny profile: 60,801 search refreshes, 58,604 delta attempts (including fallbacks), 3,837 rebuilds and 1,960 identical hits; the global stats were 60,575 hits, 242 misses, 3,611 fallbacks and 1,960 identical. Refresh rows fell **3,534,789 → 1,421,241** (59.793% saved); total rows **12,216,368 → 10,102,820** (17.301% saved). Search row calls/actual rows: incremental **443,813 / 8,681,579**, Finny delta **55,004 / 1,325,219** (3,337,884 logical), rebuild **3,837 / 94,824**. With Finny off, all 60,801 search refreshes rebuilt and refresh rows were 3,534,789. Median refresh inclusive share was 8.67% on versus 11.49% off; this is profiler-only, not a speed result.

Default x86 fc0: 407,097 dense calls, zero scans/sparse calls. Forced `NN_SPARSE=1`: 407,097 scans and 407,097 portable sparse calls, zero dense calls; median sparse share 64.82% versus 10.48% dense in default. The real bench inputs had 36.755% zero aligned 4-byte groups; 407,088/407,097 evaluations (99.998%) met the ARM auto threshold. This does **not** imply ARM sparse is slower: x86 forced sparse is portable, while ARM uses NEON/DotProd. All seven prefetch modes were profiled three times with `NN_SPARSE=0`; x86 timing differences are noisy and no tablet result is claimed.

## Validation

Normal and `PROFILE=1` x86 builds passed `sf19kernels` (4 fc0 kernels, 2,051 rows each), `nnuecheck 3`, `nnuelazy`, `sf19finnycheck`, and known perfts: start d4 `197281`, Kiwipete d3 `97862`, endgame d4 `43238`, promotions d3 `9467`, promo captures d3 `62379`, middlegame d3 `89890`, black mirror d3 `9467`. Eighteen switch configurations produced identical 11-FEN evaluation output and exact 492,891 nodes/counters; UCI depth 10 matched start `cp 13 d2d4`, Kiwipete `cp -162 d5e6`, endgame `cp 101 b4f4`, promotions `cp -415 c4c5`, middlegame `cp 203 c3d5`. The exact Clang command cross-built normal and profiler as ELF64 AArch64; explicit `-mcpu=generic+dotprod` also cross-built. ARM runtime/QEMU and the physical tablet were unavailable.
