# Chess1

## SF19 search profiling

Build a separate profiler binary (normal builds have empty instrumentation):

```sh
make clean && make PROFILE=1 ARCH=''
# Termux/tablet, if Fathom sources are at fathom/:
# make -f fathom/Makefile CC=clang CXX=clang++ FATHOM=fathom ARCH='' PROFILE=1
./engine sf19profile 10 64
```

The command runs the same eight positions as `bench 10` and prints the usual node/SF19 counters plus call counts, samples, and estimated exclusive/inclusive shares. It times one 16-call batch per `stride` batches (default 64; powers of two from 1 to 1024), with a hashed phase that varies per category, parent context and window; the first batch in each context is always sampled. Batching keeps short-call sampling branches predictable. Finny refresh dispatch, delta attempts (including fallbacks), from-scratch rebuilds and identical-copy hits are timed exactly; so are incremental updates flushed at `makeMove`. Accumulator save/restore copies remain sampled. The denominator and call counts exclude FEN setup and TT clearing; the usual SF19 counters retain the bench totals. Nested work is subtracted from exclusive shares; inclusive shares may overlap, and `avg incl ns` is the estimated inclusive time per call. `other/unattributed` includes uninstrumented work and profiler overhead. `attack detection` covers `isSquareAttacked` and SEE's `attackersTo`. An optional network path can follow the stride (or precede it). Rebuild without `PROFILE=1` for normal speed measurements.

The report separates `fc0 scan`, `fc0 sparse` and `fc0 dense`; row calls, actual/logical rows and time are split into incremental, Finny delta and rebuild parents. It also reports 4-KiB accumulator save/restore copies, actual make/eval/no-op flushes, unflushed children, and make-flush updates whose position was never evaluated before unmake. The `per-ply stack upper bound` sums sampled copy time and exactly timed never-evaluated make updates (copy excluded from those updates); it is not a speed prediction and excludes stack bookkeeping, cache effects and no-op checks. The `make->unflushed child` subset is shown separately: a parent flushed at make whose immediate child never applied its update may still be evaluated later.

## SF19 row timing

```sh
./engine sf19rowbench [netfile] [rows-per-case]
# example: ./engine sf19rowbench nn-6abd563d6cfa.nnue 16384
```

This separate microbenchmark uses real feature weights, prints three runs and their median in ns/row, and checks every result against a portable int16 reference. `hot` cycles eight distinct 1-KiB rows after warming them; `cold` traverses a separate 128-MiB eviction buffer before each trial (outside the timer) and selects unique rows from the combined 129-MiB feature tables. Group 1 is a single row; 8/32 use two perspectives and 128 uses one refresh perspective. `none` is the raw kernel, `all-N` prefetches N 64-byte lines of every row before the batch, and `ahead-D` prefetches D rows ahead in chunks (four lines unless `xN` is shown). The benchmark does not change the engine's SF19 counters or search behavior.

The search uses `NN_PREFETCH_MODE=split` by default: hint added/removed rows during discovery, then hint only rows not already hinted before applying. `both` reproduces the old discovery-plus-batch duplicate, `batch` hints every row only at application, `off` disables hints, and `ahead4`, `ahead8`, `ahead16` test chunked lookahead without discovery hints. `NN_PREFETCH_LINES` selects 4 (default), 8 or 16 64-byte lines per row. To compare on a tablet, run three rounds and take the median for each mode/size; every run must still report 492891 nodes and identical `sf19` counters:

```sh
for round in 1 2 3; do
  for mode in split both batch ahead4 ahead8 ahead16 off; do
    NN_PREFETCH_MODE=$mode NN_PREFETCH_LINES=4 ./engine bench 10 nn-6abd563d6cfa.nnue
  done
done
# Repeat the loop with NN_PREFETCH_LINES=8 and 16 to compare size.
```

## SF19 fc0 input sparsity

```sh
./engine sf19fc0stats 10 nn-6abd563d6cfa.nnue
```

Runs the same eight search positions as `bench 10` and reports aligned zero 4-byte and 16-byte input groups, zero bytes, the per-evaluation distribution, and contiguous zero-run lengths before fc0. The scan is disabled for ordinary `bench`/UCI runs; it does not change SF19 counters or evaluations.

ARM auto mode uses packed sparse fc0 when at least 64 of 256 aligned 4-byte groups are zero (25%); otherwise it uses the dense kernel. `NN_SPARSE=0` forces dense, `1` forces sparse (portable if NEON is disabled), and `auto` restores the default. `NN_FC0_SPARSE` remains a backward-compatible alias; if both are nonempty, `NN_SPARSE` wins. `NN_FC0_SPARSE_MIN=0..256` changes the auto threshold. x86 stays dense by default; forcing sparse there uses the portable packed reference. `sf19kernels` compares packed sparse kernels to independent portable dense and row-major sparse references. Defaults when unset: `NN_FINNY=1`, `NN_SPARSE=auto`, `NN_PREFETCH_MODE=split`, `NN_PREFETCH_LINES=4`.

```sh
./engine sf19fc0bench nn-6abd563d6cfa.nnue 10000
# Independent tablet A/Bs; run each command three times and take the median NPS.
NET=nn-6abd563d6cfa.nnue
export NN_FINNY=1 NN_PREFETCH_LINES=4
unset NN_SPARSE NN_FC0_SPARSE NN_PREFETCH_MODE
for round in 1 2 3; do
  echo "round=$round sparse=auto prefetch=split"; ./engine bench 10 "$NET"
  echo "round=$round finny=0 sparse=auto prefetch=split"; NN_FINNY=0 ./engine bench 10 "$NET"
  echo "round=$round sparse=0 prefetch=split"; NN_SPARSE=0 ./engine bench 10 "$NET"
  echo "round=$round sparse=1 prefetch=split"; NN_SPARSE=1 ./engine bench 10 "$NET"
  for mode in off batch split both ahead4 ahead8 ahead16; do
    echo "round=$round sparse=0 prefetch=$mode"
    NN_SPARSE=0 NN_PREFETCH_MODE=$mode ./engine bench 10 "$NET"
  done
done
```

`sf19fc0bench` reports medians for portable/active dense and portable/NEON/DotProd sparse kernels (when available), using real network weights, dense and 37%-zero synthetic inputs, and the eight bench FENs. Sparse timings include the one-time-per-evaluation group scan. For separate profiler runs: `NN_SPARSE=0 ./engine sf19profile 10 64 "$NET"`, `NN_SPARSE=1 ./engine sf19profile 10 64 "$NET"`, and `NN_FINNY=0 NN_FINNY_STATS=1 ./engine sf19profile 10 64 "$NET"`; add `NN_PREFETCH_MODE=...` to isolate prefetch. Do not use profiler NPS for speed comparisons.

## SF19 Finny refresh cache

A refresh normally rebuilds the whole accumulator when a king leaves its bucket/orientation or a material block changes. Finny keeps the last accumulator and position for each thread, perspective, king bucket, orientation and material block (384 entries, about 846 KiB per thread). A miss builds from scratch; a hit copies an identical accumulator or applies only changed piece-square, pawn-pair and threat rows. Large differences (more than 16 squares), local-list overflow, or a diff that would apply at least as many rows as a full rebuild use the full path. Successful network reloads invalidate entries lazily. `NN_FINNY=1` (default) enables it; `NN_FINNY=0` restores from-scratch refreshes for an A/B run.

```sh
./engine sf19finnycheck nn-6abd563d6cfa.nnue 64 256 12345
./engine sf19finnystats 10 nn-6abd563d6cfa.nnue
NN_FINNY=0 ./engine sf19finnystats 10 nn-6abd563d6cfa.nnue
# The stats can also be added to ordinary bench output:
NN_FINNY_STATS=1 ./engine bench 10 nn-6abd563d6cfa.nnue
# Search A/B: run each three times and take the median NPS.
NN_FINNY=0 ./engine bench 10 nn-6abd563d6cfa.nnue
NN_FINNY=1 ./engine bench 10 nn-6abd563d6cfa.nnue
```

`sf19finnycheck` checks targeted slider/pawn/en-passant/castling/material-block transitions, network reload invalidation, and seeded legal random games (alternating eager/lazy updates). It compares cached and incremental accumulators against an independent full recompute, and checks that identical hits read zero rows. `sf19finnystats` runs the same eight positions as `bench 10`: it reports hits/misses/fallbacks/identical hits, logical versus actually applied feature rows for refreshes, and the same totals including incremental updates. Fallbacks and identical hits are subsets of hits. The usual `sf19 rows` and counters remain unchanged; total `before` is the baseline full-refresh row count, not a separate benchmark run. The stats are opt-in and do not change evaluations or search behavior.
