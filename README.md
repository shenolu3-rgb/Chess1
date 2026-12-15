# Chess1

## SF19 search profiling

Build a separate profiler binary (normal builds have empty instrumentation):

```sh
make clean && make PROFILE=1 ARCH=''
./engine sf19profile 10 64
```

The command runs the same eight positions as `bench 10` and prints the usual node/SF19 counters plus call counts, samples, and estimated exclusive/inclusive shares. It times one 16-call batch per `stride` batches (default 64; powers of two from 1 to 1024), with a hashed phase that varies per category, parent context and window; the first batch in each context is always sampled. Batching keeps short-call sampling branches predictable. The denominator and call counts exclude FEN setup and TT clearing; the usual SF19 counters retain the bench totals. Nested work is subtracted from exclusive shares; inclusive shares may overlap, and `avg incl ns` is the estimated inclusive time per call. `other/unattributed` includes uninstrumented work and profiler overhead. `attack detection` covers `isSquareAttacked` and SEE's `attackersTo`. An optional network path can follow the stride (or precede it). Rebuild without `PROFILE=1` for normal speed measurements.
