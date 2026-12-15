# Chess1

A single-file UCI chess engine (C++17) with a Stockfish-19 network file, Syzygy tablebase support
through Fathom, and an x86 as well as an ARM build. `chess_engine_nnueSF.cpp` is the whole engine;
`tests/run_suite.sh` is the regression suite (perft, accumulator self-checks, transposition-table
invariants, en-passant/hash differential, evaluation against a frozen Stockfish oracle, benchmark); `REVIEW.md` and
`benchmarks/RESULTS.md` hold the review and the measurements behind the changes made from it.

## Building

```
make CC=clang CXX=clang++ FATHOM=fathom ARCH=""        # tablet / portable: no -march
make CC=gcc   CXX=g++   FATHOM=fathom                  # desktop: -march=native by default
```

`ARCH=` (empty) keeps the binary free of instructions that the host may not have. `FATHOM` points at
a Fathom checkout and defaults to a flat `fathom/`; say `FATHOM=third_party/fathom` (or any path) for
another layout.

Two environment variables are read once at startup and change nothing unless set: `NN_NO_DOTPROD=1`
forces the portable first layer (see below), and `NN_PREFETCH_LINES=4|8|16` sets how many 64-byte
lines of each weight row the accumulator row batches prefetch — 4 is the default and the value that
measured best on x86, 16 prefetches the whole 1 KB row.

## Memory: the Hash cap

On Linux and Android the requested `Hash` is clamped to 25% of `MemAvailable` from `/proc/meminfo`,
and one line says so:

```
info string Hash capped to 448 MB (requested 4096 MB, available 1793 MB)
```

The reason: Android does not fail a too-large allocation. It hands out the pages and then the
low-memory killer kills every app on the device when the search touches them, so `Hash 4096` on a
3 GB tablet takes the tablet down instead of printing an allocation error. A quarter of
`MemAvailable` is deliberate -- that number already counts reclaimable page cache, so it is
optimistic, and the table is touched in a search pattern that keeps little of it hot; a quarter
leaves the rest for the kernel, the other apps, the network file and the search stacks, and still
allows 300-450 MB on a 3 GB tablet, three to four times the 96 MB default. Nothing changes for a
request below the cap (`Hash 1`, `Hash 64` and `Hash 96` are unaffected on any machine with 384 MB
free), and nothing changes at all where the file cannot be read or on other platforms -- there the
engine behaves exactly as before and an allocation failure is reported as before.

`memcap` reports what the cap would do and allocates nothing, which is the way to check the logic on
a device without risking the device:

```
$ printf 'uci\nmemcap\nquit\n' | ./engine_nnueSF | grep memcap
info string memcap: MemAvailable 1793 MB, Hash cap 448 MB (25% of MemAvailable), Hash now 96 MB; this command allocates nothing
```

`CHESS_MEMINFO=<path>` points the reader at another file, which is how the clamp is tested with
synthetic values.

## Running the suite

```
ARCH="" CC=clang CXX=clang++ ./tests/run_suite.sh tablet       # tablet
ARCH=-march=native ./tests/run_suite.sh desktop                # x86, timings only comparable within a box
```

It needs a C++17 compiler (`CXX`, default `g++`), a C compiler for Fathom's `tbprobe.c` (`CC`,
default `gcc`), `python3` for the eval comparison, and the network file `nn-6abd563d6cfa.nnue` with
its `.part_aa`/`.part_ab` pieces in the repo root. Fathom is optional: without it the Syzygy parts
are skipped and everything else still runs. Sections: perft, `nnuecheck`, `nnuelazy`, the
en-passant/hash differential, `sf19kernels`, the transposition-table invariants, the 41-position
comparison against the frozen Stockfish oracle, and `bench 15`. It exits non-zero unless every section is a clean pass, and logs the lot to
`tests/out/<label>.txt`.

The transposition-table invariants are also worth running on their own while changing anything in
the table, because they build the engine into a test harness and take a fraction of a second:

```
g++ -O2 -std=c++17 -pthread -I. tests/tt_test.cpp -o tt_test && ./tt_test
```

`ARCH=`/`CXX=` apply as above (on the tablet: `clang++ -O2 -std=c++17 -pthread -I.`). It prints
`RESULT: PASS` or the individual violations, uses only `probeTT()`/`storeTT()` -- no engine behaviour
is changed by being tested -- and checks that a probe never reports a hit for another position, that
a hit carries the fields stored for that position, that no two entries end up with the same key (with
four threads and the stripe locks engaged), that a shallow store cannot evict the deeper entry of a
different position, and that `Hash N MB` allocates exactly N MB.

## ARM: dot-product first layer

On AArch64 the first hidden layer (`fc0`, 32 rows x 1024 int8 weights against 1024 uint8
activations) uses the ASIMD dot-product instruction (FEAT_DotProd, `asimddp` in `/proc/cpuinfo`)
when the CPU has it: one `SDOT` multiplies 16 signed bytes pairwise into four int32 lanes, where the
portable loop gets a few multiply-adds per instruction. The kernel carries its own
`__attribute__((target("+dotprod")))`, so it does not depend on `-march`, and it is selected once at
startup from `HWCAP_ASIMDDP` (`getauxval`). Everything stays inside `#if defined(__aarch64__)`:
x86 builds and their AVX2/VNNI/SSSE3 paths are unchanged, and the portable loop remains the fallback
on any CPU without the feature.

- `NN_NO_DOTPROD=1` (any value not starting with `0`) forces the portable loop, so the two paths can
  be compared with one binary.
- `./engine_nnueSF sf19kernels` runs every first-layer kernel in the binary against an independent
  64-bit reference and prints `MATCH`/`MISMATCH` per kernel plus `first layer in use: ...`. This is
  the check that covers the ARM instruction, which the rest of the suite cannot reach on x86.
- The activations are read as signed, which is exact because the transform produces at most 127
  (`((lo*hi) >> 9)` with both halves clipped to `[0,255]`); `sf19kernels` checks that bound at run
  time.

### Measured on the tablet

Lenovo Tab M10 (3rd gen), Android/Termux, clang, `ARCH=""`, `bench 13` (identical node count
4,504,680 in both modes), three alternating runs each:

| first layer | run 1 | run 2 | run 3 | median | nps |
|---|---|---|---|---|---|
| portable (`NN_NO_DOTPROD=1`) | 108.4 s | 108.7 s | 108.3 s | **108.4 s** | ~41.5 k |
| dot-product | 91.9 s | 93.8 s | 89.4 s | **91.9 s** | ~49.0 k |

About 15 % less time for the same search. `sf19kernels` reports both kernels `MATCH`,
`first layer in use: dotprod`, and `portable` under `NN_NO_DOTPROD=1`; `nnuecheck 3`, `nnuelazy` and
`perft 5` (4,865,609) are unchanged. Timings on that device drift with thermal throttling
(`sf19speed` was too noisy to use), so the figure above is the median of the interleaved runs.
