# Search experiments against d42e794

All variants used the same split NNUE, one search thread, no opening book or
Syzygy probes, and a native optimized Linux build. V1–V5 are **individual**
changes to V0, not successive additions. WAC is Win at Chess (300 positions),
BK is Bratko–Kopec (24). Counts indicate agreement with an EPD `bm` move.

| Variant | WAC 5k nodes | BK 10k | BK 100k | 1,500 nodes/move W–D–L vs V0 |
|---|---:|---:|---:|---:|
| V0 stable | 187 | 15 | 17 | — |
| V1 diagnostics off | 187 | 15 | 17 | 22–36–22 |
| V2 pin-aware exchange evaluation | 193 | 15 | 15 | 18–42–20 |
| V3 protect checking captures at all quiescence plies | 195 | 14 | 17 | 26–34–20 |
| V4 mate-distance pruning | 187 | 15 | 17 | 22–36–22 |
| V5 staged move picker | 185 | 14 | 17 | 29–33–18 |
| V6 all five | 194 | 14 | 17 | 20–31–29 |
| V7 selected candidate | 201 | 15 | 18 | 25–33–22 |

V1 matched V0 in move, completed depth and nodes on all 348 searches. V2 gained
six WAC answers without dropping any, but lost two BK answers at 100k. V3 gained
11 WAC answers and lost three. V5 had the best game screen despite fewer WAC
answers. The 40 opening pairs (offset 200) were reused across variants; these
small, multiple comparisons are for selection only. They don't identify a
single cause of V6's negative match estimate or establish a winning variant.

## Root search and selection

On BK.10, V6 tried ...Ne5 four plies shallower at depth 11. The reduced search
failed low after one node and did not trigger a full-depth retry. These trials
changed the root late move reduction policy, not the evaluation. All used the
optimized V6 move generation, ordering and principal variation validation.

| Trial | WAC 5k | BK 100k | First completed depth with ...Ne5 | Cumulative nodes |
|---|---:|---:|---:|---:|
| V0 reference | 187 | 17 | 13 | 302,002 |
| Unchanged reductions | 194 | 17 | 13 | 431,950 |
| Halve root reductions | 197 | 17 | 11 | 136,747 |
| Protect first three moves | 199 | 16 | 12 | 243,805 |
| Protect direct threats | 202 | 18 | 10 | 55,355 |
| Protect direct threats + limit checking capture exception (V7) | 201 | 18 | 10 | 69,311 |

V7 protects direct attacks on higher-value pieces at the root. It limits the
exception for otherwise pruned checking captures to the first quiescence ply,
trading one WAC answer for less speculative search and a better exploratory
match than the unlimited version (22–33–25). The suites informed selection,
so the timed puzzle scores below are **not** independent validation.

## Timed comparisons

| Test, 100 ms/move | V0 | V7 |
|---|---:|---:|
| WAC, one pass | 242/300 | 248/300 |
| WAC wall nodes/s | 373,619 | 384,741 |
| BK, five passes | 75/120 | 90/120 |
| BK wall nodes/s | 337,326 | 341,957 |
| BK median completed depth | 10 | 9 |

The WAC net gain was 14 gained and eight lost. Neither build returned ...Ne5
in any 100 ms trial. The BK repeats measure timing variation, not 120 distinct
positions. Speed is machine-dependent; higher throughput need not translate to
greater depth or playing strength.

## Fixed depth

`bench 9`, three runs per variant in rotating order. Timing columns are medians.

| Build | Nodes | Seconds | Nodes/s |
|---|---:|---:|---:|
| V0 | 312,328 | 1.122 | 278,367 |
| V1 | 312,328 | 1.113 | 280,618 |
| V2 | 342,343 | 1.199 | 285,523 |
| V3 | 298,431 | 1.054 | 283,141 |
| V4 | 312,328 | 1.067 | 292,716 |
| V5 | 316,737 | 1.101 | 287,681 |
| V6 | 319,811 | 1.128 | 283,520 |
| V7 | 262,241 | 0.919 | 285,354 |

Short timings are noisy even for V0/V1/V4 with identical node totals. V7's
smaller tree is specific to this benchmark. On BK.10 at depth 11 V7 used
131,985 nodes, including 53,349 quiescence nodes and 1,024 rescued checking
captures. There were 794 full-depth retries after 38,155 reductions, 14,112
main-search TT hits and 11,199 first-move cutoffs out of 14,165 beta cutoffs.

## Paired games at 100 ms/move

| Opponent: V0 | Opening offset | W–D–L | Score | Relative Elo (paired 95% CI) |
|---|---:|---:|---:|---:|
| V6 | 0 | 36–219–45 | 48.50% | −10.4 [−28.5, +7.6] |
| V7 | 300 | 49–210–41 | 51.33% | +9.3 [−9.7, +28.3] |

V7 was chosen before playing the second set. These are separate samples, not
a direct V7–V6 match. Neither estimate rules out parity. V7's pair counts for
0, ½, 1, 1½ and 2 points per opening were 1, 26, 89, 32 and 2. All 90 decisive
games were adjudicated; 15 draws reached the ply cap. See README for rules.
Given the observed pair variance, a two-sided 5% test at 80% power would need
roughly 140 games for a 40 Elo difference, 554 for 20 or 2,212 for 10.

To repeat the holdout, build d42e794 and the candidate with the same flags.
Use the opening file linked in README (SHA-256 after extraction:
`aaff4943ed436256d28ac96e252838caf9141132c3fb90369ac43a395a1447de`).

```sh
unset SYZYGY_PATH
python3 tests/match.py /tmp/baseline ./engine popularpos_lichess.epd --offset 300 --pairs 150 --movetime 100 --jobs 2
```

## V8 vs V7

V7 is `35ce353`. The intermediate **cache-only** build changes depth-zero TT
bound eligibility, not move generation or evaluation. V8 adds performance
changes to that build. V7 allowed a deeper quiescence result to bypass the
first-ply checking-capture exception. On WAC.012 a deep search followed by a
first-ply search gave −305 cp instead of +208 cp. With the fix, both policies
reproduce their cold scores in either order. The audit's 11 discrepancies in
that warm/cold check disappeared.

### Equivalence and speed

Optimized native Linux x86-64 builds, one search thread. Median of four
interleaved `bench 11` runs per build:

| Build | Nodes | Seconds | Nodes/s |
|---|---:|---:|---:|
| V7 | 1,405,322 | 4.439 | 316,592 |
| Cache-only | 1,275,323 | 3.916 | 325,738 |
| V8 | 1,275,323 | 3.341 | 381,779 |

V8 gained **17.2% throughput** over cache-only with the same tree size. The
larger time difference against V7 includes the different search tree. V8 and
cache-only agreed on best move, score, completed depth, nodes and the recorded
PV prefix in all 417 fresh searches (300 WAC at 5k, 24 BK at 100k and 93 game
and opening positions at 80k). Raw NNUE and centipawn outputs matched V7 on
5,244 distinct FENs. Lazy and incremental accumulator checks passed. AArch64
baseline and Cortex-A76 translation units compiled; isolated ARM kernels were
checked under emulation, not benchmarked on an Android device.

In a separate direct comparison using `tests/quality.py` on WAC (one timed
pass, alternating order, fresh state), V7 → V8:

| Limit | V7 | V8 | Newly correct / lost |
|---|---:|---:|---:|
| 5,000 nodes | 201/300 | 203/300 | 2 / 0 |
| 100 ms | 246/300 | 250/300 | 6 / 2 |

The fixed-node gains were WAC.001 and WAC.136. Timed results vary by run;
reference-move counts on this development suite do not measure Elo.

### Paired match against V7

V8 scored **58 wins, 198 draws and 44 losses** (52.33%) over 150 fresh opening
pairs, 100 ms per move. Estimated relative Elo **+16.2**, approximate paired
95% interval **[−3.5, +36.0]**. The result favours V8 but does not establish
an Elo improvement. Pair counts for 0, ½, 1, 1½ and 2 points were 2, 22, 89,
34 and 3. There were 100 adjudications, two checkmates, 185 rule/position
draws and 13 draws at the ply cap. Both engines used one thread, Hash 16 MiB
requested, book and tablebases off. The test used the match harness with
additional move logging; all 300 PGNs were replayed to check legality.

```sh
unset SYZYGY_PATH
python3 tests/match.py /tmp/v7 ./engine popularpos_lichess.epd --offset 500 --pairs 150 --movetime 100 --jobs 2
```
