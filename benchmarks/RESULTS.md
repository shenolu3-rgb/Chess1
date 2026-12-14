# Benchmarks and regression results

Machine: 2 vCPU Xeon @2.6 GHz, AVX2 (no AVX-512/VNNI), g++ 12.2, `-O3 -march=native`.

**Node counts, perft totals and eval values are deterministic; wall time and nps are not.** This box
is shared: the same binary measured 39 s and 56 s for `bench 15` in different sessions. Compare node
counts first and treat time only as a within-session indicator (the timings below are from
back-to-back, interleaved runs on the same machine state).

Everything here is produced by `tests/run_suite.sh`:

```bash
tests/run_suite.sh baseline            # portable build (no -march flag)
ARCH=-march=native tests/run_suite.sh  # what was used for the numbers below
```

It builds the engine (with Fathom/Syzygy when `fathom/` is present), runs the perft suite, both NNUE
self-checks, an en-passant/hash differential, the Stockfish eval comparison and `bench 15`, writes
the log to `tests/out/<label>.txt` and fails loudly if anything is not a clean pass.

Files:

| file | what it is |
|---|---|
| `tests/perft_suite.cpp` | 21 positions, 30,247,548 nodes: the standard CPW set plus the talkchess en-passant / castling / underpromotion set |
| `tests/ep_enpassant_diff.cpp` | differential test: the bitboard `hasLegalEnPassant()` against a verbatim copy of the old Board-copying one, plus incremental-hash-vs-recomputed-hash, over ~108k random positions per seed |
| `tests/fens.txt`, `tests/sf_expected.txt` | 43 positions; 41 of them with the internal-unit evaluation Stockfish master `84eda06` computes on the same net (it prints none when the side to move is in check) |
| `tests/compare_eval.py` | compares `engine sf19eval` with that oracle |

---

## Results per stage

| | perft | `nnuecheck 3` | `nnuelazy` | EP/hash diff | eval vs SF | `bench 15` nodes | `bench 15` time |
|---|---|---|---|---|---|---|---|
| **baseline** | 30,247,548 ok | 7/7, 862,406 checks, 0 mism | 302,492 makes, 0 mism | 0 mism | 41/41 | **11,472,097** | 39.5 s / 39.4 s |
| + 1. TT key | 30,247,548 ok | same | same | same | 41/41 | **10,125,665** | 31.0 s / 33.1 s |
| + 2. bounds | 30,247,548 ok | same | same | same | 41/41 | 10,125,665 | 33.1 s / 34.3 s |
| + 3. EP check | 30,247,548 ok | same | same | same | 41/41 | 10,125,665 | 33.1 s / 35.1 s |

Stage 1 is the only stage that changes how much search happens: **-11.7 % nodes, -13 % wall time**
on `bench 15`, with the evaluation bit-identical to Stockfish on all 41 oracle positions. Stages 2
and 3 change no node count at all, which is the point: they are safety and cost fixes, not search
changes.

Search-score spot checks (fixed depth, fresh process per position, `tests/`-style UCI driver):

| position | baseline | after stage 1 |
|---|---|---|
| `k7/8/8/8/8/8/8/KR6 w - - 0 1` (KRK, clock 0) | mate 7 | mate 7 |
| same, clock 89 / 90 / 99 | cp 0 | cp 0 |
| `8/8/8/8/8/8/8/K6k w - - 99 1` | cp 0 | cp 0 |
| `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1`, depth 18 | cp 5, `b4f4` | cp 5, `b4f4` |
| `rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8`, depth 18 | cp 555, `d7c8q` | cp 556, `d7c8q` |
| `4k3/8/8/8/8/8/4P3/4K3 w - - 0 1`, depth 18 | cp 1213, `e1f2` | cp 1202, `e1d2` |
| `r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5`, depth 18 | cp 85, `c2c3` | cp 98, `d2d4` |

The last two differ because a different transposition table means a different search tree; both moves
win and the scores agree to within a few centipawns. This is the normal consequence of changing a
cache key and it is not a regression — the draw-rule positions above, which are what the key
actually has to get right, are unchanged move for move.

## Stage 1 — the transposition-table key no longer contains the fifty-move clock

`ttKey()` was `hash ^ zRule50[halfmoveClock]`, i.e. the same position reached at a different clock
was a different entry, for up to 100 copies of the table. The key is now the position alone, except
for `halfmoveClock >= 90`, where the clock stays in the key.

Correctness: a fifty-move draw is decided at node entry (`halfmoveClock >= 100`) before any probe, so
the search result does not depend on the key; the only thing a shared entry can carry across clocks
is a bound computed in a subtree where the draw was reachable. Within the last 10 plies of the count
that cannot happen any more because those entries are kept separate. Stockfish does not even do that
— it keeps the clock out of the key entirely and simply refuses to store draw-ish scores, and only
probes WDL tablebases when `rule50_count() == 0`.

Measured: `bench 15` 11,472,097 → 10,125,665 nodes (-11.7 %), 39.4 s → 32 s.

## Stage 2 — overflow guards for the SF19 accumulator buffers

Three silent-truncation paths, all of which corrupt the accumulator instead of failing:

1. `s19ThreatTuples()` and `s19PairTuples()` stop at their capacity and say nothing. The local
   (per-move) list in `s19ApplyMove()` is capped at `S19_MAX_LOCAL`; a truncated local list is not a
   superset of the changed features, so the diff leaves rows behind and every later score is wrong.
   Both functions now report truncation, and any of the four enumerations doing it makes
   `s19ApplyMove()` rebuild both perspectives from scratch instead of applying a partial diff.
2. `S19_MAX_ROWS` was 512 with a comment ("worst case ~150 features") rather than from the caps. It
   is now 2048, sized from the caps: a refresh needs at most 32 + 1024 + 512 = 1568 rows and an
   incremental update at most 2 × (7 + 384 + 384) = 1550, so the asserts that follow can never fire.
   Row pushes are bounds-checked as well and fall back to a rebuild if they ever would.
3. The full refresh has nothing to fall back to, so its threat enumeration overflow is an `assert`
   (the bound is structural: a tuple is one (attacker, target) pair and a piece has ≤ 15 enemy
   targets, so 16 × 15 = 240 < 512).

Demonstrated, on purpose-built scratch copies (`/tmp`, not committed):

| build | `nnuelazy` |
|---|---|
| `S19_MAX_LOCAL` forced to 4, **without** the fallback (the old behaviour) | **FAIL**: 112,349 mismatches in 302,492 makes |
| `S19_MAX_LOCAL` forced to 4, **with** the fallback | PASS, 0 mismatches |
| full-refresh threat cap forced to 4 | `Assertion '!truncated && "full threat enumeration exceeded its cap"' failed` |

So the hazard is real, the guard repairs it, and the self-checks are sensitive enough to catch it.
Nothing changes on real positions: the node count and the refresh counters are bit-identical.

## Stage 3 — `hasLegalEnPassant()` works on bitboards instead of copying the board

It used to do `Board tmp = b;` per candidate pawn (7,248 bytes each, `sizeof(Board)`), patch two
piece bitboards and recompute the occupancies, only to ask "is this king attacked". The occupancy and
the enemy pawn set are now parameters of the attack test, so the whole question is answered with a
handful of bitboard operations: 53.7 ns → 5.0 ns per call.

It is only called when an en passant square is set (~2 % of positions), so this is worth about 0.1 %
of the search — the reason to do it is that it is a landmine: any future work that moves the
accumulators into `Board` (where they logically belong) would have made it a copy of *everything*.

Verified by differential test against the old implementation: 6,000 en-passant positions over
~324k random-game positions, 0 mismatches, and the incrementally maintained Zobrist key agrees with a
from-scratch recompute in every one of those positions (that key includes the zEP term that this
function decides).
