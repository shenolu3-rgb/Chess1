# Strength review: where the engine still loses to Stockfish

Everything below was measured on this machine, against **Stockfish built with the same network**
(`nn-6abd563d6cfa`, the net this engine defaults to), so the only variables are search and speed.
Branch tip at the time of writing: `5c3cf92`.

## Headline

| | this engine | Stockfish | ratio |
|---|---|---|---|
| bench 12 nodes/second (same net) | 267k | 817k | **3.1x** |
| nodes/second, middlegame, 1 s search | 235–262k | 536–607k | 2.3x |
| nodes/second, endgame | 430–810k | 1.2–2.0M | 2.5x |
| **depth at 1 s, middlegame** | **12–14** | **18–21** | **6–7 plies** |
| **depth at 600k nodes (equal work)** | **14–15** | **18–20** | **4–5 plies** |
| depth at 1 s, endgames | 18–25 | 22–45 | up to 20 plies |

Match, equal 30 ms/move, same net, no adjudication:

| openings | games | result | Elo |
|---|---|---|---|
| 14 (this review) | 100 | W0 D58 L42 = 29.0 % | −155 [−199, −117] |
| 60 (earlier) | 200 | W0 D131 L69 = 32.8 % | −125 [−152, −100] |

So: **roughly 140 ± 20 Elo behind Stockfish at equal time on the same network, with no wins in 300
games and 58–65 % draws.** The draws are real (30 ms/move chess is drawish and this engine is hard to
beat); the missing part is that it never converts a small edge, because it never gets deep enough to
prove one.

The decomposition matters: at *equal node count* it is still 4–5 plies behind, so **only about a
third of the gap is raw speed; two thirds is search selectivity** — the tree it chooses to search.

## What is not weak (measured, not asserted)

* **The evaluation.** Bit-exact with Stockfish on the same network, including sparse endgames
  (`sf19eval` vs Stockfish `eval`: −3890, 1497, 4826, −1438, 2156, −1 — identical). The port is right;
  there is nothing to fix here, and the 1.84x nps cost of the port is the price of the format, not a bug.
* **Move quality in quiet positions.** On 21 positions at 300 ms/move, judged by Stockfish at depth 17,
  the engine's move costs a **mean of 4.3 cp** against Stockfish's own choice (median 0, p90 17,
  worst 20), and it picks the identical move 16/21 times. No blunders in the sample.
* **Endgame conversion** (after the bare-king mate-drive fix): K+R vs K mates in 25–27 plies, K+Q vs K
  in 11, K+R+P vs K in 29 (Stockfish: 29), the reported K+R vs K+a2 game position in 33–37.
* **Time management.** No forfeits and sane usage at every control tested: 60 s+1 s (mean 2.9 s/move),
  10 s+0.1 s (528 ms), 3 s+0 (114 ms), 1 s+0 (41 ms). `go movetime 30` returns at 31.7 ms wall against
  Stockfish's 30.3.
* **Stability.** ~1,100 match games this session with no illegal move, crash or timeout.

## What is weak, in order of measured headroom

### 1. Selectivity: it needs far more nodes per ply than Stockfish (4–5 plies)

At an equal 600k-node budget Stockfish reaches depth 18–20 where this engine reaches 14–15. Two
concrete causes in `negamax`:

| | this engine | Stockfish |
|---|---|---|
| LMR table | `0.5 + log(d)·log(m)/2.25` (coef 0.44) | coef ≈ 0.77 → ~2 plies more reduction at depth 10 |
| null-move reduction | `3 + depth/6 + min(2, (eval−beta)/200)` | `4 + depth/6 + min(3, (eval−beta)/173)` |
| ProbCut | `depth ≥ 5` **and** non-PV only | `depth ≥ 3`, PV allowed |
| late move pruning | `depth ≤ 5`, `3 + d²` | `depth < 9`, divided by `improving` |
| check extension | **none at all** | extends checks with SEE ≥ 0 |
| aspiration | fixed ±30 cp, doubled on fail | adaptive `5 + |score|/4`, fractional deltas |
| LMR value adjustment | none | `+ (staticEval − alpha)/300` |

**But copying the constants does not work, and that is the most useful result in this review.** I
implemented the two biggest (LMR coefficient 0.77, null-move `4 + d/6 + min(3, …)`), measured, and got:
depth 13 → **15** at 1 s, bench tree 2,075,458 → **1,361,833** nodes (−34 %) at the same nps — and
**−1.7 Elo over 400 games [−9.4, +5.9]** (W9 D380 L11). More aggressive pruning buys depth and buys no
strength, because the lines it throws away are the ones that matter.

The same lesson came from the other direction earlier: **pawn history** (Stockfish's actual ordering
information) measured **−5.2 Elo** over 400 games. So neither the pruning constants nor the ordering
information is the missing ingredient. What is left is the third possibility: **the engine spends its
nodes less efficiently** — it sorts the whole move list at every node instead of generating in stages
and stopping at the first cutoff, so at equal depth it visits more nodes than Stockfish does.

### 2. Raw speed: 3.1x on the bench, 2.3x in real search

The row kernel is now at ~80 % of what this machine can do with random 1 KB reads (6.5 GB/s applied
against a 4.9 GB/s naive-random and 12.4 GB/s streaming ceiling), so the remaining factor is not the
kernel. It is accumulator bookkeeping: 26.6 rows per update, of which 7 are refreshes that this net's
architecture forces (a king move to another bucket invalidates every psq index, and a flat accumulator
cannot rebuild only the psq half — Stockfish's nets split the two). Closing this needs a different
network, not a different loop.

Where the time actually goes in a node (post-fix profile): accumulator 32 %, search itself ~22 %,
feature enumeration 13 %, accumulator diffing 7 %, output layers 5 %. Only a fifth of a node is chess.

### 3. Endgame technique is uneven

* K+P vs K with a distant king takes **57 plies** where Stockfish needs 33 — it wins, but it wastes
  tempi, and at 30 ms/move that wasted time is the difference between converting and not.
* K+B+N vs K is **not reliable** (one run mated in 55 plies, another drew after 52). It needs the
  defender driven to the corner matching the bishop's colour; the mate-drive term does not know that.
* The default build has **no tablebases**. Syzygy is implemented (`make syzygy`, Fathom required) but
  not built by default, so every ≤5-piece ending is played by heuristic search instead of perfectly.
  This is the single cheapest big win available for practical play.
* The bare-king mate-drive term itself is a heuristic with edges: it cannot tell when the fifty-move
  counter makes a KXK unwinnable, and it deliberately says nothing about positions where the defender
  still has a pawn (which is exactly the `R vs a2` case that started this).

### 4. Missing search machinery (relative to Stockfish 17/18)

* **Correction history**: one pawn-keyed table against Stockfish's four tables plus three
  continuation-correction levels. Tried and measured: −4.3 Elo, rejected.
* **No check extensions**, so sharp checking lines are cut at face value.
* **No verified null move** (`nmpMinPly`, `doDeeperSearch`/`doShallowerSearch`).
* **No fractional reductions** and no depth-dependent guard on them.
* **No history pruning at the root of the move picker** (staged generation, above).
* No `complexity`/`optimism`/`opponentWorsening` scaling of pruning margins (the SF 16+ refinement).

### 5. Practical / operational gaps

* **Threads**: lazy SMP only; 2 threads is worth +1 ply, and 4 threads on this 2-core box is *slower*
  than 1 (124k vs 250k nps). Fine for a phone, but there is no real parallel search.
* No MultiPV, no `Skill Level`/`UCI_LimitStrength`, no Chess960, no `UCI_ShowWDL` — not strength, but
  they limit how the engine can be used for sparring and tooling.
* Default hash 96 MB: sensible, but a phone build may want it lower.

## What I would do next, ranked by expected value

1. **Staged move picker** (TT move → good captures by SEE → killers → counter → quiets by history,
   stopping at the first cutoff). This is the only remaining structural ordering change, and the two
   experiments above (pawn history −5.2, aggressive pruning −1.7) point at *effort per node*, not
   information or depth, as the thing that is wrong.
2. **Check extensions with SEE ≥ 0.** Cheap, tactically protective, and the one classical SF feature
   this engine simply does not have.
3. **Build with Syzygy by default** and ship a few tablebases: turns KXK, KBNK, KPK and all ≤5-piece
   endings into perfect play, which is where the user's own matches are being drawn.
4. **K+B+N corner term** (bishop-colour corner) as a small addendum to the mate drive.
5. **Re-tune ProbCut/LMP/SEE margins against this engine's own tree** rather than SF's.

None of 1–5 is a constant-copying exercise; the measurements above say constant copying is worth
nothing here. Expected total if all five land: perhaps +20 to +40 Elo, which would move the engine to
roughly −100 to −120 against Stockfish — still clearly weaker, but no longer losing every game.

## Appendix: raw numbers

Depth at 1 s, per position (`ours` vs `stockfish`):

```
opening it        d13 235k nps   | d20 587k
sicilian mid      d13 240k       | d20 595k
IQP mid           d13 228k       | d20 601k
tactical mid      d12 259k       | d20 607k
kingside attack   d14 262k       | d20 536k
closed            d13 253k       | d21 633k
late middlegame   d13 258k       | d18 644k
rook endgame      d18 516k       | d22 1183k
pawn endgame      d21 522k       | d45 1956k
minor endgame     d25 812k       | d42 1653k
queen endgame     d19 432k       | d39 1265k
```

Time-to-depth, Sicilian position:

```
 100 ms   ours d9  (25k nodes)   | SF d17  (66k)
 300 ms   ours d12 (69k)         | SF d18  (196k)
1000 ms   ours d14 (149k)        | SF d21  (606k)
3000 ms   ours d15 (293k)        | SF d22  (1.77M)
```
