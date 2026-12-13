# Chess1 V7 audit — 13 December 2026

**Build:** `35ce353` vs [Stockfish a0eb0b756e](https://github.com/official-stockfish/Stockfish/tree/a0eb0b756e) with the same `nn-6abd563d6cfa.nnue`. Linux Xeon, one thread, Hash 16 MiB requested (V7 rounds to 12 MiB), no book or tablebases. V7 native optimized build; Stockfish x86-64-avx512. The reference is a diagnostic comparator, not a ground-truth oracle. No engine or PR changes. `games.pgn` has all 40 games and eight annotated decisions.

## 1. Confirmed inconsistency: quiescence cache

V7 protects otherwise pruned checking captures at the first quiescence ply only. Both policies write depth-zero transposition table (TT) entries without identifying the policy. A deeper result can therefore answer a first-ply query before it sees a sacrifice. See `chess_engine_nnueSF.cpp` lines 3258–3264, 3296, 3322 and 3331.

**Reproduction:** load the NNUE, initialize board, position history and search, and use a 1 MiB empty TT. At this FEN (WAC.012, Black to move, answer `Qxf3+`):

```
4k1r1/2p3r1/1pR1p3/3pP2p/3P2qP/P4N2/1PQ4P/5R1K b - - 0 1
```

1. Call `quiescence(b, -INF_SCORE, INF_SCORE, 3, 1)` → −305 cp.
2. Repeat with the last argument 0 and the same table → −305 cp.
3. Clear the TT; repeat step 2 → +208 cp.

These are internal subsearch scores, **not** full-game evaluations. The deliberate warm/cold test produced 11 mismatches among the non-check positions screened from WAC. In ordinary 30k-node searches across 93 positions, counters recorded 10,018 deeper-to-first and 994 first-to-deeper cross-policy TT returns. That counts reuse, not erroneous moves. A temporary probe declining cross-policy depth-zero bound cutoffs changed 0/93 best moves at 30k and four WAC moves at 5k: WAC.001 and WAC.136 became correct, none became incorrect (201 → 203). The probe's unmodified mode matched all 300 baseline moves, depths, nodes and scores.

**Next:** separate depth-zero bound eligibility, preserve safe evaluation and ordering reuse, test both warm-up orders, and repeat against V7. Do not infer an Elo gain from this fix.

## 2. Speed and search quality are both limiting factors

| Test | V7 | Reference |
|---|---:|---:|
| Win at Chess, 5,000 nodes | 201/300 | 211/300 |
| Win at Chess, 60 ms | 238/300 | 252/300 |
| Median nodes per 60 ms WAC search | 22,016 | 56,394 |
| 93 positions at 80k, aggregate wall nodes/s | 341,838 | 852,707 |
| Median reported depth at 80k | 11 | 15 |
| Move agreement with reference at 250k | 64/93 | 77/93 |

WAC runs alternated first engine and reset state per position. At 5k, 25 answers were unique to V7, 35 to the reference. This suite informed V7 development. Node counting, depth conventions, evaluation scaling and early termination differ between engines. Same-network does not mean identical search evaluations. Reference agreement favours the reference and missing agreement is not necessarily an error.

**CPU samples:** `bench 13` with a temporary symbolized build, 2,916 SIGPROF samples, classified by inlined function names. Approximately 51.5% in NNUE update/feature work, 18.0% in output inference, 5.1% in move picking, 2.7% in TT routines and 2.3% in exchange evaluation. Unknown samples 3.3%. Combined NNUE share was also about 69% at depth 11. Depth 13 logged 3.73M nodes, 3.18M incremental evaluations and 578,495 side refreshes. This is not an estimate of removable overhead. Profile ARM separately before optimizing the tablet; start with changed threat features, accumulator row traffic and rebuilds. Require identical NNUE outputs and deterministic searches.

## 3. What the search actually did

Sample: 40 further openings plus 53 non-check game positions at plies 20, 40 and 60, with at least three legal moves. These are related observations. Fresh searches, 80k each, 7.44M counted nodes. Instrumented and unmodified builds matched on move, score, depth and nodes for all 93.

| Measure | Result |
|---|---:|
| Quiescence nodes reported | 3,033,811 (40.8%) |
| Main TT hits / main probes | 863,167 / 4,406,096 (19.6%) |
| Main TT immediate returns / probes | 170,678 / 4,406,096 (3.9%) |
| Cached static evaluations reused in main search | 618,712 |
| First legal move caused cutoff / move-loop beta cutoffs | 755,861 / 915,525 (82.6%) |
| Reduced moves | 2,118,733; mean reduction 2.09 plies |
| Full-depth retries | 24,551 (1.16% of reductions) |
| Retried moves still above alpha | 15,435 (62.9% of retries) |
| Rescued checking captures | 115,823 |
| Aspiration retries | 71 low, 88 high |

A low retry rate cannot measure how many promising moves were falsely rejected. At a separate 30k cap, 28.0% of counted nodes fell after the last completed iteration. That work can update ordering and the TT; it is not necessarily wasted. At 30k, almost 3M history-pruning candidates were tested, but the most negative eligible combined score was only −408 against a threshold of −3,500 or lower. History pruning never fired at 80k either. Test longer games before changing thresholds.

**Evaluation:** raw side-to-move NNUE vs V7 at 80k: Pearson r = 0.901, median absolute difference 26 cp. Against Stockfish at 250k: r = 0.866, median 31 cp. Restricting to the 40 opening positions drops the latter correlation to 0.412 (narrower score range). V7 search vs reference at 250k: errors over 100 cp fell from 14/93 at 5k to 7/93 at 80k; median absolute difference remained 16 cp. This does not isolate network error from tactical search, scaling or reference error.

## 4. One-at-a-time pruning experiments

Temporary builds, 32 positions at depth 8 (16 openings and 16 game positions, 360,656 baseline nodes). Ratios use summed nodes. Separate WAC test at 5,000 nodes. Gains/losses are answer changes from V7, **not** game wins/losses. Tree changes interact; ratios cannot be added.

| Disabled | Depth-8 nodes / V7 | WAC | Gained / lost |
|---|---:|---:|---:|
| Nothing | 1.00× | 201 | — |
| Reverse futility | 2.03× | 181 | 4 / 24 |
| Razoring | 1.01× | 199 | 1 / 3 |
| Null move | 1.13× | 199 | 0 / 2 |
| ProbCut | 1.01× | 201 | 0 / 0 |
| Internal iterative reduction | 1.06× | 200 | 1 / 2 |
| Quiet futility | 1.23× | 207 | 10 / 4 |
| Capture SEE pruning in main search | 1.11× | 204 | 9 / 6 |
| Quiet SEE pruning | 1.28× | 198 | 6 / 9 |
| History pruning | 1.00× | 201 | 0 / 0 |
| Late move pruning | 1.81× | 196 | 6 / 11 |
| All late move reductions | 5.06× | 198 | 12 / 15 |
| Depth-zero TT cutoffs in quiescence | 1.01× | 202 | 2 / 1 |
| Quiescence SEE/delta pruning | 1.41× | 197 | 8 / 12 |

Quiet futility is applied before the engine determines if the move gives check. Investigate selective exemptions rather than disabling it. Separately, disabling root reductions alone scored 204 (+11/−8), but changed 28/93 decisions at 30k and reduced agreement with the deeper reference from 63 to 58. Do not disable all root reductions.

## 5. What happened in the games

Ten fresh openings (popularpos_lichess, match harness seed 9923, sampled indices 450–459), colours reversed, same openings in both tests. Terminal outcomes, threefold, 50 moves or draw at 240 plies, no score adjudication. Counts from V7's perspective:

| Budget | Wins | Draws | Losses | Score |
|---|---:|---:|---:|---:|
| 40 ms/move | 0 | 6 | 14 | 15% |
| 12k nodes/move | 1 | 8 | 11 | 25% |

Median move times were 39.82 vs 39.72 ms in timed games. These are diagnostic samples, not Elo tests. The equal-node run is not a controlled estimate of the benefit of accelerating V7.

For each timed loss, screen up to three large reference-score swings while the previous reference score was within 175 cp of equal. Recheck the largest screened swing at 350k before and after the move. Eight exceeded 100 cp. For those eight, start fresh from FEN (no prior history), compare V7 at 150k and 500k with the reference at 1M, and evaluate each resulting child at 400k with the reference. Scores below are from V7's perspective; approximate, not proofs. The two V7 rechecks picked the same move as each other in all eight cases.

| PGN round / V7 colour | Played (cp) | V7 500k (cp) | Reference 1M (cp) |
|---|---|---|---|
| 1 White | h3 −154 | Bf3 −88 | f4 −40 |
| 2 White | Ke2 −221 | Na3 −23 | a3 −8 |
| 4 White | Qg4 −186 | Qd1 −38 | exf6 −21 |
| 5 Black | h4 −281 | Rf7 −232 | Rd4 −88 |
| 6 Black | Bxb2 −228 | g6 −13 | g6 −13 |
| 8 White | Be5 −147 | Qc1 −42 | Bd3 −30 |
| 9 White | Qxd6 −129 | a6 −5 | a6 −5 |
| 10 Black | g5 −220 | Kg6 −146 | Rc6 −135 |

**Round 5, Black to move:** `3r2k1/1R6/4prp1/p6p/2P2q2/2Q2P2/PP4P1/4R1K1 b - - 0 22`. At depth 13 V7 tried `d8d4` 36th, reduced five plies and returned after one node without retry. Searching `d8d4` and `f6f7` separately at 300k yielded −87 and −199 cp for Black. With root reductions disabled, V7 temporarily chose `Rd4` at depth 10 but switched away again. This suggests investigating ordering and verification together; it does not establish a sole cause.

## Recommended order

1. Fix and regression-test quiescence TT compatibility independently.
2. Profile NNUE update costs on the target ARM device and optimize only with equivalence tests.
3. Test selective quiet futility protection and root history/effort experiments separately. Keep new openings and a second tactical suite unseen for validation.
4. Validate against V7 at equal time and under a real increment clock, with paired confidence intervals. Do not tune for matching Stockfish moves alone.
