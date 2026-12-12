# What Stockfish has that this engine does not

An audit of `src/search.cpp`, `src/history.h`, `src/movepick.cpp`, `src/timeman.cpp` and `src/tt.h`
of Stockfish master (`5266764b`, 2026-12-12) against this engine, done by reading both rather than
from memory, and the changes that came out of it.

The point of the exercise is not to copy Stockfish. Its constants are tuned for *its* tree — its
move ordering, its evaluation, its replacement policy — and dropping them into a different search is
how engines get slower. What transfers is the **structure**: mechanisms that do something this engine
has no equivalent of. Those are the rows marked *implemented*; the constants stay ours.

## What this engine already has

Enough of the same machinery that the list is short, and worth writing down so the gap is honest:

| mechanism | Stockfish calls it | here |
|---|---|---|
| principal variation search, aspiration windows | yes | yes, fixed 30 cp that doubles on a fail |
| transposition table with per-position static eval | yes | yes, one entry per slot, aged |
| null-move pruning | yes | yes, with an eval/TT-based skip |
| reverse futility pruning | "futility pruning: parent node" | yes |
| razor / verify with qsearch | "razoring" | yes |
| ProbCut | yes | yes |
| internal iterative reduction | yes | yes |
| singular extensions, incl. a double extension | yes | yes |
| late move reductions | yes, log table in 1/1024 units | yes, `log(d)*log(m)/2.25` |
| late move pruning | yes | yes |
| futility pruning (child) | yes | yes |
| SEE pruning of captures and quiets | yes | yes |
| killers, counter moves | yes | yes |
| history, continuation history (1 and 2 plies) | yes | yes |
| capture history | yes | yes |
| correction history | 4 tables + 3 continuation levels | **1 table, keyed by pawns only** |
| ttPv ("this node was on a PV") | in the TT entry | **was missing — implemented** |
| TT refinement write of unsearched nodes | yes | **was missing — implemented** |
| qsearch stalemate test | gated, cheap | **was unconditional — fixed** |
| staged move generation (movepicker) | yes | no, one array sorted up front |
| pawn history | yes | no (correction history covers some of it) |
| syzygy WDL + DTZ at the root | yes | yes (optional build) |
| lazy SMP | yes | yes, default 1 thread |
| time management with best-move stability | yes, `timeman.cpp` | only in clock games |

## Implemented this round

### ttPv — "this position has been walked by a PV"

Stockfish stores, in every TT entry, whether the position has ever been searched with a full window
(`ss->ttPv = PvNode || (ttHit && ttData.is_pv)`, `search.cpp:871`), and then uses it in three places
that matter:

* late move reductions (`search.cpp:1224`): an expected re-visit of a PV node reduces more, because a
  PV has already established that the alternatives are not better;
* the singular-extension depth gate (`depth >= 6 + ss->ttPv`, `search.cpp:1311`), so a position on a
  PV is tested for singularity two plies earlier;
* the "TT refinement" write (`search.cpp:902`): a PV node that misses the table writes an entry with
  no depth and no score but with the PV flag set, so its *children* inherit ttPv instead of finding an
  empty slot.

This engine had none of it: `pvNode` existed locally (`beta - alpha > 1`) but was never stored, so a
node reached a second time through a different path could not know it had been on a PV. Added as a
byte in `TTEntry` (it fits in the padding — the struct stays 24 bytes), used in LMR as `+1` and in the
singular gate as `depth >= (ttPv ? 6 : 8)`, plus the refinement write.

### qsearch: the stalemate test was a full move generation per node

Nothing in Stockfish does this, and it was the most expensive single line in the engine:

```cpp
    // Stand pat is illegal in stalemate, including when it would cause a cutoff.
    if (!inCheck && !hasLegalMove(b)) return 0;
```

`hasLegalMove()` generates every move and does a make/unmake per candidate until one is legal. It ran
at the top of *every* non-check qsearch node, and qsearch is roughly half of all nodes — so the
engine paid a move generation per leaf to protect against a position that is stalemate. Stockfish
runs the same test at the *end* (`search.cpp:1916`, "Only check for stalemate under specific
conditions"), gated by three cheap table tests, and lets the stand-pat cutoff return a bound without
knowing.

The test now runs after the move loop, and only when the side to move has nothing but a king and
pawns and none of those pawns can push — the same gate Stockfish uses. Every other position gets its
stand-pat value back for free.

**This was also a bug for one revision of this commit**, and the way it failed is worth recording: the
first version returned `0` whenever the capture loop found no legal captures, and a quiet position
usually has none, so the qsearch returned "draw" at nearly every leaf. The self-play match caught it
immediately (1 win in 8 games, and it had been reason enough to stop the match); `bench 12` did not,
because bench only checks node counts and they moved by 4%. Two lessons: a qsearch change has to be
checked against a *score*, not a node count, and a match that starts losing within eight games is
telling you something.

## What the two changes were worth

Measured, not assumed. Both sides the same binary with `EvalFile` flipped, so this compares the
*search*: 400 games, 30 ms/move, 100-ply cap, paired over 60 openings, one worker:

| | games | result | Elo |
|---|---|---|---|
| new vs baseline, both on the Stockfish net | 400 | **W30 D351 L19 = 51.4%** | **+9.6 [−2.3, +21.5]** |

A `bench 12` comparison of the same two builds says where it comes from: node rate 190k -> 205k with
the Stockfish net (+8%, the qsearch change) and 465k -> 504k with Renegade, while the depth-12 tree
grew *smaller* (2,424,875 -> 2,091,486 nodes with the Stockfish net), which is the ttPv-driven
reduction change. The 400-game interval just touches zero, so the honest reading is "mildly positive,
mostly a speed win".

## Tried after that round, and rejected on measurement

### Correction history: the full Stockfish structure (-4.3 Elo, reverted)

The top item on the list below was implemented to the letter: one table of `CorrBundle`s addressed by
three different hashes (pawn structure with a has-queen bit, minor pieces, each side's non-pawn
material), applied with Stockfish's weights (14120 / 9650 / 12401) and its `cv / 131072` slope, plus
two levels of continuation correction keyed by the moves 2 and 4 plies back, and its `StatsEntry`
gravity update with the bonus `clamp(diff * depth * (12 or 19) / 128, ±256)`.

It was correct -- `nnuecheck`, `nnuelazy` and `bench` all fine, and the unit conversion is written out
in the source because getting it backwards (dividing by 39961 instead of 430000) makes the correction
eleven times too strong, which is the one bug in this port that would have looked like a strength
result rather than a crash.

Result: **400 games, W22 D351 L27 = 49.4%, -4.3 Elo [-16.3, +7.6]** -- no gain, so it is not in the
engine. The likely reason is the one this document keeps coming back to: those weights and that bonus
shape are tuned against Stockfish's own pruning margins, and this engine's margins (RFP `120 * depth`,
futility `120 * depth`, the SEE thresholds) were tuned around a *single* pawn-keyed table clamped to
±48 cp. The new scheme can move the static eval by up to ~180 cp, so the pruning ends up firing on
correction noise. Porting the structure without re-tuning the margins that consume it is not a free
win, and re-tuning needs matches this box cannot resolve (see the note at the end).

### Deduplicating the SEE call (-0 %, reverted)

`orderMoves` calls `seeGE(move, 0)` on every capture to separate good captures from bad ones, and the
move loop and the qsearch then called it again with the same threshold. That looks like two or three
expensive calls per capture. Caching the result next to the move in `MoveList` (output-identical: the
same tree, `bench 12` unchanged at 2,091,486 nodes) measured **no faster** -- 9.02/9.22 s minimum of
four interleaved runs against 9.72/9.88 s median, i.e. inside the noise, if anything slightly worse.
The reason is that the threshold-0 SEE exits after one or two iterations on almost every capture, so
the call being removed was cheap and the bookkeeping being added was not.

(That experiment did find a real bug in the first version of itself: the TT-move branch of the
ordering loop skipped the SEE computation, so a losing capture that happened to be the TT move was
read as "not losing" by the move loop. It showed up as a 9% node-count change in `bench` -- exactly
what a node-count invariant is for.)

### Copying Stockfish's pruning aggressiveness (-16 Elo, stopped at 217 games)

The audit left a measurable question: are this engine's pruning margins simply too timid? Converting
Stockfish's is possible because both engines' margins are in units of a pawn -- Stockfish's internal
unit is about 0.25 cp (`to_cp` divides by `win_rate_params`'s `a`, ~400), this engine's network
measures 206 internal units as 73 cp, so one Stockfish unit is 0.35 of one of ours.

Stockfish's static eval pruning margin is `(45 + 4 * depth) * depth` per 1024 minus `~0.95` of that
when improving, which at depth 5 is **~114 cp**. This engine's was `120 * (depth - improving)`, i.e.
**480-600 cp**: four to five times more conservative. Written out as Stockfish's curve, the depth-12
tree fell from 2,091,486 nodes to 755,601 -- the engine pruned two thirds of the tree, reached the
same nominal depth, and the match said:

**217 games, W8 D191 L18 = 47.7%, -16.0 Elo** -- stopped there, reverted.

### What the three negatives have in common

All three attempts failed for one reason, and it is the useful conclusion of this whole exercise:
**Stockfish's aggressiveness is paid for by its move ordering.** Its margins can be that tight because
the move it needs is almost always first -- staged generation, pawn history, continuation history on
every ply, capture history with the threatened piece. This engine's ordering is a single insertion
sort with less information, so a node pruned on a tight margin is more often the wrong node. The two
changes that *did* work were the ones that added information without adding aggressiveness (ttPv,
which improves a decision at a node the PV already visited) and the one that removed work outright
(the qsearch stalemate gate). Every attempt to import Stockfish's *numbers* made it weaker, which is
the same lesson as its EvalFile: the net travels, the tuning does not.

## Open: the gap that is left

In rough order of what it is worth, and each one is a search-structure change rather than a constant:

1. **Correction history keyed by more than pawns.** Stockfish keeps four tables — pawn structure with
   a has-queen bit, minor pieces, white non-pawns, black non-pawns (`search.cpp:84`) — and weights
   them 14120/9650/12401, plus three levels of continuation correction (2, 4 and 6 plies back,
   `search.cpp:104`). This engine has one table keyed by pawn structure only, and applies it with a
   single weight. This is the largest remaining difference in kind.
2. **Staged move generation.** `movepick.cpp` generates in stages (TT move, captures by SEE, killers,
   quiets) and stops when a cutoff happens; this engine sorts the whole list with insertion sort at
   every node, including in qsearch. At 30 ms/move the sort is a real share of the node cost.
3. **Pawn history.** Stockfish keeps a `[pawn structure][piece][to]` history used for quiet-move
   ordering and for pruning margins. This engine approximates part of it with correction history.
4. **Time management for clock games.** `timeman.cpp` scales the optimum time by best-move stability,
   by how much the score fell, and by the number of `movestogo` left; this engine only does the
   stability part, and only when the GUI sends a clock.
5. **Evaluation-side refinements** (`complexity`, `optimism`, `opponentWorsening`): all of them are
   multipliers on this engine's pruning margins, and all of them are tuned against Stockfish's
   evaluation scale. Not portable without re-tuning, so deliberately not copied.

## What was deliberately not copied

* **The pruning constants.** Stockfish's margins are in 1/1024 units of a Value whose pawn is ~200;
  this engine's are in centipawns with different tree statistics. Copying `339 * depth`, `45 + 4*depth`
  and friends would make this engine weaker, not stronger.
* **`seekMate` / `is_decisive` / `priorNMPFailHigh`.** Recent Stockfish machinery for very long
  searches and repeated null-move failures. It assumes its own `Stack` layout and pays off at depth
  30+, which this engine does not reach at 30 ms/move.
* **NUMA, huge pages, multi-threaded NNUE.** Irrelevant for a two-core box and one search thread.
