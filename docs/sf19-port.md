# Porting Stockfish's current network (`nn-6abd563d6cfa`) into this engine — spec and plan

This is the net the user supplied: `nn-6abd563d6cfa.nnue`, 138,360,528 bytes, sha256
`6abd563d6cfaffd0…`. It is **not** the Stockfish 19 *release* net (that one, `nn-1a298aa575a0`, has 8
layer stacks and a LEB128 container — a different, older architecture). It is the net **current
Stockfish master** ships, and that is the build the port targets.

Supersedes `docs/sf-nnue-port.md` (which describes the SF 15.1 format) for this net.

## 0. Getting the file

`main` tracks it in two parts, because GitHub refuses files over 100 MB and `.gitattributes` routes
`*.nnue` to LFS (where the blob is unreachable from this sandbox):

```bash
sh tools/join_sf19_net.sh /tmp/nn-6abd563d6cfa.nnue
# joins nn-6abd563d6cfa.part_aa + .part_ab, checks size and sha256
```

`tools/sf19_inspect.py` then proves the layout. Every route to the file that failed is listed in this
document's history; the parts are the one that worked.

## 1. Container — raw little-endian, no compression at all

`Version = 0x6A448AFA`, `OutputScale = 16`, `WeightScaleBits = 6`, `FtMaxVal = 255`,
`HiddenOneVal = 128`. Weights are **int8**, feature-transformer biases int16, layer biases int32.
There is no zstd and no LEB128 in this format (the LEB128 in `sf_19`'s source belongs to the older
release architecture).

```
u32 Version                     0x6A448AFA
u32 ArchitectureHash            file-specific; 0x9A4FCB66 for this net
u32 descLen, char desc[]        "Network trained with the ... nnue-pytorch trainer."
u32 reserved
u32 LayerStackTableHash         must match the engine's constant
u32 RawLayerStacks              192
u32 storedLayerStacks           92 for this net
u16 fallback[RawLayerStacks]    which stored stack each raw stack resolves to
--- feature transformer, 135,120,896 bytes ---
i16 biases[1024]
i8  threat weights[59808 * 1024]        61,243,392
i8  pawn-pair weights[4560 * 1024]       4,669,440
i8  psq weights[67584 * 1024]           69,206,016
--- 92 x 35,208 bytes ---
i32 fc0 bias[32],  i8 fc0 weights[32*1024]
i32 fc1 bias[32],  i8 fc1 weights[32*64]
i32 fc2 bias[1],   i8 fc2 weights[1*128]
u32 reserved
```

Verified against the real file: `tools/sf19_inspect.py` accounts for all 138,360,528 bytes and exits
0. The numbers in the per-stack block were not derived by reading the source alone — Stockfish's own
reader was instrumented to count every byte it consumes (135,121,308 + 84-byte description, then
92 x 35,208).

The layer-stack table matters: 192 *raw* stacks (position-dependent selection) resolve into 92 *stored*
ones via `fallback`, and `fallback[fallback[s]] == fallback[s]` must hold. An implementation that
assumes 8 stacks, or that indexes stored stacks directly, loads garbage.

## 2. Architecture (master, "131952 -> 1024 -> 32 -> 32 -> 1")

```
L1 = 1024, L2 = 32, L3 = 32
131,952 features = K32H3 (67584) + FullThreats (59808) + PP_3Wide (4560)

fc_0 : AffineTransformSparseInput<1024, 32>      sparse (nnz-driven) input
ac_sqr_0 : SqrClippedReLU<32, WeightScaleBits + 1>   shift 7, not 6
ac_0     : ClippedReLU<32, WeightScaleBits + 1>
fc_1 : AffineTransform<64, 32>                    inputs = sqr(32) ++ clip(32)
ac_sqr_1 / ac_1 : <32, WeightScaleBits>           shift 6
fc_2 : AffineTransform<128, 1>                    inputs = 64 (from fc0 pair) ++ 64 (fc1 pair)

fwdOut  = fc_2_out[0] + (fc_0_out[30] - fc_0_out[31])     <- skip term, last two fc0 outputs
positional = fwdOut * 600 / (128 << 6 << 1)               = fwdOut * 600 / 16384
Value = (psqt + positional) / 16
```

Three feature sets each need their own accumulator per perspective, which is the real cost of this
port relative to 15.1: threat pairs (59,808) and pawn pairs (4,560) on top of the position-square set.

## 2b. Exact semantics, as verified (not as read)

Everything below was confirmed by making the reference agree with the oracle bit for bit, and several
of these were wrong in the first reading of the source:

* **Every block is preceded by a u32 hash** which Stockfish validates: one before the feature
  transformer, one before *each* of the 92 layer stacks (`Detail::read_parameters` in `network.cpp`).
  Missing the per-stack one shifts every following stack by four bytes.
* Layer biases are **i32** (`sizeof(BiasType) == 4` at the call site), not the i16 that
  `nnue_common.h` uses for the feature transformer.
* Per stack: fc0 32,896 bytes (i32 bias[32] + i8 weights[32*1024]), fc1 2,176, fc2 132, plus the
  4-byte hash = **35,208**.
* Feature-transformer output ("transform"): pair product of the two halves of the accumulator,
  clamped to **[0, 255]** (`FtMaxVal`), then **>> 9** — not the 15.1 `clamp(.,0,127)` and `>> 7`.
* Activations: `SqrClippedReLU<32, 7>` is `min(127, (x*x) >> (2*7 + 7))`; `ClippedReLU<32, 7>` is
  `clamp(x >> 7, 0, 127)`; layer 1 uses 6, so `>> 19` and `>> 6`.
* The value: `fwdOut = fc2_out[0] + fc0_out[30] - fc0_out[31]`, then
  `value = fwdOut * 600 / (128 << 6 << 1)`. **There is no psqt term at all** in this architecture.
* Layer stack: `band = (pieces-1)/4`, `queens = 2*ownQueen + theirQueen`,
  `layout = 0/1/2` by pawn distribution across the board halves, `many = max(officers) >= 2`;
  combined into `((band*4 + queens)*3 + layout)*2 + many` in 0..191, then resolved through the
  fallback table to a stored stack.

### Verification ladder

The container being uncompressed makes the work verifiable one feature set at a time:
`tools/sf19_ablate.py` zeroes a weight block and renames the result by its sha256, the oracle is
rebuilt with that net, and whatever still differs belongs to the code being written.

Status, one rung at a time:

| net used | what it proves | result |
|---|---|---|
| threat + pawn-pair blocks zeroed | container, K32H3, accumulator, transform, stack selection, activations, skip term, final scaling | **exact, 7/7** |
| threat block zeroed | the above **plus pawn pairs** (PP_3Wide) | **exact, 9/9** |
| untouched | everything, including threats | **exact, 6/6 acceptance + 166/166 game positions** |

Pawn pairs are enumerated in ascending square order and paired only with not-yet-visited pawns, which
is what makes each unordered pair count once; ids are `48*colour + (square - A2)` on the oriented
board and the index is the triangular number, offset by 59,808 because threats and pairs share one
input space.

All three feature sets are now exact against an untouched net, which is the strongest form of the
test: `tools/sf19_ladder.py` drives the oracle through the opening lines in `tools/openings.txt`,
records `eval`'s internal-unit number for every position reached, and diffs them against
`tools/sf19_ref`:

```bash
python3 tools/sf19_ladder.py --oracle /tmp/sfdev/src/stockfish --net /tmp/nn-6abd563d6cfa.nnue \
                             --ref /tmp/sf19_ref --plies 14 --nodes 60
# 166/166 exact
```

`FullThreats` details, all verified by making the reference dump its active indices and comparing
them tuple for tuple with an instrumented Stockfish (`TUPLE p=<persp> attacker from to attacked`):

* targets: nothing threatens a king; pawns threaten `KNIGHT|ROOK`; bishops and rooks threaten
  `PAWN|KNIGHT|BISHOP|ROOK`; knights and queens add queens; kings never attack.
* the index is `lut1[attacker ^ 8*persp][attacked ^ 8*persp][fromO < toO] + lut2[type_of(attacker)][fromO][toO]`,
  where `fromO = from ^ orient`, `toO = to ^ orient`, `orient = OrientTBL[ksq] ^ 56*persp` and
  `OrientTBL[sq]` is 7 on files a–d and 0 on e–h. Entries at or past 59,808 are excluded (that is
  how a piece type that cannot threaten another is filtered out).
* **the trap**: this engine numbers pieces `6*colour + type` with the pawn first (0), Stockfish
  numbers them `8*colour + type + 1` with the pawn at 1. Feeding engine piece codes straight into
  the threat tables produced indices that were all small or all nonsense (`0 2 7 14 15 21 …`) and
  a start position value of −42 instead of +206. Both the enumeration and the tables have to be
  written in Stockfish's numbering and converted at the boundary.

## 3. Oracle (works today)

```bash
sh tools/make_sf19_oracle.sh /tmp/sfdev /tmp/nn-6abd563d6cfa.nnue
printf 'position startpos\neval\nquit\n' | /tmp/sfdev/src/stockfish
```

Reports, on startup, `NNUE evaluation using nn-6abd563d6cfa.nnue (131MiB, (131952, 1024, 32, 32, 1))`,
and `eval` prints the value in **internal units** as well as pawns — `+206 (side to move, internal
units)` — which removes the `NormalizeToPawnValue` arithmetic that the 15.1 work had to reverse.

Acceptance values (internal units, side to move's point of view):

| position | value |
|---|---|
| `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -` | +206 |
| `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 b Qkq -` | +2529 |
| `r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R w KQ - 0 9` | +1252 |
| `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1` | +14 |
| `4k3/8/8/8/8/8/8/4K2R w - - 0 1` | +1570 |
| `6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 1 1` | -2542 |

Build note: LTO fails to link in this container, so `optimize=no`; irrelevant for an oracle.

## 4. Work breakdown

1. **Container reader** — done in spec (and in `tools/sf19_inspect.py`); the C++ side is mechanical.
2. **Feature enumeration** — done and verified in `tools/sf19_ref.cpp`: `K32H3` (block-structured
   position-square indices), `FullThreats` (attacked/defended piece pairs), `PP_3Wide` (pawn-id pairs).
   Wrong indices produce a plausible-looking but systematically wrong evaluation, so each set was
   verified separately.
3. **Accumulators** — three per perspective; refresh and incremental update, wired into the engine's
   existing `NNUE::applyUpdate`/`flush` path.
4. **Evaluation** — dense dot product first (correct, slower), sparsity (`nnz`) afterwards if the speed
   is needed.
5. **Verification** — compare against the oracle on thousands of positions; bit-exact, not close.
6. **The match** — SF net vs Renegade net inside this engine, `tools/match.py`, SPRT.

## 5. The engine port

The engine now loads both network families. Nothing in the engine decides by filename: the loader
reads the first word of the file, and `0x6A448AFA` means "Stockfish container" (the architecture
hash is checked next, so an incompatible future network is rejected with a message instead of
producing nonsense). The Renegade path, the 768-input path and the default network are untouched —
`bench 12` node counts did not move while the port was being built (2,378,871 on the Renegade net,
2,424,875 on this one); the search work in `stockfish-gap.md` later moved both, to 1,703,464 and
2,091,486, which is the search tree shrinking and not the evaluation changing.

    ./engine bench 12 <file.nnue>                       # bench with another network
    setoption name EvalFile value <file.nnue>           # or select it at run time
    ./engine sf19eval <file.nnue> "<fen>" ...           # Stockfish's internal-unit value
    ./engine nnuecheck <file.nnue> 3                    # incremental == from scratch, in the tree
    ./engine sf19speed <file.nnue>                      # eval cost vs make/unmake cost

### Accumulators

The feature transformer is 1024 wide, so one row is 1 KB of int8 and a full rebuild is ~100 rows.
Two of the three feature sets cannot be maintained by "subtract the old row, add the new one": a
threat depends on attack geometry, and a pawn pair depends on the whole pawn set. The port therefore
does a *local* recompute per move instead of caching attack tables:

1. collect the squares whose occupant changed (from, to, captured square, and both rook squares when
   castling);
2. add every piece that attacks one of those squares. Attack sets include the blocker, so a slider
   whose ray was opened or blocked by the move is always found -- a piece that attacks a changed
   square before the move attacks it after as well, or vice versa;
3. enumerate the threats involving only those squares, on the mailbox before the move and on the
   board after it;
4. add or remove only the symmetric difference of the two index sets.

Everything outside that region is provably unchanged, so this is a few dozen index computations
instead of a full enumeration. Pawn pairs are cheap enough to enumerate completely and diff (at most
a few dozen pairs). Position-square features are pure functions of the piece, the square and the
*own* king, so they are added and removed directly -- except when the king moves or a capture changes
the material block, in which case that perspective is rebuilt from scratch.

### Verification

| check | result |
|---|---|
| `sf19eval` vs the Stockfish oracle, 166 positions reached by playing the opening lines out | **166/166 exact** |
| the six recorded acceptance values (+206/+2529/+1252/+14/+1570/−2542) | **exact** |
| `nnuecheck <net> 2`, 7 positions, every make/unmake/null move | **PASS, 0 mismatches** |
| `nnuecheck <net> 3`, 890k accumulator comparisons, perft(3) unchanged | **PASS, 0 mismatches** |
| `bench 12` on the shipped Renegade net | **2,378,871 (unchanged)** → 1,703,464 after the search round |
| `bench 12` with the Stockfish net | **2,424,875** (was 2,150,679 before the centipawn-scale fix below) → 2,091,486 after the search round |

The centipawn scale is a table indexed by a material count, and the count is the starting material's
worth of pieces (16 pawns + 8 minors*3 + 4 rooks*5 + 2 queens*9 = 78). A promotion breaks it: a third
queen is +9 without a pawn going missing, so the index ran past the table and the evaluation was
multiplied by whatever global happened to follow it. AddressSanitizer found it as a
`global-buffer-overflow` in `s19ToCp`; Stockfish clamps the material count to 78 before the fit, and
so does the table lookup now. That changes play in every position that contains a promoted piece,
which is why the bench node count moved by 13% -- it is a correctness fix, not a regression.

One detail worth recording, because it is invisible until it bites: the transformed feature vector
is ordered **side to move first**, while the feature indices are computed per *colour*. Everything
matched for white-to-move and was wrong for black-to-move until the two halves of the accumulator
were swapped in the output layer.

### Speed

`bench 12` with one binary, `setoption name EvalFile` choosing the network, on this two-core box:

| | Renegade (unchanged) | Stockfish 19, first working port | Stockfish 19, now |
|---|---|---|---|
| `bench 12` time | 4.8–5.1 s | 48.0 s | **11.1 s** |
| nodes/second | 465–508k | 44.8k | **194k** (median of six; range 181–214k) |
| accumulator updates per run | — | 6,697,465 | **1,979,162** |
| rebuilds (full refresh) per run | — | 558,192 | **321,151** |
| one evaluation | ~0.3 µs | 1.68 µs | **0.63 µs** |
| one make+unmake (eager) | — | 4.89 µs | **3.0 µs** |
| one full refresh | — | 10.1 µs | **4.9 µs** |

So the port went from **7.9x slower than the shipped net to 2.5x** (490k / 194k nps), with `bench 12` still exactly
2,378,871 nodes on the Renegade net (then) and every exactness check unchanged. The register-blocked
row kernel and the 2 MB weight pages in `stockfish-gap.md` took it further: **497k nps on the
Renegade net and 270k on the Stockfish net, i.e. 1.84x**, with `bench 12` still 1,703,464 / 2,091,486
nodes. That is the number that matters here, because it is the same network Stockfish master runs at
804k nps on the same box. `./engine sf19speed <net>`
is the profiler that produced the numbers above; it separates the evaluation, the snapshot, one
batch of rows, the two enumerations, one index mapping and a full refresh.

What the time actually goes into: the three weight tables are 130 MB together, and the feature
transformer is 1024 wide, so one row is 1 KB. A single cold row costs 260–320 ns on its own — that
is a memory round trip, not arithmetic. Everything below is about applying *fewer* rows and having
more of them in flight:

1. **Only update the accumulators where the search needs them** (the largest single win, ~3.4x
   fewer updates). The engine already had this mechanism for the other networks: inside the search a
   move records what it changed and the accumulators are brought up to date in `flush()`, which only
   nodes that are actually evaluated reach. The Stockfish path could not use the one-piece-in /
   one-piece-out record, so it now records the position instead (`S19Before`) and works out the
   difference in `flush()`. A transposition hit or a beta cutoff never pays for the update at all.
2. **Snapshot in `makeMove`, enumerate in `flush`** (28% of the remaining time on its own). Doing the
   threat and pair enumeration in `makeMove` meant paying it on all 6.7M moves instead of the 2.0M
   that are flushed. `makeMove` now copies 350 bytes; the enumeration moved to where it is needed.
3. **One threat enumeration, two perspectives.** Threats are enumerated once as tuples
   `(attacker, from, to)` and turned into feature indices per perspective; the diff is now done on
   packed `(attacker, attacked, from, to)` keys — one sort per side — and only the keys that changed
   are mapped to indices (typically six instead of sixty).
4. **Rows are applied as one batch, prefetched as they are discovered, 16 lanes at a time (AVX2).**
   The prefetches are issued while the diff is still being computed, and both perspectives go into
   the same batch, so the second perspective's work overlaps the first's misses. Four cache lines
   per row measured best; one was clearly worse, eight the same.
5. **The transform is vectorised** (1024 clamps and multiplies per position), all 32 rows of the
   first layer go through one call instead of 32, and the layer-stack and material lookups use
   popcounts instead of walking the mailbox. Evaluation went 1.83 -> 1.18 µs.
6. **Refreshes got cheaper and rarer**: 10.1 -> 5.0 µs (batched rows) and 558k -> 321k per run
   (because a move whose child is never evaluated does not need its rebuild either).
7. **AVX-512 VNNI** (the second round). Profiling the evaluation showed 60% of it was the first
   layer, and this CPU has VNNI, where a byte multiply and a pairwise add are one instruction:
   `VPDPBUSD` turns the first layer into 16 instructions per row instead of 32+32+32 AVX2 ops, and
   the second and output layers into one instruction each. Evaluation 1.23 -> 0.63 µs.
8. **Two sorts per update removed.** The threat enumeration walks attackers in ascending code order
   and, within one, its squares and their targets in ascending order -- so packing the diff key in
   that same order leaves both lists sorted by construction. Pawn pairs are enumerated once per
   position instead of once per perspective, and only the pairs that changed become indices. That
   took the enumeration from 36% of a node to 29%.

Two bugs were caught by the tests rather than by review, and both are worth knowing about: with the
update deferred, `makeApplyMove` can no longer read `b.side` (the board has flipped by then), so the
mover is recorded — and the en-passant capture square, when derived from the mover instead of from
the flipped side, has the sign inverted (`to-8` for white, not `to+8`). The lazy test found it as a
whole accumulator off by one row.

### The last three ideas, and what measuring them said

The three changes listed at the end of the previous section as "roughly another 20-30%" were all
built and all measured. The result is worth writing down, because it corrects the theory above:

| change | rows per update | `bench 12`, dev net | verdict |
|---|---|---|---|
| baseline | 27.3 | 12.4 / 12.5 / 11.3 s (min 11.3) | — |
| **split accumulator** (threat/pair half kept apart from the position-square half, so a king move on the same half rebuilds 32 rows instead of ~70) | **22.7** | 12.7 / 12.5 / 11.3 s (min 12.5) | **inside the noise; reverted** |
| **software row cache** in front of the three tables (76.7% hit at 2^10 entries, 95.7% at 2^13) | 27.3 | 4-6% *slower* | **reverted** |
| **lane-width-limited save/restore** (copy 4 KB per move instead of 6.4 KB, the width of the loaded network rather than the widest one) | 27.3 | 12.7 / 13.1 s vs 12.2 / 13.2 s | kept: strictly less work, unmeasurably small |

The split accumulator was not a guess: it was implemented to the point of passing `nnuecheck 2`,
`nnuecheck 3` and `nnuelazy` with every evaluation bit-identical, at **17% fewer rows per update**
(27.3 -> 22.7) and the same `bench` node count, and it still did not beat its own baseline by
anything a 4x-interleaved timing could resolve. Two conclusions follow, and they are the useful
result of the round:

* **The 71 ns per row used above is the *cold* price, not the price paid.** A row repeated across a
  search comes back from L3 in the low tens of nanoseconds, which is why the row cache cannot win
  (the hardware already is one) and why removing 17% of the rows removes far less than 17% of the
  time. The memory wall is real, but it is lower than the cold-row number suggested, and the engine
  is closer to it than the arithmetic implied.
* On this two-core box, `bench` wall time varies by 8% between identical runs, so any change worth
  making has to be worth more than that to be visible. Nothing left on the list is.

So the speed work stops here at ~194k nodes/s (2.5x slower than the shipped net). What is left is
architectural rather than a tweak, and it is the list in the next paragraph -- none of it is
reachable by removing rows: Stockfish itself absorbs the traffic with per-ply accumulator stacks,
cached per-piece attack bitboards and a dirty-threat diff, and it spends a row per *piece* rather
than re-deriving threats from the board on every node.

## 6. The A/B

`tools/match.py`, both sides running the same binary, the network chosen with
`setoption name EvalFile` — so this measures the networks, not two builds of the engine.

The first attempt used `tools/openings.txt` (14 fixed positions) and was worthless: at a fixed node
budget the engines are deterministic, so a "120 game" match is a handful of distinct games counted
several times, and the self-play control (identical network on both sides) scored **66.7% for A**.
`./engine randfen` now generates one position per game from random legal moves, which removes the
repeat and the opening bias; the controls below use exactly the openings and conditions of the runs
they check.

| run | games | conditions | A's score | Elo |
|---|---|---|---|---|
| SF19 vs Renegade, paired (100 openings, both colours) | 200 | 3000 nodes/move | **W90 D66 L44 = 61.5%**, paired **+81 [+28, +139]** | **+81** |
| SF19 vs Renegade, unpaired (200 distinct openings) | 200 | 3000 nodes/move | W95 D67 L38 = 64.2% | +102 [+63, +143] |
| control: Renegade vs Renegade | 200 | 3000 nodes/move | W97 D40 L63 = 58.5% | **+60 [+17, +104]** |
| control: SF19 vs SF19 | 60 | 1000 nodes/move | W22 D23 L15 = 55.8% | +41 [−28, +113] |
| SF19 vs Renegade | 40 | 50 ms/move | **W5 D16 L19 = 32.5%** | **−127 [−222, −48]** |
| SF19 vs Renegade, after the speed work | 120 | 30 ms/move, 100-ply cap, paired (60 openings, both colours) | **W6 D98 L16 = 45.8%** | **−29 [−55.5, −2.8]** |

The controls matter: **the harness itself gives A about +40 to +60 Elo even when both sides run the
same network**, so the +102 at equal nodes is not +102 Elo of network. Splitting the self-play control
by colour shows why roughly: in these random openings the player with black scored better on both
sides of the board (A as black 61.5%, A as white 55.5%), which is the kind of thing that only a paired
match can remove. Colour symmetry of the *engine* is not in question — the port evaluates a position
and its colour mirror identically (`4k3/8/8/8/8/8/8/4K2R w` and `4k2r/8/8/8/8/8/8/4K3 b` are both
+1570 internal units) — it is the match protocol that needed fixing: each opening is played twice,
once with each colour, and the two results are scored as a pair.

The paired run is the one to quote. Each of the 100 openings was played twice, once with each colour,
and scored as a pair (2 = won both, 1 = split, 0 = lost both), which cancels any colour or
harness bias: **42 openings won twice, 33 split, 21 lost twice** — a 2:1 edge — for **61.5%** and
**+81 Elo, bootstrap 95% CI +28..+139**. The same engine scored 61.5% as white and 61.5% as black.

**At equal search effort the Stockfish network is clearly stronger. At equal time it still loses**,
though much less than it did: 32.5% when the port needed 7.9x the time per node, 45.8% at 2.8x and
44.6% at 2.5x. The last two runs are the same openings and the same protocol, and the difference
between them (1.2 percentage points) is well inside the noise -- a 14% speedup is not visible in a
120-game match whose confidence interval is +-30 Elo.

That last run needs a caveat, because 87 of its 120 games were ply-cap draws: at 30 ms/move the
engines rarely convert, so the whole result rests on the 33 games that were decided, of which A won
10. The harness bias for A (+40..+60 Elo in the controls above) points the same way, so the honest
reading is "still a little behind on the clock", not "even". The earlier unpaired 50 ms run and the
equal-node result are consistent with that.

The 400-game run is the one that answers the question the smaller runs could only hint at: at
+-13 Elo of precision, **the Stockfish network is level with Renegade at equal time, not ahead**
(49.2%, -5.2 Elo, interval containing 0). The 400 games also make the ply-cap caveat less worrying —
342 of them were drawn at the 100-ply cap, but the 58 decided games split 26-32, and the harness bias
measured above (+40..+60 Elo for A in the controls) would have to be wrong by more than that to hide
an edge.

**The default was then flipped to this net anyway**, as a deliberate choice rather than a measured
win: it is the stronger evaluator per node (+81 at equal nodes), so every improvement in this engine's
node rate is worth more with it loaded than with Renegade. Renegade stays as the automatic fallback
when the file is not present, and either can be chosen with `setoption name EvalFile value <path>`.

| SF19 vs Renegade, after the VNNI round (two matches in parallel) | 120 | 30 ms/move, 100-ply cap, paired | **W10 D87 L23 = 44.6%** | **−37.8 [−70.5, −5.7]** |
| the same, one match at a time | 100 | 30 ms/move, 100-ply cap, paired | **W4 D88 L8 = 48.0%** | **−13.9 [−37.5, +9.5]** |
| the same, after the scale fix | 100 | 30 ms/move, 100-ply cap, paired | **W10 D80 L10 = 50.0%** | **−0.0 [−30.5, +30.5]** |
| the same, 400 games, one worker at a time | 400 | 30 ms/move, 100-ply cap, paired (60 openings) | **W26 D342 L32 = 49.2%** | **−5.2 [−18.2, +7.7]** |

A third attempt, killed after 62 games, is worth recording as a trap rather than a result: at
50 ms/move with adjudication at 600 cp for 6 plies, A scored 78%. That number is an artefact. The
two networks convert their internal units to centipawns with *different* scales (this port's
`s19CpScale` table is fitted to Stockfish's, the Renegade one is its own), so "ahead by 600" does not
mean the same thing for both sides, and the adjudicator was mostly reading that difference. The block
that had already finished, with A as white, scored 78%; the first two games of the block with A as
black were losses. Adjudicate on material or on tablebase results, or not at all.

### Where the time actually goes, and why the last stretch is expensive

One number explains why the gap is hard to close: the Renegade network is 34 MB and its rows are
served from an L3 that the whole table fits in, while this network is 138 MB in three tables and
every accumulator row is a DRAM round trip. Measured on this box, that is 71 ns for one 1 KB row;
25 rows per node (16 for an update plus the amortised rebuild) is 25 KB of DRAM traffic per node, and
that is ~1.8 us of a 5.1 us node before a single instruction is executed. Renegade pays a fraction of
it for the same reason.

That number is also a *hard* wall, which is worth writing down because it looks like a software
problem and is not: one core can keep only about a dozen cache-line misses in flight, so a stream of
random 64-byte lines tops out near 14 GB/s however the loop is written -- which is exactly what this
engine measures. Two independent processes on the same core (two hyperthreads, no shared data) each
keep their full speed, 196k and 194k nodes/s against 196k for one alone. So the memory pipeline has
room for a second stream; the search does not have room for a second *thread*:

`Threads` (lazy SMP) was implemented and measured rather than assumed. Helper threads share the
transposition table, and on one physical core they thrash each other's L1 lines, so two threads
produced 0.95x the nodes of one (though the pair reached depth 14 where one thread reached 12, so the
table sharing does help the tree). The option ships, defaulting to 1, because on a machine with real
cores lazy SMP is the usual gain -- it is not a way to win on this box.

What is left on the single-thread side is real but small: the refresh triggered by a king move
re-adds every threat and pawn-pair row it already had (~40 of its ~70 rows), which a split
accumulator would avoid at the cost of a second 4 KB save/restore per flushed move; and the threat /
pair enumeration still costs ~1.7 us per node, most of it tuple walking that could be tightened.

A note on the harness, since it changes what a future run means: a game count larger than the number
of openings used to replay each game in the *same* colours (the colour alternated every game, not
every block), so the "100 openings, both colours" pairing had to be reassembled by hand from the
result list. `tools/match.py` now plays a block of openings with A as white and the next block with
A as black (so game *g* and game *g+n* are a colour-complementary pair) and prints the opening index
and colour of every game, which is what makes a parallel match analysable as pairs at all.
