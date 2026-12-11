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
`bench 12` is still exactly 2,378,871 nodes.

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
| `bench 12` on the shipped Renegade net | **2,378,871 (unchanged)** |

One detail worth recording, because it is invisible until it bites: the transformed feature vector
is ordered **side to move first**, while the feature indices are computed per *colour*. Everything
matched for white-to-move and was wrong for black-to-move until the two halves of the accumulator
were swapped in the output layer.

### Speed

Measured with `bench 12` on the same machine: 414k nps with the Renegade net, 52k nps with the
Stockfish 19 net — 7.9x slower. Roughly 85% of a node is the accumulator maintenance described
above: Stockfish keeps cached per-piece attack bitboards and a dirty-threat diff and pays a few row
additions per move, while this port pays a local re-enumeration per move (twice: before and after).
The evaluation itself is ~1.5 µs (32x1024 int8 dot products, already using VPMADDUBSW via an AVX2
target attribute).

That is fast enough for an A/B match and not fast enough for a release. Closing the gap means
porting Stockfish's `ThreatByMinor`-style attack caches and its `DirtyThreat` diff; the structure
here (index computation, tables, layer stack, ct conversion) would not change.
