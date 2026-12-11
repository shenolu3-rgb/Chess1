# Porting Stockfish's NNUE into this engine — spec and plan

Status: **spec extracted from Stockfish source, implementation not started, waiting for a net file
(see §6).** Target: Stockfish **15.1**, whose evaluator is the last one that is a *simple* network.

## 0. Why 15.1 and not today's Stockfish

| | Stockfish 15.1 (`sf_15.1`) | Stockfish 16+ / 17 / 19 |
|---|---|---|
| input features | HalfKAv2_hm (22 528) | HalfKAv2_hm **+ threat features** (60 000+) |
| feature transformer | 22 528 → 1024 int16 | same idea, larger |
| hidden layers | 16 → 32 → 1 | 2 stacked layers with squaring, 8 buckets |
| incremental update | add/sub a row per changed piece | **plus** full threat-feature delta machinery |
| net container | header + raw parameters, **uncompressed** | header + **zstd-compressed blocks** |
| port size | ~400–500 lines | several times that, in a different league |

15.1 is a genuine Stockfish evaluator (that engine is roughly 3500 CCRL), so it answers the question
"is Stockfish's evaluation better than Renegade's *in this engine*" almost as well as a 2026 net
would, for a fraction of the work. Upgrading later is a separate, larger step.

## 1. File container (SF <= 15)

Little-endian throughout. Verified against Stockfish 15.1's loader, which is the authority here —
it took two attempts to get this exactly right, and Stockfish silently rejects the whole file if any
one of the three architecture hashes disagrees.

```
u32 version           must be 0x7AF32F20
u32 HashValue         0x1C102EF2 for the 15.1 architecture (see below)
u32 descLen
u8  desc[descLen]
u32 FT_HASH           FeatureTransformer::get_hash_value() = 0x7F2344B8
  i16 ftBias[1024]
  i16 ftWeight[22528 * 1024]          row-major: feature index x 1024 lanes
  i32 psqtWeight[8 * 22528]           one int32 per (bucket, feature)
then 8 identical layer stacks, bucket 0..7, each introduced by:
u32 LAYER_HASH        Network::get_hash_value() = 0x63336A4A
  i32 fc0Bias[16]      i8 fc0Weight[16][1024]
  i32 fc1Bias[32]      i8 fc1Weight[32][32]
  i32 fc2Bias[1]       i8 fc2Weight[1][32]
EOF (Stockfish requires that nothing follows)
```

`HashValue = FT_HASH ^ LAYER_HASH`: `0x7F2344B8 ^ 0x63336A4A = 0x1C102EF2`. Note this is *not* the
feature set's own hash `0x7F234CB8` — that one differs in a nibble and is easy to pick up by mistake
(we did). Total for this architecture: `12 + descLen + 4 + 46 860 288 + 8 * (4 + 17 636)`
≈ **46.9 MB + description**.

Also worth knowing before touching Stockfish's build:

* its Makefile **downloads the default net at build time** if the file is missing and **deletes it if
  the SHA-256 of the file does not match the file name** (`nn-<12 hex>.nnue`);
* the net is **embedded at link time** (`incbin`), so a Stockfish binary cannot be repointed at a
  different net by copying a file next to it — the file has to be in place before building.

## 2. Feature indexing (HalfKAv2_hm)

One table of 22 528 rows is shared by both perspectives; the perspective only selects how the index
is built:

```
index = (square ^ orient[perspective][kingSquare])
      + pieceSquare[perspective][piece]
      + kingBucket[perspective][kingSquare]
```

* `kingBucket[persp][ksq]` = `bucket(kingSquare) * 704`, where `bucket` folds the board by file
  (king on a–d files is mirrored) and by rank, 32 buckets in total for each perspective.
* `orient[WHITE][ksq]` = `SQ_H1 (7)` if the king's file is ≥ e, else `SQ_A1 (0)`;
  `orient[BLACK][ksq]` = `SQ_H8 (63)` / `SQ_A8 (56)` — this is what rotates the board for Black.
* `pieceSquare[persp][pc]` = `k * 64` with `k` = 0..5 for own pawn..king (10 for the king) and
  6..10 for the opponent's, i.e. the piece-type number doubled and offset by colour.

Fidelity note: these tables and the exact expression are taken verbatim from
`src/nnue/features/half_ka_v2_hm.h/.cpp`; they must be ported literally, not re-derived.

## 3. Accumulator and its update

Per perspective: `int16 acc[1024]`, initialised to `ftBias`, then `+= ftWeight[row]` for every active
feature, and per (perspective, feature) also `psqt[perspective][8] += psqtWeight[bucket * 22528 + row]`
for each of the 8 buckets. A move adds the destination rows and subtracts the source rows; a king move
changes every index of that perspective, so it needs a full refresh (SF calls this
`requires_refresh`). Both perspectives are maintained, side to move first.

## 4. Feature transformer output ("transform")

Not a plain ReLU — a **pair product**, which is why the accumulator is 1024 wide per perspective but
produces only 512 int8:

```
for j in 0..511:
    a = clamp(acc[perspective][j],      0, 127)
    b = clamp(acc[perspective][j + 512], 0, 127)
    output[perspective][j] = int8(a * b / 128)        # two perspectives → 1024 int8
psqt = (psqtAccum[sideToMove][bucket] - psqtAccum[other][bucket]) / 2
```

## 5. Layer stack (per output bucket) and final value

`bucket = (pieceCount - 1) / 4` (0..7). Weights are int8, biases int32,
`WeightScaleBits = 6`, `OutputScale = 16`. Exact integer semantics, straight from
`layers/{affine_transform,clipped_relu,sqr_clipped_relu}.h`:

```
l0  = fc0(transformed[1024])                        int32[16]  (bias + int8 dot product)
a0  = clamp(l0 >> 6, 0, 127)                        int8[16]   ClippedReLU
s0  = clamp(((int64)l0 * l0 >> 12) / 128, 0, 127)   int8[16]   SqrClippedReLU
x1  = concat(s0, a0)                                int8[32]
l1  = fc1(x1) -> clamp(>> 6, 0, 127)                int8[32]
l2  = fc2(l1)                                       int32      positional
psqt = (psqtAccum[sideToMove][bucket] - psqtAccum[other][bucket]) / 2
Value = (psqt + positional) / 16
```

`eval` reports Stockfish's *adjusted* form (`delta = 24 - nonPawnMaterial/9560`, blending psqt and
positional), so compare against that, not the plain average. These are the constants that "almost
work" when wrong — an off-by-one shift still produces plausible evaluations and only shows up as a
slow, unremarkable strength loss, which is why §7 demands bit-exact agreement rather than a match.

## 6. What is missing: a real net file — and why that no longer blocks the port

The real net (`nn-ad9b42354671.nnue`, ~47 MB) still has to come from outside this sandbox
(`tests.stockfishchess.org` and `data.stockfishchess.org` are unreachable; GitHub release assets
redirect to a host that is unreachable). But **the port can be verified without it**:

`tools/sfnet_gen.py` writes a synthetic file in exactly this container, with the three hashes
Stockfish computes; `tools/make_sf_oracle.sh` builds a Stockfish 15.1 that embeds it. Stockfish only
checks the container and the hashes, so the result is a working oracle: whatever it evaluates, the
port must reproduce bit for bit. Only *playing strength* needs the real weights.

```bash
sh tools/make_sf_oracle.sh /tmp/sf_oracle
printf 'position fen 4k3/8/8/8/8/8/8/4K2R w - - 0 1\neval\n' | /tmp/sf_oracle/src/stockfish
```

Reference values with the synthetic net (seed 1) — the port must match all of them exactly:

| position | Stockfish 15.1 `eval` (NNUE line) | internal |
|---|---|---|
| startpos, White to move | -1.98 | -198 |
| `4k3/8/8/8/8/8/8/4K2R w - - 0 1` | -21.45 | -2145 |
| `r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R w KQ - 0 9` | -28.94 | -2894 |
| `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1` | -8.06 | -806 |

Build note: the default Stockfish build uses LTO, whose link step fails in this container;
`optimize=no` is used by the script and costs nothing for oracle duty.

## 7. Verification protocol

1. `python3 tools/sfnet_inspect.py <net>` — validates version, hashes, description and the exact byte
   accounting of §1. This catches a wrong-architecture or truncated file immediately.
2. `sh tools/make_sf_oracle.sh` — builds the oracle (§6), independent of Stockfish's download rules.
3. Implement the evaluator, then compare against the oracle on thousands of positions
   (`tools/evalcompare.py`, to be written): the static evaluation must be **identical**, not close.
   Run this against the synthetic net first (it isolates every indexing, permutation and shift bug),
   then against the real net once it exists.
4. Only then: `tools/match.py --a ./engine --b ./engine --opta EvalFile=sf.nnue
   --optb EvalFile=renegade-net-36.nnue --games 2000 --sprt`.

The remaining unknown in the implementation is the **weight permutation inside `fc0`**
(`get_weight_index` interleaves weights four at a time, and the permutation differs between the
"small input" and "large input" specialisations of `AffineTransform`). That is exactly the kind of
bug the oracle finds in one run instead of one wasted afternoon.

## 8. Consequences to decide before merging

* **Licence.** This port is derived from Stockfish, which is GPLv3; the derived file makes the
  whole engine GPLv3 (today it is MIT, via Renegade's MIT net and PeSTO). The user has said this is
  acceptable, but it should be recorded in README/LICENSE when the port lands.
* **Scale.** Stockfish's evaluator is normalised for Stockfish's own search margins. Swapping it in
  usually needs the search's cp-dependent constants re-tuned (§5 of REVIEW.md) before it shows its
  value — a comparison that skips that step under-sells the new evaluation.
* **Speed.** The 1024-wide accumulator with a pair-product transform is *more* work per node than
  the Renegade 1600-wide one, and its 46 MB of weights are read on every make. Expect a measurable
  NPS drop; the fair comparison is Elo, not nodes/second.
