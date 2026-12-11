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

## 1. File container (SF ≤ 15)

Little-endian throughout:

```
u32 version          must be 0x7AF32F20
u32 hash             network architecture hash (see §2); SF refuses a mismatch
u32 descLen          length of the free-text description
u8  desc[descLen]    e.g. "Features=HalfKAv2_hm(Friend), Network: ..."
-- feature transformer --
i16 ftBias[1024]
i16 ftWeight[22528 * 1024]          row-major: feature index × 1024 lanes
i32 psqtWeight[8 * 22528]           one int32 per (bucket, feature)
-- then 8 identical layer stacks, bucket 0..7 --
i32 fc0Bias[16]        i8 fc0Weight[16][1024]
i32 fc1Bias[32]        i8 fc1Weight[32][32]
i32 fc2Bias[1]         i8 fc2Weight[1][32]
EOF (SF requires that nothing follows)
```

Accounted size for this architecture: `12 + descLen + 2 048 + 46 137 344 + 720 896 + 141 088`
≈ **47.0 MB**. A file of another size is a different architecture (or the compressed container).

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

`bucket = (pieceCount - 1) / 4`, clamped to 0..7. Weights are int8, biases int32, and every
affine layer multiplies then shifts by `WeightScaleBits = 6`:

```
l0  = fc0(transformed[1024])        -> int32[16]
a0  = clamp(l0, 0, 255) >> 6        -> int8[16]            (ClippedReLU)
s0  = clamp(l0 * l0 >> 19, 0, 255) >> 6  -> int8[16]       (SqrClippedReLU)
x1  = concat(s0, a0)                -> int8[32]
l1  = fc1(x1) -> clamp -> >> 6       -> int8[32]
l2  = fc2(l1)                       -> int32 (positional, before scaling)
Value = (psqt + positional) / OutputScale                    OutputScale = 16
      (SF's search uses an "adjusted" blend with delta = 24 - nonPawnMaterial/9560; plain `eval`
       reports the adjusted form, so the oracle below must be compared against the right one)
```

**Everything above must be re-read from the source while implementing** — the shifts and clamps in
`src/nnue/layers/{affine_transform,clipped_relu,sqr_clipped_relu}.h` are the part that silently
produces "almost right" evaluations, and "almost right" is invisible in a match until it is
expensive.

## 6. What is missing: a net file

The port needs `nn-ad9b42354671.nnue` (Stockfish 15.1's default net, ~47 MB). It cannot be fetched
from this sandbox: `tests.stockfishchess.org` and `data.stockfishchess.org` are unreachable, GitHub
release assets redirect to a host that is unreachable, and Stockfish *embeds* its nets at link time,
so even the npm-bundled binaries do not carry a loadable file. Instructions are in the project
message; drop the file in the repository root.

## 7. Verification protocol (before any match)

1. `python3 tools/sfnet_inspect.py nn-ad9b42354671.nnue` — validates version, architecture hash,
   description and the exact byte accounting of §1. Any mismatch is caught here, not in a match.
2. Build Stockfish 15.1 from source in a scratch directory (`tools/get_sf_source.sh`) **with the
   same net file** in `src/`, so its `eval` command is available as the oracle.
3. `tools/evalcompare.py` (to be written): feed a few thousand FENs to both, compare our static
   evaluation against `Stockfish eval`'s final NNUE value. They must agree to within the reported
   rounding *exactly*, not approximately; anything else is a porting bug.
4. Only then: `tools/match.py --a ./engine --b ./engine --opta EvalFile=sf.nnue
   --optb EvalFile=renegade-net-36.bin --games 2000 --sprt`.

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
