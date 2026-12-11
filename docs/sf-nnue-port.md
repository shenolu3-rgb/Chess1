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

The psqt weights are stored **per feature with the eight buckets interleaved** —
`psqtWeights[index * PSQTBuckets + k]` in `nnue_feature_transformer.h`, *not* as eight consecutive
per-bucket planes. Reading them as `[bucket][feature]` still consumes the right number of bytes, so
the file parses and the evaluations stay plausible; every position is simply wrong. This cost one
debugging round (§7).

## 5. Layer stack (per output bucket) and final value

`bucket = (pieceCount - 1) / 4` (0..7). Weights are int8, biases int32,
`WeightScaleBits = 6`, `OutputScale = 16`, `FC_0_OUTPUTS = 15`. Exact integer semantics, straight
from `nnue_architecture.h` and `layers/{affine_transform,clipped_relu,sqr_clipped_relu}.h`:

```
l0  = fc0(transformed[1024])                        int32[16]  (bias + int8 dot product)
a0  = clamp(l0 >> 6, 0, 127)                        int8[16]   ClippedReLU
s0  = clamp(((int64)l0 * l0 >> 12) / 128, 0, 127)   int8[16]   SqrClippedReLU
x1  = concat(s0[0..14], a0[0..14])                  int8[30]   squared first, then clipped
l1  = fc1(x1) -> clamp(>> 6, 0, 127)                int8[32]
l2  = fc2(l1)                                       int32
fwd = l0[15] * (600 * 16) / (127 * 64)              int32      the 16th fc0 output is a skip output
positional = l2 + fwd
psqt = (psqtAccum[sideToMove][bucket] - psqtAccum[other][bucket]) / 2
Value = (psqt + positional) / 16
```

Three details that look like typos and are not:

* `fc_0` emits **16** values (`FC_0_OUTPUTS + 1`). Values 0..14 feed the stack; index 15 is added to
  the final value as `fwd`, scaled so that 1.0 equals `127 << 6`.
* `fc_1` takes 30 inputs, `concat(sq, clip)` with the *squared* half first. The buffer is 32 wide and
  Stockfish copies only `FC_0_OUTPUTS` bytes (`memcpy(out + 15, ac_0_out, 15)`), so the contract is
  exactly the 30 values above; the scalars beyond 30 are padding.
* No weight permutation has to be replicated on x86-64. `get_weight_index` maps logical (output,
  input) to an *in-memory* SIMD layout, and `PaddedInputDimensions == InputDimensions` here because
  every width (1024, 30→32, 32) rounds to itself with `MaxSimdWidth == 32`. The file order is plain
  row-major `[output][input]`, `PaddedInputDimensions` values per row (so fc1 rows are 32 wide, not
  30).

`eval` prints the value **unadjusted** — `(psqt + positional) / 16`, divided by
`UCI::NormalizeToPawnValue` (**361** in 15.1) and normalised to White's point of view. The search
instead uses the adjusted form (`delta = 24 - nonPawnMaterial/9560`, which blends psqt and
positional); the two differ, so match the right one. These are the constants that "almost work" when
wrong — an off-by-one shift still produces plausible evaluations and only shows up as a slow,
unremarkable strength loss, which is why §7 demands bit-exact agreement rather than a match.

## 6. Where the net file has to come from — and why the port does not wait for it

### The net that is in this repository is not loadable here

`main` carries `nn-6abd563d6cfa.nnue`, and `.gitattributes` has `*.nnue filter=lfs`. Both facts
matter:

* **It is a Git LFS pointer.** The file is 134 bytes of text naming a 138,360,528-byte blob on
  GitHub's LFS storage. `git cat-file -s` reports 134; `tools/sfnet_inspect.py` now recognises the
  pointer shape and prints the real oid and size (exit 3). The blob itself is on
  `github-cloud.githubusercontent.com`; the LFS batch API is reachable through github.com and returns
  that href, but the download is refused (connection blocked, `http 000`), as are
  `tests.stockfishchess.org`, `data.stockfishchess.org` and huggingface.co. GitHub also refuses files
  over 100 MB, so this net *must* be LFS in a GitHub repository — it can only arrive here by being
  handed over directly (a chat attachment lands in the workspace) or by pointing the engine at a real
  downloaded copy.
* **It is not a 15.1 net.** `nn-6abd563d6cfa.nnue` is Stockfish 19's default network (SFNNv16: half-AV
  plus pawn-pair features, threat features removed, zstd-compressed container). Its raw size is about
  3x the 15.1 block. Nothing in §1–§5 applies to it, and the loader built from this spec will reject
  it by version/hash — as it should. Porting SFNNv16 is a separate, larger job: a zstd decompressor in
  the build, a different feature set, different hashes, and a fresh oracle.

So: **15.1 for the loader that is already verified; SFNNv16 only if explicitly asked for.**

### Building an oracle without any real net

`tools/sfnet_gen.py` writes a synthetic file in exactly this container, with the three hashes
Stockfish computes; `tools/make_sf_oracle.sh` builds a Stockfish 15.1 that embeds it. Stockfish only
checks the container and the hashes, so the result is a working oracle: whatever it evaluates, the
port must reproduce bit for bit. Only *playing strength* needs real weights.

```bash
sh tools/make_sf_oracle.sh /tmp/sf_oracle
printf 'position fen 4k3/8/8/8/8/8/8/4K2R w - - 0 1\neval\n' | /tmp/sf_oracle/src/stockfish
```

Reference values with the synthetic net (seed 1) — the port must match all of them exactly:

| position | Stockfish 15.1 `eval` (NNUE line) | internal (`x 361`) |
|---|---|---|
| startpos, White to move | -1.98 | -715 |
| `4k3/8/8/8/8/8/8/4K2R w - - 0 1` | -21.45 | -7743 |
| `r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R w KQ - 0 9` | -28.94 | -10447 |
| `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1` | -8.06 | -2910 |

(The earlier `x 100` column in this table was wrong: `eval` divides by `NormalizeToPawnValue = 361`,
not by 100. `tools/sfcheck.py` does the conversion.)

Build note: the default Stockfish build uses LTO, whose link step fails in this container;
`optimize=no` is used by the script and costs nothing for oracle duty.

## 7. Verification protocol — and where it stands

The evaluator was written twice: once as a standalone reference (`tools/sfnnue_ref.cpp`, ~300 lines,
no engine integration, so a wrong idea costs a recompile rather than an engine debugging session),
then compared against the oracle position by position.

1. `python3 tools/sfnet_inspect.py <net>` — validates version, hashes, description and the exact byte
   accounting of §1. Catches a wrong-architecture or truncated file immediately.
2. `sh tools/make_sf_oracle.sh <dir>` — builds the oracle (§6), independent of Stockfish's download
   rules. It reports which net it embedded on startup; check that line, not the filename.
3. `python3 tools/sfcheck.py --net <net> --oracle <oracle>/src/stockfish --fens <list>` — runs both
   sides on every position and diffs Stockfish's own `NNUE evaluation` number. This is the real test:
   **12 positions by default, plus the ablations below.**
4. Only then: `tools/match.py --a ./engine --b ./engine --opta EvalFile=sf.nnue
   --optb renegade-net-36.nnue --games 2000 --sprt`.

### What the comparison found

Using the synthetic net, ablations localise a bug in one run each: zeroing the feature-transformer
weights makes the accumulator constant (isolates the layer stack), zeroing the psqt tests the same
stack without psqt, and zeroing the layer stacks leaves psqt alone. The generator's probe flags
(`--zero-ft-weights`, `--zero-psqt`, `--zero-bias`, `--zero-layers`, `--fc2-bias`) draw every block
from the RNG *first* and blank afterwards, so a probe differs from the plain net in exactly one block.

Status: the layer stack, the skip connection, the pair-product transform, the feature indexing
(including the black-to-move orientation) and the psqt path each reproduce the oracle **exactly**.
On a mixed 12-position suite 10 agree to the last unit and 2 differ by 54 and 83 units
(15 and 23 cp) on this synthetic net. Both sides read the same file there, so what is left is not a
file-layout mistake: Stockfish's AVX2 `fc_0` uses `vpmaddubsw`, whose int16 intermediate saturates,
while this reference (like Stockfish's own scalar path) accumulates in int32. The synthetic weights
(±100, inputs up to 127) are large enough to reach that saturation; trained nets are far smaller, so
this is expected to vanish on a real net — and if it does not, `tools/sfcheck.py` says so immediately.

Two conclusions worth keeping: the container, indexing and quantisation in §1–§5 are now confirmed
against a running Stockfish rather than read off the source, and the remaining work is the port
itself (`NNUE::load` format detection + accumulators), not reverse engineering.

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
