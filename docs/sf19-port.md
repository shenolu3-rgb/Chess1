# Porting Stockfish 19's network into this engine — spec and plan

The user's net is `nn-6abd563d6cfa.nnue` (Stockfish 19's default). This document is what the source
says about that format, what it costs to load it, and — first — why the file itself cannot simply be
downloaded here.

Supersedes, for the SF19 target only, the 15.1 plan in `docs/sf-nnue-port.md`. The 15.1 work stays
valid: its reference reader (`tools/sfnnue_ref.cpp`) and oracle recipe are the template for this one.

## 0. Getting the file (the actual blocker, and its resolution)

| route | result |
|---|---|
| `tests.stockfishchess.org/api/nn/…`, `data.stockfishchess.org`, `stockfishchess.org` | connection refused (`http 000`) |
| repository copy `nn-6abd563d6cfa.nnue` on `main` | **134-byte Git LFS pointer**; real blob (138,360,528 B) on `github-cloud.githubusercontent.com`, also refused |
| GitHub LFS batch API (`github.com/.../info/lfs/objects/batch`) | reachable, returns the download href, the download itself is refused |
| huggingface.co mirrors | refused |
| npm `stockfish@19.0.2` (registry.npmjs.org — reachable) | Stockfish 19 as WebAssembly, 99 MB per wasm. Contains an SF19-format header (`0x6A448AFA`, arch hash `0xA85B2205`), but **cannot** contain a whole SF19 net: the threat-weight block alone is 59808 x 1024 x 2 = 122 MB uncompressed, more than the entire 99 MB wasm. Ruled out as a source (either re-encoded, or that header is a false positive in random weight data). |
| `codeload.github.com` | **works** — this is how the SF19 source below was obtained |

So the official weights must be handed over directly (a chat attachment lands in the workspace as a
real file, bypassing git and LFS). Everything else in this document can proceed without them.

## 1. The container: LEB128, not zstd

The pleasant surprise, and the reason this port is cheaper than the 15.1 notes feared: **SF 16+
does not use zstd.** `nnue/nnue_common.h` defines

```
Version = 0x6A448AFA                       // "network version" constant of the whole file
Leb128MagicString = "COMPRESSED_LEB128"    // written at the start of every compressed block
OutputScale = 16, WeightScaleBits = 6, FtMaxVal = 255, HiddenOneVal = 128
```

File layout (`nnue/network.cpp`):

```
u32 Version                       must equal 0x6A448AFA
u32 Hash                          must equal Network::hash, 0xA85B2205 for this architecture
u32 descriptionLength
char description[]                e.g. "Network trained with the ... nnue-pytorch trainer."
--- feature transformer, in this order (nnue_feature_transformer.h) ---
  [LEB] biases                    L1 int16
  [raw] threat weights            59808 * 1024 int16      <- uncompressed, 122 MB
  [LEB] threat psqt               59808 * 8 int32
  [raw] pawn-pair weights         PP_3Wide * 1024 int16   <- uncompressed
  [LEB] pawn-pair psqt            PP_3Wide * 8 int32
  [LEB] half-AV weights           22528 * 1024 int16
  [LEB] half-AV psqt              22528 * 8 int32
--- then 8 layer stacks, each read with raw little-endian reads ---
  fc0 bias (32 int32), fc0 weights (32 * 1024 int16)
  fc1 bias (32 int32), fc1 weights (32 * 64 int16)
  fc2 bias (1 int32),  fc2 weights (1 * 128 int16)
```

A LEB block is `"COMPRESSED_LEB128"` (17 bytes) + `u32 byteCount` + `byteCount` bytes of signed
LEB128 values (7 bits per byte, sign in bit 6). `Network::read_parameters` requires the stream to be
at EOF afterwards, so a file's length is fully determined by its contents.

**This is writable as well as readable** — a synthetic net needs about forty lines of Python, so an
SF19 oracle can be built exactly like the 15.1 one (`tools/make_sf_oracle.sh`), and the port can be
verified bit-exactly before the real weights exist.

## 2. Architecture (SFNNv16)

From `nnue/nnue_architecture.h`:

```
L1 = 1024, L2 = 32, L3 = 32, PSQTBuckets = 8, LayerStacks = 8
ThreatFeatureSet = FullThreats   (59808 features)
PairFeatureSet   = PP_3Wide      (PawnIds = 2*48 -> 96*95/2 = 4560 features)
PSQFeatureSet    = HalfKAv2_hm   (22528 features, as in 15.1)
```

Three accumulators per perspective, not one — that is the real cost of SF19 relative to 15.1:
threat pairs and pawn pairs each get their own 1024-lane accumulator and their own psqt.

The stack differs from 15.1 too:

```
fc_0: AffineTransformSparseInput<1024, 32>   (sparse input, nnz-driven; dense dot product is
                                              the correct-but-slower first implementation)
ac_sqr_0: SqrClippedReLU<32, WeightScaleBits + 1>     -> shifted by 7, not 6
ac_0:     ClippedReLU<32, WeightScaleBits + 1>
fc_1: AffineTransform<32*2, 32>
ac_sqr_1 / ac_1: <32, WeightScaleBits>
fc_2: AffineTransform<32*2 + 32*2, 1>         (128 inputs)
```

No skip-connection output and no `fwdOut` term — the 15.1 quirk of a 16th fc0 output is gone, and
fc0 emits exactly 32.

## 3. Work breakdown

1. **Container reader** — header, hash check, LEB128 decoder, block order, EOF check. Small.
2. **Feature enumeration** — the hard part. `Features::FullThreats` walks attacked/defended piece
   pairs (needs the existing attack tables), `PP_3Wide` indexes pawn pairs by pawn id. Both must be
   reproduced exactly, or the accumulator is wrong everywhere.
3. **Accumulators** — 3 per perspective, refreshed and updated incrementally; the engine's
   `makeMove` hook (`NNUE::applyUpdate`/`flush`) has to carry the extra sets.
4. **Evaluation** — dense fc0 first; sparse (`nnz`) afterwards if the speed is needed.
5. **Verification** — synthetic SF19 net (this document, §1) embedded in a Stockfish 19 built from
   `codeload` source, compared position by position with a reference reader, exactly the protocol of
   `docs/sf-nnue-port.md` §7. Tolerance: zero, not "close".
6. **The match** — only with real weights, and only after (5) is exact.

Steps 1 and 5 can be done today. Step 2 is where the time goes. The 15.1 loader (already specified,
read, and verified) is not thrown away: step 3 and step 6 reuse its shape, and the reference-reader
discipline that found the psqt interleaving bug applies unchanged.
