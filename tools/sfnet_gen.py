#!/usr/bin/env python3
"""Generate a *synthetic but structurally valid* Stockfish 15.1 network file.

Why this exists: the port of Stockfish's evaluator cannot be verified without a network file, and a
real one is ~47 MB from a host that may not be reachable. Stockfish only checks the file's version
and architecture hash, so a file with the right shape and pseudorandom weights is enough to turn a
locally built Stockfish into an *evaluation oracle*: whatever it computes from this file, our port
must reproduce bit for bit. Only the playing strength is missing, and that needs the real net.

    python3 tools/sfnet_gen.py /tmp/sf15/src/nn-ad9b42354671.nnue
    python3 tools/sfnet_gen.py out.nnue --hash 0x63336A4A --seed 7

The default hashes are Stockfish 15.1's: `HashValue = 0x1C102EF2` in the file header, and the
per-block headers `FeatureTransformer::get_hash_value() = 0x7F2344B8` and
`Network::get_hash_value() = 0x63336A4A`. Stockfish rejects the file if any of the three disagrees. Layout and sizes are documented in docs/sf-nnue-port.md.
"""
import argparse, random, struct

FEATURES, FT_WIDTH, BUCKETS = 22528, 1024, 8
FC0, FC1, FC2 = 16, 32, 1
VERSION = 0x7AF32F20
# Three constants, all from Stockfish 15.1's own headers:
#   HashValue            = FeatureTransformer::get_hash_value() ^ Network::get_hash_value()
#   FT_HASH              = FeatureTransformer::get_hash_value()
#   LAYER_HASH           = Network::get_hash_value()
# The file carries HashValue in its header and then repeats FT_HASH / LAYER_HASH before each
# parameter block, and Stockfish rejects the whole file if any of them disagrees.
SF15_ARCH_HASH = 0x1C102EF2
SF15_FT_HASH = 0x7F2344B8
SF15_LAYER_HASH = 0x63336A4A


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--hash", type=lambda s: int(s, 0), default=SF15_ARCH_HASH)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ft-hash", type=lambda s: int(s, 0), default=SF15_FT_HASH)
    ap.add_argument("--layer-hash", type=lambda s: int(s, 0), default=SF15_LAYER_HASH)
    ap.add_argument("--desc", default="Features=HalfKAv2_hm(Friend), synthetic net for port verification")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    desc = args.desc.encode()

    def i16(lo, hi, n):        # plausible magnitudes: the accumulator must not overflow int16
        return struct.pack(f"<{n}h", *(rng.randint(lo, hi) for _ in range(n)))

    def i32(lo, hi, n):
        return struct.pack(f"<{n}i", *(rng.randint(lo, hi) for _ in range(n)))

    def i8(lo, hi, n):
        return struct.pack(f"<{n}b", *(rng.randint(lo, hi) for _ in range(n)))

    out = [struct.pack("<III", VERSION, args.hash, len(desc)), desc]
    out.append(struct.pack("<I", args.ft_hash))                # feature transformer block header
    out.append(i16(-100, 100, FT_WIDTH))                       # feature transformer bias
    out.append(i16(-512, 512, FEATURES * FT_WIDTH))            # feature transformer weights
    out.append(i32(-2000, 2000, BUCKETS * FEATURES))           # psqt weights
    for _ in range(BUCKETS):                                   # 8 layer stacks
        out.append(struct.pack("<I", args.layer_hash))          # layer-stack block header
        out.append(i32(-100, 100, FC0))                        # fc0 bias
        out.append(i8(-100, 100, FC0 * FT_WIDTH))              # fc0 weights
        out.append(i32(-100, 100, FC1))                        # fc1 bias
        out.append(i8(-100, 100, FC1 * FC1))                   # fc1 weights
        out.append(i32(-100, 100, FC2))                        # fc2 bias
        out.append(i8(-100, 100, FC2 * FC1))                   # fc2 weights
    data = b"".join(out)
    open(args.out, "wb").write(data)
    print(f"wrote {args.out}: {len(data):,} bytes, version 0x{VERSION:08X}, hash 0x{args.hash:08X}")


if __name__ == "__main__":
    main()
