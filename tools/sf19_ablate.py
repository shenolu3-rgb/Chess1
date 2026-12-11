#!/usr/bin/env python3
"""Zero parts of a Stockfish net to isolate a feature set during port development.

    python3 tools/sf19_ablate.py net.nnue --out /tmp/abl --zero threat,pair

The container is uncompressed, so ablating is a byte edit. Zeroing a feature set's weight block
removes that set's contribution to every accumulator, which is what makes an incremental port
verifiable: implement the position-square features, ablate threat+pairs, and compare against an
oracle built with the same ablated net. Whatever still differs is the code being written, not the
code that is not written yet.

The output is named nn-<sha256[:12]>.nnue, so Stockfish accepts it as a legitimate net.
"""
import argparse
import hashlib
import os
import struct

L1 = 1024
THREAT_FEATURES = 59808
PAIR_FEATURES = 4560
PSQ_FEATURES = 67584
RAW_STACKS = 192


def blocks(data):
    """Offsets of the feature-transformer block, computed from the file's own header."""
    desc_len = struct.unpack_from("<I", data, 8)[0]
    off = 12 + desc_len + 4                 # reserved
    off += 4 + 4 + 4                        # table hash, raw stacks, stored stacks
    off += 2 * RAW_STACKS                   # fallback table
    spans = {}
    spans["bias"] = (off, off + L1 * 2); off += L1 * 2
    spans["threat"] = (off, off + THREAT_FEATURES * L1); off += THREAT_FEATURES * L1
    spans["pair"] = (off, off + PAIR_FEATURES * L1); off += PAIR_FEATURES * L1
    spans["psq"] = (off, off + PSQ_FEATURES * L1); off += PSQ_FEATURES * L1
    return spans, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--zero", default="threat,pair", help="comma separated: bias,threat,pair,psq")
    ap.add_argument("--out", default="/tmp", help="directory for the ablated net")
    args = ap.parse_args()

    data = bytearray(open(args.net, "rb").read())
    spans, ft_end = blocks(data)
    for name in [s.strip() for s in args.zero.split(",") if s.strip()]:
        if name not in spans:
            raise SystemExit(f"unknown block {name!r}, choose from {sorted(spans)}")
        lo, hi = spans[name]
        data[lo:hi] = bytes(hi - lo)
        print(f"zeroed {name:<7} {hi - lo:>12,} bytes at offset {lo:,}")

    digest = hashlib.sha256(data).hexdigest()
    name = f"nn-{digest[:12]}.nnue"
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, name)
    open(path, "wb").write(data)
    print(f"wrote  {path}")
    print(f"sha256 {digest}")
    print(f"feature transformer ends at {ft_end:,} of {len(data):,}")


if __name__ == "__main__":
    main()
