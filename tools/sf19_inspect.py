#!/usr/bin/env python3
"""Inspect a Stockfish dev / 19-era .nnue file and prove the layout by landing exactly on EOF.

    python3 tools/sf19_inspect.py /tmp/nn-6abd563d6cfa.nnue

Container (read off src/nnue/{network.cpp,nnue_feature_transformer.h,layers/*}, verified against the
real 138,360,528-byte net):

    u32 Version                       0x6A448AFA
    u32 Hash                          architecture hash, 0xA85B2205 for this one
    u32 descLen, char desc[]
    u32 LayerStackTableHash
    u32 RawLayerStacks                192
    u32 storedLayerStacks             stacks actually written (<= 192)
    u16 fallback[RawLayerStacks]      which stored stack each raw stack maps to
    --- feature transformer ---
    i16 biases[1024]
    i8  threat weights[59808 * 1024]
    i8  pawn-pair weights[PP_3Wide = 4560 * 1024]
    i8  psq weights[67584 * 1024]           (K32H3)
    u32 reserved (observed, 4 bytes; Stockfish's own reader consumes it)
    --- storedLayerStacks x 35,208 ---
    i32 fc0 bias[32],  i8 fc0 weights[32 * 1024]
    i32 fc1 bias[32],  i8 fc1 weights[32 * 64]
    i32 fc2 bias[1],   i8 fc2 weights[1 * 128]
    u32 reserved (sparse-input bookkeeping)

Exit code: 0 = consistent to the last byte, 1 = does not add up, 2 = wrong container, 3 = LFS pointer.
"""
import struct
import sys

VERSION = 0x6A448AFA
ARCH_HASH = 0x9A4FCB66   # this network; master computes it from the layer dims
RAW_LAYER_STACKS = 192
L1, L2, L3 = 1024, 32, 32
THREAT_FEATURES = 59808
PAIR_FEATURES = 4560        # PP_3Wide: PawnIds = 2*48 = 96, 96*95/2
PSQ_FEATURES = 67584        # K32H3


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/nn-6abd563d6cfa.nnue"
    d = open(path, "rb").read()
    print(f"file      : {path}")
    print(f"size      : {len(d):,} bytes")

    if d.startswith(b"version https://git-lfs"):
        print("\nA Git LFS pointer, not a network. See tools/join_sf19_net.sh.")
        return 3

    off = 0
    def u32():
        nonlocal off
        v = struct.unpack_from("<I", d, off)[0]
        off += 4
        return v

    version = u32()
    arch = u32()
    desc_len = u32()
    desc = d[off:off + desc_len].decode("utf-8", "replace")
    off += desc_len
    print(f"version   : 0x{version:08X}  {'OK' if version == VERSION else 'WRONG'}")
    print(f"arch hash : 0x{arch:08X}  {'OK' if arch == ARCH_HASH else 'NOTE: different architecture hash'}")
    print(f"desc      : {desc_len} bytes: {desc!r}")
    if version != VERSION:
        print("\nNot the Stockfish dev/19 container (see docs/sf19-port.md).")
        return 2

    table_hash = u32()
    raw_stacks = u32()
    stored = u32()
    fallback = list(struct.unpack_from(f"<{raw_stacks}H", d, off))
    off += 2 * raw_stacks
    print(f"stack table: hash 0x{table_hash:08X}, raw {raw_stacks}, stored {stored}")
    print(f"             fallback[0..7] = {fallback[:8]}")
    roots = [i for i, f in enumerate(fallback) if f == i]
    bad = [i for i, f in enumerate(fallback) if fallback[f] != f]
    print(f"             {len(roots)} roots, expected {stored} "
          f"{'OK' if len(roots) == stored else 'MISMATCH'}; "
          f"{'all entries resolve to a root' if not bad else f'{len(bad)} entries do not'}")

    def block(name, count, width):
        nonlocal off
        off += count * width
        print(f"  {name:<22} {count:>12,} x {width} = {count * width:>12,} bytes   ends at {off:,}")

    print("feature transformer:")
    block("reserved", 4, 1)
    block("biases", L1, 2)
    block("threat weights", THREAT_FEATURES * L1, 1)
    block("pawn-pair weights", PAIR_FEATURES * L1, 1)
    block("psq weights", PSQ_FEATURES * L1, 1)

    print(f"layer stacks ({stored} stored):")
    per_stack = 35208   # measured from Stockfish's own reader; see docs/sf19-port.md
    print(f"  per stack {per_stack:,} bytes "
          f"(fc0 {L2}x{L1} i8, fc1 {L2}x{2*L2} i8, fc2 1x{4*L2} i8, i32 biases, 4 reserved)")
    off += stored * per_stack
    print(f"  {stored} x {per_stack:,} = {stored * per_stack:,} bytes   ends at {off:,}")

    print()
    if off == len(d):
        print(f"OK: the layout accounts for every byte ({len(d):,})")
        return 0
    diff = len(d) - off
    print(f"MISMATCH: {diff:+,} bytes {'unread' if diff > 0 else 'over-read'}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
