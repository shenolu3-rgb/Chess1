#!/usr/bin/env python3
"""Inspect a Stockfish .nnue file before any porting work: prints the container header, verifies the
byte accounting of the architecture we can implement, and says clearly when a file is something else.

    python3 tools/sfnet_inspect.py nn-ad9b42354671.nnue

Supported (and implemented in the engine port): the Stockfish <= 15 container, which stores the
parameters uncompressed. Stockfish 16+ switched to block-compressed (zstd) parameters and to a larger
architecture with threat features; those files are recognised here and rejected with an explanation
rather than quietly misinterpreted.

It also recognises a **Git LFS pointer** -- which is what a .nnue file tracked by a repository with
`*.nnue filter=lfs` actually is: 130-odd bytes of text, not a network, and the real blob lives on
GitHub's LFS storage (unreachable from a sandbox that may only see github.com/api.github.com).

Exit code: 0 = supported and consistent, 1 = problem, 2 = unsupported-but-recognised,
3 = Git LFS pointer (the file here is not the net).
"""
import argparse, struct, sys

# Stockfish's Version constant for the <= 15 container.
SF_VERSION = 0x7AF32F20

# Architecture of Stockfish 15.1 (src/nnue/nnue_architecture.h + features/half_ka_v2_hm.h).
FEATURES = 22528          # HalfKAv2_hm dimensions
FT_WIDTH = 1024           # accumulator lanes per perspective (pair-product halves it to 512)
BUCKETS = 8               # both PSQT buckets and layer stacks
FC0, FC1, FC2 = 16, 32, 1


def section(name, offset, size, note=""):
    print(f"  {name:<22} offset {offset:>10,}  {size:>12,} bytes  {note}")
    return offset + size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net")
    args = ap.parse_args()

    data = open(args.net, "rb").read()
    print(f"file    : {args.net}")
    print(f"size    : {len(data):,} bytes")

    if data.startswith(b"version https://git-lfs"):
        # The repository stores a pointer; the parameters are elsewhere.
        fields = dict(l.split(" ", 1) for l in data.decode("utf-8", "replace").splitlines()[1:] if " " in l)
        print("\nThis is a Git LFS pointer, not a network:\n")
        print(f"  real blob oid  : {fields.get('oid', '?')}")
        print(f"  real blob size : {int(fields.get('size', 0)):,} bytes")
        print("\n  The bytes live on GitHub's LFS storage (github-cloud.githubusercontent.com), which is")
        print("  usually not reachable from a sandbox. Fetch it on a machine with network access")
        print("  (`git lfs pull`) and hand the file over directly, or point the engine at the real path.")
        print("  Note GitHub refuses files over 100 MB, which is why a net this size has to be LFS.")
        return 3

    if len(data) < 12:
        sys.exit("too short to be a network")

    version, net_hash, desc_len = struct.unpack_from("<III", data, 0)
    print(f"version : 0x{version:08X}" + ("  (Stockfish <= 15 container)" if version == SF_VERSION else ""))
    print(f"hash    : 0x{net_hash:08X}   (architecture hash; must equal the ported arch)")
    print(f"desc len: {desc_len}")

    if version != SF_VERSION:
        print("\nNOT the Stockfish <= 15 container. Stockfish 16+ uses block-compressed (zstd)\n"
              "parameters and a larger architecture: a different, much bigger port. See\n"
              "docs/sf-nnue-port.md section 0.")
        return 2

    if desc_len > 4096 or 12 + desc_len > len(data):
        sys.exit(f"implausible description length {desc_len}")
    desc = data[12:12 + desc_len].decode("latin-1")
    print(f"desc    : {desc!r}")

    off = 12 + desc_len
    print("\nparameters (expected layout for the SF 15.1 architecture):")
    off = section("FT block header", off, 4, "u32 = FeatureTransformer::get_hash_value()")
    off = section("FT bias      i16", off, FT_WIDTH * 2, f"{FT_WIDTH} lanes")
    off = section("FT weights   i16", off, FEATURES * FT_WIDTH * 2, f"{FEATURES} x {FT_WIDTH}")
    off = section("FT psqt      i32", off, BUCKETS * FEATURES * 4, f"{BUCKETS} buckets x {FEATURES}")
    for b in range(BUCKETS):
        o = section(f"stack {b} header", off, 4, "u32 = Network::get_hash_value()")
        o = section(f"stack {b} fc0 bias", o, FC0 * 4)
        o = section(f"stack {b} fc0 w i8", o, FC0 * FT_WIDTH)
        o = section(f"stack {b} fc1 bias", o, FC1 * 4)
        o = section(f"stack {b} fc1 w i8", o, FC1 * FC1)
        o = section(f"stack {b} fc2 bias", o, FC2 * 4)
        off = section(f"stack {b} fc2 w i8", o, FC2 * FC1)
        if b == 0:
            print(f"  ... (7 more identical stacks)")

    print(f"\nexpected total: {off:,} bytes   actual: {len(data):,} bytes")
    if len(data) != off:
        print("MISMATCH: this is a different architecture (or a compressed/trimmed file).\n"
              "Do not start the port from it -- find a file that matches, or extend the spec first.")
        return 1
    print("\nOK: container and byte accounting match the Stockfish 15.1 architecture.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
