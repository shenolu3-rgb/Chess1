#!/bin/sh
# Build a Stockfish 15.1 that evaluates with a *synthetic* network, so the port of its evaluator can
# be verified before a real net file is available.
#
#   sh tools/make_sf_oracle.sh [target-dir]        # default /tmp/sf15
#   printf 'position startpos\neval\nquit\n' | /tmp/sf15/src/stockfish | grep 'NNUE evaluation'
#
# Stockfish validates three things in a network file: the container version, the combined
# architecture hash in the header, and a per-block architecture hash before every parameter block.
# It also embeds its net at link time, downloads it at build time if missing, and *deletes the file
# if its SHA-256 does not match the file name*. This script therefore generates a net with the exact
# hashes Stockfish computes, renames it to match its own SHA-256, and points the default name at it.
# The result is an oracle: whatever value it prints, the ported evaluator must reproduce exactly.
#
# optimize=no is deliberate: the LTO link used by the default build fails in this container.
set -e
TARGET=${1:-/tmp/sf15}
REPO=$(cd "$(dirname "$0")/.." && pwd)

sh "$REPO/tools/get_sf_source.sh" "$TARGET" >/dev/null

python3 "$REPO/tools/sfnet_gen.py" "$TARGET/src/synth.nnue"
SHA=$(sha256sum "$TARGET/src/synth.nnue" | cut -c1-12)
NET="nn-$SHA.nnue"
mv "$TARGET/src/synth.nnue" "$TARGET/src/$NET"
sed -i "s/#define EvalFileDefaultName   \"nn-[a-z0-9]*\.nnue\"/#define EvalFileDefaultName   \"$NET\"/" "$TARGET/src/evaluate.h"

make -C "$TARGET/src" -j2 build ARCH=x86-64-modern optimize=no >/dev/null
printf 'position startpos\neval\nquit\n' | "$TARGET/src/stockfish" | grep -E 'NNUE evaluation|ERROR' || true
echo
echo "oracle   : $TARGET/src/stockfish"
echo "embedded : $NET (synthetic weights, seed 1)"
echo "usage    : printf 'position fen <FEN>\\neval\\nquit\\n' | $TARGET/src/stockfish | grep 'NNUE evaluation'"
