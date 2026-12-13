#!/bin/sh
# Reassemble the Stockfish 19 network from the two parts tracked on main, and verify it.
# The parts exist because GitHub refuses files over 100 MB; concatenating them must reproduce the
# blob whose sha256 names the file.
set -e
# Default: next to the engine, which is where the engine looks for its default network.
OUT=${1:-nn-6abd563d6cfa.nnue}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git show origin/main:nn-6abd563d6cfa.part_aa > "$TMP/aa"
git show origin/main:nn-6abd563d6cfa.part_ab > "$TMP/ab"
cat "$TMP/aa" "$TMP/ab" > "$OUT"
SIZE=$(wc -c < "$OUT")
SHA=$(sha256sum "$OUT" | cut -d' ' -f1)
echo "joined  : $OUT"
echo "size    : $SIZE bytes (expected 138360528)"
echo "sha256  : $SHA"
echo "expected: 6abd563d6cfaffd0d648c21bfd0417a90984907ea824c45cf21da6d211a708df"
[ "$SIZE" = "138360528" ] || { echo "SIZE MISMATCH"; exit 1; }
[ "$SHA" = "6abd563d6cfaffd0d648c21bfd0417a90984907ea824c45cf21da6d211a708df" ] || { echo "SHA MISMATCH"; exit 1; }
echo "OK: the parts reassemble into the exact network Stockfish 19 ships"
