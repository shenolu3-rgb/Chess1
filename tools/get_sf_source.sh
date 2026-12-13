#!/bin/sh
# Fetch the Stockfish source we would port the evaluator from (Stockfish 15.1, the last version whose
# network is a simple feed-forward one; see docs/sf-nnue-port.md).
#
#   sh tools/get_sf_source.sh [target-dir]      # default: /tmp/sf15
#
# Kept out of the repository on purpose: Stockfish is GPLv3, this checkout is not (yet).
set -e
TARGET=${1:-/tmp/sf15}
mkdir -p "$TARGET"
URL="https://codeload.github.com/official-stockfish/Stockfish/tar.gz/refs/tags/sf_15.1"
echo "fetching $URL"
curl -fsSL "$URL" -o "$TARGET/sf_15.1.tar.gz"
tar xzf "$TARGET/sf_15.1.tar.gz" -C "$TARGET" --strip-components=1
echo "source in $TARGET/src"
echo
echo "To build it as an evaluation oracle you also need Stockfish's own net file next to the source:"
echo "  cp nn-ad9b42354671.nnue $TARGET/src/ && make -C $TARGET/src -j2 build ARCH=x86-64-modern"
echo "(Stockfish embeds the net at link time, so it will not build without the file.)"
