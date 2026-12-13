#!/bin/sh
# Build a Stockfish 19 that embeds a given .nnue, so the port has something to be wrong against.
#   sh tools/make_sf19_oracle.sh /tmp/sf19oracle /tmp/nn-6abd563d6cfa.nnue
# Source comes from codeload (reachable from the sandbox); the default net is patched by name.
set -e
DIR=${1:-/tmp/sf19oracle}
NET=${2:-/tmp/nn-6abd563d6cfa.nnue}
[ -f "$NET" ] || { echo "no net at $NET -- run tools/join_sf19_net.sh first"; exit 1; }
mkdir -p "$DIR"
if [ ! -d "$DIR/src" ]; then
    curl -sL "https://codeload.github.com/official-stockfish/Stockfish/tar.gz/refs/tags/sf_19" \
      | tar xz -C "$DIR" --strip-components=1
fi
NAME=$(basename "$NET")
cp "$NET" "$DIR/src/$NAME"
sed -i "s/#define EvalFileDefaultName   \"nn-[a-z0-9]*\.nnue\"/#define EvalFileDefaultName   \"$NAME\"/;s/#define EvalFileDefaultName \"nn-[a-z0-9]*\.nnue\"/#define EvalFileDefaultName \"$NAME\"/" "$DIR/src/evaluate.h"
grep -n 'EvalFileDefaultName' "$DIR/src/evaluate.h"
cd "$DIR/src" && rm -f evaluate.o
make -j2 build ARCH=x86-64-modern optimize=no 2>&1 | tail -3
echo "--- oracle ---"
printf 'position startpos\neval\nquit\n' | ./stockfish 2>&1 | grep -i 'NNUE evaluation' | head -2
