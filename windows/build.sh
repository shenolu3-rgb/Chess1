#!/bin/bash
# Zig 0.13.0 cross-build, fixed Haswell ISA (AVX2), no tablebases.
set -eu
cd "$(dirname "$0")/.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
# Zig's Windows runtime lacks GCC CPU dispatch globals. Fold CPU checks
# for this fixed target and annotate Clang's unused AVX512 intrinsics.
sed -E 's/target\("avx512/target("evex512,avx512/g;s/__builtin_cpu_supports\("(ssse3|avx2)"\)/true/g;s/__builtin_cpu_supports\("avx512[a-z]+"\)/false/g' chess_engine_nnueSF.cpp > "$d/engine.cpp"
zig c++ -target x86_64-windows-gnu -mcpu=haswell -O3 -std=c++17 -Wl,--stack,33554432 "$d/engine.cpp" -o "$d/engine.exe"
cat nn-6abd563d6cfa.part_a{a,b} > "$d/nn-6abd563d6cfa.nnue"
cp windows/Benchmark.bat "$d/"
zip -qj -1 Chess1-Benchmark.zip "$d/engine.exe" "$d/Benchmark.bat" "$d/nn-6abd563d6cfa.nnue"
