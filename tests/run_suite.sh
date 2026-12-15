#!/bin/bash
# Regression suite for the engine.  Everything is deterministic except the timings.
#
#   tests/run_suite.sh [label]
#
# Writes the whole log to tests/out/<label>.txt (default label: "run") and keeps the binaries it
# built in tests/out/ so that two stages can be compared with plain `diff`.
#
# Requirements:
#   * a C++17 compiler -- $CXX, default g++ (on the tablet: CXX=clang++)
#   * a C compiler for Fathom -- $CC, default gcc (on the tablet: CC=clang)
#   * python3 (only for the eval comparison against tests/sf_expected.txt)
#   * nn-6abd563d6cfa.nnue, and its .part_aa/.part_ab pieces, in the repo root
#   * Fathom, in fathom/, fathom/src/, third_party/fathom/ or third_party/fathom/src/ --
#     without it the suite still runs, with the Syzygy parts skipped
#   * `timeout` is not needed; nothing here waits for input
#
# On the tablet that is:  ARCH="" CC=clang CXX=clang++ ./tests/run_suite.sh tablet
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1
L=${1:-run}
CXX=${CXX:-g++}
CC=${CC:-gcc}                  # Fathom's tbprobe.c is C; separate knob, e.g. CC=clang
ARCH=${ARCH:-}                 # e.g. ARCH=-march=native, or empty for a portable/tablet build
SRC=${SRC:-chess_engine_nnueSF.cpp}   # a different file is useful for before/after runs
INC=${INC:-$ROOT}                      # where the perft/EP harnesses find chess_engine_nnueSF.cpp
OUT=$ROOT/tests/out
mkdir -p "$OUT"
LOG=$OUT/$L.txt
: > "$LOG"
say() { echo "$@" | tee -a "$LOG"; }

say "=== $L $(date -u +%FT%TZ)  CXX=$CXX CC=$CC ARCH='${ARCH}'"

# ---- Fathom -------------------------------------------------------------------------------------
FATHOM=
for d in "$ROOT/fathom" "$ROOT/fathom/src" "$ROOT/third_party/fathom" "$ROOT/third_party/fathom/src"; do
    [ -f "$d/tbprobe.c" ] && FATHOM=$d && break
done
TBOBJ=""
if [ -n "$FATHOM" ]; then
    TBOBJ=$OUT/tbprobe_$L.o
    if ! $CC -O2 -std=gnu11 -pthread -I"$FATHOM" -DTB_NO_HELPER_API -c "$FATHOM/tbprobe.c" -o "$TBOBJ" 2>"$OUT/build_tb.log"; then
        say "tbprobe.c failed to build, Syzygy tests skipped"; TBOBJ=""
    fi
else
    say "Fathom not found: building without Syzygy"
fi

# ---- build --------------------------------------------------------------------------------------
ENG=$OUT/engine_$L
if [ -n "$TBOBJ" ]; then
    $CXX -O3 $ARCH -std=c++17 -pthread -I"$FATHOM" -DTB_NO_HELPER_API -DUSE_SYZYGY \
        "$SRC" "$TBOBJ" -o "$ENG" 2>"$OUT/build_$L.log"
else
    $CXX -O3 $ARCH -std=c++17 -pthread "$SRC" -o "$ENG" 2>"$OUT/build_$L.log"
fi
if [ ! -x "$ENG" ]; then say "BUILD FAILED"; tail -20 "$OUT/build_$L.log"; exit 1; fi
say "build ok  ($(grep -c 'warning:' "$OUT/build_$L.log") warnings, $(stat -c%s "$ENG") bytes)"

# ---- perft --------------------------------------------------------------------------------------
say "--- perft"
$CXX -O2 $ARCH -std=c++17 -I"$INC" tests/perft_suite.cpp -o "$OUT/perft_$L" 2>"$OUT/build_perft_$L.log"
"$OUT/perft_$L" | tail -1 | tee -a "$LOG"

# ---- NNUE self-checks ---------------------------------------------------------------------------
say "--- nnuecheck 3 (incremental accumulators vs full recompute)"
"$ENG" nnuecheck nn-6abd563d6cfa.nnue 3 2>/dev/null | grep -E "^(PASS|FAIL|RESULT)" | tee -a "$LOG"

say "--- nnuelazy (lazy path, random make/unmake/null sequences)"
"$ENG" nnuelazy nn-6abd563d6cfa.nnue 2>/dev/null | tail -2 | tee -a "$LOG"

# ---- first-layer kernels ------------------------------------------------------------------------
# Cheap and part of the result on every architecture: on x86 it re-tests the ssse3/avx2/vnni paths
# that the search uses, and on the tablet it is the only thing that can test the ARM dot-product
# kernel, which no other check in this suite reaches. Also prints which kernel the first layer uses.
say "--- sf19kernels (first-layer kernels vs the 64-bit reference)"
"$ENG" sf19kernels 2>/dev/null | tee -a "$LOG"

# ---- en passant / hash differential -------------------------------------------------------------
say "--- en passant legality + incremental hash differential"
$CXX -O2 $ARCH -std=c++17 -pthread -I"$INC" tests/ep_enpassant_diff.cpp ${TBOBJ:+"$TBOBJ"} \
     ${TBOBJ:+-I"$FATHOM" -DTB_NO_HELPER_API -DUSE_SYZYGY} -o "$OUT/epdiff_$L" 2>"$OUT/build_ep_$L.log"
"$OUT/epdiff_$L" 1 | tail -2 | tee -a "$LOG"

# ---- transposition table invariants -------------------------------------------------------------
# Built against the engine source itself, so it tests the real probeTT()/storeTT()/ttBucketBase():
# no probe may report a hit for another position, no store may leave one key in both lanes, a shallow
# store may not evict a deeper entry of a different position, and Hash N MB must be exactly N MB.
# Fast (a fraction of a second) and it needs no NNUE file or tablebases.
say "--- TT invariants (probe/store keys, replacement order, exact sizing, 4 threads)"
$CXX -O2 $ARCH -std=c++17 -pthread -I"$INC" tests/tt_test.cpp -o "$OUT/tttest_$L" 2>"$OUT/build_tt_$L.log"
"$OUT/tttest_$L" | tail -3 | tee -a "$LOG"

# ---- evaluation against Stockfish's own NNUE ----------------------------------------------------
say "--- eval vs Stockfish (frozen oracle: tests/sf_expected.txt)"
if [ -f tests/sf_expected.txt ]; then
    "$ENG" sf19eval nn-6abd563d6cfa.nnue < tests/fens.txt > "$OUT/eval_$L.txt" 2>/dev/null
    python3 tests/compare_eval.py "$OUT/eval_$L.txt" | tee -a "$LOG"
else
    say "no oracle file, compare_eval skipped"
fi

# ---- benchmark ----------------------------------------------------------------------------------
say "--- bench 15"
# bench 15 is deterministic and architecture independent, so its node count is a check that the
# search did not change. Update this number when a change is *meant* to move it.
#   10479394 = base branch (one entry per position)
#    7885532 = two entries per bucket, depth+age replacement
#    9598105 = ... plus (a): futility / history / quiet-SEE pruning spare checking moves
#   10367943 = ... plus (b): correction history keyed by pawn structure + non-pawn placement
EXPECTED_BENCH15=${EXPECTED_BENCH15:-10367943}
T0=$(date +%s%N)
"$ENG" bench 15 2>/dev/null | grep -E "TOTAL|sf19 rows|sf19 counters" | tee -a "$LOG"
T1=$(date +%s%N)
say "bench wall: $(( (T1 - T0) / 1000000 )) ms   (load-dependent)"
BNODES=$(grep -oE "TOTAL nodes [0-9]+" "$LOG" | tail -1 | grep -oE "[0-9]+")
if [ "$BNODES" = "$EXPECTED_BENCH15" ]; then
    say "bench 15 nodes $BNODES = expected"
else
    say "BENCH NODE MISMATCH: bench 15 nodes ${BNODES:-none}, expected $EXPECTED_BENCH15"
fi
# ---- verdict ------------------------------------------------------------------------------------
# Anything that is not a clean pass shows up as FAIL / MISMATCH / "N failure(s)" / "N mismatches".
if grep -qE "BUILD FAILED|FAIL|MISMATCH|TOO LARGE|BENCH NODE MISMATCH|failure\(s\) [1-9]|, [1-9][0-9]* (mismatch|missing)" "$LOG"; then
    say "=== SUITE FAILED"
    exit 1
fi
say "=== SUITE PASSED"
