#!/bin/sh
# Build-flag A/B runner. It never writes engine_nnueSF; outputs go to OUTDIR.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"
MAKEFILE=${MAKEFILE:-$(if [ -f fathom/Makefile ]; then printf fathom/Makefile; else printf Makefile; fi)}
FATHOM=${FATHOM:-fathom}
CC=${CC:-clang}
CXX=${CXX:-clang++}
NET=${NET:-nn-6abd563d6cfa.nnue}
OUTDIR=${OUTDIR:-${TMPDIR:-/tmp}/chess1-bench-variants}
mkdir -p "$OUTDIR"

build() {
    name=$1; opt=$2; arch=$3; extra=$4
    rm -f "engine-$name" "$OUTDIR/$name"
    if ! make -f "$MAKEFILE" -B "engine-$name" EXE="-$name" CC="$CC" CXX="$CXX" \
        FATHOM="$FATHOM" ARCH="$arch" CFLAGS="$opt $extra" CXXFLAGS="$opt $extra" \
        DEBUG=0 ASSERTS=0 PROFILE=0 >"$OUTDIR/$name.build.log" 2>&1; then
        cat "$OUTDIR/$name.build.log" >&2; exit 1
    fi
    mv "engine-$name" "$OUTDIR/$name"
    if ! "$OUTDIR/$name" sf19kernels >"$OUTDIR/$name.kernels.log" 2>&1; then
        cat "$OUTDIR/$name.kernels.log" >&2; exit 1
    fi
    grep -q 'RESULT: MATCH' "$OUTDIR/$name.kernels.log" || { cat "$OUTDIR/$name.kernels.log" >&2; exit 1; }
}

build o3 -O3 '' ''
build o2 -O2 '' ''
build lto -O3 '' -flto
build fno-plt -O3 '' -fno-plt
variants='o3 o2 lto fno-plt'
if grep -q 'dotprod hardware: yes' "$OUTDIR/o3.kernels.log"; then
    build dotprod -O3 '-march=armv8.2-a+dotprod' ''
    variants="$variants dotprod"
else
    printf '%-16s SKIP (kernels did not report DotProd)\n' dotprod
fi
for name in prefetch4 prefetch8 prefetch16; do
    cp "$OUTDIR/o3" "$OUTDIR/$name"
    variants="$variants $name"
done

rm -f "$OUTDIR/baseline.counters"
for name in $variants; do rm -f "$OUTDIR/$name.nps"; done
for round in 1 2 3; do
    for name in $variants; do
        log="$OUTDIR/$name.$round.log"
        case $name in
            prefetch4) lines=4;; prefetch8) lines=8;; prefetch16) lines=16;; *) lines=;;
        esac
        if [ -n "$lines" ]; then
            NN_PREFETCH_LINES=$lines "$OUTDIR/$name" bench 10 "$NET" >"$log" 2>&1
        else
            "$OUTDIR/$name" bench 10 "$NET" >"$log" 2>&1
        fi
        nodes=$(awk '/^TOTAL nodes/{print $3}' "$log")
        nps=$(awk '/^TOTAL nodes/{print $NF}' "$log")
        if [ "$nodes" != 492891 ] || [ -z "$nps" ]; then cat "$log" >&2; exit 1; fi
        grep '^sf19 ' "$log" >"$OUTDIR/$name.counters" || { cat "$log" >&2; exit 1; }
        if [ ! -f "$OUTDIR/baseline.counters" ]; then cp "$OUTDIR/$name.counters" "$OUTDIR/baseline.counters"; fi
        if ! cmp -s "$OUTDIR/baseline.counters" "$OUTDIR/$name.counters"; then
            diff -u "$OUTDIR/baseline.counters" "$OUTDIR/$name.counters" >&2; exit 1
        fi
        printf '%s\n' "$nps" >>"$OUTDIR/$name.nps"
    done
done
printf '\nflags: o3=-O3; o2=-O2; lto=-O3 -flto; fno-plt=-O3 -fno-plt; dotprod=-O3 -march=armv8.2-a+dotprod\n'
printf 'variant          median NPS   runs\n'
for name in $variants; do
    runs=$(tr '\n' ' ' <"$OUTDIR/$name.nps")
    median=$(sort -n "$OUTDIR/$name.nps" | sed -n '2p')
    printf '%-16s %-12s %s\n' "$name" "$median" "$runs"
done
printf 'All variants: 492891 nodes; SF19 counters identical. Binaries/logs: %s\n' "$OUTDIR"
