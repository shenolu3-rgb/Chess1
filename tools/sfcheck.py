#!/usr/bin/env python3
"""Compare our Stockfish-NNUE reading (tools/sfnnue_ref.cpp) with a real Stockfish build.

    python3 tools/sfcheck.py --net /tmp/sf_oracle/src/nn-xxx.nnue --oracle /tmp/sf_oracle/src/stockfish
    python3 tools/sfcheck.py --net N --oracle B --fens tools/fens-suite.txt --limit 200

Both sides are reduced to the number Stockfish's `eval` command prints --
"NNUE evaluation   -1.98 (white side)" -- i.e. the unadjusted value divided by
UCI::NormalizeToPawnValue (361 in SF 15.1), normalised to White's point of view. The oracle prints
two decimals, so a difference of +-2 internal units is rounding, not a bug.
"""
import argparse
import os
import subprocess
import sys


DEFAULT_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 b Qkq - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w - - 0 1",
    "4k3/8/8/8/8/8/8/R3K3 b - - 0 1",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R w KQ - 0 9",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R b KQ - 9 9",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 1 1",
    "2r3k1/pp3pp1/4p3/3q4/8/2P2Q2/PP3PPP/4R1K1 w - - 0 1",
    "2r3k1/pp3pp1/4p3/3q4/8/2P2Q2/PP3PPP/4R1K1 b - - 1 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 1 1",
]


def oracle_value(binary, fen, net, normalizer=361):
    """Stockfish's own 'NNUE evaluation' number for a position, in internal units."""
    script = f"position fen {fen}\neval\nquit\n"
    out = subprocess.run([binary], input=script, capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"oracle failed on {fen!r}: {out.stderr[-400:]}")
    labelled = [l for l in out.stdout.splitlines() if "white side" in l and "NNUE evaluation" in l]
    if not labelled:
        raise RuntimeError(f"no NNUE evaluation line for {fen!r} (illegal position?)")
    text = labelled[-1].split()[-3]
    value = float(text)
    if os.path.basename(net) not in out.stdout:
        raise RuntimeError(f"oracle did not report using {net}: check the embedded EvalFileDefaultName")
    return round(value * normalizer)


def reference_values(binary, net, fens):
    out = subprocess.run([binary, net] + fens, capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise SystemExit(f"reference failed: {out.stdout[-300:]}{out.stderr[-300:]}")
    values = []
    for line in out.stdout.splitlines():
        if line.startswith("RESULT"):
            fields = line.split()
            plain, printed = int(fields[1]), float(fields[3])
            values.append((plain, printed))
    if len(values) != len(fens):
        raise SystemExit(f"reference returned {len(values)} values for {len(fens)} positions")
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True, help="the .nnue file the oracle was built with")
    ap.add_argument("--oracle", required=True, help="path to a Stockfish binary built with that net")
    ap.add_argument("--ref", default="/tmp/sfnnue_ref", help="the compiled tools/sfnnue_ref.cpp")
    ap.add_argument("--fens", help="file with one FEN per line (default: a fixed 12-position suite)")
    ap.add_argument("--limit", type=int, default=0, help="compare at most this many positions")
    ap.add_argument("--tolerance", type=int, default=2, help="max |delta| in internal units (2 = rounding)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    fens = DEFAULT_FENS
    if args.fens:
        with open(args.fens) as fh:
            fens = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    if args.limit:
        fens = fens[: args.limit]

    mine = reference_values(args.ref, args.net, fens)
    worst = 0
    bad = []
    for fen, (plain, printed) in zip(fens, mine):
        # the reference's printed column is already White's point of view, like Stockfish's line
        mine_white = round(printed * 361)
        theirs = oracle_value(args.oracle, fen, args.net)
        delta = mine_white - theirs
        worst = max(worst, abs(delta))
        if abs(delta) > args.tolerance:
            bad.append((fen, theirs, mine_white, delta))
        if args.verbose or abs(delta) > args.tolerance:
            print(f"{fen[:52]:52s} sf={theirs:7d} ours={mine_white:7d} delta={delta:+5d}")

    print(f"\n{len(fens)} positions, worst |delta| = {worst} internal units "
          f"({worst * 100 / 361:.1f} cp), tolerance {args.tolerance}")
    if bad:
        print(f"MISMATCH on {len(bad)} position(s)")
        return 1
    print("OK: every position agrees with the oracle (differences are the oracle's 2-dp rounding)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
