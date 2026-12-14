#!/usr/bin/env python3
"""Compare `engine sf19eval` output against the frozen Stockfish oracle (tests/sf_expected.txt).

Each oracle line is "FEN<TAB>internal-units", produced by Stockfish's own `eval` on the same network
version (the engine prints the same number, both in the network's internal units, side to move).
Stockfish prints nothing when the side to move is in check, so those positions are not in the oracle.
"""
import sys

EXP = 'tests/sf_expected.txt'

def main(engine_out):
    expected = {}
    for line in open(EXP):
        line = line.rstrip('\n')
        if not line:
            continue
        fen, val = line.split('\t')
        expected[fen] = int(val)
    got = {}
    for line in open(engine_out):
        line = line.rstrip('\n')
        if line.startswith('RESULT '):
            parts = line.split(None, 4)          # RESULT <internal> cp <cp> <fen>
            got[parts[4]] = int(parts[1])
    ok = bad = missing = 0
    bad_list = []
    for fen, val in expected.items():
        if fen not in got:
            missing += 1
        elif got[fen] == val:
            ok += 1
        else:
            bad += 1
            bad_list.append((fen, got[fen], val))
    print(f"eval vs SF: {ok}/{len(expected)} identical, {bad} mismatches, {missing} missing")
    for fen, g, v in bad_list[:5]:
        print(f"  MISMATCH engine {g} sf {v}  {fen}")
    return 0 if bad == 0 and missing == 0 else 1

if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
