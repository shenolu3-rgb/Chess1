"""Compare two builds on a standard EPD with bm fields. Requires python-chess."""
import argparse
import re
import statistics
import subprocess
import time
from pathlib import Path

import chess


def run(proc, board, budget):
    print('ucinewgame\nposition fen ' + board.fen() + '\nisready', file=proc.stdin, flush=True)
    for line in proc.stdout:
        if line.startswith('readyok'):
            break
        if 'invalid' in line:
            raise ValueError(line)
    start = time.monotonic()
    # A nonbinding nodes limit asks both builds for final accounting, including
    # the interrupted iteration that is absent from the last info depth line.
    extra = ' nodes 1000000000' if budget.startswith('movetime') else ''
    print('go ' + budget + extra, file=proc.stdin, flush=True)
    depth = nodes = 0
    for line in proc.stdout:
        if line.startswith('info depth '):
            depth = int(line.split()[2])
        count = re.search(r'\bnodes (\d+)', line)
        if count:
            nodes = int(count[1])
        if line.startswith('bestmove'):
            elapsed = 1000 * (time.monotonic() - start)
            return board.parse_uci(line.split()[1]), depth, nodes, elapsed
    raise RuntimeError('Engine exited before bestmove')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('epd', type=Path)
    parser.add_argument('--repeats', type=int, default=3, help='number of timed runs per position')
    parser.add_argument('--nodes', type=int, nargs='+', default=[10000, 100000],
                        help='node budgets per position')
    parser.add_argument('--movetime', type=int, default=100, help='ms per timed search')
    args = parser.parse_args()
    if min(args.nodes) < 1 or args.movetime < 1 or args.repeats < 0:
        parser.error('budgets must be positive; use --repeats 0 to skip timed runs')
    positions = [chess.Board.from_epd(line) for line in args.epd.read_text().splitlines()
                 if line.strip() and not line.startswith('#')]
    if not positions or any('bm' not in ops for _, ops in positions):
        parser.error('expected EPD positions with bm answers')
    engines = []
    try:
        for path in (args.baseline, args.candidate):
            proc = subprocess.Popen([str(path.resolve()), 'uci'], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True)
            engines.append(proc)
            print('uci\nsetoption name SyzygyPath value <empty>\nisready', file=proc.stdin, flush=True)
            active = False
            for line in proc.stdout:
                if 'NNUE active:' in line:
                    active = True
                if line.startswith('readyok'):
                    break
            if not active:
                raise RuntimeError(f'No active NNUE: {path}')
        budgets = [(f'nodes {nodes}', 1) for nodes in args.nodes]
        if args.repeats:
            budgets.append((f'movetime {args.movetime}', args.repeats))
        for budget, repeats in budgets:
            results = [[], []]
            for trial in range(repeats):
                for i, (board, ops) in enumerate(positions):
                    # Alternate first mover; engines never search simultaneously.
                    for j in ((trial+i) % 2, (trial+i+1) % 2):
                        move, depth, nodes, elapsed = run(engines[j], board, budget)
                        results[j].append((move in ops['bm'], depth, nodes, elapsed))
                        print(budget, trial, j, ops.get('id', i), board.san(move),
                              *results[j][-1][:3], f'{elapsed:.2f}', flush=True)
            for j, rows in enumerate(results):
                solved, depths, counts, times = zip(*rows)
                print('SUMMARY', budget, ('baseline', 'candidate')[j],
                      f'{sum(solved)}/{len(rows)}', 'median depth', statistics.median(depths),
                      'total nodes', sum(counts), 'median ms', round(statistics.median(times), 2),
                      'wall nps', round(1000*sum(counts)/sum(times)), flush=True)
    finally:
        for proc in engines:
            proc.communicate('quit\n', timeout=10)


if __name__ == '__main__':
    main()
