"""Short, colour-reversed UCI regression match. Requires python-chess.

Supply an EPD with one opening per line. Use the same joined NNUE next to
both binaries for comparisons with revisions that can't read split nets.
"""
import argparse
import math
import random
import statistics
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess


def engine(path):
    p = subprocess.Popen([str(path.resolve()), 'uci'], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    print('uci\nsetoption name Hash value 16\nisready', file=p.stdin, flush=True)
    active = False
    for line in p.stdout:
        if 'NNUE active:' in line:
            active = True
        if line.startswith('readyok') and active:
            return p
        if line.startswith('readyok'):
            break
    p.kill()
    p.wait()
    raise RuntimeError(f'{path} did not start with NNUE')


def play(players, fen, candidate_white, nodes, movetime):
    board = chess.Board(fen)
    assert board.is_valid(), fen
    moves, scores = [], []
    clocks = {chess.WHITE: 1000., chess.BLACK: 1000.}
    for p in players:
        print('ucinewgame\nisready', file=p.stdin, flush=True)
        for line in p.stdout:
            if line.startswith('readyok'):
                break
    for ply in range(280):
        result = board.outcome()
        if result or board.is_fifty_moves() or board.is_repetition(3):
            if not result or result.winner is None:
                return 0.5, 'draw'
            return float(result.winner == candidate_white), 'mate'
        candidate = board.turn == candidate_white
        p = players[int(candidate)]
        limits = (f'movetime {movetime}' if movetime else f'nodes {nodes}' if nodes else
                  f'wtime {int(clocks[True])} btime {int(clocks[False])} winc 5 binc 5')
        score = 0
        start = time.monotonic()
        print(f"position fen {fen} moves {' '.join(moves)}\ngo {limits}", file=p.stdin, flush=True)
        for line in p.stdout:
            if line.startswith('info depth'):
                unit, value = line.split(' score ')[1].split()[:2]
                score = int(value) * (10000 if unit == 'mate' else 1)
            if line.startswith('bestmove'):
                break
        else:
            raise RuntimeError('engine exited')
        if not nodes and not movetime:
            clocks[board.turn] -= 1000 * (time.monotonic() - start)
            if clocks[board.turn] <= 0:
                return float(not candidate), 'time'
            clocks[board.turn] += 5
        scores.append(score if board.turn else -score)
        moves.append(line.split()[1])
        board.push_uci(moves[-1])  # reject illegal moves
        if ply >= 40 and (min(scores[-8:]) > 650 or max(scores[-8:]) < -650):
            return float((scores[-1] > 0) == candidate_white), 'adjudicated'
    return 0.5, 'ply cap'


def run(indices):
    players = []
    pairs = []
    try:
        for path in (args.baseline, args.candidate):
            players.append(engine(path))
        for i in indices:
            pair = [play(players, openings[i], colour, args.nodes, args.movetime) for colour in (True, False)]
            print(i, pair, flush=True)
            pairs.append(pair)
    finally:
        for p in players:
            p.communicate('quit\n')
    return pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'candidate', 'epd'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--pairs', type=int, default=50)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--jobs', type=int, default=1)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument('--movetime', type=int, help='fixed milliseconds per move, no game clock')
    limits.add_argument('--nodes', type=int, help='nodes per move instead of 1s + 5ms')
    args = parser.parse_args()
    if args.movetime is not None and args.movetime < 1:
        parser.error('--movetime must be positive')
    if args.nodes is not None and args.nodes < 1:
        parser.error('--nodes must be positive')
    with args.epd.open() as epd:
        pool = list(dict.fromkeys(' '.join(l.split()[:4]) for l in epd if l.strip()))
    openings = random.Random(9923).sample(pool, min(len(pool), max(500, args.offset + args.pairs)))
    with ThreadPoolExecutor(args.jobs) as executor:
        batches = executor.map(run, [range(args.offset+i, args.offset+args.pairs, args.jobs)
                                    for i in range(args.jobs)])
        pairs = [pair for batch in batches for pair in batch]
    print('Candidate scores:', Counter(score for pair in pairs for score, _ in pair))
    print('Endings:', Counter(reason for pair in pairs for _, reason in pair))
    # The two games from an opening are correlated. Estimate uncertainty by pair.
    points = [statistics.mean(score for score, _ in pair) for pair in pairs]
    if len(points) > 1 and min(points) == max(points):
        print(f'Candidate score {points[0]:.2%}; no variation across opening pairs, '
              'cannot estimate a useful confidence interval')
    elif len(points) > 1:
        margin = 1.96 * statistics.stdev(points) / math.sqrt(len(points))
        print(f'Candidate score {statistics.mean(points):.2%} +/- {margin:.2%} (approx. 95%)')
        # Logistic Elo is relative only to this opponent and time control.
        def elo(score):
            if score <= 0:
                return -math.inf
            if score >= 1:
                return math.inf
            return 400 * math.log10(score / (1 - score))

        mean = statistics.mean(points)
        print(f'Relative Elo {elo(mean):+.1f} (approx. paired 95% CI '
              f'[{elo(mean-margin):+.1f}, {elo(mean+margin):+.1f}])')
