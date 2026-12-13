"""Run with ./engine and one or more real Syzygy directories (3-4 required)."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def send(text, until='readyok'):
    print(text, file=proc.stdin, flush=True)
    lines = []
    for line in proc.stdout:
        lines.append(line.strip())
        if line.startswith(until):
            return '\n'.join(lines)
    raise RuntimeError(f'Engine exited: {text}: {lines}')


def option(name, value):
    return send(f'setoption name {name} value {value}\nisready')


def check(fen, *expected, limits='depth 2'):
    out = send(f'position fen {fen}\ngo {limits}', 'bestmove')
    assert 'invalid' not in out and all(x in out for x in expected), (fen, out)
    return out


def test():
    uci = send('uci', 'uciok')
    for name in ('Path', 'ProbeLimit', 'ProbeDepth', '50MoveRule'):
        assert 'option name Syzygy' + name in uci, uci
    option('Hash', 8)
    option('Threads', 4)
    path = os.pathsep.join(map(str, dirs))
    status = option('SyzygyPath', path)
    assert re.search('detected up to [4-7] pieces', status), status
    push = '8/8/3K3P/8/8/3k4/8/8 w - - 1 84'
    promote = '8/7P/3k1K2/8/8/8/8/8 w - - 1 98'
    check(push, 'root DTZ', 'nodes 0 tbhits 1', 'bestmove h6h7')
    check(promote, 'root DTZ', 'bestmove h7h8q')
    check(promote, 'score cp 0', 'bestmove h7h8n', limits='depth 1 searchmoves h7h8n')
    # Promoting to a queen stalemates; underpromoting to a rook wins.
    check('8/k1P5/2K5/8/8/8/8/8 w - - 0 1', 'score cp 20000', 'bestmove c7c8r')
    check('8/8/4k3/3pP3/8/8/8/5K2 w - d6 0 1', 'root DTZ', 'bestmove e5d6',
          limits='depth 1 searchmoves e5d6')
    check('7k/6P1/4K3/8/8/8/8/8 b - - 0 1', 'score cp 0', 'bestmove h8g7')
    check('8/8/8/8/8/3k4/8/1K5Q b - - 0 1', 'score cp -20000', 'bestmove d3e3',
          limits='depth 1 searchmoves d3c3 d3e3')
    check('7k/8/8/8/8/8/8/1Q2K3 w - - 0 1 moves e1e2 h8g8 e2e1 g8h8 e1e2 h8g8 e2e1',
          'root DTZ', 'score cp 0', 'bestmove g8h8')
    check('7k/8/6K1/8/8/8/8/1Q6 w - - 99 1', 'score mate 1', 'bestmove b1b8')
    check('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1', 'bestmove 0000')
    near_draw = '1k1K4/3Q4/8/8/8/8/8/8 w - - 99 111'
    check(near_draw, 'score cp 0')
    option('Syzygy50MoveRule', 'false')
    check(near_draw, 'score cp 20000')
    option('Syzygy50MoveRule', 'true')
    check(near_draw, 'score cp 0')
    if all(any((d / ('KQQQvK.' + ext)).exists() for d in dirs) for ext in ('rtbw', 'rtbz')):
        check('7k/8/6K1/8/8/8/8/1QQQ4 w - - 0 1', 'root DTZ', 'score mate 1')
        print('PASS: five-piece root')
    print('PASS: DTZ, draws, defence, repetition, promotion, en passant, rule 50')

    # After 63.Kc7, shortest DTZ offers the bishop. Prove a faster finish.
    bishop = '8/2K5/8/8/3kb3/8/8/6r1 b - - 2 63'
    out = check(bishop, 'score mate 6', limits='movetime 10000')
    assert out.split()[-1] in ('g1c1', 'd4d5', 'g1g6'), out
    check(push, 'bestmove h6h7', limits='depth 11')
    check(promote, 'bestmove h7h8q', limits='depth 11')
    check('8/k1P5/2K5/8/8/8/8/8 w - - 0 1', 'score mate 2', 'bestmove c7c8r', limits='mate 2')
    print('PASS: conversion search, bishop and promotions')
    if all(any((d / ('KQRBvK.' + ext)).exists() for d in dirs) for ext in ('rtbw', 'rtbz')):
        queen = '8/2K5/8/5b2/3k4/8/8/1q4r1 b - - 3 61'
        check(queen, 'score mate 2', 'bestmove b1b5', limits='movetime 10000')
        check(queen + ' moves b1b5 c7d8', 'score mate 1', 'bestmove b5d7')
        out = check(queen + ' moves b1b5 c7d6', 'score mate 1')
        assert out.split()[-1] in ('b5d7', 'b5c5'), out
        # No false mate when interrupted, restricted, or too near the draw deadline.
        check(queen, 'nodes 1 ', 'score cp 20000', 'bestmove b1b6', limits='nodes 1')
        check(queen, 'score cp 20000', 'bestmove b1b6', limits='mate 2 searchmoves b1b6')
        check(queen.replace(' 3 61', ' 98 61'), 'score cp 20000', 'bestmove b1b6', limits='mate 2')
        # A real sacrifice is still allowed: Qa8+ Kxa8 Ra1#.
        check('4Q3/k1K5/8/8/8/8/7B/7R w - - 0 1', 'score mate 2', 'bestmove e8a8',
              limits='mate 2 searchmoves e8a8')
        print('PASS: Qb5 mate in two, DTZ fallback and genuine sacrifice')

    # Root outside configured limit. Only a capture into a three-man position hits.
    option('SyzygyProbeLimit', 3)
    capture = '7k/8/8/8/2q5/8/8/2R1K3 w - - 0 1'
    limits = 'depth 3 searchmoves c1c4'
    out = check(capture, 'score cp 20000', limits=limits)
    assert 'root DTZ' not in out and re.search(r'tbhits [1-9]', out), out
    option('SyzygyProbeDepth', 8)
    out = check(capture, 'tbhits 0', limits=limits)
    assert not re.search(r'tbhits [1-9]|score cp 20000', out), out
    option('SyzygyProbeDepth', 0)
    check(capture, 'score cp 20000', limits='depth 1 searchmoves c1c4')
    option('SyzygyProbeLimit', 0)
    check(push, 'tbhits 0')
    option('SyzygyProbeLimit', 5)
    option('SyzygyProbeDepth', 1)
    check('4k3/8/8/8/8/8/8/4K2R w K - 0 1', 'tbhits 0', limits='depth 1')
    print('PASS: probe limit, probe depth, castling, multithread WDL and TT invalidation')

    with tempfile.TemporaryDirectory(prefix='Chess1 tables ') as tmp:
        assert 'no usable WDL' in option('SyzygyPath', tmp)
        check(promote, 'tbhits 0')
        for d in dirs:
            for file in d.glob('??vK.rtbw'):
                shutil.copy(file, tmp)
        option('SyzygyPath', tmp)
        check('7k/6P1/4K3/8/8/8/8/8 b - - 0 1', 'root WDL', 'score cp 0', 'bestmove h8g7')
        check('8/k1P5/2K5/8/8/8/8/8 w - - 0 1', 'root WDL', 'score cp 20000')
        check(near_draw, 'tbhits 0')
        option('SyzygyPath', '<empty>')
        check(push, 'tbhits 0')
    option('SyzygyPath', path)
    check(push, 'root DTZ', 'bestmove h6h7')
    print('PASS: empty, WDL-only, disabling and reloading paths')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: python tests/syzygy.py ./engine TABLE_DIRECTORY [MORE_DIRECTORIES...]')
    dirs = [Path(d).resolve() for d in sys.argv[2:]]
    proc = subprocess.Popen([str(Path(sys.argv[1]).resolve()), 'uci'], text=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        test()
    finally:
        proc.communicate('quit\n', timeout=5)
        assert proc.returncode == 0
