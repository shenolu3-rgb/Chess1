"""Run from the repo root: python3 tests/regression.py ./engine"""
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

NET = 'nn-6abd563d6cfa.nnue'  # full file or the two checked-in parts
proc = subprocess.Popen([str(Path(sys.argv[1]).resolve()), 'uci'], text=True,
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
lines = queue.Queue()


def read_output():
    for line in proc.stdout:
        lines.put(line.strip())
    lines.put(None)


threading.Thread(target=read_output, daemon=True).start()


def command(text, until='bestmove', timeout=10):
    print(text, file=proc.stdin, flush=True)
    output = []
    deadline = time.monotonic() + timeout
    while True:
        line = lines.get(timeout=max(0, deadline-time.monotonic()))
        assert line is not None, (text, output)
        output.append(line)
        if line.startswith(until):
            return '\n'.join(output)


def rss_kib():
    status = Path(f'/proc/{proc.pid}/status')
    if status.exists():
        return int(re.search(r'VmRSS:\s+(\d+)', status.read_text())[1])


def test():
    assert 'NNUE active:' in command('uci', 'uciok')
    command('isready', 'readyok')
    start = time.monotonic()
    command('position startpos\ngo movetime 10')
    print(f'First 10 ms search: {1000*(time.monotonic()-start):.1f} ms')
    before = rss_kib()
    for _ in range(3):
        assert 'NNUE loaded' in command(f'setoption name EvalFile value {NET}\nisready', 'readyok')
    if before:
        growth = rss_kib() - before
        print(f'RSS growth after 3 reloads: {growth} KiB')
        if not os.getenv('SANITIZER'):
            assert growth < 64 * 1024  # previously leaked ~396 MiB
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / 'truncated.nnue'
        with open('nn-6abd563d6cfa.part_aa', 'rb') as part:
            bad.write_bytes(part.read(8192))
        assert 'load failed' in command(f'setoption name EvalFile value {bad}\nisready', 'readyok')
        assert 'NNUE active:' in command('uci', 'uciok')

    # Depth one reaches the mating capture only through quiescence.
    out = command('position fen 5rkr/5p1n/p3B1p1/6Q1/8/8/8/K7 b - - 0 1\n'
                  'go depth 1 searchmoves a6a5')
    assert 'score mate -1' in out and 'info string trace' not in out, out
    trace = ('setoption name SearchDiagnostics value true\n'
             'setoption name TraceMove value c6e5\nucinewgame\n'
             'position fen 3rr1k1/pp3pp1/1qn2np1/8/3p4/PP1R1P2/2P1NQPP/R1B3K1 b - - 0 1\n'
             'go nodes 100000')
    out = command(trace)
    traces = [line for line in out.splitlines() if line.startswith('info string trace')]
    assert traces and all('move c6e5 ' in line and ' reduction ' in line for line in traces), out
    assert 'info string main nodes' in out and ' qnodes ' in out, out
    assert all(' reduction 0 ' in line for line in traces), out
    assert out.endswith('bestmove c6e5'), out
    command('setoption name SearchDiagnostics value false\nisready', 'readyok')

    repetition = ('position fen 4k1n1/8/8/8/8/8/8/3QK1N1 w - - 0 1 moves '
                  'g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1')
    # A pseudo-legal replay move that uncovers check must be undone. The
    # original knight should still be on e2 (and white should still move).
    out = command('position fen k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1 moves e2c3\n'
                  'go depth 1 searchmoves e1d1')
    assert 'invalid move e2c3' in out and out.endswith('bestmove e1d1'), out
    for threads in (1, 2, 4):
        command(f'setoption name Threads value {threads}\nucinewgame\nisready', 'readyok')
        out = command(repetition + '\ngo depth 5')
        assert out.endswith('bestmove f6g8') and 'score cp 0' in out.splitlines()[-2], out
        # Same board but no history: not a draw. Search a restricted root.
        out = command('position fen 4k3/8/5n2/8/8/8/8/3QK1N1 b - - 7 4\ngo depth 3 searchmoves f6g8')
        assert 'score cp -' in out.splitlines()[-2], out
        out = command('position fen k7/n7/3K4/8/8/8/8/R5Q1 w - - 0 1\ngo depth 1 searchmoves d6c7')
        assert 'score cp 0' in out, out
        out = command('position startpos\ngo depth 3')
        move = 'a2a3' if not out.endswith('bestmove a2a3') else 'h2h3'
        out = command(f'position startpos\ngo depth 2 searchmoves {move}')
        assert out.endswith('bestmove ' + move), out
        assert all(' pv ' + move in l for l in out.splitlines() if l.startswith('info depth')), out
        out = command('position startpos\ngo nodes 5000')
        counts = list(map(int, re.findall(r'\bnodes (\d+)', out)))
        assert counts[-1] == 5000 and counts == sorted(counts), out
        out = command('position startpos\ngo mate 1')
        assert 'info depth 1 ' in out and 'info depth 2 ' not in out, out
        start = time.monotonic()
        out = command('position fen 7k/8/6K1/8/8/8/8/1Q6 w - - 0 1\ngo movetime 2000')
        assert 'score mate 1' in out and time.monotonic() - start < 1.5, out
        # Completed ponder must wait for ponderhit, even after helpers stop.
        command('position startpos\ngo ponder depth 1', 'info depth 1')
        time.sleep(0.04)
        assert lines.empty()
        command('ponderhit')
        for _ in range(5):
            command('position startpos\ngo infinite\nstop')
        print(f'PASS: {threads} thread(s)')


try:
    test()
finally:
    if proc.poll() is None:
        print('quit', file=proc.stdin, flush=True)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
    assert proc.returncode == 0, proc.returncode
