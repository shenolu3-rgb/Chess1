"""Measure complete concurrent V2C.2 benchmark batches, including startup."""
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parent
NODES = 2347865


def batch(count):
    children = []
    start = time.monotonic()
    try:
        for _ in range(count):
            children.append(subprocess.Popen(
                [str(ROOT / 'engine.exe'), 'bench', '12'], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors='replace'))
        rates = []
        for p in children:
            output, _ = p.communicate(timeout=max(1, 180 - (time.monotonic()-start)))
            match = re.search(r'TOTAL nodes (\d+)\s+time .*? nps (\d+)', output)
            if (p.returncode or not match or int(match[1]) != NODES
                    or 'Bench: depth 12, NNUE evaluation' not in output):
                raise RuntimeError('Benchmark failed or signature mismatch:\n'+output[-1200:])
            rates.append(int(match[2]))
        return time.monotonic()-start, rates
    finally:
        for p in children:
            if p.poll() is None:
                p.kill()
            p.wait()


def main():
    for name in ('engine.exe', 'nn-6abd563d6cfa.nnue'):
        if not (ROOT / name).is_file():
            raise SystemExit('Extract both launcher files beside '+name)
    with (ROOT / 'parallel_results.txt').open('w', encoding='utf8') as log:
        def report(line):
            print(line, flush=True)
            print(line, file=log, flush=True)
        report('Chess1 AVX2 | Ctrl+C to stop | wall NPS includes startup')
        report('Workers  Seconds   Wall NPS  Speedup  Efficiency  Individual search NPS')
        base = 0
        for count in (1, 2, 4, 6, 8, 1):
            seconds, rates = batch(count)
            nps = NODES * count / seconds
            base = base or nps
            report(f'{count:7} {seconds:8.2f} {nps:10.0f} {nps/base:7.2f}x {nps/base/count:10.1%}  {rates}')
        report('All 22 signatures matched. Last row repeats single-worker test.')


if __name__ == '__main__':
    main()
