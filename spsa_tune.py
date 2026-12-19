"""Chess1 paired SPSA. Immutable schedule + atomic pair journal = replayable optimizer."""
import argparse
import csv
import fcntl
import hashlib
import json
import logging
import math
import random
import tempfile
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import chess.engine
import match_nnue as match

NAMES = ('LmrPvProtection', 'LmrCutNode', 'LmrNotImproving', 'LmrKillerProtection')
RADII = (192, 192, 128, 192)


def plan(cfg, k, center):
    # Counter-based seed: no shared RNG state with openings or previous iterations.
    rng = random.Random(f"direction:{cfg['seed']}:{k}")
    delta = [rng.choice((-1, 1)) * max(48, round(c * cfg['scale'] / k**0.101)) for c in RADII]
    plus = [round(x) + d for x, d in zip(center, delta)]
    minus = [round(x) - d for x, d in zip(center, delta)]
    return plus, minus, delta


def update(cfg, k, center, delta, signal):
    # Normalize gain so a sweep at k=1 moves a coordinate about 'step' units.
    # signal is plus score minus minus score per game (pair points minus one).
    A = cfg['iterations'] / 10
    gain = cfg['step'] * ((A + 1) / (A + k))**0.602
    return [min(1792., max(256., x + gain * c * cfg['scale'] * signal / d))
            for x, c, d in zip(center, RADII, delta)]


def save(path, data):
    match.atomic_write(path, json.dumps(data, allow_nan=False))


def load(path):
    return json.loads(path.read_text())


def fingerprint(cfg):
    exe = Path(cfg['engine'])
    files = [exe, Path(match.__file__), Path(__file__), *sorted(exe.parent.glob('nn-6abd563d6cfa.*'))]
    if len(files) == 3:
        raise ValueError('Expected Chess1 network beside executable')
    if match.find_book():
        files.append(Path(match.find_book()).resolve())
    hashes = {}
    for path in files:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1048576), b''):
                h.update(block)
        hashes[str(path)] = h.hexdigest()
    return dict(files=hashes, policy=match.match_policy(['plus', 'minus']), chess=chess.__version__)


def engines(stack, cfg):
    match.ENGINES.update(plus=cfg['engine'], minus=cfg['engine'])
    pair = match.start_engines('plus', 'minus', stack, cfg['threads'], cfg['hash'])
    for engine in pair:
        for name in NAMES:
            opt = engine.options[name]
            if (opt.type, opt.default, opt.min, opt.max) != ('spin', 1024, 0, 2048):
                raise ValueError(f'Unexpected tuning option: {opt}')
    return pair


def play(pair, cfg, k, plus, minus):
    for engine, values in zip(pair, (plus, minus)):
        engine.configure(dict(zip(NAMES, values)))
        engine.ping()
    moves = [chess.Move.from_uci(m) for m in cfg['lines'][k-1]]
    results = []
    for side in (0, 1):
        _, result, reason = match.play_game(pair[side], pair[1-side], moves, object(),
                                          chess.engine.Limit(nodes=cfg['nodes']))
        if reason.startswith('illegal'):
            raise RuntimeError(reason)
        white = {'1-0': 1, '0-1': 0, '1/2-1/2': .5}[result]
        results.append([white if side == 0 else 1-white, reason])
    return results


def run(folder, cfg, stop, simulate=None):
    n = cfg['iterations']
    center = [1024.] * len(NAMES)
    counts = [0, 0, 0]
    tail = []
    elapsed = 0
    pair = None
    with ExitStack() as stack:
        lock = stack.enter_context((folder/'lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = stack.enter_context((folder/'trajectory.csv').open('w', newline=''))
        writer = csv.writer(out)
        writer.writerow(['iteration', 'signal', 'seconds', *NAMES])
        for k in range(1, n+1):
            path = folder/f'pair_{k:06}.json'
            plus, minus, delta = plan(cfg, k, center)
            fresh = not path.exists()
            if fresh:
                if not simulate and pair is None:
                    pair = engines(stack, cfg)
                start = time.monotonic()
                games = simulate(plus, minus) if simulate else play(pair, cfg, k, plus, minus)
                record = dict(plus=plus, minus=minus, games=games, seconds=time.monotonic()-start)
                save(path, record)  # sole commit point: interrupted pairs replay both colors
            else:
                record = load(path)
                if (record['plus'], record['minus']) != (plus, minus):
                    raise ValueError(f'Journal mismatch at pair {k}')
            signal = sum(score for score, _ in record['games']) - 1
            center = update(cfg, k, center, delta, signal)
            counts[1 + (signal > 0) - (signal < 0)] += 1
            elapsed += record['seconds']
            writer.writerow([k, signal, elapsed, *center])
            if k > n//2:
                tail.append(center)
            if fresh and not simulate:
                out.flush()
                print(f'{k}/{n} signal {signal:+.1f} center {list(map(round, center))} '
                      f'informative {k-counts[1]}/{k} ETA {elapsed/k*(n-k)/60:.1f} min', flush=True)
            if k == stop and k < n:
                break
        avg = [sum(col)/len(tail) for col in zip(*tail)]
        summary = dict(pairs=k, minus_equal_plus=counts, seconds=elapsed,
                       center=dict(zip(NAMES, center)), second_half=dict(zip(NAMES, map(round, avg))))
        save(folder/'summary.json', summary)
        if not simulate:
            print(json.dumps(summary, indent=2))
        return center


def self_test():
    target = [768, 1280, 896, 1152]
    cfg = dict(seed=42, iterations=200, scale=1., step=24.)

    def objective(p, m):
        diff = math.dist(m, target)**2 - math.dist(p, target)**2
        value = .5 + max(-.5, min(.5, diff/600000))
        return [[value, 'synthetic']] * 2

    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        expected = run(Path(a), cfg, None, objective)
        run(Path(b), cfg, 73, objective)
        assert run(Path(b), cfg, None, objective) == expected
        assert math.dist(expected, target) < 100, expected
        assert update(cfg, 1, [256.,1792.,1024.,1024.], [-192,192,128,-192], 1) == [256,1792,1048,1000]
    print('PASS: synthetic convergence, bounds, direction and exact resume', expected)


def main():
    # python-chess may log successful setoption acknowledgments as unexpected.
    logging.getLogger("chess.engine").addFilter(lambda r: not (
        "Unexpected engine output" in r.getMessage() and "info string Lmr" in r.getMessage()
        and " set to " in r.getMessage()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', nargs='?')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--stop-after', type=int, help='pause at this absolute pair number')
    parser.add_argument('--group', choices=['lmr'])
    for key, default in dict(iterations=100, seed=2002, nodes=5000, threads=1, hash=64,
                             step=12., scale=1.).items():
        parser.add_argument('--'+key, type=type(default), default=default)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.resume:
        folder = args.resume.resolve()
        cfg = load(folder/'config.json')
        if fingerprint(cfg) != cfg['identity']:
            parser.error('Engine, network, book, scripts or match environment changed')
    else:
        if not args.engine or min(args.iterations, args.nodes, args.hash, args.threads) < 1:
            parser.error('Provide engine and positive limits')
        if not (0.25 <= args.scale <= 1.33 and 0 < args.step <= 64):
            parser.error('Require scale 0.25..1.33 and step (0,64]')
        cfg = {key: getattr(args, key) for key in ('iterations','seed','nodes','threads','hash','step','scale')}
        cfg['engine'] = str(Path(args.engine).resolve())
        cfg['identity'] = fingerprint(cfg)
        random.seed(args.seed)
        lines = match.get_openings(args.iterations, match.BOOK_PLIES)
        if not lines:
            parser.error('No openings available')
        schedule = lines[:]
        while len(schedule) < args.iterations:
            random.shuffle(lines)
            schedule.extend(lines)
        cfg['lines'] = [[m.uci() for m in line] for line in schedule[:args.iterations]]
        folder = Path(tempfile.mkdtemp(prefix='spsa_lmr_', dir='.')).resolve()
        save(folder/'config.json', cfg)
    print('Resume: python spsa_tune.py --resume', folder, flush=True)
    try:
        run(folder, cfg, args.stop_after)
    except KeyboardInterrupt:
        print('Stopped. Resume to replay any unfinished pair.')
    except BaseException:
        with (folder/'errors.log').open('a') as log:
            traceback.print_exc(file=log)
        raise


if __name__ == '__main__':
    main()
