#!/usr/bin/env python3
"""Differential test: tools/sf19_ref against a Stockfish build, on real game positions.

The reference evaluator is only trustworthy if it agrees with Stockfish itself, so this drives a
Stockfish oracle through a handful of opening lines, records `eval`'s internal-unit number for every
position it reaches, and then asks sf19_ref for the same number. Any disagreement is printed with
the FEN so it can be reproduced.

  python3 tools/sf19_ladder.py --oracle /tmp/sfdev/src/stockfish --net /tmp/nn-6abd563d6cfa.nnue \
                               --ref /tmp/sf19_ref --plies 14 --nodes 60

Stockfish looks for its .nnue next to its working directory, so the oracle is started with its own
directory as cwd.
"""
import argparse, os, queue, re, subprocess, sys, tempfile, threading


class Oracle:
    def __init__(self, path):
        self.cwd = os.path.dirname(os.path.abspath(path))
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=self.cwd)
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.send("uci")
        self.until("uciok")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 16")
        self.send("isready")
        self.until("readyok")

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\r\n"))
        self.q.put(None)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def until(self, prefix, timeout=120.0):
        out = []
        while True:
            line = self.q.get(timeout=timeout)
            if line is None:
                raise SystemExit(f"oracle exited while waiting for {prefix!r}")
            out.append(line)
            if line.startswith(prefix):
                return out

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except Exception:                                    # noqa: BLE001
            self.p.kill()


def collect(oracle_path, openings, plies, nodes):
    """(fen, value) for every position reached from the opening lines."""
    eng = Oracle(oracle_path)
    rows = []
    try:
        for fen in openings:
            moves = []
            eng.send("position fen " + fen)
            for _ in range(plies):
                eng.send(f"go nodes {nodes}")
                lines = eng.until("bestmove")
                best = [l for l in lines if l.startswith("bestmove")][0].split()[1]
                if best in ("(none)", "0000"):
                    break
                moves.append(best)
                eng.send("position fen " + fen + " moves " + " ".join(moves))
                eng.send("eval")
                lines = eng.until("Final evaluation")
                val = [l for l in lines if "internal units" in l]
                if not val:
                    continue
                value = int(re.search(r"([+-]\d+)", val[0]).group(1))
                eng.send("d")
                lines = eng.until("Checkers:")
                board = [l for l in lines if l.startswith("Fen: ")][0][5:].strip()
                rows.append((board, value))
    finally:
        eng.close()
    return rows


def reference_values(ref_path, net, fens):
    with tempfile.NamedTemporaryFile("w", suffix=".fen", delete=False) as fh:
        fh.write("\n".join(fens) + "\n")
        list_path = fh.name
    try:
        with open(list_path) as fh:
            out = subprocess.run([ref_path, net], stdin=fh, capture_output=True, text=True)
    finally:
        os.unlink(list_path)
    return [int(l.split()[1]) for l in out.stdout.splitlines() if l.startswith("RESULT")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True, help="Stockfish binary that shares the net")
    ap.add_argument("--net", required=True, help="the .nnue the oracle loads")
    ap.add_argument("--ref", default="/tmp/sf19_ref", help="compiled tools/sf19_ref.cpp")
    ap.add_argument("--openings", default=os.path.join(os.path.dirname(__file__), "openings.txt"))
    ap.add_argument("--plies", type=int, default=14)
    ap.add_argument("--nodes", type=int, default=60)
    a = ap.parse_args()

    openings = [l.strip() for l in open(a.openings) if l.strip() and not l.startswith("#")]
    rows = collect(a.oracle, openings, a.plies, a.nodes)
    if not rows:
        raise SystemExit("no positions collected")
    mine = reference_values(a.ref, a.net, [f for f, _ in rows])
    if len(mine) != len(rows):
        raise SystemExit(f"reference printed {len(mine)} values for {len(rows)} positions")

    bad = [i for i in range(len(rows)) if rows[i][1] != mine[i]]
    print(f"{len(rows) - len(bad)}/{len(rows)} exact")
    for i in bad[:10]:
        print(f"  oracle {rows[i][1]:+6d}  mine {mine[i]:+6d}  {rows[i][0]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
