#!/usr/bin/env python3
"""Time-to-depth benchmark.

Measures how long the engine needs to finish a fixed depth on a set of positions, and reports
nodes/nps. This is the fastest way to tell whether a change made the search cheaper (same depth in
less time) or the evaluation cheaper -- it is NOT a strength measurement (use tools/match.py for
that), but it catches accidental slowdowns in seconds instead of hours.

Usage:
    python3 tools/timedepth.py ./engine                          # default depth 14, 6 positions
    python3 tools/timedepth.py ./engine --depth 16 --net path/to/net.bin
    python3 tools/timedepth.py ./engine --json baseline.json      # save for later comparison
    python3 tools/timedepth.py ./engine --compare baseline.json

Exit code is 1 if a position failed to parse or the engine crashed.
"""
import argparse, json, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uciclient import UCI  # noqa: E402  (shared driver; see uciclient.py)

POSITIONS = [
    ("startpos",         "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("kiwipete",         "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("middlegame",       "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R w KQ - 0 9"),
    ("closed",           "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"),
    ("tactical",         "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"),
    ("endgame",          "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    ("rook endgame",     "8/8/3k4/8/3K4/8/4r3/4R3 w - - 0 1"),
]


def measure(uci, fen, depth, timeout):
    uci.send(f"position fen {fen}")
    uci.send(f"go depth {depth}")
    _, lines = uci.read_until("bestmove", timeout)
    last, best = None, None
    for line in lines:
        if line.startswith("info depth") and " score " in line:
            last = line
        if line.startswith("bestmove"):
            best = line.split()[1]
    if last is None:
        raise RuntimeError("no info line")
    def grab(key, cast=int):
        m = re.search(rf"\b{key} (\S+)", last)
        return cast(m.group(1)) if m else None
    return {
        "depth": grab("depth"),
        "seldepth": grab("seldepth"),
        "nodes": grab("nodes"),
        "nps": grab("nps"),
        "time": grab("time"),
        "score": (re.search(r"\bscore (\S+ \S+)", last) or [None, ""])[1] if "score" in last else "",
        "bestmove": best,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--net")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--json", help="write results here")
    ap.add_argument("--compare", help="compare against a saved json")
    args = ap.parse_args()

    if not os.path.exists(args.engine):
        sys.exit(f"engine not found: {args.engine}")

    baseline = json.load(open(args.compare)) if args.compare else None
    uci = UCI(args.engine, {"EvalFile": args.net} if args.net else None)
    results, failed = {}, 0
    print(f"engine : {args.engine}")
    print(f"depth  : {args.depth}")
    print(f"{'position':<16}{'depth':>6}{'seldepth':>9}{'nodes':>12}{'time ms':>10}{'knps':>8}   {'bestmove':<10}", end="")
    print(("   vs baseline" if baseline else ""))

    for name, fen in POSITIONS:
        try:
            r = measure(uci, fen, args.depth, args.timeout)
        except Exception as exc:                      # noqa: BLE001 - report anything
            print(f"{name:<16}  FAILED: {exc}")
            failed += 1
            continue
        results[name] = r
        timems = r["time"] or 0
        knps = (r["nodes"] / timems) if timems else 0
        delta = ""
        if baseline and name in baseline:
            b = baseline[name]
            dnodes = r["nodes"] - b["nodes"]
            dtime = timems - (b["time"] or 0)
            pct = (100.0 * dnodes / b["nodes"]) if b["nodes"] else 0.0
            delta = f"   nodes {dnodes:+d} ({pct:+.1f}%), time {dtime:+d} ms"
        print(f"{name:<16}{r['depth'] or 0:>6}{r['seldepth'] or 0:>9}{r['nodes'] or 0:>12}"
              f"{timems:>10}{knps:>8.0f}   {r['bestmove'] or '-':<10}{delta}")

    uci.quit()
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1)
        print(f"\nsaved: {args.json}")

    total_nodes = sum(r["nodes"] or 0 for r in results.values())
    total_time = sum(r["time"] or 0 for r in results.values())
    if total_time:
        print(f"\ntotal: {total_nodes} nodes in {total_time} ms ({total_nodes / total_time:.0f} knps)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
