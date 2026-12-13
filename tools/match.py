#!/usr/bin/env python3
"""Self-play match runner for A/B testing two engine builds.

Plays A against B over the UCI protocol, alternating colours, and reports the result with an Elo
estimate, its 95% confidence interval, and a sequential (SPRT) log-likelihood ratio. This is the
tool that turns "I think this is stronger" into a number.

Usage:
    # same binary vs itself: a sanity check, should end near 50% with a small Elo difference
    python3 tools/match.py --a ./engine --b ./engine --games 20 --movetime 100

    # A/B two builds, stop as soon as the SPRT reaches a verdict
    python3 tools/match.py --a ./engine_new --b ./engine_old --games 2000 --movetime 50 \\
        --openings tools/openings.txt --elo1 5 --sprt

    # fixed node budget instead of time (more repeatable on a busy machine)
    python3 tools/match.py --a ./engine_new --b ./engine_old --games 200 --nodes 30000

Notes
-----
* A game ends when an engine returns `bestmove 0000` (no legal move) or the ply cap is reached.
  `bestmove 0000` is scored as a loss for the side to move: in practice this is almost always
  checkmate, but a rare stalemate would be mis-scored. Both engines are treated identically, so
  this does not bias the comparison -- it only adds a little noise.
* If an engine plays an illegal move (or crashes / times out), that game is scored as a loss for
  it and the incident is reported. Any incident is a bug worth chasing before trusting the result.
* Use at least a handful of different opening positions: from startpos alone every game is
  identical, so the two engines would just replay the same game N times.
"""
import argparse, concurrent.futures, math, os, random, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uciclient import UCI  # noqa: E402  (shared driver; see uciclient.py)

ENGINE_TIMEOUT_SLACK = 20.0     # seconds of slack on top of the per-move limit


def play_game(engine_a, engine_b, fen, movetime, nodes, max_plies, opts_a, opts_b,
              adj_cp=0, adj_plies=8, adj_min_ply=20):
    """Returns (result, reason) with result in {1.0, 0.5, 0.0} from A's point of view.

    Inside this function `a` always plays white (match.py swaps the engine order for the
    black games), so a White-perspective score maps directly onto the returned result.
    """
    a = b = None
    try:
        a = UCI(engine_a, opts_a)
        b = UCI(engine_b, opts_b)
    except Exception as exc:                           # noqa: BLE001
        for e in (a, b):
            if e:
                e.quit()
        return 0.0, f"startup-failure:{exc}"

    history = []
    streak = streak_sign = 0
    pos = "startpos" if fen is None else f"fen {fen}"
    limit = f"nodes {nodes}" if nodes else f"movetime {movetime}"
    timeout = (movetime / 1000.0 if movetime else 600.0) + ENGINE_TIMEOUT_SLACK
    try:
        for ply in range(max_plies):
            white_to_move = (ply % 2 == 0)
            engine = a if white_to_move else b
            is_a = white_to_move
            cmd = f"position {pos}" + (f" moves {' '.join(history)}" if history else "")
            engine.send(cmd)
            engine.send(f"go {limit}")
            _, lines = engine.read_until("bestmove", timeout)

            for line in lines:
                if "invalid move" in line or "invalid FEN" in line:
                    return (0.0 if is_a else 1.0), f"illegal/rejected:{line.strip()}"
            best = None
            for line in lines:
                if line.startswith("bestmove"):
                    parts = line.split()
                    best = parts[1] if len(parts) > 1 else None
            if best is None:
                return (0.0 if is_a else 1.0), "no-bestmove"
            if best == "0000":
                # No legal move for the side to move: mate (loss) or stalemate (draw).
                mate = None
                for line in lines:
                    m = re.search(r"\bscore mate (-?\d+)", line)
                    if m:
                        mate = int(m.group(1))
                if mate is not None and mate > 0:       # we are mating the opponent
                    return (0.0 if is_a else 1.0), "no-move-scored-loss"
                return (0.0 if is_a else 1.0), "no-legal-move"
            history.append(best)

            if adj_cp:
                cp = None
                for line in reversed(lines):
                    m = re.search(r"\bscore (cp|mate) (-?\d+)", line)
                    if m:
                        cp = (30000 if int(m.group(2)) > 0 else -30000) if m.group(1) == "mate" \
                            else int(m.group(2))
                        break
                if cp is not None:
                    white_cp = cp if white_to_move else -cp
                    if ply + 1 >= adj_min_ply and abs(white_cp) >= adj_cp:
                        sign = 1 if white_cp > 0 else -1
                        streak = streak + 1 if sign == streak_sign else 1
                        streak_sign = sign
                        if streak >= adj_plies:
                            return (1.0 if sign > 0 else 0.0), "adjudicated"
                    else:
                        streak, streak_sign = 0, 0
        return 0.5, "ply-cap"
    except (TimeoutError, EOFError, BrokenPipeError) as exc:
        return 0.5, f"incident:{exc}"
    finally:
        if a:
            a.quit()
        if b:
            b.quit()


def score_from_elo(elo):
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def elo_from_score(s):
    if s <= 0.0:
        return float("-inf")
    if s >= 1.0:
        return float("inf")
    return -400.0 * math.log10(1.0 / s - 1.0)


def stats(w, d, l):
    n = w + d + l
    if n == 0:
        return None
    s = (w + 0.5 * d) / n
    # 95% interval via the normal approximation on the score
    var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * s ** 2) / n
    if var <= 0.0:
        # A clean sweep (or a clean wipe-out) has zero measured variance, which would report
        # +-inf Elo and a dead SPRT. Fall back to the binomial spread of a clamped score so the
        # numbers stay finite and the LLR keeps moving.
        s = min(max(s, 0.5 / n), 1.0 - 0.5 / n)
        var = s * (1.0 - s)
    se = math.sqrt(var / n) if n else 0.0
    return {
        "n": n, "score": s, "elo": elo_from_score(s), "se": se,
        "lo": elo_from_score(min(1.0, max(0.0, s - 1.96 * se))),
        "hi": elo_from_score(min(1.0, max(0.0, s + 1.96 * se))),
        "var": var,
    }


def llr(w, d, l, elo0, elo1):
    """Approximate trinomial SPRT log-likelihood ratio (H1 = elo1, H0 = elo0)."""
    st = stats(w, d, l)
    if not st or st["var"] <= 0:
        return 0.0
    s0, s1 = score_from_elo(elo0), score_from_elo(elo1)
    return (s1 - s0) * (2.0 * st["score"] - s0 - s1) / (2.0 * st["var"])


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument("--a", required=True, help="engine A (the 'new' build)")
    ap.add_argument("--b", required=True, help="engine B (the 'old' build)")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--movetime", type=int, default=100, help="milliseconds per move")
    ap.add_argument("--nodes", type=int, default=0, help="node budget per move (overrides --movetime)")
    ap.add_argument("--plies", type=int, default=300, help="ply cap per game")
    ap.add_argument("--adjudicate", type=int, default=1800,
                    help="adjudicate a win after --adjudicate-plies consecutive plies at or above "
                         "this score (centipawns, White's perspective); 0 disables")
    ap.add_argument("--adjudicate-plies", type=int, default=8)
    ap.add_argument("--adjudicate-min-ply", type=int, default=20)
    ap.add_argument("--openings", help="file with one FEN per line (default: startpos)")
    ap.add_argument("--opta", default="", help="A options, e.g. 'Hash=64'")
    ap.add_argument("--optb", default="", help="B options")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--elo0", type=float, default=0.0)
    ap.add_argument("--elo1", type=float, default=5.0)
    ap.add_argument("--sprt", action="store_true", help="stop early once the SPRT decides")
    args = ap.parse_args()

    for path in (args.a, args.b):
        if not os.path.exists(path):
            sys.exit(f"engine not found: {path}")

    openings = [None]
    if args.openings:
        with open(args.openings) as fh:
            openings = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")] or [None]

    def parse_opts(spec):
        out = {}
        for item in filter(None, (x.strip() for x in spec.split(","))):
            if "=" in item:
                k, v = item.split("=", 1)
                out[k.strip()] = v.strip()
        return out

    opts_a, opts_b = parse_opts(args.opta), parse_opts(args.optb)
    rng = random.Random(args.seed)
    # Openings are usually shorter than the game count, so each opening is played more than once.
    # Those repeats are only useful as *pairs*: same position, opposite colours. Alternating the
    # colour every game (the obvious rule) does not do that -- with 100 openings and 200 games it
    # replays every game in the same colours, which measures nothing new and hides any colour or
    # harness bias instead of cancelling it. So: play a whole block of openings with A as white,
    # then the same block with A as black; if there is only one block, alternate instead.
    jobs = []
    blocks = args.games // len(openings)
    for g in range(args.games):
        fen = openings[g % len(openings)]
        a_is_white = (g // len(openings)) % 2 == 0 if blocks >= 2 else (g % 2 == 0)
        jobs.append((fen, a_is_white))

    w = d = l = 0
    incidents = []
    t0 = time.time()
    lower, upper = math.log(0.05 / 0.95), math.log(0.95 / 0.05)

    def run(job):
        fen, a_is_white = job
        if a_is_white:
            return play_game(args.a, args.b, fen, args.movetime, args.nodes, args.plies,
                             opts_a, opts_b, args.adjudicate, args.adjudicate_plies,
                             args.adjudicate_min_ply)
        s, why = play_game(args.b, args.a, fen, args.movetime, args.nodes, args.plies,
                           opts_b, opts_a, args.adjudicate, args.adjudicate_plies,
                           args.adjudicate_min_ply)
        return (1.0 - s if s is not None else 0.5), why

    def finish(score, reason):
        """Convert the raw game result into W/D/L from A's point of view."""
        nonlocal w, d, l
        # run() already returns A's score (it swaps engines and results internally)
        if score == 1.0:
            w += 1
        elif score == 0.5:
            d += 1
        else:
            l += 1
        if reason.startswith(("illegal", "no-bestmove", "startup", "incident")):
            incidents.append(reason)

    if args.workers <= 1:
        for n, job in enumerate(jobs, 1):
            fen, a_is_white = job
            if a_is_white:
                s, why = play_game(args.a, args.b, fen, args.movetime, args.nodes,
                                   args.plies, opts_a, opts_b, args.adjudicate,
                                   args.adjudicate_plies, args.adjudicate_min_ply)
            else:
                s1, why = play_game(args.b, args.a, fen, args.movetime, args.nodes,
                                    args.plies, opts_b, opts_a, args.adjudicate,
                                    args.adjudicate_plies, args.adjudicate_min_ply)
                s = 1.0 - s1 if s1 is not None else 0.5
            finish(s, why)
            st = stats(w, d, l)
            print(f"  game {n:4d}/{args.games}: {'win ' if s == 1.0 else ('draw' if s == 0.5 else 'loss')}"
                  f"  [{why:<12}]  o{(n - 1) % len(openings):03d} {'w' if a_is_white else 'b'}"
                  f"  W{w} D{d} L{l}   score {100 * st['score']:5.1f}%  "
                  f"Elo {st['elo']:+6.1f}", flush=True)
            if args.sprt:
                e = llr(w, d, l, args.elo0, args.elo1)
                if e >= upper:
                    print(f"\nSPRT: accept H1 (Elo >= {args.elo1:+.0f})   LLR {e:.2f}")
                    break
                if e <= lower:
                    print(f"\nSPRT: accept H0 (Elo <= {args.elo0:+.0f})   LLR {e:.2f}")
                    break
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run, job): (i, job) for i, job in enumerate(jobs)}
            for n, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                s, why = fut.result()
                gi, job = futures[fut]
                finish(s, why)
                st = stats(w, d, l)
                # The opening index is printed because games finish out of order once the match is
                # parallel: without it the per-opening pairs cannot be recovered from the log.
                print(f"  game {n:4d}/{args.games}: {'win ' if s == 1.0 else ('draw' if s == 0.5 else 'loss')}"
                      f"  [{why:<12}]  o{gi % len(openings):03d} {'w' if job[1] else 'b'}"
                      f"  score {100 * st['score']:5.1f}%  Elo {st['elo']:+6.1f}",
                      flush=True)

    st = stats(w, d, l)
    elapsed = time.time() - t0
    print("\n" + "=" * 72)
    if not st:
        print("no games played")
        return 1
    print(f"{'A':<28} {args.a}")
    print(f"{'B':<28} {args.b}")
    print(f"games {st['n']}   W {w}  D {d}  L {l}    ({elapsed:.0f}s, {elapsed / st['n']:.1f}s/game)")
    print(f"score  {100 * st['score']:.1f}%")
    print(f"Elo    {st['elo']:+.1f}   [95% CI {st['lo']:+.1f} .. {st['hi']:+.1f}]")
    e = llr(w, d, l, args.elo0, args.elo1)
    print(f"SPRT   LLR {e:+.2f}  (H0 {args.elo0:+.0f} vs H1 {args.elo1:+.0f}, bounds {lower:.2f} / {upper:.2f})")
    if st["se"] > 0:
        need = (1.96 * st["se"] / 0.01) ** 2 if st["se"] < 0.5 else 0
        print(f"        ~{int(need)} games would be needed for a +-10 Elo interval at this spread")
    if incidents:
        print(f"\nINCIDENTS ({len(incidents)}) -- investigate these:")
        for i in incidents[:10]:
            print("  " + i)
        return 1
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
