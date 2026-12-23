#!/usr/bin/env python3
"""SPSA tuner for the Single-File C++ Chess Engine's search constants.

Tunes the ten UCI spin options exposed for tuning (FutilityMargin,
RFPMargin, NullMoveBase, AspirationWindow, SeePruneCoeff, QuietSeeCoeff,
HistPruneCoeff, LMRDivisor, LMRGoodHistory, LMRBadHistory) using
Simultaneous Perturbation Stochastic Approximation. Each iteration randomly
perturbs every parameter one way, plays a paired 2-game match
(+perturbation vs -perturbation from the same opening with colours swapped,
reusing match.py's game playing), and nudges the parameters toward the
winning side with a decaying step.
Reported results are the Polyak tail-average of the iterates.

Openings come from the first .epd file next to this script (one position per
line, such as UHO_4060_v4.epd), or from book.bin if there is none; --book
picks another file.

Usage (in the directory containing the engine binaries and openings file):
    python3 tune.py --iterations 50     # pilot run (~100 games)
    python3 tune.py --iterations 300    # main run (resumes automatically)
    python3 tune.py --iterations 300 --reset   # start over (old state kept in .old)
    python3 tune.py --iterations 25000 --nodes 10000   # fixed nodes per move

State (current parameters, average, iteration counter) is checkpointed to
spsa_state.json after EVERY iteration, so Ctrl-C or a crash loses nothing:
just run the same command again to resume. A second copy, spsa_state.json.bak,
is used if the first is lost or damaged, and a lock stops two runs from sharing
one state file. Requires an engine build with
the UCI tuning options; the tuner verifies each option is accepted (the
engine echoes "<name> set to <value>") before playing any games.

After a run finishes, tune.py prints the averaged parameters. To validate
them: build a test binary with those values as the opt* defaults in
chess_engine_nnueSF.cpp, then SPRT it against the untuned baseline with
match.py (default SPRT elo0 0, elo1 +5), and only bake the values into the
real defaults if the match accepts H1.

Standard library only; needs match.py in the same directory.
"""

import argparse
import itertools
import json
import math
import os
import random
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match

# (UCI option name, default, min, max, SPSA perturbation size c)
PARAMS = [
    ("LMRDivisor",       225,  120,  400,  20),
    ("FutilityMargin",   120,   40,  300,  20),
    ("RFPMargin",        120,   40,  300,  20),
    ("NullMoveBase",       3,    1,    6,   1),
    ("AspirationWindow",  30,    5,  100,  10),
    ("SeePruneCoeff",     90,    0,  300,  30),
    ("QuietSeeCoeff",     24,    0,   80,   8),
    ("HistPruneCoeff",  3500,  500, 8000, 500),
    ("LMRGoodHistory", 12000, 2000, 40000, 3000),
    ("LMRBadHistory",   7000, 1000, 20000, 1500),
]
PARAM_INFO = {name: (default, lo, hi, c) for name, default, lo, hi, c in PARAMS}

BAD_REASONS = ("timeout", "crash", "illegal", "flag fall")


def clamp_float(name, x):
    _, lo, hi, _ = PARAM_INFO[name]
    return min(float(hi), max(float(lo), x))


def to_uci_int(name, x):
    """Round half-up and clamp into the engine's accepted range."""
    _, lo, hi, _ = PARAM_INFO[name]
    return max(lo, min(hi, int(math.floor(x + 0.5))))


def resolve_against_script_dir(path):
    # Always return an absolute path: match.Engine launches the process with
    # cwd=SCRIPT_DIR, and a bare name like "engine_tune" would then be looked
    # up in PATH (and fail) instead of in that directory.
    if os.path.isabs(path):
        return path
    for base in (os.getcwd(), match.SCRIPT_DIR):
        candidate = os.path.join(base, path)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(match.SCRIPT_DIR, path)


def default_openings_file():
    """The first .epd file next to this script (as match.py lists them), else book.bin."""
    epds = sorted(n for n in os.listdir(match.SCRIPT_DIR) if n.lower().endswith(".epd"))
    return os.path.join(match.SCRIPT_DIR, epds[0] if epds else "book.bin")


def load_openings(path, count):
    """Up to `count` openings as (start_fen, moves), the way match.py plays them."""
    if path.lower().endswith(".epd"):
        positions = match.load_epd(path)
        # Random order; a small or partly unusable file just gives fewer (they are cycled).
        usable = filter(match.usable_position, random.sample(positions, len(positions)))
        return [(fen, []) for fen in itertools.islice(usable, count)]
    return [(None, moves) for moves in match.generate_openings(match.load_book(path), count)]


def set_engine_params(engine, values):
    """Send every tuning option and require the engine's confirmation echo."""
    for name, value in values.items():
        engine._send(f"setoption name {name} value {value}")
        try:
            engine._wait_for(lambda l, n=name: f"{n} set to" in l, 10)
        except (TimeoutError, match.EngineError) as e:
            raise RuntimeError(
                f"engine did not confirm option {name!r} ({e}). Is this a build "
                "with all of the UCI tuning options?"
            ) from e
    engine._send("isready")
    engine._wait_for(lambda l: l == "readyok", 30)


def require_network(engine):
    """An engine that cannot load its network says so and plays on with the old evaluation.
    Stop then: a long run tuned for the wrong evaluation would be wasted."""
    engine._send("uci")
    if any("NNUE inactive" in line for line in engine._wait_for(lambda l: l == "uciok", 15)):
        raise RuntimeError("the engine did not load its NNUE network. Put nn-6abd563d6cfa.nnue "
                           "(or its two .part files) in the same folder as the engine.")


def make_engine_pair(engine_path, hash_mb):
    engines = []
    try:
        for _ in range(2):
            eng = match.Engine(engine_path)
            eng.setup(1, hash_mb)
            engines.append(eng)
            require_network(eng)
    except Exception:
        for eng in engines:
            close_quietly(eng)
        raise
    return engines[0], engines[1]


def close_quietly(engine):
    try:
        engine.close()
    except Exception:
        pass


def restart_pair(old_pair, engine_path, hash_mb):
    for eng in old_pair:
        close_quietly(eng)
    return make_engine_pair(engine_path, hash_mb)


def points_for(result, engine_is_white):
    if result == "1/2-1/2":
        return 0.5
    white_won = result == "1-0"
    return 1.0 if white_won == engine_is_white else 0.0


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())  # so that a power cut cannot leave an empty file behind
    os.replace(tmp, path)


def save_state(path, state):
    """Write the state twice, so that one good copy is left whatever happens."""
    text = json.dumps(state, indent=2, sort_keys=True) + "\n"
    write_atomic(path, text)
    write_atomic(path + ".bak", text)


def lock_state(path):
    """Lock the state file until the process ends, however it ends."""
    try:
        import fcntl
    except ImportError:
        return None  # not available on Windows
    handle = open(path + ".lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"another tune.py is already running with {path}")
    except OSError:
        pass  # this filesystem cannot lock
    return handle


def load_state(path, default_avg_start):
    with open(path) as f:
        state = json.load(f)
    # Tolerate hand-edited/partial state files by filling any gaps.
    theta = {name: float(default) for name, default, _, _, _ in PARAMS}
    theta.update({k: float(v) for k, v in state.get("theta", {}).items() if k in theta})
    state["theta"] = {name: clamp_float(name, theta[name]) for name in theta}
    for key, default in (("k", 0), ("skipped", 0), ("avg_n", 0),
                         ("avg_start", default_avg_start)):
        state[key] = int(state.get(key, default))
    # An average is usable only if it covers every parameter and has a sample count.
    avg = state.get("avg") or {}
    if state["avg_n"] > 0 and all(name in avg for name in theta):
        state["avg"] = {name: clamp_float(name, float(avg[name])) for name in theta}
    else:
        state["avg"], state["avg_n"] = None, 0
    return state


def load_state_or_backup(path, default_avg_start):
    try:
        return load_state(path, default_avg_start)
    except Exception as e:  # missing, unreadable or damaged
        if not os.path.exists(path + ".bak"):
            raise
        state = load_state(path + ".bak", default_avg_start)
        print(f"WARNING: could not read {path} ({e}); resuming from the backup copy.")
        return state


def format_duration(seconds):
    days, minutes = divmod(int(seconds) // 60, 1440)
    hours, minutes = divmod(minutes, 60)
    return f"{days}d {hours}h" if days else f"{hours}h {minutes}m"


def format_params(values):
    return " ".join(f"{name}={to_uci_int(name, values[name])}" for name, *_ in PARAMS)


def print_summary(state, target_iterations):
    print()
    print(f"SPSA stopped after {state['k']} completed iterations "
          f"(target {target_iterations}, skipped {state.get('skipped', 0)}).")
    if state.get("avg"):
        print(f"Averaged parameters (over {state['avg_n']} iterations "
              f"from iteration {state['avg_start']}):")
        for name, default, _, _, _ in PARAMS:
            tuned = to_uci_int(name, state["avg"][name])
            mark = "" if tuned == default else "   <-- changed"
            print(f"  {name:<18} default {default:>5}  tuned {tuned:>5}{mark}")
        print()
        print("UCI lines for the tuned values:")
        for name, *_ in PARAMS:
            print(f"  setoption name {name} value {to_uci_int(name, state['avg'][name])}")
        print()
        print("Validate before adopting: build a test binary with these as the opt* "
              "defaults in chess_engine_nnueSF.cpp, then SPRT it vs the untuned "
              "baseline with match.py (default SPRT elo0 0, elo1 +5).")
    else:
        print("Averaging had not started yet; current parameters:")
        print("  " + format_params(state["theta"]))
    print(f"State file: {state['_path']}")


def main():
    parser = argparse.ArgumentParser(
        description="SPSA-tune the engine's search constants (reuses match.py).")
    parser.add_argument("--engine", default="engine_pgo",
                        help="engine binary with UCI tuning options (default: engine_pgo)")
    parser.add_argument("--book", default=None,
                        help="openings: an .epd file or a Polyglot book (default: the first "
                             ".epd file next to tune.py, else book.bin)")
    per_move = parser.add_mutually_exclusive_group()
    per_move.add_argument("--movetime", type=int, default=100,
                          help="milliseconds per move in tuning games (default: 100)")
    per_move.add_argument("--nodes", type=int, default=None,
                          help="fixed nodes per move instead of a time, so a slow or busy "
                               "device plays the same games, only later")
    parser.add_argument("--iterations", type=int, default=300,
                        help="total SPSA iterations to reach (default: 300; pilot with 50)")
    parser.add_argument("--openings", type=int, default=None,
                        help="distinct openings to cycle through (default: one per "
                             "iteration from an .epd file, 200 from a Polyglot book)")
    parser.add_argument("--hash", type=int, default=64, help="Hash MB (default: 64)")
    parser.add_argument("--a0", type=float, default=0.30,
                        help="initial SPSA step fraction of the perturbation (default: 0.30)")
    parser.add_argument("--A", type=float, default=50.0,
                        help="SPSA step decay constant (default: 50)")
    parser.add_argument("--avg-start", type=int, default=None,
                        help="iteration where parameter averaging starts "
                             "(default: max(10, 30%% of --iterations))")
    parser.add_argument("--state", default="spsa_state.json",
                        help="checkpoint file (default: spsa_state.json)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for perturbation randomness (default: system random)")
    parser.add_argument("--reset", action="store_true",
                        help="discard any existing state file and start over")
    args = parser.parse_args()

    engine_path = resolve_against_script_dir(args.engine)
    if not (os.path.isfile(engine_path) and os.access(engine_path, os.X_OK)):
        print(f"ERROR: engine not found/executable: {engine_path}\n"
              f"Build it first, or pass --engine PATH.", file=sys.stderr)
        return 1
    book_path = (default_openings_file() if args.book is None
                 else resolve_against_script_dir(args.book))
    if not os.path.isfile(book_path):
        print(f"ERROR: openings file not found: {book_path}\n"
              f"Put an .epd file or book.bin next to tune.py, or pass --book PATH.",
              file=sys.stderr)
        return 1
    if args.openings is None:
        args.openings = args.iterations if book_path.lower().endswith(".epd") else 200
    if (args.movetime < 1 or args.iterations < 1 or args.openings < 1
            or (args.nodes is not None and args.nodes < 1)):
        print("ERROR: --movetime, --nodes, --iterations and --openings must be positive.",
              file=sys.stderr)
        return 1

    state_path = args.state
    if not os.path.isabs(state_path) and not os.path.exists(state_path):
        # Keep the checkpoint next to the engines/book by default.
        in_script_dir = os.path.join(match.SCRIPT_DIR, state_path)
        if os.path.isdir(match.SCRIPT_DIR):
            state_path = in_script_dir
    try:
        state_lock = lock_state(state_path)  # noqa: F841 (held until the process ends)
    except (RuntimeError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    saved = [p for p in (state_path, state_path + ".bak") if os.path.exists(p)]
    if args.reset and saved:
        os.replace(saved[0], state_path + ".old")
        for extra in saved[1:]:
            os.remove(extra)
        saved = []
        print(f"Reset: starting over. The old run is kept in {state_path}.old")

    avg_start = args.avg_start
    if avg_start is None:
        avg_start = max(10, int(0.3 * args.iterations))
    if saved:
        try:
            state = load_state_or_backup(state_path, avg_start)
        except Exception as e:
            print(f"ERROR: could not load state file {state_path}: {e}\n"
                  f"Use --reset to start over.", file=sys.stderr)
            return 1
        print(f"Resuming from {state_path} at iteration {state['k']}.")
    else:
        state = {
            "k": 0,
            "theta": {name: float(default) for name, default, _, _, _ in PARAMS},
            "avg": None,
            "avg_n": 0,
            "avg_start": avg_start,
            "skipped": 0,
        }
    state["_path"] = state_path

    if state["k"] >= args.iterations:
        print(f"Already at iteration {state['k']} >= target {args.iterations}.")
        print_summary(state, args.iterations)
        return 0

    # One run, one setting per move. State files from before it was recorded used a time per move.
    setting = f"nodes {args.nodes}" if args.nodes else f"movetime {args.movetime}"
    previous = state.get("tc") or ("movetime" if state["k"] else setting)
    if previous not in (setting, setting.split()[0]):
        print(f"ERROR: {state_path} holds a run played with --{previous} "
              f"({state['k']} iterations done). Resume it with the same setting, or give "
              f"the new run its own file with --state.", file=sys.stderr)
        return 1
    state["tc"] = setting

    print("Loading openings...")
    try:
        openings = load_openings(book_path, args.openings)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if not openings:
        print(f"ERROR: no openings found in {book_path}", file=sys.stderr)
        return 1
    per_move_text = f"{args.nodes} nodes/move" if args.nodes else f"Movetime {args.movetime} ms/move"
    print(f"{len(openings)} openings from {os.path.basename(book_path)}. "
          f"{per_move_text}, Threads 1, Hash {args.hash} MB. "
          f"Target: {args.iterations} iterations = {2 * args.iterations} games.", flush=True)

    config = ({"kind": "nodes", "nodes": args.nodes} if args.nodes
              else {"kind": "movetime", "movetime_ms": args.movetime})
    rng = random.Random(args.seed)
    # On a resume, skip the draws the completed iterations used, so that a --seed run
    # carries on with its sequence instead of repeating it from the start.
    for _ in range(state["k"] * len(PARAMS)):
        rng.choice((-1, 1))

    try:
        eng_plus, eng_minus = make_engine_pair(engine_path, args.hash)
    except Exception as e:
        print(f"ERROR: could not start engines: {e}", file=sys.stderr)
        return 1

    consecutive_aborts = 0
    interrupted = False
    recent = deque(maxlen=100)  # seconds taken by the latest iterations, for the time left
    try:
        while state["k"] < args.iterations:
            n = state["k"] + 1
            theta = state["theta"]
            delta = {name: rng.choice((-1, 1)) for name, *_ in PARAMS}
            plus_values = {name: to_uci_int(name, theta[name] + PARAM_INFO[name][3] * delta[name])
                           for name, *_ in PARAMS}
            minus_values = {name: to_uci_int(name, theta[name] - PARAM_INFO[name][3] * delta[name])
                            for name, *_ in PARAMS}
            start_fen, moves = openings[(n - 1) % len(openings)]
            t0 = time.monotonic()
            try:
                set_engine_params(eng_plus, plus_values)
                set_engine_params(eng_minus, minus_values)
                eng_plus._send("ucinewgame")
                eng_minus._send("ucinewgame")
                result1, reason1, _ = match.play_game(eng_plus, eng_minus, moves, config, start_fen)
                result2, reason2, _ = match.play_game(eng_minus, eng_plus, moves, config, start_fen)
                if any(word in reason for reason in (reason1, reason2) for word in BAD_REASONS):
                    raise RuntimeError(f"bad game end: {reason1!r} / {reason2!r}")
            except KeyboardInterrupt:
                interrupted = True
                break
            except Exception as e:
                consecutive_aborts += 1
                state["k"] = n
                state["skipped"] = state.get("skipped", 0) + 1
                print(f"iter {n:>4}: SKIPPED ({e}); "
                      f"{state['skipped']} skipped total, {consecutive_aborts} in a row",
                      flush=True)
                save_state(state_path, {k2: v for k2, v in state.items() if k2 != "_path"})
                if consecutive_aborts >= 5:
                    print("ERROR: 5 consecutive aborted iterations; giving up. "
                          "Check the engine binary runs correctly (bench/UCI).",
                          file=sys.stderr)
                    return 1
                eng_plus, eng_minus = restart_pair((eng_plus, eng_minus),
                                                   engine_path, args.hash)
                continue

            consecutive_aborts = 0
            elapsed = time.monotonic() - t0
            plus_points = (points_for(result1, True) + points_for(result2, False)) / 2.0
            diff = 2.0 * plus_points - 1.0
            step = args.a0 / (1.0 + (n - 1) / args.A) ** 0.602
            for name, _, _, _, c in PARAMS:
                theta[name] = clamp_float(name, theta[name] + step * diff * delta[name] * c)
            state["k"] = n
            if n >= state["avg_start"]:
                if state["avg"] is None:
                    state["avg"] = dict(theta)
                    state["avg_n"] = 1
                else:
                    state["avg_n"] += 1
                    m = state["avg_n"]
                    for name in theta:
                        state["avg"][name] += (theta[name] - state["avg"][name]) / m
            report = state["avg"] if state["avg"] else theta
            label = "avg " if state["avg"] else "cur "
            recent.append(elapsed)
            left = sum(recent) / len(recent) * (args.iterations - n)
            save_state(state_path, {k2: v for k2, v in state.items() if k2 != "_path"})
            print(f"iter {n:>4}/{args.iterations}: diff {diff:+.2f}  {elapsed:5.1f}s  "
                  f"{format_duration(left)} left  {label}{format_params(report)}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        close_quietly(eng_plus)
        close_quietly(eng_minus)

    if interrupted:
        save_state(state_path, {k2: v for k2, v in state.items() if k2 != "_path"})
        print("\nInterrupted by user; state saved.", flush=True)
    print_summary(state, args.iterations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
