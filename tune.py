#!/usr/bin/env python3
"""SPSA tuner for the Single-File C++ Chess Engine's search constants.

Tunes the eight UCI spin options exposed for tuning (FutilityMargin,
RFPMargin, NullMoveBase, AspirationWindow, SeePruneCoeff, QuietSeeCoeff,
HistPruneCoeff, LMRDivisor) using Simultaneous Perturbation Stochastic
Approximation. Each iteration randomly perturbs every parameter one way,
plays a paired 2-game match (+perturbation vs -perturbation from the same
book opening with colours swapped, reusing match.py's game playing), and
nudges the parameters toward the winning side with a decaying step.
Reported results are the Polyak tail-average of the iterates.

Usage (in the directory containing the engine binaries and book.bin):
    python3 tune.py --iterations 50     # pilot run (~100 games)
    python3 tune.py --iterations 300    # main run (resumes automatically)
    python3 tune.py --iterations 300 --reset   # discard state, start over

State (current parameters, average, iteration counter) is checkpointed to
spsa_state.json after EVERY iteration, so Ctrl-C or a crash loses nothing:
just run the same command again to resume. Requires an engine build with
the UCI tuning options; the tuner verifies each option is accepted (the
engine echoes "<name> set to <value>") before playing any games.

After a run finishes, tune.py prints the averaged parameters. To validate
them: build a test binary with those values as the opt* defaults in
chess_engine_nnueSF.cpp, then SPRT it against the untuned baseline with
match.py (bound +-15 Elo), and only bake the values into the real defaults
if the match accepts H1.

Standard library only; needs match.py in the same directory.
"""

import argparse
import json
import math
import os
import random
import sys
import time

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


def set_engine_params(engine, values):
    """Send every tuning option and require the engine's confirmation echo."""
    for name, value in values.items():
        engine._send(f"setoption name {name} value {value}")
        try:
            engine._wait_for(lambda l, n=name: f"{n} set to" in l, 10)
        except (TimeoutError, match.EngineError) as e:
            raise RuntimeError(
                f"engine did not confirm option {name!r} ({e}). Is this a build "
                f"with the UCI tuning options? (needs commit 6d86e93 or later)"
            ) from e
    engine._send("isready")
    engine._wait_for(lambda l: l == "readyok", 30)


def make_engine_pair(engine_path, hash_mb):
    engines = []
    try:
        for _ in range(2):
            eng = match.Engine(engine_path)
            eng.setup(1, hash_mb)
            engines.append(eng)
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


def save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def encode_rng_state(rng_state):
    version, internal, gauss_next = rng_state
    return [version, list(internal), gauss_next]


def decode_rng_state(data):
    version, internal, gauss_next = data
    return (version, tuple(internal), gauss_next)


def load_state(path, default_avg_start=None):
    with open(path) as f:
        state = json.load(f)
    # Tolerate hand-edited/partial state files by filling any gaps.
    state["k"] = max(0, int(state.get("k", 0) or 0))
    state["skipped"] = max(0, int(state.get("skipped", 0) or 0))
    if state.get("avg_start") is None:
        state["avg_start"] = 10 if default_avg_start is None else int(default_avg_start)
    else:
        state["avg_start"] = int(state["avg_start"])
    theta = {name: float(default) for name, default, _, _, _ in PARAMS}
    raw_theta = {} if state.get("theta") is None else state.get("theta", {})
    theta.update({k: float(v) for k, v in raw_theta.items() if k in theta})
    state["theta"] = {name: clamp_float(name, theta[name]) for name in theta}
    avg = state.get("avg")
    if avg is not None:
        state["avg"] = {name: clamp_float(name, float(avg[name]))
                        for name in theta if name in avg}
        if len(state["avg"]) != len(theta):
            state["avg"] = None
            state["avg_n"] = 0
        else:
            raw_avg_n = state.get("avg_n")
            avg_n = 1 if raw_avg_n is None else int(raw_avg_n)
            if avg_n <= 0:
                state["avg"] = None
                state["avg_n"] = 0
            else:
                state["avg_n"] = avg_n
    else:
        state["avg"] = None
        state["avg_n"] = 0
    return state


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
              "baseline with match.py (bound +-15 Elo).")
    else:
        print("Averaging had not started yet; current parameters:")
        print("  " + format_params(state["theta"]))
    print(f"State file: {state['_path']}")


def main():
    parser = argparse.ArgumentParser(
        description="SPSA-tune the engine's search constants (reuses match.py).")
    parser.add_argument("--engine", default="engine_pgo",
                        help="engine binary with UCI tuning options (default: engine_pgo)")
    parser.add_argument("--book", default="book.bin", help="Polyglot book (default: book.bin)")
    parser.add_argument("--movetime", type=int, default=100,
                        help="milliseconds per move in tuning games (default: 100)")
    parser.add_argument("--iterations", type=int, default=300,
                        help="total SPSA iterations to reach (default: 300; pilot with 50)")
    parser.add_argument("--openings", type=int, default=200,
                        help="unique book openings to cycle through (default: 200)")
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
    book_path = resolve_against_script_dir(args.book)
    if not os.path.isfile(book_path):
        print(f"ERROR: book not found: {book_path}", file=sys.stderr)
        return 1
    if args.movetime < 1 or args.iterations < 1 or args.openings < 1:
        print("ERROR: --movetime, --iterations and --openings must be positive.",
              file=sys.stderr)
        return 1

    state_path = args.state
    if not os.path.isabs(state_path) and not os.path.exists(state_path):
        # Keep the checkpoint next to the engines/book by default.
        in_script_dir = os.path.join(match.SCRIPT_DIR, state_path)
        if os.path.isdir(match.SCRIPT_DIR):
            state_path = in_script_dir
    if args.reset and os.path.exists(state_path):
        os.remove(state_path)
        print(f"Reset: removed {state_path}")

    default_avg_start = args.avg_start
    if default_avg_start is None:
        default_avg_start = max(10, int(0.3 * args.iterations))
    if os.path.exists(state_path):
        try:
            state = load_state(state_path, default_avg_start)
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
            "avg_start": default_avg_start,
            "skipped": 0,
        }
    state["_path"] = state_path

    if state["k"] >= args.iterations:
        print(f"Already at iteration {state['k']} >= target {args.iterations}.")
        print_summary(state, args.iterations)
        return 0

    print("Loading book and generating openings...")
    try:
        book = match.load_book(book_path)
        openings = match.generate_openings(book, args.openings)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Generated {len(openings)} openings. Movetime {args.movetime} ms/move, "
          f"Threads 1, Hash {args.hash} MB.")

    config = {"kind": "movetime", "movetime_ms": args.movetime}
    rng = random.Random(args.seed)
    if state.get("rng_state") is not None:
        try:
            rng.setstate(decode_rng_state(state["rng_state"]))
        except Exception as e:
            print(f"ERROR: invalid rng_state in {state_path}: {e}\n"
                  f"Use --reset to start over.", file=sys.stderr)
            return 1
    elif args.seed is not None and state["k"] > 0:
        # Advance older checkpoints that predate saved RNG state.
        for _ in range(state["k"]):
            for _ in PARAMS:
                rng.choice((-1, 1))
    if state.get("rng_state") is None:
        state["rng_state"] = encode_rng_state(rng.getstate())

    try:
        eng_plus, eng_minus = make_engine_pair(engine_path, args.hash)
    except Exception as e:
        print(f"ERROR: could not start engines: {e}", file=sys.stderr)
        return 1

    consecutive_aborts = 0
    interrupted = False
    try:
        while state["k"] < args.iterations:
            n = state["k"] + 1
            theta = state["theta"]
            delta = {name: rng.choice((-1, 1)) for name, *_ in PARAMS}
            plus_values = {name: to_uci_int(name, theta[name] + PARAM_INFO[name][3] * delta[name])
                           for name, *_ in PARAMS}
            minus_values = {name: to_uci_int(name, theta[name] - PARAM_INFO[name][3] * delta[name])
                            for name, *_ in PARAMS}
            opening = openings[(n - 1) % len(openings)]
            t0 = time.monotonic()
            try:
                set_engine_params(eng_plus, plus_values)
                set_engine_params(eng_minus, minus_values)
                eng_plus._send("ucinewgame")
                eng_minus._send("ucinewgame")
                result1, reason1, _ = match.play_game(eng_plus, eng_minus, opening, config)
                result2, reason2, _ = match.play_game(eng_minus, eng_plus, opening, config)
                if any(word in reason for reason in (reason1, reason2) for word in BAD_REASONS):
                    raise RuntimeError(f"bad game end: {reason1!r} / {reason2!r}")
            except KeyboardInterrupt:
                interrupted = True
                break
            except Exception as e:
                consecutive_aborts += 1
                state["k"] = n
                state["skipped"] = state.get("skipped", 0) + 1
                state["rng_state"] = encode_rng_state(rng.getstate())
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
            state["rng_state"] = encode_rng_state(rng.getstate())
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
            print(f"iter {n:>4}/{args.iterations}: diff {diff:+.2f}  {elapsed:5.1f}s  "
                  f"{label}{format_params(report)}", flush=True)
            save_state(state_path, {k2: v for k2, v in state.items() if k2 != "_path"})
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
