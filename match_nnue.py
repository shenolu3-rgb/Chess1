#!/usr/bin/env python3
"""
Match any two of your engines against each other - one match, or several in a row (e.g. overnight).

Engines are found automatically: every executable file whose name starts with "engine" (see ENGINE_PREFIX)
in the folder of this script or in your home folder is offered. Build a new engine, give it a name like
engine_nnueXYZ, and it shows up next time - nothing to edit here.

Usage:
    python match_nnue.py                              (lists the engines found and asks you which two to play)
    python match_nnue.py list                         (just lists the engines and network files found)
    python match_nnue.py engine_nnueRG engine_nnueSF  (one match, 25 openings x 2 colours by default)
    python match_nnue.py nnueRG nnueSF 55 1.0         (the "engine_" part may be left out; 55 openings x 2 colours
                                                       = 110 games, 1 s per move)
    python match_nnue.py v1 v15 25 --nodes 5000 --hash 64 --threads 1 --seed 42
    python match_nnue.py --resume MATCH_DIRECTORY
    python match_nnue.py overnight                    (the plan in OVERNIGHT below, one match after the other)
    python match_nnue.py nnueRG nnueSF 55 1.0 + nnueSF nnueRG 55 1.0
                                                      (any number of matches chained with "+")
    python match_nnue.py nnueRG nnueSF 250 0.05 1     (an optional 5th number sets the Hash size in MB for BOTH
                                                       engines, for this match only - leave it out or use 0 to keep
                                                       each engine's own default)

The result is reported from the point of view of the SECOND engine of each match, so "+" means the second
engine is stronger. Every finished match is also appended to match_results.txt.

Each engine loads the network it normally finds next to its own file. If you ever need to force a different one,
add an entry to NET_OVERRIDES below.

Needs:   pip install chess
"""
import math
import os
import random
import argparse
import hashlib
import json
import shutil
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import time

import chess
import chess.engine
import chess.pgn
import chess.polyglot

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
HOME = os.path.expanduser("~")

# Folders searched for engines (the script's own folder first, then your home folder).
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIRS = [SCRIPT_DIR] if SCRIPT_DIR == HOME else [SCRIPT_DIR, HOME]
ENGINE_PREFIX = "engine"        # an executable file whose name starts with this is treated as an engine
NET_SUFFIXES = (".bin", ".nnue")        # only used to list the network files that are lying around
NOT_ENGINE_SUFFIXES = (".py", ".cpp", ".c", ".h", ".txt", ".pgn", ".bin", ".nnue", ".o", ".su", ".log", ".md")

# Optional: force a specific network for one engine, e.g. {"engine_nnueRG": "renegade-net-36.bin"}.
# Leave empty to let every engine load its own default network (what it does when you run it yourself).
NET_OVERRIDES = {}

BOOK_PATH = "book.bin"          # optional Polyglot book for opening lines (searched in several places)
# Folder with the Syzygy tablebase files (.rtbw / .rtbz). If it is missing, a few other usual places are tried.
# Every engine that offers a SyzygyPath option gets the tables; an engine without the option simply plays without them.
SYZYGY_PATH = "/storage/emulated/0/Download/syzygy"
SYZYGY_FALLBACK_DIRS = [os.path.join(HOME, "syzygy"), os.path.join(HOME, "storage", "downloads", "syzygy"),
                        os.path.join(HOME, "storage", "shared", "Download", "syzygy"),
                        os.path.join(SCRIPT_DIR, "syzygy")]
TB_NOTE = ""                    # filled in at start-up, printed with every result so old results are not misread

NUM_PAIRS = 25                  # openings; each is played twice (colours swapped), so 25 = 50 games
BOOK_PLIES = 8                  # half-moves per opening line
TIME_PER_MOVE = 1.0             # seconds per move
DEFAULT_HASH_MB = None          # None = leave every engine on its own default Hash. The Hash you choose when you run
                                # the script is sent to the engines as a UCI option, so it only lasts for that match
                                # and never changes the engine files or their defaults.

# If False, the engines run in an empty folder, so they never read their own book.bin and every
# game depends only on the evaluation + search being compared (recommended).
ENGINES_USE_OWN_BOOK = False

# Adjudication (saves a lot of time on a tablet). Set ADJUDICATE = False to play every game out.
ADJUDICATE = True
WIN_CP, WIN_PLIES = 1000, 6                 # last 6 plies (both engines) all >= +10.00 for one side -> win
DRAW_CP, DRAW_PLIES, DRAW_MIN_PLY = 10, 20, 120  # last 20 plies all within +-0.10 after ply 120 (move 60) -> draw
MAX_PLIES = 400  # unresolved games at the cap are draws

OVERNIGHT = [
    ("engine_nnueRG", "engine_nnueSF", 55, 1.0),     # (55 openings x 2 colours = 110 games)
]
RESULTS_FILE = "match_results.txt"

# Used only when no book.bin is found (or it has too few lines). All lines are legal.
BUILTIN_OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6",
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6",
    "e2e4 e7e5 g1f3 d7d6 d2d4 e5d4 f3d4 g8f6",
    "e2e4 e7e5 b1c3 g8f6 g2g3 d7d5",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6",
    "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 g1f3 e7e6",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5",
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5",
    "e2e4 g7g6 d2d4 f8g7 b1c3 d7d6",
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6",
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6",
    "d2d4 d7d5 c2c4 e7e6 g1f3 g8f6 c1g5 f8e7",
    "d2d4 d7d5 g1f3 g8f6 c1f4 e7e6",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7",
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6",
    "d2d4 g8f6 g1f3 e7e6 e2e3 b7b6",
    "d2d4 f7f5 g2g3 g8f6 f1g2 g7g6",
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6",
    "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6",
    "c2c4 e7e6 b1c3 d7d5 d2d4 g8f6",
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6",
    "g1f3 g8f6 c2c4 g7g6 b1c3 f8g7",
]


# ----------------------------------------------------------------------------
# Opening lines
# ----------------------------------------------------------------------------
def find_book():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for p in (BOOK_PATH, os.path.join(script_dir, BOOK_PATH), os.path.join(HOME, BOOK_PATH)):
        if os.path.isfile(p):
            return p
    return None


def openings_from_book(book_path, count, plies):
    """Random weighted lines from a Polyglot book. Returns whatever unique lines it could find."""
    openings, used = [], set()
    attempts, max_attempts = 0, count * 50
    with chess.polyglot.open_reader(book_path) as reader:
        while len(openings) < count and attempts < max_attempts:
            attempts += 1
            board = chess.Board()
            line = []
            for _ in range(plies):
                entries = list(reader.find_all(board))
                if not entries:
                    break
                chosen = random.choices(entries, weights=[e.weight for e in entries], k=1)[0]
                line.append(chosen.move)
                board.push(chosen.move)
            key = tuple(m.uci() for m in line)
            if len(line) >= 2 and key not in used:
                used.add(key)
                openings.append(line)
    return openings


def get_openings(count, plies):
    openings, used = [], set()
    book = find_book()
    if book:
        try:
            for line in openings_from_book(book, count, plies):
                openings.append(line)
                used.add(tuple(m.uci() for m in line))
            print(f"Opening book: {book} ({len(openings)} lines)")
        except Exception as exc:                      # unreadable / corrupt book
            print(f"Could not use book {book}: {exc}")
    else:
        print("No book.bin found - using the built-in opening list.")

    if len(openings) < count:
        pool = BUILTIN_OPENINGS[:]
        random.shuffle(pool)
        for text in pool:
            if len(openings) >= count:
                break
            board, line = chess.Board(), []
            for uci in text.split():
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    line = []
                    break
                board.push(move)
                line.append(move)
            key = tuple(m.uci() for m in line)
            if line and key not in used:
                used.add(key)
                openings.append(line)
    if len(openings) < count:
        print(f"Only {len(openings)} different openings available; playing {len(openings)} pairs.")
    return openings


# ----------------------------------------------------------------------------
# Engines
# ----------------------------------------------------------------------------
def probe_score(engine, fen, game_id):
    """Score of a position from White's point of view, or None if the engine never reported one.
    A short timed search can end before the engine prints any 'info ... score' line (a slow net, or a book move),
    so a fixed-depth search - which engines run without their book - is tried as the fallback."""
    board = chess.Board(fen)
    for limit in (chess.engine.Limit(time=0.3), chess.engine.Limit(depth=6)):
        info = engine.analyse(board, limit, game=game_id, info=chess.engine.INFO_SCORE)
        if "score" in info:
            return info["score"].white().score(mate_score=100000)
    return None


def verify_nnue_is_active(engine, name):
    """Switch UseNNUE off and on and compare the evaluations. If they never differ, the net was not loaded."""
    fens = [
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r2q1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 9",
    ]
    if "UseNNUE" not in engine.options:
        print(f"  {name}: no UseNNUE option, cannot check the network (assuming it is fine)")
        return True
    off, on = [], []
    engine.configure({"UseNNUE": False})
    for i, fen in enumerate(fens):
        off.append(probe_score(engine, fen, f"nnue-check-{name}-off-{i}"))
    engine.configure({"UseNNUE": True})
    for i, fen in enumerate(fens):
        on.append(probe_score(engine, fen, f"nnue-check-{name}-on-{i}"))
    print(f"  {name}: scores with UseNNUE off {off}, on {on}")
    if None in off or None in on:
        print(f"  WARNING: {name} did not report a score for every probe position, so its network could not be "
              f"checked. Continuing; the load message above shows which net it found.")
        return True
    return off != on


def discover_engines():
    """name (file name) -> full path, for every executable file starting with ENGINE_PREFIX in ENGINE_DIRS."""
    found = {}
    for folder in ENGINE_DIRS:
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for n in names:
            path = os.path.join(folder, n)
            if (n.lower().startswith(ENGINE_PREFIX.lower()) and not n.lower().endswith(NOT_ENGINE_SUFFIXES)
                    and os.path.isfile(path) and os.access(path, os.X_OK) and n not in found):
                found[n] = path
    return found


def discover_nets():
    nets = []
    for folder in ENGINE_DIRS:
        try:
            for n in sorted(os.listdir(folder)):
                if n.lower().endswith(NET_SUFFIXES) and n != BOOK_PATH:
                    nets.append(os.path.join(folder, n))
        except OSError:
            pass
    return nets


ENGINES = discover_engines()


def resolve_engine(token):
    """Turn what the user typed (number, file name, or name without the prefix) into an engine name, or None."""
    names = list(ENGINES)
    if token.isdigit() and 1 <= int(token) <= len(names):
        return names[int(token) - 1]
    if token in ENGINES:
        return token
    lowered = token.lower()
    for n in names:
        if n.lower() == lowered or n.lower() == (ENGINE_PREFIX + "_" + lowered):
            return n
    return None


def check_files(names):
    for n in names:
        if not os.path.isfile(ENGINES[n]):
            sys.exit(f"ERROR: {n} has disappeared from {ENGINES[n]}")
        net = NET_OVERRIDES.get(n)
        if net and not os.path.isfile(net):
            sys.exit(f"ERROR: {n}: network file from NET_OVERRIDES not found at {net}")


def apply_hash(eng, name, hash_mb):
    """Set the Hash option (MB) for this running engine process only. None = keep the engine's default."""
    if hash_mb is None:
        return
    opt = eng.options.get("Hash")
    if opt is None:
        print(f"  {name}: has no Hash option - Hash setting ignored")
        return
    value = hash_mb
    if opt.min is not None and value < opt.min:
        value = opt.min
    if opt.max is not None and value > opt.max:
        value = opt.max
    if value != hash_mb:
        print(f"  {name}: Hash {hash_mb} MB is outside the engine's range ({opt.min}-{opt.max}); using {value} MB")
    eng.configure({"Hash": value})
    print(f"  {name}: Hash set to {value} MB (this match only; the engine's default is {opt.default})")


def start_engine(name, stack, threads, hash_mb=None):
    # Older Chess1 versions look beside argv[0] even when cwd is empty.
    # Copy only the executable, linking its networks without duplicating weights.
    source = Path(ENGINES[name]).resolve()
    cwd = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="nnue_match_", dir=HOME)))
    path = source
    if not ENGINES_USE_OWN_BOOK and (source.parent / "book.bin").exists():
        path = cwd / source.name
        shutil.copy2(source, path)
        for net in source.parent.iterdir():
            if net.is_file() and net.name != "book.bin" and (
                    net.suffix in NET_SUFFIXES or net.suffix.startswith(".part_")):
                (cwd / net.name).symlink_to(net)
    path = str(path)
    # The engine's own start-up messages (which network it loaded) go to a file so they can be shown.
    err_path = os.path.join(cwd, name + ".stderr")
    with open(err_path, "ab") as err_file:
        eng = chess.engine.SimpleEngine.popen_uci(path, cwd=cwd, stderr=err_file)
    stack.callback(safe_quit, eng)
    if "OwnBook" in eng.options:
        eng.configure({"OwnBook": ENGINES_USE_OWN_BOOK})
    if "Threads" in eng.options:
        eng.configure({"Threads": threads})
    elif threads != 1:
        raise ValueError(f"{name} has no Threads option")
    else:
        print(f"WARNING: {name} has no Threads option; using its default")
    try:
        with open(err_path, errors="replace") as f:
            lines = [ln.strip() for ln in f if "NNUE" in ln]
        print(f"  {name}: {lines[0] if lines else 'no NNUE message at start-up'}")
    except OSError:
        pass
    net = NET_OVERRIDES.get(name)
    if net:
        if "EvalFile" not in eng.options:
            sys.exit(f"ERROR: {name} has no EvalFile option, so NET_OVERRIDES cannot be used for it.")
        eng.configure({"EvalFile": os.path.abspath(net)})
    if "UseNNUE" in eng.options:
        eng.configure({"UseNNUE": True})
    apply_hash(eng, name, hash_mb)
    return eng


def find_syzygy_dir():
    """First folder (SYZYGY_PATH, then the fallbacks) that really contains Syzygy tables, or None."""
    for d in [SYZYGY_PATH] + SYZYGY_FALLBACK_DIRS:
        try:
            if os.path.isdir(d) and any(f.lower().endswith((".rtbw", ".rtbz")) for f in os.listdir(d)):
                return d
        except OSError:
            pass
    return None


def probe_tbhits(engine, name):
    """Search a 4-piece position and return the number of table hits the engine reports (0 if none/unknown)."""
    try:
        info = engine.analyse(chess.Board("8/8/8/4k3/8/8/4K3/R7 w - - 0 1"), chess.engine.Limit(depth=6),
                              game=f"tb-check-{name}", info=chess.engine.INFO_ALL)
        return int(info.get("tbhits", 0) or 0)
    except Exception:
        return 0


def start_engines(name_a, name_b, stack, threads, hash_mb=None):
    check_files([name_a, name_b])
    ea = start_engine(name_a, stack, threads, hash_mb)
    eb = start_engine(name_b, stack, threads, hash_mb)
    print("Checking that every engine really uses its network:")
    ok_a, ok_b = verify_nnue_is_active(ea, name_a), verify_nnue_is_active(eb, name_b)
    if not (ok_a and ok_b):
        sys.exit("ERROR: an engine gives identical scores with UseNNUE on and off - its network is not being used.")

    # Tablebases: every engine that has a SyzygyPath option gets them (the match is NOT forced to be equal).
    global TB_NOTE
    TB_NOTE = ""
    has_tb = [(n, e) for n, e in ((name_a, ea), (name_b, eb)) if "SyzygyPath" in e.options]
    no_tb = [n for n in (name_a, name_b) if n not in [x[0] for x in has_tb]]
    tb_dir = find_syzygy_dir()
    if not has_tb:
        print("Syzygy tablebases: neither engine offers a SyzygyPath option - not used")
    elif tb_dir is None:
        print(f"WARNING: {', '.join(n for n, _ in has_tb)} supports Syzygy but no folder with .rtbw files was found "
              f"(looked in: {', '.join([SYZYGY_PATH] + SYZYGY_FALLBACK_DIRS)}) - playing WITHOUT tablebases")
    else:
        for n, e in has_tb:
            e.configure({"SyzygyPath": tb_dir})
            hits = probe_tbhits(e, n)
            if hits:
                print(f"Syzygy tablebases: ON for {n} ({tb_dir}) - confirmed, {hits} table hits in a test search")
            else:
                print(f"Syzygy tablebases: path set for {n} ({tb_dir}), but a test search showed no table hits - either the "
                      f"engine does not print 'tbhits' in its info lines or it is not finding the files. "
                      f"Please check the table use by hand if it matters.")
        if no_tb:
            print(f"Syzygy tablebases: OFF for {', '.join(no_tb)} (no SyzygyPath option) - this match is not equal on purpose")
        TB_NOTE = ("Tablebases: used by " + " and ".join(n for n, _ in has_tb) +
                   (f" only (not by {', '.join(no_tb)})" if no_tb else ""))
    return ea, eb


# ----------------------------------------------------------------------------
# Games
# ----------------------------------------------------------------------------
def adjudicate(white_scores, ply):
    """white_scores: engine scores from White's point of view, one per played ply (None if unknown)."""
    recent = white_scores[-WIN_PLIES:]
    if len(recent) == WIN_PLIES and None not in recent:
        if all(s >= WIN_CP for s in recent):
            return "1-0", "adjudicated win for White"
        if all(s <= -WIN_CP for s in recent):
            return "0-1", "adjudicated win for Black"
    if ply >= DRAW_MIN_PLY:
        recent = white_scores[-DRAW_PLIES:]
        if len(recent) == DRAW_PLIES and None not in recent and all(abs(s) <= DRAW_CP for s in recent):
            return "1/2-1/2", "adjudicated draw"
    return None


def play_game(white, black, opening_moves, game_id, limit):
    board = chess.Board()
    for move in opening_moves:
        board.push(move)
    white_scores = []

    while True:
        # Only draws that have really happened end the game (like cutechess does), not draws that a player
        # COULD claim: the engines decide for themselves whether to repeat a position.
        outcome = board.outcome()               # checkmate, stalemate, insufficient material, 75-move, fivefold
        if outcome is not None:
            return board, outcome.result(), outcome.termination.name.lower()
        if board.is_repetition(3):              # the same position has now occurred three times
            return board, "1/2-1/2", "threefold_repetition"
        if board.is_fifty_moves():              # 100 half-moves without a capture or pawn move
            return board, "1/2-1/2", "fifty_moves"
        if len(board.move_stack) >= MAX_PLIES:
            return board, "1/2-1/2", "move limit"

        engine = white if board.turn == chess.WHITE else black
        try:
            res = engine.play(board, limit, game=game_id, info=chess.engine.INFO_SCORE)
        except (chess.engine.EngineError, TimeoutError) as exc:
            # A killed Termux process is not necessarily an engine loss. Keep
            # the failed game pending, never silently drop half of a pair.
            side = "White" if board.turn else "Black"
            raise RuntimeError(f"{side}: {type(exc).__name__}: {exc}") from exc
        move = res.move
        if move is None or move not in board.legal_moves:
            loser_is_white = (board.turn == chess.WHITE)
            return board, ("0-1" if loser_is_white else "1-0"), f"illegal or missing move ({move})"
        board.push(move)

        score = res.info.get("score")
        white_scores.append(score.white().score(mate_score=100000) if score is not None else None)
        if ADJUDICATE:
            verdict = adjudicate(white_scores, len(board.move_stack))
            if verdict:
                return board, verdict[0], verdict[1]


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------
def elo_from_score(s):
    return None if s <= 0 or s >= 1 else 400 * math.log10(s / (1-s))


def paired_summary(scores):
    """B scores in half-points. The independent sampling unit is an opening."""
    pairs = [a + b for a, b in zip(scores[::2], scores[1::2])]
    bins = [pairs.count(i) for i in range(5)]
    n = len(pairs)
    complete = scores[:2*n]
    lines = [f"Complete pairs: {n}, pentanomial [0, 0.5, 1, 1.5, 2]: {bins}",
             f"B: +{complete.count(2)} ={complete.count(1)} -{complete.count(0)}"]
    if len(scores) % 2:
        lines.append("One unpaired game saved but excluded from estimates.")
    if n:
        mean = sum(pairs) / (4*n)
        elo = elo_from_score(mean)
        lines.append(f"B score: {mean:.2%}, Elo B-A: " + (f"{elo:+.1f}" if elo is not None else "undefined"))
        if n >= 2 and len(set(pairs)) > 1:
            se = math.sqrt(sum((p/4 - mean)**2 for p in pairs) / (n*(n-1)))
            lo, hi = (elo_from_score(mean + z*se) for z in (-1.96, 1.96))
            if lo is not None and hi is not None:
                lines.append(f"Approx. paired 95% Elo interval: [{lo:+.1f}, {hi:+.1f}]")
            else:
                lines.append("Paired interval reaches score boundary; Elo range unreliable.")
        else:
            lines.append("Insufficient pair variation for a reliable interval.")
        if n < 50:
            lines.append("Small sample: treat estimates as preliminary.")
    return "\n".join(lines)


def list_engines():
    if not ENGINES:
        print(f"No engines found. Looked for executable files starting with '{ENGINE_PREFIX}' in: {', '.join(ENGINE_DIRS)}")
    else:
        print("Engines found:")
        width = max(len(n) for n in ENGINES)
        for i, (n, path) in enumerate(ENGINES.items(), start=1):
            st = os.stat(path)
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))
            extra = f"   net forced: {os.path.basename(NET_OVERRIDES[n])}" if n in NET_OVERRIDES else ""
            print(f"  {i}. {n:<{width}}   {st.st_size / 1024:.0f} KB   built {when}{extra}")
    nets = discover_nets()
    if nets:
        print("Network files in the same folders: " + ", ".join(os.path.basename(n) for n in nets))


def ask_engine(prompt, exclude=None):
    while True:
        ans = input(prompt).strip()
        name = resolve_engine(ans)
        if name and name != exclude:
            return name
        print("  Type the number or the name of an engine" + (f" (not {exclude})." if exclude else "."))


def ask_number(prompt, default, cast):
    ans = input(f"{prompt} [{default}]: ").strip()
    try:
        return cast(ans) if ans else default
    except ValueError:
        return default


def ask_hash(default):
    """Hash size in MB for both engines. Enter (or 0) = keep every engine's own default."""
    shown = default if default else "engine default"
    ans = input(f"Hash in MB for both engines, this match only (Enter or 0 = engine default) [{shown}]: ").strip()
    if not ans:
        return default
    try:
        value = int(ans)
    except ValueError:
        print("  Not a whole number - using the engine default.")
        return None
    return value if value > 0 else None


def check_spec(name_a, name_b, pairs, secs, hash_mb=None):
    resolved = []
    for n in (name_a, name_b):
        r = resolve_engine(n)
        if r is None:
            sys.exit(f"Unknown engine '{n}'. Choose from: {', '.join(ENGINES) or '(none found)'}")
        resolved.append(r)
    name_a, name_b = resolved
    if name_a == name_b:
        sys.exit("Pick two different engines.")
    if pairs < 1 or not math.isfinite(secs) or secs <= 0:
        sys.exit("Openings must be at least 1 and seconds per move above 0.")
    if hash_mb is not None and hash_mb < 1:
        hash_mb = None
    if hash_mb is not None and hash_mb > 1024:
        print(f"WARNING: Hash {hash_mb} MB is a lot. On Android a too-large Hash can make the system kill every "
              f"running app. Check free memory first.")
    return (name_a, name_b, pairs, secs, hash_mb)


def parse_args(args, opts):
    if args and args[0] in ("list", "-l", "--list"):
        list_engines(); sys.exit(0)
    if len(ENGINES) < 2:
        list_engines()
        sys.exit("Need at least two engines to play a match.")
    if args and args[0] == "overnight":
        return [check_spec(*m) for m in OVERNIGHT]
    if args:
        matches, seg = [], []
        for tok in args + ["+"]:
            if tok != "+":
                seg.append(tok); continue
            if not 2 <= len(seg) <= 5:
                sys.exit("Each match needs two engine names, e.g.:  nnueRG nnueSF 55 1.0 + nnueSF nnueRG 55 1.0")
            try:
                pairs = int(seg[2]) if len(seg) > 2 else NUM_PAIRS
                secs = float(seg[3]) if len(seg) > 3 else TIME_PER_MOVE
                hash_mb = int(seg[4]) if len(seg) > 4 else DEFAULT_HASH_MB
            except ValueError:
                sys.exit(f"Could not read the numbers in: {' '.join(seg)}")
            matches.append(check_spec(seg[0], seg[1], pairs, secs, hash_mb))
            seg = []
        return matches
    list_engines()
    name_a = ask_engine("First engine (A, number or name): ")
    name_b = ask_engine("Second engine (B, number or name): ", exclude=name_a)
    pairs = ask_number("Openings (each played twice, so games = 2 x this)", NUM_PAIRS, int)
    if opts.nodes is None:
        opts.nodes = ask_number("Nodes per move (0 for timed)", 0, int) or None
    secs = TIME_PER_MOVE if opts.nodes else ask_number("Seconds per move", TIME_PER_MOVE, float)
    opts.threads = ask_number("Threads per engine", opts.threads, int)
    opts.seed = ask_number("Opening seed", opts.seed, int)
    hash_mb = ask_hash(DEFAULT_HASH_MB) if opts.hash is None else opts.hash
    return [check_spec(name_a, name_b, pairs, secs, hash_mb)]


def safe_quit(engine):
    try:
        engine.quit()
    except Exception:
        pass


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf8')
    tmp.replace(path)


def identity(names):
    return {name: hashlib.sha256(Path(ENGINES[name]).read_bytes()).hexdigest() for name in names}


def match_policy(names):
    return dict(book=ENGINES_USE_OWN_BOOK, syzygy=find_syzygy_dir(),
                networks=[NET_OVERRIDES.get(n) for n in names],
                adjudication=[ADJUDICATE, WIN_CP, WIN_PLIES, DRAW_CP, DRAW_PLIES,
                              DRAW_MIN_PLY, MAX_PLIES])


def position_key(board):
    # Legal en passant only; clocks are not part of opening identity.
    return ' '.join(board.fen().split()[:4])


def excluded_positions(paths):
    excluded, sources = set(), []
    for path in paths:
        try:
            data = path.read_bytes()
            cfg = json.loads(data)
            lines = cfg.get('lines', cfg.get('openings')) if isinstance(cfg, dict) else None
            if not isinstance(lines, list) or not lines:
                raise ValueError('expected nonempty SPSA lines or match openings')
            keys = set()
            for line in lines:
                if not isinstance(line, list) or not line:
                    raise ValueError('expected nonempty move list')
                board = chess.Board()
                for token in line:
                    if not isinstance(token, str) or not board.push_uci(token):
                        raise ValueError('invalid opening move')
                keys.add(position_key(board))
        except (OSError, ValueError) as exc:
            sys.exit(f'Invalid exclusion file {path}: {exc}')
        excluded.update(keys)
        sources.append(dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(),
                            lines=len(lines), positions=len(keys)))
    return excluded, sources


def position_pool(plies, paths):
    excluded, sources = excluded_positions(paths)
    book = find_book()
    if not book:
        sys.exit('Exact-depth selection requires book.bin')
    path = Path(book)
    root = chess.Board()
    layer = {position_key(root): root}
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with chess.polyglot.open_reader(str(path)) as reader:
            for _ in range(plies):
                following = {}
                for board in layer.values():
                    for entry in reader.find_all(board, minimum_weight=1):
                        child = board.copy()
                        child.push(entry.move)
                        key = position_key(child)
                        if key not in following and not child.is_game_over():
                            following[key] = child
                layer = following
                if not layer:
                    break
    except (ValueError, OSError) as exc:
        sys.exit(f'Cannot read {path}: {exc}')
    keys = sorted(layer.keys() - excluded)
    meta = dict(mode='uniform_unique', plies=plies, book=str(path.resolve()), sha256=digest,
                exclusions=sources, excluded_positions=len(excluded), reachable=len(layer),
                overlap=len(layer)-len(keys), available=len(keys))
    print(f'Book: {path}, exact depth: {plies} plies\nUnique reachable positions: {len(layer)}\n'
          f'Exclusion set: {len(excluded)} positions\nExcluded endpoints: {meta["overlap"]}\n'
          f'Available positions: {len(keys)} ({2*len(keys)} paired games maximum)')
    return [layer[key].move_stack for key in keys], meta


def select_openings(pairs, opts):
    if opts.unique_positions:
        pool, meta = position_pool(opts.book_plies, opts.exclude_openings)
        if len(pool) < pairs:
            sys.exit(f'Need {pairs} distinct positions, only {len(pool)} available; match not started.')
        print(f'Selected {pairs} unique endpoints without replacement, seed {opts.seed}')
        return random.Random(opts.seed).sample(pool, pairs), meta
    random.seed(opts.seed)
    return get_openings(pairs, opts.book_plies), dict(mode='weighted', max_plies=opts.book_plies)


def new_match(spec, opts):
    a, b, pairs, secs, size = spec
    lines, selection = select_openings(pairs, opts)
    if not lines:
        sys.exit('No opening lines available.')
    folder = Path(tempfile.mkdtemp(prefix=f'match_{a}_vs_{b}_', dir='.')).resolve()
    size = size if opts.hash is None else opts.hash or None
    config = dict(names=[a, b], policy=match_policy([a,b]), binaries=identity([a, b]), seed=opts.seed,
                  threads=opts.threads, hash_mb=size, nodes=opts.nodes,
                  seconds=None if opts.nodes else secs,
                  selection=selection, openings=[[m.uci() for m in line] for line in lines])
    atomic_write(folder / 'match.json', json.dumps(config, indent=2))
    return folder


def run_match(folder):
    config = json.loads((folder / 'match.json').read_text())
    a, b = config['names']
    check_files([a, b])
    if identity([a, b]) != config['binaries']:
        sys.exit('Engine binary changed. Restore the original or start a new match.')
    if config['policy'] != match_policy([a,b]):
        sys.exit('Match settings changed. Restore original settings or start a new match.')
    limit = chess.engine.Limit(nodes=config['nodes'], time=config['seconds'])
    budget = f"{limit.nodes} nodes" if limit.nodes else f"{limit.time} s"
    total = len(config['openings']) * 2
    header = (f"{b} vs {a}: {total} games, {budget}/move, seed {config['seed']}, "
              f"Threads {config['threads']}, Hash {config['hash_mb'] or 'default'}")
    print(header, '\nResume: python match_nnue.py --resume', folder, flush=True)
    # One atomic record per game is authoritative even after Android kills us.
    # Rebuild the combined PGN on resume rather than trusting a partial append.
    def record(idx):
        return folder / f'game_{idx:06d}.json'

    scores = []
    output = folder / 'games.pgn'
    with output.open('w', encoding='utf8') as pgn:
        while record(len(scores)).exists():
            saved = json.loads(record(len(scores)).read_text())
            scores.append(saved['score'])
            pgn.write(saved['pgn'])
    if len(scores) == total:
        print((folder / 'results.txt').read_text() if (folder / 'results.txt').exists() else paired_summary(scores))
        return True
    started = time.monotonic()
    initial = len(scores)
    context = "startup"
    try:
        with ExitStack() as stack, output.open('a', encoding='utf8') as pgn:
            if initial < total:
                engines = start_engines(a, b, stack, config['threads'], config['hash_mb'])
            for idx in range(initial, total):
                pair, swap = divmod(idx, 2)
                moves = [chess.Move.from_uci(m) for m in config['openings'][pair]]
                white, black = (b, a) if swap else (a, b)
                context = f"White: {white}, Black: {black}"
                board, result, reason = play_game(engines[swap], engines[1-swap], moves, idx+1, limit)
                score = 1 if result == '1/2-1/2' else 2 * int((result == '1-0') == bool(swap))
                game = chess.pgn.Game.from_board(board)
                game.headers.update(Event=f'{b} vs {a}', Round=f'{pair+1}.{swap+1}',
                                    White=white, Black=black, Result=result, Termination=reason,
                                    TimeControl='-', SearchLimit=budget + '/move', OpeningSeed=str(config['seed']))
                text = str(game) + '\n\n'
                atomic_write(record(idx), json.dumps(dict(score=score, pgn=text)))
                scores.append(score)
                pgn.write(text)
                pgn.flush()
                elapsed = (time.monotonic()-started)/60
                eta = elapsed * (total-len(scores)) / (len(scores)-initial)
                print(f'{idx+1}/{total} {white} vs {black}: {result} ({reason}) | '
                      f'{b}: +{scores.count(2)} ={scores.count(1)} -{scores.count(0)} | ~{eta:.1f} min left')
    except KeyboardInterrupt:
        print('Stopped. Completed games preserved.')
    except Exception as exc:
        message = f'{time.ctime()} game {len(scores)+1} ({context}): {type(exc).__name__}: {exc}'
        with (folder / 'errors.log').open('a') as log:
            print(message, file=log)
        print(message)
    finally:
        summary = f'{folder}\n{header}\n{TB_NOTE}\n{paired_summary(scores)}\n'
        print(summary)
        atomic_write(folder / 'results.txt', summary)
        with open(RESULTS_FILE, 'a') as f:
            print(summary, file=f)
    return len(scores) == total


def main():
    parser = argparse.ArgumentParser(description='Paired Chess1 matches (candidate is B)')
    parser.add_argument('matches', nargs='*', help='A B [pairs [seconds [hash]]] or list / overnight')
    parser.add_argument('-l', '--list', action='store_true')
    parser.add_argument('--nodes', type=int, help='fixed nodes per move instead of seconds')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hash', type=int, help='MB per engine; 0 keeps engine defaults')
    parser.add_argument('--resume', type=Path, help='restore a saved match, including limits and openings')
    parser.add_argument('--book-plies', type=int, default=BOOK_PLIES, help='maximum depth (exact in unique mode)')
    parser.add_argument('--unique-positions', action='store_true', help='uniform exact-depth Polyglot endpoints')
    parser.add_argument('--exclude-openings', type=Path, action='append', default=[],
                        help='exclude SPSA config.json or match.json endpoints (repeatable)')
    parser.add_argument('--opening-report', action='store_true', help='report unique pool without engines')
    opts = parser.parse_intermixed_args()
    if opts.book_plies < 2:
        parser.error('book depth must be at least two plies')
    if opts.exclude_openings and not (opts.unique_positions or opts.opening_report):
        parser.error('--exclude-openings requires --unique-positions or --opening-report')
    if opts.opening_report:
        if opts.matches or opts.resume or opts.list:
            parser.error('opening report runs without a match, resume or list')
        position_pool(opts.book_plies, opts.exclude_openings)
        return True
    if opts.list:
        list_engines()
        return True
    if opts.resume:
        if len(sys.argv) != 3 or opts.matches:
            parser.error('use --resume DIRECTORY alone')
        return run_match(opts.resume.resolve())
    specs = parse_args(opts.matches, opts)
    if opts.threads < 1 or (opts.nodes is not None and opts.nodes < 1) or (opts.hash or 0) < 0:
        parser.error('threads and nodes must be positive; hash cannot be negative')
    for spec in specs:
        if not run_match(new_match(spec, opts)):
            return False
    return True


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
