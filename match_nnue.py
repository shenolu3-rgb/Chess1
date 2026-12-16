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
import subprocess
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
MAX_PLIES = 400                             # hard cap on game length. At the cap the game is NOT simply a draw:
MOVE_LIMIT_LOOKBACK = 10                    #   the last 10 plies' scores decide it - if their average is at least
MOVE_LIMIT_WIN_CP = 200                     #   +/-2.00 for one side that side wins, otherwise it is a draw

# The plan started by "python match_nnue.py overnight": (first engine, second engine, openings, seconds per move)
# Names can be written with or without the "engine_" prefix. Edit this list when you want a different plan.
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


def start_engine(name, cwd, hash_mb=None):
    path = ENGINES[name]
    # The engine's own start-up messages (which network it loaded) go to a file so they can be shown.
    err_path = os.path.join(cwd, name + ".stderr")
    with open(err_path, "ab") as err_file:
        eng = chess.engine.SimpleEngine.popen_uci(path, cwd=cwd, stderr=err_file)
    try:
        with open(err_path, errors="replace") as f:
            lines = [ln.strip() for ln in f if "NNUE" in ln]
        print(f"  {name}: {lines[0] if lines else 'no NNUE message at start-up'}")
    except OSError:
        pass
    net = NET_OVERRIDES.get(name)
    if net:
        if "EvalFile" not in eng.options:
            eng.quit()
            sys.exit(f"ERROR: {name} has no EvalFile option, so NET_OVERRIDES cannot be used for it.")
        eng.configure({"EvalFile": net})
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


def start_engines(name_a, name_b, hash_mb=None):
    check_files([name_a, name_b])
    # Both engines run in an empty folder: they cannot read their own book.bin, so every game depends only
    # on evaluation + search (the opening lines are chosen by this script instead).
    cwd = tempfile.mkdtemp(prefix="nnue_match_")
    ea = start_engine(name_a, cwd, hash_mb)
    try:
        eb = start_engine(name_b, cwd, hash_mb)
    except BaseException:
        ea.quit()
        raise

    print("Checking that every engine really uses its network:")
    ok_a, ok_b = verify_nnue_is_active(ea, name_a), verify_nnue_is_active(eb, name_b)
    if not (ok_a and ok_b):
        ea.quit(); eb.quit()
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


def decide_at_move_limit(white_scores):
    """Game reached MAX_PLIES: give the win to the side the engines clearly thought was ahead, else draw."""
    recent = [x for x in white_scores[-MOVE_LIMIT_LOOKBACK:] if x is not None]
    if len(recent) >= MOVE_LIMIT_LOOKBACK // 2:
        avg = sum(recent) / len(recent)
        if avg >= MOVE_LIMIT_WIN_CP:
            return "1-0", f"move limit, White clearly ahead (avg {avg / 100:+.2f})"
        if avg <= -MOVE_LIMIT_WIN_CP:
            return "0-1", f"move limit, Black clearly ahead (avg {avg / 100:+.2f})"
    return "1/2-1/2", "move limit, no clear winner"


def play_game(white, black, opening_moves, game_id):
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
            verdict = decide_at_move_limit(white_scores)
            return board, verdict[0], verdict[1]

        engine = white if board.turn == chess.WHITE else black
        res = engine.play(board, chess.engine.Limit(time=TIME_PER_MOVE), game=game_id, info=chess.engine.INFO_SCORE)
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
    return None if s <= 0 or s >= 1 else -400 * math.log10(1 / s - 1)


def summarize(name_a, name_b, w, d, l):
    """w, d, l are wins / draws / losses of engine B. Printed and appended to RESULTS_FILE."""
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _summarize(name_a, name_b, w, d, l)
    text = buf.getvalue()
    print(text, end="")
    try:
        with open(RESULTS_FILE, "a") as f:
            f.write(text)
    except OSError:
        pass


def _summarize(name_a, name_b, w, d, l):
    n = w + d + l
    if n == 0:
        print("No games finished.")
        return
    s = (w + 0.5 * d) / n
    print(f"\n{name_b} vs {name_a}: +{w} ={d} -{l}   score {100 * s:.1f}% for {name_b}   ({n} games)")
    elo = elo_from_score(s)
    if elo is None:
        print("Elo difference: not defined (score is 0% or 100%).")
    else:
        var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * s ** 2) / n
        se = math.sqrt(var / n)
        lo, hi = elo_from_score(s - 1.96 * se), elo_from_score(s + 1.96 * se)
        if lo is not None and hi is not None:
            print(f"Estimated Elo difference ({name_b} minus {name_a}): {round(elo):+d}   (95% range {round(lo):+d} to {round(hi):+d})")
        else:
            print(f"Estimated Elo difference ({name_b} minus {name_a}): {round(elo):+d}   (too few games for an error range)")
    if TB_NOTE:
        print(TB_NOTE)
    if w + l > 0:
        los = 0.5 * (1 + math.erf((w - l) / math.sqrt(2 * (w + l))))
        print(f"Likelihood that {name_b} is really stronger than {name_a}: {100 * los:.0f}%")
    if n < 100:
        print("Note: with fewer than ~100 games the result is only a rough hint.")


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
    if pairs < 1 or secs <= 0:
        sys.exit("Openings must be at least 1 and seconds per move above 0.")
    if hash_mb is not None and hash_mb < 1:
        hash_mb = None
    if hash_mb is not None and hash_mb > 1024:
        print(f"WARNING: Hash {hash_mb} MB is a lot. On Android a too-large Hash can make the system kill every "
              f"running app. Check free memory first.")
    return (name_a, name_b, pairs, secs, hash_mb)


def parse_args():
    """Returns a list of matches: [(engine A, engine B, openings, seconds per move, hash MB or None), ...]."""
    args = sys.argv[1:]
    if args and args[0] in ("list", "-l", "--list"):
        list_engines(); sys.exit(0)
    if len(ENGINES) < 2:
        list_engines()
        sys.exit("Need at least two engines to play a match.")
    if args and args[0] == "overnight":
        return [check_spec(*m) for m in OVERNIGHT]
    if len(args) >= 2:
        matches, seg = [], []
        for tok in args + ["+"]:
            if tok != "+":
                seg.append(tok); continue
            if len(seg) < 2:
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
    secs = ask_number("Seconds per move", TIME_PER_MOVE, float)
    hash_mb = ask_hash(DEFAULT_HASH_MB)
    return [check_spec(name_a, name_b, pairs, secs, hash_mb)]


def safe_quit(engine):
    try:
        engine.quit()
    except Exception:
        pass


def run_match(name_a, name_b, pairs, secs, hash_mb=None):
    """Plays one match. Returns True if it finished, False if the user pressed Ctrl+C."""
    global TIME_PER_MOVE
    TIME_PER_MOVE = secs
    pgn_output = f"match_{name_a}_vs_{name_b}.pgn"
    hash_text = f"Hash {hash_mb} MB" if hash_mb else "default Hash"
    print(f"\n=== Match: {name_b} vs {name_a}   |   {pairs} openings x 2 = {pairs * 2} games   |   {secs} s per move   |   {hash_text} ===")

    openings = get_openings(pairs, BOOK_PLIES)
    if not openings:
        print("ERROR: no opening lines available - match skipped.")
        return True

    engines = list(start_engines(name_a, name_b, hash_mb))       # [A, B]; replaced if an engine has to be restarted
    w = d = l = skipped = 0                             # results of engine B
    game_num = 0
    total_games = len(openings) * 2
    started = time.time()
    finished = True

    try:
        with open(pgn_output, "w") as pgn_file:
            for pair_idx, opening in enumerate(openings, start=1):
                for swap in range(2):
                    game_num += 1
                    b_white = (swap == 1)                       # colours swap inside each pair
                    w_name, b_name = (name_b, name_a) if b_white else (name_a, name_b)

                    outcome = None
                    for attempt in (1, 2):                      # one retry if an engine crashes or hangs
                        white, black = (engines[1], engines[0]) if b_white else (engines[0], engines[1])
                        try:
                            outcome = play_game(white, black, opening, game_num)
                            break
                        except KeyboardInterrupt:
                            raise
                        except Exception as exc:
                            print(f"  Game {game_num}: engine problem ({type(exc).__name__}: {exc}); restarting both engines"
                                  + (" and replaying the game" if attempt == 1 else ""))
                            for e in engines:
                                safe_quit(e)
                            try:
                                engines = list(start_engines(name_a, name_b, hash_mb))
                            except BaseException as exc2:
                                if isinstance(exc2, KeyboardInterrupt):
                                    raise
                                print(f"  Could not restart the engines ({exc2}); ending this match.")
                                raise RuntimeError("engines could not be restarted")
                    if outcome is None:
                        skipped += 1
                        print(f"Game {game_num}/{total_games}: skipped after two engine failures")
                        continue
                    board, result, reason = outcome

                    if result == "1/2-1/2":
                        d += 1
                    elif (result == "1-0") == b_white:
                        w += 1
                    else:
                        l += 1

                    game = chess.pgn.Game.from_board(board)
                    game.headers["Event"] = f"{name_b} vs {name_a} (book pairs)"
                    game.headers["Round"] = f"{pair_idx}.{swap + 1}"
                    game.headers["White"] = w_name
                    game.headers["Black"] = b_name
                    game.headers["Result"] = result
                    game.headers["Termination"] = reason
                    game.headers["TimeControl"] = f"{secs}/move"
                    print(game, file=pgn_file, end="\n\n")
                    pgn_file.flush()

                    mins = (time.time() - started) / 60
                    left = mins / game_num * (total_games - game_num)
                    print(f"Game {game_num}/{total_games} {w_name} vs {b_name}: {result} ({reason}) | "
                          f"{name_b}: +{w} ={d} -{l} | {mins:.1f} min, ~{left:.0f} min left")
    except KeyboardInterrupt:
        print("\nStopped by user - showing the games finished so far.")
        finished = False
    except RuntimeError as exc:
        print(f"\nMatch ended early: {exc}")
    finally:
        for e in engines:
            safe_quit(e)
        header = f"[{time.strftime('%Y-%m-%d %H:%M')}] {pairs} openings, {secs} s per move, {hash_text}" + \
                 (f", {skipped} game(s) skipped" if skipped else "") + ("" if finished else " (STOPPED EARLY)")
        with open(RESULTS_FILE, "a") as f:
            f.write("\n" + header + "\n")
        summarize(name_a, name_b, w, d, l)
        print(f"Games saved in {pgn_output}")
    return finished


def main():
    matches = parse_args()
    if len(matches) > 1:
        print("Matches that will be played one after the other:")
        for i, (a, b, p, t, h) in enumerate(matches, start=1):
            print(f"  {i}. {b} vs {a}: {p * 2} games, {t} s per move, " + (f"Hash {h} MB" if h else "default Hash"))
    for i, (a, b, p, t, h) in enumerate(matches, start=1):
        if len(matches) > 1:
            print(f"\n##### Match {i} of {len(matches)} #####")
        if not run_match(a, b, p, t, h):
            print("Queue stopped by user.")
            break
    if len(matches) > 1:
        print(f"\nAll results are also in {RESULTS_FILE}")


if __name__ == "__main__":
    main()
