# Chess1
## Patch 1.5: paired matches in Termux

Keep the executables and NNUE in Termux home, not Android shared storage.
With `chess_engine_nnueSF.cpp`, `match_nnue.py`, `Makefile` and `fathom/`
(the Fathom source directory containing `tbprobe.c`) in the current folder:

```sh
make clean && make CC=clang CXX=clang++ FATHOM=fathom ARCH="" && mv engine engine_v15
python -m pip install chess
./engine_v15 bench 12
printf 'position startpos\nperft 5\nquit\n' | ./engine_v15 uci
python match_nnue.py list
python match_nnue.py engine_v1 engine_v15 5 --nodes 5000 --threads 1 --hash 64 --seed 42
python match_nnue.py engine_v1 engine_v15 5 0.1 --threads 1 --hash 64 --seed 42
```

The examples play five openings twice, swapping colors. The first uses 5,000 nodes
per move; the second uses 0.1 seconds per move (not a game clock). Running without
arguments prompts interactively. `--nodes` overrides positional seconds. The script
samples `book.bin` for openings, but disables `OwnBook` for play. For older Chess1
binaries with a neighboring book it runs a temporary executable copy with symlinks
to the networks. Normal engine use defaults to `OwnBook=true`. UCI `perft` skips
NNUE bookkeeping; use `nnuecheck` and `nnuelazy` to test the evaluator.

Each run prints a unique directory and a `python match_nnue.py --resume DIRECTORY`
command. Use that command alone after interruption. The manifest stores actual
openings, limits, engine checksums and match settings. Keep network and tablebase
files unchanged (their contents are not hashed). Do not resume the same directory
concurrently. Keep the per-game JSON files: they are atomic checkpoints used to
reconstruct `games.pgn`. A communication failure stops the run and logs the pending
game in `errors.log`; resume replays that game. An illegal or missing move returned
by the engine is a loss. Unresolved games at 400 plies count as draws.

`results.txt` reports the second engine's score using complete pairs only. The
five bins count opening pairs scoring 0, 0.5, 1, 1.5 or 2 points. The approximate
95% Elo interval uses the sample variance of pair scores, not individual games.
It is not an SPRT or a reliable strength claim for small samples.

## Patch 2A: search diagnostics

`./engine searchprofile 12` (or `14`) includes the previous eight-position summary
and extra counters. With nn-6abd563d6cfa the reference totals are 1,897,259 and
5,416,587 nodes. Use ordinary `bench` for speed, not the instrumented search.

- Generated counts pseudo-legal main move-loop entries; searched counts moves
  actually searched, not retries. History samples are taken at the quiet pruning
  gate before legality and late pruning. Histogram lower edges are inclusive.
  Threshold columns are overlapping what-if counts on the unchanged tree, not
  predictions of nodes saved. The 3500 column is the actual threshold.
- Reverse futility shows early returns / eligible nodes by effective depth.
- LMR candidates include reductions clamped to zero. The remaining tables count
  only positive reductions. R is plies reduced, D is local depth after IIR,
  move number is the search's legalCount (including late-pruned moves).
  Stored-PV is the TT flag before combining with the current PV status.
  Confirmed means the full-depth null-window retry still beat alpha. Final-beta
  and PV-in-window are outcomes after any subsequent full-window search.
  These counters cannot detect missed improvements that never triggered a retry.

`rootprofile DEPTH [startpos | "FEN"] [moves UCI ...]` starts a fresh one-thread
search without book or tablebases. Each aspiration attempt lists child node counts
(including re-searches), share of that attempt's child nodes, quiet main history
(zero for non-quiets), initial reduction and internal score bound relative to the
move's search window. Upper bounds may be reduced-depth results, not exact scores.
Move replay restores repetition history, not previous searches' TT or heuristics.

Example: pair 70 before White's 16th move:

```sh
./engine rootprofile 10 startpos moves e2e4 g7g6 d2d4 f8g7 b1c3 d7d6 c1e3 a7a6 h2h3 g8f6 g2g4 f6d7 d1d2 c7c5 g1f3 b8c6 d4d5 c6e5 f3e5 g7e5 f2f4 e5g7 e4e5 b7b5 e5e6 d7b6 f4f5 f7e6 d5e6 b5b4
```

### V2T: optional LMR tuning build

From Termux home with the updated C++ source and existing Fathom Makefile:

```sh
make -B -f fathom/Makefile CC=clang CXX=clang++ FATHOM=fathom ARCH="" CXXFLAGS="-O3 -DCHESS1_TUNE" && mv engine engine_tune
printf 'uci\nquit\n' | ./engine_tune | grep '^option name Lmr'
./engine_tune bench 12             # 2647762 nodes
./engine_tune searchprofile 14     # 7110758 nodes
```

Only this build exposes four UCI spin options, each 0–2048, default 1024 (one ply).
LmrPvProtection and LmrKillerProtection (including countermoves) subtract from quiet
reductions; LmrCutNode and LmrNotImproving add to them. Example:
`setoption name LmrPvProtection value 896`. Invalid values leave the setting unchanged.
Changes invalidate cached bounds and history; options persist across `ucinewgame`.
Set options between searches, issue `ucinewgame` before each game and wait for
`readyok` after `isready`. Command-line benchmarks start fresh with defaults.
Use `make -B` without the tuning flag for a normal constant-coefficient build.

### SPSA 1.0 (Termux/Linux)

Keep `spsa_tune.py` beside `match_nnue.py` and run from the engine directory:

```sh
python spsa_tune.py --self-test
python spsa_tune.py engine_tune --iterations 5 --seed 2001 --stop-after 2
# Use the printed --resume command to finish the remaining three pairs.
python spsa_tune.py engine_tune --group lmr --iterations 100 --nodes 5000 --threads 1 --hash 64 --seed 2002
```

One iteration is a reversed-color pair. Two persistent V2T processes use the match
manager's opening and adjudication rules. If unique lines run out they are reshuffled.
Centers start at 1024, bounded to 256–1792. Order: PV, cut, not-improving, killer.
`--scale 1` multiplies initial radii 192/192/128/192 (decay exponent .101,
minimum 48); `--step 12` sets approximate first sweep step per coordinate
(decay exponent .602, stability offset 10% of iterations). Equal pairs give zero signal.

Keep the printed directory intact: config.json freezes the schedule and environment,
and atomic pair JSON files are the checkpoints. Resume from the same working directory
with unchanged scripts, engine, network and book. Saved settings override CLI settings.
An interrupted pair restarts both games; completed pairs rebuild trajectory.csv and
summary.json without rerunning games. The summary reports minus/equal/plus pair counts,
active game seconds, final center and rounded mean over the latter half of the scheduled
run. Validate the latter separately against V2C.1 with fresh openings; this is not Elo.

### Patch 1.6: held-out starting positions

Save a copy of the prior match_nnue.py before upgrading: SPSA 1.0 fingerprints
that script and requires the original bytes at the original path for resume.

```sh
python match_nnue.py --opening-report --book-plies 12 --exclude-openings spsa_lmr_v6zv2zpj/config.json
python match_nnue.py engine_v2c1 engine_v2c2 100 --nodes 5000 --threads 1 --hash 64 --seed 3001 --book-plies 12 --unique-positions --exclude-openings spsa_lmr_v6zv2zpj/config.json
```

Default matches still use weighted lines up to eight plies. Unique mode enumerates
positive-weight book moves to exactly the requested depth, merging positions by
piece placement, turn, castling and legal en passant. It keeps one move history
per endpoint and samples uniformly without replacement within each match. It fails
rather than substituting shorter lines or reducing pair counts. Repeat
`--exclude-openings` for additional SPSA config.json or match.json files. This
excludes endpoints, not shared opening families or positions visited later in games.
Resume uses the saved move lists, not a newly sampled pool. Test with
`python -m unittest test_openings`.
