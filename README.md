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
