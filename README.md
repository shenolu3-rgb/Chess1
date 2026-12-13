# Chess1

Build with GCC and C++17 (Linux, for the current CPU):

```sh
g++ -std=c++17 -O3 -march=native -pthread chess_engine_nnueSF.cpp -o engine
./engine
```

Type `uci` for the engine protocol or `play` for interactive play. Keep both
`nn-6abd563d6cfa.part_aa` and `.part_ab` together next to the executable or in
its working directory. The engine reads them directly, without writing a
combined network. A joined `nn-6abd563d6cfa.nnue` in the same location takes
precedence. Check for `NNUE active` in the response to `uci`.

## Regression checks

From the repository root, with both parts available:

```sh
python3 tests/regression.py ./engine
g++ -std=c++17 -O2 -pthread tests/search.cpp -o /tmp/chess1-search-test
/tmp/chess1-search-test
./engine nnuelazy nn-6abd563d6cfa.nnue
./engine nnuecheck nn-6abd563d6cfa.nnue 3
./engine bench 9
```

`tests/regression.py` exercises the UCI process and checks resident memory
on Linux. Set `SANITIZER=1` to skip only the RSS threshold under a sanitizer.
The C++ test covers eval-only transposition entries, stalemate at a stand-pat
cutoff and concurrent writers to the same table slot.

## Comparing revisions

`tests/match.py` needs the Python `chess` package and an opening file such as
[`popularpos_lichess.epd`](https://github.com/official-stockfish/books/blob/master/popularpos_lichess.epd.zip)
(unzip first). Give both builds the same network. For older versions that
require a joined file, place it next to the baseline binary, outside Git:

```sh
cat nn-6abd563d6cfa.part_aa nn-6abd563d6cfa.part_ab > /tmp/nn-6abd563d6cfa.nnue
python3 tests/match.py /tmp/baseline ./engine popularpos_lichess.epd --pairs 100 --nodes 1500
python3 tests/match.py /tmp/baseline ./engine popularpos_lichess.epd --offset 100 --pairs 50
```

Each opening is played twice with colours reversed, one thread and 16 MiB
requested hash per engine. The default clock is 1 second + 5 ms/move, including
position replay and UCI overhead. Use `--jobs 2` for two simultaneous pairs if
two CPUs are available. A result is adjudicated after ply 40 if both engines
score the same side ahead by over 650 cp for eight consecutive plies. Draws
include claimable threefold/50-move positions and a 280-ply cap. These short
matches are regression screens, not an absolute Elo rating or proof of parity.
