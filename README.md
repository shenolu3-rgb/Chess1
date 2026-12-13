# Chess1

Build with GCC and GNU Make (for the current CPU, Syzygy enabled):

```sh
make
./engine
```

Type `uci` for the engine protocol or `play` for interactive play. Keep both
`nn-6abd563d6cfa.part_aa` and `.part_ab` together next to the executable or in
its working directory. The engine reads them directly, without writing a
combined network. A joined `nn-6abd563d6cfa.nnue` in the same location takes
precedence. Check for `NNUE active` in the response to `uci`.

On Windows with MinGW-w64, run `mingw32-make CC=gcc CXX=g++` in the
repository folder and use `engine.exe`. If building manually, compile the C
probe separately and link it with the C++ engine:

```sh
gcc -std=gnu11 -O3 -march=native -pthread -Ithird_party/fathom -DTB_NO_HELPER_API -c third_party/fathom/tbprobe.c -o tbprobe.o
g++ -std=c++17 -O3 -march=native -pthread -Ithird_party/fathom -DTB_NO_HELPER_API -DUSE_SYZYGY chess_engine_nnueSF.cpp tbprobe.o -o engine
```

Compiling just `chess_engine_nnueSF.cpp` still builds a standalone engine
**without** Syzygy. The default Makefile uses the bundled, unmodified
[Fathom sources](https://github.com/jdart1/Fathom/tree/c9c6fef0dddc05d2e242c183acf5833149ab676d/src)
([MIT license](third_party/fathom/LICENSE)); no external library installation is needed.

## V8 performance and compatibility

The Stockfish-compatible NNUE path updates threats from changed squares and
pieces that can see them, and pawn pairs only when an endpoint changes. Full
refreshes use the existing piece bitboards. On AArch64, NEON batches accumulator
updates and skips zero activation groups in the first dense layer. The weights
are rearranged in memory only; both the joined and split files are unchanged.
The baseline ARM build does not require the optional dot-product extension.
Use `ARCH=""` with Clang for a portable Termux build. Only target a specific
instruction set if the device supports it.

For a performance comparison, alternate the old and new binaries on the same
machine with `bench 11`. Compare nodes per second **and** total nodes: the
quiescence cache fix can change the tree compared with V7. See the
[V8 measurements](SEARCH_RESULTS.md#v8-vs-v7) for separate comparisons.

## Using local Syzygy endgames

1. Leave the **extracted** `.rtbw` (win/draw/loss) and `.rtbz` (distance to
   zeroing move) files on your computer. No uploads are needed. Use trusted
   files and include the smaller piece counts too.
2. In your chess GUI's engine settings, select **SyzygyPath** and enter the
   directory containing the files, **not** a filename. Spaces are fine; do
   not add quotation marks in the GUI. Subfolders aren't scanned: list all
   directories, separated by `;` on Windows or `:` on Linux/macOS.
3. Keep the defaults below for 3–5 pieces. To verify the setup directly,
   start `./engine` (Windows: `engine.exe`) and enter these lines, replacing
   the sample path with your own:

```text
uci
setoption name SyzygyPath value C:\Users\YourName\Downloads\Syzygy
isready
position fen 8/7P/3k1K2/8/8/8/8/8 w - - 1 98
go movetime 1000
```

Look for `Syzygy: detected up to 5 pieces`, `Syzygy root DTZ`, a positive `tbhits` count
and `bestmove h7h8q`. The detected maximum does not guarantee every file is
present. For a persistent default (also for `play`), set the environment variable
`SYZYGY_PATH` before starting Chess1. UCI settings override it for that session.
Use `setoption name SyzygyPath value <empty>` to unload the tables.

| UCI option | Default | Meaning |
| --- | --- | --- |
| SyzygyPath | `<empty>` | Directory or list of directories. |
| SyzygyProbeLimit | 5 | Maximum total pieces including both kings (0–7; 0 disables probes). |
| SyzygyProbeDepth | 1 | Minimum remaining search depth for WDL probes (0–64; 0 includes quiescence). Does not limit root probes. |
| Syzygy50MoveRule | true | Use the halfmove clock for tablebase results. False is for theoretical analysis, not competitive play. |

At the root the engine ranks legal moves, including any `searchmoves` restriction,
by outcome. For DTZ wins it checks for forced mates among winning moves, including
quiet moves and sacrifices. It verifies all legal replies before reporting mate.
The proof search is limited to six moves to mate (11 plies), 1,536 nodes and
one eighth of the planned time (up to 750 ms), subject to tighter UCI limits.
If no mate is proven it falls back to shortest winning DTZ. In losses it prefers
longer resistance. This does **not** require DTM files or guarantee shortest mate.

The UCI values `cp 20000` and `cp -20000` mark a
probed win and loss, not a literal material evaluation. `tbhits` counts successful
root, conversion and in-search probes, not files read. The non-thread-safe root
probe runs before helpers start. Workers use WDL to recognize transitions into
covered endings. With only WDL and a fresh clock, the engine can filter root moves
and search ties; with a running clock it needs DTZ for a rule-aware root result.
Missing coverage and castling rights fall back to normal search.

## Tactical search

Late move reductions still apply to most late quiet moves. At the root, a pawn
attacking a minor or major piece, a minor attacking a rook or queen, or a rook
attacking a queen gets an unreduced trial. This changes depth, not evaluation.
At the first quiescence ply, checking captures survive delta and exchange
pruning. Deeper quiescence reverts to ordinary pruning; in-check evasions and
promotions remain protected. Depth-zero cache bounds distinguish these two
policies; static evaluations and move hints remain reusable across them.
Exchange evaluation checks slider pins with the
updated occupancy after each hypothetical recapture.

## Search diagnostics

To see why a specific candidate was or was not re-searched, use a fixed depth
or node budget and a fresh game. Unlike `searchmoves`, `TraceMove` only filters
output. It does not restrict candidates. For example, trace ...Ne5 in BK.10:

```text
setoption name SearchDiagnostics value true
setoption name TraceMove value c6e5
ucinewgame
position fen 3rr1k1/pp3pp1/1qn2np1/8/3p4/PP1R1P2/2P1NQPP/R1B3K1 b - - 0 1
go depth 11
```

`info string trace` records completed root attempts: legal order, alpha/beta
window, reduction in plies, initial score, whether a reduced move got a
full-depth recheck, resulting score and main-thread subtree nodes. There can
be multiple attempts at one depth (aspiration retries). Scores outside the
window can be bounds, **not** exact evaluations. Use `setoption name TraceMove value <empty>`
to trace all root moves. `info string main` summarizes
main-thread search including quiescence nodes, pruned and rescued checking
captures, mate-window cutoffs, main-search TT hits, move-loop beta cutoffs
and first-move cutoffs, reductions and re-searches. Direct book and Syzygy
returns bypass normal search. Disable with `setoption name SearchDiagnostics
value false` for timed games; output costs time.

## Regression checks

From the repository root, with both parts available:

```sh
python3 tests/regression.py ./engine
# Optional: requires real 3–4 piece files; also checks KQQQvK and KQRBvK if available.
python3 tests/syzygy.py ./engine /path/to/syzygy
g++ -std=c++17 -O2 -pthread tests/search.cpp -o /tmp/chess1-search-test
/tmp/chess1-search-test nn-6abd563d6cfa.nnue
./engine nnuelazy nn-6abd563d6cfa.nnue
./engine nnuecheck nn-6abd563d6cfa.nnue 3
./engine bench 9
```

`tests/regression.py` exercises the UCI process and checks resident memory
on Linux. Set `SANITIZER=1` to skip only the RSS threshold under a sanitizer.
The C++ test covers eval-only transposition entries, stalemate at a stand-pat
cutoff, pin-aware exchanges, checking captures, mate windows, move-picker
completeness, all blocker subsets on sliding rays and concurrent writers to the
same table slot. Passing the project network also checks the exact WAC.012
NNUE value and quiescence scores with both cache warm-up orders.

## Comparing revisions
See [Search experiments](SEARCH_RESULTS.md) for the ablation and paired game results.

`tests/match.py` needs the Python `chess` package and an opening file such as
[`popularpos_lichess.epd`](https://github.com/official-stockfish/books/blob/master/popularpos_lichess.epd.zip)
(unzip first). Give both builds the same network. For older versions that
require a joined file, place it next to the baseline binary, outside Git:

```sh
cat nn-6abd563d6cfa.part_aa nn-6abd563d6cfa.part_ab > /tmp/nn-6abd563d6cfa.nnue
python3 tests/match.py /tmp/baseline ./engine popularpos_lichess.epd --pairs 100 --nodes 1500
python3 tests/match.py /tmp/baseline ./engine popularpos_lichess.epd --offset 100 --pairs 50
python3 tests/match.py /tmp/baseline ./engine popularpos_lichess.epd --pairs 150 --movetime 100 --jobs 2
```

Each opening is played twice with colours reversed, one thread and 16 MiB
requested hash per engine. The default clock is 1 second + 5 ms/move, including
position replay and UCI overhead. Use `--jobs 2` for two simultaneous pairs if
two CPUs are available. A result is adjudicated after ply 40 if both engines
score the same side ahead by over 650 cp for eight consecutive plies. Draws
include claimable threefold/50-move positions and a 280-ply cap. These short
matches are regression screens, not an absolute Elo rating or proof of parity.

`--movetime 100` requests 100 ms on **each move**, without clock flags or
increment. For search-only comparisons, unset `SYZYGY_PATH` and remove any
`book.bin` from the working and binary directories. The relative Elo estimate
uses mean score and a normal-approximation interval across opening pairs.

For fixed-node and fixed-time reference move comparisons, supply a standard
EPD with `bm` answers such as [Bratko-Kopec](https://github.com/niklasf/python-chess/blob/main/examples/bratko_kopec/bratko-kopec.epd):

```sh
python3 tests/quality.py /tmp/baseline ./engine bratko-kopec.epd --repeats 5
python3 tests/quality.py /tmp/baseline ./engine wacnew.epd --nodes 5000 --repeats 1
```

Use [Win at Chess](https://github.com/jdart1/arasan-chess/blob/master/tests/wacnew.epd) for the second command.
The runner uses `python-chess`, alternates engine order, clears history/hash per
position and runs one engine at a time. Timed repeats measure timing variability,
not independent puzzles. Reference move agreement is not a strength rating.
