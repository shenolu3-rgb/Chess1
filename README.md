# Chess1 — single-file C++ chess engine

A complete chess engine in one translation unit (`chess_engine_nnue.cpp`, ~3.2k lines): bitboard
move generation, UCI interface, Polyglot book support, optional Syzygy tablebases, and a
**NNUE** evaluator (an incremental 768→1600→1 network, plus the original 768→512→1 format as a
fallback). It also has a classical PeSTO-based evaluation used when no network is present.

## Build

```bash
make                # -O3, portable (SSE2 is baseline on x86-64; NEON on ARM)
make NATIVE=1       # -march=native: fastest on this machine, not portable
make syzygy         # with Syzygy tablebase support (needs Fathom's tbprobe.c/.h, tbchess.c, ...)
```

That is `g++ -O3 -std=c++17 -pthread -Wall -Wextra`. The engine builds warning-free and runs
clean under `-fsanitize=address,undefined`.

> **Keeping the network and book next to the binary.** `nn-6abd563d6cfa.nnue` (the default),
> `renegade-net-36.bin` (the fallback) and `book.bin` are looked up in the executable's directory
> first, then in the working directory. Use `setoption name EvalFile value <path>` to load a
> different network.

On Windows, also link with `/STACK:8388608` — the search needs up to ~0.9 MB of stack and
MSVC's `std::thread` defaults to 1 MB.

## Run

```bash
./engine            # interactive: pick a colour and a think time, type moves as e2e4 / e7e8q
./engine uci        # UCI mode
```

It loads `nn-6abd563d6cfa.nnue` if that file is next to the binary, otherwise `renegade-net-36.bin`.
The Stockfish net is not tracked in git (138 MB): build it once with

```bash
./tools/join_sf19_net.sh          # writes nn-6abd563d6cfa.nnue next to the engine, verifies sha256
```

Without either file it falls back to the classical evaluator and says so on stderr.

## Verification

The engine ships its own test modes — these are the regression gate, not just samples:

```bash
make test
./engine nnuecheck renegade-net-36.bin 2   # every make/unmake/null-move in the tree: incremental
                                           # accumulators must equal a from-scratch recompute,
                                           # and the perft(3) counts must match
./engine nnuelazy  renegade-net-36.bin     # 300k random make/unmake/null/eval operations in lazy mode
./engine bench 12                          # fixed node count: 1,701,730 (must not change)
./engine nnuetest  <net> <vectors.txt>     # compare against reference evaluations
./engine bench 12 <net>                    # the same bench with another network (2075458 with the SF19 net)
./engine nnuecheck <sf19-net> 3            # the same accumulator check, on a Stockfish 19 network
./engine sf19eval <sf19-net> <fen...>      # Stockfish's own internal-unit value for a position
./engine sf19speed <sf19-net>              # cost of one evaluation vs one make/unmake
./engine randfen 200 8 7 > /tmp/opens.txt  # random positions, for a match that is not 4 games
```

Two network families are supported: Stockfish 19's own container (`*.nnue`, the default when the
file is present) and the shipped Renegade network (the fallback). The Stockfish family is the stronger
evaluator at a fixed node budget (about +81 Elo at 3000 nodes/move) but needs 2.5x the time per node,
so at *equal time* the two are level: 400 self-play games at 30 ms/move gave 49.2% for the Stockfish
net (-5.2 Elo, 95% CI -18.2..+7.7). It is the default anyway, because it is the stronger evaluator per
node and therefore the one that gains from the node-rate work. Both are
single-threaded by default;
`setoption name Threads value N` starts N-1 helpers that share the transposition table. Loading a Stockfish network never
changes the default: `setoption name EvalFile value <file>` or `bench 12 <file>` selects it.
`sf19eval` prints the value in Stockfish's internal units, which is the number
`tools/sf19_ref.cpp` and the Stockfish oracle both report, so the port can be checked bit for bit.

`perft` is available in interactive mode (start-position self-test) and is correct on all the
standard suites: startpos d6 = 119,060,324, Kiwipete d5 = 193,690,690, position 3 d6 = 11,030,083,
position 4 d5 = 15,833,292, position 5 d5 = 89,941,194, position 6 d5 = 164,075,551.

**Build flags change nothing but speed** — `bench` produces identical node counts at `-O2` and
`-O3`, which makes it a useful check that a change is purely a performance one.

## Tools

Two small scripts turn "this feels stronger" into a measurement. Both speak UCI, so they work with
any build (and with other engines).

```bash
# is it faster? fixed depth on 7 positions, seconds per run
python3 tools/timedepth.py ./engine
python3 tools/timedepth.py ./engine --compare tools/baseline-depth12.json

# is it stronger? self-play with Elo + 95% CI + an SPRT verdict
python3 tools/match.py --a ./engine_new --b ./engine_old --games 2000 --movetime 100 \
    --openings tools/openings.txt --sprt

# sanity check: a build against itself should land near 50%
python3 tools/match.py --a ./engine --b ./engine --games 20 --movetime 50 \
    --openings tools/openings.txt --workers 2
```

`tools/match.py` alternates colours over a set of opening positions, reports W/D/L and Elo with a
confidence interval, and can stop early on an SPRT verdict. Games end on checkmate/stalemate, on the
ply cap, or by adjudication once one side holds a large score for several consecutive plies (needed
because self-play otherwise drowns in drawn 300-ply games). An engine that plays an illegal move,
crashes, or stops answering loses the game and the match exits non-zero, so bugs surface instead of
silently skewing the score. Use several openings — from one position every game is the same game.

`tools/openings.txt` holds a dozen quiet opening FENs; `tools/baseline-depth12.json` is a saved
`timedepth` baseline for the comparison mode.

```bash
make probe && ./evalprobe          # static evaluation of positions with known material
```

`tools/sfnet_inspect.py <net.nnue>` validates a Stockfish network file (container, architecture
hash, exact byte accounting) before any porting work; `docs/sf-nnue-port.md` is the extracted spec
for supporting Stockfish's evaluator, and `tools/get_sf_source.sh` fetches the Stockfish source that
would serve as the verification oracle.

`evalprobe` prints the raw network evaluation next to the real material balance, which is how you
check that a centipawn means what the search's margins assume. On the current net and calibration a
pawn edge reads +131 and a queen edge reads +564, while a lone rook in a bare ending reads +150 —
reading the cp scale as linear is a mistake, see `REVIEW.md` §5.4.

**Note on what a result means:** identical `bench` node counts prove a change is speed-only; they
say nothing about strength. Only a match decides strength, and at ±2 % resolution you need hundreds
of games.

## UCI options

| option | default | notes |
|---|---|---|
| `Hash` | 96 | MB, rounded down to a power-of-two entry count |
| `Ponder` | false | pondering is driven by `go ponder` / `ponderhit` |
| `UseNNUE` | true | false = classical evaluation |
| `EvalFile` | `nn-6abd563d6cfa.nnue` | any supported network file; falls back to `renegade-net-36.bin` |
| `SyzygyPath` | — | only present in `make syzygy` builds |

`info` lines carry `depth seldepth score nodes nps hashfull time pv`, with a PV reconstructed from
the transposition table (every move validated for legality before it is printed).

## Credits

* The evaluation network `renegade-net-36.bin` comes from
  [Renegade](https://github.com/pkrisz99/Renegade) by Krisztián Peőcz, MIT licensed — see
  `LICENSE-Renegade.txt`. The 768→1600→1 layout and feature indexing used here are derived from it.
* The classical evaluator uses the PeSTO piece-square tables.
* Polyglot book hashing and the Syzygy glue follow the usual public references (Fathom for TBs).

## Notes

* `Hash` is allocated lazily on the first search; `ucinewgame` clears it without reallocating.
* A `position fen ...` command that fails to parse leaves the previous position untouched and
  prints `info string invalid FEN` (matching the usual UCI behaviour).
* The NNUE output layer uses an AVX2 kernel when the CPU has AVX2, selected at runtime with a
  `target("avx2")` function — so `make` (no `-march=native`) still gets it on capable hardware,
  and the binary keeps running on machines without it. It is worth ~10 % NPS here (~12 % together
  with the bitboard bucket/phase change made in the same commit).
* See `REVIEW.md` for the code review, and §5 there for the measured plan to make the engine
  stronger (what to change, in what order, and how to prove each step).
