# Won endings were not being converted (bare-king mate drive)

Reported from a real game on a phone build: with the Stockfish network loaded, the engine was a whole
rook up in a K+R vs K+a2 ending and shuffled its king until the position repeated three times, and in
another game it shuffled in K+Q vs K instead of mating. The same binaries with the Renegade network
happened to convert, which made it look like a network-specific bug.

It was not a network bug, and it was not a port bug. It was the engine having no way to know that a
bare king against a rook is a *win* rather than "half a rook", and no way to make progress in one.

## Diagnosis

The evaluation was the first suspect and it is clean: on this exact position and four related ones,
`sf19eval` and Stockfish's own `eval` agree to the unit, on the same `nn-6abd563d6cfa` network.

| position | this engine (internal units) | Stockfish |
|---|---|---|
| `8/8/8/8/8/1K1k4/p7/R7 b` | −3890 | −3890 |
| `8/8/8/8/8/1K1k4/8/R7 w` (K+R vs K) | 1497 | 1497 |
| `8/8/8/8/8/1K1k4/p7/R7 w` | 4826 | 4826 |
| `8/8/8/8/8/1K1k4/8/R7 b` | −1438 | −1438 |
| `7k/8/8/8/8/8/8/K5Q1 w` (K+Q vs K) | 2156 | 2156 |
| `7k/8/8/8/8/8/8/K7 w` (K vs K) | −1 | −1 |

Both engines agree that the position *with* the blockaded a2 pawn (+4826) is worth more than the
bare-king win after `Rxa2` (+1497). That is the network's opinion, not a bug, and Stockfish has the
same opinion -- it plays `Rxa2` anyway because it sees **mate in 16**.

That is the difference. In the same three-piece position, at 1 s/move:

| | depth reached | score | move |
|---|---|---|---|
| this engine, SF net | 16 | +451 cp | `a1c1` (shuffles) |
| this engine, Renegade net | 17 | +414 cp | `a1a4` |
| **Stockfish master, same net** | **35** | **mate in 16** | `a1a2` |

Given 10 s (8.4 M nodes, depth 22) this engine still scored +445 cp and still shuffled: the checkmate
in K+R vs K is 20-30 plies away and a bare-king position has no gradient in the network, so nothing in
the search ever prefers progress. K+B+N vs K behaved the same way.

## The fix: a mate-drive term for bare-king endings

`evaluate()` is now `evaluateRaw()` (untouched network evaluation) plus `mateDrive()`, which fires only
when one side has nothing but a king, the other side has mating material (a queen, a rook, or a bishop
with a second minor) **and no pawns**:

```
v = 500                            // this is a win, not half a rook
  + 60 * (3 - distance to edge)    // drive the defender's king to the edge
  + 25 * (7 - king distance)       // then walk in with the king
```

The 500 is what makes the engine prefer *transposing into* the win (`Rxa2` scores ~1000 there against
~1100 for holding the blockade), and the two gradients are what let a depth-14 search make progress
where a depth-35 search would have found the mate outright. The term is worth at most 855 cp and only
exists in this one class of position, so it cannot distort any other decision.

## What it changes

Conversions, played out at 1 s/move (engine against itself):

| ending | before | after |
|---|---|---|
| K+R vs K (kings close) | shuffled, no mate | **checkmate, 27 plies** |
| K+Q vs K | shuffled, no mate | **checkmate, 11 plies** |
| the reported game position (R vs a2) | shuffled to a threefold repetition | **checkmate, 33 plies** |
| K+B+N vs K | shuffled | still a draw after 121 plies |

K+B+N vs K needs the defender driven to the *corner of the bishop's colour*, which is a separate piece
of knowledge and is not implemented; it is rare and it fails in the same direction as before.

## Verification

* The network's own output is untouched: the six recorded invariants are still exact
  (+206 +2529 +1252 +14 +1570 −2542), and `nnuecheck <net> 2` / `3` still PASS on both nets, because
  the term lives in the search's evaluation wrapper and not in `NNUE::`.
* `make test` clean.
* `bench 12` moved by 0.1 % / 0.8 %, which is the term appearing in the endings the bench walks into:
  **1,703,464 -> 1,701,730** on the Renegade net and **2,091,486 -> 2,075,458** on the Stockfish net.
  Those two numbers are the new gate.
* 200-game match of the new build against the previous one, 30 ms/move, same net, 14 opening
  positions: **W7 D189 L4, 50.7 %, +5.2 Elo [−6.1, +16.5]** -- no regression, as expected for a term
  that only fires with a bare king on the board.
