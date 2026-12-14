# Making the engine stronger — measured recommendations

Setup assumed: **Termux on ARM (AArch64), built with clang, personal use.** Numbers below were
measured on x86 with `-O2` unless stated; read them as *ratios*.

---

## 0. First, the thing that matters most for you specifically

> **Status: implemented.** The NEON/SDOT kernels below are now in `chess_engine_nnueSF.cpp`
> (`s19ApplyRowsNEON`, `s19TransformNEON`, `s19FcAllNEON` with `s19DotRowSDOT` /
> `s19DotRowNEON`, plus NEON branches in `s19RowAdd`/`s19RowSub` and the `s19RawOutput`
> dispatch). Each ARM kernel was checked bit-for-bit against its scalar twin by running the
> compiled AArch64 code under emulation (both with and without the dot-product extension).
> x86 `bench 11` is unchanged at 1,239,705 nodes. Build with `-O3 -flto`.

I checked every SIMD guard touching the Stockfish-19 network. On x86 there are AVX2 / AVX-512 /
VNNI kernels. On ARM there is exactly **one** NEON kernel for this net:

* `dotSCReLU` — used by the **old 768→512 network only**.
* `rowAdd/rowSub/rowSubAdd/rowSub2Add` — NEON versions exist for the same old network.

The entire Stockfish-19 path (`s19ApplyRows`, `s19TransformAVX2`, `s19Fc0All*`, `s19Fc1All*`)
is wrapped in `#if defined(__x86_64__) && (__GNUC__ || __clang__)` with **no `#elif __ARM_NEON`**.
On your phone, every feature row is applied by the scalar fallback:

```cpp
for (int i = 0; i < S19_L; ++i) a[i] = (int16_t)(a[i] + w[i]);   // 1024 scalar adds per row
```

and `fc0` runs as `32 × 1024` scalar multiply-adds per evaluation.

This is the single biggest lever you have, and it is pure engineering with no strength risk.
**Four kernels to write:**

1. **Row add/sub (feature transformer update), 1 KB rows.**
   Load the `int8` weights 16 at a time, widen with `vmovl_s8`, accumulate into the `int16`
   accumulator with `vaddq_s16` / `vsubq_s16`. ~64 iterations per row → ~8× faster than scalar.
   With NEON *dotprod* the widening can be folded into the multiply; for add/sub it is not
   needed.

2. **Output transform** (`s19TransformAVX2` equivalent): clamp two halves of the accumulator
   to `[0,255]`, multiply, shift right 9, pack to `uint8`. Straight NEON:
   `vmaxq_s16`/`vminq_s16`, `vmull_s16`, `vshrn_n_s32(.., 9)`, `vqmovn_u16`.

3. **`fc0`: 32 outputs × 1024 int8 inputs.** On ARMv8.2+ with `SDOT` this is
   `vdotq_s32(acc, u8x, s8x)` — the direct analogue of the AVX-VNNI kernel you already have on
   x86. Build a `target("dotprod")` function and dispatch on `getauxval(AT_HWCAP)`. Without
   `SDOT`, use `vmull_s8`/`vpadalq_s16`.

4. **`fc1`/`fc2`: 32×64 and 1×128.** Small enough that scalar is acceptable, but the same
   `SDOT` kernel with a length parameter covers all three.

Expected: this is the difference between "a phone that searches ~11 k nodes/s" and one that
searches like a small desktop. You cannot beat dedicated x86 hardware, but you can recover most
of the 5–10× that the scalar fallback is costing you. (On x86, forcing all the SF19 kernels
scalar costs ~10 % of NPS; on ARM the gap is much larger because `SDOT` exists and is unused.)

**Also check your Termux build line.** The single cheapest change on any target:

```
-O3 -flto          # measured +28 % NPS (213k → 274k) with zero code changes
```

and if clang on Termux is not already using it, `-march=native` / `-mcpu=native` so the
`SDOT` path is even compiled in.

---

## 1. Search: what is actually worth changing (with measured evidence)

I ran ablations on your tree with the network loaded. Node counts are `bench 11`;
strength is 16-game matches (standard error ≈ ±0.09, so anything inside 0.41–0.59 is noise).

| change | nodes | strength |
|---|---:|---|
| baseline | 1,239,705 | — |
| LMR base `log(d)*log(m)/2.25` → `/1.8` | 919,538 (−26 %) | — |
| LMR start at move **3** instead of 2 | 1,011,489 (−18 %) | 0.53 @ 0.1 s/move |
| drop double extension | 1,101,882 (−11 %) | — |
| drop IIR (`depth--` when no TT move) | 1,096,732 (−12 %) | — |
| drop LMR `ttPv` penalty | 1,462,915 (+18 %) | **keep it** |
| `ttKey = b.hash` + 2-way TT bucket | 1,015,168 (−18 %) | 0.50 @ 0.1 s/move |
| **all of LMR 1.8 + move-3 LMR + no double ext** | **786,902 (−36 %)** | **0.53 @ nodes / 0.38 @ 0.1 s** |

**The headline result: the aggressive package cuts 36 % of the tree and plays *worse* at equal
time.** That is the classic over-pruning signature, and it is why I am not handing you a patch.
It also tells you something useful about the current engine: its pruning bundle is already close
to the right operating point, and the node excess versus Stockfish comes from *missing
mechanisms*, not from timid constants.

### What to add, in priority order

**(a) A better TT — the one change I would make first.**
Your TT is one 32-byte entry per index with a full `uint64` key, replaced whenever the new
entry is not shallower. Measured: `ttKey = b.hash` alone is −6.7 % nodes; adding a 2-way
bucket gets to **−18 %**, and neither cost measurable time. The reason it should also *help*
strength (unlike the pruning changes): every extra hit is a saved subtree, with no extra
pruning of the current one. Concretely:

* 3 entries per 32-byte cluster, 16-bit key signature instead of `uint64` (Stockfish layout),
  replacement = keep the deepest + replace the shallowest of a stale generation.
* `ttKey` without `zRule50`: the cached eval is already scale-free (`scaleEval` is applied after
  the probe), so mixing the clock only dilutes the table. This is a *correctness-neutral*
  change — I verified the scaling order in `negamax`.
* Also add the **eval cache + TT-value-as-eval** refinement you already have to qsearch
  (currently only negamax uses `tte.eval`).

**(b) Incremental king updates for the network (the ARM-relevant one).**
82 % of your 161k refreshes are king bucket/orientation changes. Instead of rebuilding the
whole 1024-wide accumulator when the king moves:

* the perspective whose king moved needs, in the `K32H3` scheme, exactly **two psq rows**
  removed (old king square) and **two added** (new king square) if the bucket and orientation
  are unchanged;
* if the bucket or orientation changed, the psq indices of *every* piece change, so a refresh
  is genuinely required — but you can still avoid doing it twice (once per perspective) by
  batching, which `s19ApplyMove` already does.

So realistically: 82 % of refreshes are unavoidable *given the index scheme*, and the win is in
making refresh itself cheap (item 0's NEON kernels + prefetch), not in avoiding it. That
reorders the priority: **fix the kernels first, then revisit.**

**(c) SMP that actually scales.**
You measured +57 Elo from 2 threads; Stockfish gets +80–100. Your helpers all run the *same*
full-window iterative deepening and share one TT behind a global mutex on every store:

```cpp
inline unique_lock<mutex> lockTT(size_t slot) {
    unique_lock<mutex> guard(ttStripes[slot % 4096].lock, defer_lock);
    if (searchThreads > 1) guard.lock();
    return guard;
}
```

Cheap fixes: stagger helper depth (`depth - i`), let helpers skip the root-move printout (already
done), and make TT stores **lock-free** (store key with XOR verification, as Stockfish does —
`e.key ^= data` on write, verified on read). With 2–4 cores that is worth more than any
pruning constant.

**(d) Verify/search efficiency details that are actively costly.**
* `bench 11` does **1,905 singular verification searches** and **46,667 null-move searches** per
  1.24 M nodes. Each verification re-searches the same position with `excludedMove` and is
  never cached. Cache the verification result (or at least skip verification when the TT entry
  is already an exact lower bound at the right depth).
* Your `hasNonCheckMove()` heuristic (a fast "is there any legal non-checking move" test) runs
  on every node that would otherwise return 0 — good idea, keep it.

**(e) Evaluation is not where your Elo is.**
Because the port is bit-exact to Stockfish with the same network, there is **nothing to gain in
the evaluation itself** — every Elo in evaluation would have to come from a *different,
stronger network*, which means training. Your `mateDrive` handicap (500 cp for bare-king wins)
exists because the net is flat there; with 20 dark squares and SF's own net this is expected,
and the term is a reasonable patch. Leave it.

---

## 2. Concrete build flags to try on Termux, in order

```sh
# 1. what you probably have
clang++ -O2 -march=native -pthread chess_engine_nnueSF.cpp -o engine

# 2. free win
clang++ -O3 -flto -march=native -pthread chess_engine_nnueSF.cpp -o engine

# 3. check whether the dotprod/SDOT path is even enabled
clang++ -dM -E -march=native - </dev/null | grep -i dotprod
#    (if nothing, add -mcpu=native or explicitly -march=armv8.2-a+dotprod)

# 4. check the net is actually being used (you already watch for this line)
./engine uci <<< $'uci\nisready'
# expect: info string NNUE active: .../nn-6abd563d6cfa.nnue
```

---

## 3. Honest expectation

Ranked by expected Elo per hour of work, for *your* setup:

1. **NEON/SDOT kernels for the SF19 path** (item 0) — recovers most of the platform gap;
   biggest single change in playing strength on a phone.
2. **`-O3 -flto`** — 5 minutes, +28 % NPS measured.
3. **Lock-free TT + depth-staggered SMP** — the only search change with clear upside and no
   over-pruning risk.
4. **3-way TT cluster + `ttKey = b.hash`** — −18 % nodes measured, strength-neutral to
   slightly positive, cheap to implement.
5. **SPRT the pruning constants** (LMR base, move-3 LMR, double extension, IIR) — do not take
   my table as a patch; at 16 games each row is ±0.09 and the combined row *lost* at equal time.

Do **not** spend time on: the accumulator copy/restore (measured +1.8 %), the diff-buffer caps
(measured max 7 of 192), or the evaluation weights (bit-exact to Stockfish).
