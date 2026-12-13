// White-box tests for search invariants that are not visible in UCI output.
#define main engineMain
#include "../chess_engine_nnueSF.cpp"
#undef main
#include <cassert>

int main() {
    initTables();
    initZobrist();
    ttResize(1);
    Board b{};
    assert(parseFen(b, "4k1n1/8/8/8/8/8/8/3QK1N1 w - - 0 1"));
    positionHistory = {b.hash};
    prepareSearch(60000);
    excludedMove[1] = moveStack[0] = NO_MOVE;
    // A static-only entry stores no bound. It must not suppress the same
    // reverse futility cutoff that happens on a cache miss.
    int score = negamax(b, 1, 0, 1, 1, false);
    assert(score > 1);
    storeTT(ttKey(b), -1, 0, TT_ALPHA, NO_MOVE, evaluate(b), 1);
    assert(probeTT(ttKey(b)).depth == -1);
    assert(negamax(b, 1, 0, 1, 1, false) == score);

    assert(parseFen(b, "k7/n1K5/8/8/8/8/8/R5Q1 b - - 1 1"));
    positionHistory = {b.hash};
    assert(!isInCheck(b, b.side) && !hasNonCheckMove(b));
    // Even a window far below stand pat must not hide a draw.
    assert(quiescence(b, -10001, -10000, 1) == 0);

    // Force four writers and readers onto a single slot. Each probe must
    // observe a single consistent entry even if it isn't the one just stored.
    searchThreads = 4;
    for (int i = 0; i < searchThreads; ++i) {
        workers[i].start([i] {
            uint64_t key = 1 + i * TT.size();
            for (int j = 0; j < 10000; ++j) {
                storeTT(key, 10, i, TT_EXACT, NO_MOVE, 100+i);
                const TTEntry e = probeTT(key);
                assert(e.score >= 0 && e.score < searchThreads);
                assert(e.key == 1 + e.score * TT.size() && e.eval == 100 + e.score);
            }
        });
    }
    for (int i = 0; i < searchThreads; ++i) workers[i].wait();
    cout << "PASS: static-only TT, stalemate before stand pat, concurrent TT collisions\n";
}
