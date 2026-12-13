// White-box tests for search invariants that are not visible in UCI output.
#define main engineMain
#include "../chess_engine_nnueSF.cpp"
#undef main
#include <cassert>

int main(int argc, char** argv) {
    initTables();
    initZobrist();
    // Compare the sentinel scans to a square-by-square walk on every ray,
    // including the empty and fully blocked cases.
    const int step[] = {8, -8, 1, -1, 9, 7, -7, -9};
    for (int d = 0; d < 8; ++d) for (int sq = 0; sq < 64; ++sq) {
        Bitboard ray = RAY[d][sq], occupied = 0;
        do {
            Bitboard expected = 0;
            for (int t = sq + step[d]; t >= 0 && t < 64 && (ray & sqBB(t)); t += step[d]) {
                expected |= sqBB(t);
                if (occupied & sqBB(t)) break;
            }
            assert(slideAttack(d, sq, occupied | ~ray) == expected);
            occupied = (occupied - ray) & ray;
        } while (occupied);
    }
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

    auto move = [&](const string& text) {
        vector<Move> moves;
        generateLegalMoves(b, moves);
        Move m;
        assert(parseUserMove(b, moves, text, m));
        return m;
    };
    // f7 cannot recapture Qxg6# because the bishop on e6 pins it to g8.
    assert(parseFen(b, "5rkr/5p1n/4B1p1/p5Q1/8/8/8/K7 w - - 0 2"));
    assert(seeGE(b, move("g5g6"), 0));
    positionHistory = {b.hash};
    assert(quiescence(b, -INF_SCORE, INF_SCORE, 1) == MATE_VALUE - 2);
    // Remove the pin: SEE is negative, but the checking capture still gets
    // searched. A legal recapture must refute it, not produce a false mate.
    assert(parseFen(b, "5rkr/5p1n/6p1/p5Q1/8/8/8/K7 w - - 0 2"));
    assert(!seeGE(b, move("g5g6"), 0));
    positionHistory = {b.hash};
    diagnostics = true;
    diag = {};
    assert(abs(quiescence(b, -INF_SCORE, INF_SCORE, 1)) < MATE_THRESHOLD);
    assert(diag.qChecks > 0);
    // Deeper exchange nodes should not rescue another speculative check.
    ttResize(1);
    diag = {};
    quiescence(b, -INF_SCORE, INF_SCORE, 1, 1);
    assert(!diag.qChecks && diag.qPruned > 0);
    // A warm depth-zero bound must not suppress the other policy's search.
    // Both directions matter, even if the final score happens to agree.
    for (int first : {0, 1}) {
        ttResize(1);
        quiescence(b, -INF_SCORE, INF_SCORE, 1, first);
        auto entry = probeTT(ttKey(b));
        assert(entry.depth == 0 && entry.deepQ == bool(first));
        diag = {};
        quiescence(b, -INF_SCORE, INF_SCORE, 1, 1-first);
        assert(first ? diag.qChecks > 0 : (!diag.qChecks && diag.qPruned > 0));
        diag = {};
        quiescence(b, -INF_SCORE, INF_SCORE, 1, 1-first);
        assert(diag.qNodes == 1 && !diag.qChecks && !diag.qPruned);
    }
    diagnostics = false;
    // The rook on a3 can still recapture along the a-file after Qxa2.
    assert(parseFen(b, "k7/8/8/8/8/r7/p7/RQ2K3 w - - 0 1"));
    assert(!seeGE(b, move("b1a2"), 0));

    // Quiet direct threats get a full-depth root trial. The helper takes
    // the resulting position, and must respect blockers and pawn direction.
    auto threat = [&](const char* fen, const char* text) {
        assert(parseFen(b, fen));
        Move m = move(text);
        Undo u;
        makeMove(b, m, u);
        bool result = attacksHigherPiece(b, m);
        unmakeMove(b, m, u);
        return result;
    };
    assert(threat("6k1/8/2n5/8/8/3R4/8/6K1 b - - 0 1", "c6e5"));
    assert(!threat("6k1/8/2n5/8/8/3P4/8/6K1 b - - 0 1", "c6e5"));
    assert(threat("6k1/8/8/3n4/8/4P3/8/6K1 w - - 0 1", "e3e4"));
    assert(!threat("6k1/8/8/8/3q4/8/8/1B5K w - - 0 1", "b1a2"));
    assert(threat("6k1/8/8/8/2q5/8/8/1B4K1 w - - 0 1", "b1a2"));
    assert(!threat("6k1/8/8/8/2q5/1p6/8/1B4K1 w - - 0 1", "b1a2"));
    assert(threat("6k1/8/8/8/2q5/8/8/1R4K1 w - - 0 1", "b1c1"));

    int alpha = -INF_SCORE, beta = INF_SCORE;
    assert(!mateWindow(alpha, beta, 5));
    assert(alpha == -MATE_VALUE + 5 && beta == MATE_VALUE - 6);
    alpha = MATE_VALUE - 6; beta = INF_SCORE;
    assert(mateWindow(alpha, beta, 5));
    alpha = -INF_SCORE; beta = -MATE_VALUE + 5;
    assert(mateWindow(alpha, beta, 5));

    // Every pseudo-legal move exactly once, including promotion choices,
    // en passant and castling. An unavailable hash move must not be injected.
    for (const char* fen : {"r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
                            "k7/8/8/8/8/r7/p7/RQ2K3 w - - 0 1"}) {
        assert(parseFen(b, fen));
        for (bool captures : {false, true}) {
            MoveList generated;
            generateMoves(b, generated, captures);
            for (int i = -2; i < generated.count; ++i) {
                Move hashMove = i < 0 ? NO_MOVE : generated.moves[i];
                if (i == -2) hashMove = Move{0, 0, WK, EMPTY, EMPTY, QUIET};
                MoveList list = generated;
                MovePicker picker(b, list, hashMove, 0);
                vector<Move> remaining(generated.moves, generated.moves + generated.count);
                for (int n = 0; n < generated.count; ++n) {
                    Move m = picker.next();
                    if (i >= 0 && !n) assert(m == hashMove);
                    auto it = find(remaining.begin(), remaining.end(), m);
                    assert(it != remaining.end());
                    remaining.erase(it);
                }
                assert(remaining.empty() && picker.next() == NO_MOVE);
            }
        }
    }
    cout << "PASS: pin-aware SEE, checking captures, mate windows, staged picker\n";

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

    // Optional exact reference check with the project's nn-6abd563d6cfa.
    // The same WAC.012 capture is pruned at deep qplies but wins at entry.
    if (argc > 1) {
        searchThreads = 1;
        string err;
        assert(NNUE::load(argv[1], err));
        assert(parseFen(b, "4k1r1/2p3r1/1pR1p3/3pP2p/3P2qP/P4N2/1PQ4P/5R1K b - - 0 1"));
        assert(NNUE::s19EvaluateInternal(b) == -934);
        positionHistory = {b.hash};
        prepareSearch(60000);
        for (int first : {0, 1}) {
            ttResize(1);
            for (int qply : {first, 1-first, first}) {
                int score = quiescence(b, -INF_SCORE, INF_SCORE, 3, qply);
                assert(score == (qply ? -305 : 208));
            }
        }
        cout << "PASS: exact NNUE output and both quiescence cache policies\n";
    }
}
