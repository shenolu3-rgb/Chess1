// Extended perft regression suite (standard positions + the talkchess EP/castle/promotion set).
#define main engine_main
#include "chess_engine_nnueSF.cpp"
#undef main
struct T { const char* name; const char* fen; int depth; uint64_t expect; };
int main(){
    initTables(); initZobrist();
    static const T tests[] = {
        {"startpos",   "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609ULL},
        {"kiwipete",   "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
        {"pos3",       "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL},
        {"pos4",       "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ULL},
        {"pos4b",      "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", 4, 422333ULL},
        {"pos5",       "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
        {"pos6",       "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594ULL},
        // talkchess "perft suite": en passant discovered check / pin / check, castling, promotions
        {"ep-discovered","3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1134888ULL},
        {"ep-pin",       "8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", 6, 1015133ULL},
        {"ep-check",     "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1440467ULL},
        {"castle-K",     "5k2/8/8/8/8/8/8/4K2R w K - 0 1", 6, 661072ULL},
        {"castle-Q",     "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 6, 803711ULL},
        {"castle-both",  "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1274206ULL},
        {"castle-escape","r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 4, 1720476ULL},
        {"promo-1",      "2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 6, 3821001ULL},
        {"promo-2",      "8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", 5, 1004658ULL},
        {"promo-3",      "4k3/1P6/8/8/8/8/K7/8 w - - 0 1", 6, 217342ULL},
        {"promo-4",      "8/P1k5/K7/8/8/8/8/8 w - - 0 1", 6, 92683ULL},
        {"stalemate-1",  "K1k5/8/P7/8/8/8/8/8 w - - 0 1", 6, 2217ULL},
        {"underpromo",   "8/k1P5/8/1K6/8/8/8/8 w - - 0 1", 7, 567584ULL},
        {"mate-1",       "8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", 4, 23527ULL},
    };
    int fail = 0;
    uint64_t total = 0;
    for (const T& t : tests) {
        Board b{};
        if (!parseFen(b, t.fen)) { printf("BAD FEN  %-15s %s\n", t.name, t.fen); ++fail; continue; }
        uint64_t n = perft(b, t.depth);
        total += n;
        const bool ok = (n == t.expect);
        if (!ok) ++fail;
        printf("%-15s d%d %10llu  %s\n", t.name, t.depth, (unsigned long long)n,
               ok ? "ok" : ("MISMATCH expected " + std::to_string(t.expect)).c_str());
    }
    printf("perft: %zu positions, %llu nodes, %d failure(s)\n", sizeof(tests)/sizeof(tests[0]),
           (unsigned long long)total, fail);
    return fail ? 1 : 0;
}
