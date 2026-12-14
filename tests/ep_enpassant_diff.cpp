// Differential test: the bitboard hasLegalEnPassant() must agree with the original Board-copying one.
#define main engine_main
#include "chess_engine_nnueSF.cpp"
#undef main

// Verbatim copy of the function as it was before the optimisation (the reference).
bool refHasLegalEnPassant(const Board& b) {
    int to = b.epSquare;
    if (to < 0 || to >= 64 || b.mailbox[to] != EMPTY) return false;
    int us = b.side, cap = to + (us == WHITE ? -8 : 8);
    if (cap < 0 || cap >= 64 || b.mailbox[cap] != makePiece(1-us, PT_PAWN)) return false;
    Bitboard candidates = PAWN_ATT[1-us][to] & b.pieceBB[makePiece(us, PT_PAWN)];
    while (candidates) {
        int from = pop_lsb(candidates);
        Board tmp = b;
        int pawn = makePiece(us, PT_PAWN), victim = makePiece(1-us, PT_PAWN);
        tmp.pieceBB[pawn] ^= sqBB(from) | sqBB(to);
        tmp.pieceBB[victim] &= ~sqBB(cap);
        updateOccupancies(tmp);
        if (!isSquareAttacked(tmp, kingSquare(tmp, us), 1-us)) return true;
    }
    return false;
}

int main(int argc, char** argv) {
    initTables(); initZobrist();
    const unsigned long long seed = argc > 1 ? strtoull(argv[1], nullptr, 10) : 1;
    std::mt19937_64 rng(seed);
    // Hand-built geometries the random games rarely reach: the en passant capture as a discovered
    // check on the rank, a diagonal pin of the capturing pawn, and EP that is needed for a check.
    const char* targeted[] = {
        "8/8/8/8/k2pP2R/8/8/4K3 b - e3 0 1",     // horizontal: both pawns leave the 4th rank, Rh4 checks
        "8/8/8/8/k2pP3/8/8/4K2R b - e3 0 1",     // same, rook further away
        "8/8/8/3k4/3pP3/8/8/3K4 b - e3 0 1",     // diagonal-ish, king in front
        "8/8/8/8/2pP4/8/1B1k4/8 b - d3 0 1"  ,   // check on the diagonal after the capture
        "8/8/8/8/2pP4/8/1B2k3/8 b - d3 0 1"  ,
        "8/8/8/5k2/2pP4/8/8/4K3 b - e3 0 1",     // no pin at all: legal EP
        "4k3/8/8/8/4Pp2/8/8/4K3 w - f3 0 1",      // white captures toward its own king
        "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1",
        "8/8/8/8/8/8/8/K6k w - - 0 1",            // no EP square at all
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };
    int targetedBad = 0;
    for (const char* f : targeted) {
        Board b{}; if (!parseFen(b, f)) { std::cout << "bad fen " << f << "\n"; continue; }
        const bool a = hasLegalEnPassant(b), r = refHasLegalEnPassant(b);
        if (a != r) { ++targetedBad; std::cout << "TARGETED MISMATCH new=" << a << " ref=" << r << "  " << f << "\n"; }
    }
    std::cout << "targeted positions " << sizeof(targeted)/sizeof(targeted[0])
              << "  mismatches " << targetedBad << "\n";
    long long pos = 0, ep = 0, legalTrue = 0, mismatch = targetedBad, hashBad = 0;
    for (int game = 0; game < 300 && mismatch == 0 && hashBad == 0; ++game) {
        Board b{}; parseFen(b, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        for (int ply = 0; ply < 400; ++ply) {
            ++pos;
            // The incremental hash must agree with a from-scratch one: makeMove() keeps zEP in it
            // with exactly the hasLegalEnPassant() decision tested below.
            if (computeHash(b) != b.hash) {
                ++hashBad;
                std::cout << "HASH MISMATCH at ply " << ply << " ep " << b.epSquare << "\n";
                break;
            }
            if (b.epSquare >= 0 && b.epSquare < 64) {
                ++ep;
                const bool a = hasLegalEnPassant(b), r = refHasLegalEnPassant(b);
                if (a) ++legalTrue;
                if (a != r) {
                    ++mismatch;
                    char fen[128]; (void)fen;
                    std::cout << "MISMATCH new=" << a << " ref=" << r << " ep=" << b.epSquare
                              << " side=" << b.side << "\n";
                    break;
                }
            }
            vector<Move> moves;
            generateLegalMoves(b, moves);
            if (moves.empty()) break;
            Move m = moves[rng() % moves.size()];
            Undo u; makeMove(b, m, u);
        }
    }
    std::cout << "hash mismatches " << hashBad << "\n";
    std::cout << "positions " << pos << "  with ep square " << ep
              << "  ep legal " << legalTrue << "  mismatches " << mismatch << "\n";
    return (mismatch || hashBad) ? 1 : 0;
}
