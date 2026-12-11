// Static-evaluation probe: prints the engine's raw NNUE evaluation for positions with a known
// material balance, so you can see whether centipawns mean what the search's margins think they mean.
//
// Build (from the repository root):
//   g++ -O2 -std=c++17 -pthread -o evalprobe tools/evalprobe.cpp
// Run:
//   ./evalprobe                       # the built-in material ladder
//   ./evalprobe "<fen>" "<fen>" ...   # anything else
//
// The network is looked up next to the binary, then in the working directory (same rule as the
// engine). This includes chess_engine_nnue.cpp directly, which is why main() is renamed first.
#define main engine_main
#include "../chess_engine_nnue.cpp"
#undef main

#include <cstdio>

struct Probe {
    const char* label;
    const char* fen;
};

// Positions whose material balance is unambiguous, ordered from balanced to won. The last two are
// deliberately out of distribution (bare kings plus one piece): a network can look fine on normal
// middlegames and still be nonsense there, and those are exactly the positions the search uses to
// decide whether trading down is winning.
static const Probe LADDER[] = {
    { "startpos                    (0)",        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" },
    { "black missing a7 pawn      (+100)",      "rnbqkbnr/1ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" },
    { "black missing a7,b7 pawns  (+200)",      "rnbqkbnr/2pppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" },
    { "black missing a knight     (+320)",      "rnbqkb1r/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" },
    { "black missing the queen    (+900)",      "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" },
    { "K+R vs K                   (+500)",      "4k3/8/8/8/8/8/8/4K2R w - - 0 1" },
    { "K+Q vs K                   (+900)",      "4k3/8/8/8/8/8/8/4K2Q w - - 0 1" },
};

static int material(const Board& b) {
    int m = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const int pc = b.mailbox[sq];
        if (pc == EMPTY) continue;
        const int t = typeOf(pc);
        const int v = t == PT_PAWN ? 100 : t == PT_KNIGHT ? 320 : t == PT_BISHOP ? 330
                    : t == PT_ROOK ? 500 : t == PT_QUEEN ? 900 : 0;
        m += colorOf(pc) == WHITE ? v : -v;
    }
    return b.side == WHITE ? m : -m;          // from the side to move's point of view
}

static void row(const string& label, const string& fen, int expectedCp) {
    Board b;
    if (!parseFen(b, fen)) { printf("%-34s   bad FEN\n", label.c_str()); return; }
    NNUE::refresh(b);
    const int stat = NNUE::evaluate(b);                  // from scratch
    const int inc = NNUE::evaluateIncremental(b);        // incremental (must agree)
    printf("%-34s %8s %8d %8d%s\n", label.c_str(),
           expectedCp == -9999 ? "" : to_string(expectedCp).c_str(), stat, inc,
           stat == inc ? "" : "   <-- INCREMENTAL MISMATCH");
}

int main(int argc, char** argv) {
    string err;
    if (!NNUE::tryLoadDefault(err) || !NNUE::enabled) {
        printf("no network loaded (%s) -- run this from the repository root\n", err.c_str());
        return 1;
    }
    printf("network: %s\n\n", NNUE::loadedPath.c_str());
    printf("%-34s %8s %8s %8s\n", "position", "material", "static", "increm");
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) row(argv[i], argv[i], -9999);
    } else {
        for (int i = 1; i < (int)(sizeof(LADDER) / sizeof(LADDER[0])); ++i) {
            const char* label = LADDER[i].label;
            const string s(label);
            const int expected = atoi(s.c_str() + s.find('(') + 1);        // the "(+n)" in the label
            row(label, LADDER[i].fen, expected);
        }
    }
    printf("\ncp are from the side to move's point of view; 'material' uses 100/320/330/500/900.\n");
    return 0;
}
