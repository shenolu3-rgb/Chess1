// Reference implementation of the network current Stockfish ships (nn-6abd563d6cfa.nnue).
//
//   g++ -O2 -std=c++17 -pthread -o /tmp/sf19_ref tools/sf19_ref.cpp
//   /tmp/sf19_ref /tmp/nn-6abd563d6cfa.nnue "<fen>" ["<fen>" ...]     # or FENs on stdin
//
// Prints Stockfish's own internal-unit value, which its `eval` command shows as
// "NNUE evaluation  +206 (side to move, internal units)". It is not fast and it is not meant to be:
// it exists to pin down, feature set by feature set, what the engine has to compute.
//
// What is implemented here -- all of it verified bit-exact against Stockfish on an untouched net
// (docs/sf19-port.md, "Verification ladder"):
//   * container: complete (docs/sf19-port.md section 1)
//   * K32H3 position-square features (67,584)
//   * FullThreats (59,808)
//   * PP_3Wide pawn pairs (4,560)
//   * layer stack, activations, skip term, final scaling
//
// Instrumentation kept because it is what found the bugs: --dump-threats prints the active threat
// indices, --dump-tuples prints the (attacker, from, to, attacked) behind each one, --dump-luts
// writes the two threat lookup tables. Stockfish itself can be made to print the same things, which
// turns "the value is wrong" into "this pair is enumerated and that one is not".
//
// Flags: --no-psq, --no-pairs, --no-threats (skip a weight block, pair with tools/sf19_ablate.py),
//        --dump-threats, --dump-tuples, --dump-luts.
#define main engine_main
#include "../chess_engine_nnue.cpp"
#undef main

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>

namespace SF19 {

static constexpr int L1 = 1024, L2 = 32, L3 = 32;
static constexpr int THREAT_FEATURES = 59808;
static constexpr int PAIR_FEATURES = 4560;      // PP_3Wide: 96 pawn ids, 96*95/2
static constexpr int PSQ_FEATURES = 67584;      // K32H3: 3 blocks * 22528
static constexpr int PSQ_BLOCK = 22528;
static constexpr int RAW_STACKS = 192;
static constexpr int FT_MAX = 255;
static constexpr int HIDDEN_ONE = 128;

struct Stack {
    int32_t fc0Bias[L2];
    int8_t fc0W[L2 * L1];
    int32_t fc1Bias[L3];
    int8_t fc1W[L3 * 2 * L2];       // 64 inputs (sqr ++ clip of layer 0)
    int32_t fc2Bias;
    int8_t fc2W[2 * L2 + 2 * L3];   // 128 inputs
};

struct Net {
    int16_t ftBias[L1];
    std::vector<int8_t> threatW, pairW, psqW;
    uint32_t fallback[RAW_STACKS];
    int storedStacks = 0;
    std::vector<Stack> stacks;
    int layerStackIndex[RAW_STACKS];
};

static Net net;
static bool skipPsq = false, skipPairs = false, skipThreats = false, dumpThreats = false;
inline bool dumpTuples = false;
inline std::vector<std::string> tuplesDump;
static std::vector<int> threatDump;

// ---------------------------------------------------------------- container

template <typename T>
static void rd(std::istream& in, T* dst, size_t n) {
    in.read(reinterpret_cast<char*>(dst), (std::streamsize)(n * sizeof(T)));
}

static bool load(const char* path, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open"; return false; }
    uint32_t version, hash, descLen;
    rd(in, &version, 1); rd(in, &hash, 1); rd(in, &descLen, 1);
    if (version != 0x6A448AFAu) { err = "not the current Stockfish container"; return false; }
    std::string desc(descLen, '\0');
    in.read(&desc[0], descLen);
    if (hash != 0x9A4FCB66u) { err = "unexpected architecture hash 0x" + std::to_string(hash); return false; }

    uint32_t tableHash, rawStacks, stored;
    rd(in, &tableHash, 1); rd(in, &rawStacks, 1); rd(in, &stored, 1);
    if (rawStacks != RAW_STACKS) { err = "unexpected raw stack count"; return false; }
    uint16_t fb[RAW_STACKS];
    rd(in, fb, RAW_STACKS);
    for (int i = 0; i < RAW_STACKS; ++i) net.fallback[i] = fb[i];
    net.storedStacks = (int)stored;

    // raw stack -> stored stack, exactly as Network::read_parameters derives it
    int idx[RAW_STACKS], next = 0;
    for (int s = 0; s < RAW_STACKS; ++s) idx[s] = -1;
    for (int s = 0; s < RAW_STACKS; ++s)
        if ((int)net.fallback[s] == s) idx[s] = next++;
    if (next != net.storedStacks) { err = "root count != stored count"; return false; }
    for (int s = 0; s < RAW_STACKS; ++s) idx[s] = idx[net.fallback[s]], net.layerStackIndex[s] = idx[s];

    uint32_t reserved;                      // sits between the table and the biases
    rd(in, &reserved, 1);
    rd(in, net.ftBias, L1);
    net.threatW.assign((size_t)THREAT_FEATURES * L1, 0);
    net.pairW.assign((size_t)PAIR_FEATURES * L1, 0);
    net.psqW.assign((size_t)PSQ_FEATURES * L1, 0);
    rd(in, net.threatW.data(), net.threatW.size());
    rd(in, net.pairW.data(), net.pairW.size());
    rd(in, net.psqW.data(), net.psqW.size());

    net.stacks.resize(net.storedStacks);
    for (int s = 0; s < net.storedStacks; ++s) {
        Stack& st = net.stacks[s];
        uint32_t stackHash; rd(in, &stackHash, 1);   // Detail::read_parameters reads and checks this
        rd(in, st.fc0Bias, L2);
        rd(in, st.fc0W, (size_t)L2 * L1);
        rd(in, st.fc1Bias, L3);
        rd(in, st.fc1W, (size_t)L3 * 2 * L2);
        rd(in, &st.fc2Bias, 1);
        rd(in, st.fc2W, (size_t)2 * L2 + 2 * L3);
    }
    if (in.peek() != std::char_traits<char>::eof()) { err = "trailing bytes"; return false; }
    return true;
}

// ---------------------------------------------------------------- features

static const int KingBucket[64] = {
    28,29,30,31,31,30,29,28, 24,25,26,27,27,26,25,24,
    20,21,22,23,23,22,21,20, 16,17,18,19,19,18,17,16,
    12,13,14,15,15,14,13,12,  8, 9,10,11,11,10, 9, 8,
     4, 5, 6, 7, 7, 6, 5, 4,  0, 1, 2, 3, 3, 2, 1, 0,
};

static inline int psqOffset(int persp, int colour, int type) {
    if (type == PT_KING) return 10 * 64;
    return (type * 2 + (colour != persp ? 1 : 0)) * 64;
}

// K32H3::make_index: the square is xored with a per-(perspective, king square, piece) offset;
// the three material blocks are concatenated.
static inline int psqIndex(int persp, int sq, int pc, int ksq, int block) {
    const int flip = 56 * persp;
    const int orient = (fileOf(ksq) < 4 ? 7 : 0) ^ flip;
    const int off = psqOffset(persp, colorOf(pc), typeOf(pc)) + KingBucket[ksq ^ flip] * 704 + orient;
    return block * PSQ_BLOCK + (sq ^ off);
}

// K32H3::block: 2 if the opponent has a queen, 1 if any rook or queen is on the board, else 0.
static inline int psqBlock(const Board& b, int persp) {
    int queens[2] = {0, 0}, rooksQueens = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const int pc = b.mailbox[sq];
        if (pc == EMPTY) continue;
        const int t = typeOf(pc);
        if (t == PT_QUEEN) { ++queens[colorOf(pc)]; ++rooksQueens; }
        if (t == PT_ROOK) ++rooksQueens;
    }
    if (queens[1 - persp]) return 2;
    return rooksQueens ? 1 : 0;
}

// PP_3Wide: a pawn pairs with any pawn on its own or an adjacent file, each unordered pair
// counted once (Stockfish walks the pawn set in ascending order and only pairs with pawns not yet
// visited). Pawn ids are 48*colour + (square - A2) on the oriented board, and the pair index is a
// triangular number, offset past the threat block because both live in one input space.
static constexpr int PAIR_INDEX_BASE = 59808;

static inline int pawnPairIndex(int persp, int ksq, int sqA, int colA, int sqB, int colB) {
    const int orient = (fileOf(ksq) < 4 ? 7 : 0) ^ (56 * persp);
    const int a = 48 * (colA ^ persp) + ((sqA ^ orient) - 8);
    const int b = 48 * (colB ^ persp) + ((sqB ^ orient) - 8);
    const int hi = a > b ? a : b, lo = a > b ? b : a;
    return PAIR_INDEX_BASE + (hi * (hi - 1)) / 2 + lo;
}

// ---------------------------------------------------------------- threats (FullThreats)
// 59,808 features: "piece A on square X attacks piece B on square Y", restricted to target types
// that make sense (pawns only threaten knights and rooks, kings nothing, ...). The index is two
// precomputed tables added together, both built exactly as Stockfish builds them in
// features/full_threats.cpp: lut2 counts, for a piece type and a from/to pair, how many of that
// piece's attacks come earlier than `to` (that is the square-pair ordering), and lut1 offsets each
// (attacker, attacked) pair into its own slab of the 59,808.

static constexpr int THREAT_DIMENSIONS = 59808;

// the engine stores pieces as 6*colour + type (type 0..5, pawn first); Stockfish uses
// 8*colour + type + 1. Threat features are defined in Stockfish's numbering, so convert.
static inline int sfPiece(int pc) { return 8 * colorOf(pc) + typeOf(pc) + 1; }

static const int NUM_VALID_TARGETS[16] = {0, 4, 10, 8, 8, 10, 0, 0, 0, 4, 10, 8, 8, 10, 0, 0};
static const int THREAT_MAP[6][6] = {
    {-1, 0, -1, 1, -1, -1},     // attacker pawn   -> knight {0}, rook {1}
    { 0, 1,  2, 3,  4, -1},     // attacker knight
    { 0, 1,  2, 3, -1, -1},     // attacker bishop
    { 0, 1,  2, 3, -1, -1},     // attacker rook
    { 0, 1,  2, 3,  4, -1},     // attacker queen
    {-1,-1, -1,-1, -1, -1},     // attacker king
};

static inline uint64_t bbShift(uint64_t b, int df, int dr) {
    uint64_t r = 0;
    for (int sq = 0; sq < 64; ++sq) {
        if (!((b >> sq) & 1)) continue;
        const int f = fileOf(sq) + df, rk = rankOf(sq) + dr;
        if (f < 0 || f > 7 || rk < 0 || rk > 7) continue;
        r |= 1ULL << (rk * 8 + f);
    }
    return r;
}

// empty-board attacks, which is all the LUTs need (plus real slider attacks for enumeration)
static uint64_t pseudoAttacks(int sfType, int sq, int colour = 1) {
    switch (sfType) {
    case 1:  // pawn: colour 0 = white (up), 1 = black (down)
        return colour == 0 ? (bbShift(1ULL << sq, -1, 1) | bbShift(1ULL << sq, 1, 1))
                           : (bbShift(1ULL << sq, -1, -1) | bbShift(1ULL << sq, 1, -1));
    case 2: { uint64_t r = 0; static const int d[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
              for (auto& x : d) r |= bbShift(1ULL << sq, x[0], x[1]); return r; }
    case 3: case 4: case 5: case 6: {
        uint64_t r = 0;
        const int dirs[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
        for (auto& x : dirs) {
            const bool diagonal = x[0] != 0 && x[1] != 0, straight = !diagonal;
            if (sfType == 3 && !diagonal) continue;      // bishop
            if (sfType == 4 && !straight) continue;      // rook
            if (sfType == 6 && x[0] && x[1]) continue;   // king is handled below
            for (int f = fileOf(sq) + x[0], rk = rankOf(sq) + x[1]; f >= 0 && f <= 7 && rk >= 0 && rk <= 7;
                 f += x[0], rk += x[1]) {
                r |= 1ULL << (rk * 8 + f);
                if (sfType == 6) break;                  // king: one step
            }
        }
        return r;
    }
    default: return 0;
    }
}

// attacks used for enumeration: real slider attacks (stop at, and include, the first blocker),
// pseudo attacks for the leapers. Kings are never attackers here.
static inline uint64_t realAttacks(int sfType, int sq, uint64_t occupied) {
    if (sfType != 3 && sfType != 4 && sfType != 5) return pseudoAttacks(sfType, sq);
    uint64_t r = 0;
    const int dirs[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
    for (auto& x : dirs) {
        const bool diagonal = x[0] != 0 && x[1] != 0;
        if (sfType == 3 && !diagonal) continue;
        if (sfType == 4 && diagonal) continue;
        for (int f = fileOf(sq) + x[0], rk = rankOf(sq) + x[1]; f >= 0 && f <= 7 && rk >= 0 && rk <= 7;
             f += x[0], rk += x[1]) {
            const int t = rk * 8 + f;
            r |= 1ULL << t;
            if ((occupied >> t) & 1) break;
        }
    }
    return r;
}

struct ThreatLUTs {
    uint32_t lut1[16][16][2];
    uint16_t lut2[7][64][64];
    uint16_t offsets[7];
};

static ThreatLUTs buildThreatLUTs() {
    ThreatLUTs t{};
    uint16_t offsets[7] = {0};
    for (int pt = 1; pt <= 6; ++pt) {
        uint16_t offset = 0;
        for (int from = 0; from < 64; ++from) {
            const uint64_t below = pseudoAttacks(pt, from, 1);   // black = downwards
            const uint64_t above = pseudoAttacks(pt, from, 0);   // white = upwards
            for (int to = 0; to < 64; ++to) {
                const uint64_t mask = to < from ? below : above;
                t.lut2[pt][from][to] = (uint16_t)(offset + __builtin_popcountll(((1ULL << to) - 1) & mask));
            }
            if (pt != 1 || (from >= 8 && from <= 55)) offset = (uint16_t)(offset + __builtin_popcountll(above));
        }
        offsets[pt] = offset;
    }
    for (int i = 0; i < 7; ++i) t.offsets[i] = offsets[i];

    const int allPieces[12] = {1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14};
    uint32_t cumulativeOffset = 0;
    for (int attacker : allPieces) {
        const int attackerType = attacker & 7;
        const uint32_t cumulativePieceOffset = offsets[attackerType];
        const uint32_t validTargets = NUM_VALID_TARGETS[attacker];
        for (int attacked : allPieces) {
            const bool enemy = (attacker ^ attacked) == 8;
            const int attackedType = attacked & 7;
            const int map = THREAT_MAP[attackerType - 1][attackedType - 1];
            const bool semiExcluded = attackerType == attackedType && (enemy || attackerType != 1);
            const uint32_t feature = cumulativeOffset
                + (uint32_t)((attacked >> 3) * (int)(validTargets / 2) + map) * cumulativePieceOffset;
            const bool excluded = map < 0;
            t.lut1[attacker][attacked][0] = excluded ? THREAT_DIMENSIONS : feature;
            t.lut1[attacker][attacked][1] = (excluded || semiExcluded) ? THREAT_DIMENSIONS : feature;
        }
        cumulativeOffset += validTargets * cumulativePieceOffset;
    }
    return t;
}

static const ThreatLUTs threatLUTs = buildThreatLUTs();

// ---------------------------------------------------------------- evaluation

static int evaluate(const Board& b) {
    const int stm = b.side;
    int16_t acc[2][L1];
    for (int p = 0; p < 2; ++p) {
        const int persp = p == 0 ? stm : 1 - stm;
        const int ksq = kingSquare(b, persp);
        const int block = psqBlock(b, persp);
        for (int j = 0; j < L1; ++j) acc[p][j] = net.ftBias[j];
        for (int sq = 0; sq < 64; ++sq) {
            const int pc = b.mailbox[sq];
            if (pc == EMPTY) continue;
            if (skipPsq) continue;
            const int idx = psqIndex(persp, sq, pc, ksq, block);
            const int8_t* row = &net.psqW[(size_t)idx * L1];
            for (int j = 0; j < L1; ++j) acc[p][j] = (int16_t)(acc[p][j] + row[j]);
        }
        // pawn pairs, in ascending square order so each pair is counted once
        for (int i = 0; skipPairs ? false : i < 64; ++i) {
            const int pa = b.mailbox[i];
            if (pa == EMPTY || typeOf(pa) != PT_PAWN) continue;
            for (int k = i + 1; k < 64; ++k) {
                const int pb = b.mailbox[k];
                if (pb == EMPTY || typeOf(pb) != PT_PAWN) continue;
                const int df = fileOf(k) - fileOf(i);
                if (df < -1 || df > 1) continue;          // not a pawn pair
                const int idx = pawnPairIndex(persp, ksq, i, colorOf(pa), k, colorOf(pb));
                const int8_t* row = &net.pairW[(size_t)(idx - PAIR_INDEX_BASE) * L1];
                for (int j = 0; j < L1; ++j) acc[p][j] = (int16_t)(acc[p][j] + row[j]);
            }
        }
        // threats: pawns threaten knights and rooks, the other pieces threaten by their moves
        auto emit = [&](int attacker, int from, int to, int attacked) {
            if (skipThreats) return;
            const int swap = 8 * persp;
            const int orient = (fileOf(ksq) < 4 ? 7 : 0) ^ (56 * persp);
            const int fromOr = from ^ orient, toOr = to ^ orient;
            const uint32_t index = threatLUTs.lut1[attacker ^ swap][attacked ^ swap][fromOr < toOr]
                                 + threatLUTs.lut2[(attacker & 7)][fromOr][toOr];
            if (index >= THREAT_DIMENSIONS) return;
            if (dumpThreats) threatDump.push_back((int)index);
            if (dumpTuples) tuplesDump.push_back(std::to_string(attacker) + " " + std::to_string(from) + " "
                                                 + std::to_string(to) + " " + std::to_string(attacked));
            const int8_t* row = &net.threatW[(size_t)index * L1];
            for (int j = 0; j < L1; ++j) acc[p][j] = (int16_t)(acc[p][j] + row[j]);
        };

        uint64_t occupied = 0, pawnTargets = 0, minorSliderTargets = 0, queenTargets = 0;
        for (int sq = 0; sq < 64; ++sq) {
            const int pc = b.mailbox[sq];
            if (pc == EMPTY) continue;
            occupied |= 1ULL << sq;
            const int t = typeOf(pc);
            if (t == PT_KNIGHT || t == PT_ROOK) pawnTargets |= 1ULL << sq;
            if (t != PT_QUEEN && t != PT_KING) minorSliderTargets |= 1ULL << sq;
            if (t != PT_KING) queenTargets |= 1ULL << sq;
        }
        for (int c = 0; c < 2; ++c)
            for (int sq = 0; sq < 64; ++sq) {
                const int pc = b.mailbox[sq];
                if (pc == EMPTY || typeOf(pc) != PT_PAWN || colorOf(pc) != c) continue;
                uint64_t att = pseudoAttacks(1, sq, c) & pawnTargets;
                while (att) {
                    const int to = __builtin_ctzll(att);
                    att &= att - 1;
                    emit(c * 8 + 1, sq, to, sfPiece(b.mailbox[to]));
                }
            }
        for (int c = 0; c < 2; ++c)
            for (int pt = PT_KNIGHT; pt <= PT_QUEEN; ++pt) {
                const int sfType = pt + 1;
                const uint64_t targets = (sfType == 2 || sfType == 5) ? queenTargets : minorSliderTargets;
                for (int sq = 0; sq < 64; ++sq) {
                    const int pc = b.mailbox[sq];
                    if (pc == EMPTY || typeOf(pc) != pt || colorOf(pc) != c) continue;
                    uint64_t att = realAttacks(sfType, sq, occupied) & targets;
                    while (att) {
                        const int to = __builtin_ctzll(att);
                        att &= att - 1;
                        emit(c * 8 + sfType, sq, to, sfPiece(b.mailbox[to]));
                    }
                }
            }
    }

    // transform: pair product of the two halves, clamped to [0, 255], divided by 512
    uint8_t x[L1];
    for (int p = 0; p < 2; ++p)
        for (int j = 0; j < L1 / 2; ++j) {
            const int a = acc[p][j] < 0 ? 0 : (acc[p][j] > FT_MAX ? FT_MAX : acc[p][j]);
            const int c = acc[p][j + L1 / 2] < 0 ? 0 : (acc[p][j + L1 / 2] > FT_MAX ? FT_MAX : acc[p][j + L1 / 2]);
            x[p * (L1 / 2) + j] = (uint8_t)((a * c) >> 9);
        }

    // layer stack selection
    int pieces = 0, queens[2] = {0, 0}, pawns = 0, queensidePawns = 0, officers[2] = {0, 0};
    for (int sq = 0; sq < 64; ++sq) {
        const int pc = b.mailbox[sq];
        if (pc == EMPTY) continue;
        ++pieces;
        const int t = typeOf(pc), c = colorOf(pc);
        if (t == PT_QUEEN) ++queens[c];
        if (t == PT_PAWN) { ++pawns; if (fileOf(sq) < 4) ++queensidePawns; }
        if (t != PT_PAWN && t != PT_KING) ++officers[c];
    }
    const int band = (pieces - 1) / 4;
    const int qs = 2 * (queens[stm] != 0) + (queens[1 - stm] != 0);
    const int layout = pawns == 0 ? 2 : (queensidePawns && pawns - queensidePawns) ? 0 : 1;
    const int many = (officers[0] > officers[1] ? officers[0] : officers[1]) >= 2;
    const int rawStack = ((band * 4 + qs) * 3 + layout) * 2 + many;
    const Stack& st = net.stacks[net.layerStackIndex[rawStack]];

    int32_t l0[L2];
    for (int o = 0; o < L2; ++o) {
        int32_t sum = st.fc0Bias[o];
        const int8_t* row = &st.fc0W[o * L1];
        for (int j = 0; j < L1; ++j) sum += (int32_t)row[j] * (int32_t)x[j];
        l0[o] = sum;
    }
    uint8_t sq0[L2], cl0[L2];
    for (int i = 0; i < L2; ++i) {
        // SqrClippedReLU<32, 7>: min(127, (x*x) >> (2*7 + 7))
        const int64_t s = ((int64_t)l0[i] * l0[i]) >> (2 * 7 + 7);
        sq0[i] = (uint8_t)(s > 127 ? 127 : s < 0 ? 0 : s);
        // ClippedReLU<32, 7>: clamp(x >> 7, 0, 127)
        const int c = l0[i] >> 7;
        cl0[i] = (uint8_t)(c < 0 ? 0 : (c > 127 ? 127 : c));
    }
    uint8_t in1[2 * L2];
    for (int i = 0; i < L2; ++i) { in1[i] = sq0[i]; in1[L2 + i] = cl0[i]; }

    int32_t l1[L3];
    for (int o = 0; o < L3; ++o) {
        int32_t sum = st.fc1Bias[o];
        const int8_t* row = &st.fc1W[o * 2 * L2];
        for (int j = 0; j < 2 * L2; ++j) sum += (int32_t)row[j] * (int32_t)in1[j];
        l1[o] = sum;
    }
    uint8_t sq1[L3], cl1[L3];
    for (int i = 0; i < L3; ++i) {
        const int64_t s = ((int64_t)l1[i] * l1[i]) >> (2 * 6 + 7);
        sq1[i] = (uint8_t)(s > 127 ? 127 : s < 0 ? 0 : s);
        const int c = l1[i] >> 6;
        cl1[i] = (uint8_t)(c < 0 ? 0 : (c > 127 ? 127 : c));
    }
    uint8_t in2[2 * L2 + 2 * L3];
    for (int i = 0; i < L2; ++i) { in2[i] = sq0[i]; in2[L2 + i] = cl0[i]; }
    for (int i = 0; i < L3; ++i) { in2[2 * L2 + i] = sq1[i]; in2[2 * L2 + L3 + i] = cl1[i]; }

    int32_t fc2 = st.fc2Bias;
    for (int j = 0; j < 2 * L2 + 2 * L3; ++j) fc2 += (int32_t)st.fc2W[j] * (int32_t)in2[j];

    // skip term: the last two fc0 outputs, then the fixed-point rescale
    int32_t fwdOut = fc2 + (l0[L2 - 2] - l0[L2 - 1]);
    constexpr int64_t multiplier = 600;
    constexpr int64_t denominator = (int64_t)HIDDEN_ONE * (1 << 6) * 2;
    return (int)(((int64_t)fwdOut * multiplier) / denominator);
}

}  // namespace SF19

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s <net> [fen...] [flags]   (FENs also read from stdin)\n", argv[0]); return 1; }
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--no-psq")) SF19::skipPsq = true;
        if (!strcmp(argv[i], "--no-pairs")) SF19::skipPairs = true;
        if (!strcmp(argv[i], "--no-threats")) SF19::skipThreats = true;
        if (!strcmp(argv[i], "--dump-threats")) SF19::dumpThreats = true;
        if (!strcmp(argv[i], "--dump-tuples")) SF19::dumpTuples = true;
        if (!strcmp(argv[i], "--dump-luts")) {
            FILE* f = fopen("/tmp/my_luts.txt", "w");
            for (int a = 0; a < 16; ++a)
                for (int b = 0; b < 16; ++b)
                    fprintf(f, "%d %d %u %u\n", a, b, SF19::threatLUTs.lut1[a][b][0], SF19::threatLUTs.lut1[a][b][1]);
            for (int pt = 0; pt <= 6; ++pt)
                for (int from = 0; from < 64; ++from)
                    for (int to = 0; to < 64; ++to)
                        fprintf(f, "L%d %d %d %u\n", pt, from, to, SF19::threatLUTs.lut2[pt][from][to]);
            fclose(f);
            printf("luts written to /tmp/my_luts.txt\n");
            return 0;
        }
    }
    std::string err;
    if (!SF19::load(argv[1], err)) { printf("load failed: %s\n", err.c_str()); return 1; }
    printf("network: %s (%d stored stacks)\n", argv[1], SF19::net.storedStacks);
    std::vector<std::string> positions;
    for (int i = 2; i < argc; ++i)
        if (argv[i][0] != '-') positions.push_back(argv[i]);
    if (positions.empty()) {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty() && line[0] != '#') positions.push_back(line);
        }
    }
    for (size_t i = 0; i < positions.size(); ++i) {
        const char* fen = positions[i].c_str();
        Board b;
        if (!parseFen(b, fen)) { printf("bad fen: %s\n", fen); continue; }
        const int value = SF19::evaluate(b);
        if (SF19::dumpTuples) {
            std::sort(SF19::tuplesDump.begin(), SF19::tuplesDump.end());
            for (auto& t : SF19::tuplesDump) printf("TUPLE %s\n", t.c_str());
            SF19::tuplesDump.clear();
        }
        if (SF19::dumpThreats) {
            std::vector<int> v = SF19::threatDump;
            std::sort(v.begin(), v.end());
            printf("THREATS n=%zu :", v.size());
            for (int x : v) printf(" %d", x);
            printf("\n");
            SF19::threatDump.clear();
        }
        printf("RESULT %d   %-.44s\n", value, fen);
    }
    return 0;
}
