// Reference implementation of the network current Stockfish ships (nn-6abd563d6cfa.nnue).
//
//   g++ -O2 -std=c++17 -pthread -o /tmp/sf19_ref tools/sf19_ref.cpp
//   /tmp/sf19_ref /tmp/nn-6abd563d6cfa.nnue "<fen>" ["<fen>" ...]
//
// Prints Stockfish's own internal-unit value, which its `eval` command shows as
// "NNUE evaluation  +206 (side to move, internal units)".
//
// What is implemented here, and what is not:
//   * container: complete (docs/sf19-port.md section 1)
//   * K32H3 position-square features: complete
//   * layer stack, activations, skip term, final scaling: complete
//   * FullThreats (59,808) and PP_3Wide (4,560): NOT YET -- their weight blocks are skipped
//     when accumulating. With the real net this makes the value wrong; with a net whose threat
//     and pawn-pair blocks are zeroed (tools/sf19_ablate.py) it must match the oracle exactly.
//     That is the point: the polish of the port is verified one feature set at a time.
#define main engine_main
#include "../chess_engine_nnue.cpp"
#undef main

#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>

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
            const int idx = psqIndex(persp, sq, pc, ksq, block);
            const int8_t* row = &net.psqW[(size_t)idx * L1];
            for (int j = 0; j < L1; ++j) acc[p][j] = (int16_t)(acc[p][j] + row[j]);
        }
        // pawn pairs, in ascending square order so each pair is counted once
        for (int i = 0; i < 64; ++i) {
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
        // threat features are still missing (see the header comment)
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
    if (argc < 3) { printf("usage: %s <net> <fen> [fen...]\n", argv[0]); return 1; }
    std::string err;
    if (!SF19::load(argv[1], err)) { printf("load failed: %s\n", err.c_str()); return 1; }
    printf("network: %s (%d stored stacks)\n", argv[1], SF19::net.storedStacks);
    for (int i = 2; i < argc; ++i) {
        Board b;
        if (!parseFen(b, argv[i])) { printf("bad fen: %s\n", argv[i]); continue; }
        printf("RESULT %d   %-.44s\n", SF19::evaluate(b), argv[i]);
    }
    return 0;
}
