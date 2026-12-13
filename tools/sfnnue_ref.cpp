// Reference implementation of Stockfish 15.1's NNUE evaluator, used to verify the port against a
// locally built Stockfish (tools/make_sf_oracle.sh) before anything touches the engine.
//
//   g++ -O2 -std=c++17 -pthread -o sfnnue_ref tools/sfnnue_ref.cpp
//   ./sfnnue_ref nn-xxxxxxxxxxxx.nnue "<fen>" "<fen>" ...
//
// Every constant and every indexing rule here came from the Stockfish 15.1 source:
//   nnue/features/half_ka_v2_hm.{h,cpp}   feature indices, king buckets, orientation
//   nnue/nnue_feature_transformer.h       accumulator, pair-product transform, psqt
//   nnue/nnue_architecture.h              16/30/32 layer stack, skip connection
//   nnue/layers/*.h                       shifts and clamps
//   nnue/evaluate_nnue.cpp                bucket, final value, adjusted/plain output
// The evaluator prints Stockfish's own "NNUE evaluation ... (white side)" number so the two can be
// diffed directly.
#define main engine_main
#include "../chess_engine_nnue.cpp"
#undef main

#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>

namespace SFEval {

static constexpr int FEATURES = 22528;      // HalfKAv2_hm
static constexpr int LANES = 1024;          // accumulator lanes per perspective (pair product -> 512)
static constexpr int BUCKETS = 8;           // psqt buckets == layer stacks
static constexpr int FC0_OUT = 16;          // FC_0_OUTPUTS (15) + 1 skip output
static constexpr int FC1_IN = 30;           // FC_0_OUTPUTS * 2
static constexpr int FC1_OUT = 32;
static constexpr int FC2_IN = 32;
static constexpr int WEIGHT_SCALE_BITS = 6;
static constexpr int OUTPUT_SCALE = 16;
static constexpr int64_t PAWN_VALUE_EG = 361;   // UCI::NormalizeToPawnValue, so printed values match `eval`

struct Layers {
    int32_t fc0Bias[FC0_OUT];
    int8_t  fc0W[FC0_OUT * LANES];
    int32_t fc1Bias[FC1_OUT];
    int8_t  fc1W[FC1_OUT * FC2_IN];          // 32 rows of 32 (padded input width)
    int32_t fc2Bias;
    int8_t  fc2W[FC2_IN];
};

struct Net {
    int16_t ftBias[LANES];
    std::vector<int16_t> ftW;                // FEATURES * LANES
    std::vector<int32_t> psqt;               // [feature][bucket], BUCKETS interleaved per feature
    Layers stack[BUCKETS];
};

static Net net;

template <typename T>
static bool readArr(std::istream& in, T* dst, size_t n) {
    in.read(reinterpret_cast<char*>(dst), (std::streamsize)(n * sizeof(T)));
    return !in.fail();
}

static bool load(const char* path, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open"; return false; }
    uint32_t version, hash, descLen;
    in.read((char*)&version, 4); in.read((char*)&hash, 4); in.read((char*)&descLen, 4);
    if (version != 0x7AF32F20u) { err = "not the Stockfish <= 15 container"; return false; }
    if (hash != 0x1C102EF2u) { err = "architecture hash mismatch (not the 15.1 architecture)"; return false; }
    std::string desc(descLen, '\0');
    in.read(&desc[0], descLen);
    uint32_t ftHash = 0;
    in.read((char*)&ftHash, 4);
    if (ftHash != 0x7F2344B8u) { err = "feature transformer block hash mismatch"; return false; }
    net.ftW.assign((size_t)FEATURES * LANES, 0);
    net.psqt.assign((size_t)BUCKETS * FEATURES, 0);
    if (!readArr(in, net.ftBias, LANES)) { err = "short read: ft bias"; return false; }
    if (!readArr(in, net.ftW.data(), net.ftW.size())) { err = "short read: ft weights"; return false; }
    if (!readArr(in, net.psqt.data(), net.psqt.size())) { err = "short read: psqt"; return false; }
    for (int b = 0; b < BUCKETS; ++b) {
        uint32_t layerHash = 0;
        in.read((char*)&layerHash, 4);
        if (layerHash != 0x63336A4Au) { err = "layer stack hash mismatch"; return false; }
        Layers& L = net.stack[b];
        if (!readArr(in, L.fc0Bias, FC0_OUT)) return false;
        if (!readArr(in, L.fc0W, FC0_OUT * LANES)) return false;
        if (!readArr(in, L.fc1Bias, FC1_OUT)) return false;
        if (!readArr(in, L.fc1W, FC1_OUT * FC2_IN)) return false;
        if (!readArr(in, &L.fc2Bias, 1)) return false;
        if (!readArr(in, L.fc2W, FC2_IN)) return false;
    }
    if (in.peek() != std::char_traits<char>::eof()) { err = "trailing bytes"; return false; }
    return true;
}

// HalfKAv2_hm: the square is mirrored so that the king always sits on files e-h, and for Black the
// board is rotated. Both perspectives share one 22528-row table.
static inline int orient(int persp, int ksq) {
    return (fileOf(ksq) < 4 ? 7 : 0) ^ (persp == BLACK ? 56 : 0);
}
static inline int kingBucket(int persp, int ksq) {
    const int file = fileOf(ksq) < 4 ? fileOf(ksq) : 7 - fileOf(ksq);
    const int rank = persp == WHITE ? 7 - rankOf(ksq) : rankOf(ksq);
    return 704 * (rank * 4 + file);
}
static inline int pieceSquareOffset(int persp, int color, int type) {
    if (type == PT_KING) return 10 * 64;                       // PS_KING, same for both sides
    return (type * 2 + (color != persp ? 1 : 0)) * 64;
}
static inline int featureIndex(int persp, int pc, int sq, int ksq) {
    return (sq ^ orient(persp, ksq)) + pieceSquareOffset(persp, colorOf(pc), typeOf(pc))
         + kingBucket(persp, ksq);
}

struct Acc {
    int16_t a[2][LANES];
    int32_t psqt[2][BUCKETS];
};

static void refresh(const Board& b, Acc& acc) {
    for (int p = 0; p < 2; ++p) {
        const int ksq = kingSquare(b, p);
        for (int i = 0; i < LANES; ++i) acc.a[p][i] = net.ftBias[i];
        for (int i = 0; i < BUCKETS; ++i) acc.psqt[p][i] = 0;
        for (int sq = 0; sq < 64; ++sq) {
            const int pc = b.mailbox[sq];
            if (pc == EMPTY) continue;
            const int idx = featureIndex(p, pc, sq, ksq);
            const int16_t* row = &net.ftW[(size_t)idx * LANES];
            for (int i = 0; i < LANES; ++i) acc.a[p][i] = (int16_t)(acc.a[p][i] + row[i]);
            // psqt weights are stored per feature, 8 buckets interleaved: psqtWeights[index * PSQTBuckets + k]
            for (int i = 0; i < BUCKETS; ++i) acc.psqt[p][i] += net.psqt[(size_t)idx * BUCKETS + i];
        }
    }
}

static inline int clamp127(int v) { return v < 0 ? 0 : (v > 127 ? 127 : v); }

// Feature transformer output: pair product over the two halves of the accumulator, 512 int8 per
// perspective, side to move first.
static void transform(const Acc& acc, int stm, uint8_t out[LANES]) {
    for (int p = 0; p < 2; ++p) {
        const int persp = p == 0 ? stm : 1 - stm;
        for (int j = 0; j < LANES / 2; ++j) {
            const int a = clamp127(acc.a[persp][j]);
            const int c = clamp127(acc.a[persp][j + LANES / 2]);
            out[p * (LANES / 2) + j] = (uint8_t)(a * c / 128);
        }
    }
}

static int32_t positionalFrom(const Board& b, const uint8_t x[LANES], int bucket) {
    const Layers& L = net.stack[bucket];
    int32_t l0[FC0_OUT];
    for (int o = 0; o < FC0_OUT; ++o) {
        int32_t sum = L.fc0Bias[o];
        const int8_t* row = &L.fc0W[o * LANES];
        for (int j = 0; j < LANES; ++j) sum += (int32_t)row[j] * (int32_t)x[j];
        l0[o] = sum;
    }
    // ClippedReLU and SqrClippedReLU over the same 16 values; fc_1 reads 15 of each, squared first.
    uint8_t x1[FC1_IN];
    for (int i = 0; i < 15; ++i) {
        const int64_t sq = ((int64_t)l0[i] * l0[i]) >> (2 * WEIGHT_SCALE_BITS);
        x1[i] = (uint8_t)std::max<int64_t>(0, std::min<int64_t>(127, sq / 128));
    }
    for (int i = 0; i < 15; ++i) x1[15 + i] = (uint8_t)clamp127(l0[i] >> WEIGHT_SCALE_BITS);

    uint8_t a1[FC1_OUT];
    for (int o = 0; o < FC1_OUT; ++o) {
        int32_t sum = L.fc1Bias[o];
        const int8_t* row = &L.fc1W[o * FC2_IN];
        for (int j = 0; j < FC1_IN; ++j) sum += (int32_t)row[j] * (int32_t)x1[j];
        a1[o] = (uint8_t)clamp127(sum >> WEIGHT_SCALE_BITS);
    }
    int32_t l2 = L.fc2Bias;
    for (int j = 0; j < FC2_IN; ++j) l2 += (int32_t)L.fc2W[j] * (int32_t)a1[j];

    // Stockfish adds a separate "speed-up" output of fc_0 (index FC_0_OUTPUTS) to the final value.
    const int32_t fwd = (int32_t)(((int64_t)l0[15] * (600 * OUTPUT_SCALE)) / (127 * (1 << WEIGHT_SCALE_BITS)));
    return l2 + fwd;
}

// Returns Stockfish's Value: centipawns-ish internal units, from the side to move's point of view.
static int evaluate(const Board& b, bool adjusted) {
    Acc acc;
    refresh(b, acc);
    uint8_t x[LANES];
    transform(acc, b.side, x);
    const int count = popcount(b.allBB);
    int bucket = (count - 1) / 4;
    if (bucket < 0) bucket = 0;
    if (bucket > BUCKETS - 1) bucket = BUCKETS - 1;
    const int32_t positional = positionalFrom(b, x, bucket);
    const int32_t psqt = (acc.psqt[b.side][bucket] - acc.psqt[1 - b.side][bucket]) / 2;
    if (!adjusted) return (int)((psqt + positional) / OUTPUT_SCALE);
    // SF counts the non-pawn material of *both* sides here (pos.non_pawn_material() without a colour)
    int nonPawn = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const int pc = b.mailbox[sq];
        if (pc == EMPTY) continue;
        switch (typeOf(pc)) {
            case PT_KNIGHT: nonPawn += 781; break;
            case PT_BISHOP: nonPawn += 825; break;
            case PT_ROOK:   nonPawn += 1276; break;
            case PT_QUEEN:  nonPawn += 2538; break;
            default: break;
        }
    }
    const int delta = 24 - nonPawn / 9560;
    return (int)(((int64_t)(1024 - delta) * psqt + (int64_t)(1024 + delta) * positional) / (1024 * OUTPUT_SCALE));
}

}  // namespace SFEval

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s <sf-net.nnue> <fen> [fen...]\n", argv[0]);
        return 1;
    }
    std::string err;
    if (!SFEval::load(argv[1], err)) { printf("load failed: %s\n", err.c_str()); return 1; }
    printf("network: %s\n", argv[1]);
    printf("%-58s %10s %10s %10s\n", "fen", "plain", "adjusted", "printed");
    for (int i = 2; i < argc; ++i) {
        Board b;
        if (!parseFen(b, argv[i])) { printf("bad fen: %s\n", argv[i]); continue; }
        const int plain = SFEval::evaluate(b, false);
        const int adj = SFEval::evaluate(b, true);
        const int white = b.side == WHITE ? plain : -plain;
        const double printed = (double)white / (double)SFEval::PAWN_VALUE_EG;
        printf("RESULT %d %d %.2f   %-.40s\n", plain, adj, printed, argv[i]);
    }
    return 0;
}
