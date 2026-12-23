#include <type_traits>
#include <cassert>
#include <random>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>          // AVX2 output-layer dot product (used through a target attribute)
#endif
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#if defined(__aarch64__) && __has_include(<sys/auxv.h>)
#include <sys/auxv.h>          // getauxval(): ASIMD dot-product detection (HWCAP_ASIMDDP)
#define NN_S19_HAVE_AUXV 1
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1u << 20)   // FEAT_DotProd; glibc and musl define it, bionic may not
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <cctype>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <random>
#include <atomic>
#include <thread>
#include <mutex>
#include <memory>
#include <new>
#include <condition_variable>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <functional>
#include <iterator>
#if defined(__linux__)
#include <unistd.h>
#include <sys/mman.h>      // madvise: huge pages for the weight tables
#endif
#ifdef USE_SYZYGY
#include "tbprobe.h"      // Fathom (https://github.com/jdart1/Fathom): tbprobe.c/.h, tbchess.c, tbconfig.h, stdendian.h
#endif


using namespace std;

// Opt-in sampling for sf19profile (build with PROFILE=1). Normal builds compile to empty scopes.
// One 16-call batch per stride batches is timed, with a hashed phase per category/context/window;
// unsampled calls only count. Batching keeps short-call branches predictable. Separate parent contexts
// let exclusive time subtract independently sampled nested work without timing every child of a
// sampled parent. The timer is calibrated once and subtracted.
namespace Sf19Profile {
    enum Category { IncrementalUpdate, RowUpdates, FullRefresh, Transform, Fc0, Fc1, Fc2, MoveGeneration,
                    MakeUnmake, See, AttackDetection, TtProbes, Count };
#ifdef SF19_PROFILE
    static constexpr bool compiled = true;
    struct Stat { uint64_t calls = 0, samples = 0, elapsed = 0; unsigned phase = 0; };
    struct State { bool enabled = false; unsigned stride = 64, shift = 6; int parent = -1; uint64_t clockCost = 0;
                   Stat stats[Count][Count + 1]{}; };
    static thread_local State state;

    static constexpr bool hasChildren(Category c) {
        return c == IncrementalUpdate || c == FullRefresh || c == MoveGeneration || c == MakeUnmake || c == See;
    }
    inline uint32_t mix32(uint32_t x) {
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return x;
    }
    inline uint64_t now() {
        return (uint64_t)chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now().time_since_epoch()).count();
    }
    inline void init(unsigned stride) {
        state = State{};
        state.stride = stride;
        state.shift = 0;
        for (unsigned n = stride; n > 1; n >>= 1) ++state.shift;
        state.clockCost = UINT64_MAX;
        for (int i = 0; i < 128; ++i) {
            const uint64_t a = now(), b = now();
            if (b > a && b - a < state.clockCost) state.clockCost = b - a;
        }
        if (state.clockCost == UINT64_MAX) state.clockCost = 0;
    }
    inline void enable(bool value) { state.enabled = value; }

    __attribute__((noinline)) static void record(Category c, int parent, uint64_t elapsed) {
        const uint64_t work = elapsed > state.clockCost ? elapsed - state.clockCost : 0;
        Stat& s = state.stats[c][parent + 1];
        ++s.samples; s.elapsed += work;
    }
    template<Category C> class Scope {
        int parent = -2;  // -2 disabled, -1 root, otherwise parent category
        uint64_t start = 0;
        bool sampled = false;
    public:
        __attribute__((always_inline)) Scope() {
            if (!state.enabled) return;
            parent = state.parent;
            Stat& s = state.stats[C][parent + 1];
            ++s.calls;
            const unsigned mask = state.stride - 1;
            constexpr unsigned batchShift = 4;
            const unsigned windowMask = (state.stride << batchShift) - 1;
            if (mask && ((s.calls - 1) & windowMask) == 0)
                s.phase = s.calls == 1 ? 0 : mix32((uint32_t)((s.calls - 1) >> (state.shift + batchShift))
                                                     + (C + 1u) * 0x9e3779b9u
                                                     + (unsigned)(parent + 2) * 0x85ebca6bu) & mask;
            sampled = (((s.calls - 1) >> batchShift) & mask) == s.phase;
            if constexpr (hasChildren(C)) state.parent = C;
            if (sampled) start = now();
        }
        __attribute__((always_inline)) ~Scope() {
            if (sampled) record(C, parent, now() - start);
            if constexpr (hasChildren(C)) if (parent != -2) state.parent = parent;
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    };

    inline void report(uint64_t wallNs) {
        static const char* names[Count] = {"incremental update", "row updates", "full refreshes", "transform", "fc0", "fc1",
                                           "fc2", "move generation", "make/unmake", "SEE", "attack detection", "TT probes"};
        ostringstream out;
        out << "\nSF19 profile: 1/" << state.stride << " call sampling (16-call batches; first per context); search-only wall "
            << fixed << setprecision(3) << wallNs / 1e9 << " s; timer " << state.clockCost << " ns\n";
        out << "category              calls     samples   exclusive%  inclusive%  avg incl ns\n";
        double nested[Count]{}, estimates[Count]{};
        uint64_t calls[Count]{}, samples[Count]{};
        for (int c = 0; c < Count; ++c) for (int ctx = 0; ctx <= Count; ++ctx) {
            const Stat& s = state.stats[c][ctx];
            calls[c] += s.calls; samples[c] += s.samples;
            const double estimate = s.samples ? (double)s.elapsed * s.calls / s.samples : 0;
            estimates[c] += estimate;
            if (ctx) nested[ctx - 1] += estimate;
        }
        double total = 0;
        for (int c = 0; c < Count; ++c) {
            const double exclusive = wallNs ? max(0.0, estimates[c] - nested[c]) * 100 / wallNs : 0;
            const double inclusive = wallNs ? estimates[c] * 100 / wallNs : 0;
            total += exclusive;
            out << left << setw(21) << names[c] << right << setw(10) << calls[c] << setw(11) << samples[c]
                << setw(12) << fixed << setprecision(2) << exclusive << setw(12) << inclusive
                << setw(13) << (calls[c] ? estimates[c] / calls[c] : 0) << '\n';
        }
        out << "exclusive total " << fixed << setprecision(2) << total << "%; other/unattributed "
            << (total < 100 ? 100 - total : 0) << "%\n";
        out << "exclusive subtracts sampled nested work; inclusive may overlap. Percentages are estimates.\n";
        out << "Call counts exclude FEN setup/TT reset; SF19 counters retain bench totals. Other includes uninstrumented work/overhead.\n";
        cout << out.str();
    }
#else
    static constexpr bool compiled = false;
    template<Category> struct Scope {};
    inline void init(unsigned) {}
    inline void enable(bool) {}
    inline void report(uint64_t) {}
#endif
}

// Non-aliasing qualifier for the NNUE row-arithmetic helpers. Without it the
// compiler must assume the accumulator may alias the weight rows and refuses to
// vectorise those loops at -O2 (they are the hottest code in the engine).
#if defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__)
#define NN_RESTRICT __restrict
#else
#define NN_RESTRICT
#endif

// Directory of the running executable (with a trailing separator). Used to find the network and
// the opening book next to the binary instead of in whatever directory a GUI started us in.
string execDir;
static string executableDir(const string& argv0) {
    string executable = argv0;
#if defined(__linux__)
    char path[4096];
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path)-1);
    if (n > 0) { path[n] = 0; executable = path; }
#endif
    size_t slash = executable.find_last_of("/\\");
    return slash == string::npos ? string() : executable.substr(0, slash + 1);
}

// ============================================================================
// Basic types
// ============================================================================
typedef uint64_t Bitboard;

static const int WHITE = 0;
static const int BLACK = 1;

enum { WP=0, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK, EMPTY };

enum { PT_PAWN=0, PT_KNIGHT, PT_BISHOP, PT_ROOK, PT_QUEEN, PT_KING };

enum { QUIET=0, DOUBLE_PUSH, CASTLE_K, CASTLE_Q, CAPTURE, EP_CAPTURE, PROMOTION, PROMO_CAPTURE };

static const int WK_SIDE = 1, WQ_SIDE = 2, BK_SIDE = 4, BQ_SIDE = 8;

inline int colorOf(int pc){ return pc < 6 ? WHITE : BLACK; }
inline int typeOf(int pc){ return pc % 6; }
inline int makePiece(int color, int type){ return color == WHITE ? type : type + 6; }

inline int fileOf(int sq){ return sq & 7; }
inline int rankOf(int sq){ return sq >> 3; }
inline Bitboard sqBB(int sq){ return 1ULL << sq; }
inline int popcount(Bitboard b){ return __builtin_popcountll(b); }
inline int bsf(Bitboard b){ return __builtin_ctzll(b); }
inline int bsr(Bitboard b){ return 63 - __builtin_clzll(b); }
inline int pop_lsb(Bitboard &b){ int s = bsf(b); b &= (b-1); return s; }

// ============================================================================
// Move representation
// ============================================================================
struct Move {
    int8_t from, to;
    int8_t piece, captured, promo;
    uint8_t flag;
    
    bool operator==(const Move& o) const {
        return from == o.from && to == o.to && piece == o.piece && promo == o.promo && flag == o.flag;
    }
    bool operator!=(const Move& o) const { return !(*this == o); }
};

static const Move NO_MOVE = { -1, -1, (int8_t)EMPTY, (int8_t)EMPTY, (int8_t)EMPTY, (uint8_t)QUIET };

// A pseudo-legal list can be larger than the legal-move maximum, especially
// in positions with promoted pieces.
constexpr int MAX_MOVES = 512;
struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;
};

// ============================================================================
// Board
// ============================================================================
constexpr int NN_H = 1600;  // largest supported accumulator; the original network still uses 512


// ============================================================================
// Stockfish 19 network: shared with the board
// ============================================================================
// The accumulator update for this network cannot be described by "one piece left, one arrived": a
// threat depends on attack geometry, so the engine keeps the position as it was before the move (one
// pending update at most, exactly like the other networks' lazy update) and works out the difference
// when the accumulators are actually needed. These types live outside the NNUE namespace because the
// board has to hold one of them.
static constexpr int S19_MAX_LOCAL = 192;      // room for a local (per move/refresh diff) feature list

// A threat, perspective-independent: the piece on `from` attacks the piece on `to`. Which feature
// index that is depends on the perspective, which is why enumeration happens once and indexing twice.
struct S19Tuple {
    uint8_t attacker, from, to;
};
// The same, with the attacked piece included, packed so that comparing two of them is one integer
// compare. Those four fields are the whole input of a threat index, so equal keys give equal indices.
// The field order is (attacker, from, to, attacked) on purpose: the enumeration walks attackers in
// ascending code order and, within one, its squares and their targets in ascending order, so the list
// comes out sorted already -- a whole list of keys needs no sort before it is merged with the other.
static inline uint32_t s19ThreatKey(const S19Tuple& t, int attacked) {
    return ((uint32_t)t.attacker << 17) | ((uint32_t)t.from << 11) | ((uint32_t)t.to << 5) | (uint32_t)attacked;
}

struct Board {
    Bitboard pieceBB[12]{};
    Bitboard colorBB[2]{};
    Bitboard allBB = 0;
    int mailbox[64]{};
    int side = 0;
    int castleRights = 0;
    int epSquare = 0;
    int halfmoveClock = 0;
    int fullmoveNumber = 0;
    uint64_t hash = 0;
    // Lazy NNUE update: inside the search a move only RECORDS what changed (nnPend); the accumulators are
    // brought up to date the first time they are needed (flush). Moves that get pruned never pay for it.
    struct NNPend { int sub1Pc = 0, sub1Sq = 0, sub2Pc = -1, sub2Sq = 0, addPc = 0, addSq = 0; int16_t (*save)[NN_H] = nullptr; int64_t* savePsqt = nullptr; bool valid = false; };
    mutable int16_t (*nnAcc)[NN_H] = nnAccBuf;    // points at nnAccBuf or active Undo ply slot
    alignas(16) mutable int16_t nnAccBuf[2][NN_H]{}; // embedded NNUE accumulators (fallback / root slot)
    mutable int64_t nnPsqt[2]{};             // v3 linear feature sums, in 1/256 cp
    mutable NNPend nnPend;
    Move nnS19Move{};                         // pending SF19 move; its pre-position is recovered only at flush
    bool nnLazy = false;                         // true only while searchRoot runs on this board

    Board() = default;
    Board(const Board& o) { copyFrom(o); }
    Board& operator=(const Board& o) { if (this != &o) copyFrom(o); return *this; }
    void copyFrom(const Board& o) {
        memcpy(pieceBB, o.pieceBB, sizeof(pieceBB));
        memcpy(colorBB, o.colorBB, sizeof(colorBB));
        allBB = o.allBB;
        memcpy(mailbox, o.mailbox, sizeof(mailbox));
        side = o.side;
        castleRights = o.castleRights;
        epSquare = o.epSquare;
        halfmoveClock = o.halfmoveClock;
        fullmoveNumber = o.fullmoveNumber;
        hash = o.hash;
        nnAcc = nnAccBuf;
        memcpy(nnAccBuf, o.nnAcc, sizeof(nnAccBuf));
        memcpy(nnPsqt, o.nnPsqt, sizeof(nnPsqt));
        nnPend = o.nnPend;
        nnPend.save = nullptr;
        nnPend.savePsqt = nullptr;
        nnPend.valid = false;
        nnS19Move = o.nnS19Move;
        nnLazy = o.nnLazy;
    }
};

struct Undo {
    alignas(16) int16_t nnAcc[2][NN_H];   // ply-indexed NNUE accumulator slot (activated via Board::nnAcc pointer)
    int16_t (*prevAcc)[NN_H] = nullptr;   // parent accumulator slot restored by unmakeMove with zero copy
    int64_t nnPsqt[2];
    int castleRights;
    int epSquare;
    int halfmoveClock;
    int fullmoveNumber;
    uint64_t hashBefore;
};

struct NullUndo {
    int epSquare;
    uint64_t hash;
};

// Accumulator copies, defined next to makeMove (they need the network's width and family).
inline size_t nnAccBytes();
inline void nnSaveAcc(const Board& b, int16_t (*dst)[NN_H]);
inline void nnLoadAcc(Board& b, const int16_t (*src)[NN_H]);

// ============================================================================
// Precomputed attack tables & LMR Table
// ============================================================================
Bitboard KNIGHT_ATT[64];
Bitboard KING_ATT[64];
Bitboard PAWN_ATT[2][64];
Bitboard RAY[8][64];               // 0:N 1:S 2:E 3:W 4:NE 5:NW 6:SE 7:SW
const bool RAY_POS[8] = { true,false,true,false,true,true,false,false };

Bitboard FILE_MASKS[8];
Bitboard RANK_MASKS[8];
Bitboard ADJ_FILE_MASKS[8];
Bitboard WHITE_PASSED_MASK[64];
Bitboard BLACK_PASSED_MASK[64];

int LMR_TABLE[64][256];

// Tunable search constants, exposed as UCI spin options for SPSA tuning
// (see tune.py). Defaults are the long-standing hand-set values; keep the
// "option name ..." defaults in the UCI handshake in sync with these.
int optLMRDiv100 = 225;        // LMR table divisor x100 (2.25)
int optFutilityMargin = 120;   // futility pruning margin per depth
int optRFPMargin = 120;        // reverse futility (static null-move) margin per depth
int optNullMoveBase = 3;       // null-move reduction base R
int optAspirationWindow = 30;  // initial aspiration window (cp)
int optSeePruneCoeff = 90;     // SEE pruning threshold coeff (x depth)
int optQuietSeeCoeff = 24;     // quiet SEE pruning coeff (x depth^2)
int optHistPruneCoeff = 3500;  // history pruning threshold coeff (x depth)

void buildLMRTable(){
    const double div = optLMRDiv100 / 100.0;
    for (int d=0; d<64; d++) {
        for (int m=0; m<256; m++) {
            LMR_TABLE[d][m] = 0;
            if (d > 0 && m > 0) {
                LMR_TABLE[d][m] = (int)(0.5 + log(d) * log(m) / div);
            }
        }
    }
}

static void initMagics(bool isRook);

void initTables(){
    // Attacks
    int kdr[8]={1,1,-1,-1,2,2,-2,-2};
    int kdf[8]={2,-2,2,-2,1,-1,1,-1};
    int kidr[8]={1,1,0,-1,-1,-1,0,1};
    int kidf[8]={0,1,1,1,0,-1,-1,-1};
    for (int sq=0; sq<64; sq++){
        int r = rankOf(sq), f = fileOf(sq);
        Bitboard kn=0;
        for (int i=0;i<8;i++){ int rr=r+kdr[i], ff=f+kdf[i]; if(rr>=0&&rr<8&&ff>=0&&ff<8) kn |= sqBB(rr*8+ff); }
        KNIGHT_ATT[sq]=kn;
        Bitboard ki=0;
        for (int i=0;i<8;i++){ int rr=r+kidr[i], ff=f+kidf[i]; if(rr>=0&&rr<8&&ff>=0&&ff<8) ki |= sqBB(rr*8+ff); }
        KING_ATT[sq]=ki;
        Bitboard wp=0;
        if (r+1<8){ if (f-1>=0) wp|=sqBB((r+1)*8+f-1); if (f+1<8) wp|=sqBB((r+1)*8+f+1); }
        PAWN_ATT[WHITE][sq]=wp;
        Bitboard bp=0;
        if (r-1>=0){ if (f-1>=0) bp|=sqBB((r-1)*8+f-1); if (f+1<8) bp|=sqBB((r-1)*8+f+1); }
        PAWN_ATT[BLACK][sq]=bp;
    }
    int dr[8]={1,-1,0,0,1,1,-1,-1};
    int df[8]={0,0,1,-1,1,-1,1,-1};
    for (int sq=0; sq<64; sq++){
        int r0=rankOf(sq), f0=fileOf(sq);
        for (int d=0; d<8; d++){
            Bitboard ray=0;
            int r=r0+dr[d], f=f0+df[d];
            while (r>=0&&r<8&&f>=0&&f<8){ ray|=sqBB(r*8+f); r+=dr[d]; f+=df[d]; }
            RAY[d][sq]=ray;
        }
    }
    for (int f=0; f<8; f++){ Bitboard m=0; for(int r=0;r<8;r++) m|=sqBB(r*8+f); FILE_MASKS[f]=m; }
    for (int r=0; r<8; r++){ Bitboard m=0; for(int f=0;f<8;f++) m|=sqBB(r*8+f); RANK_MASKS[r]=m; }
    for (int f=0; f<8; f++){ Bitboard m=0; if(f-1>=0) m|=FILE_MASKS[f-1]; if(f+1<8) m|=FILE_MASKS[f+1]; ADJ_FILE_MASKS[f]=m; }
    for (int sq=0; sq<64; sq++){
        int r=rankOf(sq), f=fileOf(sq);
        Bitboard wm=0;
        for (int rr=r+1; rr<8; rr++) for (int ff=f-1; ff<=f+1; ff++) if (ff>=0&&ff<8) wm|=sqBB(rr*8+ff);
        WHITE_PASSED_MASK[sq]=wm;
        Bitboard bm=0;
        for (int rr=r-1; rr>=0; rr--) for (int ff=f-1; ff<=f+1; ff++) if (ff>=0&&ff<8) bm|=sqBB(rr*8+ff);
        BLACK_PASSED_MASK[sq]=bm;
    }
    
    // Magic bitboards (uses RAY, initialized above).
    initMagics(false);
    initMagics(true);

    // LMR Table (built from optLMRDiv100; rebuilt when LMRDivisor changes)
    buildLMRTable();
}

inline Bitboard slideAttack(int d, int sq, Bitboard occ){
    Bitboard ray = RAY[d][sq];
    Bitboard blockers = ray & occ;
    if (blockers) {
        int bsq = RAY_POS[d] ? bsf(blockers) : bsr(blockers);
        ray &= ~RAY[d][bsq];
    }
    return ray;
}

// Fancy magic bitboards (861 KB total: 42 KB bishop + 819 KB rook).
struct Magic {
    Bitboard* attacks;
    Bitboard mask;
    Bitboard magic;
    int shift;
};
static Bitboard BISHOP_TABLE[5248];
static Bitboard ROOK_TABLE[102400];
static Magic BISHOP_MAGICS[64];
static Magic ROOK_MAGICS[64];

static const Bitboard BISHOP_MAGIC_NUMS[64] = {
    0x0002200125020088ULL, 0x1020124200610400ULL, 0x4004410409030201ULL, 0x8018160042002100ULL,
    0x8711114011450020ULL, 0x0800822022000402ULL, 0x04264208600a0480ULL, 0x0040240208010880ULL,
    0x120120021002008aULL, 0x0000901122040c40ULL, 0x1020040802084604ULL, 0x0800482080201002ULL,
    0x2080020211800881ULL, 0x2004111002900000ULL, 0x0081112082202048ULL, 0x0004022108223022ULL,
    0x0041940408080126ULL, 0x1208402401142400ULL, 0x0044023220240300ULL, 0x4004000840132000ULL,
    0x0012001012100516ULL, 0x0101000200424200ULL, 0xc10450008a082014ULL, 0x1342408204440409ULL,
    0x0110100008608100ULL, 0x8122100408012830ULL, 0x01284800a1080102ULL, 0x1114080004a02040ULL,
    0x000d001011004002ULL, 0x0004820054880400ULL, 0x0201020100421080ULL, 0x001200208c440240ULL,
    0x20042220128a2000ULL, 0x000a1a4300200800ULL, 0x0040105000880080ULL, 0x0080510800040040ULL,
    0x0008042440440100ULL, 0x9110100880811041ULL, 0x0028084900284120ULL, 0x8401040480843200ULL,
    0x0004420210004020ULL, 0x0004020802100400ULL, 0x0008082088001020ULL, 0x2804442204200800ULL,
    0x1200404092000100ULL, 0x0040180800400820ULL, 0x4005100401014042ULL, 0xc028085903422020ULL,
    0x1010841120108000ULL, 0x0200208828484000ULL, 0x2004221084040003ULL, 0x03090100c20a0000ULL,
    0x400000200b440004ULL, 0x2000a88318020444ULL, 0x101022082814800dULL, 0x0802080825204090ULL,
    0x0000803101104012ULL, 0x0420408048080528ULL, 0x21000040440a2100ULL, 0x2280102040840400ULL,
    0x0004000020204100ULL, 0x4000002224900080ULL, 0x0000041002080108ULL, 0x0008221004011093ULL
};
static const Bitboard ROOK_MAGIC_NUMS[64] = {
    0x2180108000204002ULL, 0x0240002000100448ULL, 0x0880100080082005ULL, 0x2080060800100080ULL,
    0xb200020110042008ULL, 0x2100010002080400ULL, 0x0080010002000080ULL, 0x01000284a0420900ULL,
    0x2000800080400030ULL, 0x0011400140201001ULL, 0x1002001422008040ULL, 0x8022804802801000ULL,
    0x1105000800050010ULL, 0x0088800400800201ULL, 0x4004000148100244ULL, 0x200180007c800100ULL,
    0x0080004000402008ULL, 0x0020084010004022ULL, 0x8008410017002001ULL, 0x04a0808008001000ULL,
    0x0800828004000800ULL, 0x400081800c000a00ULL, 0x00475c0008100229ULL, 0x11809a0004008041ULL,
    0x01c4400480012180ULL, 0x0000400180200080ULL, 0x2000410100200010ULL, 0x0010010100102408ULL,
    0x0201000500100800ULL, 0x0430020080800400ULL, 0x0040420400080110ULL, 0x0022c40a000280c5ULL,
    0x2100400020800098ULL, 0x02e0100044400020ULL, 0x0090002400e00800ULL, 0x4000400822001200ULL,
    0x8002080005001100ULL, 0x0001000401000208ULL, 0x1010821004000108ULL, 0x00288100a2000044ULL,
    0x0001008000410020ULL, 0x0040402010004000ULL, 0x8152008040220012ULL, 0x0428008010008008ULL,
    0x8001000800110004ULL, 0x0002001020040400ULL, 0x8000211082040008ULL, 0x0800024904820024ULL,
    0x1280084000201040ULL, 0x0220400020810900ULL, 0x0000100080200880ULL, 0x00001000200d0100ULL,
    0x4108020040040040ULL, 0x8148040002008080ULL, 0x0010800200010080ULL, 0x0446040100608200ULL,
    0x0208c01021048001ULL, 0x0401c00058802501ULL, 0x1000200040090011ULL, 0x4061002010010409ULL,
    0x0116000c10282026ULL, 0x000100020400080bULL, 0x00000702300800c4ULL, 0x14240040240c8102ULL
};

static Bitboard magicMask(int sq, bool isRook) {
    Bitboard m = 0;
    int r = rankOf(sq), f = fileOf(sq);
    if (isRook) {
        for (int rr = r + 1; rr < 7; ++rr) m |= sqBB(rr * 8 + f);
        for (int rr = r - 1; rr > 0; --rr) m |= sqBB(rr * 8 + f);
        for (int ff = f + 1; ff < 7; ++ff) m |= sqBB(r * 8 + ff);
        for (int ff = f - 1; ff > 0; --ff) m |= sqBB(r * 8 + ff);
    } else {
        for (int rr = r + 1, ff = f + 1; rr < 7 && ff < 7; ++rr, ++ff) m |= sqBB(rr * 8 + ff);
        for (int rr = r + 1, ff = f - 1; rr < 7 && ff > 0; ++rr, --ff) m |= sqBB(rr * 8 + ff);
        for (int rr = r - 1, ff = f + 1; rr > 0 && ff < 7; --rr, ++ff) m |= sqBB(rr * 8 + ff);
        for (int rr = r - 1, ff = f - 1; rr > 0 && ff > 0; --rr, --ff) m |= sqBB(rr * 8 + ff);
    }
    return m;
}

static void initMagics(bool isRook) {
    Magic* magics = isRook ? ROOK_MAGICS : BISHOP_MAGICS;
    const Bitboard* nums = isRook ? ROOK_MAGIC_NUMS : BISHOP_MAGIC_NUMS;
    Bitboard* table = isRook ? ROOK_TABLE : BISHOP_TABLE;
    size_t offset = 0;
    for (int sq = 0; sq < 64; ++sq) {
        Bitboard mask = magicMask(sq, isRook);
        int bits = popcount(mask);
        int size = 1 << bits;
        Magic& mg = magics[sq];
        mg.attacks = table + offset;
        mg.mask = mask;
        mg.magic = nums[sq];
        mg.shift = 64 - bits;
        offset += (size_t)size;
#ifndef NDEBUG
        for (int i = 0; i < size; ++i) mg.attacks[i] = ~0ULL;
#endif
        Bitboard sub = 0;
        do {
            Bitboard att = isRook
                ? (slideAttack(0,sq,sub)|slideAttack(1,sq,sub)|slideAttack(2,sq,sub)|slideAttack(3,sq,sub))
                : (slideAttack(4,sq,sub)|slideAttack(5,sq,sub)|slideAttack(6,sq,sub)|slideAttack(7,sq,sub));
            size_t idx = (size_t)((sub * mg.magic) >> mg.shift);
            assert(mg.attacks[idx] == ~0ULL || mg.attacks[idx] == att);
            mg.attacks[idx] = att;
            sub = (sub - mask) & mask;
        } while (sub);
    }
    assert(offset == (isRook ? 102400u : 5248u));
}

inline Bitboard getRookAttacks(int sq, Bitboard occ){
    const Magic& mg = ROOK_MAGICS[sq];
    return mg.attacks[((occ & mg.mask) * mg.magic) >> mg.shift];
}
inline Bitboard getBishopAttacks(int sq, Bitboard occ){
    const Magic& mg = BISHOP_MAGICS[sq];
    return mg.attacks[((occ & mg.mask) * mg.magic) >> mg.shift];
}
inline Bitboard getQueenAttacks(int sq, Bitboard occ){
    return getRookAttacks(sq,occ)|getBishopAttacks(sq,occ);
}

// ============================================================================
// Zobrist hashing
// ============================================================================
uint64_t zKey[12][64];
uint64_t zSide;
uint64_t zCastle[16];
uint64_t zEP[8];
uint64_t zRule50[101];
bool hasLegalEnPassant(const Board& b);

void initZobrist(){
    mt19937_64 rng(0x9E3779B97F4A7C15ULL);
    for (int p=0;p<12;p++) for (int s=0;s<64;s++) zKey[p][s]=rng();
    zSide=rng();
    for (int i=0;i<16;i++) zCastle[i]=rng();
    for (int i=0;i<8;i++) zEP[i]=rng();
    for (auto &key : zRule50) key = rng();
}

uint64_t computeHash(const Board& b){
    uint64_t h=0;
    for (int sq=0; sq<64; sq++){ int pc=b.mailbox[sq]; if (pc!=EMPTY) h ^= zKey[pc][sq]; }
    if (b.side==BLACK) h ^= zSide;
    h ^= zCastle[b.castleRights];
    if (hasLegalEnPassant(b)) h ^= zEP[fileOf(b.epSquare)];
    return h;
}

// ============================================================================
// Board helpers
// ============================================================================
inline void updateOccupancies(Board& b){
    b.colorBB[WHITE] = b.pieceBB[WP]|b.pieceBB[WN]|b.pieceBB[WB]|b.pieceBB[WR]|b.pieceBB[WQ]|b.pieceBB[WK];
    b.colorBB[BLACK] = b.pieceBB[BP]|b.pieceBB[BN]|b.pieceBB[BB]|b.pieceBB[BR]|b.pieceBB[BQ]|b.pieceBB[BK];
    b.allBB = b.colorBB[WHITE]|b.colorBB[BLACK];
}

inline int kingSquare(const Board& b, int side){ return bsf(b.pieceBB[makePiece(side, PT_KING)]); }

namespace NNUE { void refresh(Board& b); }   // defined further down

void setupStartPosition(Board& b){
    for (int i=0;i<12;i++) b.pieceBB[i]=0;
    for (int i=0;i<64;i++) b.mailbox[i]=EMPTY;
    auto place=[&](int pc,int sq){ b.pieceBB[pc]|=sqBB(sq); b.mailbox[sq]=pc; };
    place(WR,0); place(WN,1); place(WB,2); place(WQ,3); place(WK,4); place(WB,5); place(WN,6); place(WR,7);
    for (int f=0; f<8; f++) place(WP, 8+f);
    for (int f=0; f<8; f++) place(BP, 48+f);
    place(BR,56); place(BN,57); place(BB,58); place(BQ,59); place(BK,60); place(BB,61); place(BN,62); place(BR,63);
    b.side=WHITE;
    b.castleRights = WK_SIDE|WQ_SIDE|BK_SIDE|BQ_SIDE;
    b.epSquare=-1;
    b.halfmoveClock=0;
    b.fullmoveNumber=1;
    updateOccupancies(b);
    b.hash=computeHash(b);
    NNUE::refresh(b);
}

// The occupancy and the enemy pawns are parameters so that a caller can ask about a position that
// does not exist on the board (the en passant capture moves two pawns at once); every other piece
// of `bySide` is taken from the board as it stands.
inline bool isSquareAttacked(const Board& b, int sq, int bySide, Bitboard occ, Bitboard pawns){
    Sf19Profile::Scope<Sf19Profile::AttackDetection> profile;
    if (PAWN_ATT[1-bySide][sq] & pawns) return true;
    if (KNIGHT_ATT[sq] & b.pieceBB[makePiece(bySide,PT_KNIGHT)]) return true;
    if (KING_ATT[sq] & b.pieceBB[makePiece(bySide,PT_KING)]) return true;
    if (getBishopAttacks(sq,occ) & (b.pieceBB[makePiece(bySide,PT_BISHOP)] | b.pieceBB[makePiece(bySide,PT_QUEEN)])) return true;
    if (getRookAttacks(sq,occ) & (b.pieceBB[makePiece(bySide,PT_ROOK)] | b.pieceBB[makePiece(bySide,PT_QUEEN)])) return true;
    return false;
}
inline bool isSquareAttacked(const Board& b, int sq, int bySide){
    return isSquareAttacked(b, sq, bySide, b.allBB, b.pieceBB[makePiece(bySide,PT_PAWN)]);
}
inline bool isInCheck(const Board& b, int side){ return isSquareAttacked(b, kingSquare(b,side), 1-side); }

// FIDE repetition identity includes en passant only when it is a legal move,
// including the case where removing both pawns exposes the moving king.
bool hasLegalEnPassant(const Board& b) {
    int to = b.epSquare;
    if (to < 0 || to >= 64 || b.mailbox[to] != EMPTY) return false;
    int us = b.side, them = 1-us, cap = to + (us == WHITE ? -8 : 8);
    if (cap < 0 || cap >= 64 || b.mailbox[cap] != makePiece(them, PT_PAWN)) return false;
    Bitboard candidates = PAWN_ATT[them][to] & b.pieceBB[makePiece(us, PT_PAWN)];
    if (!candidates) return false;
    // Only two squares of the occupancy change and exactly one enemy piece leaves the board, so ask
    // the attack test about that hypothetical position directly. Copying the Board to do it copies
    // the accumulators with it -- tens of kilobytes, for a test that a few bitboards answer exactly.
    const int ksq = kingSquare(b, us);
    const Bitboard theirPawns = b.pieceBB[makePiece(them, PT_PAWN)] & ~sqBB(cap);
    while (candidates) {
        const int from = pop_lsb(candidates);
        const Bitboard occ = b.allBB ^ sqBB(from) ^ sqBB(cap) ^ sqBB(to);
        if (!isSquareAttacked(b, ksq, them, occ, theirPawns)) return true;
    }
    return false;
}

// ============================================================================
// NNUE adapters: original 512 v2/v3 and Renegade 1.3.1's 1600-neuron network.
// File layout of the original nnue_512.bin (little-endian):
//   header : "NNUE", version(=2), inputs, hidden, QA, QB, scale, buckets   (8 x 4 bytes = 32 bytes)
//   ftW    : int16[768*512]            (input-major: row = feature, 512 values each)
//   ftB    : int16[512]
//   outW   : int16[buckets*1024]       (per bucket: first 512 = side to move, last 512 = opponent)
//   outB   : int32[buckets]
//   v3 only: psqtW int32[768], each weight in 1/256 centipawns; v2 has an implicit zero path.
//   The side-to-move score adds (sum(psqtW[us]) - sum(psqtW[them])) / 512, truncating toward zero.
// Output bucket (only when the file has 8 buckets): clamp((number of pieces on the board - 2) / 4, 0, 7).
// Feature index (per perspective): (piece is opponent's ? 384 : 0) + pieceType*64 + square,
//   where for the Black perspective the square is flipped vertically (sq ^ 56).
// Output is in centipawns from the SIDE TO MOVE's point of view.
//
// Incremental update: Board::nnAcc[perspective][512] always holds (bias + sum of the weight rows of
// every piece on the board) while NNUE::enabled is true. clearPiece()/setPiece() add/subtract one
// weight row per perspective, so every kind of move (capture, castling, en passant, promotion)
// and every unmake is covered automatically. Null moves do not change the accumulators.
// ============================================================================
namespace NNUE {
    static const int INPUTS = 768, HIDDEN = 512, QA = 255, QB = 256, SCALE = 400, MAX_BUCKETS = 8;

    struct Net {
        int16_t ftW[INPUTS * HIDDEN];
        int16_t ftB[HIDDEN];
        int16_t outW[MAX_BUCKETS * 2 * HIDDEN];   // per bucket: [side to move | opponent]
        int32_t outB[MAX_BUCKETS];
    };
    static_assert(sizeof(Net) == 2 * (INPUTS * HIDDEN + HIDDEN + MAX_BUCKETS * 2 * HIDDEN) + 4 * MAX_BUCKETS, "unexpected NNUE struct size (padding?)");

    // Renegade 1.3.1 network format and feature indexing, derived from
    // Renegade (c) 2022-2026 Krisztian Peocz, MIT; see LICENSE-Renegade.txt.
    // Its raw binary has no header, so accept only the exact known file size.
    static constexpr int RH = 1600, RB = 14;
    static constexpr long R_SIZE = 34460864;
    struct RenegadeNet {
        int16_t ftW[RB * INPUTS * RH];
        int16_t ftB[RH];
        int16_t outW[8 * 2 * RH];
        int16_t outB[8];
    };
    static RenegadeNet* renegade = nullptr;
    static bool isRenegade = false;
    static bool rSimdSafe = false;
    static Net* net = nullptr;
    static int32_t psqtW[INPUTS]{};
    static bool loaded = false;
    static string loadedPath;
    static int buckets = 1;         // output buckets in the loaded file (1 or 8)
    static bool useNNUE = true;     // user switch (UCI option UseNNUE)
    static bool enabled = false;    // loaded && useNNUE : the only flag the hot paths look at

    inline void updateEnabled() { enabled = loaded && useNNUE; }
    // Lanes per perspective that the loaded network actually uses. An accumulator copy only has to
    // cover that many instead of the NN_H lanes reserved for the widest (Renegade) network: 4 KB per
    // move instead of 6.4 KB with a Stockfish network.
    static int accWidth = HIDDEN;

    // ========================================================================
    // Stockfish 19 networks ("nn-6abd563d6cfa.nnue" and its siblings)
    //
    // Nothing like the two networks above. The feature transformer is 1024 wide and is fed by three
    // unrelated feature sets that share one index space: 67,584 position-square features (K32H3),
    // 59,808 threat features ("the piece on this square attacks the piece on that square") and 4,560
    // pawn-pair features (PP_3Wide). The output is 192 possible layer stacks of 32/32/1 chosen by
    // material, the activation is a product of the two clamped halves of the accumulator, and there
    // is no position-square-table term at all.
    //
    // The file format announces itself (a version word and an architecture hash), so it is detected
    // from the bytes rather than by name, and the Renegade and 768-input paths above are untouched.
    // Every constant below was pinned down against Stockfish itself; docs/sf19-port.md has the
    // verification ladder and tools/sf19_ref.cpp is the straight-line reference this was taken from.
    // ========================================================================
    static constexpr int S19_L = 1024;                  // feature transformer width
    static constexpr int S19_HALF = S19_L / 2;
    static constexpr int S19_L2 = 32, S19_L3 = 32;      // first and second hidden layers
    static constexpr int S19_FC0_GROUPS = S19_L / 4, S19_FC0_PACKED_GROUP = S19_L2 * 4;
    static constexpr int S19_THREATS = 59808;
    static constexpr int S19_PAIRS = 4560;
    static constexpr int S19_PAIR_BASE = S19_THREATS;   // pairs are indexed right after the threats
    static constexpr int S19_PSQ = 67584, S19_PSQ_BLOCK = 22528;   // 3 material blocks * 22528
    static constexpr int S19_RAW_STACKS = 192;
    static constexpr uint32_t S19_VERSION = 0x6A448AFAu, S19_ARCH = 0x9A4FCB66u;
    static constexpr int S19_FT_MAX = 255, S19_HIDDEN_ONE = 128;

    static inline void* s19AllocAligned(size_t bytes, size_t align = 64) {
#if defined(_WIN32)
        void* p = _aligned_malloc(bytes, align);
        if (!p) throw std::bad_alloc();
        return p;
#else
        void* p = nullptr;
        if (posix_memalign(&p, align, bytes) != 0 || !p) throw std::bad_alloc();
        return p;
#endif
    }
    static inline void s19FreeAligned(void* p) {
#if defined(_WIN32)
        _aligned_free(p);
#else
        free(p);
#endif
    }

    struct S19Stack {                                   // 35,204 bytes once the stack hash is skipped
        int32_t fc0b[S19_L2];
        int8_t  fc0w[S19_L2 * S19_L];
        int32_t fc1b[S19_L3];
        int8_t  fc1w[S19_L3 * 2 * S19_L2];
        int32_t fc2b;
        int8_t  fc2w[2 * S19_L2 + 2 * S19_L3];
    };
    static_assert(sizeof(S19Stack) == 35204, "unexpected Stockfish 19 stack size");

    // Compact, 64-byte-aligned hot fields separated from the 32 KB fc0w matrix so active fc1/fc2
    // weights and biases share a tight 2.4 KB stride (instead of striding across 35 KB stacks).
    struct alignas(64) S19HotStack {
        int32_t fc0b[S19_L2];
        int32_t fc1b[S19_L3];
        int8_t  fc1w[S19_L3 * 2 * S19_L2];
        int8_t  fc2w[2 * S19_L2 + 2 * S19_L3];
        int32_t fc2b;
    };
    static_assert(alignof(S19HotStack) == 64, "S19HotStack must be 64-byte aligned");
    static_assert(sizeof(S19HotStack) % 64 == 0, "S19HotStack stride must be a multiple of 64 bytes");

    struct S19Net {
        int16_t ftBias[S19_L];
        int8_t* threatW = nullptr;                    // [59808][1024], already ordered as the feature index
        int8_t* pairW = nullptr;                      // [ 4560][1024]
        int8_t* psqW = nullptr;                       // [67584][1024]
        uint16_t fallback[S19_RAW_STACKS];  // raw stack -> raw stack (the file stores the roots)
        int layerStack[S19_RAW_STACKS];     // raw stack -> stored stack
        int storedStacks;
        S19Stack* stacks = nullptr;
        S19HotStack* hotStacks = nullptr;
        int8_t* fc0SparseW = nullptr;  // [stored stack][256 groups][32 outputs][4 bytes], for ARM sparse

        S19Net() = default;
        S19Net(const S19Net&) = delete;
        S19Net& operator=(const S19Net&) = delete;
        ~S19Net() {
            s19FreeAligned(threatW);
            s19FreeAligned(pairW);
            s19FreeAligned(psqW);
            delete[] stacks;
            s19FreeAligned(hotStacks);
            s19FreeAligned(fc0SparseW);
        }
    };
    static unique_ptr<S19Net> s19;
    static bool isSf19 = false;
    static thread_local uint64_t s19StatRefresh = 0, s19StatEval = 0, s19StatEvalFull = 0,
                s19StatMoves = 0, s19StatRows = 0, s19StatRowsRead = 0;
    static thread_local uint64_t s19StatFinnyHits = 0, s19StatFinnyMisses = 0,
                s19StatFinnyFallbacks = 0, s19StatFinnySame = 0,
                s19StatRefreshRows = 0, s19StatRefreshRowsRead = 0;
    static bool s19FinnyEnabled = true, s19FinnyStatsEnabled = false;
    static std::atomic<uint64_t> s19FinnyGeneration{1};
    static void s19InitFinny() {
        const char* v = getenv("NN_FINNY");
        if (v && *v) {
            if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0) s19FinnyEnabled = false;
            else if (strcmp(v, "1") == 0 || strcmp(v, "on") == 0) s19FinnyEnabled = true;
            else cerr << "info string NN_FINNY=" << v << " ignored (1 or 0)" << endl;
        }
        v = getenv("NN_FINNY_STATS");
        if (v && *v && strcmp(v, "0") != 0 && strcmp(v, "off") != 0) s19FinnyStatsEnabled = true;
    }

    // Pack four bytes per output for each aligned input group. Each 16-byte vector then contains
    // four outputs, so ARM DotProd can accumulate four outputs in parallel for one nonzero group.
    static void s19PackFc0(const int8_t* rowMajor, int8_t* packed) {
        for (int g = 0; g < S19_FC0_GROUPS; ++g) for (int o = 0; o < S19_L2; ++o)
            memcpy(packed + g * S19_FC0_PACKED_GROUP + o * 4, rowMajor + o * S19_L + g * 4, 4);
    }
    enum S19Fc0SparseMode { S19Fc0SparseAuto, S19Fc0SparseOn, S19Fc0SparseOff };
    static S19Fc0SparseMode s19Fc0SparseMode = S19Fc0SparseAuto;
    static int s19Fc0SparseMin = 64;  // 25% zero groups; dense fallback below this threshold
    static int s19Fc0PfMode = 2;      // ARM64 sparse fc0 prefetch: 0=off, 1=1-line d2, 2=2-line d2, 4=2-line d4
    static void s19InitFc0Sparse() {
        const char* v = getenv("NN_FC0_SPARSE");
        if (v && *v) {
            if (strcmp(v, "auto") == 0) s19Fc0SparseMode = S19Fc0SparseAuto;
            else if (strcmp(v, "1") == 0 || strcmp(v, "on") == 0 || strcmp(v, "sparse") == 0) s19Fc0SparseMode = S19Fc0SparseOn;
            else if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "dense") == 0) s19Fc0SparseMode = S19Fc0SparseOff;
            else cerr << "info string NN_FC0_SPARSE=" << v << " ignored (auto, 1 or 0)" << endl;
        }
        v = getenv("NN_FC0_SPARSE_MIN");
        if (v && *v) {
            const int n = atoi(v);
            if (n >= 0 && n <= S19_FC0_GROUPS) s19Fc0SparseMin = n;
            else cerr << "info string NN_FC0_SPARSE_MIN=" << v << " ignored (0..256)" << endl;
        }
        v = getenv("NN_FC0_PF");
        if (v && *v) {
            const int n = atoi(v);
            if (n == 0 || n == 1 || n == 2 || n == 4) s19Fc0PfMode = n;
            else cerr << "info string NN_FC0_PF=" << v << " ignored (0, 1, 2 or 4)" << endl;
        }
    }

    // AArch64 always has NEON, but keep an explicit portable escape hatch for testing and A/B runs.
    // NN_NO_DOTPROD only disables the optional dot-product extension, not plain NEON.
    static bool s19UseNeon() {
#if defined(__aarch64__) && defined(__ARM_NEON)
        static const bool ok = [] {
            const char* off = getenv("NN_NO_NEON");
            return !(off && *off && *off != '0');
        }();
        return ok;
#else
        return false;
#endif
    }

    // ------------------------------------------------------------------------
    // How many 64-byte lines of each weight row the row batches prefetch. Four is the default;
    // NN_PREFETCH_LINES can ask for 8 or 16 (a row is 16 lines / 1024 bytes). Read once at startup.
    // split prefetches during feature discovery and only the remaining rows immediately before
    // applying; both also repeats the early rows (the old behavior), batch waits until application,
    // and off disables hints. ahead4/8/16 use chunked lookahead without discovery prefetching.
    // ARM64 defaults to ahead4 + 2-line (128B) prefetch (measured fastest on tablet with the fused
    // 128-lane kernel: 437 vs 859 ns/row on cold 128-row refreshes and 6.76 vs 6.96-7.14 s bench 10,
    // matching one exact 128-lane pass without holding unused lines in L1d);
    // other architectures default to split with 4 lines. The default helper has four explicit hints
    // and one predictable branch for the optional extra lines, not a loop on the hot path.
    // ------------------------------------------------------------------------
    enum S19PrefetchMode { S19PrefetchSplit, S19PrefetchBoth, S19PrefetchBatch, S19PrefetchOff,
                           S19PrefetchAhead2, S19PrefetchAhead3, S19PrefetchAhead4,
                           S19PrefetchAhead6, S19PrefetchAhead8, S19PrefetchAhead16 };
#if defined(__aarch64__) && defined(__ARM_NEON)
    static S19PrefetchMode s19PrefetchMode = S19PrefetchAhead4;
    static bool s19PrefetchEarly = false;
    static int s19PrefetchLines = 2;
#else
    static S19PrefetchMode s19PrefetchMode = S19PrefetchSplit;
    static bool s19PrefetchEarly = true;
    static int s19PrefetchLines = 4;
#endif
    static int s19RowChunk = 0;  // 0 = unchunked (one group per accumulator); >0 caps rows/pass for L1d
    // The rare path is a separate, out-of-line function: with the loop inside the inline helper the
    // compiler stopped inlining it, and 109 M calls per `bench 13` made that measurable (about 10 %).
    // Kept this way the default is four inlined prefetches and one predictable branch.
    __attribute__((noinline)) static void s19PrefetchRowMore(const int8_t* p, int lines) {
        for (int c = 256; c < lines * 64; c += 64) __builtin_prefetch(p + c, 0, 3);
    }
    static inline __attribute__((always_inline)) void s19PrefetchRow(const int8_t* p) {
        __builtin_prefetch(p + 0,   0, 3);
        __builtin_prefetch(p + 64,  0, 3);
        __builtin_prefetch(p + 128, 0, 3);
        __builtin_prefetch(p + 192, 0, 3);
        if (s19PrefetchLines > 4) s19PrefetchRowMore(p, s19PrefetchLines);
    }
    static void s19InitPrefetch() {
        const char* v = getenv("NN_PREFETCH_LINES");
        if (v && *v) {
            const int n = atoi(v);
            if (n == 2 || n == 4 || n == 8 || n == 16) s19PrefetchLines = n;
            else cerr << "info string NN_PREFETCH_LINES=" << v << " ignored (2, 4, 8 or 16)" << endl;
        }
        v = getenv("NN_ROW_CHUNK");
        if (v && *v) {
            const int n = atoi(v);
            if (n >= 0 && n <= 2048) s19RowChunk = n;
            else cerr << "info string NN_ROW_CHUNK=" << v << " ignored (0..2048)" << endl;
        }
        v = getenv("NN_PREFETCH_MODE");
        if (!v || !*v) return;
        if (strcmp(v, "split") == 0) s19PrefetchMode = S19PrefetchSplit;
        else if (strcmp(v, "both") == 0) s19PrefetchMode = S19PrefetchBoth;
        else if (strcmp(v, "batch") == 0) s19PrefetchMode = S19PrefetchBatch;
        else if (strcmp(v, "off") == 0) s19PrefetchMode = S19PrefetchOff;
        else if (strcmp(v, "ahead2") == 0) s19PrefetchMode = S19PrefetchAhead2;
        else if (strcmp(v, "ahead3") == 0) s19PrefetchMode = S19PrefetchAhead3;
        else if (strcmp(v, "ahead4") == 0) s19PrefetchMode = S19PrefetchAhead4;
        else if (strcmp(v, "ahead6") == 0) s19PrefetchMode = S19PrefetchAhead6;
        else if (strcmp(v, "ahead8") == 0) s19PrefetchMode = S19PrefetchAhead8;
        else if (strcmp(v, "ahead16") == 0) s19PrefetchMode = S19PrefetchAhead16;
        else { cerr << "info string NN_PREFETCH_MODE=" << v << " ignored (split, both, batch, off, ahead2, ahead3, ahead4, ahead6, ahead8 or ahead16)" << endl; return; }
        s19PrefetchEarly = s19PrefetchMode == S19PrefetchSplit || s19PrefetchMode == S19PrefetchBoth;
    }
    static void s19BuildCpScale();     // defined with the output code, needed by the loader

    // Stockfish numbers pieces 8*colour + type + 1 with the pawn at 1; this engine uses
    // 6*colour + type with the pawn at 0. Every constant in this section is in Stockfish's numbering.
    inline int s19Piece(int pc) { return 8 * colorOf(pc) + typeOf(pc) + 1; }

    // K32H3: three material blocks of 22,528 entries, each entry a (piece, colour, king bucket)
    // slot times 64 squares, with the square xored by a per-bucket orientation.
    static const int S19_KingBucket[64] = {
        28,29,30,31,31,30,29,28, 24,25,26,27,27,26,25,24,
        20,21,22,23,23,22,21,20, 16,17,18,19,19,18,17,16,
        12,13,14,15,15,14,13,12,  8, 9,10,11,11,10, 9, 8,
         4, 5, 6, 7, 7, 6, 5, 4,  0, 1, 2, 3, 3, 2, 1, 0,
    };
    inline int s19PsqOffset(int persp, int colour, int type) {
        if (type == PT_KING) return 10 * 64;
        return (type * 2 + (colour != persp ? 1 : 0)) * 64;
    }
    inline int s19PsqIndex(int persp, int sq, int pc, int ksq, int block) {
        const int flip = 56 * persp;
        const int orient = (fileOf(ksq) < 4 ? 7 : 0) ^ flip;
        const int off = s19PsqOffset(persp, colorOf(pc), typeOf(pc))
                      + S19_KingBucket[ksq ^ flip] * 704 + orient;
        return block * S19_PSQ_BLOCK + (sq ^ off);
    }
    // The material block: 2 when the opponent still has a queen, else 1 while any rook or queen is
    // on the board, else 0. It follows material, so a capture can invalidate every psq index.
    // The psq block: 2 if the opponent still has a queen, else 1 if there is a rook or queen left,
    // else 0. Pure material, so it comes from the bitboards -- the mailbox walk this used to do runs
    // on every accumulator update, three times over.
    inline int s19Block(const Bitboard* pbb, int persp) {
        const int queens[2] = {popcount(pbb[WQ]), popcount(pbb[BQ])};
        if (queens[1 - persp]) return 2;
        return (queens[0] + queens[1] + popcount(pbb[WR]) + popcount(pbb[BR])) ? 1 : 0;
    }
    // PP_3Wide: a pawn pairs with every pawn on its own or an adjacent file, each unordered pair
    // once. The ids are 48*colour + (square - A2) on the oriented board and the index is the
    // triangular number of the pair, offset past the threats.
    inline int s19PairIndex(int persp, int ksq, int sqA, int colA, int sqB, int colB) {
        const int orient = (fileOf(ksq) < 4 ? 7 : 0) ^ (56 * persp);
        const int a = 48 * (colA ^ persp) + ((sqA ^ orient) - 8);
        const int b = 48 * (colB ^ persp) + ((sqB ^ orient) - 8);
        const int hi = a > b ? a : b, lo = a > b ? b : a;
        return S19_PAIR_BASE + (hi * (hi - 1)) / 2 + lo;
    }

    // FullThreats: two lookup tables added together, both built exactly as Stockfish builds them.
    // lut2 orders the (from, to) square pair inside one piece type, lut1 offsets each
    // (attacker, attacked) pair into its own slab; entries at or past 59,808 mean "not a threat".
    static const int S19_NUM_VALID_TARGETS[16] = {0, 4, 10, 8, 8, 10, 0, 0, 0, 4, 10, 8, 8, 10, 0, 0};
    static const int S19_THREAT_MAP[6][6] = {
        {-1, 0, -1, 1, -1, -1},     // a pawn threatens knights and rooks
        { 0, 1,  2, 3,  4, -1},     // a knight adds queens
        { 0, 1,  2, 3, -1, -1},     // a bishop
        { 0, 1,  2, 3, -1, -1},     // a rook
        { 0, 1,  2, 3,  4, -1},     // a queen
        {-1,-1, -1,-1, -1, -1},     // kings threaten nothing
    };
    static uint32_t s19Lut1[16][16][2];
    static uint16_t s19Lut2[7][64][64];
    static bool s19LutsBuilt = false;

    // Empty-board attacks of a piece type in Stockfish's numbering (1..6); only the lookup tables
    // need these, so the occupancy argument is not involved.
    inline Bitboard s19Pseudo(int pt, int sq, int colour) {
        switch (pt) {
            case 1: return PAWN_ATT[colour][sq];
            case 2: return KNIGHT_ATT[sq];
            case 3: return getBishopAttacks(sq, 0);
            case 4: return getRookAttacks(sq, 0);
            case 5: return getQueenAttacks(sq, 0);
            default: return KING_ATT[sq];
        }
    }
    // Attacks used for enumeration: sliders stop at, and include, the first blocker.
    inline Bitboard s19Attacks(int pt, int sq, Bitboard occ, int colour) {
        switch (pt) {
            case 1: return PAWN_ATT[colour][sq];
            case 2: return KNIGHT_ATT[sq];
            case 3: return getBishopAttacks(sq, occ);
            case 4: return getRookAttacks(sq, occ);
            case 5: return getQueenAttacks(sq, occ);
            default: return KING_ATT[sq];
        }
    }
    static void s19BuildLuts() {
        if (s19LutsBuilt) return;
        uint16_t offsets[7] = {0, 0, 0, 0, 0, 0, 0};
        for (int pt = 1; pt <= 6; ++pt) {
            uint16_t offset = 0;
            for (int from = 0; from < 64; ++from) {
                // pawns attack downward towards lower squares and upward towards higher ones
                const Bitboard below = s19Pseudo(pt, from, BLACK);
                const Bitboard above = s19Pseudo(pt, from, WHITE);
                for (int to = 0; to < 64; ++to) {
                    const Bitboard mask = to < from ? below : above;
                    s19Lut2[pt][from][to] = (uint16_t)(offset + popcount(((1ULL << to) - 1) & mask));
                }
                if (pt != 1 || (from >= 8 && from <= 55)) offset = (uint16_t)(offset + popcount(above));
            }
            offsets[pt] = offset;
        }
        const int allPieces[12] = {1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14};
        uint32_t cumulative = 0;
        for (int attacker : allPieces) {
            const uint32_t pieceOffset = offsets[attacker & 7];
            const uint32_t validTargets = (uint32_t)S19_NUM_VALID_TARGETS[attacker];
            for (int attacked : allPieces) {
                const int attackedType = attacked & 7;
                const int map = S19_THREAT_MAP[(attacker & 7) - 1][attackedType - 1];
                const bool sameType = (attacker & 7) == attackedType && ((attacker ^ attacked) == 8 || (attacker & 7) != 1);
                const uint32_t feature = cumulative
                    + (uint32_t)((attacked >> 3) * (int)(validTargets / 2) + map) * pieceOffset;
                const bool excluded = map < 0;
                s19Lut1[attacker][attacked][0] = excluded ? (uint32_t)S19_THREATS : feature;
                s19Lut1[attacker][attacked][1] = (excluded || sameType) ? (uint32_t)S19_THREATS : feature;
            }
            cumulative += validTargets * pieceOffset;
        }
        s19LutsBuilt = true;
    }
    // Index of one threat, or something >= 59,808 when that pair of piece types cannot threaten.
    inline int s19ThreatIndex(int persp, int attacker, int from, int to, int attacked, int orient) {
        const int fromO = from ^ orient, toO = to ^ orient;
        const int swap = 8 * persp;
        return (int)s19Lut1[attacker ^ swap][attacked ^ swap][fromO < toO]
             + (int)s19Lut2[attacker & 7][fromO][toO];
    }

    // Reads one of Stockfish's containers: a header, one flat feature-transformer block and one
    // block per stored layer stack, all little-endian and uncompressed, so loading is a sequence of
    // reads plus the derivation of the stack table.
    // See the comment at the call sites: 2 MB pages for the weight tables.
    static void hintHugePages(void* raw, size_t bytes) {
#if defined(__linux__)
        const size_t align = 2u << 20;
        uintptr_t start = ((uintptr_t)raw + 4095) & ~(uintptr_t)4095;
        if (bytes <= (size_t)(start - (uintptr_t)raw)) return;
        size_t len = (bytes - (size_t)(start - (uintptr_t)raw)) & ~(size_t)4095;
        if (len < align) return;
        if (madvise((void*)start, len, MADV_HUGEPAGE) != 0) return;
        // One byte per 2 MB: the fault allocates a huge page in a MADV_HUGEPAGE region.
        for (size_t o = 0; o < len; o += align) ((volatile char*)start)[o] = 0;
#else
        (void)raw; (void)bytes;
#endif
    }

    static bool loadSf19(FILE* f, FILE* second, unique_ptr<S19Net>& out, string& err) {
        // Stream the two repository parts directly into their final arrays. The
        // split can fall inside a field or weight row. No combined file needed.
        auto readBytes = [&](void* dst, size_t bytes) {
            size_t got = fread(dst, 1, bytes, f);
            if (got == bytes) return true;
            if (!second || !feof(f) || ferror(f)) return false;
            f = second;
            second = nullptr;
            return fread(static_cast<char*>(dst) + got, 1, bytes - got, f) == bytes - got;
        };
        uint32_t version = 0, arch = 0, descLen = 0;
        if (!readBytes(&version, 4) || !readBytes(&arch, 4) || !readBytes(&descLen, 4)) {
            err = "truncated Stockfish header";
            return false;
        }
        if (version != S19_VERSION) { err = "not a Stockfish 19 container"; return false; }
        if (arch != S19_ARCH) {
            char msg[160];
            snprintf(msg, sizeof(msg), "architecture mismatch: the file says 0x%08X, this engine implements "
                     "K32H3 + FullThreats + PP_3Wide (0x%08X)", arch, S19_ARCH);
            err = msg;
            return false;
        }
        char description[4096];
        if (descLen > sizeof(description) || !readBytes(description, descLen)) {
            err = "unreasonable description length";
            return false;
        }
        uint32_t ignoredA = 0, rawStacks = 0, stored = 0;
        if (!readBytes(&ignoredA, 4) || !readBytes(&rawStacks, 4)
            || !readBytes(&stored, 4)) {
            err = "truncated Stockfish header";
            return false;
        }
        if (rawStacks != S19_RAW_STACKS) { err = "unexpected raw stack count"; return false; }
        if (stored < 1 || stored > S19_RAW_STACKS) { err = "unexpected stored stack count"; return false; }

        auto n = make_unique<S19Net>();
        if (!readBytes(n->fallback, sizeof(n->fallback))) {
            err = "truncated stack table"; return false;
        }
        // Raw stack -> stored stack: every entry that points at itself is a stored stack, and every
        // other entry is resolved through its target. The file stores the resolution as indices.
        int resolved[S19_RAW_STACKS], next = 0;
        for (int s = 0; s < S19_RAW_STACKS; ++s) resolved[s] = -1;
        for (int s = 0; s < S19_RAW_STACKS; ++s) {
            const int target = (int)n->fallback[s];
            if (target < 0 || target >= S19_RAW_STACKS) { err = "stack table out of range"; return false; }
            if (target == s) resolved[s] = next++;
        }
        if (next != (int)stored) { err = "stack table roots do not match the stored count"; return false; }
        for (int s = 0; s < S19_RAW_STACKS; ++s) {
            if (resolved[s] < 0) resolved[s] = resolved[n->fallback[s]];
            if (resolved[s] < 0) { err = "stack table is not resolvable"; return false; }
            n->layerStack[s] = resolved[s];
        }
        n->storedStacks = (int)stored;

        uint32_t ignoredB = 0;
        if (!readBytes(&ignoredB, 4) || !readBytes(n->ftBias, sizeof(n->ftBias))) {
            err = "truncated feature-transformer bias"; return false;
        }
        n->threatW = static_cast<int8_t*>(s19AllocAligned((size_t)S19_THREATS * S19_L));
        n->pairW   = static_cast<int8_t*>(s19AllocAligned((size_t)S19_PAIRS * S19_L));
        n->psqW    = static_cast<int8_t*>(s19AllocAligned((size_t)S19_PSQ * S19_L));
        // These three tables are 138 MB together and are read as one random 1 KB row at a time, so
        // with 4 KB pages a row costs a TLB miss as well as a cache miss. Asking for huge pages and
        // touching one byte per 2 MB makes the kernel back the whole thing with 2 MB pages up front.
        hintHugePages(n->threatW, (size_t)S19_THREATS * S19_L);
        hintHugePages(n->pairW,   (size_t)S19_PAIRS * S19_L);
        hintHugePages(n->psqW,    (size_t)S19_PSQ * S19_L);
        const bool okW = readBytes(n->threatW, (size_t)S19_THREATS * S19_L)
                      && readBytes(n->pairW, (size_t)S19_PAIRS * S19_L)
                      && readBytes(n->psqW, (size_t)S19_PSQ * S19_L);
        if (!okW) {
            err = "truncated feature weights";
            return false;
        }
        n->stacks = new S19Stack[(size_t)n->storedStacks];
        n->hotStacks = static_cast<S19HotStack*>(s19AllocAligned((size_t)n->storedStacks * sizeof(S19HotStack)));
        for (int s = 0; s < n->storedStacks; ++s) {
            uint32_t stackHash = 0;                         // identifies the layer set; not checked
            if (!readBytes(&stackHash, 4) || !readBytes(&n->stacks[s], sizeof(S19Stack))) {
                err = "truncated layer stack " + to_string(s);
                return false;
            }
            S19HotStack& hs = n->hotStacks[s];
            memcpy(hs.fc0b, n->stacks[s].fc0b, sizeof(hs.fc0b));
            memcpy(hs.fc1b, n->stacks[s].fc1b, sizeof(hs.fc1b));
            memcpy(hs.fc1w, n->stacks[s].fc1w, sizeof(hs.fc1w));
            memcpy(hs.fc2w, n->stacks[s].fc2w, sizeof(hs.fc2w));
            hs.fc2b = n->stacks[s].fc2b;
        }
        const size_t fc0SparseBytes = (size_t)n->storedStacks * S19_L2 * S19_L;
        n->fc0SparseW = static_cast<int8_t*>(s19AllocAligned(fc0SparseBytes));
        hintHugePages(n->fc0SparseW, fc0SparseBytes);
        for (int s = 0; s < n->storedStacks; ++s)
            s19PackFc0(n->stacks[s].fc0w, n->fc0SparseW + (size_t)s * S19_L2 * S19_L);
        if (fgetc(f) != EOF || ferror(f) || second) {
            err = "trailing bytes after the last layer stack";
            return false;
        }
        s19BuildLuts();
        s19BuildCpScale();
        out = std::move(n);
        return true;
    }

    bool load(const string& path, string& err) {
        FILE* f = fopen(path.c_str(), "rb");
        using File = unique_ptr<FILE, decltype(&fclose)>;
        File second(nullptr, fclose);
        if (!f && path.size() >= 5 && path.compare(path.size()-5, 5, ".nnue") == 0) {
            const string base = path.substr(0, path.size()-5);
            f = fopen((base + ".part_aa").c_str(), "rb");
            if (f) {
                second.reset(fopen((base + ".part_ab").c_str(), "rb"));
                if (!second) { fclose(f); err = "missing " + base + ".part_ab"; return false; }
            }
        }
        if (!f) { err = "cannot open file: " + path; return false; }
        fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
        uint32_t version = 0;
        const bool sf = second || (fread(&version, 4, 1, f) == 1 && version == S19_VERSION);
        rewind(f);
        if (sf) {
            File first(f, fclose);
            unique_ptr<S19Net> n;
            if (!loadSf19(f, second.get(), n, err)) return false;
            s19 = std::move(n);
            s19FinnyGeneration.fetch_add(1, std::memory_order_relaxed);
            delete renegade; renegade = nullptr;
            delete net; net = nullptr;   // free the previous format's network too (no cross-format leak)
            isSf19 = true; isRenegade = false; loaded = true;
            loadedPath = path + (second ? " (split parts)" : "");
            accWidth = S19_L;
            updateEnabled();
            return true;
        }
        if (size == R_SIZE) {
            RenegadeNet* n = new RenegadeNet;
            bool ok = fread(n->ftW, sizeof(int16_t), RB * INPUTS * RH, f) == RB * INPUTS * RH
                && fread(n->ftB, sizeof(int16_t), RH, f) == RH
                && fread(n->outW, sizeof(int16_t), 8 * 2 * RH, f) == 8 * 2 * RH
                && fread(n->outB, sizeof(int16_t), 8, f) == 8;
            fclose(f);
            if (!ok) { delete n; err = "truncated Renegade network"; return false; }
            bool simdSafe = true;
            for (int i=0; i<8*2*RH; ++i)
                if (n->outW[i] < -128 || n->outW[i] > 128) { simdSafe = false; break; }
            delete renegade; renegade = n; rSimdSafe = simdSafe;
            delete net; net = nullptr;   // free the previous format's network too (no cross-format leak)
            s19.reset();
            isSf19 = false; isRenegade = true; loaded = true; loadedPath = path; accWidth = RH; updateEnabled();
            return true;
        }
        uint32_t h[8];
        if (fread(h, sizeof(uint32_t), 8, f) != 8) { fclose(f); err = "file too short for header"; return false; }
        if (memcmp(&h[0], "NNUE", 4) != 0) { fclose(f); err = "bad magic (not an NNUE file)"; return false; }
        if ((h[1] != 2 && h[1] != 3) || h[2] != (uint32_t)INPUTS || h[3] != (uint32_t)HIDDEN ||
            h[4] != (uint32_t)QA || h[5] != (uint32_t)QB || h[6] != (uint32_t)SCALE ||
            (h[7] != 1 && h[7] != (uint32_t)MAX_BUCKETS)) {
            fclose(f);
            err = "header mismatch: version=" + to_string(h[1]) + " inputs=" + to_string(h[2]) +
                  " hidden=" + to_string(h[3]) + " QA=" + to_string(h[4]) + " QB=" + to_string(h[5]) +
                  " scale=" + to_string(h[6]) + " buckets=" + to_string(h[7]) +
                  "   (this engine needs version 2 or 3, hidden " + to_string(HIDDEN) + ", buckets 1 or 8)";
            return false;
        }
        const int nb = (int)h[7];
        const long expected = 32 + 2L * INPUTS * HIDDEN + 2L * HIDDEN + 2L * nb * 2 * HIDDEN + 4L * nb + (h[1] == 3 ? 4L * INPUTS : 0);
        if (size != expected) {
            fclose(f);
            err = "wrong file size: " + to_string(size) + " (expected " + to_string(expected) + ")";
            return false;
        }
        Net* n = new Net;
        memset(n, 0, sizeof(Net));
        bool ok = fread(n->ftW, 2, (size_t)INPUTS * HIDDEN, f) == (size_t)INPUTS * HIDDEN
               && fread(n->ftB, 2, HIDDEN, f) == (size_t)HIDDEN
               && fread(n->outW, 2, (size_t)nb * 2 * HIDDEN, f) == (size_t)nb * 2 * HIDDEN
               && fread(n->outB, 4, nb, f) == (size_t)nb;
        int32_t newPsqt[INPUTS]{};
        if (ok && h[1] == 3) ok = fread(newPsqt, 4, INPUTS, f) == INPUTS;
        fclose(f);
        if (!ok) { delete n; err = "read error"; return false; }
        memcpy(psqtW, newPsqt, sizeof(psqtW));
        if (net) delete net;
        net = n; buckets = nb; s19.reset();
        delete renegade; renegade = nullptr;   // free the previous format's network too (no cross-format leak)
        isSf19 = false;
        isRenegade = false; loaded = true; loadedPath = path; accWidth = HIDDEN;
        updateEnabled();
        return true;
    }

    inline int featureIndex(int pc, int sq, int persp) {
        int rel = (colorOf(pc) == persp) ? 0 : 1;
        int s = (persp == WHITE) ? sq : (sq ^ 56);
        return rel * 384 + typeOf(pc) * 64 + s;
    }

    static constexpr int bucketMap[32] = {
         0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11,
        10,10,11,11,12,12,13,13,12,12,13,13,12,12,13,13
    };
    inline int rBucket(int king, int p) {
        int k = king ^ (p == BLACK ? 56 : 0);
        int file = fileOf(k); if (file >= 4) file ^= 7;
        return bucketMap[rankOf(k)*4 + file];
    }
    inline int rFeature(int pc, int sq, int p, int king) {
        int mirror = fileOf(king) < 4 ? 0 : 7;
        return (colorOf(pc) == p ? 0 : 384) + typeOf(pc)*64
             + (sq ^ mirror ^ (p == BLACK ? 56 : 0));
    }
    inline const int16_t* rWeight(int pc, int sq, int p, int king) {
        return renegade->ftW + ((size_t)rBucket(king,p)*INPUTS + rFeature(pc,sq,p,king))*RH;
    }
    // ------------------------------------------------------------------------
    // Accumulator row arithmetic (acc = acc - w1 [- w2] + wa, lane-wise in int16).
    //
    // This is the hottest code in the engine: every node performs one full
    // accumulator update (RH lanes x 2 perspectives) plus a refresh whenever a
    // king changes bucket. It is written with explicit SIMD rather than relying
    // on auto-vectorisation because the accumulator and the weight rows are both
    // int16_t*, so without a non-aliasing hint the compiler is not allowed to
    // vectorise and emits scalar code that is ~14x slower here:
    //   measured, one 2x1600-lane update: 1739 ns (scalar) vs 124 ns (SIMD).
    // The NN_RESTRICT qualifier alone is enough to let -O2 vectorise on
    // GCC/Clang, but the explicit paths make the win independent of flags.
    // ------------------------------------------------------------------------
    inline void rowAdd(int16_t* NN_RESTRICT a, const int16_t* NN_RESTRICT w, int n) {
#ifdef __SSE2__
        for (int i = 0; i < n; i += 8) {
            __m128i v = _mm_loadu_si128((const __m128i*)(a + i));
            v = _mm_add_epi16(v, _mm_loadu_si128((const __m128i*)(w + i)));
            _mm_storeu_si128((__m128i*)(a + i), v);
        }
#elif defined(__ARM_NEON)
        for (int i = 0; i < n; i += 8)
            vst1q_s16(a + i, vaddq_s16(vld1q_s16(a + i), vld1q_s16(w + i)));
#else
        for (int i = 0; i < n; i++) a[i] = (int16_t)(a[i] + w[i]);
#endif
    }
    inline void rowSub(int16_t* NN_RESTRICT a, const int16_t* NN_RESTRICT w, int n) {
#ifdef __SSE2__
        for (int i = 0; i < n; i += 8) {
            __m128i v = _mm_loadu_si128((const __m128i*)(a + i));
            v = _mm_sub_epi16(v, _mm_loadu_si128((const __m128i*)(w + i)));
            _mm_storeu_si128((__m128i*)(a + i), v);
        }
#elif defined(__ARM_NEON)
        for (int i = 0; i < n; i += 8)
            vst1q_s16(a + i, vsubq_s16(vld1q_s16(a + i), vld1q_s16(w + i)));
#else
        for (int i = 0; i < n; i++) a[i] = (int16_t)(a[i] - w[i]);
#endif
    }
    inline void rowSubAdd(int16_t* NN_RESTRICT a, const int16_t* NN_RESTRICT sub1,
                          const int16_t* NN_RESTRICT add, int n) {
#ifdef __SSE2__
        for (int i = 0; i < n; i += 8) {
            __m128i v = _mm_loadu_si128((const __m128i*)(a + i));
            v = _mm_sub_epi16(v, _mm_loadu_si128((const __m128i*)(sub1 + i)));
            v = _mm_add_epi16(v, _mm_loadu_si128((const __m128i*)(add + i)));
            _mm_storeu_si128((__m128i*)(a + i), v);
        }
#elif defined(__ARM_NEON)
        for (int i = 0; i < n; i += 8) {
            int16x8_t v = vld1q_s16(a + i);
            v = vsubq_s16(v, vld1q_s16(sub1 + i));
            v = vaddq_s16(v, vld1q_s16(add + i));
            vst1q_s16(a + i, v);
        }
#else
        for (int i = 0; i < n; i++) a[i] = (int16_t)(a[i] - sub1[i] + add[i]);
#endif
    }
    inline void rowSub2Add(int16_t* NN_RESTRICT a, const int16_t* NN_RESTRICT sub1,
                           const int16_t* NN_RESTRICT sub2, const int16_t* NN_RESTRICT add, int n) {
#ifdef __SSE2__
        for (int i = 0; i < n; i += 8) {
            __m128i v = _mm_loadu_si128((const __m128i*)(a + i));
            v = _mm_sub_epi16(v, _mm_loadu_si128((const __m128i*)(sub1 + i)));
            v = _mm_sub_epi16(v, _mm_loadu_si128((const __m128i*)(sub2 + i)));
            v = _mm_add_epi16(v, _mm_loadu_si128((const __m128i*)(add + i)));
            _mm_storeu_si128((__m128i*)(a + i), v);
        }
#elif defined(__ARM_NEON)
        for (int i = 0; i < n; i += 8) {
            int16x8_t v = vld1q_s16(a + i);
            v = vsubq_s16(v, vld1q_s16(sub1 + i));
            v = vsubq_s16(v, vld1q_s16(sub2 + i));
            v = vaddq_s16(v, vld1q_s16(add + i));
            vst1q_s16(a + i, v);
        }
#else
        for (int i = 0; i < n; i++) a[i] = (int16_t)(a[i] - sub1[i] - sub2[i] + add[i]);
#endif
    }

    // ------------------------------------------------------------------------
    // Stockfish 19: accumulator maintenance
    //
    // The feature transformer is 1024 lanes of int16 and every active feature adds its int8 row.
    // A move changes a handful of the ~100 active features, so the work is to find exactly which
    // ones changed -- that is the whole difficulty, because threats depend on attack geometry, not
    // just on where a piece stands.
    //
    // Rather than caching attack tables (and having to keep them consistent), a move is handled as
    // a *local* recompute: take the squares whose occupant changed, add every piece that attacks one
    // of them (that catches sliders whose ray was opened or blocked -- attack sets include the
    // blocker, so a slider in the way is always in one of the two sets), and enumerate the threats
    // involving just those squares on the position before and after the move. The symmetric
    // difference of the two index sets is what gets subtracted and added. Everything outside that
    // region is provably unchanged.
    // ------------------------------------------------------------------------
    static inline int16_t s19Wrap16(int v) {
        if (v > 32767) v -= 65536;
        else if (v < -32768) v += 65536;
        return (int16_t)v;
    }
    static inline void s19RowAddPortable(int16_t* NN_RESTRICT a, const int8_t* NN_RESTRICT w) {
        for (int i = 0; i < S19_L; ++i) a[i] = s19Wrap16((int)a[i] + w[i]);
    }
    static inline void s19RowSubPortable(int16_t* NN_RESTRICT a, const int8_t* NN_RESTRICT w) {
        for (int i = 0; i < S19_L; ++i) a[i] = s19Wrap16((int)a[i] - w[i]);
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    static inline void s19RowAddNeon(int16_t* NN_RESTRICT a, const int8_t* NN_RESTRICT w) {
        for (int i = 0; i < S19_L; i += 16) {
            const int8x16_t bytes = vld1q_s8(w + i);
            vst1q_s16(a + i, vaddw_s8(vld1q_s16(a + i), vget_low_s8(bytes)));
            vst1q_s16(a + i + 8, vaddw_high_s8(vld1q_s16(a + i + 8), bytes));
        }
    }
    static inline void s19RowSubNeon(int16_t* NN_RESTRICT a, const int8_t* NN_RESTRICT w) {
        for (int i = 0; i < S19_L; i += 16) {
            const int8x16_t bytes = vld1q_s8(w + i);
            vst1q_s16(a + i, vsubw_s8(vld1q_s16(a + i), vget_low_s8(bytes)));
            vst1q_s16(a + i + 8, vsubw_high_s8(vld1q_s16(a + i + 8), bytes));
        }
    }
#endif
    inline void s19RowAdd(int16_t* NN_RESTRICT a, const int8_t* NN_RESTRICT w) {
#if defined(__SSE2__)
        const __m128i zero = _mm_setzero_si128();
        for (int i = 0; i < S19_L; i += 8) {
            const __m128i bytes = _mm_loadl_epi64((const __m128i*)(w + i));
            const __m128i wide = _mm_unpacklo_epi8(bytes, _mm_cmpgt_epi8(zero, bytes));
            _mm_storeu_si128((__m128i*)(a + i), _mm_add_epi16(_mm_loadu_si128((const __m128i*)(a + i)), wide));
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19UseNeon()) s19RowAddNeon(a, w);
        else s19RowAddPortable(a, w);
#else
        s19RowAddPortable(a, w);
#endif
    }
    inline void s19RowSub(int16_t* NN_RESTRICT a, const int8_t* NN_RESTRICT w) {
#if defined(__SSE2__)
        const __m128i zero = _mm_setzero_si128();
        for (int i = 0; i < S19_L; i += 8) {
            const __m128i bytes = _mm_loadl_epi64((const __m128i*)(w + i));
            const __m128i wide = _mm_unpacklo_epi8(bytes, _mm_cmpgt_epi8(zero, bytes));
            _mm_storeu_si128((__m128i*)(a + i), _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(a + i)), wide));
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19UseNeon()) s19RowSubNeon(a, w);
        else s19RowSubPortable(a, w);
#else
        s19RowSubPortable(a, w);
#endif
    }
    // A position in the shape the feature code wants it, built in one pass over the mailbox.
    struct S19Pos {
        Bitboard bb[12];
        Bitboard occ, pawnTargets, minorSliderTargets, queenTargets;
    };
    // Finny cache: one last accumulator/occupancy per perspective, king bucket, orientation and
    // material block. Thread-local so simultaneous searches never contend or share stale state.
    static constexpr int S19_FINNY_ENTRIES = 2 * 32 * 2 * 3;
    static_assert(EMPTY <= 255, "Finny mailbox must represent EMPTY and all pieces");
    struct S19FinnyEntry {
        uint64_t generation = 0;
        int featureCount = 0;
        S19Pos pos{};
        uint8_t mailbox[64]{};
        alignas(16) int16_t acc[S19_L]{};
    };
    static thread_local S19FinnyEntry s19FinnyCache[S19_FINNY_ENTRIES];
    static int s19FinnyIndex(int p, int ksq, int block) {
        const int bucket = S19_KingBucket[ksq ^ (56 * p)];
        const int orientation = fileOf(ksq) < 4 ? 0 : 1;
        return ((p * 32 + bucket) * 2 + orientation) * 3 + block;
    }
    static S19Pos s19MakePos(const int* mb) {
        S19Pos p;
        for (int i = 0; i < 12; ++i) p.bb[i] = 0;
        p.occ = p.pawnTargets = p.minorSliderTargets = p.queenTargets = 0;
        for (int sq = 0; sq < 64; ++sq) {
            const int pc = mb[sq];
            if (pc == EMPTY) continue;
            p.bb[pc] |= sqBB(sq);
            p.occ |= sqBB(sq);
            const int t = typeOf(pc);
            if (t == PT_KNIGHT || t == PT_ROOK) p.pawnTargets |= sqBB(sq);
            if (t != PT_QUEEN && t != PT_KING) p.minorSliderTargets |= sqBB(sq);
            if (t != PT_KING) p.queenTargets |= sqBB(sq);
        }
        return p;
    }
    static inline void s19PosTargets(S19Pos& p, Bitboard knownOcc = ~Bitboard(0)) {
        if (knownOcc == ~Bitboard(0)) {
            p.occ = 0;
            for (int i = 0; i < 12; ++i) p.occ |= p.bb[i];
        } else {
            p.occ = knownOcc;
#ifndef NDEBUG
            Bitboard check = 0;
            for (int i = 0; i < 12; ++i) check |= p.bb[i];
            assert(p.occ == check);
#endif
        }
        p.pawnTargets = p.bb[WN] | p.bb[WR] | p.bb[BN] | p.bb[BR];
        p.minorSliderTargets = p.occ & ~(p.bb[WQ] | p.bb[BQ] | p.bb[WK] | p.bb[BK]);
        p.queenTargets = p.occ & ~(p.bb[WK] | p.bb[BK]);
    }
    // The same position, but taken from the piece bitboards the board already keeps up to date
    // instead of walking the mailbox.
    static S19Pos s19MakePosFrom(const Bitboard* pbb, Bitboard knownOcc = ~Bitboard(0)) {
        S19Pos p;
        memcpy(p.bb, pbb, sizeof(p.bb));
        s19PosTargets(p, knownOcc);
        return p;
    }
    static Bitboard s19AttackersOf(const S19Pos& p, Bitboard squares) {
        Bitboard r = 0, s = squares;
        const Bitboard bq = p.bb[WB] | p.bb[BB] | p.bb[WQ] | p.bb[BQ];
        const Bitboard rq = p.bb[WR] | p.bb[BR] | p.bb[WQ] | p.bb[BQ];
        const Bitboard nn = p.bb[WN] | p.bb[BN];
        while (s) {
            const int sq = pop_lsb(s);
            // a white pawn attacks `sq` from the squares a black pawn on `sq` would attack, and back
            r |= (PAWN_ATT[BLACK][sq] & p.bb[WP]) | (PAWN_ATT[WHITE][sq] & p.bb[BP]);
            r |= KNIGHT_ATT[sq] & nn;
            r |= getBishopAttacks(sq, p.occ) & bq;
            r |= getRookAttacks(sq, p.occ) & rq;
        }
        return r;
    }
    // Threat tuples whose attacker stands on a square in `src` (callers pass either ~0 for a full
    // enumeration, or `dirty | s19AttackersOf(pos, dirty)` which already covers every attacker of
    // `dst`). No two pieces share a square, and intersecting each piece bitboard with `src` keeps
    // the emitted tuples sorted in ascending (attacker, from, to) order without touching uninvolved
    // pieces.
    static int s19ThreatTuples(const S19Pos& pos, Bitboard src, Bitboard dst, S19Tuple* out, int cap,
                               bool* truncated = nullptr) {
        int n = 0;
        if (truncated) *truncated = false;
        assert(src == ~Bitboard(0) || dst == 0 || (s19AttackersOf(pos, dst) & ~src) == 0);
        (void)dst;
        auto emit = [&](int attacker, int from, int to) {
            if (n >= cap) { if (truncated) *truncated = true; return; }
            out[n].attacker = (uint8_t)attacker;
            out[n].from = (uint8_t)from;
            out[n].to = (uint8_t)to;
            ++n;
        };
        for (int c = 0; c < 2; ++c) {
            Bitboard pawns = pos.bb[makePiece(c, PT_PAWN)] & src;
            while (pawns) {
                const int from = pop_lsb(pawns);
                Bitboard att = PAWN_ATT[c][from] & pos.pawnTargets;
                while (att) emit(c * 8 + 1, from, pop_lsb(att));
            }
            for (int pt = PT_KNIGHT; pt <= PT_QUEEN; ++pt) {
                Bitboard pcs = pos.bb[makePiece(c, pt)] & src;
                if (!pcs) continue;
                const int sfType = pt + 1;
                const Bitboard targets = (sfType == 2 || sfType == 5) ? pos.queenTargets : pos.minorSliderTargets;
                while (pcs) {
                    const int from = pop_lsb(pcs);
                    Bitboard att = s19Attacks(sfType, from, pos.occ, c) & targets;
                    while (att) emit(c * 8 + sfType, from, pop_lsb(att));
                }
            }
        }
        return n;
    }
    // Emit only the symmetric difference of threat tuples between posBefore and posAfter where
    // `dirty` holds every square whose piece differs. Pawns/knights outside `dirty` only change
    // attacks landing on `dirty`; sliders outside `dirty` whose rays change must attack at least
    // one square of `dirty` in posBefore (the closest changed square along that ray).
    template<class OldPiece, class NewPiece, class Emit>
    static bool s19EmitThreatDiff(const S19Pos& posBefore, const S19Pos& posAfter, Bitboard dirty,
                                  OldPiece&& oldPieceAt, NewPiece&& newPieceAt, Emit&& emit) {
        // 1. Attackers on dirty squares: piece moved, left, arrived, or changed.
        for (int c = 0; c < 2; ++c) {
            Bitboard pawnsB = posBefore.bb[makePiece(c, PT_PAWN)] & dirty;
            while (pawnsB) {
                const int from = pop_lsb(pawnsB);
                Bitboard att = PAWN_ATT[c][from] & posBefore.pawnTargets;
                while (att) {
                    const int to = pop_lsb(att);
                    if (!emit(c * 8 + 1, from, to, s19Piece(oldPieceAt(to)), false)) return false;
                }
            }
            Bitboard pawnsA = posAfter.bb[makePiece(c, PT_PAWN)] & dirty;
            while (pawnsA) {
                const int from = pop_lsb(pawnsA);
                Bitboard att = PAWN_ATT[c][from] & posAfter.pawnTargets;
                while (att) {
                    const int to = pop_lsb(att);
                    if (!emit(c * 8 + 1, from, to, s19Piece(newPieceAt(to)), true)) return false;
                }
            }
            for (int pt = PT_KNIGHT; pt <= PT_QUEEN; ++pt) {
                const int pc = makePiece(c, pt);
                const int sfType = pt + 1;
                Bitboard pcsB = posBefore.bb[pc] & dirty;
                if (pcsB) {
                    const Bitboard targets = (sfType == 2 || sfType == 5) ? posBefore.queenTargets : posBefore.minorSliderTargets;
                    while (pcsB) {
                        const int from = pop_lsb(pcsB);
                        Bitboard att = s19Attacks(sfType, from, posBefore.occ, c) & targets;
                        while (att) {
                            const int to = pop_lsb(att);
                            if (!emit(c * 8 + sfType, from, to, s19Piece(oldPieceAt(to)), false)) return false;
                        }
                    }
                }
                Bitboard pcsA = posAfter.bb[pc] & dirty;
                if (pcsA) {
                    const Bitboard targets = (sfType == 2 || sfType == 5) ? posAfter.queenTargets : posAfter.minorSliderTargets;
                    while (pcsA) {
                        const int from = pop_lsb(pcsA);
                        Bitboard att = s19Attacks(sfType, from, posAfter.occ, c) & targets;
                        while (att) {
                            const int to = pop_lsb(att);
                            if (!emit(c * 8 + sfType, from, to, s19Piece(newPieceAt(to)), true)) return false;
                        }
                    }
                }
            }
        }
        // 2. Non-dirty pawns/knights attacking dirty squares, plus discovering non-dirty sliders
        //    whose rays touch dirty squares (single pass over dirty using posBefore.occ).
        const Bitboard wpKeep = posAfter.bb[WP] & ~dirty;
        const Bitboard bpKeep = posAfter.bb[BP] & ~dirty;
        const Bitboard wnKeep = posAfter.bb[WN] & ~dirty;
        const Bitboard bnKeep = posAfter.bb[BN] & ~dirty;
        const Bitboard bqKeep = (posAfter.bb[WB] | posAfter.bb[BB] | posAfter.bb[WQ] | posAfter.bb[BQ]) & ~dirty;
        const Bitboard rqKeep = (posAfter.bb[WR] | posAfter.bb[BR] | posAfter.bb[WQ] | posAfter.bb[BQ]) & ~dirty;
        Bitboard sliderSrc = 0;
        Bitboard d = dirty;
        while (d) {
            const int to = pop_lsb(d);
            const Bitboard toBB = sqBB(to);
            if (toBB & posBefore.queenTargets) {
                const int attB = s19Piece(oldPieceAt(to));
                if (toBB & posBefore.pawnTargets) {
                    Bitboard wp = PAWN_ATT[BLACK][to] & wpKeep;
                    while (wp) if (!emit(1, pop_lsb(wp), to, attB, false)) return false;
                    Bitboard bp = PAWN_ATT[WHITE][to] & bpKeep;
                    while (bp) if (!emit(9, pop_lsb(bp), to, attB, false)) return false;
                }
                Bitboard wn = KNIGHT_ATT[to] & wnKeep;
                while (wn) if (!emit(2, pop_lsb(wn), to, attB, false)) return false;
                Bitboard bn = KNIGHT_ATT[to] & bnKeep;
                while (bn) if (!emit(10, pop_lsb(bn), to, attB, false)) return false;
            }
            if (toBB & posAfter.queenTargets) {
                const int attA = s19Piece(newPieceAt(to));
                if (toBB & posAfter.pawnTargets) {
                    Bitboard wp = PAWN_ATT[BLACK][to] & wpKeep;
                    while (wp) if (!emit(1, pop_lsb(wp), to, attA, true)) return false;
                    Bitboard bp = PAWN_ATT[WHITE][to] & bpKeep;
                    while (bp) if (!emit(9, pop_lsb(bp), to, attA, true)) return false;
                }
                Bitboard wn = KNIGHT_ATT[to] & wnKeep;
                while (wn) if (!emit(2, pop_lsb(wn), to, attA, true)) return false;
                Bitboard bn = KNIGHT_ATT[to] & bnKeep;
                while (bn) if (!emit(10, pop_lsb(bn), to, attA, true)) return false;
            }
            if (bqKeep) sliderSrc |= getBishopAttacks(to, posBefore.occ) & bqKeep;
            if (rqKeep) sliderSrc |= getRookAttacks(to, posBefore.occ) & rqKeep;
        }
        // 3. Non-dirty sliders whose rays intersect dirty: emit only gained/lost or dirty targets.
        if (sliderSrc) {
            for (int c = 0; c < 2; ++c) {
                for (int pt = PT_BISHOP; pt <= PT_QUEEN; ++pt) {
                    Bitboard pcs = posAfter.bb[makePiece(c, pt)] & sliderSrc;
                    if (!pcs) continue;
                    const int sfType = pt + 1;
                    const Bitboard targetsB = sfType == 5 ? posBefore.queenTargets : posBefore.minorSliderTargets;
                    const Bitboard targetsA = sfType == 5 ? posAfter.queenTargets  : posAfter.minorSliderTargets;
                    while (pcs) {
                        const int from = pop_lsb(pcs);
                        const Bitboard attB = s19Attacks(sfType, from, posBefore.occ, c);
                        const Bitboard attA = s19Attacks(sfType, from, posAfter.occ, c);
                        Bitboard rem = (attB & (~attA | dirty)) & targetsB;
                        Bitboard add = (attA & (~attB | dirty)) & targetsA;
                        while (rem) {
                            const int to = pop_lsb(rem);
                            const int pc = (sqBB(to) & dirty) ? oldPieceAt(to) : newPieceAt(to);
                            if (!emit(c * 8 + sfType, from, to, s19Piece(pc), false)) return false;
                        }
                        while (add) {
                            const int to = pop_lsb(add);
                            if (!emit(c * 8 + sfType, from, to, s19Piece(newPieceAt(to)), true)) return false;
                        }
                    }
                }
            }
        }
        return true;
    }
    // Feature indices for one perspective, sorted and unique.
    static int s19TupleIndices(const S19Tuple* tuples, int n, const int* mb, int persp, int ksq, int* out) {
        const int orient = (fileOf(ksq) < 4 ? 7 : 0) ^ (56 * persp);
        int m = 0;
        for (int i = 0; i < n; ++i) {
            const int index = s19ThreatIndex(persp, tuples[i].attacker, tuples[i].from, tuples[i].to,
                                             s19Piece(mb[tuples[i].to]), orient);
            if (index < S19_THREATS) out[m++] = index;
        }
        std::sort(out, out + m);
        return (int)(std::unique(out, out + m) - out);
    }
    // A pawn pair, canonical (the two squares ascending). Which feature index it is depends on the
    // perspective, so the set is enumerated once and indexed per side; the enumeration walks the
    // lower square outwards, which makes the list sorted without any sorting.
    // The colours belong to the pair: a capture can change one without changing the squares, and the
    // index is computed from 48*colour + square, so the same two squares with a different colour on
    // one of them are two different features.
    struct S19Pair {
        uint8_t a, b, ca, cb;
    };
    static inline uint32_t s19PairKey(const S19Pair& q) {
        return ((uint32_t)q.a << 10) | ((uint32_t)q.b << 4) | ((uint32_t)q.ca << 1) | (uint32_t)q.cb;
    }
    static int s19PairTuples(const S19Pos& pos, S19Pair* out, int cap, bool* truncated = nullptr) {
        int n = 0;
        if (truncated) *truncated = false;
        Bitboard pawns = pos.bb[WP] | pos.bb[BP];
        while (pawns) {
            const int a = pop_lsb(pawns);
            Bitboard rest = pawns;
            while (rest) {
                const int b = pop_lsb(rest);
                const int df = fileOf(b) - fileOf(a);
                if (df < -1 || df > 1) continue;
                if (n >= cap) { if (truncated) *truncated = true; return n; }
                out[n].a = (uint8_t)a;
                out[n].b = (uint8_t)b;
                out[n].ca = (uint8_t)((pos.bb[WP] >> a) & 1 ? WHITE : BLACK);
                out[n].cb = (uint8_t)((pos.bb[WP] >> b) & 1 ? WHITE : BLACK);
                ++n;
            }
        }
        return n;
    }
    // Emit only pawn-pair weight rows involving squares in `pawnDirty` (whose pawn occupancy or
    // colour differs between the two positions). Because every emitted pair touches a changed
    // pawn square, no pair can match across before/after, so callers push directly without sorting
    // or merging.
    template<class Push>
    static bool s19EmitChangedPairs(const S19Pos& pos, Bitboard pawnDirty, int p, int ksq, bool isAdd, Push&& push) {
        const Bitboard allPawns = pos.bb[WP] | pos.bb[BP];
        const Bitboard dirtyHere = pawnDirty & allPawns;
        Bitboard d = dirtyHere;
        while (d) {
            const int u = pop_lsb(d);
            const int cu = ((pos.bb[WP] >> u) & 1) ? WHITE : BLACK;
            const int fu = fileOf(u);
            Bitboard nbrs = allPawns & (FILE_MASKS[fu] | ADJ_FILE_MASKS[fu]);
            while (nbrs) {
                const int v = pop_lsb(nbrs);
                if (v == u) continue;
                if ((sqBB(v) & dirtyHere) && v < u) continue;
                const int a = u < v ? u : v;
                const int b = u < v ? v : u;
                const int cv = ((pos.bb[WP] >> v) & 1) ? WHITE : BLACK;
                const int ca = u < v ? cu : cv;
                const int cb = u < v ? cv : cu;
                const int8_t* w = s19->pairW +
                    (size_t)(s19PairIndex(p, ksq, a, ca, b, cb) - S19_PAIR_BASE) * S19_L;
                if (!push(w, isAdd)) return false;
            }
        }
        return true;
    }
    // Every active pawn-pair index for one perspective, sorted and unique.
    static int s19PairIndices(const S19Pos& pos, int persp, int ksq, int* out, int cap) {
        int n = 0;
        Bitboard pawns = pos.bb[WP] | pos.bb[BP];
        while (pawns) {
            const int a = pop_lsb(pawns);
            const int fa = fileOf(a);
            const int ca = (pos.bb[WP] >> a) & 1 ? WHITE : BLACK;
            Bitboard rest = pawns & (FILE_MASKS[fa] | ADJ_FILE_MASKS[fa]);
            while (rest) {
                const int k = pop_lsb(rest);
                if (n >= cap) break;
                out[n++] = s19PairIndex(persp, ksq, a, ca, k, (pos.bb[WP] >> k) & 1 ? WHITE : BLACK);
            }
        }
        std::sort(out, out + n);
        return (int)(std::unique(out, out + n) - out);
    }

    // Feature-transformer rows, applied in batches so the whole batch can be prefetched first.
    // A row is 1 KB of a 60-70 MB table, so without the prefetch each row costs a memory latency
    // (measured: 319 ns cold for one row) and the additions serialise on it. Issuing the prefetches
    // up front lets the loads overlap: the same work costs a fraction of that.
    // Upper bound for one row batch (both perspectives together). It has to hold the full refresh
    // (32 pieces + the pair indices + the threat indices, each capped below) and the incremental
    // update (per perspective: at most 7 psq rows + 2*S19_MAX_LOCAL pairs + 2*S19_MAX_LOCAL threats),
    // so it is sized from the caps rather than guessed: 32 + 1024 + 512 = 1568 for a refresh and
    // 2 * (7 + 384 + 384) = 1550 for an update. The asserts below check that this stays true.
    static constexpr int S19_MAX_ROWS = 2048;
    static void s19ApplyRowsPortable(int16_t** NN_RESTRICT accs, const int8_t* const* NN_RESTRICT rows,
                                     const uint8_t* NN_RESTRICT add, int n) {
        for (int i = 0; i < n; ++i) {
            if (add[i]) s19RowAddPortable(accs[i], rows[i]);
            else        s19RowSubPortable(accs[i], rows[i]);
        }
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    template<bool UsePrefetch, bool TwoLine = false>
    __attribute__((noinline)) static void s19ApplyRowsNeonImpl(int16_t** NN_RESTRICT accs,
                                                              const int8_t* const* NN_RESTRICT rows,
                                                              const uint8_t* NN_RESTRICT add, int n, int dist) {
        // Sixteen 128-bit registers hold 128 int16 lanes (one eighth of an accumulator, 128 bytes
        // of int8 weights = 2 cache lines). Keeping them across every consecutive row for the same
        // perspective loads and stores each 2 KB accumulator once per perspective instead of once
        // per chunked ahead8 slice. Sixteen registers leave ample room for weight loads on ARM64's
        // 32-register NEON file without spilling.
#define S19_NEON_PAIR(op, a, b, off) do { \
            const int8x16_t bytes = vld1q_s8(w + (off)); \
            a = v##op##w_s8(a, vget_low_s8(bytes)); \
            b = v##op##w_high_s8(b, bytes); \
        } while (0)
#define S19_NEON_APPLY128(op) do { \
            S19_NEON_PAIR(op, r0,  r1,    0); S19_NEON_PAIR(op, r2,  r3,   16); \
            S19_NEON_PAIR(op, r4,  r5,   32); S19_NEON_PAIR(op, r6,  r7,   48); \
            S19_NEON_PAIR(op, r8,  r9,   64); S19_NEON_PAIR(op, r10, r11,  80); \
            S19_NEON_PAIR(op, r12, r13,  96); S19_NEON_PAIR(op, r14, r15, 112); \
        } while (0)
        auto pf2 = [](const int8_t* p) {
            __builtin_prefetch(p + 0,  0, 3);
            __builtin_prefetch(p + 64, 0, 3);
        };
        auto pf4 = [](const int8_t* p) {
            __builtin_prefetch(p + 0,   0, 3);
            __builtin_prefetch(p + 64,  0, 3);
            __builtin_prefetch(p + 128, 0, 3);
            __builtin_prefetch(p + 192, 0, 3);
        };
        const int8_t* ordered[256];
        int i = 0;
        while (i < n) {
            int k = i;
            while (k + 1 < n && accs[k + 1] == accs[i]) ++k;
            if (__builtin_expect(s19RowChunk > 0, 0) && k - i + 1 > s19RowChunk)
                k = i + s19RowChunk - 1;
            if (k == i) {
                if constexpr (UsePrefetch) {
                    if (i == 0) {
                        if constexpr (TwoLine) pf2(rows[0]); else s19PrefetchRow(rows[0]);
                    }
                    const int pfEnd = min(i + 1 + dist, n);
                    for (int j = i + 1; j < pfEnd; ++j) {
                        if constexpr (TwoLine) pf2(rows[j]); else s19PrefetchRow(rows[j]);
                    }
                }
                if (add[i]) s19RowAddNeon(accs[i], rows[i]);
                else        s19RowSubNeon(accs[i], rows[i]);
                ++i;
                continue;
            }
            const int cnt = k - i + 1;
            const int8_t* const* curRows = rows + i;
            const uint8_t* curAdd = add + i;
            int addCount = 0;
            for (int t = 0; t < cnt; ++t) addCount += curAdd[t] != 0;
            int split = -1;
            if (addCount == cnt || addCount == 0) {
                split = addCount;
            } else if (cnt <= 256) {
                // Partition adds before subs (int16 wrap-around add/sub is commutative) to
                // eliminate branch mispredictions across all 8 outer passes.
                int a = 0, s = addCount;
                for (int t = 0; t < cnt; ++t) {
                    if (curAdd[t]) ordered[a++] = curRows[t];
                    else           ordered[s++] = curRows[t];
                }
                curRows = ordered;
                split = addCount;
            }
            const int pfFirst = UsePrefetch ? min(dist, cnt) : 0;
            const int tail = cnt - pfFirst;
            if constexpr (UsePrefetch) {
                for (int j = 0; j < pfFirst; ++j) {
                    if constexpr (TwoLine) pf2(curRows[j]); else s19PrefetchRow(curRows[j]);
                }
            }
            for (int base = 0; base < S19_L; base += 128) {
                int16_t* acc = accs[i] + base;
                int16x8_t r0  = vld1q_s16(acc),       r1  = vld1q_s16(acc + 8);
                int16x8_t r2  = vld1q_s16(acc + 16),  r3  = vld1q_s16(acc + 24);
                int16x8_t r4  = vld1q_s16(acc + 32),  r5  = vld1q_s16(acc + 40);
                int16x8_t r6  = vld1q_s16(acc + 48),  r7  = vld1q_s16(acc + 56);
                int16x8_t r8  = vld1q_s16(acc + 64),  r9  = vld1q_s16(acc + 72);
                int16x8_t r10 = vld1q_s16(acc + 80),  r11 = vld1q_s16(acc + 88);
                int16x8_t r12 = vld1q_s16(acc + 96),  r13 = vld1q_s16(acc + 104);
                int16x8_t r14 = vld1q_s16(acc + 112), r15 = vld1q_s16(acc + 120);
                // TwoLine mode prefetches exactly 2 lines (128 B) per row pass, halving in-flight
                // cache-line hints. Default 4-line mode covers two consecutive 128-lane passes per
                // 256-byte slab: even passes prefetch t+dist for the current slab, odd passes prime
                // the next slab, and the final pass primes the next perspective group / chunk.
                const bool evenPass = (base & 255) == 0;
                const bool hasMore = (!TwoLine && base == 0 && s19PrefetchLines > 4);
                const bool nextSlab = (base + 128 < S19_L);
                auto pfAt = [&](int t) {
                    if constexpr (TwoLine) {
                        if (t + dist < cnt) {
                            pf2(curRows[t + dist] + base);
                        } else {
                            const int pfIdx = t - tail;
                            if (pfIdx >= 0) {
                                if (nextSlab) pf2(curRows[pfIdx] + base + 128);
                                else if (k + 1 + pfIdx < n) pf2(rows[k + 1 + pfIdx]);
                            }
                        }
                    } else if (evenPass) {
                        if (t + dist < cnt) {
                            pf4(curRows[t + dist] + base);
                            if (__builtin_expect(hasMore, 0))
                                s19PrefetchRowMore(curRows[t + dist], s19PrefetchLines);
                        }
                    } else {
                        const int pfIdx = t - tail;
                        if (pfIdx >= 0) {
                            if (nextSlab) pf4(curRows[pfIdx] + base + 128);
                            else if (k + 1 + pfIdx < n) s19PrefetchRow(rows[k + 1 + pfIdx]);
                        }
                    }
                };
                if (split < 0) {
                    for (int t = 0; t < cnt; ++t) {
                        if constexpr (UsePrefetch) pfAt(t);
                        const int8_t* w = curRows[t] + base;
                        if (curAdd[t]) { S19_NEON_APPLY128(add); }
                        else           { S19_NEON_APPLY128(sub); }
                    }
                } else {
                    for (int t = 0; t < split; ++t) {
                        if constexpr (UsePrefetch) pfAt(t);
                        const int8_t* w = curRows[t] + base;
                        S19_NEON_APPLY128(add);
                    }
                    for (int t = split; t < cnt; ++t) {
                        if constexpr (UsePrefetch) pfAt(t);
                        const int8_t* w = curRows[t] + base;
                        S19_NEON_APPLY128(sub);
                    }
                }
                vst1q_s16(acc,       r0);  vst1q_s16(acc + 8,   r1);
                vst1q_s16(acc + 16,  r2);  vst1q_s16(acc + 24,  r3);
                vst1q_s16(acc + 32,  r4);  vst1q_s16(acc + 40,  r5);
                vst1q_s16(acc + 48,  r6);  vst1q_s16(acc + 56,  r7);
                vst1q_s16(acc + 64,  r8);  vst1q_s16(acc + 72,  r9);
                vst1q_s16(acc + 80,  r10); vst1q_s16(acc + 88,  r11);
                vst1q_s16(acc + 96,  r12); vst1q_s16(acc + 104, r13);
                vst1q_s16(acc + 112, r14); vst1q_s16(acc + 120, r15);
            }
            i = k + 1;
        }
#undef S19_NEON_APPLY128
#undef S19_NEON_PAIR
    }
    static void s19ApplyRowsNeon(int16_t** NN_RESTRICT accs, const int8_t* const* NN_RESTRICT rows,
                                 const uint8_t* NN_RESTRICT add, int n) {
        s19ApplyRowsNeonImpl<false, false>(accs, rows, add, n, 0);
    }
    static void s19ApplyRowsNeonPrefetch(int16_t** NN_RESTRICT accs, const int8_t* const* NN_RESTRICT rows,
                                         const uint8_t* NN_RESTRICT add, int n, int dist) {
        if (__builtin_expect(s19PrefetchLines == 2, 1))
            s19ApplyRowsNeonImpl<true, true>(accs, rows, add, n, dist);
        else
            s19ApplyRowsNeonImpl<true, false>(accs, rows, add, n, dist);
    }
    static void s19ApplyRowsNeonPrefetch2(int16_t** NN_RESTRICT accs, const int8_t* const* NN_RESTRICT rows,
                                          const uint8_t* NN_RESTRICT add, int n, int dist) {
        s19ApplyRowsNeonImpl<true, true>(accs, rows, add, n, dist);
    }
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx512bw,avx512vl")))
    static void s19ApplyRowsAVX512(int16_t** NN_RESTRICT accs, const int8_t* const* NN_RESTRICT rows,
                                   const uint8_t* NN_RESTRICT add, int n) {
        // The obvious shape -- for each row, read the accumulator, add, write it back -- moves 4 KB of
        // L1 traffic (2 KB read + 2 KB write) for every 1 KB of weights, and every read of a cache line
        // has to wait for the previous row's store to the same line. Instead a whole 2 KB accumulator
        // is loaded into 32 zmm registers (half of it, 512 int16 = 16 registers, at a time) and every
        // row of the group is applied to it there, so the accumulator is stored twice per group rather
        // than once per row. Integer adds, so the result is bit-identical.
        int i = 0;
        while (i < n) {
            int k = i;
            while (k + 1 < n && accs[k + 1] == accs[i]) ++k;
            for (int half = 0; half < 2; ++half) {
                const int base = half * 512;
                int16_t* NN_RESTRICT acc = accs[i] + base;
                __m512i r[16];
                for (int c = 0; c < 16; ++c) r[c] = _mm512_loadu_si512((const void*)(acc + c * 32));
                for (int t = i; t <= k; ++t) {
                    const int8_t* NN_RESTRICT w = rows[t] + base;
                    if (add[t]) {
                        for (int c = 0; c < 16; ++c)
                            r[c] = _mm512_add_epi16(r[c], _mm512_cvtepi8_epi16(
                                       _mm256_loadu_si256((const __m256i*)(w + c * 32))));
                    } else {
                        for (int c = 0; c < 16; ++c)
                            r[c] = _mm512_sub_epi16(r[c], _mm512_cvtepi8_epi16(
                                       _mm256_loadu_si256((const __m256i*)(w + c * 32))));
                    }
                }
                for (int c = 0; c < 16; ++c) _mm512_storeu_si512((void*)(acc + c * 32), r[c]);
            }
            i = k + 1;
        }
    }
    __attribute__((target("avx2")))
    static void s19ApplyRowsAVX2(int16_t** NN_RESTRICT accs, const int8_t* const* NN_RESTRICT rows,
                                 const uint8_t* NN_RESTRICT add, int n) {
        // Same trick as the 512-bit version: 16 ymm registers hold 256 int16, so a 1 KB accumulator
        // is applied in four quarters that stay in registers across the whole group.
        int i = 0;
        while (i < n) {
            int k = i;
            while (k + 1 < n && accs[k + 1] == accs[i]) ++k;
            for (int quarter = 0; quarter < 4; ++quarter) {
                const int base = quarter * 256;
                int16_t* NN_RESTRICT acc = accs[i] + base;
                __m256i r[16];
                for (int c = 0; c < 16; ++c) r[c] = _mm256_loadu_si256((const __m256i*)(acc + c * 16));
                for (int t = i; t <= k; ++t) {
                    const int8_t* NN_RESTRICT w = rows[t] + base;
                    if (add[t]) {
                        for (int c = 0; c < 16; ++c)
                            r[c] = _mm256_add_epi16(r[c], _mm256_cvtepi8_epi16(
                                       _mm_loadu_si128((const __m128i*)(w + c * 16))));
                    } else {
                        for (int c = 0; c < 16; ++c)
                            r[c] = _mm256_sub_epi16(r[c], _mm256_cvtepi8_epi16(
                                       _mm_loadu_si128((const __m128i*)(w + c * 16))));
                    }
                }
                for (int c = 0; c < 16; ++c) _mm256_storeu_si256((__m256i*)(acc + c * 16), r[c]);
            }
            i = k + 1;
        }
    }
    inline bool s19HasAvx2() {
        static const bool ok = __builtin_cpu_supports("avx2");
        return ok;
    }
    inline bool s19HasVNNI() {
        static const bool ok = __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw");
        return ok;
    }
#endif
    static inline void s19ApplyRowsKernel(int16_t** NN_RESTRICT accs, const int8_t* const* NN_RESTRICT rows,
                                           const uint8_t* NN_RESTRICT add, int n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasVNNI()) { s19ApplyRowsAVX512(accs, rows, add, n); return; }
        if (s19HasAvx2()) { s19ApplyRowsAVX2(accs, rows, add, n); return; }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19UseNeon()) { s19ApplyRowsNeon(accs, rows, add, n); return; }
        s19ApplyRowsPortable(accs, rows, add, n); return;
#endif
        for (int i = 0; i < n; ++i) {
            if (add[i]) s19RowAdd(accs[i], rows[i]);
            else        s19RowSub(accs[i], rows[i]);
        }
    }
    static inline void s19ApplyRows(int16_t** NN_RESTRICT accs, const int8_t* const* NN_RESTRICT rows,
                                    const uint8_t* NN_RESTRICT add, int n, int prefetched = 0, int logical = -1) {
        Sf19Profile::Scope<Sf19Profile::RowUpdates> profile;
        // Logical rows preserve the old full-refresh counter; n is what actually touched weights.
        s19StatRows += (uint64_t)(logical >= 0 ? logical : n);
        s19StatRowsRead += (uint64_t)n;
        if (s19PrefetchMode == S19PrefetchOff) { s19ApplyRowsKernel(accs, rows, add, n); return; }
        if (s19PrefetchMode >= S19PrefetchAhead2) {
            const int distance = s19PrefetchMode == S19PrefetchAhead2 ? 2
                               : (s19PrefetchMode == S19PrefetchAhead3 ? 3
                               : (s19PrefetchMode == S19PrefetchAhead4 ? 4
                               : (s19PrefetchMode == S19PrefetchAhead6 ? 6
                               : (s19PrefetchMode == S19PrefetchAhead8 ? 8 : 16))));
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (s19UseNeon()) { s19ApplyRowsNeonPrefetch(accs, rows, add, n, distance); return; }
#endif
            const int first = min(distance, n);
            for (int i = 0; i < first; ++i) s19PrefetchRow(rows[i]);
            for (int i = 0; i < n; i += distance) {
                const int next = i + distance;
                for (int j = next; j < min(next + distance, n); ++j) s19PrefetchRow(rows[j]);
                s19ApplyRowsKernel(accs + i, rows + i, add + i, min(distance, n - i));
            }
            // Keep the existing call shape (and profiler count) for an empty batch.
            if (!n) s19ApplyRowsKernel(accs, rows, add, n);
            return;
        }
        // split skips only rows actually hinted during discovery; batch starts at zero, and both
        // deliberately repeats the early hints to reproduce the old scheduling for A/B runs.
        const int start = s19PrefetchMode == S19PrefetchSplit ? prefetched : 0;
        for (int i = start; i < n; ++i) s19PrefetchRow(rows[i]);
        s19ApplyRowsKernel(accs, rows, add, n);
    }
    static inline void s19ApplyRowsActive(int16_t** accs, const int8_t* const* rows, const uint8_t* add, int n) {
        s19ApplyRows(accs, rows, add, n);
    }

    // Real-weight hot/cold and prefetch microbenchmark; no engine state or SF19 counters are changed.
    // The 128 MiB eviction buffer is larger than common last-level caches; it is traversed outside
    // each cold timing. The row permutation is coprime to the combined table size, so it does not
    // repeat for the default trial. Hot trials use eight distinct rows (8 KiB) and warm them first.
    static volatile uint64_t s19RowBenchSink = 0;
    static const int8_t* s19RowBenchRow(int i, int group, bool hot) {
        constexpr int total = S19_THREATS + S19_PAIRS + S19_PSQ;
        static_assert(total == 131952, "SF19 row benchmark permutation");
        const int index = (int)(((uint64_t)(hot ? i % 8 : i) * 7919 + (unsigned)group * 9973 + 17) % total);
        if (index < S19_THREATS) return s19->threatW + (size_t)index * S19_L;
        if (index < S19_THREATS + S19_PAIRS) return s19->pairW + (size_t)(index - S19_THREATS) * S19_L;
        return s19->psqW + (size_t)(index - S19_THREATS - S19_PAIRS) * S19_L;
    }
    template<int Lines> static inline void s19RowBenchPrefetch(const int8_t* p) {
        if constexpr (Lines >= 1) __builtin_prefetch(p, 0, 3);
        if constexpr (Lines >= 2) __builtin_prefetch(p + 64, 0, 3);
        if constexpr (Lines >= 4) {
            __builtin_prefetch(p + 128, 0, 3);
            __builtin_prefetch(p + 192, 0, 3);
        }
        if constexpr (Lines >= 8) {
            __builtin_prefetch(p + 256, 0, 3); __builtin_prefetch(p + 320, 0, 3);
            __builtin_prefetch(p + 384, 0, 3); __builtin_prefetch(p + 448, 0, 3);
        }
        if constexpr (Lines >= 16) {
            __builtin_prefetch(p + 512, 0, 3); __builtin_prefetch(p + 576, 0, 3);
            __builtin_prefetch(p + 640, 0, 3); __builtin_prefetch(p + 704, 0, 3);
            __builtin_prefetch(p + 768, 0, 3); __builtin_prefetch(p + 832, 0, 3);
            __builtin_prefetch(p + 896, 0, 3); __builtin_prefetch(p + 960, 0, 3);
        }
    }
    template<int Lines> static void s19RowBenchRun(int16_t** accs, const int8_t* const* rows,
                                                    const uint8_t* add, int n, int group, int distance) {
        for (int i = 0; i < n; i += group) {
            if (group == 1) {
                if constexpr (Lines) s19RowBenchPrefetch<Lines>(rows[i]);
                if (i & 1) s19RowSub(accs[0], rows[i]);
                else       s19RowAdd(accs[0], rows[i]);
                continue;
            }
            if constexpr (Lines) {
                if (distance == 0) {
                    for (int j = 0; j < group; ++j) s19RowBenchPrefetch<Lines>(rows[i + j]);
                } else {
#if defined(__aarch64__) && defined(__ARM_NEON)
                    if constexpr (Lines == 4) {
                        if (s19UseNeon()) {
                            s19ApplyRowsNeonPrefetch(accs, rows + i, add, group, distance);
                            continue;
                        }
                    } else if constexpr (Lines == 2) {
                        if (s19UseNeon()) {
                            s19ApplyRowsNeonPrefetch2(accs, rows + i, add, group, distance);
                            continue;
                        }
                    }
#endif
                    const int first = min(distance, group);
                    for (int j = 0; j < first; ++j) s19RowBenchPrefetch<Lines>(rows[i + j]);
                    for (int j = 0; j < group; j += distance) {
                        const int next = j + distance;
                        for (int k = next; k < min(next + distance, group); ++k) s19RowBenchPrefetch<Lines>(rows[i + k]);
                        s19ApplyRowsKernel(accs + j, rows + i + j, add + j, min(distance, group - j));
                    }
                    continue;
                }
            }
            s19ApplyRowsKernel(accs, rows + i, add, group);
        }
    }
    static void s19RowBenchDispatch(int16_t** accs, const int8_t* const* rows, const uint8_t* add,
                                    int n, int group, int lines, int distance) {
        switch (lines) {
            case 1: s19RowBenchRun<1>(accs, rows, add, n, group, distance); break;
            case 2: s19RowBenchRun<2>(accs, rows, add, n, group, distance); break;
            case 4: s19RowBenchRun<4>(accs, rows, add, n, group, distance); break;
            case 8: s19RowBenchRun<8>(accs, rows, add, n, group, distance); break;
            case 16: s19RowBenchRun<16>(accs, rows, add, n, group, distance); break;
            default: s19RowBenchRun<0>(accs, rows, add, n, group, distance); break;
        }
    }
    static void s19RowBenchEvict(const vector<uint64_t>& buffer) {
        const volatile uint64_t* p = buffer.data();
        uint64_t sum = 0;
        for (size_t i = 0; i < buffer.size(); i += 8) sum ^= p[i];
        s19RowBenchSink ^= sum;
    }
    static int s19RowBench(int iterations) {
        struct Case { const char* name; int lines, distance; };
        static const Case cases[] = {{"none",0,0}, {"all-1",1,0}, {"all-4",4,0}, {"all-8",8,0},
                                     {"all-16",16,0}, {"ahead-2x2",2,2}, {"ahead-2x4",2,4},
                                     {"ahead-2",4,2}, {"ahead-3",4,3}, {"ahead-4",4,4},
                                     {"ahead-8",4,8}, {"ahead-16",4,16},
                                     {"ahead-8x8",8,8}, {"ahead-8x16",16,8}};
        const int n = ((min(max(iterations, 128), 131072) + 127) / 128) * 128;
        vector<uint64_t> eviction(16 * 1024 * 1024, 0);  // 128 MiB, one volatile read per 64 B
        s19RowBenchEvict(eviction);
        vector<const int8_t*> rows(n);
        int16_t acc[2][S19_L], reference[2][S19_L];
        int16_t* accs[128]; uint8_t add[128];
        bool ok = true;
        cout << "SF19 row benchmark: " << n << " rows/case; median of 3; ns/row (lower is better)\n";
        cout << "hot: 8 distinct rows; cold: 128 MiB eviction before each trial (not timed); real SF19 weights\n";
        cout << "group 1 = single row; 8/32 = two perspectives; 128 = one refresh perspective; add/sub as applicable\n";
        cout << "all-N = N 64-byte lines/row prefetched before the batch; ahead-D = D rows ahead in chunks; xN = lines\n";
        cout << "state  group  policy        median ns/row   runs (ns/row)\n";
        for (int group : {1, 8, 32, 128}) for (int hot = 1; hot >= 0; --hot) {
            for (int i = 0; i < n; ++i) rows[i] = s19RowBenchRow(i, group, hot != 0);
            for (int j = 0; j < group; ++j) {
                accs[j] = acc[group == 128 || j < group / 2 || group == 1 ? 0 : 1];
                add[j] = (uint8_t)(group == 128 || (j & 1) == 0);
            }
            for (int p = 0; p < 2; ++p) memcpy(reference[p], s19->ftBias, sizeof(reference[p]));
            for (int i = 0; i < n; ++i) {
                const int j = i % group;
                if (group == 1 ? (i & 1) == 0 : add[j]) s19RowAddPortable(reference[accs[j] == acc[0] ? 0 : 1], rows[i]);
                else s19RowSubPortable(reference[accs[j] == acc[0] ? 0 : 1], rows[i]);
            }
            for (const Case& c : cases) {
                if (group == 1 && c.distance) continue;
                if (c.distance > group) continue;
                double runs[3];
                for (int r = 0; r < 3; ++r) {
                    if (!hot) s19RowBenchEvict(eviction);
                    for (int p = 0; p < 2; ++p) memcpy(acc[p], s19->ftBias, sizeof(acc[p]));
                    if (hot) s19RowBenchDispatch(accs, rows.data(), add, min(n, group * 16), group, 0, 0);
                    for (int p = 0; p < 2; ++p) memcpy(acc[p], s19->ftBias, sizeof(acc[p]));
                    const auto t0 = chrono::steady_clock::now();
                    s19RowBenchDispatch(accs, rows.data(), add, n, group, c.lines, c.distance);
                    const auto t1 = chrono::steady_clock::now();
                    runs[r] = chrono::duration_cast<chrono::nanoseconds>(t1 - t0).count() / (double)n;
                    if (memcmp(acc, reference, sizeof(acc))) { ok = false; cerr << "row benchmark bit mismatch: " << group << ' ' << c.name << '\n'; }
                }
                double median[3] = {runs[0], runs[1], runs[2]}; std::sort(median, median + 3);
                cout << left << setw(6) << (hot ? "hot" : "cold") << right << setw(5) << group << "  "
                     << left << setw(12) << c.name << right << fixed << setprecision(2) << setw(11) << median[1]
                     << "   " << runs[0] << ' ' << runs[1] << ' ' << runs[2] << '\n';
            }
        }
        cout << "RESULT: " << (ok ? "MATCH" : "MISMATCH") << " (portable int16 reference; all schedules)\n";
        return ok ? 0 : 1;
    }

    // Independent from-scratch reference; tests call this directly so Finny cannot mask a bug.
    static int s19RefreshFullInto(const Board& b, int p, int16_t* acc, const S19Pos* target = nullptr) {
        const int ksq = kingSquare(b, p);
        const int block = s19Block(b.pieceBB, p);
        S19Pos own;
        if (!target) own = s19MakePos(b.mailbox);
        const S19Pos& pos = target ? *target : own;
        int16_t* accs[S19_MAX_ROWS];
        const int8_t* rows[S19_MAX_ROWS];
        uint8_t add[S19_MAX_ROWS];
        int n = 0;
        memcpy(acc, s19->ftBias, sizeof(int16_t) * S19_L);
        for (int sq = 0; sq < 64; ++sq) {
            const int pc = b.mailbox[sq];
            if (pc == EMPTY) continue;
            rows[n] = s19->psqW + (size_t)s19PsqIndex(p, sq, pc, ksq, block) * S19_L;
            accs[n] = acc; add[n++] = 1;
        }
        int idx[1024];
        int m = s19PairIndices(pos, p, ksq, idx, 1024);
        assert(n + m <= S19_MAX_ROWS && "piece + pair rows overflow the batch buffer");
        for (int i = 0; i < m; ++i) {
            rows[n] = s19->pairW + (size_t)(idx[i] - S19_PAIR_BASE) * S19_L;
            accs[n] = acc; add[n++] = 1;
        }
        const int prefetched = s19PrefetchEarly ? n : 0;
        for (int i = 0; i < prefetched; ++i) s19PrefetchRow(rows[i]);
        S19Tuple tuples[512];
        bool truncated = false;
        const int t = s19ThreatTuples(pos, ~Bitboard(0), ~Bitboard(0), tuples, 512, &truncated);
        // A truncated enumeration cannot be repaired by the caller: this IS the from-scratch rebuild,
        // so there is nothing to fall back to. The bound is structural (a tuple is one (attacker,
        // target) pair and a piece has at most 15 enemy targets, so 16 * 15 = 240 < 512), which is
        // why this is an assertion rather than a recovery path.
        assert(!truncated && "full threat enumeration exceeded its cap");
        (void)truncated;
        m = s19TupleIndices(tuples, t, b.mailbox, p, ksq, idx);
        assert(n + m <= S19_MAX_ROWS && "threat rows overflow the batch buffer");
        for (int i = 0; i < m; ++i) {
            rows[n] = s19->threatW + (size_t)idx[i] * S19_L;
            accs[n] = acc; add[n++] = 1;
        }
        s19ApplyRows(accs, rows, add, n, prefetched);
        return n;
    }
    static void s19FinnyStore(S19FinnyEntry& e, const Board& b, const S19Pos& pos, const int16_t* acc,
                              int features, uint64_t generation, Bitboard dirty) {
        e.generation = generation; e.featureCount = features; e.pos = pos;
        if (dirty == ~Bitboard(0)) {
            for (int sq = 0; sq < 64; ++sq) e.mailbox[sq] = (uint8_t)b.mailbox[sq];
        } else {
            while (dirty) { const int sq = pop_lsb(dirty); e.mailbox[sq] = (uint8_t)b.mailbox[sq]; }
        }
        if (acc && acc != e.acc) memcpy(e.acc, acc, sizeof(e.acc));  // null: a delta already updated e.acc
    }
    // Apply only feature differences between the cached occupancy and this position. Return the
    // target feature count, or -1 when a full rebuild is safer (large diff or local-list overflow).
    static int s19FinnyDiff(const Board& b, int p, int ksq, int block, const S19Pos& pos,
                             S19FinnyEntry& e, int16_t* acc, Bitboard dirty) {
        if (popcount(dirty) > 16) return -1;
        int16_t* accs[S19_MAX_ROWS]; const int8_t* rows[S19_MAX_ROWS]; uint8_t add[S19_MAX_ROWS];
        int n = 0, removed = 0, added = 0;
        auto push = [&](const int8_t* w, bool isAdd) {
            if (n >= S19_MAX_ROWS) return false;
            if (s19PrefetchEarly) s19PrefetchRow(w);
            accs[n] = e.acc; rows[n] = w; add[n++] = (uint8_t)isAdd;
            if (isAdd) ++added; else ++removed;
            return true;
        };
        Bitboard squares = dirty;
        while (squares) {
            const int sq = pop_lsb(squares);
            const int oldPc = e.mailbox[sq], newPc = b.mailbox[sq];
            if (oldPc != EMPTY && !push(s19->psqW + (size_t)s19PsqIndex(p, sq, oldPc, ksq, block) * S19_L, false)) return -1;
            if (newPc != EMPTY && !push(s19->psqW + (size_t)s19PsqIndex(p, sq, newPc, ksq, block) * S19_L, true)) return -1;
        }
        const Bitboard pawnDirty = (e.pos.bb[WP] ^ pos.bb[WP]) | (e.pos.bb[BP] ^ pos.bb[BP]);
        if (pawnDirty) {
            if (!s19EmitChangedPairs(e.pos, pawnDirty, p, ksq, false, push)) return -1;
            if (!s19EmitChangedPairs(pos,   pawnDirty, p, ksq, true,  push)) return -1;
        }
        if (dirty) {
            const int orient = (fileOf(ksq) < 4 ? 7 : 0) ^ (56 * p);
            auto emit = [&](int attacker, int from, int to, int attacked, bool isAdd) {
                const int index = s19ThreatIndex(p, attacker, from, to, attacked, orient);
                if (index < S19_THREATS) return push(s19->threatW + (size_t)index * S19_L, isAdd);
                return true;
            };
            if (!s19EmitThreatDiff(e.pos, pos, dirty,
                                   [&](int sq) { return (int)e.mailbox[sq]; },
                                   [&](int sq) { return b.mailbox[sq]; }, emit))
                return -1;
        }
        const int features = e.featureCount - removed + added;
        if (features < 0 || features > S19_MAX_ROWS || n >= features) return -1;
        // Only mutate the cache after every overflow/economy check: fallback must leave it intact.
        // Applying there and copying out once avoids a second 2-KiB round trip through the board.
        s19ApplyRows(accs, rows, add, n, s19PrefetchEarly ? n : 0, features);
        if (acc != e.acc) memcpy(acc, e.acc, sizeof(e.acc));
        return features;
    }
    static void s19RefreshInto(const Board& b, int p, int16_t* acc) {
        Sf19Profile::Scope<Sf19Profile::FullRefresh> profile;
        const uint64_t logicalBefore = s19StatRows, readBefore = s19StatRowsRead;
        if (!s19FinnyEnabled) {
            s19RefreshFullInto(b, p, acc);
        } else {
            const int ksq = kingSquare(b, p), block = s19Block(b.pieceBB, p);
            const S19Pos pos = s19MakePosFrom(b.pieceBB, b.allBB);
            const uint64_t generation = s19FinnyGeneration.load(std::memory_order_relaxed);
            S19FinnyEntry& e = s19FinnyCache[s19FinnyIndex(p, ksq, block)];
            if (e.generation != generation) {
                ++s19StatFinnyMisses;
                const int features = s19RefreshFullInto(b, p, acc, &pos);
                s19FinnyStore(e, b, pos, acc, features, generation, ~Bitboard(0));
            } else {
                ++s19StatFinnyHits;
                Bitboard dirty = 0;
                for (int pc = 0; pc < 12; ++pc) dirty |= e.pos.bb[pc] ^ pos.bb[pc];
                if (!dirty) {
                    ++s19StatFinnySame;
                    memcpy(acc, e.acc, sizeof(e.acc));
                    s19StatRows += (uint64_t)e.featureCount;  // logical baseline, no weight rows read
                } else {
                    const int features = s19FinnyDiff(b, p, ksq, block, pos, e, acc, dirty);
                    if (features < 0) {
                        ++s19StatFinnyFallbacks;
                        const int full = s19RefreshFullInto(b, p, acc, &pos);
                        s19FinnyStore(e, b, pos, acc, full, generation, dirty);
                    } else s19FinnyStore(e, b, pos, nullptr, features, generation, dirty);
                }
            }
        }
        s19StatRefreshRows += s19StatRows - logicalBefore;
        s19StatRefreshRowsRead += s19StatRowsRead - readBefore;
    }
    static void s19RefreshSide(const Board& b, int p) { ++s19StatRefresh; s19RefreshInto(b, p, b.nnAcc[p]); }
    static void s19FinnyReport() {
        const uint64_t saved = s19StatRows > s19StatRowsRead ? s19StatRows - s19StatRowsRead : 0;
        const uint64_t refreshSaved = s19StatRefreshRows > s19StatRefreshRowsRead ? s19StatRefreshRows - s19StatRefreshRowsRead : 0;
        cout << "sf19 finny: enabled " << (s19FinnyEnabled ? "yes" : "no") << ", hits " << s19StatFinnyHits
             << ", misses " << s19StatFinnyMisses << ", fallbacks " << s19StatFinnyFallbacks
             << ", identical " << s19StatFinnySame << '\n';
        cout << "sf19 finny refresh rows: before " << s19StatRefreshRows << " after " << s19StatRefreshRowsRead
             << " saved " << refreshSaved << " (" << fixed << setprecision(3)
             << (s19StatRefreshRows ? 100.0 * refreshSaved / s19StatRefreshRows : 0.0) << "%)\n";
        cout << "sf19 finny rows: before " << s19StatRows << " after " << s19StatRowsRead << " saved " << saved
             << " (" << (s19StatRows ? 100.0 * saved / s19StatRows : 0.0) << "%)\n";
    }

    // The psq index space of a perspective is fixed by its own king: the bucket (which slab of
    // 22,528 entries) and the orientation (which way the board is mirrored). A move that leaves both
    // alone can be handled feature by feature; anything else changes every psq index at once.
    inline int s19KingOffset(int persp, int ksq) {
        const int flip = 56 * persp;
        return S19_KingBucket[ksq ^ flip] * 704 + ((fileOf(ksq) < 4 ? 7 : 0) ^ flip);
    }
    // The square changes a move makes, in the same terms makeMove uses.
    static inline void s19MoveSquares(const Move& m, int side, Bitboard& dirty, bool& pawnMoved) {
        const bool castle = (m.flag == CASTLE_K || m.flag == CASTLE_Q);
        int capSq = m.to;
        if (m.flag == EP_CAPTURE) capSq = (side == WHITE) ? m.to - 8 : m.to + 8;
        dirty = sqBB(m.from) | sqBB(m.to);
        if (m.captured != EMPTY) dirty |= sqBB(capSq);
        if (castle) {
            const int rookFrom = (side == WHITE) ? (m.flag == CASTLE_K ? 7 : 0) : (m.flag == CASTLE_K ? 63 : 56);
            const int rookTo   = (side == WHITE) ? (m.flag == CASTLE_K ? 5 : 3) : (m.flag == CASTLE_K ? 61 : 59);
            dirty |= sqBB(rookFrom) | sqBB(rookTo);
        }
        pawnMoved = typeOf(m.piece) == PT_PAWN || (m.captured != EMPTY && typeOf(m.captured) == PT_PAWN);
    }
    static inline int s19CaptureSquare(const Move& m) {
        return m.flag == EP_CAPTURE ? m.to + (colorOf(m.piece) == WHITE ? -8 : 8) : m.to;
    }
    static inline void s19CastleSquares(const Move& m, int& rookFrom, int& rookTo) {
        const int rank = colorOf(m.piece) == WHITE ? 0 : 56;
        rookFrom = rank + (m.flag == CASTLE_K ? 7 : 0);
        rookTo = rank + (m.flag == CASTLE_K ? 5 : 3);
    }
    // Recover the pre-position from the post-position only when an SF19 update is actually needed.
    // The move and board already contain everything: a normal move changes two squares, a capture
    // restores one, and castling/EP add only one more. No 360-byte board copy for illegal/pruned moves.
    static S19Pos s19PosBefore(const Board& b, const Move& m) {
        S19Pos p;
        memcpy(p.bb, b.pieceBB, sizeof(p.bb));
        Bitboard occ = b.allBB;
        const int finalPiece = (m.flag == PROMOTION || m.flag == PROMO_CAPTURE) ? m.promo : m.piece;
        p.bb[finalPiece] &= ~sqBB(m.to);
        occ &= ~sqBB(m.to);
        p.bb[m.piece] |= sqBB(m.from);
        occ |= sqBB(m.from);
        if (m.captured != EMPTY) {
            const Bitboard capBB = sqBB(s19CaptureSquare(m));
            p.bb[m.captured] |= capBB;
            occ |= capBB;
        }
        if (m.flag == CASTLE_K || m.flag == CASTLE_Q) {
            int rookFrom, rookTo; s19CastleSquares(m, rookFrom, rookTo);
            const int rookPiece = makePiece(colorOf(m.piece), PT_ROOK);
            p.bb[rookPiece] &= ~sqBB(rookTo);
            p.bb[rookPiece] |= sqBB(rookFrom);
            occ = (occ & ~sqBB(rookTo)) | sqBB(rookFrom);
        }
        s19PosTargets(p, occ);
        return p;
    }
    // The board's mailbox is already post-move. Only the squares touched by the move differ from
    // the pre-position; look up all others directly, avoiding a second copy at flush.
    static inline int s19PieceBefore(const Board& b, const Move& m, int sq) {
        if (sq == m.from) return m.piece;
        if (sq == m.to) return m.flag == EP_CAPTURE ? EMPTY : m.captured;
        if (m.flag == EP_CAPTURE && sq == s19CaptureSquare(m)) return m.captured;
        if (m.flag == CASTLE_K || m.flag == CASTLE_Q) {
            int rookFrom, rookTo; s19CastleSquares(m, rookFrom, rookTo);
            if (sq == rookFrom) return makePiece(colorOf(m.piece), PT_ROOK);
            if (sq == rookTo) return EMPTY;
        }
        return b.mailbox[sq];
    }
    // Apply the difference between the position before the move and the board as it now stands.
    static void s19ApplyMove(const Board& b, const Move& m, const int16_t (*prevAcc)[NN_H] = nullptr) {
        Sf19Profile::Scope<Sf19Profile::IncrementalUpdate> profile;
        ++s19StatMoves;
        const int side = colorOf(m.piece);  // independent of null moves that may intervene before flush
        const bool castle = (m.flag == CASTLE_K || m.flag == CASTLE_Q);
        const int capSq = s19CaptureSquare(m);
        const int finalPiece = (m.flag == PROMOTION || m.flag == PROMO_CAPTURE) ? m.promo : m.piece;
        Bitboard dirty;
        bool pawnMoved = false;
        s19MoveSquares(m, side, dirty, pawnMoved);

        const S19Pos posBefore = s19PosBefore(b, m);
        const S19Pos posAfter = s19MakePosFrom(b.pieceBB, b.allBB);
        const int ksqBefore[2] = {__builtin_ctzll(posBefore.bb[WK]), __builtin_ctzll(posBefore.bb[BK])};
        const int ksqAfter[2] = {__builtin_ctzll(b.pieceBB[WK]), __builtin_ctzll(b.pieceBB[BK])};

        // Which perspectives can be updated feature by feature: their own king must not have left
        // its bucket or changed orientation, and the material block (which selects the psq slab)
        // must be the same.
        bool full[2];
        int blockBefore[2] = {0, 0};
        for (int p = 0; p < 2; ++p) {
            if (s19KingOffset(p, ksqBefore[p]) != s19KingOffset(p, ksqAfter[p])) {
                full[p] = true;
            } else {
                blockBefore[p] = s19Block(posBefore.bb, p);
                full[p] = blockBefore[p] != s19Block(b.pieceBB, p);
            }
        }

        // Threat delta: enumerate only changed tuples once (no key buffers, sort, or merge loop).
        struct S19ThreatDelta { uint8_t attacker, from, to, attacked; };
        S19ThreatDelta addThreats[S19_MAX_LOCAL], remThreats[S19_MAX_LOCAL];
        int addThreatN = 0, remThreatN = 0;
        bool threatOverflow = false;
        if (!full[0] || !full[1]) {
            auto emit = [&](int attacker, int from, int to, int attacked, bool isAdd) {
                if (isAdd) {
                    if (addThreatN >= S19_MAX_LOCAL) return false;
                    addThreats[addThreatN++] = {(uint8_t)attacker, (uint8_t)from, (uint8_t)to, (uint8_t)attacked};
                } else {
                    if (remThreatN >= S19_MAX_LOCAL) return false;
                    remThreats[remThreatN++] = {(uint8_t)attacker, (uint8_t)from, (uint8_t)to, (uint8_t)attacked};
                }
                return true;
            };
            if (!s19EmitThreatDiff(posBefore, posAfter, dirty,
                                   [&](int sq) { return s19PieceBefore(b, m, sq); },
                                   [&](int sq) { return b.mailbox[sq]; }, emit))
                threatOverflow = true;
        }
        // A list that did not fit is not a superset of the true one, so a diff built from it would
        // leave rows behind and the accumulator would drift away from the position for the rest of
        // the search. Rebuild both perspectives from scratch instead: slower, always exact.
        if (threatOverflow) { s19RefreshSide(b, 0); s19RefreshSide(b, 1); return; }

        const Bitboard pawnDirty = pawnMoved ? ((posBefore.bb[WP] ^ posAfter.bb[WP]) | (posBefore.bb[BP] ^ posAfter.bb[BP])) : 0;

        // Both perspectives go into ONE batch: the rows come from three tables that together are
        // 130 MB, so the loop is limited by how many independent misses are in flight. Twice the
        // rows in flight is worth about as much as halving the work.
        int16_t* accs[S19_MAX_ROWS];
        const int8_t* rows[S19_MAX_ROWS];
        uint8_t add[S19_MAX_ROWS];
        int n = 0;
        bool overfull = false;
        for (int p = 0; p < 2; ++p) {
            if (full[p]) { s19RefreshSide(b, p); continue; }   // every psq index moved: rebuild
            const int ksq = ksqBefore[p];
            int16_t* acc = b.nnAcc[p];
            const int block = blockBefore[p];
            auto psqRow = [&](int pc, int sq) {
                return s19->psqW + (size_t)s19PsqIndex(p, sq, pc, ksq, block) * S19_L;
            };
            // Hint rows as they are found: the second perspective's diff can overlap the first
            // perspective's misses. split avoids repeating these hints at application.
            auto push = [&](const int8_t* w, int isAdd) {
                if (n >= S19_MAX_ROWS) { overfull = true; return; }   // cannot happen: see S19_MAX_ROWS
                if (s19PrefetchEarly) s19PrefetchRow(w);
                accs[n] = acc; rows[n] = w; add[n] = (uint8_t)isAdd; ++n;
            };
            auto pushBool = [&](const int8_t* w, bool isAdd) { push(w, isAdd ? 1 : 0); return !overfull; };
            push(psqRow(m.piece, m.from), 0);
            if (m.captured != EMPTY) push(psqRow(m.captured, capSq), 0);
            push(psqRow(finalPiece, m.to), 1);
            if (castle) {
                const int rookPiece = makePiece(side, PT_ROOK);
                const int rookFrom = (side == WHITE) ? (m.flag == CASTLE_K ? 7 : 0) : (m.flag == CASTLE_K ? 63 : 56);
                const int rookTo   = (side == WHITE) ? (m.flag == CASTLE_K ? 5 : 3) : (m.flag == CASTLE_K ? 61 : 59);
                push(psqRow(rookPiece, rookFrom), 0);
                push(psqRow(rookPiece, rookTo), 1);
            }
            if (pawnDirty) {
                s19EmitChangedPairs(posBefore, pawnDirty, p, ksq, false, pushBool);
                s19EmitChangedPairs(posAfter,  pawnDirty, p, ksq, true,  pushBool);
            }
            const int orient = (fileOf(ksq) < 4 ? 7 : 0) ^ (56 * p);
            for (int i = 0; i < addThreatN; ++i) {
                const auto& t = addThreats[i];
                const int index = s19ThreatIndex(p, t.attacker, t.from, t.to, t.attacked, orient);
                if (index < S19_THREATS) push(s19->threatW + (size_t)index * S19_L, 1);
            }
            for (int i = 0; i < remThreatN; ++i) {
                const auto& t = remThreats[i];
                const int index = s19ThreatIndex(p, t.attacker, t.from, t.to, t.attacked, orient);
                if (index < S19_THREATS) push(s19->threatW + (size_t)index * S19_L, 0);
            }
        }
        // Dropping rows would silently corrupt both accumulators, so if the batch ever did not fit,
        // throw it away and rebuild instead of applying a partial update.
        assert(!overfull && "row batch overflow in the incremental SF19 update");
        if (overfull) { s19RefreshSide(b, 0); s19RefreshSide(b, 1); return; }
        // Ply-stack update: copy the untouched parent slot into this ply's slot only for
        // non-refreshed perspectives, after issuing row prefetches so the copy hides behind DRAM
        // latency. Full refreshes already wrote straight into b.nnAcc[p] with zero copy.
        if (prevAcc) {
            for (int p = 0; p < 2; ++p)
                if (!full[p]) memcpy(b.nnAcc[p], prevAcc[p], (size_t)S19_L * sizeof(int16_t));
        }
        // If perspective 1 refreshed after perspective 0's rows were collected, repeat those hints:
        // a refresh can evict them. If perspective 0 refreshed first, the other hints are still fresh.
        const int prefetched = s19PrefetchEarly && !(full[1] && n) ? n : 0;
        s19ApplyRows(accs, rows, add, n, prefetched);
    }

    inline void rRefreshSide(const Board& b, int p) {
        int king = kingSquare(b,p);
        memcpy(b.nnAcc[p], renegade->ftB, sizeof(renegade->ftB));
        for (int sq=0; sq<64; ++sq) if (b.mailbox[sq] != EMPTY)
            rowAdd(b.nnAcc[p], rWeight(b.mailbox[sq],sq,p,king), RH);
    }
    inline void rPiece(Board& b, int pc, int sq, int sign) {
        for (int p=0; p<2; ++p) {
            const int16_t* w = rWeight(pc,sq,p,kingSquare(b,p));
            if (sign > 0) rowAdd(b.nnAcc[p], w, RH);
            else          rowSub(b.nnAcc[p], w, RH);
        }
    }
    inline void rUpdate(const Board& b, int subPc1, int subSq1, int subPc2, int subSq2, int addPc, int addSq) {
        for (int p=0; p<2; ++p) {
            int king = kingSquare(b,p);
            if (subPc1 == makePiece(p,PT_KING) &&
                (rBucket(subSq1,p) != rBucket(addSq,p) || (fileOf(subSq1)<4) != (fileOf(addSq)<4))) {
                rRefreshSide(b,p);
                continue;
            }
            const int16_t* w1 = rWeight(subPc1,subSq1,p,king);
            const int16_t* wa = rWeight(addPc,addSq,p,king);
            if (subPc2 < 0) rowSubAdd(b.nnAcc[p], w1, wa, RH);
            else            rowSub2Add(b.nnAcc[p], w1, rWeight(subPc2,subSq2,p,king), wa, RH);
        }
    }
#ifdef __SSE2__
    // Exact SCReLU dot product for output weights in [-128,128]. Each
    // 32-bit lane is reduced every 64 chunks, before it can overflow.
    inline int64_t rDotSSE2(const int16_t* a, const int16_t* w) {
        const __m128i zero = _mm_setzero_si128(), qa = _mm_set1_epi16(QA);
        __m128i sum = zero;
        int64_t total = 0;
        for (int i=0; i<RH; i+=8) {
            __m128i x = _mm_loadu_si128((const __m128i*)(a+i));
            x = _mm_min_epi16(_mm_max_epi16(x,zero),qa);
            __m128i weight = _mm_loadu_si128((const __m128i*)(w+i));
            sum = _mm_add_epi32(sum, _mm_madd_epi16(x, _mm_mullo_epi16(x,weight)));
            if ((i/8)%64 == 63 || i+8 == RH) {
                int32_t lanes[4]; _mm_storeu_si128((__m128i*)lanes,sum);
                total += (int64_t)lanes[0]+lanes[1]+lanes[2]+lanes[3];
                sum = zero;
            }
        }
        return total;
    }
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // Same integer math as rDotSSE2, twice the lanes. The target attribute keeps this out of the
    // baseline ISA, so the binary still runs on machines without AVX2 (NATIVE=1 is not required).
    __attribute__((target("avx2")))
    static int64_t rDotAVX2(const int16_t* a, const int16_t* w) {
        const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16((short)QA);
        __m256i sum = zero;
        int64_t total = 0;
        for (int i=0; i<RH; i+=16) {
            __m256i x = _mm256_loadu_si256((const __m256i*)(a+i));
            x = _mm256_min_epi16(_mm256_max_epi16(x,zero),qa);
            __m256i weight = _mm256_loadu_si256((const __m256i*)(w+i));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, _mm256_mullo_epi16(x,weight)));
            if ((i/16)%64 == 63 || i+16 == RH) {            // widen to int64 well before int32 can overflow
                int32_t lanes[8]; _mm256_storeu_si256((__m256i*)lanes,sum);
                for (int k=0; k<8; ++k) total += lanes[k];
                sum = zero;
            }
        }
        return total;
    }
    inline bool cpuHasAVX2() {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 5
        return false;
#else
        static const bool ok = __builtin_cpu_supports("avx2");
        return ok;
#endif
    }
#endif
    // Renegade emits internal units roughly 3.7x its reported cp. Use a fixed
    // 370 units/100cp calibration so cached eval is independent of move number.
    // Keep the engine's existing rule-50 scaling, rather than scaling twice.
    template<class T> int rOutput(const Board& b, const T (*a)[NN_H]) {
        // Bucket and phase are pure functions of the piece placement, so read them straight from the
        // bitboards: the old version walked all 64 mailbox squares on every single evaluation.
        const int count = popcount(b.allBB);
        const int phase = (popcount(b.pieceBB[WN]) + popcount(b.pieceBB[BN])
                         + popcount(b.pieceBB[WB]) + popcount(b.pieceBB[BB]))
                        + 2 * (popcount(b.pieceBB[WR]) + popcount(b.pieceBB[BR]))
                        + 4 * (popcount(b.pieceBB[WQ]) + popcount(b.pieceBB[BQ]));
        int bucket = max(0,min(7,(count-2)/4));
        const int16_t* w = renegade->outW + (size_t)bucket*2*RH;
        int64_t sum = 0;
#ifdef __SSE2__
        if constexpr (std::is_same<T,int16_t>::value) {
            if (rSimdSafe) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (cpuHasAVX2()) { sum = rDotAVX2(a[b.side],w) + rDotAVX2(a[1-b.side],w+RH); }
                else
#endif
                { sum = rDotSSE2(a[b.side],w) + rDotSSE2(a[1-b.side],w+RH); }
            } else
#endif
            for (int p=0; p<2; ++p) {
                int side = p==0 ? b.side : 1-b.side;
                for (int i=0; i<RH; ++i) {
                    int c=max(0,min(QA,(int)a[side][i]));
                    sum += (int64_t)c*c*w[p*RH+i];
                }
            }
#ifdef __SSE2__
        } else {
            for (int p=0; p<2; ++p) {
                int side = p==0 ? b.side : 1-b.side;
                for (int i=0; i<RH; ++i) {
                    int c=max(0,min(QA,(int)a[side][i]));
                    sum += (int64_t)c*c*w[p*RH+i];
                }
            }
        }
#endif
        int64_t raw = ((sum / QA + renegade->outB[bucket]) * SCALE) / (QA * 64);
        raw = raw * (52 + min(24,phase)) / 64;
        return (int)(raw * 100 / 370);
    }

    // ------------------------------------------------------------------------
    // Stockfish 19: accumulator -> score
    //
    // SF 19.2 material count -> the divisor Stockfish uses when it prints centipawns. Its own
    // conversion is material dependent (a cubic fit of the WDL model), so a fixed "divide by 300"
    // would make the engine's centipawns disagree with Stockfish's by up to 20% in the endgame.
    // Storing 100/a in 16.16 fixed point keeps the conversion to one multiply.
    // ------------------------------------------------------------------------
    static int32_t s19CpScale[79];
    static void s19BuildCpScale() {
        static bool built = false;
        if (built) return;
        for (int mat = 0; mat < 79; ++mat) {
            const double m = std::min(78, std::max(17, mat)) / 58.0;
            const double a = ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212;
            s19CpScale[mat] = (int32_t)(100.0 * 65536.0 / a + 0.5);
        }
        built = true;
    }
    // Both of the next two are pure functions of the material on the board, and both are called on
    // every evaluation, so they read the bitboards instead of walking the mailbox: four popcounts
    // instead of 64 mailbox tests with unpredictable branches.
    static inline int s19Material(const int* mb, const Bitboard* pbb) {
        int m = 0;
        for (int t = PT_PAWN; t <= PT_QUEEN; ++t) {
            const int count = popcount(pbb[makePiece(WHITE, t)] | pbb[makePiece(BLACK, t)]);
            m += count * (t == PT_KNIGHT || t == PT_BISHOP ? 3 : t == PT_ROOK ? 5 : t == PT_QUEEN ? 9 : 1);
        }
        (void)mb;
        return m;
    }
    // Which of the 192 layer stacks this position uses, before the fallback table resolves it.
    static inline int s19RawStack(const Board& b) {
        const Bitboard pawnsBB = b.pieceBB[WP] | b.pieceBB[BP];
        const int pawns = popcount(pawnsBB);
        const int pieces = popcount(b.allBB);
        const int queensidePawns = popcount(pawnsBB & 0x0F0F0F0F0F0F0F0FULL);
        const Bitboard ow = b.pieceBB[WN] | b.pieceBB[WB] | b.pieceBB[WR] | b.pieceBB[WQ];
        const Bitboard ob = b.pieceBB[BN] | b.pieceBB[BB] | b.pieceBB[BR] | b.pieceBB[BQ];
        const bool qSide = b.pieceBB[b.side == WHITE ? WQ : BQ] != 0;
        const bool qOpp  = b.pieceBB[b.side == WHITE ? BQ : WQ] != 0;
        const int band = (pieces - 1) / 4;
        const int qs = 2 * qSide + qOpp;
        const int layout = pawns == 0 ? 2 : ((queensidePawns && pawns - queensidePawns) ? 0 : 1);
        const int many = ((ow & (ow - 1)) != 0) || ((ob & (ob - 1)) != 0);
        return ((band * 4 + qs) * 3 + layout) * 2 + many;
    }
    // Dense layers: int8 weights times uint8 activations. The activations are at most 127, so
    // signed byte dot products are exact on ARM too; the portable path remains available for
    // non-SIMD builds and NN_NO_NEON. The widest row is 1024, well below int32 overflow.
    static inline int32_t s19DotPortable(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x, int k) {
        int32_t sum = 0;
        for (int j = 0; j < k; ++j) sum += (int32_t)w[j] * (int32_t)x[j];
        return sum;
    }
    static void s19DotAllPortable(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x,
                                  const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out, int n, int k) {
        for (int o = 0; o < n; ++o) out[o] = bias[o] + s19DotPortable(w + (size_t)o * k, x, k);
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    static inline int32_t s19DotNeon(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x, int k) {
        int32x4_t acc = vdupq_n_s32(0);
        int j = 0;
        for (; j + 16 <= k; j += 16) {
            const int8x16_t wv = vld1q_s8(w + j);
            const int8x16_t xv = vreinterpretq_s8_u8(vld1q_u8(x + j));
            const int16x8_t lo = vmull_s8(vget_low_s8(wv), vget_low_s8(xv));
            const int16x8_t hi = vmull_s8(vget_high_s8(wv), vget_high_s8(xv));
            acc = vpadalq_s16(acc, lo);
            acc = vpadalq_s16(acc, hi);
        }
        int32_t sum = vaddvq_s32(acc);
        for (; j < k; ++j) sum += (int32_t)w[j] * (int32_t)x[j];
        return sum;
    }
    static void s19DotAllNeon(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x,
                              const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out, int n, int k) {
        for (int o = 0; o < n; ++o) out[o] = bias[o] + s19DotNeon(w + (size_t)o * k, x, k);
    }
#endif
    // First layer as int8 rows times the uint8 transformed features. The activations are at most
    // 127 and the weights at most 128, so the pairwise sums cannot saturate: the byte multiply and
    // add (VPMADDUBSW / PMADDUBSW) is exact here, and the horizontal reduce happens once per row.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // AVX-512 VNNI does the byte multiply and the pairwise add in one instruction (VPDPBUSD), so
    // the first layer is 16 of them per row instead of 32+32+32 AVX2 ops. This CPU has it; the
    // runtime check keeps the AVX2 path for machines that do not.
    // GCC 12 invents an uninitialised temporary while inlining the AVX-512 shuffles (a known false
    // positive), so the two kernels below are compiled with that one warning off.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
    __attribute__((target("avx512vnni,avx512bw,avx512vl")))
    static void s19Fc0AllVNNI(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x,
                              const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out, int n) {
        for (int o = 0; o < n; ++o) {
            const int8_t* row = w + (size_t)o * S19_L;
            __m512i acc = _mm512_setzero_si512();
            for (int j = 0; j < S19_L; j += 64)
                acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const void*)(x + j)),
                                               _mm512_loadu_si512((const void*)(row + j)));
            out[o] = bias[o] + _mm512_reduce_add_epi32(acc);
        }
    }
    // One input vector (64 bytes) and one weight vector, so a whole row is a single VPDPBUSD.
    __attribute__((target("avx512vnni,avx512bw,avx512vl")))
    static void s19Fc1AllVNNI(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT in,
                              const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out, int n, int k) {
        for (int o = 0; o < n; ++o) {
            const int8_t* row = w + (size_t)o * k;
            __m512i acc = _mm512_setzero_si512();
            for (int j = 0; j < k; j += 64)
                acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const void*)(in + j)),
                                               _mm512_loadu_si512((const void*)(row + j)));
            out[o] = bias[o] + _mm512_reduce_add_epi32(acc);
        }
    }
    // Specialized fixed-shape fc1 (32x64): load the 64-byte input vector once.
    __attribute__((target("avx512vnni,avx512bw,avx512vl")))
    static void s19Fc1FixedVNNI(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT in,
                                const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out) {
        static_assert(S19_L2 == 32 && S19_L3 == 32, "fixed fc1 shape");
        const __m512i xv = _mm512_loadu_si512((const void*)in);
        const __m512i zero = _mm512_setzero_si512();
        for (int o = 0; o < 32; o += 4) {
            const __m512i a0 = _mm512_dpbusd_epi32(zero, xv, _mm512_loadu_si512((const void*)(w + (o + 0) * 64)));
            const __m512i a1 = _mm512_dpbusd_epi32(zero, xv, _mm512_loadu_si512((const void*)(w + (o + 1) * 64)));
            const __m512i a2 = _mm512_dpbusd_epi32(zero, xv, _mm512_loadu_si512((const void*)(w + (o + 2) * 64)));
            const __m512i a3 = _mm512_dpbusd_epi32(zero, xv, _mm512_loadu_si512((const void*)(w + (o + 3) * 64)));
            out[o + 0] = bias[o + 0] + _mm512_reduce_add_epi32(a0);
            out[o + 1] = bias[o + 1] + _mm512_reduce_add_epi32(a1);
            out[o + 2] = bias[o + 2] + _mm512_reduce_add_epi32(a2);
            out[o + 3] = bias[o + 3] + _mm512_reduce_add_epi32(a3);
        }
    }
    // Specialized fixed-shape fc2 (1x128): two VPDPBUSD instructions, no loop or temp bias ptr.
    __attribute__((target("avx512vnni,avx512bw,avx512vl")))
    static int32_t s19Fc2FixedVNNI(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT in, int32_t bias) {
        static_assert(2 * S19_L2 + 2 * S19_L3 == 128, "fixed fc2 shape");
        const __m512i zero = _mm512_setzero_si512();
        const __m512i a0 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512((const void*)in),
                                               _mm512_loadu_si512((const void*)w));
        const __m512i a1 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512((const void*)(in + 64)),
                                               _mm512_loadu_si512((const void*)(w + 64)));
        return bias + _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
    }
#pragma GCC diagnostic pop
    // Vectorized clipped-ReLU + squared-clipped-ReLU for 32 int32 inputs (Shift = 7 or 6).
    // Clamping |v| to (1<<(Shift+7))-1 keeps |v|^2 < 2^28 (exact in int32, including INT32_MIN via
    // unsigned min) and puts (|v|^2) >> (2*Shift+7) strictly inside [0, 127].
    template<int Shift>
    __attribute__((target("avx2")))
    static void s19Activate32AVX2(const int32_t* NN_RESTRICT in, uint8_t* NN_RESTRICT out) {
        static_assert(Shift == 6 || Shift == 7, "supported activation shift");
        constexpr uint32_t limit = (1u << (Shift + 7)) - 1u;
        constexpr int shift2 = 2 * Shift + 7;
        const __m256i vlim = _mm256_set1_epi32((int32_t)limit);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i c127 = _mm256_set1_epi32(127);
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(in + 0));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(in + 8));
        const __m256i v2 = _mm256_loadu_si256((const __m256i*)(in + 16));
        const __m256i v3 = _mm256_loadu_si256((const __m256i*)(in + 24));
        auto sqOf = [&](__m256i v) {
            const __m256i a = _mm256_min_epu32(_mm256_abs_epi32(v), vlim);
            return _mm256_srli_epi32(_mm256_mullo_epi32(a, a), shift2);
        };
        auto clOf = [&](__m256i v) {
            return _mm256_max_epi32(zero, _mm256_min_epi32(c127, _mm256_srai_epi32(v, Shift)));
        };
        const __m256i s01 = _mm256_permute4x64_epi64(_mm256_packus_epi32(sqOf(v0), sqOf(v1)), 0xD8);
        const __m256i s23 = _mm256_permute4x64_epi64(_mm256_packus_epi32(sqOf(v2), sqOf(v3)), 0xD8);
        _mm256_storeu_si256((__m256i*)out, _mm256_permute4x64_epi64(_mm256_packus_epi16(s01, s23), 0xD8));
        const __m256i c01 = _mm256_permute4x64_epi64(_mm256_packus_epi32(clOf(v0), clOf(v1)), 0xD8);
        const __m256i c23 = _mm256_permute4x64_epi64(_mm256_packus_epi32(clOf(v2), clOf(v3)), 0xD8);
        _mm256_storeu_si256((__m256i*)(out + 32), _mm256_permute4x64_epi64(_mm256_packus_epi16(c01, c23), 0xD8));
    }
    __attribute__((target("avx2")))
    static void s19Fc1FixedAVX2(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT in,
                                const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out) {
        static_assert(S19_L2 == 32 && S19_L3 == 32, "fixed fc1 shape");
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i x0 = _mm256_loadu_si256((const __m256i*)in);
        const __m256i x1 = _mm256_loadu_si256((const __m256i*)(in + 32));
        for (int o = 0; o < 32; ++o) {
            const int8_t* row = w + (size_t)o * 64;
            __m256i acc = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256((const __m256i*)row)), ones),
                _mm256_madd_epi16(_mm256_maddubs_epi16(x1, _mm256_loadu_si256((const __m256i*)(row + 32))), ones));
            __m128i r = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
            r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
            out[o] = bias[o] + _mm_cvtsi128_si32(r);
        }
    }
    __attribute__((target("avx2")))
    static int32_t s19Fc2FixedAVX2(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT in, int32_t bias) {
        static_assert(2 * S19_L2 + 2 * S19_L3 == 128, "fixed fc2 shape");
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i*)in), _mm256_loadu_si256((const __m256i*)w)), ones);
        const __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i*)(in + 32)), _mm256_loadu_si256((const __m256i*)(w + 32))), ones);
        const __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i*)(in + 64)), _mm256_loadu_si256((const __m256i*)(w + 64))), ones);
        const __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i*)(in + 96)), _mm256_loadu_si256((const __m256i*)(w + 96))), ones);
        const __m256i acc = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        __m128i r = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
        r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
        return bias + _mm_cvtsi128_si32(r);
    }
    // All 32 rows in one call: the per-row version pays the (target-attributed, so not inlined)
    // call 32 times per evaluation, which is a few hundred cycles of pure overhead.
    __attribute__((target("avx2")))
    static void s19Fc1AllAVX2(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT in,
                              const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out, int n, int k) {
        const __m256i ones = _mm256_set1_epi16(1);
        for (int o = 0; o < n; ++o) {
            const int8_t* row = w + (size_t)o * k;
            __m256i acc = _mm256_setzero_si256();
            int j = 0;
            for (; j + 32 <= k; j += 32) {
                const __m256i wv = _mm256_loadu_si256((const __m256i*)(row + j));
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(in + j));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones));
            }
            __m128i r = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
            r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
            int32_t sum = _mm_cvtsi128_si32(r);
            for (; j < k; ++j) sum += (int32_t)row[j] * (int32_t)in[j];
            out[o] = bias[o] + sum;
        }
    }
    __attribute__((target("avx2")))
    static void s19Fc0AllAVX2(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x,
                              const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out, int n) {
        const __m256i ones = _mm256_set1_epi16(1);
        for (int o = 0; o < n; ++o) {
            const int8_t* row = w + (size_t)o * S19_L;
            __m256i acc = _mm256_setzero_si256();
            for (int j = 0; j < S19_L; j += 32) {
                const __m256i wv = _mm256_loadu_si256((const __m256i*)(row + j));
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(x + j));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones));
            }
            __m128i r = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
            r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
            out[o] = bias[o] + _mm_cvtsi128_si32(r);
        }
    }
    __attribute__((target("ssse3")))
    static int32_t s19Fc0RowSSSE3(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x) {
        __m128i acc = _mm_setzero_si128();
        const __m128i ones = _mm_set1_epi16(1);
        for (int j = 0; j < S19_L; j += 16) {
            const __m128i wv = _mm_loadu_si128((const __m128i*)(w + j));
            const __m128i xv = _mm_loadu_si128((const __m128i*)(x + j));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(xv, wv), ones));
        }
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0x4E));
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0xB1));
        return _mm_cvtsi128_si32(acc);
    }
    inline int s19Fc0Variant() {          // 2 = AVX2, 1 = SSSE3, 0 = portable
        static const int v = __builtin_cpu_supports("avx2") ? 2
                           : (__builtin_cpu_supports("ssse3") ? 1 : 0);
        return v;
    }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    // ------------------------------------------------------------------------
    // ASIMD dot product ("asimddp" in /proc/cpuinfo, HWCAP_ASIMDDP): SDOT multiplies 16 signed
    // bytes pairwise into four int32 lanes. The target attribute keeps a generic ARM64 build safe
    // on CPUs without the extension; the runtime check picks it only when advertised by the OS.
    // Both operands are read as signed, exact because activations are in [0,127].
    // ------------------------------------------------------------------------
    __attribute__((target("+dotprod")))
    static void s19DotAllDotprod(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x,
                                 const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out, int n, int k) {
        int o = 0;
        for (; o + 4 <= n; o += 4) {
            const int8_t* r0 = w + (size_t)(o + 0) * k;
            const int8_t* r1 = w + (size_t)(o + 1) * k;
            const int8_t* r2 = w + (size_t)(o + 2) * k;
            const int8_t* r3 = w + (size_t)(o + 3) * k;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            int j = 0;
            for (; j + 16 <= k; j += 16) {
                const int8x16_t xv = vreinterpretq_s8_u8(vld1q_u8(x + j));
                a0 = vdotq_s32(a0, vld1q_s8(r0 + j), xv);
                a1 = vdotq_s32(a1, vld1q_s8(r1 + j), xv);
                a2 = vdotq_s32(a2, vld1q_s8(r2 + j), xv);
                a3 = vdotq_s32(a3, vld1q_s8(r3 + j), xv);
            }
            const int32x4_t s01 = vpaddq_s32(a0, a1);
            const int32x4_t s23 = vpaddq_s32(a2, a3);
            int32x4_t sum = vaddq_s32(vpaddq_s32(s01, s23), vld1q_s32(bias + o));
            if (j < k) {
                int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                for (; j < k; ++j) {
                    const int32_t xj = (int32_t)x[j];
                    t0 += (int32_t)r0[j] * xj;
                    t1 += (int32_t)r1[j] * xj;
                    t2 += (int32_t)r2[j] * xj;
                    t3 += (int32_t)r3[j] * xj;
                }
                const int32_t tail[4] = {t0, t1, t2, t3};
                sum = vaddq_s32(sum, vld1q_s32(tail));
            }
            vst1q_s32(out + o, sum);
        }
        for (; o < n; ++o) {
            const int8_t* row = w + (size_t)o * k;
            int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
            int j = 0;
            for (; j + 32 <= k; j += 32) {
                acc0 = vdotq_s32(acc0, vld1q_s8(row + j),      vreinterpretq_s8_u8(vld1q_u8(x + j)));
                acc1 = vdotq_s32(acc1, vld1q_s8(row + j + 16), vreinterpretq_s8_u8(vld1q_u8(x + j + 16)));
            }
            if (j + 16 <= k) {
                acc0 = vdotq_s32(acc0, vld1q_s8(row + j), vreinterpretq_s8_u8(vld1q_u8(x + j)));
                j += 16;
            }
            int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
            for (; j < k; ++j) sum += (int32_t)row[j] * (int32_t)x[j];
            out[o] = bias[o] + sum;
        }
    }
    // Specialized fixed-shape fc1 (32x64): load the 64-byte input once into four NEON registers.
    __attribute__((target("+dotprod")))
    static void s19Fc1Dotprod(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x,
                              const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out) {
        static_assert(S19_L2 == 32 && S19_L3 == 32, "fixed fc1 shape");
        const int8x16_t x0 = vreinterpretq_s8_u8(vld1q_u8(x));
        const int8x16_t x1 = vreinterpretq_s8_u8(vld1q_u8(x + 16));
        const int8x16_t x2 = vreinterpretq_s8_u8(vld1q_u8(x + 32));
        const int8x16_t x3 = vreinterpretq_s8_u8(vld1q_u8(x + 48));
        for (int o = 0; o < 32; o += 4) {
            const int8_t* r0 = w + (size_t)(o + 0) * 64;
            const int8_t* r1 = w + (size_t)(o + 1) * 64;
            const int8_t* r2 = w + (size_t)(o + 2) * 64;
            const int8_t* r3 = w + (size_t)(o + 3) * 64;
            int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r0), x0);
            int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r1), x0);
            int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r2), x0);
            int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r3), x0);
            a0 = vdotq_s32(a0, vld1q_s8(r0 + 16), x1); a1 = vdotq_s32(a1, vld1q_s8(r1 + 16), x1);
            a2 = vdotq_s32(a2, vld1q_s8(r2 + 16), x1); a3 = vdotq_s32(a3, vld1q_s8(r3 + 16), x1);
            a0 = vdotq_s32(a0, vld1q_s8(r0 + 32), x2); a1 = vdotq_s32(a1, vld1q_s8(r1 + 32), x2);
            a2 = vdotq_s32(a2, vld1q_s8(r2 + 32), x2); a3 = vdotq_s32(a3, vld1q_s8(r3 + 32), x2);
            a0 = vdotq_s32(a0, vld1q_s8(r0 + 48), x3); a1 = vdotq_s32(a1, vld1q_s8(r1 + 48), x3);
            a2 = vdotq_s32(a2, vld1q_s8(r2 + 48), x3); a3 = vdotq_s32(a3, vld1q_s8(r3 + 48), x3);
            const int32x4_t s01 = vpaddq_s32(a0, a1);
            const int32x4_t s23 = vpaddq_s32(a2, a3);
            vst1q_s32(out + o, vaddq_s32(vpaddq_s32(s01, s23), vld1q_s32(bias + o)));
        }
    }
    // Specialized fixed-shape fc2 (1x128): eight unrolled SDOTs into four accumulators.
    __attribute__((target("+dotprod")))
    static int32_t s19Fc2Dotprod(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x, int32_t bias) {
        static_assert(2 * S19_L2 + 2 * S19_L3 == 128, "fixed fc2 shape");
        int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w),      vreinterpretq_s8_u8(vld1q_u8(x)));
        int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + 16), vreinterpretq_s8_u8(vld1q_u8(x + 16)));
        int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + 32), vreinterpretq_s8_u8(vld1q_u8(x + 32)));
        int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + 48), vreinterpretq_s8_u8(vld1q_u8(x + 48)));
        a0 = vdotq_s32(a0, vld1q_s8(w + 64),  vreinterpretq_s8_u8(vld1q_u8(x + 64)));
        a1 = vdotq_s32(a1, vld1q_s8(w + 80),  vreinterpretq_s8_u8(vld1q_u8(x + 80)));
        a2 = vdotq_s32(a2, vld1q_s8(w + 96),  vreinterpretq_s8_u8(vld1q_u8(x + 96)));
        a3 = vdotq_s32(a3, vld1q_s8(w + 112), vreinterpretq_s8_u8(vld1q_u8(x + 112)));
        return bias + vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    }
    // Vectorized clipped-ReLU + squared-clipped-ReLU for 32 int32 inputs (Shift = 7 or 6).
    template<int Shift>
    static void s19Activate32Neon(const int32_t* NN_RESTRICT in, uint8_t* NN_RESTRICT out) {
        static_assert(Shift == 6 || Shift == 7, "supported activation shift");
        constexpr int32_t limit = (1 << (Shift + 7)) - 1;
        constexpr int shift2 = 2 * Shift + 7;
        const int32x4_t vlim = vdupq_n_s32(limit);
        const int32x4_t zero = vdupq_n_s32(0);
        const int32x4_t c127 = vdupq_n_s32(127);
        for (int i = 0; i < 32; i += 16) {
            const int32x4_t v0 = vld1q_s32(in + i);
            const int32x4_t v1 = vld1q_s32(in + i + 4);
            const int32x4_t v2 = vld1q_s32(in + i + 8);
            const int32x4_t v3 = vld1q_s32(in + i + 12);
            auto sqOf = [&](int32x4_t v) {
                const int32x4_t a = vminq_s32(vqabsq_s32(v), vlim);
                return vshrq_n_s32(vmulq_s32(a, a), shift2);
            };
            auto clOf = [&](int32x4_t v) {
                return vminq_s32(vmaxq_s32(vshrq_n_s32(v, Shift), zero), c127);
            };
            const uint16x8_t sq01 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(sqOf(v0))),
                                                 vmovn_u32(vreinterpretq_u32_s32(sqOf(v1))));
            const uint16x8_t sq23 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(sqOf(v2))),
                                                 vmovn_u32(vreinterpretq_u32_s32(sqOf(v3))));
            vst1q_u8(out + i, vcombine_u8(vmovn_u16(sq01), vmovn_u16(sq23)));
            const uint16x8_t cl01 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(clOf(v0))),
                                                 vmovn_u32(vreinterpretq_u32_s32(clOf(v1))));
            const uint16x8_t cl23 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(clOf(v2))),
                                                 vmovn_u32(vreinterpretq_u32_s32(clOf(v3))));
            vst1q_u8(out + 32 + i, vcombine_u8(vmovn_u16(cl01), vmovn_u16(cl23)));
        }
    }
    // Hardware only: safe to execute the kernel when this is true.
    static bool s19CpuHasDotprod() {
        static const bool ok = [] {
#if defined(NN_S19_HAVE_AUXV)
            return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
            return false;      // no getauxval: stay on plain NEON
#endif
        }();
        return ok;
    }
    // NN_NO_DOTPROD selects plain NEON; NN_NO_NEON also disables DotProd and selects portable.
    static bool s19HasDotprod() {
        static const bool ok = [] {
            if (!s19UseNeon()) return false;
            const char* off = getenv("NN_NO_DOTPROD");
            if (off && *off && *off != '0') return false;
            return s19CpuHasDotprod();
        }();
        return ok;
    }
#endif
    static const uint64_t* s19Fc0GroupLut() {
        static uint64_t lut[256];
        static const bool lutInit = []() {
            for (int m = 0; m < 256; ++m) {
                uint64_t v = 0; int k = 0;
                for (int bit = 0; bit < 8; ++bit)
                    if ((m >> bit) & 1) v |= (uint64_t)bit << (8 * k++);
                lut[m] = v;
            }
            return true;
        }();
        (void)lutInit;
        return lut;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2")))
    static int s19Fc0NonzeroGroupsAVX2(const uint8_t* x, uint8_t* groups) {
        const uint64_t* lut = s19Fc0GroupLut();
        const __m256i zero = _mm256_setzero_si256();
        int n = 0;
        for (int b = 0; b < S19_FC0_GROUPS; b += 8) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(x + b * 4));
            const unsigned m = (unsigned)(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) & 0xFF);
            const uint64_t packed = lut[m] + (uint64_t)b * 0x0101010101010101ULL;
            // Caller provides S19_FC0_GROUPS + 8 bytes (and n <= b <= 248, so [n, n+8) <= 256).
            memcpy(groups + n, &packed, sizeof(packed));
            n += __builtin_popcount(m);
        }
        return n;
    }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    static int s19Fc0NonzeroGroupsNeon(const uint8_t* x, uint8_t* groups) {
        const uint64_t* lut = s19Fc0GroupLut();
        static const uint32_t kBits0[4] = {1u, 2u, 4u, 8u};
        static const uint32_t kBits1[4] = {16u, 32u, 64u, 128u};
        const uint32x4_t bits0 = vld1q_u32(kBits0);
        const uint32x4_t bits1 = vld1q_u32(kBits1);
        int n = 0;
        for (int b = 0; b < S19_FC0_GROUPS; b += 8) {
            const uint32x4_t v0 = vreinterpretq_u32_u8(vld1q_u8(x + b * 4));
            const uint32x4_t v1 = vreinterpretq_u32_u8(vld1q_u8(x + b * 4 + 16));
            const uint32x4_t nz0 = vtstq_u32(v0, v0);
            const uint32x4_t nz1 = vtstq_u32(v1, v1);
            const unsigned m = vaddvq_u32(vorrq_u32(vandq_u32(nz0, bits0), vandq_u32(nz1, bits1)));
            const uint64_t packed = lut[m] + (uint64_t)b * 0x0101010101010101ULL;
            memcpy(groups + n, &packed, sizeof(packed));
            n += __builtin_popcount(m);
        }
        return n;
    }
#endif
    // Scan once, then share the nonzero group list across all 32 outputs. The branchless store
    // keeps the 36.8%-zero search distribution from turning into 256 unpredictable branches.
    static int s19Fc0NonzeroGroups(const uint8_t* x, uint8_t* groups) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasAvx2()) return s19Fc0NonzeroGroupsAVX2(x, groups);
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19UseNeon()) return s19Fc0NonzeroGroupsNeon(x, groups);
#endif
        int n = 0;
        for (int g = 0; g < S19_FC0_GROUPS; ++g) {
            uint32_t v; memcpy(&v, x + g * 4, sizeof(v));
            groups[n] = (uint8_t)g;
            n += v != 0;
        }
        return n;
    }
    static void s19Fc0SparsePortable(const int8_t* packed, const uint8_t* x, const int32_t* bias,
                                      int32_t* out, const uint8_t* groups, int n) {
        for (int o = 0; o < S19_L2; ++o) out[o] = bias[o];
        for (int i = 0; i < n; ++i) {
            const int g = groups[i];
            const int8_t* w = packed + g * S19_FC0_PACKED_GROUP;
            for (int o = 0; o < S19_L2; ++o) for (int k = 0; k < 4; ++k)
                out[o] += (int32_t)w[o * 4 + k] * (int32_t)x[g * 4 + k];
        }
    }
    // Independent row-major sparse reference: it does not use the packed layout or group list.
    static void s19Fc0SparseReference(const int8_t* w, const uint8_t* x, const int32_t* bias, int32_t* out) {
        for (int o = 0; o < S19_L2; ++o) {
            int32_t sum = bias[o];
            for (int g = 0; g < S19_FC0_GROUPS; ++g) {
                const int j = g * 4;
                if (!(x[j] | x[j + 1] | x[j + 2] | x[j + 3])) continue;
                for (int k = 0; k < 4; ++k) sum += (int32_t)w[o * S19_L + j + k] * (int32_t)x[j + k];
            }
            out[o] = sum;
        }
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    static inline int32x4_t s19Fc0SparseNeonBlock(int32x4_t acc, const int8_t* w, int8x16_t x) {
        const int8x16_t weights = vld1q_s8(w);
        const int16x8_t lo = vmull_s8(vget_low_s8(weights), vget_low_s8(x));
        const int16x8_t hi = vmull_high_s8(weights, x);
        const int16x8_t pairs = vpaddq_s16(lo, hi);  // each pair <= 32512, so int16 is safe
        return vaddq_s32(acc, vpaddq_s32(vmovl_s16(vget_low_s16(pairs)), vmovl_s16(vget_high_s16(pairs))));
    }
    static void s19Fc0SparseNeon(const int8_t* packed, const uint8_t* x, const int32_t* bias,
                                 int32_t* out, const uint8_t* groups, int n) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
        for (int i = 0; i < n; ++i) {
            const int g = groups[i]; uint32_t v; memcpy(&v, x + g * 4, sizeof(v));
            const int8x16_t xv = vreinterpretq_s8_u32(vdupq_n_u32(v));
            const int8_t* w = packed + g * S19_FC0_PACKED_GROUP;
            a0 = s19Fc0SparseNeonBlock(a0, w, xv);       a1 = s19Fc0SparseNeonBlock(a1, w + 16, xv);
            a2 = s19Fc0SparseNeonBlock(a2, w + 32, xv);  a3 = s19Fc0SparseNeonBlock(a3, w + 48, xv);
            a4 = s19Fc0SparseNeonBlock(a4, w + 64, xv);  a5 = s19Fc0SparseNeonBlock(a5, w + 80, xv);
            a6 = s19Fc0SparseNeonBlock(a6, w + 96, xv);  a7 = s19Fc0SparseNeonBlock(a7, w + 112, xv);
        }
        vst1q_s32(out,      vaddq_s32(a0, vld1q_s32(bias)));
        vst1q_s32(out + 4,  vaddq_s32(a1, vld1q_s32(bias + 4)));
        vst1q_s32(out + 8,  vaddq_s32(a2, vld1q_s32(bias + 8)));
        vst1q_s32(out + 12, vaddq_s32(a3, vld1q_s32(bias + 12)));
        vst1q_s32(out + 16, vaddq_s32(a4, vld1q_s32(bias + 16)));
        vst1q_s32(out + 20, vaddq_s32(a5, vld1q_s32(bias + 20)));
        vst1q_s32(out + 24, vaddq_s32(a6, vld1q_s32(bias + 24)));
        vst1q_s32(out + 28, vaddq_s32(a7, vld1q_s32(bias + 28)));
    }
    // PfMode: 0=no prefetch, 1=1 line (64B) at +2, 2=2 lines (128B) at +2, 4=2 lines (128B) at +4.
    template<int PfMode>
    __attribute__((target("+dotprod")))
    static void s19Fc0SparseDotprodImpl(const int8_t* packed, const uint8_t* x, const int32_t* bias,
                                        int32_t* out, const uint8_t* groups, int n) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
        int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
        int32x4_t b4 = vdupq_n_s32(0), b5 = vdupq_n_s32(0), b6 = vdupq_n_s32(0), b7 = vdupq_n_s32(0);
        auto pfGroup = [&](int idx) {
            const int8_t* pf = packed + (int)groups[idx] * S19_FC0_PACKED_GROUP;
            __builtin_prefetch(pf, 0, 3);
            if constexpr (PfMode >= 2) __builtin_prefetch(pf + 64, 0, 3);
        };
        if constexpr (PfMode > 0) {
            constexpr int prime = PfMode == 4 ? 4 : 2;
            const int pEnd = n < prime ? n : prime;
            for (int p = 0; p < pEnd; ++p) pfGroup(p);
        }
        int i = 0;
        for (; i + 2 <= n; i += 2) {
            if constexpr (PfMode > 0) {
                constexpr int dist = PfMode == 4 ? 4 : 2;
                if (i + dist + 1 < n) { pfGroup(i + dist); pfGroup(i + dist + 1); }
                else if (i + dist < n) pfGroup(i + dist);
            }
            const int g0 = groups[i], g1 = groups[i + 1];
            uint32_t v0, v1;
            memcpy(&v0, x + g0 * 4, sizeof(v0));
            memcpy(&v1, x + g1 * 4, sizeof(v1));
            const int8x16_t xv0 = vreinterpretq_s8_u32(vdupq_n_u32(v0));
            const int8x16_t xv1 = vreinterpretq_s8_u32(vdupq_n_u32(v1));
            const int8_t* w0 = packed + g0 * S19_FC0_PACKED_GROUP;
            const int8_t* w1 = packed + g1 * S19_FC0_PACKED_GROUP;
            a0 = vdotq_s32(a0, vld1q_s8(w0),       xv0); b0 = vdotq_s32(b0, vld1q_s8(w1),       xv1);
            a1 = vdotq_s32(a1, vld1q_s8(w0 + 16),  xv0); b1 = vdotq_s32(b1, vld1q_s8(w1 + 16),  xv1);
            a2 = vdotq_s32(a2, vld1q_s8(w0 + 32),  xv0); b2 = vdotq_s32(b2, vld1q_s8(w1 + 32),  xv1);
            a3 = vdotq_s32(a3, vld1q_s8(w0 + 48),  xv0); b3 = vdotq_s32(b3, vld1q_s8(w1 + 48),  xv1);
            a4 = vdotq_s32(a4, vld1q_s8(w0 + 64),  xv0); b4 = vdotq_s32(b4, vld1q_s8(w1 + 64),  xv1);
            a5 = vdotq_s32(a5, vld1q_s8(w0 + 80),  xv0); b5 = vdotq_s32(b5, vld1q_s8(w1 + 80),  xv1);
            a6 = vdotq_s32(a6, vld1q_s8(w0 + 96),  xv0); b6 = vdotq_s32(b6, vld1q_s8(w1 + 96),  xv1);
            a7 = vdotq_s32(a7, vld1q_s8(w0 + 112), xv0); b7 = vdotq_s32(b7, vld1q_s8(w1 + 112), xv1);
        }
        if (i < n) {
            const int g = groups[i]; uint32_t v; memcpy(&v, x + g * 4, sizeof(v));
            const int8x16_t xv = vreinterpretq_s8_u32(vdupq_n_u32(v));
            const int8_t* w = packed + g * S19_FC0_PACKED_GROUP;
            a0 = vdotq_s32(a0, vld1q_s8(w),       xv); a1 = vdotq_s32(a1, vld1q_s8(w + 16),  xv);
            a2 = vdotq_s32(a2, vld1q_s8(w + 32),  xv); a3 = vdotq_s32(a3, vld1q_s8(w + 48),  xv);
            a4 = vdotq_s32(a4, vld1q_s8(w + 64),  xv); a5 = vdotq_s32(a5, vld1q_s8(w + 80),  xv);
            a6 = vdotq_s32(a6, vld1q_s8(w + 96),  xv); a7 = vdotq_s32(a7, vld1q_s8(w + 112), xv);
        }
        a0 = vaddq_s32(a0, b0); a1 = vaddq_s32(a1, b1);
        a2 = vaddq_s32(a2, b2); a3 = vaddq_s32(a3, b3);
        a4 = vaddq_s32(a4, b4); a5 = vaddq_s32(a5, b5);
        a6 = vaddq_s32(a6, b6); a7 = vaddq_s32(a7, b7);
        vst1q_s32(out,      vaddq_s32(a0, vld1q_s32(bias)));
        vst1q_s32(out + 4,  vaddq_s32(a1, vld1q_s32(bias + 4)));
        vst1q_s32(out + 8,  vaddq_s32(a2, vld1q_s32(bias + 8)));
        vst1q_s32(out + 12, vaddq_s32(a3, vld1q_s32(bias + 12)));
        vst1q_s32(out + 16, vaddq_s32(a4, vld1q_s32(bias + 16)));
        vst1q_s32(out + 20, vaddq_s32(a5, vld1q_s32(bias + 20)));
        vst1q_s32(out + 24, vaddq_s32(a6, vld1q_s32(bias + 24)));
        vst1q_s32(out + 28, vaddq_s32(a7, vld1q_s32(bias + 28)));
    }
    static void s19Fc0SparseDotprod(const int8_t* packed, const uint8_t* x, const int32_t* bias,
                                    int32_t* out, const uint8_t* groups, int n) {
        if (__builtin_expect(s19Fc0PfMode == 2, 1)) s19Fc0SparseDotprodImpl<2>(packed, x, bias, out, groups, n);
        else if (s19Fc0PfMode == 0) s19Fc0SparseDotprodImpl<0>(packed, x, bias, out, groups, n);
        else if (s19Fc0PfMode == 1) s19Fc0SparseDotprodImpl<1>(packed, x, bias, out, groups, n);
        else s19Fc0SparseDotprodImpl<4>(packed, x, bias, out, groups, n);
    }
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx512vnni,avx512bw,avx512vl")))
    static void s19Fc0SparseVNNI(const int8_t* NN_RESTRICT packed, const uint8_t* NN_RESTRICT x,
                                 const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out,
                                 const uint8_t* NN_RESTRICT groups, int n) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
        __m256i b2 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
        int i = 0;
        for (; i + 2 <= n; i += 2) {
            uint32_t v0, v1;
            memcpy(&v0, x + groups[i] * 4, sizeof(v0));
            memcpy(&v1, x + groups[i + 1] * 4, sizeof(v1));
            const int8_t* w0 = packed + groups[i] * S19_FC0_PACKED_GROUP;
            const int8_t* w1 = packed + groups[i + 1] * S19_FC0_PACKED_GROUP;
            const __m256i x0 = _mm256_set1_epi32((int32_t)v0);
            const __m256i x1 = _mm256_set1_epi32((int32_t)v1);
            a0 = _mm256_dpbusd_epi32(a0, x0, _mm256_loadu_si256((const __m256i*)(w0 + 0)));
            a1 = _mm256_dpbusd_epi32(a1, x0, _mm256_loadu_si256((const __m256i*)(w0 + 32)));
            a2 = _mm256_dpbusd_epi32(a2, x0, _mm256_loadu_si256((const __m256i*)(w0 + 64)));
            a3 = _mm256_dpbusd_epi32(a3, x0, _mm256_loadu_si256((const __m256i*)(w0 + 96)));
            b0 = _mm256_dpbusd_epi32(b0, x1, _mm256_loadu_si256((const __m256i*)(w1 + 0)));
            b1 = _mm256_dpbusd_epi32(b1, x1, _mm256_loadu_si256((const __m256i*)(w1 + 32)));
            b2 = _mm256_dpbusd_epi32(b2, x1, _mm256_loadu_si256((const __m256i*)(w1 + 64)));
            b3 = _mm256_dpbusd_epi32(b3, x1, _mm256_loadu_si256((const __m256i*)(w1 + 96)));
        }
        if (i < n) {
            uint32_t v0; memcpy(&v0, x + groups[i] * 4, sizeof(v0));
            const int8_t* w0 = packed + groups[i] * S19_FC0_PACKED_GROUP;
            const __m256i x0 = _mm256_set1_epi32((int32_t)v0);
            a0 = _mm256_dpbusd_epi32(a0, x0, _mm256_loadu_si256((const __m256i*)(w0 + 0)));
            a1 = _mm256_dpbusd_epi32(a1, x0, _mm256_loadu_si256((const __m256i*)(w0 + 32)));
            a2 = _mm256_dpbusd_epi32(a2, x0, _mm256_loadu_si256((const __m256i*)(w0 + 64)));
            a3 = _mm256_dpbusd_epi32(a3, x0, _mm256_loadu_si256((const __m256i*)(w0 + 96)));
        }
        _mm256_storeu_si256((__m256i*)(out + 0),  _mm256_add_epi32(_mm256_add_epi32(a0, b0), _mm256_loadu_si256((const __m256i*)(bias + 0))));
        _mm256_storeu_si256((__m256i*)(out + 8),  _mm256_add_epi32(_mm256_add_epi32(a1, b1), _mm256_loadu_si256((const __m256i*)(bias + 8))));
        _mm256_storeu_si256((__m256i*)(out + 16), _mm256_add_epi32(_mm256_add_epi32(a2, b2), _mm256_loadu_si256((const __m256i*)(bias + 16))));
        _mm256_storeu_si256((__m256i*)(out + 24), _mm256_add_epi32(_mm256_add_epi32(a3, b3), _mm256_loadu_si256((const __m256i*)(bias + 24))));
    }
    // 256-bit VNNI (AVX-512VL) directly scanning packed weights in sequential order: avoids both
    // the separate group-list scan and 512-bit port/frequency limits, using two independent
    // 4-YMM accumulator chains across 4 groups per loop step.
    __attribute__((target("avx512vnni,avx512bw,avx512vl")))
    static void s19Fc0SparseVNNIDirect(const int8_t* NN_RESTRICT packed, const uint8_t* NN_RESTRICT x,
                                       const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
        __m256i b2 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
        for (int g = 0; g < S19_FC0_GROUPS; g += 4) {
            uint32_t v0, v1, v2, v3;
            memcpy(&v0, x + g * 4 + 0,  sizeof(v0));
            memcpy(&v1, x + g * 4 + 4,  sizeof(v1));
            memcpy(&v2, x + g * 4 + 8,  sizeof(v2));
            memcpy(&v3, x + g * 4 + 12, sizeof(v3));
            const int8_t* w = packed + g * S19_FC0_PACKED_GROUP;
            if (v0) {
                const __m256i xv = _mm256_set1_epi32((int32_t)v0);
                a0 = _mm256_dpbusd_epi32(a0, xv, _mm256_loadu_si256((const __m256i*)(w + 0)));
                a1 = _mm256_dpbusd_epi32(a1, xv, _mm256_loadu_si256((const __m256i*)(w + 32)));
                a2 = _mm256_dpbusd_epi32(a2, xv, _mm256_loadu_si256((const __m256i*)(w + 64)));
                a3 = _mm256_dpbusd_epi32(a3, xv, _mm256_loadu_si256((const __m256i*)(w + 96)));
            }
            if (v1) {
                const __m256i xv = _mm256_set1_epi32((int32_t)v1);
                b0 = _mm256_dpbusd_epi32(b0, xv, _mm256_loadu_si256((const __m256i*)(w + 128)));
                b1 = _mm256_dpbusd_epi32(b1, xv, _mm256_loadu_si256((const __m256i*)(w + 160)));
                b2 = _mm256_dpbusd_epi32(b2, xv, _mm256_loadu_si256((const __m256i*)(w + 192)));
                b3 = _mm256_dpbusd_epi32(b3, xv, _mm256_loadu_si256((const __m256i*)(w + 224)));
            }
            if (v2) {
                const __m256i xv = _mm256_set1_epi32((int32_t)v2);
                a0 = _mm256_dpbusd_epi32(a0, xv, _mm256_loadu_si256((const __m256i*)(w + 256)));
                a1 = _mm256_dpbusd_epi32(a1, xv, _mm256_loadu_si256((const __m256i*)(w + 288)));
                a2 = _mm256_dpbusd_epi32(a2, xv, _mm256_loadu_si256((const __m256i*)(w + 320)));
                a3 = _mm256_dpbusd_epi32(a3, xv, _mm256_loadu_si256((const __m256i*)(w + 352)));
            }
            if (v3) {
                const __m256i xv = _mm256_set1_epi32((int32_t)v3);
                b0 = _mm256_dpbusd_epi32(b0, xv, _mm256_loadu_si256((const __m256i*)(w + 384)));
                b1 = _mm256_dpbusd_epi32(b1, xv, _mm256_loadu_si256((const __m256i*)(w + 416)));
                b2 = _mm256_dpbusd_epi32(b2, xv, _mm256_loadu_si256((const __m256i*)(w + 448)));
                b3 = _mm256_dpbusd_epi32(b3, xv, _mm256_loadu_si256((const __m256i*)(w + 480)));
            }
        }
        _mm256_storeu_si256((__m256i*)(out + 0),  _mm256_add_epi32(_mm256_add_epi32(a0, b0), _mm256_loadu_si256((const __m256i*)(bias + 0))));
        _mm256_storeu_si256((__m256i*)(out + 8),  _mm256_add_epi32(_mm256_add_epi32(a1, b1), _mm256_loadu_si256((const __m256i*)(bias + 8))));
        _mm256_storeu_si256((__m256i*)(out + 16), _mm256_add_epi32(_mm256_add_epi32(a2, b2), _mm256_loadu_si256((const __m256i*)(bias + 16))));
        _mm256_storeu_si256((__m256i*)(out + 24), _mm256_add_epi32(_mm256_add_epi32(a3, b3), _mm256_loadu_si256((const __m256i*)(bias + 24))));
    }
    __attribute__((target("avx2")))
    static void s19Fc0SparseAVX2(const int8_t* NN_RESTRICT packed, const uint8_t* NN_RESTRICT x,
                                 const int32_t* NN_RESTRICT bias, int32_t* NN_RESTRICT out,
                                 const uint8_t* NN_RESTRICT groups, int n) {
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        for (int i = 0; i < n; ++i) {
            const int g = groups[i];
            uint32_t v; memcpy(&v, x + g * 4, sizeof(v));
            const __m256i xv = _mm256_set1_epi32((int32_t)v);
            const int8_t* w = packed + g * S19_FC0_PACKED_GROUP;
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i*)w)), ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i*)(w + 32))), ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i*)(w + 64))), ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i*)(w + 96))), ones));
        }
        _mm256_storeu_si256((__m256i*)out,        _mm256_add_epi32(a0, _mm256_loadu_si256((const __m256i*)bias)));
        _mm256_storeu_si256((__m256i*)(out + 8),  _mm256_add_epi32(a1, _mm256_loadu_si256((const __m256i*)(bias + 8))));
        _mm256_storeu_si256((__m256i*)(out + 16), _mm256_add_epi32(a2, _mm256_loadu_si256((const __m256i*)(bias + 16))));
        _mm256_storeu_si256((__m256i*)(out + 24), _mm256_add_epi32(a3, _mm256_loadu_si256((const __m256i*)(bias + 24))));
    }
#endif
    static void s19Fc0Dense(const int8_t* w, const uint8_t* x, const int32_t* bias, int32_t* out) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const int v = s19Fc0Variant();
        if (s19HasVNNI()) s19Fc0AllVNNI(w, x, bias, out, S19_L2);
        else if (v == 2) s19Fc0AllAVX2(w, x, bias, out, S19_L2);
        else for (int o = 0; o < S19_L2; ++o) {
            const int8_t* row = w + o * S19_L;
            out[o] = bias[o] + (v == 1 ? s19Fc0RowSSSE3(row, x) : s19DotPortable(row, x, S19_L));
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19HasDotprod()) s19DotAllDotprod(w, x, bias, out, S19_L2, S19_L);
        else if (s19UseNeon()) s19DotAllNeon(w, x, bias, out, S19_L2, S19_L);
        else s19DotAllPortable(w, x, bias, out, S19_L2, S19_L);
#else
        s19DotAllPortable(w, x, bias, out, S19_L2, S19_L);
#endif
    }
    static void s19Fc0SparsePacked(const int8_t* packed, const uint8_t* x, const int32_t* bias,
                                    int32_t* out, const uint8_t* groups, int n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasVNNI()) { s19Fc0SparseVNNI(packed, x, bias, out, groups, n); return; }
        if (s19HasAvx2()) { s19Fc0SparseAVX2(packed, x, bias, out, groups, n); return; }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19HasDotprod()) { s19Fc0SparseDotprod(packed, x, bias, out, groups, n); return; }
        if (s19UseNeon()) { s19Fc0SparseNeon(packed, x, bias, out, groups, n); return; }
#endif
        s19Fc0SparsePortable(packed, x, bias, out, groups, n);
    }
    static void s19Fc0All(const int8_t* rowMajor, const int8_t* packed, const uint8_t* x,
                          const int32_t* bias, int32_t* out) {
        bool trySparse = s19Fc0SparseMode == S19Fc0SparseOn;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        // On AVX2 (without VNNI), branchless sparse packing is ~1.85x faster than dense.
        // On AVX-512 VNNI, dense sequential vpdpbusd beats sparse in real search (branchy direct
        // scanning hurts branch prediction across diverse positions; indirect group gathers lose
        // sequential prefetching). NN_FC0_SPARSE=1 still forces branchless sparse VNNI for testing.
        if (s19Fc0SparseMode == S19Fc0SparseAuto && !s19HasVNNI() && s19HasAvx2()) trySparse = true;
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19Fc0SparseMode == S19Fc0SparseAuto && s19UseNeon()) trySparse = true;
#endif
        if (trySparse && packed) {
            uint8_t groups[S19_FC0_GROUPS + 8];
            const int n = s19Fc0NonzeroGroups(x, groups);
            if (s19Fc0SparseMode == S19Fc0SparseOn || S19_FC0_GROUPS - n >= s19Fc0SparseMin) {
                s19Fc0SparsePacked(packed, x, bias, out, groups, n); return;
            }
        }
        s19Fc0Dense(rowMajor, x, bias, out);
    }
    // Name of the kernel the first layer will actually use, for the self-test report.
    static const char* s19Fc0InUse() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasVNNI()) return "vnni";
        const int v = s19Fc0Variant();
        return v == 2 ? "avx2" : (v == 1 ? "ssse3" : "portable");
#elif defined(__aarch64__) && defined(__ARM_NEON)
        return s19HasDotprod() ? "dotprod" : (s19UseNeon() ? "neon" : "portable");
#else
        return "portable";
#endif
    }
    static const char* s19DenseInUse() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        return s19HasVNNI() ? "vnni" : (s19HasAvx2() ? "avx2" : "portable");
#elif defined(__aarch64__) && defined(__ARM_NEON)
        return s19HasDotprod() ? "dotprod" : (s19UseNeon() ? "neon" : "portable");
#else
        return "portable";
#endif
    }
    static const char* s19RowInUse() {
#if defined(__SSE2__)
        return "sse2";
#elif defined(__aarch64__) && defined(__ARM_NEON)
        return s19UseNeon() ? "neon" : "portable";
#else
        return "portable";
#endif
    }
    static const char* s19BatchInUse() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        return s19HasVNNI() ? "vnni" : (s19HasAvx2() ? "avx2" : "sse2");
#elif defined(__aarch64__) && defined(__ARM_NEON)
        return s19UseNeon() ? "neon" : "portable";
#else
        return "portable";
#endif
    }
    static const char* s19TransformInUse() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        return s19HasAvx2() ? "avx2" : "portable";
#elif defined(__aarch64__) && defined(__ARM_NEON)
        return s19UseNeon() ? "neon" : "portable";
#else
        return "portable";
#endif
    }
    static inline int32_t s19Fc0Row(const int8_t* NN_RESTRICT w, const uint8_t* NN_RESTRICT x) {
        return s19DotPortable(w, x, S19_L);
    }

    // Opt-in fc0 input sparsity measurement. The normal path only checks a startup-set boolean;
    // the scan itself is disabled unless sf19fc0stats is requested. It never changes evaluation.
    struct S19Fc0Stats {
        uint64_t evals = 0, groups = 0, zero4 = 0, zero16 = 0, zeroBytes = 0, runs = 0;
        int longest = 0, minimum = S19_L / 4, maximum = 0;
        uint64_t histogram[S19_L / 4 + 1]{};
    };
    static bool s19Fc0StatsEnabled = false;
    static thread_local S19Fc0Stats s19Fc0Stats;
    static void s19Fc0StatsReset() { s19Fc0Stats = S19Fc0Stats{}; }
    static void s19Fc0StatsRecord(const uint8_t* x) {
        ++s19Fc0Stats.evals;
        int zeros = 0, run = 0, in16 = 0;
        for (int j = 0; j < S19_L; j += 4) {
            if ((j & 15) == 0) in16 = 0;
            uint32_t v; memcpy(&v, x + j, sizeof(v));
            ++s19Fc0Stats.groups;
            if (!v) {
                ++zeros; ++run; ++in16;
                if (run == 1) ++s19Fc0Stats.runs;
                s19Fc0Stats.longest = max(s19Fc0Stats.longest, run);
            } else { run = 0; in16 = 0; }
            if ((j & 15) == 12 && in16 == 4) ++s19Fc0Stats.zero16;
            for (int k = 0; k < 4; ++k) if (!x[j + k]) ++s19Fc0Stats.zeroBytes;
        }
        s19Fc0Stats.zero4 += (uint64_t)zeros;
        ++s19Fc0Stats.histogram[zeros];
        s19Fc0Stats.minimum = min(s19Fc0Stats.minimum, zeros);
        s19Fc0Stats.maximum = max(s19Fc0Stats.maximum, zeros);
    }
    static void s19Fc0StatsReport() {
        const auto& s = s19Fc0Stats;
        if (!s.evals) { cout << "SF19 fc0 sparsity: no evaluations\n"; return; }
        auto percentile = [&](int percent) {
            const uint64_t target = (s.evals * percent + 99) / 100;
            uint64_t seen = 0;
            for (int i = 0; i <= S19_L / 4; ++i) { seen += s.histogram[i]; if (seen >= target) return i; }
            return S19_L / 4;
        };
        cout << fixed << setprecision(3);
        cout << "SF19 fc0 sparsity: " << s.evals << " evaluations, " << s.groups << " aligned 4-byte groups\n";
        cout << "  zero 4-byte groups: " << s.zero4 << " / " << s.groups << " ("
             << 100.0 * s.zero4 / s.groups << "%)\n";
        cout << "  zero 16-byte groups: " << s.zero16 << " / " << s.evals * (S19_L / 16) << " ("
             << 100.0 * s.zero16 / (s.evals * (S19_L / 16)) << "%)\n";
        cout << "  zero bytes: " << s.zeroBytes << " / " << s.evals * S19_L << " ("
             << 100.0 * s.zeroBytes / (s.evals * S19_L) << "%)\n";
        cout << "  zero groups/eval: min " << s.minimum << ", p10 " << percentile(10) << ", median " << percentile(50)
             << ", p90 " << percentile(90) << ", max " << s.maximum << "; all-zero evals " << s.histogram[S19_L / 4] << '\n';
        uint64_t eligible = 0; for (int i = 64; i <= S19_L / 4; ++i) eligible += s.histogram[i];
        cout << "  evaluations with >=64 zero groups: " << eligible << " / " << s.evals << " ("
             << 100.0 * eligible / s.evals << "%)\n";
        cout << "  zero runs: " << s.runs << ", average " << (s.runs ? (double)s.zero4 / s.runs : 0.0)
             << " groups, longest " << s.longest << '\n';
    }

    static void s19TransformPortable(const int16_t* NN_RESTRICT acc, uint8_t* NN_RESTRICT out) {
        for (int j = 0; j < S19_HALF; ++j) {
            int lo = acc[j], hi = acc[j + S19_HALF];
            lo = lo < 0 ? 0 : (lo > S19_FT_MAX ? S19_FT_MAX : lo);
            hi = hi < 0 ? 0 : (hi > S19_FT_MAX ? S19_FT_MAX : hi);
            out[j] = (uint8_t)((lo * hi) >> 9);
        }
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    static void s19TransformNeon(const int16_t* NN_RESTRICT acc, uint8_t* NN_RESTRICT out) {
        const int16x8_t zero = vdupq_n_s16(0), vmax = vdupq_n_s16(S19_FT_MAX);
        for (int j = 0; j < S19_HALF; j += 16) {
            const int16x8_t l0 = vminq_s16(vmaxq_s16(vld1q_s16(acc + j), zero), vmax);
            const int16x8_t l1 = vminq_s16(vmaxq_s16(vld1q_s16(acc + j + 8), zero), vmax);
            const int16x8_t h0 = vminq_s16(vmaxq_s16(vld1q_s16(acc + j + S19_HALF), zero), vmax);
            const int16x8_t h1 = vminq_s16(vmaxq_s16(vld1q_s16(acc + j + S19_HALF + 8), zero), vmax);
            const uint16x8_t p0 = vmulq_u16(vreinterpretq_u16_s16(l0), vreinterpretq_u16_s16(h0));
            const uint16x8_t p1 = vmulq_u16(vreinterpretq_u16_s16(l1), vreinterpretq_u16_s16(h1));
            // ARMv8 SHRN immediate range is [1, 8]: extract top byte (>> 8), then >> 1 across 16 lanes.
            vst1q_u8(out + j, vshrq_n_u8(vshrn_high_n_u16(vshrn_n_u16(p0, 8), p1, 8), 1));
        }
    }
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2")))
    static void s19TransformAVX2(const int16_t* NN_RESTRICT acc, uint8_t* NN_RESTRICT out) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vmax = _mm256_set1_epi16(S19_FT_MAX);
        for (int j = 0; j < S19_HALF; j += 32) {
            __m256i l0 = _mm256_loadu_si256((const __m256i*)(acc + j));
            __m256i l1 = _mm256_loadu_si256((const __m256i*)(acc + j + 16));
            __m256i h0 = _mm256_loadu_si256((const __m256i*)(acc + j + S19_HALF));
            __m256i h1 = _mm256_loadu_si256((const __m256i*)(acc + j + S19_HALF + 16));
            l0 = _mm256_min_epi16(_mm256_max_epi16(l0, zero), vmax);
            l1 = _mm256_min_epi16(_mm256_max_epi16(l1, zero), vmax);
            h0 = _mm256_min_epi16(_mm256_max_epi16(h0, zero), vmax);
            h1 = _mm256_min_epi16(_mm256_max_epi16(h1, zero), vmax);
            const __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(l0, h0), 9);
            const __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(l1, h1), 9);
            __m256i packed = _mm256_packus_epi16(p0, p1);
            packed = _mm256_permute4x64_epi64(packed, 0xD8);
            _mm256_storeu_si256((__m256i*)(out + j), packed);
        }
    }
#endif

    // ------------------------------------------------------------------------
    // sf19kernels: every compiled kernel is checked against independent integer references.
    // It needs neither a network nor a position. The ARM paths are tested explicitly even when
    // NN_NO_DOTPROD / NN_NO_NEON select another runtime path; DotProd is only executed if the OS
    // advertises the instruction. Activations are always [0,127], as the transform guarantees.
    // ------------------------------------------------------------------------
    static uint64_t s19TestNext(uint64_t& rng) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
    }
    static int32_t s19DotReference(const int8_t* w, const uint8_t* x, int k) {
        int64_t sum = 0;
        for (int j = 0; j < k; ++j) sum += (int64_t)w[j] * (int64_t)x[j];
        return (int32_t)sum;
    }
    static int16_t s19RowReference(int16_t a, int8_t w, bool add) {
        int v = (int)a + (add ? (int)w : -(int)w);
        if (v > 32767) v -= 65536;
        if (v < -32768) v += 65536;
        return (int16_t)v;
    }
    static uint8_t s19TransformReference(int16_t lo, int16_t hi) {
        int l = lo < 0 ? 0 : (lo > S19_FT_MAX ? S19_FT_MAX : lo);
        int h = hi < 0 ? 0 : (hi > S19_FT_MAX ? S19_FT_MAX : hi);
        return (uint8_t)((l * h) >> 9);
    }
    static int64_t s19TestDelta(int64_t a, int64_t b) { return a > b ? a - b : b - a; }
    static bool s19TestLine(const char* group, const char* name, int64_t cases, int64_t mismatches, int64_t worst) {
        const bool ok = mismatches == 0;
        cout << group << ' ' << name << "  cases " << cases << "  mismatches " << mismatches
             << "  max|delta| " << worst << "  " << (ok ? "MATCH" : "MISMATCH") << '\n';
        return ok;
    }

    struct S19Fc0Test {
        const char* name;
        int32_t (*fn)(const int8_t* w, const uint8_t* x);
    };
#if defined(__aarch64__) && defined(__ARM_NEON)
    static int32_t s19Fc0TestNeon(const int8_t* w, const uint8_t* x) { return s19DotNeon(w, x, S19_L); }
    static int32_t s19Fc0TestDotprod(const int8_t* w, const uint8_t* x) {
        const int32_t bias = 0; int32_t out = 0;
        s19DotAllDotprod(w, x, &bias, &out, 1, S19_L);
        return out;
    }
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static int32_t s19Fc0TestAVX2(const int8_t* w, const uint8_t* x) {
        const int32_t bias = 0; int32_t out = 0;
        s19Fc0AllAVX2(w, x, &bias, &out, 1);
        return out;
    }
    static int32_t s19Fc0TestVNNI(const int8_t* w, const uint8_t* x) {
        const int32_t bias = 0; int32_t out = 0;
        s19Fc0AllVNNI(w, x, &bias, &out, 1);
        return out;
    }
#endif
    static int s19Fc0SelfTest(int iters, int& nt) {
        S19Fc0Test tests[6]; nt = 0;
        tests[nt++] = S19Fc0Test{"portable", &s19Fc0Row};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("ssse3")) tests[nt++] = S19Fc0Test{"ssse3", &s19Fc0RowSSSE3};
        if (s19HasAvx2()) tests[nt++] = S19Fc0Test{"avx2", &s19Fc0TestAVX2};
        if (s19HasVNNI()) tests[nt++] = S19Fc0Test{"vnni", &s19Fc0TestVNNI};
#elif defined(__aarch64__) && defined(__ARM_NEON)
        tests[nt++] = S19Fc0Test{"neon", &s19Fc0TestNeon};
        if (s19CpuHasDotprod()) tests[nt++] = S19Fc0Test{"dotprod", &s19Fc0TestDotprod};
#endif
        int bad = 0;
        for (int t = 0; t < nt; ++t) {
            int64_t mismatches = 0, worst = 0;
            int8_t w[S19_L + 1]; uint8_t x[S19_L + 1];
            uint64_t rng = 0x2545F4914F6CDD1DULL;
            for (int pat = 0; pat < 3 + iters; ++pat) {
                if (pat < 3) {
                    const int8_t wv = pat == 0 ? 127 : -128;
                    const uint8_t xv = pat == 0 ? 0 : 127;
                    for (int j = 0; j < S19_L; ++j) { w[j + 1] = wv; x[j + 1] = xv; }
                } else {
                    for (int j = 0; j < S19_L; ++j) w[j + 1] = (int8_t)(uint8_t)s19TestNext(rng);
                    for (int j = 0; j < S19_L; ++j) x[j + 1] = (uint8_t)(s19TestNext(rng) & 0x7F);
                }
                const int32_t ref = s19DotReference(w + 1, x + 1, S19_L);
                const int32_t got = tests[t].fn(w + 1, x + 1);
                if (got != ref) { ++mismatches; worst = max(worst, s19TestDelta(got, ref)); }
            }
            const bool ok = mismatches == 0;
            if (!ok) ++bad;
            cout << "fc0 " << tests[t].name << "  rows " << iters + 3 << "  mismatches " << mismatches
                 << "  max|delta| " << worst << "  " << (ok ? "MATCH" : "MISMATCH") << '\n';
        }
        return bad;
    }

    struct S19SparseTest { const char* name; void (*fn)(const int8_t*, const uint8_t*, const int32_t*, int32_t*, const uint8_t*, int); };
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static void s19Fc0SparseVNNIDirectTest(const int8_t* packed, const uint8_t* x, const int32_t* bias,
                                           int32_t* out, const uint8_t*, int) {
        s19Fc0SparseVNNIDirect(packed, x, bias, out);
    }
#endif
    static int s19Fc0SparseSelfTest(int iters) {
        S19SparseTest tests[5]; int nt = 0;
        tests[nt++] = {"portable packed", s19Fc0SparsePortable};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasAvx2()) tests[nt++] = {"avx2", s19Fc0SparseAVX2};
        if (s19HasVNNI()) {
            tests[nt++] = {"vnni", s19Fc0SparseVNNI};
            tests[nt++] = {"vnni-direct", s19Fc0SparseVNNIDirectTest};
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        tests[nt++] = {"neon", s19Fc0SparseNeon};
        if (s19CpuHasDotprod()) tests[nt++] = {"dotprod", s19Fc0SparseDotprod};
#endif
        const int cases = min(iters, 32) + 6;
        vector<int8_t> w((size_t)S19_L2 * S19_L + 1), packed((size_t)S19_L2 * S19_L + 1);
        vector<uint8_t> x(S19_L + 1);
        int32_t bias[S19_L2 + 1], ref[S19_L2 + 1], rowRef[S19_L2 + 1], got[S19_L2 + 1];
        uint8_t groups[S19_FC0_GROUPS + 8];
        int64_t mismatch[5]{}, worst[5]{}; int64_t refMismatch = 0, refWorst = 0, groupMismatch = 0;
        uint64_t rng = 0xD1B54A32D192ED03ULL;
        for (int pat = 0; pat < cases; ++pat) {
            for (int j = 0; j < S19_L2 * S19_L; ++j)
                w[j + 1] = pat < 2 ? (j & 1 ? -128 : 127) : (int8_t)(uint8_t)s19TestNext(rng);
            for (int o = 0; o < S19_L2; ++o) bias[o + 1] = (int32_t)(s19TestNext(rng) % 200001) - 100000;
            for (int g = 0; g < S19_FC0_GROUPS; ++g) {
                bool zero = false;
                if (pat == 0) zero = true;
                else if (pat == 2) zero = (g & 1) == 0;
                else if (pat == 3) zero = (g % 16) < 8;
                else if (pat == 4) zero = g != S19_FC0_GROUPS - 1;
                else if (pat == 5) zero = g != 0 && g != S19_FC0_GROUPS - 1;
                else if (pat >= 6) zero = (s19TestNext(rng) % 100) < 37;
                for (int k = 0; k < 4; ++k) {
                    if (zero) x[g * 4 + k + 1] = 0;
                    else if (pat == 1) x[g * 4 + k + 1] = 127;
                    else if (pat == 2) x[g * 4 + k + 1] = k == 0 ? 127 : (k == 2 ? 0 : 1);
                    else x[g * 4 + k + 1] = (uint8_t)(s19TestNext(rng) & 127);
                }
            }
            s19PackFc0(w.data() + 1, packed.data() + 1);
            int expectedN = 0; uint8_t expected[S19_FC0_GROUPS];
            for (int g = 0; g < S19_FC0_GROUPS; ++g) {
                const int j = g * 4 + 1;
                if (x[j] | x[j + 1] | x[j + 2] | x[j + 3]) expected[expectedN++] = (uint8_t)g;
            }
            const int n = s19Fc0NonzeroGroups(x.data() + 1, groups);
            if (n != expectedN || memcmp(groups, expected, (size_t)n)) ++groupMismatch;
            s19DotAllPortable(w.data() + 1, x.data() + 1, bias + 1, ref + 1, S19_L2, S19_L);
            s19Fc0SparseReference(w.data() + 1, x.data() + 1, bias + 1, rowRef + 1);
            for (int o = 0; o < S19_L2; ++o) if (rowRef[o + 1] != ref[o + 1]) {
                ++refMismatch; refWorst = max(refWorst, s19TestDelta(rowRef[o + 1], ref[o + 1]));
            }
            for (int t = 0; t < nt; ++t) {
                tests[t].fn(packed.data() + 1, x.data() + 1, bias + 1, got + 1, groups, n);
                for (int o = 0; o < S19_L2; ++o) if (got[o + 1] != ref[o + 1]) {
                    ++mismatch[t]; worst[t] = max(worst[t], s19TestDelta(got[o + 1], ref[o + 1]));
                }
            }
        }
        int bad = 0;
        if (!s19TestLine("fc0-sparse", "group list", cases, groupMismatch, 0)) ++bad;
        if (!s19TestLine("fc0-sparse", "row-major reference", cases * S19_L2, refMismatch, refWorst)) ++bad;
        for (int t = 0; t < nt; ++t)
            if (!s19TestLine("fc0-sparse", tests[t].name, cases * S19_L2, mismatch[t], worst[t])) ++bad;
        return bad;
    }

    struct S19RowTest { const char* name; void (*fn)(int16_t*, const int8_t*); bool add; };
    static int s19RowSelfTest(int iters) {
        S19RowTest tests[8]; int nt = 0;
        tests[nt++] = {"portable add", s19RowAddPortable, true};
        tests[nt++] = {"portable sub", s19RowSubPortable, false};
#if defined(__SSE2__)
        tests[nt++] = {"sse2 add", s19RowAdd, true};
        tests[nt++] = {"sse2 sub", s19RowSub, false};
#elif defined(__aarch64__) && defined(__ARM_NEON)
        tests[nt++] = {"neon add", s19RowAddNeon, true};
        tests[nt++] = {"neon sub", s19RowSubNeon, false};
#endif
        int bad = 0; const int cases = min(iters, 256) + 3;
        for (int t = 0; t < nt; ++t) {
            int64_t mismatches = 0, worst = 0;
            int16_t a[S19_L + 1], got[S19_L + 1]; int8_t w[S19_L + 1];
            uint64_t rng = 0x6A09E667F3BCC909ULL;
            for (int pat = 0; pat < cases; ++pat) {
                for (int j = 0; j < S19_L; ++j) {
                    if (pat == 0) { a[j + 1] = 32767; w[j + 1] = 127; }
                    else if (pat == 1) { a[j + 1] = -32768; w[j + 1] = -128; }
                    else if (pat == 2) { a[j + 1] = (j & 1) ? -32768 : 32767; w[j + 1] = (j & 1) ? 127 : -128; }
                    else { a[j + 1] = (int16_t)s19TestNext(rng); w[j + 1] = (int8_t)s19TestNext(rng); }
                }
                memcpy(got, a, sizeof(a)); tests[t].fn(got + 1, w + 1);
                for (int j = 0; j < S19_L; ++j) {
                    const int16_t ref = s19RowReference(a[j + 1], w[j + 1], tests[t].add);
                    if (got[j + 1] != ref) { ++mismatches; worst = max(worst, s19TestDelta(got[j + 1], ref)); }
                }
            }
            if (!s19TestLine("row", tests[t].name, cases, mismatches, worst)) ++bad;
        }
        return bad;
    }

    struct S19BatchTest { const char* name; void (*fn)(int16_t**, const int8_t* const*, const uint8_t*, int); };
    static int s19BatchSelfTest(int iters) {
        S19BatchTest tests[6]; int nt = 0;
        tests[nt++] = {"portable", s19ApplyRowsPortable};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasAvx2()) tests[nt++] = {"avx2", s19ApplyRowsAVX2};
        if (s19HasVNNI()) tests[nt++] = {"vnni", s19ApplyRowsAVX512};
#elif defined(__aarch64__) && defined(__ARM_NEON)
        tests[nt++] = {"neon", s19ApplyRowsNeon};
#endif
        tests[nt++] = {"active", s19ApplyRowsActive};
        const int n = 64, cases = min(iters, 32) + 3;
        int bad = 0;
        for (int t = 0; t < nt; ++t) {
            int64_t mismatches = 0, worst = 0;
            int16_t initial[3][S19_L], got[3][S19_L], ref[3][S19_L];
            vector<int8_t> weights((size_t)n * S19_L);
            const int8_t* rows[n]; int16_t* accs[n]; uint8_t add[n]; int which[n];
            uint64_t rng = 0xBB67AE8584CAA73BULL;
            for (int pat = 0; pat < cases; ++pat) {
                for (int p = 0; p < 3; ++p) for (int j = 0; j < S19_L; ++j)
                    initial[p][j] = pat == 0 ? 32767 : (pat == 1 ? -32768 : (int16_t)s19TestNext(rng));
                for (int i = 0; i < n; ++i) {
                    which[i] = i < 12 ? 0 : (i < 13 ? 1 : (i < 28 ? 0 : (i < 29 ? 2 : (i < 45 ? 2 : 1))));
                    rows[i] = weights.data() + (size_t)i * S19_L; add[i] = (i % 3) != 1;
                    for (int j = 0; j < S19_L; ++j) weights[(size_t)i * S19_L + j] =
                        pat == 0 ? 127 : (pat == 1 ? -128 : (int8_t)s19TestNext(rng));
                }
                memcpy(got, initial, sizeof(got)); memcpy(ref, initial, sizeof(ref));
                for (int i = 0; i < n; ++i) accs[i] = got[which[i]];
                tests[t].fn(accs, rows, add, n);
                for (int i = 0; i < n; ++i) for (int j = 0; j < S19_L; ++j)
                    ref[which[i]][j] = s19RowReference(ref[which[i]][j], rows[i][j], add[i]);
                for (int p = 0; p < 3; ++p) for (int j = 0; j < S19_L; ++j)
                    if (got[p][j] != ref[p][j]) { ++mismatches; worst = max(worst, s19TestDelta(got[p][j], ref[p][j])); }
            }
            if (!s19TestLine("batch", tests[t].name, cases, mismatches, worst)) ++bad;
        }
        return bad;
    }

    struct S19TransformTest { const char* name; void (*fn)(const int16_t*, uint8_t*); };
    static int s19TransformSelfTest(int iters) {
        S19TransformTest tests[4]; int nt = 0;
        tests[nt++] = {"portable", s19TransformPortable};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasAvx2()) tests[nt++] = {"avx2", s19TransformAVX2};
#elif defined(__aarch64__) && defined(__ARM_NEON)
        tests[nt++] = {"neon", s19TransformNeon};
#endif
        const int cases = min(iters, 256) + 3; int bad = 0;
        for (int t = 0; t < nt; ++t) {
            int64_t mismatches = 0, worst = 0;
            int16_t acc[S19_L + 1]; uint8_t got[S19_HALF + 1];
            uint64_t rng = 0x3C6EF372FE94F82BULL;
            for (int pat = 0; pat < cases; ++pat) {
                for (int j = 0; j < S19_L; ++j) {
                    if (pat == 0) acc[j + 1] = -32768;
                    else if (pat == 1) acc[j + 1] = 32767;
                    else if (pat == 2) { static const int16_t edges[] = {-1, 0, 1, 254, 255, 256, 32767}; acc[j + 1] = edges[j % 7]; }
                    else acc[j + 1] = (int16_t)s19TestNext(rng);
                }
                tests[t].fn(acc + 1, got + 1);
                for (int j = 0; j < S19_HALF; ++j) {
                    const uint8_t ref = s19TransformReference(acc[j + 1], acc[j + 1 + S19_HALF]);
                    if (got[j + 1] != ref) { ++mismatches; worst = max(worst, s19TestDelta(got[j + 1], ref)); }
                }
            }
            if (!s19TestLine("transform", tests[t].name, cases, mismatches, worst)) ++bad;
        }
        int worst = 0;
        for (int a = 0; a <= 255; a += 5) for (int b = 0; b <= 255; b += 5)
            worst = max(worst, (a * b) >> 9);
        worst = max(worst, (255 * 255) >> 9);
        const bool rangeOk = worst <= 127;
        cout << "transform max activation " << worst << " (must be <= 127) " << (rangeOk ? "OK" : "TOO LARGE") << '\n';
        if (!rangeOk) ++bad;
        return bad;
    }

    struct S19DenseTest { const char* name; void (*fn)(const int8_t*, const uint8_t*, const int32_t*, int32_t*, int, int); };
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static void s19Fc0AllAVX2Test(const int8_t* w, const uint8_t* x, const int32_t* bias, int32_t* out, int n, int k) {
        if (k == S19_L) s19Fc0AllAVX2(w, x, bias, out, n);
    }
    static void s19Fc0AllVNNITest(const int8_t* w, const uint8_t* x, const int32_t* bias, int32_t* out, int n, int k) {
        if (k == S19_L) s19Fc0AllVNNI(w, x, bias, out, n);
    }
#endif
    static int s19DenseSelfTest(int iters) {
        const int ks[] = {S19_L, 2 * S19_L2, 2 * S19_L2 + 2 * S19_L3};
        const int ns[] = {3, S19_L3, 1};
        const char* names[] = {"fc0-all", "fc1", "fc2"};
        int bad = 0;
        for (int layer = 0; layer < 3; ++layer) {
            const int k = ks[layer], n = ns[layer], cases = min(iters, layer == 0 ? 16 : 64) + 3;
            S19DenseTest tests[6]; int nt = 0;
            tests[nt++] = {"portable", s19DotAllPortable};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (layer == 0) {
                if (s19HasAvx2()) tests[nt++] = {"avx2", s19Fc0AllAVX2Test};
                if (s19HasVNNI()) tests[nt++] = {"vnni", s19Fc0AllVNNITest};
            } else {
                if (s19HasAvx2()) tests[nt++] = {"avx2", s19Fc1AllAVX2};
                if (s19HasVNNI()) tests[nt++] = {"vnni", s19Fc1AllVNNI};
            }
#elif defined(__aarch64__) && defined(__ARM_NEON)
            tests[nt++] = {"neon", s19DotAllNeon};
            if (s19CpuHasDotprod()) tests[nt++] = {"dotprod", s19DotAllDotprod};
#endif
            for (int t = 0; t < nt; ++t) {
                int64_t mismatches = 0, worst = 0;
                vector<int8_t> w((size_t)n * k + 1); vector<uint8_t> x(k + 1);
                vector<int32_t> bias(n), got(n);
                uint64_t rng = 0xA0761D6478BD642FULL + layer * 97 + t;
                for (int pat = 0; pat < cases; ++pat) {
                    for (int j = 0; j < n * k; ++j) w[j + 1] = pat == 0 ? 127 : (pat == 1 ? -128 : (int8_t)s19TestNext(rng));
                    for (int j = 0; j < k; ++j) x[j + 1] = pat == 0 ? 0 : (pat == 1 ? 127 : (uint8_t)(s19TestNext(rng) & 0x7F));
                    for (int o = 0; o < n; ++o) bias[o] = (int32_t)(s19TestNext(rng) % 200001) - 100000;
                    tests[t].fn(w.data() + 1, x.data() + 1, bias.data(), got.data(), n, k);
                    for (int o = 0; o < n; ++o) {
                        const int32_t ref = bias[o] + s19DotReference(w.data() + 1 + (size_t)o * k, x.data() + 1, k);
                        if (got[o] != ref) { ++mismatches; worst = max(worst, s19TestDelta(got[o], ref)); }
                    }
                }
                if (!s19TestLine(names[layer], tests[t].name, cases, mismatches, worst)) ++bad;
            }
        }
        return bad;
    }

    static int s19KernelsSelfTest(int iters) {
        int nt = 0, bad = 0;
        bad += s19Fc0SelfTest(iters, nt);
        bad += s19Fc0SparseSelfTest(iters);
        bad += s19RowSelfTest(iters);
        bad += s19BatchSelfTest(iters);
        bad += s19TransformSelfTest(iters);
        bad += s19DenseSelfTest(iters);
        cout << "row kernel in use: " << s19RowInUse() << '\n';
        cout << "row batch in use: " << s19BatchInUse() << '\n';
        cout << "transform in use: " << s19TransformInUse() << '\n';
        cout << "first layer in use: " << s19Fc0InUse() << '\n';
        cout << "dense layers in use: " << s19DenseInUse() << '\n';
#if defined(__aarch64__) && defined(__ARM_NEON)
        cout << "dotprod hardware: " << (s19CpuHasDotprod() ? "yes" : "no (kernel skipped)") << '\n';
#endif
        cout << "RESULT: " << (bad ? "MISMATCH" : "MATCH") << " (" << nt << " fc0 kernel(s), "
             << iters + 3 << " rows each; sparse fc0, row, batch, transform, fc1 and fc2 tested)" << endl;
        return bad;
    }

    // The two perspectives' accumulators -> Stockfish's internal units.
    static int s19RawOutput(const Board& b, const int16_t* acc0, const int16_t* acc1) {
        // The transformed feature vector is ordered side-to-move first, so the two halves of the
        // accumulator have to follow the side to move, not the colour indexing used for features.
        const int16_t* accs[2] = {b.side == WHITE ? acc0 : acc1, b.side == WHITE ? acc1 : acc0};
        uint8_t x[S19_L];
        {
            Sf19Profile::Scope<Sf19Profile::Transform> profile;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (s19HasAvx2()) { s19TransformAVX2(accs[0], x); s19TransformAVX2(accs[1], x + S19_HALF); }
            else
#elif defined(__aarch64__) && defined(__ARM_NEON)
            if (s19UseNeon()) { s19TransformNeon(accs[0], x); s19TransformNeon(accs[1], x + S19_HALF); }
            else
#endif
            { s19TransformPortable(accs[0], x); s19TransformPortable(accs[1], x + S19_HALF); }
        }
        const int stack = s19->layerStack[s19RawStack(b)];
        const S19Stack* st = &s19->stacks[stack];
        const S19HotStack* hst = &s19->hotStacks[stack];
        const int8_t* packed = s19->fc0SparseW ? s19->fc0SparseW + (size_t)stack * S19_L2 * S19_L : nullptr;
        if (s19Fc0StatsEnabled) s19Fc0StatsRecord(x);

        int32_t l0[S19_L2];
        {
            Sf19Profile::Scope<Sf19Profile::Fc0> profile;
            s19Fc0All(st->fc0w, packed, x, hst->fc0b, l0);
        }
        alignas(64) uint8_t in2[2 * S19_L2 + 2 * S19_L3];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasAvx2()) {
            s19Activate32AVX2<7>(l0, in2);
        } else
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19UseNeon()) {
            s19Activate32Neon<7>(l0, in2);
        } else
#endif
        for (int i = 0; i < S19_L2; ++i) {
            const int64_t s = ((int64_t)l0[i] * l0[i]) >> (2 * 7 + 7);    // squared clipped ReLU
            in2[i] = (uint8_t)(s > 127 ? 127 : s < 0 ? 0 : s);
            const int c = l0[i] >> 7;
            in2[S19_L2 + i] = (uint8_t)(c < 0 ? 0 : (c > 127 ? 127 : c)); // clipped ReLU
        }

        int32_t l1[S19_L3];
        {
            Sf19Profile::Scope<Sf19Profile::Fc1> profile;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (s19HasVNNI())
                s19Fc1FixedVNNI(hst->fc1w, in2, hst->fc1b, l1);
            else if (s19HasAvx2())
                s19Fc1FixedAVX2(hst->fc1w, in2, hst->fc1b, l1);
            else
#elif defined(__aarch64__) && defined(__ARM_NEON)
            if (s19HasDotprod()) s19Fc1Dotprod(hst->fc1w, in2, hst->fc1b, l1);
            else if (s19UseNeon()) s19DotAllNeon(hst->fc1w, in2, hst->fc1b, l1, S19_L3, 2 * S19_L2);
            else
#endif
            s19DotAllPortable(hst->fc1w, in2, hst->fc1b, l1, S19_L3, 2 * S19_L2);
        }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (s19HasAvx2()) {
            s19Activate32AVX2<6>(l1, in2 + 2 * S19_L2);
        } else
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (s19UseNeon()) {
            s19Activate32Neon<6>(l1, in2 + 2 * S19_L2);
        } else
#endif
        for (int i = 0; i < S19_L3; ++i) {
            const int64_t s = ((int64_t)l1[i] * l1[i]) >> (2 * 6 + 7);
            in2[2 * S19_L2 + i] = (uint8_t)(s > 127 ? 127 : s < 0 ? 0 : s);
            const int c = l1[i] >> 6;
            in2[2 * S19_L2 + S19_L3 + i] = (uint8_t)(c < 0 ? 0 : (c > 127 ? 127 : c));
        }

        int32_t fc2 = hst->fc2b;
        {
            Sf19Profile::Scope<Sf19Profile::Fc2> profile;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (s19HasVNNI())
                fc2 = s19Fc2FixedVNNI(hst->fc2w, in2, hst->fc2b);
            else if (s19HasAvx2())
                fc2 = s19Fc2FixedAVX2(hst->fc2w, in2, hst->fc2b);
            else
#elif defined(__aarch64__) && defined(__ARM_NEON)
            if (s19HasDotprod()) fc2 = s19Fc2Dotprod(hst->fc2w, in2, hst->fc2b);
            else if (s19UseNeon()) s19DotAllNeon(hst->fc2w, in2, &hst->fc2b, &fc2, 1, 2 * S19_L2 + 2 * S19_L3);
            else
#endif
            fc2 += s19DotPortable(hst->fc2w, in2, 2 * S19_L2 + 2 * S19_L3);
        }
        const int32_t fwdOut = fc2 + (l0[S19_L2 - 2] - l0[S19_L2 - 1]);   // skip term
        constexpr int64_t multiplier = 600;
        constexpr int64_t denominator = (int64_t)S19_HIDDEN_ONE * (1 << 6) * 2;
        return (int)(((int64_t)fwdOut * multiplier) / denominator);
    }
    // Internal units -> the engine's centipawns.
    static inline int s19ToCp(int value, const int* mb, const Bitboard* pbb) {
        // The weights below add up to at most 78 for the starting material, but a promotion adds a
        // piece without removing a pawn's worth of weight (a third queen is +9), which would index
        // past the table. Stockfish clamps the material count to 78 before this fit, so clamp too.
        const int matIdx = s19Material(mb, pbb);
        const int32_t scale = s19CpScale[matIdx < 17 ? 17 : (matIdx > 78 ? 78 : matIdx)];
        const int64_t v = (int64_t)value * scale;
        // Division truncates toward zero, unlike a signed right shift.
        return (int)((v + (v >= 0 ? 32768 : -32768)) / 65536);
    }
    static int s19EvaluateInternal(const Board& b) {  // from scratch, in Stockfish's internal units
        int16_t a0[S19_L], a1[S19_L];
        s19RefreshFullInto(b, WHITE, a0);
        s19RefreshFullInto(b, BLACK, a1);
        return s19RawOutput(b, a0, a1);
    }
    static int s19Evaluate(const Board& b) {          // from scratch, in the engine's centipawns
        ++s19StatEvalFull;
        return s19ToCp(s19EvaluateInternal(b), b.mailbox, b.pieceBB);
    }
    static inline int s19EvaluateIncremental(const Board& b) {
        ++s19StatEval;
        return s19ToCp(s19RawOutput(b, b.nnAcc[0], b.nnAcc[1]), b.mailbox, b.pieceBB);
    }

    // Add / remove one piece in both accumulators (int16 is safe: |value| <= 32*255+bias << 32767).
    inline void addPiece(Board& b, int pc, int sq) {
        if (isSf19) return;             // the Stockfish path is driven by the whole move, in makeMove
        if (isRenegade) { rPiece(b,pc,sq,1); return; }
        for (int p = 0; p < 2; p++) {
            int idx = featureIndex(pc, sq, p);
            b.nnPsqt[p] += psqtW[idx];
            rowAdd(b.nnAcc[p], &net->ftW[idx * HIDDEN], HIDDEN);
        }
    }
    inline void subPiece(Board& b, int pc, int sq) {
        if (isSf19) return;             // see addPiece
        if (isRenegade) { rPiece(b,pc,sq,-1); return; }
        for (int p = 0; p < 2; p++) {
            int idx = featureIndex(pc, sq, p);
            b.nnPsqt[p] -= psqtW[idx];
            rowSub(b.nnAcc[p], &net->ftW[idx * HIDDEN], HIDDEN);
        }
    }

    // One pass per perspective: acc = acc - w(sub1) [- w(sub2)] + w(add).   (subPc2 < 0 means "no second removal")
    // int16 wrap-around arithmetic gives exactly the same result as doing the steps one after another.
    inline void applyUpdate(const Board& b, int subPc1, int subSq1, int subPc2, int subSq2, int addPc, int addSq) {
        if (isSf19) return;             // s19ApplyMove already applied the move
        if (isRenegade) { rUpdate(b,subPc1,subSq1,subPc2,subSq2,addPc,addSq); return; }
        for (int p = 0; p < 2; p++) {
            b.nnPsqt[p] -= psqtW[featureIndex(subPc1, subSq1, p)];
            if (subPc2 >= 0) b.nnPsqt[p] -= psqtW[featureIndex(subPc2, subSq2, p)];
            b.nnPsqt[p] += psqtW[featureIndex(addPc, addSq, p)];
            const int16_t* w1 = &net->ftW[featureIndex(subPc1, subSq1, p) * HIDDEN];
            const int16_t* wa = &net->ftW[featureIndex(addPc, addSq, p) * HIDDEN];
            if (subPc2 >= 0)
                rowSub2Add(b.nnAcc[p], w1, &net->ftW[featureIndex(subPc2, subSq2, p) * HIDDEN], wa, HIDDEN);
            else
                rowSubAdd(b.nnAcc[p], w1, wa, HIDDEN);
        }
    }

    // Apply the recorded-but-not-yet-applied move directly into this ply's Undo accumulator slot
    // (q.save), leaving the parent slot untouched so unmakeMove restores it with a pointer store.
    inline void flush(const Board& b) {
        Board::NNPend& q = b.nnPend;
        if (!q.valid) return;
        const int16_t (*prev)[NN_H] = b.nnAcc;
        memcpy(q.savePsqt, b.nnPsqt, sizeof(b.nnPsqt));
        b.nnAcc = q.save;
        q.valid = false;
        if (isSf19) {
            s19ApplyMove(b, b.nnS19Move, prev);
        } else {
            for (int p = 0; p < 2; ++p) memcpy(b.nnAcc[p], prev[p], nnAccBytes());
            applyUpdate(b, q.sub1Pc, q.sub1Sq, q.sub2Pc, q.sub2Sq, q.addPc, q.addSq);
        }
    }

    // Rebuild the accumulators of a board from scratch (after setting up a position, or after enabling NNUE).
    void refresh(Board& b) {
        b.nnPend.valid = false;
        if (!enabled) return;
        b.nnPsqt[0] = b.nnPsqt[1] = 0;
        if (isSf19) { s19RefreshSide(b,WHITE); s19RefreshSide(b,BLACK); return; }
        if (isRenegade) { rRefreshSide(b,WHITE); rRefreshSide(b,BLACK); return; }
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < HIDDEN; i++) b.nnAcc[p][i] = net->ftB[i];
        for (int sq = 0; sq < 64; sq++)
            if (b.mailbox[sq] != EMPTY) addPiece(b, b.mailbox[sq], sq);
    }

    // NEON helper: sum over i of clamp(acc[i],0,QA)^2 * w[i], exactly the same integer result as the plain loop.
#ifdef __ARM_NEON
    inline int64_t dotSCReLU(const int16_t* acc, const int16_t* w) {
        int64x2_t sum = vdupq_n_s64(0);
        const int16x8_t zero = vdupq_n_s16(0), qa = vdupq_n_s16((int16_t)QA);
        for (int i = 0; i < HIDDEN; i += 8) {
            int16x8_t c  = vminq_s16(vmaxq_s16(vld1q_s16(acc + i), zero), qa);
            int16x8_t wv = vld1q_s16(w + i);
            int32x4_t lo = vmull_s16(vget_low_s16(c), vget_low_s16(wv));
            int32x4_t hi = vmull_high_s16(c, wv);
            lo = vmulq_s32(lo, vmovl_s16(vget_low_s16(c)));
            hi = vmulq_s32(hi, vmovl_high_s16(c));
            sum = vpadalq_s32(sum, lo);
            sum = vpadalq_s32(sum, hi);
        }
        return vaddvq_s64(sum);
    }
#endif

    // output bucket from the number of pieces on the board (same rule as the trainer); 0 when the net has 1 bucket
    inline int bucketOf(const Board& b) {
        if (buckets == 1) return 0;
        int k = (popcount(b.allBB) - 2) / 4;
        return k < 0 ? 0 : (k > MAX_BUCKETS - 1 ? MAX_BUCKETS - 1 : k);
    }

    // accumulators -> centipawns (side to move first, SCReLU, integer math identical to the trainer)
    template <typename T>
    inline int output(const T (*acc)[NN_H], int us, int bucket) {
        const int them = 1 - us;
        const int16_t* ow = net->outW + (size_t)bucket * 2 * HIDDEN;
        int64_t sum = 0;
#ifdef __ARM_NEON
        if constexpr (std::is_same<T, int16_t>::value) {
            sum = dotSCReLU((const int16_t*)acc[us], ow) + dotSCReLU((const int16_t*)acc[them], ow + HIDDEN);
        } else
#endif
        {
            for (int i = 0; i < HIDDEN; i++) {
                int64_t c = std::min(std::max((int)acc[us][i], 0), QA);
                sum += c * c * ow[i];
            }
            for (int i = 0; i < HIDDEN; i++) {
                int64_t c = std::min(std::max((int)acc[them][i], 0), QA);
                sum += c * c * ow[HIDDEN + i];
            }
        }
        return (int)(((sum + net->outB[bucket]) * SCALE) / ((int64_t)QA * QA * QB));  // truncates toward zero
    }

    // Reference version: rebuild everything from the mailbox (slow). Used by the tests.
    static void fullAccumulators(const Board& b, int32_t acc[2][NN_H]) {
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < HIDDEN; i++) acc[p][i] = net->ftB[i];
        for (int sq = 0; sq < 64; sq++) {
            int pc = b.mailbox[sq];
            if (pc == EMPTY) continue;
            for (int p = 0; p < 2; p++) {
                const int16_t* w = &net->ftW[featureIndex(pc, sq, p) * HIDDEN];
                for (int i = 0; i < HIDDEN; i++) acc[p][i] += w[i];
            }
        }
    }
    int evaluate(const Board& b) {
        if (isSf19) return s19Evaluate(b);
        if (isRenegade) {
            int32_t acc[2][NN_H];
            for (int p=0; p<2; ++p) {
                int king=kingSquare(b,p);
                for (int i=0; i<RH; ++i) acc[p][i]=renegade->ftB[i];
                for (int sq=0; sq<64; ++sq) if (b.mailbox[sq]!=EMPTY) {
                    const int16_t* w=rWeight(b.mailbox[sq],sq,p,king);
                    for (int i=0; i<RH; ++i) acc[p][i]+=w[i];
                }
                // The original evaluator stores its accumulator in int16 lanes.
                for (int i=0; i<RH; ++i) acc[p][i]=(int16_t)acc[p][i];
            }
            return rOutput(b,acc);
        }
        int32_t acc[2][NN_H];
        fullAccumulators(b, acc);
        int64_t psqt[2]{};
        for (int sq = 0; sq < 64; ++sq) if (b.mailbox[sq] != EMPTY)
            for (int p = 0; p < 2; ++p) psqt[p] += psqtW[featureIndex(b.mailbox[sq], sq, p)];
        return output<int32_t>(acc, b.side, bucketOf(b)) + (int)((psqt[b.side] - psqt[1-b.side]) / 512);
    }

    // Fast version: uses the incrementally maintained accumulators stored in the board.
    inline int evaluateIncremental(const Board& b) {
        flush(b);
        if (isSf19) return s19EvaluateIncremental(b);
        if (isRenegade) return rOutput(b,b.nnAcc);
        return output<int16_t>(b.nnAcc, b.side, bucketOf(b)) + (int)((b.nnPsqt[b.side] - b.nnPsqt[1-b.side]) / 512);
    }

    // Test helper: do the stored accumulators equal a full recompute?
    bool accumulatorsMatch(const Board& b) {
        flush(b);
        if (isSf19) {
            int16_t tmp[S19_L];
            for (int p = 0; p < 2; ++p) {
                s19RefreshFullInto(b, p, tmp);
                for (int i = 0; i < S19_L; ++i)
                    if (tmp[i] != b.nnAcc[p][i]) return false;
            }
            return true;
        }
        if (isRenegade) {
            for (int p=0; p<2; ++p) {
                int32_t tmp[RH];
                int king=kingSquare(b,p);
                for (int i=0; i<RH; ++i) tmp[i]=renegade->ftB[i];
                for (int sq=0; sq<64; ++sq) if (b.mailbox[sq]!=EMPTY) {
                    const int16_t* w=rWeight(b.mailbox[sq],sq,p,king);
                    for (int i=0; i<RH; ++i) tmp[i]+=w[i];
                }
                for (int i=0; i<RH; ++i) if ((int16_t)tmp[i]!=b.nnAcc[p][i]) return false;
            }
            return true;
        }
        int32_t acc[2][NN_H];
        fullAccumulators(b, acc);
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < HIDDEN; i++)
                if (acc[p][i] != b.nnAcc[p][i]) return false;
        int64_t psqt[2]{};
        for (int sq = 0; sq < 64; ++sq) if (b.mailbox[sq] != EMPTY)
            for (int p = 0; p < 2; ++p) psqt[p] += psqtW[featureIndex(b.mailbox[sq], sq, p)];
        return psqt[0] == b.nnPsqt[0] && psqt[1] == b.nnPsqt[1];
    }

    // Prefer a network shipped next to the executable. This prevents a GUI or
    // replay script's working directory from silently selecting classical eval.
    bool tryLoadDefault(string& msg, const string& argv0 = "") {
        string executable = argv0;
#if defined(__linux__)
        char path[4096];
        ssize_t n = readlink("/proc/self/exe", path, sizeof(path)-1);
        if (n > 0) { path[n] = 0; executable = path; }
#endif
        size_t slash = executable.find_last_of("/\\");
        string err;
        string dir = slash == string::npos ? "" : executable.substr(0, slash+1);
        // Prefer the default network, joined or split, then legacy formats.
        for (const string& candidate : {dir + "nn-6abd563d6cfa.nnue", string("nn-6abd563d6cfa.nnue"),
                                        dir + "renegade-net-36.bin", dir + "nnue_512.bin",
                                        string("renegade-net-36.bin"), string("nnue_512.bin")})
            if (load(candidate, err)) { msg = "NNUE loaded from " + loadedPath; return true; }
        msg = "NNUE not loaded (" + err + "); using classical evaluation";
        return false;
    }
}

// ============================================================================
// Make / Unmake move
// ============================================================================
// An accumulator is [perspective][lanes] with NN_H lanes reserved for the widest network, so a copy
// goes per perspective and only as wide as the loaded network uses.
inline size_t nnAccBytes() { return (size_t)NNUE::accWidth * sizeof(int16_t); }
inline void nnSaveAcc(const Board& b, int16_t (*dst)[NN_H]) {
    for (int p = 0; p < 2; ++p) memcpy(dst[p], b.nnAcc[p], nnAccBytes());
}
inline void nnLoadAcc(Board& b, const int16_t (*src)[NN_H]) {
    for (int p = 0; p < 2; ++p) memcpy(b.nnAcc[p], src[p], nnAccBytes());
}
inline void clearPiece(Board&b,int pc,int sq){
    b.pieceBB[pc] &= ~sqBB(sq); b.mailbox[sq]=EMPTY;
    if (NNUE::enabled) NNUE::subPiece(b, pc, sq);
}
inline void setPiece(Board&b,int pc,int sq){
    b.pieceBB[pc] |= sqBB(sq); b.mailbox[sq]=pc;
    if (NNUE::enabled) NNUE::addPiece(b, pc, sq);
}
inline void clearPieceRaw(Board&b,int pc,int sq){ b.pieceBB[pc] &= ~sqBB(sq); b.mailbox[sq]=EMPTY; }
inline void setPieceRaw(Board&b,int pc,int sq){ b.pieceBB[pc] |= sqBB(sq); b.mailbox[sq]=pc; }

void makeMove(Board& b, const Move& m, Undo& u){
    Sf19Profile::Scope<Sf19Profile::MakeUnmake> profile;
    int us = b.side;
    const bool s19 = NNUE::enabled && NNUE::isSf19;
    if (NNUE::enabled) {
        if (b.nnLazy) NNUE::flush(b);                          // lazy: the parent's pending update must be applied first
        u.prevAcc = b.nnAcc;                                   // remember parent accumulator slot for O(1) unmake
        if (!b.nnLazy) {
            memcpy(u.nnPsqt, b.nnPsqt, sizeof(b.nnPsqt));
            b.nnAcc = u.nnAcc;                                 // activate child slot; SF19 copies only non-refreshed sides
            if (!s19) nnLoadAcc(b, u.prevAcc);
        }
    }
    // Same trick as the other networks: a search move that may never be evaluated only records
    // itself. The pre-position and threat diff are reconstructed in flush() when actually needed.
    if (s19 && b.nnLazy) {
        Board::NNPend& q = b.nnPend;
        b.nnS19Move = m;
        q.sub1Pc = -1; q.sub2Pc = -1;
        q.save = u.nnAcc; q.savePsqt = u.nnPsqt; q.valid = true;
    }
    u.hashBefore = b.hash;
    u.castleRights = b.castleRights;
    u.epSquare = b.epSquare;
    u.halfmoveClock = b.halfmoveClock;
    u.fullmoveNumber = b.fullmoveNumber;

    uint64_t h = b.hash;
    if (hasLegalEnPassant(b)) h ^= zEP[fileOf(b.epSquare)];

    int capSq = m.to;
    if (m.flag == EP_CAPTURE) capSq = (us==WHITE) ? m.to-8 : m.to+8;
    if (m.captured != EMPTY) {
        h ^= zKey[m.captured][capSq];
        clearPieceRaw(b, m.captured, capSq);
    }

    h ^= zKey[m.piece][m.from];
    clearPieceRaw(b, m.piece, m.from);
    int finalPiece = (m.flag==PROMOTION || m.flag==PROMO_CAPTURE) ? m.promo : m.piece;
    h ^= zKey[finalPiece][m.to];
    setPieceRaw(b, finalPiece, m.to);
    if (NNUE::enabled) {
        if (b.nnLazy && !s19) {                                    // lazy: just remember the change
            Board::NNPend& q = b.nnPend;
            q.sub1Pc = m.piece; q.sub1Sq = m.from;
            q.sub2Pc = (m.captured != EMPTY) ? (int)m.captured : -1; q.sub2Sq = capSq;
            q.addPc = finalPiece; q.addSq = m.to;
            q.save = u.nnAcc; q.savePsqt = u.nnPsqt; q.valid = true;
        } else if (!s19) {
            NNUE::applyUpdate(b, m.piece, m.from, (m.captured != EMPTY) ? (int)m.captured : -1, capSq, finalPiece, m.to);
        }
    }

    if (m.flag==CASTLE_K || m.flag==CASTLE_Q) {
        int rookPiece = (us==WHITE) ? WR : BR;
        int rookFrom, rookTo;
        if (us==WHITE) { if (m.flag==CASTLE_K){rookFrom=7;rookTo=5;} else {rookFrom=0;rookTo=3;} }
        else { if (m.flag==CASTLE_K){rookFrom=63;rookTo=61;} else {rookFrom=56;rookTo=59;} }
        if (NNUE::enabled && !NNUE::isSf19) NNUE::flush(b);   // castling is rare: apply the king move first, then the rook in place
        h ^= zKey[rookPiece][rookFrom]; clearPiece(b, rookPiece, rookFrom);
        h ^= zKey[rookPiece][rookTo]; setPiece(b, rookPiece, rookTo);
    }

    h ^= zCastle[b.castleRights];
    int newRights = b.castleRights;
    if (m.piece==WK) newRights &= ~(WK_SIDE|WQ_SIDE);
    if (m.piece==BK) newRights &= ~(BK_SIDE|BQ_SIDE);
    if (m.from==0||m.to==0) newRights &= ~WQ_SIDE;
    if (m.from==7||m.to==7) newRights &= ~WK_SIDE;
    if (m.from==56||m.to==56) newRights &= ~BQ_SIDE;
    if (m.from==63||m.to==63) newRights &= ~BK_SIDE;
    b.castleRights = newRights;
    h ^= zCastle[b.castleRights];

    int newEP = -1;
    if (m.flag==DOUBLE_PUSH) newEP = (us==WHITE) ? m.from+8 : m.from-8;
    b.epSquare = newEP;
    if (typeOf(m.piece)==PT_PAWN || m.captured!=EMPTY) b.halfmoveClock=0; else b.halfmoveClock++;
    if (us == BLACK) b.fullmoveNumber++;
    b.side = 1-us;
    h ^= zSide;
    updateOccupancies(b);
    if (hasLegalEnPassant(b)) h ^= zEP[fileOf(newEP)];
    b.hash = h;
    if (s19 && !b.nnLazy) NNUE::s19ApplyMove(b, m, u.prevAcc);
}

void unmakeMove(Board& b, const Move& m, const Undo& u){
    Sf19Profile::Scope<Sf19Profile::MakeUnmake> profile;
    b.side = 1-b.side;
    int us = b.side;
    int finalPiece = (m.flag==PROMOTION || m.flag==PROMO_CAPTURE) ? m.promo : m.piece;
    clearPieceRaw(b, finalPiece, m.to);
    setPieceRaw(b, m.piece, m.from);

    if (m.captured != EMPTY) {
        int capSq = m.to;
        if (m.flag==EP_CAPTURE) capSq = (us==WHITE) ? m.to-8 : m.to+8;
        setPieceRaw(b, m.captured, capSq);
    }
    if (m.flag==CASTLE_K || m.flag==CASTLE_Q) {
        int rookPiece = (us==WHITE) ? WR : BR;
        int rookFrom, rookTo;
        if (us==WHITE) { if (m.flag==CASTLE_K){rookFrom=7;rookTo=5;} else {rookFrom=0;rookTo=3;} }
        else { if (m.flag==CASTLE_K){rookFrom=63;rookTo=61;} else {rookFrom=56;rookTo=59;} }
        clearPieceRaw(b, rookPiece, rookTo);
        setPieceRaw(b, rookPiece, rookFrom);
    }
    b.castleRights = u.castleRights;
    b.epSquare = u.epSquare;
    b.halfmoveClock = u.halfmoveClock;
    b.fullmoveNumber = u.fullmoveNumber;
    b.hash = u.hashBefore;
    if (NNUE::enabled) {
        if (b.nnPend.valid) b.nnPend.valid = false;               // the move was never applied: b.nnAcc still points at parent slot
        else { b.nnAcc = u.prevAcc; memcpy(b.nnPsqt, u.nnPsqt, sizeof(b.nnPsqt)); }
    }
    updateOccupancies(b);
}

void makeNullMove(Board& b, NullUndo& u){
    Sf19Profile::Scope<Sf19Profile::MakeUnmake> profile;
    u.epSquare = b.epSquare;
    u.hash = b.hash;
    uint64_t h = b.hash;
    if (hasLegalEnPassant(b)) h ^= zEP[fileOf(b.epSquare)];
    b.epSquare = -1;
    b.side = 1-b.side;
    b.halfmoveClock++;   // a null move is a waiting halfmove: the 50-move clock, the rule50 TT key
                         // and the repetition window inside the subtree must all see it counted
                         // (the repetition floor still bars matches against pre-null positions)
    h ^= zSide;
    b.hash = h;
}
void unmakeNullMove(Board& b, const NullUndo& u){
    Sf19Profile::Scope<Sf19Profile::MakeUnmake> profile;
    b.side = 1-b.side;
    b.epSquare = u.epSquare;
    b.halfmoveClock--;
    b.hash = u.hash;
}

// ============================================================================
// Move generation
// ============================================================================
void generateMoves(Board& b, MoveList& list, bool capturesOnly){
    Sf19Profile::Scope<Sf19Profile::MoveGeneration> profile;
    list.count = 0;
    int us = b.side;
    Bitboard ownOcc = b.colorBB[us];
    Bitboard occ = b.allBB;

    auto add = [&](int from,int to,int piece,int captured,int promo,int flag){
        list.moves[list.count++] = Move{ (int8_t)from,(int8_t)to,(int8_t)piece,(int8_t)captured,(int8_t)promo,(uint8_t)flag };
    };

    int PAWN_P = makePiece(us,PT_PAWN);
    int KNIGHT_P = makePiece(us,PT_KNIGHT);
    int BISHOP_P = makePiece(us,PT_BISHOP);
    int ROOK_P = makePiece(us,PT_ROOK);
    int QUEEN_P = makePiece(us,PT_QUEEN);
    int KING_P = makePiece(us,PT_KING);
    int Q_PROMO = makePiece(us,PT_QUEEN), R_PROMO=makePiece(us,PT_ROOK), B_PROMO=makePiece(us,PT_BISHOP), N_PROMO=makePiece(us,PT_KNIGHT);

    Bitboard pcopy = b.pieceBB[PAWN_P];
    while (pcopy) {
        int sq = pop_lsb(pcopy);
        int file = fileOf(sq), rank = rankOf(sq);
        if (us==WHITE) {
            int one = sq+8;
            if (one < 64 && b.mailbox[one]==EMPTY) {
                if (rankOf(one)==7) {
                    add(sq,one,PAWN_P,EMPTY,Q_PROMO,PROMOTION);
                    add(sq,one,PAWN_P,EMPTY,R_PROMO,PROMOTION);
                    add(sq,one,PAWN_P,EMPTY,B_PROMO,PROMOTION);
                    add(sq,one,PAWN_P,EMPTY,N_PROMO,PROMOTION);
                } else if (!capturesOnly) {
                    add(sq,one,PAWN_P,EMPTY,EMPTY,QUIET);
                    if (rank==1) {
                        int two=sq+16;
                        if (b.mailbox[two]==EMPTY) add(sq,two,PAWN_P,EMPTY,EMPTY,DOUBLE_PUSH);
                    }
                }
            }
            if (file>0) {
                int to=sq+7; int cap=b.mailbox[to];
                if (cap!=EMPTY && colorOf(cap)==BLACK) {
                    if (rankOf(to)==7) { add(sq,to,PAWN_P,cap,Q_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,R_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,B_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,N_PROMO,PROMO_CAPTURE); }
                    else add(sq,to,PAWN_P,cap,EMPTY,CAPTURE);
                } else if (to==b.epSquare) add(sq,to,PAWN_P,BP,EMPTY,EP_CAPTURE);
            }
            if (file<7) {
                int to=sq+9; int cap=b.mailbox[to];
                if (cap!=EMPTY && colorOf(cap)==BLACK) {
                    if (rankOf(to)==7) { add(sq,to,PAWN_P,cap,Q_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,R_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,B_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,N_PROMO,PROMO_CAPTURE); }
                    else add(sq,to,PAWN_P,cap,EMPTY,CAPTURE);
                } else if (to==b.epSquare) add(sq,to,PAWN_P,BP,EMPTY,EP_CAPTURE);
            }
        } else {
            int one = sq-8;
            if (one >= 0 && b.mailbox[one]==EMPTY) {
                if (rankOf(one)==0) {
                    add(sq,one,PAWN_P,EMPTY,Q_PROMO,PROMOTION);
                    add(sq,one,PAWN_P,EMPTY,R_PROMO,PROMOTION);
                    add(sq,one,PAWN_P,EMPTY,B_PROMO,PROMOTION);
                    add(sq,one,PAWN_P,EMPTY,N_PROMO,PROMOTION);
                } else if (!capturesOnly) {
                    add(sq,one,PAWN_P,EMPTY,EMPTY,QUIET);
                    if (rank==6) {
                        int two=sq-16;
                        if (b.mailbox[two]==EMPTY) add(sq,two,PAWN_P,EMPTY,EMPTY,DOUBLE_PUSH);
                    }
                }
            }
            if (file>0) {
                int to=sq-9; int cap=b.mailbox[to];
                if (cap!=EMPTY && colorOf(cap)==WHITE) {
                    if (rankOf(to)==0) { add(sq,to,PAWN_P,cap,Q_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,R_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,B_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,N_PROMO,PROMO_CAPTURE); }
                    else add(sq,to,PAWN_P,cap,EMPTY,CAPTURE);
                } else if (to==b.epSquare) add(sq,to,PAWN_P,WP,EMPTY,EP_CAPTURE);
            }
            if (file<7) {
                int to=sq-7; int cap=b.mailbox[to];
                if (cap!=EMPTY && colorOf(cap)==WHITE) {
                    if (rankOf(to)==0) { add(sq,to,PAWN_P,cap,Q_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,R_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,B_PROMO,PROMO_CAPTURE); add(sq,to,PAWN_P,cap,N_PROMO,PROMO_CAPTURE); }
                    else add(sq,to,PAWN_P,cap,EMPTY,CAPTURE);
                } else if (to==b.epSquare) add(sq,to,PAWN_P,WP,EMPTY,EP_CAPTURE);
            }
        }
    }

    Bitboard knights = b.pieceBB[KNIGHT_P];
    while (knights) {
        int sq = pop_lsb(knights);
        Bitboard targets = KNIGHT_ATT[sq] & ~ownOcc;
        while (targets) { int to=pop_lsb(targets); int cap=b.mailbox[to];
            if (cap!=EMPTY) add(sq,to,KNIGHT_P,cap,EMPTY,CAPTURE); else if (!capturesOnly) add(sq,to,KNIGHT_P,EMPTY,EMPTY,QUIET); }
    }
    Bitboard bishops = b.pieceBB[BISHOP_P];
    while (bishops) {
        int sq = pop_lsb(bishops);
        Bitboard targets = getBishopAttacks(sq,occ) & ~ownOcc;
        while (targets) { int to=pop_lsb(targets); int cap=b.mailbox[to];
            if (cap!=EMPTY) add(sq,to,BISHOP_P,cap,EMPTY,CAPTURE); else if (!capturesOnly) add(sq,to,BISHOP_P,EMPTY,EMPTY,QUIET); }
    }
    Bitboard rooks = b.pieceBB[ROOK_P];
    while (rooks) {
        int sq = pop_lsb(rooks);
        Bitboard targets = getRookAttacks(sq,occ) & ~ownOcc;
        while (targets) { int to=pop_lsb(targets); int cap=b.mailbox[to];
            if (cap!=EMPTY) add(sq,to,ROOK_P,cap,EMPTY,CAPTURE); else if (!capturesOnly) add(sq,to,ROOK_P,EMPTY,EMPTY,QUIET); }
    }
    Bitboard queens = b.pieceBB[QUEEN_P];
    while (queens) {
        int sq = pop_lsb(queens);
        Bitboard targets = getQueenAttacks(sq,occ) & ~ownOcc;
        while (targets) { int to=pop_lsb(targets); int cap=b.mailbox[to];
            if (cap!=EMPTY) add(sq,to,QUEEN_P,cap,EMPTY,CAPTURE); else if (!capturesOnly) add(sq,to,QUEEN_P,EMPTY,EMPTY,QUIET); }
    }
    int ksq = bsf(b.pieceBB[KING_P]);
    Bitboard ktargets = KING_ATT[ksq] & ~ownOcc;
    while (ktargets) { int to=pop_lsb(ktargets); int cap=b.mailbox[to];
        if (cap!=EMPTY) add(ksq,to,KING_P,cap,EMPTY,CAPTURE); else if (!capturesOnly) add(ksq,to,KING_P,EMPTY,EMPTY,QUIET); }

    if (!capturesOnly) {
        if (us==WHITE) {
            if ((b.castleRights & WK_SIDE) && b.mailbox[4]==WK && b.mailbox[5]==EMPTY && b.mailbox[6]==EMPTY && b.mailbox[7]==WR &&
                !isSquareAttacked(b,4,BLACK) && !isSquareAttacked(b,5,BLACK) && !isSquareAttacked(b,6,BLACK))
                add(4,6,WK,EMPTY,EMPTY,CASTLE_K);
            if ((b.castleRights & WQ_SIDE) && b.mailbox[4]==WK && b.mailbox[1]==EMPTY && b.mailbox[2]==EMPTY && b.mailbox[3]==EMPTY && b.mailbox[0]==WR &&
                !isSquareAttacked(b,4,BLACK) && !isSquareAttacked(b,3,BLACK) && !isSquareAttacked(b,2,BLACK))
                add(4,2,WK,EMPTY,EMPTY,CASTLE_Q);
        } else {
            if ((b.castleRights & BK_SIDE) && b.mailbox[60]==BK && b.mailbox[61]==EMPTY && b.mailbox[62]==EMPTY && b.mailbox[63]==BR &&
                !isSquareAttacked(b,60,WHITE) && !isSquareAttacked(b,61,WHITE) && !isSquareAttacked(b,62,WHITE))
                add(60,62,BK,EMPTY,EMPTY,CASTLE_K);
            if ((b.castleRights & BQ_SIDE) && b.mailbox[60]==BK && b.mailbox[57]==EMPTY && b.mailbox[58]==EMPTY && b.mailbox[59]==EMPTY && b.mailbox[56]==BR &&
                !isSquareAttacked(b,60,WHITE) && !isSquareAttacked(b,59,WHITE) && !isSquareAttacked(b,58,WHITE))
                add(60,58,BK,EMPTY,EMPTY,CASTLE_Q);
        }
    }
}

bool hasLegalMove(Board& b) {
    MoveList list; generateMoves(b, list, false);
    for (int i=0; i<list.count; ++i) {
        Undo u; makeMove(b, list.moves[i], u);
        bool legal = !isSquareAttacked(b, kingSquare(b, 1-b.side), b.side);
        unmakeMove(b, list.moves[i], u);
        if (legal) return true;
    }
    return false;
}

// When not in check, a pawn push can uncover a rank or diagonal, never a file.
inline bool hasNonCheckMove(Board& b) {
    const int us = b.side, them = 1-us, king = kingSquare(b, us);
    const Bitboard rank = RANK_MASKS[rankOf(king)];
    const Bitboard diagonals = RAY[4][king] | RAY[5][king] | RAY[6][king] | RAY[7][king];
    Bitboard pawns = b.pieceBB[makePiece(us, PT_PAWN)];
    pawns &= ~(rank | diagonals);
    if ((us == WHITE ? pawns << 8 : pawns >> 8) & ~b.allBB) return true;

    // Off-line pieces cannot expose the king; aligned pieces are only excluded when an enemy
    // slider could pin them. A pseudo-legal target then proves a legal move without make/unmake
    // (which would flush an inherited lazy NNUE update). The fallback handles possible pins.
    Bitboard pieces = b.colorBB[us] & ~(b.pieceBB[makePiece(us, PT_PAWN)] | sqBB(king));
    if (pieces) {
        const Bitboard orthogonal = rank | FILE_MASKS[fileOf(king)];
        const Bitboard enemyRQ = b.pieceBB[makePiece(them, PT_ROOK)] | b.pieceBB[makePiece(them, PT_QUEEN)];
        const Bitboard enemyBQ = b.pieceBB[makePiece(them, PT_BISHOP)] | b.pieceBB[makePiece(them, PT_QUEEN)];
        const Bitboard possiblePins = ((enemyRQ & orthogonal) ? orthogonal : 0) |
                                      ((enemyBQ & diagonals) ? diagonals : 0);
        pieces &= ~possiblePins;
        Bitboard knights = pieces & b.pieceBB[makePiece(us, PT_KNIGHT)];
        while (knights) if (KNIGHT_ATT[pop_lsb(knights)] & ~b.colorBB[us]) return true;
    }
    // If the old king masks a slider attack on an adjacent square, it
    // would itself already be in check. Captures are safe to test this way too.
    Bitboard targets = KING_ATT[king] & ~b.colorBB[us];
    while (targets) if (!isSquareAttacked(b, pop_lsb(targets), 1-us)) return true;

    Bitboard bishops = pieces & (b.pieceBB[makePiece(us, PT_BISHOP)] | b.pieceBB[makePiece(us, PT_QUEEN)]);
    while (bishops) if (getBishopAttacks(pop_lsb(bishops), b.allBB) & ~b.colorBB[us]) return true;
    Bitboard rooks = pieces & (b.pieceBB[makePiece(us, PT_ROOK)] | b.pieceBB[makePiece(us, PT_QUEEN)]);
    while (rooks) if (getRookAttacks(pop_lsb(rooks), b.allBB) & ~b.colorBB[us]) return true;
    return hasLegalMove(b); // e.g. pinned pieces, castling, en passant
}

void generateLegalMoves(Board& b, vector<Move>& out){
    out.clear();
    MoveList list; generateMoves(b, list, false);
    for (int i=0;i<list.count;i++){
        Undo u; makeMove(b, list.moves[i], u);
        int mover = 1-b.side;
        if (!isSquareAttacked(b, kingSquare(b,mover), b.side)) out.push_back(list.moves[i]);
        unmakeMove(b, list.moves[i], u);
    }
}

uint64_t perft(Board& b, int depth){
    if (depth==0) return 1ULL;
    MoveList list; generateMoves(b, list, false);
    uint64_t nodes=0;
    for (int i=0;i<list.count;i++){
        Undo u; makeMove(b, list.moves[i], u);
        int mover = 1-b.side;
        if (!isSquareAttacked(b, kingSquare(b,mover), b.side)) {
            nodes += (depth==1) ? 1ULL : perft(b, depth-1);
        }
        unmakeMove(b, list.moves[i], u);
    }
    return nodes;
}

bool insufficientMaterial(const Board& b){
    if (b.pieceBB[WP]||b.pieceBB[BP]||b.pieceBB[WR]||b.pieceBB[BR]||b.pieceBB[WQ]||b.pieceBB[BQ]) return false;
    int minorCount = popcount(b.pieceBB[WN])+popcount(b.pieceBB[WB])+popcount(b.pieceBB[BN])+popcount(b.pieceBB[BB]);
    if (minorCount <= 1) return true;
    // With bishops only, positions with all bishops on the same colour are dead.
    if (b.pieceBB[WN] || b.pieceBB[BN]) return false;
    Bitboard bishops = b.pieceBB[WB] | b.pieceBB[BB];
    constexpr Bitboard dark = 0xAA55AA55AA55AA55ULL;
    return !(bishops & dark) || !(bishops & ~dark);
}

// ============================================================================
// Evaluation  (PeSTO tapered piece-square tables + heuristics)
// ============================================================================
const int mg_value[6] = { 82, 337, 365, 477, 1025, 0 };
const int eg_value[6] = { 94, 281, 297, 512, 936, 0 };
const int phaseInc[6] = { 0, 1, 1, 2, 4, 0 };
const int baseValue[6] = { 100, 320, 330, 500, 900, 20000 };

const int PESTO_MG[6][64] = {
{0,0,0,0,0,0,0,0, 98,134,61,95,68,126,34,-11, -6,7,26,31,65,56,25,-20, -14,13,6,21,23,12,17,-23,
 -27,-2,-5,12,17,6,10,-25, -26,-4,-4,-10,3,3,33,-12, -35,-1,-20,-23,-15,24,38,-22, 0,0,0,0,0,0,0,0},
{-167,-89,-34,-49,61,-97,-15,-107, -73,-41,72,36,23,62,7,-17, -47,60,37,65,84,129,73,44,
 -9,17,19,53,37,69,18,22, -13,4,16,13,28,19,21,-8, -23,-9,12,10,19,17,25,-16,
 -29,-53,-12,-3,-1,18,-14,-19, -105,-21,-58,-33,-17,-28,-19,-23},
{-29,4,-82,-37,-25,-42,7,-8, -26,16,-18,-13,30,59,18,-47, -16,37,43,40,35,50,37,-2,
 -4,5,19,50,37,37,7,-2, -6,13,13,26,34,12,10,4, 0,15,15,15,14,27,18,10,
 4,15,16,0,7,21,33,1, -33,-3,-14,-21,-13,-12,-39,-21},
{32,42,32,51,63,9,31,43, 27,32,58,62,80,67,26,44, -5,19,26,36,17,45,61,16,
 -24,-11,7,26,24,35,-8,-20, -36,-26,-12,-1,9,-7,6,-23, -45,-25,-16,-17,3,0,-5,-33,
 -44,-16,-20,-9,-1,11,-6,-71, -19,-13,1,17,16,7,-37,-26},
{-28,0,29,12,59,44,43,45, -24,-39,-5,1,-16,57,28,54, -13,-17,7,8,29,56,47,57,
 -27,-27,-16,-16,-1,17,-2,1, -9,-26,-9,-10,-2,-4,3,-3, -14,2,-11,-2,-5,2,14,5,
 -35,-8,11,2,8,15,-3,1, -1,-18,-9,10,-15,-25,-31,-50},
{-65,23,16,-15,-56,-34,2,13, 29,-1,-20,-7,-8,-4,-38,-29, -9,24,2,-16,-20,6,22,-22,
 -17,-20,-12,-27,-30,-25,-14,-36, -49,-1,-27,-39,-46,-44,-33,-51, -14,-14,-22,-46,-44,-30,-15,-27,
 1,7,-8,-64,-43,-16,9,8, -15,36,12,-54,8,-28,24,14}
};
const int PESTO_EG[6][64] = {
{0,0,0,0,0,0,0,0, 178,173,158,134,147,132,165,187, 94,100,85,67,56,53,82,84, 32,24,13,5,-2,4,17,17,
 13,9,-3,-7,-7,-8,3,-1, 4,7,-6,1,0,-5,-1,-8, 13,8,8,10,13,0,2,-7, 0,0,0,0,0,0,0,0},
{-58,-38,-13,-28,-31,-27,-63,-99, -25,-8,-25,-2,-9,-25,-24,-52, -24,-20,10,9,-1,-9,-19,-41,
 -17,3,22,22,22,11,8,-18, -18,-6,16,25,16,17,4,-18, -23,-3,-1,15,10,-3,-20,-22,
 -42,-20,-10,-5,-2,-20,-23,-44, -29,-51,-23,-15,-22,-18,-50,-64},
{-14,-21,-11,-8,-7,-9,-17,-24, -8,-4,7,-12,-3,-13,-4,-14, 2,-8,0,-1,-2,6,0,4,
 -3,9,12,9,14,10,3,2, -6,3,13,19,7,10,-3,-9, -12,-3,8,10,13,3,-7,-15,
 -14,-18,-7,-1,4,-9,-15,-27, -23,-9,-23,-5,-9,-16,-5,-17},
{13,10,18,15,12,12,8,5, 11,13,13,11,-3,3,8,3, 7,7,7,5,4,-3,-5,-3, 4,3,13,1,2,1,-1,2,
 3,5,8,4,-5,-6,-8,-11, -4,0,-5,-1,-7,-12,-8,-16, -6,-6,0,2,-9,-9,-11,-3, -9,2,3,-1,-5,-13,4,-20},
{-9,22,22,27,27,19,10,20, -17,20,32,41,58,25,30,0, -20,6,9,49,47,35,19,9,
 3,22,24,45,57,40,57,36, -18,28,19,47,31,34,39,23, -16,-27,15,6,9,17,10,5,
 -22,-23,-30,-16,-16,-23,-36,-32, -33,-28,-22,-43,-5,-32,-20,-41},
{-74,-35,-18,-18,-11,15,4,-17, -12,17,14,17,17,38,23,11, 10,17,23,15,20,45,44,13,
 -8,22,24,27,26,33,26,3, -18,-4,21,24,27,23,9,-11, -19,-3,11,21,23,16,7,-9,
 -27,-11,4,13,14,4,-5,-17, -53,-34,-21,-11,-28,-14,-24,-43}
};

static const uint64_t POLYGLOT_RANDOM[781] = {
    0x9D39247E33776D41, 0x2AF7398005AAA5C7, 0x44DB015024623547, 0x9C15F73E62A76AE2,
    0x75834465489C0C89, 0x3290AC3A203001BF, 0x0FBBAD1F61042279, 0xE83A908FF2FB60CA,
    0x0D7E765D58755C10, 0x1A083822CEAFE02D, 0x9605D5F0E25EC3B0, 0xD021FF5CD13A2ED5,
    0x40BDF15D4A672E32, 0x011355146FD56395, 0x5DB4832046F3D9E5, 0x239F8B2D7FF719CC,
    0x05D1A1AE85B49AA1, 0x679F848F6E8FC971, 0x7449BBFF801FED0B, 0x7D11CDB1C3B7ADF0,
    0x82C7709E781EB7CC, 0xF3218F1C9510786C, 0x331478F3AF51BBE6, 0x4BB38DE5E7219443,
    0xAA649C6EBCFD50FC, 0x8DBD98A352AFD40B, 0x87D2074B81D79217, 0x19F3C751D3E92AE1,
    0xB4AB30F062B19ABF, 0x7B0500AC42047AC4, 0xC9452CA81A09D85D, 0x24AA6C514DA27500,
    0x4C9F34427501B447, 0x14A68FD73C910841, 0xA71B9B83461CBD93, 0x03488B95B0F1850F,
    0x637B2B34FF93C040, 0x09D1BC9A3DD90A94, 0x3575668334A1DD3B, 0x735E2B97A4C45A23,
    0x18727070F1BD400B, 0x1FCBACD259BF02E7, 0xD310A7C2CE9B6555, 0xBF983FE0FE5D8244,
    0x9F74D14F7454A824, 0x51EBDC4AB9BA3035, 0x5C82C505DB9AB0FA, 0xFCF7FE8A3430B241,
    0x3253A729B9BA3DDE, 0x8C74C368081B3075, 0xB9BC6C87167C33E7, 0x7EF48F2B83024E20,
    0x11D505D4C351BD7F, 0x6568FCA92C76A243, 0x4DE0B0F40F32A7B8, 0x96D693460CC37E5D,
    0x42E240CB63689F2F, 0x6D2BDCDAE2919661, 0x42880B0236E4D951, 0x5F0F4A5898171BB6,
    0x39F890F579F92F88, 0x93C5B5F47356388B, 0x63DC359D8D231B78, 0xEC16CA8AEA98AD76,
    0x5355F900C2A82DC7, 0x07FB9F855A997142, 0x5093417AA8A7ED5E, 0x7BCBC38DA25A7F3C,
    0x19FC8A768CF4B6D4, 0x637A7780DECFC0D9, 0x8249A47AEE0E41F7, 0x79AD695501E7D1E8,
    0x14ACBAF4777D5776, 0xF145B6BECCDEA195, 0xDABF2AC8201752FC, 0x24C3C94DF9C8D3F6,
    0xBB6E2924F03912EA, 0x0CE26C0B95C980D9, 0xA49CD132BFBF7CC4, 0xE99D662AF4243939,
    0x27E6AD7891165C3F, 0x8535F040B9744FF1, 0x54B3F4FA5F40D873, 0x72B12C32127FED2B,
    0xEE954D3C7B411F47, 0x9A85AC909A24EAA1, 0x70AC4CD9F04F21F5, 0xF9B89D3E99A075C2,
    0x87B3E2B2B5C907B1, 0xA366E5B8C54F48B8, 0xAE4A9346CC3F7CF2, 0x1920C04D47267BBD,
    0x87BF02C6B49E2AE9, 0x092237AC237F3859, 0xFF07F64EF8ED14D0, 0x8DE8DCA9F03CC54E,
    0x9C1633264DB49C89, 0xB3F22C3D0B0B38ED, 0x390E5FB44D01144B, 0x5BFEA5B4712768E9,
    0x1E1032911FA78984, 0x9A74ACB964E78CB3, 0x4F80F7A035DAFB04, 0x6304D09A0B3738C4,
    0x2171E64683023A08, 0x5B9B63EB9CEFF80C, 0x506AACF489889342, 0x1881AFC9A3A701D6,
    0x6503080440750644, 0xDFD395339CDBF4A7, 0xEF927DBCF00C20F2, 0x7B32F7D1E03680EC,
    0xB9FD7620E7316243, 0x05A7E8A57DB91B77, 0xB5889C6E15630A75, 0x4A750A09CE9573F7,
    0xCF464CEC899A2F8A, 0xF538639CE705B824, 0x3C79A0FF5580EF7F, 0xEDE6C87F8477609D,
    0x799E81F05BC93F31, 0x86536B8CF3428A8C, 0x97D7374C60087B73, 0xA246637CFF328532,
    0x043FCAE60CC0EBA0, 0x920E449535DD359E, 0x70EB093B15B290CC, 0x73A1921916591CBD,
    0x56436C9FE1A1AA8D, 0xEFAC4B70633B8F81, 0xBB215798D45DF7AF, 0x45F20042F24F1768,
    0x930F80F4E8EB7462, 0xFF6712FFCFD75EA1, 0xAE623FD67468AA70, 0xDD2C5BC84BC8D8FC,
    0x7EED120D54CF2DD9, 0x22FE545401165F1C, 0xC91800E98FB99929, 0x808BD68E6AC10365,
    0xDEC468145B7605F6, 0x1BEDE3A3AEF53302, 0x43539603D6C55602, 0xAA969B5C691CCB7A,
    0xA87832D392EFEE56, 0x65942C7B3C7E11AE, 0xDED2D633CAD004F6, 0x21F08570F420E565,
    0xB415938D7DA94E3C, 0x91B859E59ECB6350, 0x10CFF333E0ED804A, 0x28AED140BE0BB7DD,
    0xC5CC1D89724FA456, 0x5648F680F11A2741, 0x2D255069F0B7DAB3, 0x9BC5A38EF729ABD4,
    0xEF2F054308F6A2BC, 0xAF2042F5CC5C2858, 0x480412BAB7F5BE2A, 0xAEF3AF4A563DFE43,
    0x19AFE59AE451497F, 0x52593803DFF1E840, 0xF4F076E65F2CE6F0, 0x11379625747D5AF3,
    0xBCE5D2248682C115, 0x9DA4243DE836994F, 0x066F70B33FE09017, 0x4DC4DE189B671A1C,
    0x51039AB7712457C3, 0xC07A3F80C31FB4B4, 0xB46EE9C5E64A6E7C, 0xB3819A42ABE61C87,
    0x21A007933A522A20, 0x2DF16F761598AA4F, 0x763C4A1371B368FD, 0xF793C46702E086A0,
    0xD7288E012AEB8D31, 0xDE336A2A4BC1C44B, 0x0BF692B38D079F23, 0x2C604A7A177326B3,
    0x4850E73E03EB6064, 0xCFC447F1E53C8E1B, 0xB05CA3F564268D99, 0x9AE182C8BC9474E8,
    0xA4FC4BD4FC5558CA, 0xE755178D58FC4E76, 0x69B97DB1A4C03DFE, 0xF9B5B7C4ACC67C96,
    0xFC6A82D64B8655FB, 0x9C684CB6C4D24417, 0x8EC97D2917456ED0, 0x6703DF9D2924E97E,
    0xC547F57E42A7444E, 0x78E37644E7CAD29E, 0xFE9A44E9362F05FA, 0x08BD35CC38336615,
    0x9315E5EB3A129ACE, 0x94061B871E04DF75, 0xDF1D9F9D784BA010, 0x3BBA57B68871B59D,
    0xD2B7ADEEDED1F73F, 0xF7A255D83BC373F8, 0xD7F4F2448C0CEB81, 0xD95BE88CD210FFA7,
    0x336F52F8FF4728E7, 0xA74049DAC312AC71, 0xA2F61BB6E437FDB5, 0x4F2A5CB07F6A35B3,
    0x87D380BDA5BF7859, 0x16B9F7E06C453A21, 0x7BA2484C8A0FD54E, 0xF3A678CAD9A2E38C,
    0x39B0BF7DDE437BA2, 0xFCAF55C1BF8A4424, 0x18FCF680573FA594, 0x4C0563B89F495AC3,
    0x40E087931A00930D, 0x8CFFA9412EB642C1, 0x68CA39053261169F, 0x7A1EE967D27579E2,
    0x9D1D60E5076F5B6F, 0x3810E399B6F65BA2, 0x32095B6D4AB5F9B1, 0x35CAB62109DD038A,
    0xA90B24499FCFAFB1, 0x77A225A07CC2C6BD, 0x513E5E634C70E331, 0x4361C0CA3F692F12,
    0xD941ACA44B20A45B, 0x528F7C8602C5807B, 0x52AB92BEB9613989, 0x9D1DFA2EFC557F73,
    0x722FF175F572C348, 0x1D1260A51107FE97, 0x7A249A57EC0C9BA2, 0x04208FE9E8F7F2D6,
    0x5A110C6058B920A0, 0x0CD9A497658A5698, 0x56FD23C8F9715A4C, 0x284C847B9D887AAE,
    0x04FEABFBBDB619CB, 0x742E1E651C60BA83, 0x9A9632E65904AD3C, 0x881B82A13B51B9E2,
    0x506E6744CD974924, 0xB0183DB56FFC6A79, 0x0ED9B915C66ED37E, 0x5E11E86D5873D484,
    0xF678647E3519AC6E, 0x1B85D488D0F20CC5, 0xDAB9FE6525D89021, 0x0D151D86ADB73615,
    0xA865A54EDCC0F019, 0x93C42566AEF98FFB, 0x99E7AFEABE000731, 0x48CBFF086DDF285A,
    0x7F9B6AF1EBF78BAF, 0x58627E1A149BBA21, 0x2CD16E2ABD791E33, 0xD363EFF5F0977996,
    0x0CE2A38C344A6EED, 0x1A804AADB9CFA741, 0x907F30421D78C5DE, 0x501F65EDB3034D07,
    0x37624AE5A48FA6E9, 0x957BAF61700CFF4E, 0x3A6C27934E31188A, 0xD49503536ABCA345,
    0x088E049589C432E0, 0xF943AEE7FEBF21B8, 0x6C3B8E3E336139D3, 0x364F6FFA464EE52E,
    0xD60F6DCEDC314222, 0x56963B0DCA418FC0, 0x16F50EDF91E513AF, 0xEF1955914B609F93,
    0x565601C0364E3228, 0xECB53939887E8175, 0xBAC7A9A18531294B, 0xB344C470397BBA52,
    0x65D34954DAF3CEBD, 0xB4B81B3FA97511E2, 0xB422061193D6F6A7, 0x071582401C38434D,
    0x7A13F18BBEDC4FF5, 0xBC4097B116C524D2, 0x59B97885E2F2EA28, 0x99170A5DC3115544,
    0x6F423357E7C6A9F9, 0x325928EE6E6F8794, 0xD0E4366228B03343, 0x565C31F7DE89EA27,
    0x30F5611484119414, 0xD873DB391292ED4F, 0x7BD94E1D8E17DEBC, 0xC7D9F16864A76E94,
    0x947AE053EE56E63C, 0xC8C93882F9475F5F, 0x3A9BF55BA91F81CA, 0xD9A11FBB3D9808E4,
    0x0FD22063EDC29FCA, 0xB3F256D8ACA0B0B9, 0xB03031A8B4516E84, 0x35DD37D5871448AF,
    0xE9F6082B05542E4E, 0xEBFAFA33D7254B59, 0x9255ABB50D532280, 0xB9AB4CE57F2D34F3,
    0x693501D628297551, 0xC62C58F97DD949BF, 0xCD454F8F19C5126A, 0xBBE83F4ECC2BDECB,
    0xDC842B7E2819E230, 0xBA89142E007503B8, 0xA3BC941D0A5061CB, 0xE9F6760E32CD8021,
    0x09C7E552BC76492F, 0x852F54934DA55CC9, 0x8107FCCF064FCF56, 0x098954D51FFF6580,
    0x23B70EDB1955C4BF, 0xC330DE426430F69D, 0x4715ED43E8A45C0A, 0xA8D7E4DAB780A08D,
    0x0572B974F03CE0BB, 0xB57D2E985E1419C7, 0xE8D9ECBE2CF3D73F, 0x2FE4B17170E59750,
    0x11317BA87905E790, 0x7FBF21EC8A1F45EC, 0x1725CABFCB045B00, 0x964E915CD5E2B207,
    0x3E2B8BCBF016D66D, 0xBE7444E39328A0AC, 0xF85B2B4FBCDE44B7, 0x49353FEA39BA63B1,
    0x1DD01AAFCD53486A, 0x1FCA8A92FD719F85, 0xFC7C95D827357AFA, 0x18A6A990C8B35EBD,
    0xCCCB7005C6B9C28D, 0x3BDBB92C43B17F26, 0xAA70B5B4F89695A2, 0xE94C39A54A98307F,
    0xB7A0B174CFF6F36E, 0xD4DBA84729AF48AD, 0x2E18BC1AD9704A68, 0x2DE0966DAF2F8B1C,
    0xB9C11D5B1E43A07E, 0x64972D68DEE33360, 0x94628D38D0C20584, 0xDBC0D2B6AB90A559,
    0xD2733C4335C6A72F, 0x7E75D99D94A70F4D, 0x6CED1983376FA72B, 0x97FCAACBF030BC24,
    0x7B77497B32503B12, 0x8547EDDFB81CCB94, 0x79999CDFF70902CB, 0xCFFE1939438E9B24,
    0x829626E3892D95D7, 0x92FAE24291F2B3F1, 0x63E22C147B9C3403, 0xC678B6D860284A1C,
    0x5873888850659AE7, 0x0981DCD296A8736D, 0x9F65789A6509A440, 0x9FF38FED72E9052F,
    0xE479EE5B9930578C, 0xE7F28ECD2D49EECD, 0x56C074A581EA17FE, 0x5544F7D774B14AEF,
    0x7B3F0195FC6F290F, 0x12153635B2C0CF57, 0x7F5126DBBA5E0CA7, 0x7A76956C3EAFB413,
    0x3D5774A11D31AB39, 0x8A1B083821F40CB4, 0x7B4A38E32537DF62, 0x950113646D1D6E03,
    0x4DA8979A0041E8A9, 0x3BC36E078F7515D7, 0x5D0A12F27AD310D1, 0x7F9D1A2E1EBE1327,
    0xDA3A361B1C5157B1, 0xDCDD7D20903D0C25, 0x36833336D068F707, 0xCE68341F79893389,
    0xAB9090168DD05F34, 0x43954B3252DC25E5, 0xB438C2B67F98E5E9, 0x10DCD78E3851A492,
    0xDBC27AB5447822BF, 0x9B3CDB65F82CA382, 0xB67B7896167B4C84, 0xBFCED1B0048EAC50,
    0xA9119B60369FFEBD, 0x1FFF7AC80904BF45, 0xAC12FB171817EEE7, 0xAF08DA9177DDA93D,
    0x1B0CAB936E65C744, 0xB559EB1D04E5E932, 0xC37B45B3F8D6F2BA, 0xC3A9DC228CAAC9E9,
    0xF3B8B6675A6507FF, 0x9FC477DE4ED681DA, 0x67378D8ECCEF96CB, 0x6DD856D94D259236,
    0xA319CE15B0B4DB31, 0x073973751F12DD5E, 0x8A8E849EB32781A5, 0xE1925C71285279F5,
    0x74C04BF1790C0EFE, 0x4DDA48153C94938A, 0x9D266D6A1CC0542C, 0x7440FB816508C4FE,
    0x13328503DF48229F, 0xD6BF7BAEE43CAC40, 0x4838D65F6EF6748F, 0x1E152328F3318DEA,
    0x8F8419A348F296BF, 0x72C8834A5957B511, 0xD7A023A73260B45C, 0x94EBC8ABCFB56DAE,
    0x9FC10D0F989993E0, 0xDE68A2355B93CAE6, 0xA44CFE79AE538BBE, 0x9D1D84FCCE371425,
    0x51D2B1AB2DDFB636, 0x2FD7E4B9E72CD38C, 0x65CA5B96B7552210, 0xDD69A0D8AB3B546D,
    0x604D51B25FBF70E2, 0x73AA8A564FB7AC9E, 0x1A8C1E992B941148, 0xAAC40A2703D9BEA0,
    0x764DBEAE7FA4F3A6, 0x1E99B96E70A9BE8B, 0x2C5E9DEB57EF4743, 0x3A938FEE32D29981,
    0x26E6DB8FFDF5ADFE, 0x469356C504EC9F9D, 0xC8763C5B08D1908C, 0x3F6C6AF859D80055,
    0x7F7CC39420A3A545, 0x9BFB227EBDF4C5CE, 0x89039D79D6FC5C5C, 0x8FE88B57305E2AB6,
    0xA09E8C8C35AB96DE, 0xFA7E393983325753, 0xD6B6D0ECC617C699, 0xDFEA21EA9E7557E3,
    0xB67C1FA481680AF8, 0xCA1E3785A9E724E5, 0x1CFC8BED0D681639, 0xD18D8549D140CAEA,
    0x4ED0FE7E9DC91335, 0xE4DBF0634473F5D2, 0x1761F93A44D5AEFE, 0x53898E4C3910DA55,
    0x734DE8181F6EC39A, 0x2680B122BAA28D97, 0x298AF231C85BAFAB, 0x7983EED3740847D5,
    0x66C1A2A1A60CD889, 0x9E17E49642A3E4C1, 0xEDB454E7BADC0805, 0x50B704CAB602C329,
    0x4CC317FB9CDDD023, 0x66B4835D9EAFEA22, 0x219B97E26FFC81BD, 0x261E4E4C0A333A9D,
    0x1FE2CCA76517DB90, 0xD7504DFA8816EDBB, 0xB9571FA04DC089C8, 0x1DDC0325259B27DE,
    0xCF3F4688801EB9AA, 0xF4F5D05C10CAB243, 0x38B6525C21A42B0E, 0x36F60E2BA4FA6800,
    0xEB3593803173E0CE, 0x9C4CD6257C5A3603, 0xAF0C317D32ADAA8A, 0x258E5A80C7204C4B,
    0x8B889D624D44885D, 0xF4D14597E660F855, 0xD4347F66EC8941C3, 0xE699ED85B0DFB40D,
    0x2472F6207C2D0484, 0xC2A1E7B5B459AEB5, 0xAB4F6451CC1D45EC, 0x63767572AE3D6174,
    0xA59E0BD101731A28, 0x116D0016CB948F09, 0x2CF9C8CA052F6E9F, 0x0B090A7560A968E3,
    0xABEEDDB2DDE06FF1, 0x58EFC10B06A2068D, 0xC6E57A78FBD986E0, 0x2EAB8CA63CE802D7,
    0x14A195640116F336, 0x7C0828DD624EC390, 0xD74BBE77E6116AC7, 0x804456AF10F5FB53,
    0xEBE9EA2ADF4321C7, 0x03219A39EE587A30, 0x49787FEF17AF9924, 0xA1E9300CD8520548,
    0x5B45E522E4B1B4EF, 0xB49C3B3995091A36, 0xD4490AD526F14431, 0x12A8F216AF9418C2,
    0x001F837CC7350524, 0x1877B51E57A764D5, 0xA2853B80F17F58EE, 0x993E1DE72D36D310,
    0xB3598080CE64A656, 0x252F59CF0D9F04BB, 0xD23C8E176D113600, 0x1BDA0492E7E4586E,
    0x21E0BD5026C619BF, 0x3B097ADAF088F94E, 0x8D14DEDB30BE846E, 0xF95CFFA23AF5F6F4,
    0x3871700761B3F743, 0xCA672B91E9E4FA16, 0x64C8E531BFF53B55, 0x241260ED4AD1E87D,
    0x106C09B972D2E822, 0x7FBA195410E5CA30, 0x7884D9BC6CB569D8, 0x0647DFEDCD894A29,
    0x63573FF03E224774, 0x4FC8E9560F91B123, 0x1DB956E450275779, 0xB8D91274B9E9D4FB,
    0xA2EBEE47E2FBFCE1, 0xD9F1F30CCD97FB09, 0xEFED53D75FD64E6B, 0x2E6D02C36017F67F,
    0xA9AA4D20DB084E9B, 0xB64BE8D8B25396C1, 0x70CB6AF7C2D5BCF0, 0x98F076A4F7A2322E,
    0xBF84470805E69B5F, 0x94C3251F06F90CF3, 0x3E003E616A6591E9, 0xB925A6CD0421AFF3,
    0x61BDD1307C66E300, 0xBF8D5108E27E0D48, 0x240AB57A8B888B20, 0xFC87614BAF287E07,
    0xEF02CDD06FFDB432, 0xA1082C0466DF6C0A, 0x8215E577001332C8, 0xD39BB9C3A48DB6CF,
    0x2738259634305C14, 0x61CF4F94C97DF93D, 0x1B6BACA2AE4E125B, 0x758F450C88572E0B,
    0x959F587D507A8359, 0xB063E962E045F54D, 0x60E8ED72C0DFF5D1, 0x7B64978555326F9F,
    0xFD080D236DA814BA, 0x8C90FD9B083F4558, 0x106F72FE81E2C590, 0x7976033A39F7D952,
    0xA4EC0132764CA04B, 0x733EA705FAE4FA77, 0xB4D8F77BC3E56167, 0x9E21F4F903B33FD9,
    0x9D765E419FB69F6D, 0xD30C088BA61EA5EF, 0x5D94337FBFAF7F5B, 0x1A4E4822EB4D7A59,
    0x6FFE73E81B637FB3, 0xDDF957BC36D8B9CA, 0x64D0E29EEA8838B3, 0x08DD9BDFD96B9F63,
    0x087E79E5A57D1D13, 0xE328E230E3E2B3FB, 0x1C2559E30F0946BE, 0x720BF5F26F4D2EAA,
    0xB0774D261CC609DB, 0x443F64EC5A371195, 0x4112CF68649A260E, 0xD813F2FAB7F5C5CA,
    0x660D3257380841EE, 0x59AC2C7873F910A3, 0xE846963877671A17, 0x93B633ABFA3469F8,
    0xC0C0F5A60EF4CDCF, 0xCAF21ECD4377B28C, 0x57277707199B8175, 0x506C11B9D90E8B1D,
    0xD83CC2687A19255F, 0x4A29C6465A314CD1, 0xED2DF21216235097, 0xB5635C95FF7296E2,
    0x22AF003AB672E811, 0x52E762596BF68235, 0x9AEBA33AC6ECC6B0, 0x944F6DE09134DFB6,
    0x6C47BEC883A7DE39, 0x6AD047C430A12104, 0xA5B1CFDBA0AB4067, 0x7C45D833AFF07862,
    0x5092EF950A16DA0B, 0x9338E69C052B8E7B, 0x455A4B4CFE30E3F5, 0x6B02E63195AD0CF8,
    0x6B17B224BAD6BF27, 0xD1E0CCD25BB9C169, 0xDE0C89A556B9AE70, 0x50065E535A213CF6,
    0x9C1169FA2777B874, 0x78EDEFD694AF1EED, 0x6DC93D9526A50E68, 0xEE97F453F06791ED,
    0x32AB0EDB696703D3, 0x3A6853C7E70757A7, 0x31865CED6120F37D, 0x67FEF95D92607890,
    0x1F2B1D1F15F6DC9C, 0xB69E38A8965C6B65, 0xAA9119FF184CCCF4, 0xF43C732873F24C13,
    0xFB4A3D794A9A80D2, 0x3550C2321FD6109C, 0x371F77E76BB8417E, 0x6BFA9AAE5EC05779,
    0xCD04F3FF001A4778, 0xE3273522064480CA, 0x9F91508BFFCFC14A, 0x049A7F41061A9E60,
    0xFCB6BE43A9F2FE9B, 0x08DE8A1C7797DA9B, 0x8F9887E6078735A1, 0xB5B4071DBFC73A66,
    0x230E343DFBA08D33, 0x43ED7F5A0FAE657D, 0x3A88A0FBBCB05C63, 0x21874B8B4D2DBC4F,
    0x1BDEA12E35F6A8C9, 0x53C065C6C8E63528, 0xE34A1D250E7A8D6B, 0xD6B04D3B7651DD7E,
    0x5E90277E7CB39E2D, 0x2C046F22062DC67D, 0xB10BB459132D0A26, 0x3FA9DDFB67E2F199,
    0x0E09B88E1914F7AF, 0x10E8B35AF3EEAB37, 0x9EEDECA8E272B933, 0xD4C718BC4AE8AE5F,
    0x81536D601170FC20, 0x91B534F885818A06, 0xEC8177F83F900978, 0x190E714FADA5156E,
    0xB592BF39B0364963, 0x89C350C893AE7DC1, 0xAC042E70F8B383F2, 0xB49B52E587A1EE60,
    0xFB152FE3FF26DA89, 0x3E666E6F69AE2C15, 0x3B544EBE544C19F9, 0xE805A1E290CF2456,
    0x24B33C9D7ED25117, 0xE74733427B72F0C1, 0x0A804D18B7097475, 0x57E3306D881EDB4F,
    0x4AE7D6A36EB5DBCB, 0x2D8D5432157064C8, 0xD1E649DE1E7F268B, 0x8A328A1CEDFE552C,
    0x07A3AEC79624C7DA, 0x84547DDC3E203C94, 0x990A98FD5071D263, 0x1A4FF12616EEFC89,
    0xF6F7FD1431714200, 0x30C05B1BA332F41C, 0x8D2636B81555A786, 0x46C9FEB55D120902,
    0xCCEC0A73B49C9921, 0x4E9D2827355FC492, 0x19EBB029435DCB0F, 0x4659D2B743848A2C,
    0x963EF2C96B33BE31, 0x74F85198B05A2E7D, 0x5A0F544DD2B1FB18, 0x03727073C2E134B1,
    0xC7F6AA2DE59AEA61, 0x352787BAA0D7C22F, 0x9853EAB63B5E0B35, 0xABBDCDD7ED5C0860,
    0xCF05DAF5AC8D77B0, 0x49CAD48CEBF4A71E, 0x7A4C10EC2158C4A6, 0xD9E92AA246BF719E,
    0x13AE978D09FE5557, 0x730499AF921549FF, 0x4E4B705B92903BA4, 0xFF577222C14F0A3A,
    0x55B6344CF97AAFAE, 0xB862225B055B6960, 0xCAC09AFBDDD2CDB4, 0xDAF8E9829FE96B5F,
    0xB5FDFC5D3132C498, 0x310CB380DB6F7503, 0xE87FBB46217A360E, 0x2102AE466EBB1148,
    0xF8549E1A3AA5E00D, 0x07A69AFDCC42261A, 0xC4C118BFE78FEAAE, 0xF9F4892ED96BD438,
    0x1AF3DBE25D8F45DA, 0xF5B4B0B0D2DEEEB4, 0x962ACEEFA82E1C84, 0x046E3ECAAF453CE9,
    0xF05D129681949A4C, 0x964781CE734B3C84, 0x9C2ED44081CE5FBD, 0x522E23F3925E319E,
    0x177E00F9FC32F791, 0x2BC60A63A6F3B3F2, 0x222BBFAE61725606, 0x486289DDCC3D6780,
    0x7DC7785B8EFDFC80, 0x8AF38731C02BA980, 0x1FAB64EA29A2DDF7, 0xE4D9429322CD065A,
    0x9DA058C67844F20C, 0x24C0E332B70019B0, 0x233003B5A6CFE6AD, 0xD586BD01C5C217F6,
    0x5E5637885F29BC2B, 0x7EBA726D8C94094B, 0x0A56A5F0BFE39272, 0xD79476A84EE20D06,
    0x9E4C1269BAA4BF37, 0x17EFEE45B0DEE640, 0x1D95B0A5FCF90BC6, 0x93CBE0B699C2585D,
    0x65FA4F227A2B6D79, 0xD5F9E858292504D5, 0xC2B5A03F71471A6F, 0x59300222B4561E00,
    0xCE2F8642CA0712DC, 0x7CA9723FBB2E8988, 0x2785338347F2BA08, 0xC61BB3A141E50E8C,
    0x150F361DAB9DEC26, 0x9F6A419D382595F4, 0x64A53DC924FE7AC9, 0x142DE49FFF7A7C3D,
    0x0C335248857FA9E7, 0x0A9C32D5EAE45305, 0xE6C42178C4BBB92E, 0x71F1CE2490D20B07,
    0xF1BCC3D275AFE51A, 0xE728E8C83C334074, 0x96FBF83A12884624, 0x81A1549FD6573DA5,
    0x5FA7867CAF35E149, 0x56986E2EF3ED091B, 0x917F1DD5F8886C61, 0xD20D8C88C8FFE65F,
    0x31D71DCE64B2C310, 0xF165B587DF898190, 0xA57E6339DD2CF3A0, 0x1EF6E6DBB1961EC9,
    0x70CC73D90BC26E24, 0xE21A6B35DF0C3AD7, 0x003A93D8B2806962, 0x1C99DED33CB890A1,
    0xCF3145DE0ADD4289, 0xD0E4427A5514FB72, 0x77C621CC9FB3A483, 0x67A34DAC4356550B,
    0xF8D626AAAF278509,
};

static int evaluateRaw(const Board& b){
    if (insufficientMaterial(b)) return 0;   // K vs K, K+minor vs K: dead draw
    if (NNUE::enabled) {                     // neural-network evaluation (incremental accumulators)
        int v = NNUE::evaluateIncremental(b);
        return v > 15000 ? 15000 : (v < -15000 ? -15000 : v);   // keep far away from mate/TB scores
    }
    int mg[2] = {0,0}, eg[2] = {0,0};
    int gamePhase = 0;
    for (int sq=0; sq<64; sq++){
        int pc = b.mailbox[sq];
        if (pc==EMPTY) continue;
        int col = colorOf(pc), typ = typeOf(pc);
        int idx = (col==WHITE) ? (sq ^ 56) : sq;
        mg[col] += mg_value[typ] + PESTO_MG[typ][idx];
        eg[col] += eg_value[typ] + PESTO_EG[typ][idx];
        gamePhase += phaseInc[typ];
    }

    for (int col=0; col<2; col++){
        int opp = 1-col;
        Bitboard ownPawns = b.pieceBB[makePiece(col,PT_PAWN)];
        Bitboard oppPawns = b.pieceBB[makePiece(opp,PT_PAWN)];
        Bitboard ownOcc = b.colorBB[col];
        Bitboard occ = b.allBB;

        if (popcount(b.pieceBB[makePiece(col,PT_BISHOP)]) >= 2) { mg[col]+=30; eg[col]+=40; }

        for (int f=0; f<8; f++){
            int cnt = popcount(ownPawns & FILE_MASKS[f]);
            if (cnt>1) { mg[col]-=12*(cnt-1); eg[col]-=20*(cnt-1); }
        }
        Bitboard bp = ownPawns;
        while (bp) {
            int s = pop_lsb(bp);
            int f = fileOf(s), r = rankOf(s);
            if ((ADJ_FILE_MASKS[f] & ownPawns)==0) { mg[col]-=10; eg[col]-=15; }
            bool supported = (PAWN_ATT[opp][s] & ownPawns) != 0;     // defended by one of our pawns
            if (supported) { mg[col]+=5; eg[col]+=7; }
            Bitboard passMask = (col==WHITE) ? WHITE_PASSED_MASK[s] : BLACK_PASSED_MASK[s];
            if ((passMask & oppPawns)==0) {
                int rr = (col==WHITE) ? r : 7-r;
                static const int pbMg[8] = {0,5,10,15,30,50,80,0};
                static const int pbEg[8] = {0,10,20,35,55,90,140,0};
                mg[col]+=pbMg[rr]; eg[col]+=pbEg[rr];
                if (supported) { mg[col]+=5; eg[col]+=15; }          // protected passed pawn
            }
        }

        Bitboard rooks = b.pieceBB[makePiece(col,PT_ROOK)];
        Bitboard rr2 = rooks;
        while (rr2) {
            int s = pop_lsb(rr2); int f=fileOf(s);
            bool ownOnFile = (FILE_MASKS[f]&ownPawns)!=0;
            bool oppOnFile = (FILE_MASKS[f]&oppPawns)!=0;
            if (!ownOnFile && !oppOnFile) { mg[col]+=20; eg[col]+=10; }
            else if (!ownOnFile) { mg[col]+=10; eg[col]+=5; }
            // Rook on the 7th rank, when it pins down the enemy king or attacks pawns
            if (((col==WHITE) ? rankOf(s) : 7-rankOf(s)) == 6) {
                int ek = bsf(b.pieceBB[makePiece(opp,PT_KING)]);
                int ekr = (col==WHITE) ? rankOf(ek) : 7-rankOf(ek);
                if (ekr==7 || (oppPawns & RANK_MASKS[rankOf(s)])) { mg[col]+=15; eg[col]+=25; }
            }
        }

        Bitboard kn = b.pieceBB[makePiece(col,PT_KNIGHT)];
        while (kn) {
            int s=pop_lsb(kn); int m=popcount(KNIGHT_ATT[s]&~ownOcc); mg[col]+=m*3; eg[col]+=m*3;
            // Knight outpost: on the 4th-6th rank, defended by a pawn, and no enemy pawn can ever attack it
            int rrk = (col==WHITE) ? rankOf(s) : 7-rankOf(s);
            if (rrk>=3 && rrk<=5 && (PAWN_ATT[opp][s] & ownPawns)) {
                Bitboard fwd = (col==WHITE) ? WHITE_PASSED_MASK[s] : BLACK_PASSED_MASK[s];
                if ((fwd & ADJ_FILE_MASKS[fileOf(s)] & oppPawns)==0) { mg[col]+=20; eg[col]+=10; }
            }
        }
        Bitboard bi = b.pieceBB[makePiece(col,PT_BISHOP)];
        while (bi) { int s=pop_lsb(bi); int m=popcount(getBishopAttacks(s,occ)&~ownOcc); mg[col]+=m*3; eg[col]+=m*3; }
        Bitboard rk = rooks;
        while (rk) { int s=pop_lsb(rk); int m=popcount(getRookAttacks(s,occ)&~ownOcc); mg[col]+=m*2; eg[col]+=m*3; }
        Bitboard qs = b.pieceBB[makePiece(col,PT_QUEEN)];
        while (qs) { int s=pop_lsb(qs); int m=popcount(getQueenAttacks(s,occ)&~ownOcc); mg[col]+=m; eg[col]+=m*2; }

        int ks = bsf(b.pieceBB[makePiece(col,PT_KING)]);
        int kf = fileOf(ks), kr = rankOf(ks);
        int shield=0;
        int dir = (col==WHITE) ? 1 : -1;
        for (int df=-1; df<=1; df++){
            int ff=kf+df; if (ff<0||ff>7) continue;
            int r1=kr+dir;
            if (r1>=0 && r1<8 && (FILE_MASKS[ff]&RANK_MASKS[r1]&ownPawns)) shield++;
        }
        mg[col]+=shield*8;
    }

    int stm = b.side, opp = 1-stm;
    int mgScore = mg[stm]-mg[opp];
    int egScore = eg[stm]-eg[opp];
    int phase = gamePhase; if (phase>24) phase=24;
    int score = (mgScore*phase + egScore*(24-phase)) / 24;
    score += 10; // tempo bonus
    return score;
}

// Mate drive for bare-king endings.
//
// The network values K+R vs K, K+B+N vs K and K+Q vs K at a flat ~450-570 cp with no preference for
// driving the defender's king anywhere: measured against Stockfish's own evaluation on the same
// network, the two agree to the unit, so this is not a port error. It is a property of the net. A
// material edge like that converts only if the search can see the mate itself, which is 20-30 plies
// away: with this engine's node rate that is out of reach (10 s of search in K+R vs K reached depth
// 22 and still scored +445 cp, while Stockfish reaches depth 35+ in the same position and reports
// mate in 16). The consequence was visible in real games -- a rook up in a bare-king ending, the
// engine shuffles its king until the fifty-move rule, because every move keeps the same flat score.
//
// So the winning side is told two things the network does not say: that a bare king with mating
// material against it is a win rather than "half a rook", and that the way to win it is to drive the
// defender's king to the edge and walk in with its own. Both halves are the classic mop-up term.
// The term is deliberately confined to this one class of position (defender has nothing but a king,
// winner has mating material and no pawns) and capped below nine pawns, so it can steer the
// search in endings the network cannot resolve without distorting any other decision.
static int mateDrive(const Board& b) {
    for (int strong = 0; strong < 2; ++strong) {
        const int weak = strong ^ 1;
        if (b.colorBB[weak] ^ b.pieceBB[6*weak + PT_KING]) continue;          // defender is not a bare king
        if (b.pieceBB[6*strong + PT_PAWN]) continue;                          // a pawn is progress of its own (checked first: it is the common case)
        const int q  = popcount(b.pieceBB[6*strong + PT_QUEEN]);
        const int r  = popcount(b.pieceBB[6*strong + PT_ROOK]);
        const Bitboard bishopsBB = b.pieceBB[6*strong + PT_BISHOP];
        // K+B+N mates and K+B+B mates only with bishops on opposite colours; two same-colour
        // bishops against a bare king are a dead draw (insufficientMaterial), not a win to steer for.
        constexpr Bitboard darkSquares = 0xAA55AA55AA55AA55ULL;
        const bool oppositeBishops = (bishopsBB & darkSquares) != 0 && (bishopsBB & ~darkSquares) != 0;
        const bool enough = q > 0 || r > 0 ||
                            (bishopsBB != 0 && b.pieceBB[6*strong + PT_KNIGHT] != 0) ||
                            (popcount(bishopsBB) >= 2 && oppositeBishops);
        if (!enough) continue;                                               // K+N, K+B, K+N+N: not a forced win
        const int sk = __builtin_ctzll(b.pieceBB[6*strong + PT_KING]);
        const int lk = __builtin_ctzll(b.pieceBB[6*weak   + PT_KING]);
        const int fileD = abs(fileOf(sk) - fileOf(lk)), rankD = abs(rankOf(sk) - rankOf(lk));
        const int edge = min(min(fileOf(lk), 7 - fileOf(lk)), min(rankOf(lk), 7 - rankOf(lk)));  // 0..3
        const int dist = max(fileD, rankD);                                                      // 0..7
        // 500 for "this is a win", then 60 per step towards the edge and 25 per step of king
        // approach: at most 500+180+175. The gradient has to be worth more than the noise between
        // two shuffling moves, or the search keeps every king move equal and never starts.
        const int v = 500 + 60 * (3 - edge) + 25 * (7 - dist);
        return strong == b.side ? v : -v;                                     // side to move's point of view
    }
    return 0;
}

int evaluate(const Board& b) {
    const int v = evaluateRaw(b) + mateDrive(b);
    return v > 15000 ? 15000 : (v < -15000 ? -15000 : v);   // keep far away from mate/TB scores
}

// ============================================================================
// Search
// ============================================================================
const int MATE_VALUE = 32000;
const int MATE_THRESHOLD = 31000;
const int INF_SCORE = 100000;
const int MAXPLY = 128;
const int MAX_SEARCH_DEPTH = 64;

enum { TT_EXACT=0, TT_ALPHA=1, TT_BETA=2 };
struct TTEntry {
    uint64_t key = 0;
    Move best = NO_MOVE;
    int16_t score = 0;
    int8_t depth = -1;
    uint8_t flag = 0;
    uint16_t age = 0;
    uint8_t pv = 0;         // this position has been searched with a full window (Stockfish's ttPv)
    int16_t eval = 32767;   // cached raw static eval of this position (32767 = none)
};
const int EVAL_NONE = 32767;

// Compact 16-bit move encoding for the 16-byte TTEntry (0 = NO_MOVE, since from==to is illegal).
// bits 0..5: from, 6..11: to, 12..13: promo type (N/B/R/Q), 14..15: special (0=normal, 1=promo, 2=ep, 3=castle).
static inline uint16_t packMove(const Move& m) {
    if (m.from < 0 || m.to < 0) return 0;
    uint16_t special = 0, promoBits = 0;
    if (m.flag == PROMOTION || m.flag == PROMO_CAPTURE) {
        special = 1;
        promoBits = (uint16_t)((typeOf(m.promo) - PT_KNIGHT) & 3);
    } else if (m.flag == EP_CAPTURE) {
        special = 2;
    } else if (m.flag == CASTLE_K || m.flag == CASTLE_Q) {
        special = 3;
    }
    return (uint16_t)((m.from & 63) | ((m.to & 63) << 6) | (promoBits << 12) | (special << 14));
}

// Reconstruct full Move (piece, captured, promo, flag) from b.mailbox so callers like LMR's
// ttMove.captured check keep working unchanged. Rejects implausible decodings on hash collisions.
static inline Move unpackMove(uint16_t code, const Board& b) {
    if (!code) return NO_MOVE;
    const int from = code & 63;
    const int to = (code >> 6) & 63;
    const int pc = b.mailbox[from];
    if (pc == EMPTY || colorOf(pc) != b.side) return NO_MOVE;
    const int cap = b.mailbox[to];
    const int promoBits = (code >> 12) & 3;
    const int special = (code >> 14) & 3;
    if (special == 0) {
        if (cap != EMPTY && colorOf(cap) == colorOf(pc)) return NO_MOVE;
        uint8_t flag = QUIET;
        if (cap != EMPTY) flag = CAPTURE;
        else if (typeOf(pc) == PT_PAWN && abs(to - from) == 16) flag = DOUBLE_PUSH;
        return Move{(int8_t)from, (int8_t)to, (int8_t)pc, (int8_t)cap, (int8_t)EMPTY, flag};
    }
    if (special == 1) {
        if (typeOf(pc) != PT_PAWN) return NO_MOVE;
        if (cap != EMPTY && colorOf(cap) == colorOf(pc)) return NO_MOVE;
        const int promo = makePiece(b.side, PT_KNIGHT + promoBits);
        return Move{(int8_t)from, (int8_t)to, (int8_t)pc, (int8_t)cap, (int8_t)promo,
                    (uint8_t)(cap != EMPTY ? PROMO_CAPTURE : PROMOTION)};
    }
    if (special == 2) {
        if (typeOf(pc) != PT_PAWN || cap != EMPTY) return NO_MOVE;
        const int epCap = makePiece(b.side ^ 1, PT_PAWN);
        const int capSq = (b.side == WHITE) ? (to - 8) : (to + 8);
        if (capSq < 0 || capSq >= 64 || b.mailbox[capSq] != epCap) return NO_MOVE;
        return Move{(int8_t)from, (int8_t)to, (int8_t)pc, (int8_t)epCap, (int8_t)EMPTY, EP_CAPTURE};
    }
    if (typeOf(pc) != PT_KING) return NO_MOVE;
    return Move{(int8_t)from, (int8_t)to, (int8_t)pc, (int8_t)EMPTY, (int8_t)EMPTY,
                (uint8_t)(to > from ? CASTLE_K : CASTLE_Q)};
}

// Lockless XOR slot (16 bytes -> 1.5x entries/MB vs 24 B): two lock-free relaxed atomic uint64_t
// words. keyXor stores key ^ data; a torn read from a racing writer fails the XOR check and misses.
// data layout: move16 [0..15], score [16..31], eval [32..47], depth [48..55], flag [56..57],
//              pv [58], age [59..63] (5-bit generation mod 32).
struct RawTTEntry {
    std::atomic<uint64_t> keyXor{0};
    std::atomic<uint64_t> data{0};
};
constexpr int TT_BUCKET = 2;
struct alignas(32) RawTTBucket {
    RawTTEntry e[TT_BUCKET];
};
static_assert(sizeof(RawTTEntry) == 16, "RawTTEntry must stay 16 bytes");
static_assert(sizeof(RawTTBucket) == 32, "RawTTBucket must stay 32 bytes (2 per cache line)");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "lockless TT requires lock-free uint64_t atomics");

static inline uint64_t ttPack(uint16_t move16, int16_t score, int16_t eval, int8_t depth, uint8_t flag, uint8_t pv, uint8_t age) {
    return (uint64_t)move16
         | ((uint64_t)(uint16_t)score << 16)
         | ((uint64_t)(uint16_t)eval << 32)
         | ((uint64_t)(uint8_t)depth << 48)
         | ((uint64_t)(flag & 3) << 56)
         | ((uint64_t)(pv ? 1 : 0) << 58)
         | ((uint64_t)(age & 31) << 59);
}
static inline TTEntry ttUnpack(uint64_t key, uint64_t data, const Board* b) {
    TTEntry e;
    e.key = key;
    const uint16_t move16 = (uint16_t)(data & 0xFFFF);
    e.best = b ? unpackMove(move16, *b) : NO_MOVE;
    e.score = (int16_t)(uint16_t)((data >> 16) & 0xFFFF);
    e.eval = (int16_t)(uint16_t)((data >> 32) & 0xFFFF);
    e.depth = (int8_t)(uint8_t)((data >> 48) & 0xFF);
    e.flag = (uint8_t)((data >> 56) & 3);
    e.pv = (uint8_t)((data >> 58) & 1);
    e.age = (uint16_t)((data >> 59) & 31);
    return e;
}

const size_t TT_DEFAULT_MB = 128;   // default size; the UCI 'Hash' option can change it. Sized for
                                    // interactive play on one engine (ttEnsure() still caps it to a
                                    // quarter of MemAvailable); match scripts set Hash explicitly.
std::unique_ptr<RawTTBucket[]> TT;
size_t ttBuckets = 0;
size_t ttSize = 0;                  // ttBuckets * TT_BUCKET entries
uint16_t searchAge = 0;
static inline uint8_t ttCurAge() { return (uint8_t)(searchAge & 31); }
// Approximate count of slots holding an entry of the current generation (UCI 'hashfull'). Exact
// single-threaded; benignly approximate under lockless concurrent stores.
std::atomic<uint32_t> ttFilled{0};
inline void ttResetFill() { ttFilled.store(0, std::memory_order_relaxed); }
inline void ttClear() {
    for (size_t i = 0; i < ttBuckets; ++i) {
        for (int l = 0; l < TT_BUCKET; ++l) {
            TT[i].e[l].keyXor.store(0, std::memory_order_relaxed);
            TT[i].e[l].data.store(0, std::memory_order_relaxed);
        }
    }
    ttResetFill();
}

// Bucket for a key: top bits of a 64x64->128 bit product, i.e. the key scaled to [0, ttBuckets).
// Each bucket is 32 bytes aligned to 32 bytes, so a pair never straddles a cache line and one
// prefetch fetches both entries.
static inline size_t ttBucketIndex(uint64_t key) {
#if defined(__SIZEOF_INT128__)
    return (size_t)(((unsigned __int128)key * (unsigned __int128)ttBuckets) >> 64);
#else
    return (size_t)(key & (ttBuckets - 1));
#endif
}

// ---- how much memory the machine can actually spare -----------------------------------------------
// Android does not fail a large allocation the way a desktop does: the pages are handed out, and the
// low-memory killer then kills every app on the device as soon as the search touches them (a Hash of
// 4096 on a 3 GB tablet does exactly that, twice). So where the kernel publishes MemAvailable -- the
// amount it can give out without swapping -- the requested Hash is clamped to a fraction of it.
//
// A quarter of MemAvailable: that number already counts reclaimable page cache, so it is an
// optimistic figure, and the table is touched in a search pattern that keeps little of it hot. A
// quarter leaves three quarters for the kernel, the other apps on the device, the network file and
// the search stacks, while still permitting 300-450 MB on a 3 GB tablet -- over twice the
// 128 MB default, and far more than a Threads 1-2 search can use. CHESS_MEMINFO points the reader at
// another path, which is how the clamp is tested without a tablet.
const int HASH_CAP_DIVISOR = 4;
static const char* meminfoPath() {
    const char* p = getenv("CHESS_MEMINFO");
    return (p && *p) ? p : "/proc/meminfo";
}
// MemAvailable in MB, or -1 where there is no such number (non-Linux, unreadable file, no entry).
static long long memAvailableMB() {
    ifstream f(meminfoPath());
    if (!f) return -1;
    string line;
    while (getline(f, line)) {
        if (line.compare(0, 13, "MemAvailable:") == 0) {          // "MemAvailable:   1234567 kB"
            long long kb = atoll(line.c_str() + 13);
            if (kb > 0) return kb / 1024;
        }
    }
    return -1;
}
// The largest Hash this machine should be handed, in MB; 0 means "no opinion, do not cap".
static int hashCapMB(long long availableMB) {
    if (availableMB <= 0) return 0;
    long long cap = availableMB / HASH_CAP_DIVISOR;
    if (cap < 1) cap = 1;
    return (int)cap;
}

void ttResize(size_t mb) {
    size_t buckets = (mb * 1024ULL * 1024ULL) / sizeof(RawTTBucket);
    if (buckets < 512) buckets = 512;
#if !defined(__SIZEOF_INT128__)
    size_t pow2 = 1;
    while (pow2 * 2 <= buckets) pow2 *= 2;
    buckets = pow2;
#endif
    TT.reset(new RawTTBucket[buckets]());   // value-initialized: keyXor/data == 0 means "empty"
    ttBuckets = buckets;
    ttSize = buckets * TT_BUCKET;
    searchAge = 0;
    ttResetFill();
}
// Rounded to the nearest MB: the table is an exact number of buckets, so truncating would report
// 0 MB for a one-megabyte table -- the same "Hash 1 shows 0" symptom the exact sizing removed.
inline int ttSizeMB() { return (int)((ttBuckets * sizeof(RawTTBucket) + (1ULL << 19)) >> 20); }
// Entry points other than main() (and any harness including this file) get the default size lazily.
inline void ttEnsure() {
    if (ttSize) return;
    size_t mb = TT_DEFAULT_MB;
    const long long available = memAvailableMB();       // the default is small, but it too must fit
    const int cap = hashCapMB(available);
    if (cap > 0 && (long long)mb > cap) {
        static bool told = false;
        if (!told) {
            told = true;
            cout << "info string Hash capped to " << cap << " MB (requested " << mb
                 << " MB, available " << available << " MB)" << endl;
        }
        mb = (size_t)cap;
    }
    ttResize(mb);
}

// What a stored entry depends on: repetition hashes must not include the rule-50 clock, and the
// score hardly does either.  Every node already knows its own clock, and a 50-move draw is detected
// in the search before (and independently of) any probe, so the counter is not needed to get the
// result right: it only matters for a bound that was computed at a counter so close to 100 that the
// draw could have fired inside the subtree.  Keeping the counter in the key for those last plies
// makes that region exact, and everywhere else a cache hit saves a subtree whose score it reproduces
// almost exactly.  Stockfish draws the same line at 0 rather than 90; the price of the finer key is
// real, because it splits one position over up to 100 slots and the table is small (measured on
// bench 15: 11.47M nodes with the counter in the key, 10.13M without).
inline uint64_t ttKey(const Board& b) {
    const int clock = b.halfmoveClock;
    return clock >= 90 ? b.hash ^ zRule50[min(100, max(0, clock))] : b.hash;
}
// Return a snapshot: a lock cannot protect a pointer after the probe returns.
// The stripe is derived from the slot (not the tag), so collisions share a lock.
// Options and table allocation only change while all search workers are idle.
const int MAX_THREADS = 8;
const int DEFAULT_THREADS = 2;      // interactive-play default (one engine at a time); match scripts
                                    // set Threads explicitly, and benchMain() pins its own searches
                                    // to one thread so its node count stays a deterministic fingerprint
int searchThreads = DEFAULT_THREADS;
inline TTEntry probeTT(uint64_t key, const Board* b = nullptr) {
    Sf19Profile::Scope<Sf19Profile::TtProbes> profile;
    if (!key) return TTEntry{};
    const RawTTBucket& bucket = TT[ttBucketIndex(key)];
    for (int lane = TT_BUCKET - 1; lane >= 0; --lane) {
        const RawTTEntry& s = bucket.e[lane];
        const uint64_t k = s.keyXor.load(std::memory_order_relaxed);
        const uint64_t d = s.data.load(std::memory_order_relaxed);
        if ((k ^ d) == key) return ttUnpack(key, d, b);
    }
    return TTEntry{};
}
// Start loading the child's TT bucket (32 bytes, one cache line) while legality/check tests run.
inline void prefetchTT(uint64_t key){
    __builtin_prefetch(&TT[ttBucketIndex(key)]);
}

inline void storeTT(uint64_t key, int depth, int score, int flag, Move best, int eval = EVAL_NONE, int pv = 0){
    if (!key) return;
    RawTTEntry* bucket = TT[ttBucketIndex(key)].e;
    uint64_t oldKey[2], oldData[2];
    for (int l = 0; l < TT_BUCKET; ++l) {
        const uint64_t k = bucket[l].keyXor.load(std::memory_order_relaxed);
        oldData[l] = bucket[l].data.load(std::memory_order_relaxed);
        oldKey[l] = k ^ oldData[l];
    }
    const uint8_t curAge = ttCurAge();
    // Which of the two entries: the one already holding this position, else an empty one, else the
    // one from an older search, else the shallower of the two (on a tie, the second).
    int lane;
    if (oldKey[0] == key) lane = 0;
    else if (oldKey[1] == key) lane = 1;
    else if (oldKey[0] == 0) lane = 0;
    else if (oldKey[1] == 0) lane = 1;
    else {
        const uint8_t age0 = (uint8_t)((oldData[0] >> 59) & 31);
        const uint8_t age1 = (uint8_t)((oldData[1] >> 59) & 31);
        const bool stale0 = age0 != curAge, stale1 = age1 != curAge;
        if (stale0 != stale1) lane = stale0 ? 0 : 1;
        else {
            const int8_t dep0 = (int8_t)(uint8_t)((oldData[0] >> 48) & 0xFF);
            const int8_t dep1 = (int8_t)(uint8_t)((oldData[1] >> 48) & 0xFF);
            lane = dep0 < dep1 ? 0 : 1;
        }
    }
    const uint8_t oldAge = (uint8_t)((oldData[lane] >> 59) & 31);
    const int8_t oldDepth = (int8_t)(uint8_t)((oldData[lane] >> 48) & 0xFF);
    // Replace empty / stale (older search) entries, or entries that are not deeper.
    const bool wasCurrent = oldKey[lane] != 0 && oldAge == curAge;
    if (!wasCurrent || depth >= oldDepth) {
        if (!wasCurrent) ttFilled.fetch_add(1, std::memory_order_relaxed);
        const bool samePos = (oldKey[lane] == key);
        const uint16_t oldMove16 = samePos ? (uint16_t)(oldData[lane] & 0xFFFF) : 0;
        const int16_t oldEval = samePos ? (int16_t)(uint16_t)((oldData[lane] >> 32) & 0xFFFF) : (int16_t)EVAL_NONE;
        const uint8_t oldPv = samePos ? (uint8_t)((oldData[lane] >> 58) & 1) : 0;
        const uint16_t newMove16 = (best.from != -1) ? packMove(best) : oldMove16;
        const int16_t newEval = (eval != EVAL_NONE) ? (int16_t)(eval > 32767 ? 32767 : eval < -32768 ? -32768 : eval) : oldEval;
        const uint8_t newPv = (pv || !samePos) ? (uint8_t)(pv ? 1 : 0) : oldPv;
        const int8_t newDepth = (int8_t)(depth > 127 ? 127 : depth);
        const int16_t newScore = (int16_t)(score > 32767 ? 32767 : score < -32768 ? -32768 : score);
        const uint64_t newData = ttPack(newMove16, newScore, newEval, newDepth, (uint8_t)flag, newPv, curAge);
        bucket[lane].data.store(newData, std::memory_order_relaxed);
        bucket[lane].keyXor.store(key ^ newData, std::memory_order_relaxed);
    }
}

inline int scoreToTT(int score,int ply){ if (score>=MATE_THRESHOLD) return score+ply; if (score<=-MATE_THRESHOLD) return score-ply; return score; }
inline int scoreFromTT(int score,int ply){ if (score>=MATE_THRESHOLD) return score-ply; if (score<=-MATE_THRESHOLD) return score+ply; return score; }

// Everything from here down to `undoStack` is mutable state of one search: it is thread_local so
// that a helper thread (UCI 'Threads') can run its own search without a lock. The transposition
// table is the only state the threads share.
thread_local Move killers[MAXPLY][2];
thread_local int evalStack[MAXPLY+4];
thread_local Move rootBestMove = NO_MOVE;       // best root move found so far in the current iteration (completed searches only)
thread_local bool rootBestValid = false;
thread_local int nmpMinPly = 0;
thread_local Move moveStack[MAXPLY+4];          // move played at each ply of the current line (NO_MOVE after a null move)
thread_local Move counterMoves[12][64];         // best quiet reply to the previous move, indexed by [piece][to] of that move
thread_local int history[12][64];
// Continuation history: how good a quiet move [piece][to] is as a reply to the previous move [prevPiece][prevTo].
thread_local int16_t contHist[12][64][12][64];
// Follow-up continuation history: same idea, but keyed on OUR previous move (two plies back).
thread_local int16_t contHist2[12][64][12][64];

// Correction history: running average of (search score - static eval), keyed by side to move and pawn structure.
// Added to the static eval inside the search (the eval function itself is untouched).
const int CORR_SIZE = 16384, CORR_GRAIN = 256, CORR_MAX = 48 * 256;
thread_local int16_t corrHist[2][CORR_SIZE];
inline int corrIndex(const Board& b){
    uint64_t h = b.pieceBB[WP] * 0x9E3779B97F4A7C15ULL ^ (b.pieceBB[BP] * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL);
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 32;
    return (int)(h & (CORR_SIZE-1));
}
// Capture history: how good a capture [movingPiece][to][capturedType] has been (ordering only).
thread_local int16_t capHist[12][64][6];
// Move excluded from the search at a given ply (singular-extension verification search).
thread_local Move excludedMove[MAXPLY+4];
// Scratch space for ProbCut (global per-ply, so it costs no stack in the recursion).
thread_local MoveList pcLists[MAXPLY+4];
thread_local Undo pcUndo[MAXPLY+4];
// Per-ply Undo storage for the two recursive search functions. An Undo holds a full copy of the
// NNUE accumulators (6.4 KB), so keeping one on every stack frame costs ~1.3 MB at MAXPLY and can
// overflow a 1 MB thread stack (the Windows default). Indexing by ply instead makes the frames
// small; same-ply re-entry (razoring, the singular verification search) is safe because both
// happen before the move loop that owns this slot at that ply.
thread_local Undo undoStack[MAXPLY+4];

inline void updateCapHist(const Move& m, int depth, bool good) {
    int bonus = depth * depth;
    if (bonus > 400) bonus = 400;
    int16_t& e = capHist[(int)m.piece][(int)m.to][typeOf(m.captured)];
    int h = e;
    if (good) h += bonus - (h * bonus) / 16384;
    else      h -= bonus + (h * bonus) / 16384;
    if (h >  16000) h =  16000;
    if (h < -16000) h = -16000;
    e = (int16_t)h;
}

inline void updateContHist(int16_t (*ch)[64], int piece, int to, int depth, bool good) {
    if (!ch) return;
    int bonus = depth * depth;
    if (bonus > 400) bonus = 400;
    int h = ch[piece][to];
    if (good) h += bonus - (h * bonus) / 32768;
    else      h -= bonus + (h * bonus) / 32768;
    if (h >  30000) h =  30000;
    if (h < -30000) h = -30000;
    ch[piece][to] = (int16_t)h;
}

void updateHistory(int piece, int to, int depth, bool good) {
    int bonus = depth * depth;
    if (bonus > 400) bonus = 400;
    // Gravity-style update: +bonus for the quiet move that caused the cutoff,
    // -bonus for the quiet moves tried before it that failed to cut off.
    if (good) history[piece][to] += bonus - (history[piece][to] * bonus) / 32768;
    else      history[piece][to] -= bonus + (history[piece][to] * bonus) / 32768;
}

// ---------------------------------------------------------------------------
// Static Exchange Evaluation: true if the capture sequence on m.to started by m
// gains at least `threshold` centipawns (pins are ignored, as in the usual swap algorithm).
// ---------------------------------------------------------------------------
inline Bitboard attackersTo(const Board& b, int sq, Bitboard occ){
    Sf19Profile::Scope<Sf19Profile::AttackDetection> profile;
    return (PAWN_ATT[BLACK][sq] & b.pieceBB[WP]) | (PAWN_ATT[WHITE][sq] & b.pieceBB[BP])
         | (KNIGHT_ATT[sq] & (b.pieceBB[WN]|b.pieceBB[BN]))
         | (KING_ATT[sq]   & (b.pieceBB[WK]|b.pieceBB[BK]))
         | (getBishopAttacks(sq,occ) & (b.pieceBB[WB]|b.pieceBB[BB]|b.pieceBB[WQ]|b.pieceBB[BQ]))
         | (getRookAttacks(sq,occ)   & (b.pieceBB[WR]|b.pieceBB[BR]|b.pieceBB[WQ]|b.pieceBB[BQ]));
}

bool seeGE(const Board& b, const Move& m, int threshold){
    Sf19Profile::Scope<Sf19Profile::See> profile;
    if (m.flag==CASTLE_K || m.flag==CASTLE_Q) return 0 >= threshold;
    if (m.flag==PROMOTION || m.flag==PROMO_CAPTURE) return true;   // never prune/demote promotions
    int to = m.to, from = m.from;
    int swap = (m.captured!=EMPTY ? baseValue[typeOf(m.captured)] : 0) - threshold;
    if (swap < 0) return false;
    swap = baseValue[typeOf(m.piece)] - swap;
    if (swap <= 0) return true;

    Bitboard occ = b.allBB ^ sqBB(from) ^ sqBB(to);
    if (m.flag==EP_CAPTURE) occ ^= sqBB(colorOf(m.piece)==WHITE ? to-8 : to+8);
    int stm = colorOf(m.piece);
    Bitboard attackers = attackersTo(b, to, occ);
    Bitboard bishopsQueens = b.pieceBB[WB]|b.pieceBB[BB]|b.pieceBB[WQ]|b.pieceBB[BQ];
    Bitboard rooksQueens   = b.pieceBB[WR]|b.pieceBB[BR]|b.pieceBB[WQ]|b.pieceBB[BQ];
    int res = 1;

    while (true) {
        stm ^= 1;
        attackers &= occ;
        Bitboard stmAtt = attackers & b.colorBB[stm];
        if (!stmAtt) break;
        res ^= 1;

        Bitboard bb;
        if ((bb = stmAtt & b.pieceBB[makePiece(stm,PT_PAWN)])) {
            if ((swap = baseValue[PT_PAWN] - swap) < res) break;
            occ ^= bb & (~bb + 1);
            attackers |= getBishopAttacks(to, occ) & bishopsQueens;
        } else if ((bb = stmAtt & b.pieceBB[makePiece(stm,PT_KNIGHT)])) {
            if ((swap = baseValue[PT_KNIGHT] - swap) < res) break;
            occ ^= bb & (~bb + 1);
        } else if ((bb = stmAtt & b.pieceBB[makePiece(stm,PT_BISHOP)])) {
            if ((swap = baseValue[PT_BISHOP] - swap) < res) break;
            occ ^= bb & (~bb + 1);
            attackers |= getBishopAttacks(to, occ) & bishopsQueens;
        } else if ((bb = stmAtt & b.pieceBB[makePiece(stm,PT_ROOK)])) {
            if ((swap = baseValue[PT_ROOK] - swap) < res) break;
            occ ^= bb & (~bb + 1);
            attackers |= getRookAttacks(to, occ) & rooksQueens;
        } else if ((bb = stmAtt & b.pieceBB[makePiece(stm,PT_QUEEN)])) {
            if ((swap = baseValue[PT_QUEEN] - swap) < res) break;
            occ ^= bb & (~bb + 1);
            attackers |= (getBishopAttacks(to, occ) & bishopsQueens) | (getRookAttacks(to, occ) & rooksQueens);
        } else {
            // King captures: only legal if the other side has no remaining attacker
            return (attackers & b.colorBB[stm^1]) ? (res ^ 1) : res;
        }
    }
    return res != 0;
}

// Lazy, stable move picker: avoids sorting the tail on cutoffs and defers seeGE(0) on non-promo
// captures until they actually reach the front of the queue. Preserves exact tie-breaking order of
// the original stable insertion sort (strict '>' pick + stable shift-extract) and caches seeState
// (0 = unknown, 1 = SEE>=0, 2 = SEE<0, 3 = deferred capture awaiting lazy SEE>=0).
struct MovePicker {
    const Board& b;
    MoveList& list;
    int scores[MAX_MOVES];
    uint8_t seeState[MAX_MOVES];
    int idx = 0;

    MovePicker(const Board& board, MoveList& ml, Move ttMove, Move counter,
               int16_t (*ch)[64], int ply, int16_t (*ch2)[64] = nullptr) : b(board), list(ml) {
        for (int i = 0; i < list.count; ++i) {
            const Move& m = list.moves[i];
            seeState[i] = 0;
            if (m == ttMove) scores[i] = 2000000;
            else if (m.flag == PROMOTION || m.flag == PROMO_CAPTURE) scores[i] = 900000 + baseValue[typeOf(m.promo)];
            else if (m.captured != EMPTY) {
                int mvvlva = baseValue[typeOf(m.captured)] * 16 - baseValue[typeOf(m.piece)];
                int chScore = capHist[(int)m.piece][(int)m.to][typeOf(m.captured)] / 16;
                scores[i] = 1000000 + mvvlva + chScore;
                seeState[i] = 3; // verified lazily only if this capture becomes the top candidate
            }
            else if (m == killers[ply][0]) scores[i] = 800000;
            else if (m == killers[ply][1]) scores[i] = 790000;
            else if (counter.from != -1 && m == counter) scores[i] = 780000;
            else scores[i] = history[m.piece][(int)m.to] + (ch ? ch[m.piece][(int)m.to] : 0) + (ch2 ? ch2[m.piece][(int)m.to] : 0);
        }
    }

    inline Move next(uint8_t& outSee) {
        while (idx < list.count) {
            int best = idx, bestScore = scores[idx];
            for (int j = idx + 1; j < list.count; ++j)
                if (scores[j] > bestScore) { bestScore = scores[j]; best = j; }
            if (seeState[best] == 3) {
                if (seeGE(b, list.moves[best], 0)) {
                    seeState[best] = 1;
                } else {
                    seeState[best] = 2;
                    scores[best] -= 1200000;
                    continue;
                }
            }
            Move mv = list.moves[best];
            int sc = scores[best];
            uint8_t ss = seeState[best];
            if (best != idx) {
                for (int j = best; j > idx; --j) {
                    list.moves[j] = list.moves[j - 1];
                    scores[j] = scores[j - 1];
                    seeState[j] = seeState[j - 1];
                }
                list.moves[idx] = mv;
                scores[idx] = sc;
                seeState[idx] = ss;
            }
            outSee = ss;
            ++idx;
            return mv;
        }
        return NO_MOVE;
    }
};

#ifdef USE_SYZYGY
// ---------------------------------------------------------------------------
// Syzygy tablebase glue (compiled only with -DUSE_SYZYGY)
// ---------------------------------------------------------------------------
static int tbLargest = 0, tbLimit = 5, tbDepth = 1;
static bool tbRule50 = true;
static atomic<uint64_t> tbHits{0};
static constexpr int TB_WIN_SCORE = 20000; // outside NNUE range, not a mate distance

static inline bool tbUsable(const Board& b) {
    return tbLargest && tbLimit && !b.castleRights && popcount(b.allBB) <= min(tbLargest, tbLimit);
}

// Fathom scans each directory, not its subdirectories. Never pass empty
// components (e.g. a trailing separator) to its path-list parser.
static string tbSetPath(const string& value) {
#ifdef _WIN32
    const char separator = ';';
#else
    const char separator = ':';
#endif
    string paths, part;
    istringstream input(value);
    while (getline(input, part, separator)) {
        if (part.empty() || part == "<empty>") continue;
        if (!paths.empty()) paths += separator;
        paths += part;
    }
    tbLargest = tb_init(paths.c_str()) ? (int)TB_LARGEST : 0;
    if (paths.empty()) return "Syzygy disabled";
    if (!tbLargest) return "Syzygy: no usable WDL tables found; using normal search";
    return "Syzygy: detected up to " + to_string(tbLargest) + " pieces";
}

static int tbScore(unsigned wdl) {
    if (wdl == TB_WIN || (!tbRule50 && wdl == TB_CURSED_WIN)) return TB_WIN_SCORE;
    if (wdl == TB_LOSS || (!tbRule50 && wdl == TB_BLESSED_LOSS)) return -TB_WIN_SCORE;
    return 0;
}

static inline unsigned tbEpSquare(const Board& b){ return hasLegalEnPassant(b) ? (unsigned)b.epSquare : 0u; }

// WDL assumes a fresh clock. Never pass a spurious en passant target.
static inline unsigned tbProbeWDL(const Board& b){
    return tb_probe_wdl(b.colorBB[WHITE], b.colorBB[BLACK],
        b.pieceBB[WK]|b.pieceBB[BK], b.pieceBB[WQ]|b.pieceBB[BQ], b.pieceBB[WR]|b.pieceBB[BR],
        b.pieceBB[WB]|b.pieceBB[BB], b.pieceBB[WN]|b.pieceBB[BN], b.pieceBB[WP]|b.pieceBB[BP],
        0, 0, tbEpSquare(b), b.side == WHITE);
}

// Only this thread-safe WDL API is called inside the parallel search.
static bool tbSearch(Board& b, int depth, int ply, bool inCheck, int& score) {
    if (!tbLargest || !ply || depth < tbDepth || (tbRule50 && b.halfmoveClock != 0)
        || !tbUsable(b)) return false;
    if (inCheck && !hasLegalMove(b)) {
        score = -MATE_VALUE + ply;
        return true;
    }
    // Cache under a rule-50-isolated key. ttKey() only differentiates the halfmove clock from
    // 90 plies on, so storing under ttKey() would reuse a clock-0 TB verdict at any later clock
    // < 90, where the 50-move deadline may already have made the win unattainable. With tbRule50
    // on, tbSearch only runs at clock 0, so a dedicated key isolates the cache to that case.
    const uint64_t tbKey = tbRule50 ? (b.hash ^ zRule50[0]) : ttKey(b);
    if (tbRule50) {
        const TTEntry cached = probeTT(tbKey);
        if (cached.key == tbKey && cached.flag == TT_EXACT) { score = scoreFromTT(cached.score, ply); return true; }
    }
    unsigned wdl = tbProbeWDL(b);
    if (wdl == TB_RESULT_FAILED) return false;
    tbHits.fetch_add(1, memory_order_relaxed);
    score = tbScore(wdl);
    // WDL is independent of root ply. Never invent a mate distance here.
    storeTT(tbKey, MAX_SEARCH_DEPTH, scoreToTT(score, ply), TT_EXACT, NO_MOVE);
    return true;
}
#else
static inline bool tbUsable(const Board&) { return false; }
#endif

inline bool hasNonPawnMaterial(const Board& b, int side){
    return (b.pieceBB[makePiece(side,PT_KNIGHT)] | b.pieceBB[makePiece(side,PT_BISHOP)] |
            b.pieceBB[makePiece(side,PT_ROOK)] | b.pieceBB[makePiece(side,PT_QUEEN)]) != 0;
}

// Each worker is the sole writer of its cache-line-separated counter.
thread_local int threadId = 0;
struct alignas(64) NodeCounter { atomic<uint64_t> count{0}; };
NodeCounter published[MAX_THREADS];
atomic<uint64_t> budgetUsed{0};
thread_local uint64_t nodeCount = 0;
thread_local int selDepth = 0;                        // deepest ply reached in the current iteration (UCI 'seldepth')
uint64_t nodeLimit = 0;
thread_local size_t repetitionFloor = 0;   // per search: a null move raises it
size_t rootHistorySize = 0;
vector<Move> rootSearchMoves;
bool restrictRootMoves = false;
bool bypassBook = false;
std::atomic<bool> stopFlag{false};
std::atomic<bool> ponderFlag{false};
bool uciMode = false;
long long timeLimitMs = 1000;           // soft limit (planned time for this move)
long long hardLimitMs = 1000;           // hard limit: the search is stopped even in the middle of an iteration
long long nextHardLimitMs = 0;          // set by 'go' for clock games; 0 = hard limit equals the soft limit
bool nextSoftScaling = false;           // set by 'go' for clock games: scale the soft limit by best-move stability
thread_local int curRootDepth = 0;                   // depth of the iteration being searched (bounds double extensions)
std::atomic<long long> searchStartTimeMs{0};
thread_local vector<uint64_t> positionHistory;   // per search (pushed and popped at every node)
vector<uint64_t> rootPositionHistory;            // the game line, for a helper thread to start from

inline bool countNode() {
    if (nodeLimit && searchThreads > 1) {
        // Reserve globally only for bounded SMP searches, not on the normal hot path.
        uint64_t n = budgetUsed.load(memory_order_relaxed);
        do {
            if (n >= nodeLimit) { stopFlag = true; return false; }
        } while (!budgetUsed.compare_exchange_weak(n, n+1, memory_order_relaxed));
    }
    ++nodeCount;
    if (searchThreads > 1) published[threadId].count.store(nodeCount, memory_order_relaxed);
    if (nodeLimit && nodeCount >= nodeLimit) { stopFlag = true; return false; }
    return true;
}

inline void checkTime(){
    if (stopFlag) return;
    if (ponderFlag) return;
    auto now = chrono::steady_clock::now();
    long long elapsed = chrono::duration_cast<chrono::milliseconds>(now.time_since_epoch()).count() - searchStartTimeMs.load();
    if (elapsed >= hardLimitMs) stopFlag = true;
}

bool isRepetition(const Board& b){
    int limit = b.halfmoveClock;
    int sz = (int)positionHistory.size();
    int gameMatches = 0;
    // A repetition must have the same side to move as this position, and the side to move
    // alternates every ply, so only entries stepping by 2 from sz-3 (the newest entry with
    // this side to move) can match. Skipping the rest halves the scan; the matches found
    // are exactly the same (verified exhaustively over history/floor/root/limit combos).
    for (int i=sz-3; i >= (int)repetitionFloor && i>=sz-1-limit; i-=2) {
        if (positionHistory[i] != b.hash) continue;
        // A cycle wholly after the root in the search tree can be cut at its first repeat.
        // Positions from the actual game, including the root, require two earlier occurrences.
        if (rootHistorySize == 0 || i >= (int)rootHistorySize) return true;
        if (++gameMatches >= 2) return true;
    }
    return false;
}

// Even at the recursion limit, terminal positions must not become material scores.
int maxPlyScore(Board& b, int ply) {
    bool inCheck = isInCheck(b, b.side);
    if (!hasLegalMove(b)) return inCheck ? -MATE_VALUE + ply : 0;
    if (b.halfmoveClock >= 100 || isRepetition(b) || insufficientMaterial(b)) return 0;
    return evaluate(b);
}

// Fifty-move-rule scaling of the static eval: the closer to the draw, the less a material/positional edge is worth.
// Applied AFTER the TT lookup, so the cached eval stays independent of the halfmove clock.
inline int scaleEval(int e, const Board& b){ return e * (200 - min(100, max(0, b.halfmoveClock))) / 200; }

int quiescence(Board& b, int alpha, int beta, int ply){
    if (stopFlag) return 0;
    if (ply >= MAXPLY-1) return maxPlyScore(b, ply);
    if (ply > selDepth) selDepth = ply;
    if (!countNode()) return 0;
    if ((nodeCount & (hardLimitMs < 50 ? 31 : 511)) == 0) checkTime();
    if (stopFlag) return 0;

    bool inCheck = isInCheck(b, b.side);
    if (b.halfmoveClock >= 100 || isRepetition(b) || insufficientMaterial(b)) {
        if (inCheck && !hasLegalMove(b)) return -MATE_VALUE + ply;
        return 0;
    }
    int standPat = -INF_SCORE;
    
    uint64_t key = ttKey(b);
    const TTEntry tte = probeTT(key);
    if (tte.key == key && tte.depth >= 0) {
        int ttScore = scoreFromTT(tte.score, ply);
        if (tte.flag == TT_EXACT) return ttScore;
        if (tte.flag == TT_ALPHA && ttScore <= alpha) return alpha;
        if (tte.flag == TT_BETA && ttScore >= beta) return beta;
    }
    
#ifdef USE_SYZYGY
    int tbValue;
    if (tbSearch(b, 0, ply, inCheck, tbValue)) return tbValue;
#endif
    int origAlpha = alpha;
    int qEvalRaw = EVAL_NONE;
    if (!inCheck) {
        // Stalemate must precede even a stand-pat beta cutoff.
        if (!hasNonCheckMove(b)) return 0;
        qEvalRaw = (tte.key == key && tte.eval != EVAL_NONE) ? (int)tte.eval : evaluate(b);
        standPat = scaleEval(qEvalRaw, b);
        if (standPat >= beta) return beta;
        if (alpha < standPat) alpha = standPat;
    }

    MoveList list; 
    generateMoves(b, list, !inCheck);
    Move qTTMove = (tte.key == key) ? tte.best : NO_MOVE;   // best move found by the main search at this position
    MovePicker picker(b, list, qTTMove, NO_MOVE, nullptr, ply<MAXPLY?ply:MAXPLY-1);

    int legalCount = 0;
    uint8_t mSee = 0;
    Move m;
    while ((m = picker.next(mSee)).from != -1) {
        if (!inCheck && m.flag!=PROMOTION && m.flag!=PROMO_CAPTURE) {
            int captValue = (m.captured!=EMPTY) ? baseValue[typeOf(m.captured)] : 0;
            if (standPat + captValue + 200 < alpha) continue;
            // SEE pruning: don't search captures that lose material (reuse cached seeState)
            if (m.captured!=EMPTY) {
                if (mSee == 2) continue;
                if (mSee == 0 && !seeGE(b, m, 0)) continue;
            }
        }
        Undo& u = undoStack[ply]; makeMove(b,m,u);
        prefetchTT(ttKey(b));
        int mover = 1-b.side;
        if (isSquareAttacked(b, kingSquare(b,mover), b.side)) { unmakeMove(b,m,u); continue; }
        legalCount++;
        
        positionHistory.push_back(b.hash);
        int score = -quiescence(b, -beta, -alpha, ply+1);
        positionHistory.pop_back();
        unmakeMove(b,m,u);
        if (stopFlag) return 0;
        
        if (score >= beta) {
            storeTT(key, 0, scoreToTT(beta, ply), TT_BETA, NO_MOVE, qEvalRaw);
            return beta;
        }
        if (score > alpha) alpha = score;
    }
    
    if (inCheck && legalCount == 0) return -MATE_VALUE + ply;

    int flag = (alpha <= origAlpha) ? TT_ALPHA : TT_EXACT;
    storeTT(key, 0, scoreToTT(alpha, ply), flag, NO_MOVE, qEvalRaw);
    return alpha;
}

int negamax(Board& b, int depth, int alpha, int beta, int ply, bool allowNull, bool cutNode = false){
    if (stopFlag) return 0;
    if (ply >= MAXPLY-1) return maxPlyScore(b, ply);
    if ((nodeCount & (hardLimitMs < 50 ? 31 : 511)) == 0) checkTime();
    if (stopFlag) return 0;

    bool inCheck = isInCheck(b, b.side);
    if (ply>0 && (b.halfmoveClock>=100 || isRepetition(b) || insufficientMaterial(b))) {
        // Checkmate ends the game before a 50-move draw can be claimed.
        if (inCheck && !hasLegalMove(b)) return -MATE_VALUE + ply;
        return 0;
    }
    if (inCheck) depth++;
    if (depth<=0) return quiescence(b, alpha, beta, ply);

    const Move excluded = excludedMove[ply];   // set only inside a singular-extension verification search
    const bool hasExcluded = (excluded.from != -1);

    if (!countNode()) return 0;
    bool pvNode = (beta-alpha) > 1;
    if (ply > selDepth) selDepth = ply;

    // Mate distance pruning: the fastest mate against the side to move is on this ply
    // (-MATE_VALUE + ply) and the fastest mate it can deliver is one ply later
    // (MATE_VALUE - ply - 1), so clamp the window to what is reachable from here and
    // fail at once if the window demands a mate faster than that. Root (ply 0) is
    // excluded, and quiescence (depth <= 0, returned above) is untouched.
    if (ply > 0) {
        alpha = max(alpha, -MATE_VALUE + ply);
        beta = min(beta, MATE_VALUE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    uint64_t key = ttKey(b);
    const TTEntry tte = probeTT(key, &b);
    Move ttMove = NO_MOVE;
    bool ttHit = (tte.key==key);
    // "This position has been on a PV": our own call is a PV node, or the table remembers one. Used
    // to reduce more in nodes a PV has already been through, and to extend earlier when singular.
    bool ttPv = pvNode || (ttHit && tte.pv != 0);
    int ttDepthV = ttHit ? (int)tte.depth : -1;
    int ttFlagV = ttHit ? (int)tte.flag : 0;
    int ttScoreV = ttHit ? scoreFromTT(tte.score, ply) : 0;
    if (tte.key==key) {
        ttMove = tte.best;
        if (tte.depth >= depth && ply>0 && !pvNode && !hasExcluded) {
            int ttScore = scoreFromTT(tte.score, ply);
            if (tte.flag==TT_EXACT) return ttScore;
            if (tte.flag==TT_ALPHA && ttScore<=alpha) return alpha;
            if (tte.flag==TT_BETA && ttScore>=beta) return beta;
        }
    }

#ifdef USE_SYZYGY
    int tbValue;
    if (!hasExcluded && tbSearch(b, depth, ply, inCheck, tbValue)) return tbValue;
#endif

    // Static evaluation is never used in check. Keep the PV refinement below, but do not
    // evaluate or cache a static score for an in-check position.
    int evalRaw = EVAL_NONE;
    int rawEval = 0, staticEval = 0, corrIdx = 0;
    if (!inCheck) {
        evalRaw = (ttHit && tte.eval != EVAL_NONE) ? (int)tte.eval : evaluate(b);
        rawEval = scaleEval(evalRaw, b);
        staticEval = rawEval;
        corrIdx = corrIndex(b);
        staticEval += corrHist[b.side][corrIdx] / CORR_GRAIN;
        if (staticEval >  MATE_THRESHOLD-1) staticEval =  MATE_THRESHOLD-1;
        if (staticEval < -MATE_THRESHOLD+1) staticEval = -MATE_THRESHOLD+1;
    }
    // Stockfish's "TT refinement": record that this position is on a PV before it is searched, so its
    // children inherit ttPv instead of finding an empty slot. EVAL_NONE keeps in-check entries eval-free.
    if (!ttHit && pvNode) storeTT(key, -1, 0, TT_ALPHA, NO_MOVE, evalRaw, 1);

    // Use the TT score as a better evaluation estimate when its bound points the right way.
    // NOTE: this must ask whether the position was in the table *before* the refinement write above,
    // not whether the slot now holds our key -- the refinement entry is an ALPHA bound of score 0 at
    // depth -1, and reading that as a bound would drag every uncached PV node's eval to zero.
    int eval = staticEval;
    if (!inCheck && !hasExcluded && ttHit && ttDepthV >= 0) {
        int ttS = scoreFromTT(tte.score, ply);
        if (abs(ttS) < MATE_THRESHOLD &&
            (tte.flag==TT_EXACT || (tte.flag==TT_BETA && ttS > eval) || (tte.flag==TT_ALPHA && ttS < eval)))
            eval = ttS;
    }

    // "Improving": our static eval is better than two plies ago (same side to move).
    evalStack[ply] = inCheck ? -INF_SCORE : staticEval;
    bool improving = !inCheck && ply>=2 && evalStack[ply-2] != -INF_SCORE && staticEval > evalStack[ply-2];

    // Static Null Move Pruning / Reverse Futility Pruning
    if (!inCheck && !pvNode && !hasExcluded && depth<=6 && ply>0 && abs(beta)<MATE_THRESHOLD) {
        int margin = optRFPMargin * (depth - (improving ? 1 : 0));
        if (eval - margin >= beta) return hasNonCheckMove(b) ? eval - margin : 0;
    }

    // Razoring: far below alpha at low depth -> verify with a quiescence search and fail low if it agrees.
    if (!pvNode && !inCheck && !hasExcluded && depth <= 3 && ply > 0 && abs(alpha) < MATE_THRESHOLD &&
        eval + 200 + 150*depth < alpha) {
        int rz = quiescence(b, alpha, alpha+1, ply);
        if (stopFlag) return 0;
        if (rz <= alpha) return rz;
    }

    // Null Move Pruning
    // Skip the null move when the TT already says this node is (probably) below beta.
    bool ttSaysFailLow = (ttHit && ttDepthV >= 0 && tte.flag==TT_ALPHA && tte.depth >= depth-3 &&
                          scoreFromTT(tte.score, ply) < beta);
    if (allowNull && ply >= nmpMinPly && !inCheck && !pvNode && !hasExcluded && depth>=3 && ply>0 &&
        hasNonPawnMaterial(b,b.side) && eval>=beta && !ttSaysFailLow) {
        NullUndo u; makeNullMove(b,u);
        moveStack[ply] = NO_MOVE;
        positionHistory.push_back(b.hash);
        size_t oldFloor = repetitionFloor;
        repetitionFloor = positionHistory.size() - 1; // a null move is not a legal game move
        int R = optNullMoveBase + depth/6 + min(2, (eval - beta)/200);   // reduce more when far above beta
        int nd = depth-1-R; if (nd<0) nd=0;
        int score = -negamax(b, nd, -beta, -beta+1, ply+1, false, !cutNode);
        repetitionFloor = oldFloor;
        positionHistory.pop_back();
        unmakeNullMove(b,u);
        if (stopFlag) return 0;
        if (score >= beta) {
            if (score >= MATE_THRESHOLD) score = beta; // Don't return unproven mate scores from NMP
            if (depth >= 12) {
                // High-depth verification search (null moves disabled) to avoid zugzwang cutoffs
                const int oldMinPly = nmpMinPly;
                nmpMinPly = ply + (3 * nd) / 4;
                int v = negamax(b, nd, beta - 1, beta, ply, false, false);
                nmpMinPly = oldMinPly;
                if (stopFlag) return 0;
                if (v < beta) score = v;
            }
            if (score >= beta) return hasNonCheckMove(b) ? beta : 0;
        }
    }

    // ProbCut: if a good capture still beats beta by a margin in a shallow search, the node will almost surely fail high.
    if (!pvNode && !inCheck && !hasExcluded && depth >= 5 && ply > 0 && ply < MAXPLY-2 && abs(beta) < MATE_THRESHOLD) {
        int probCutBeta = beta + 170;
        if (!(ttHit && ttDepthV >= depth-3 && ttScoreV < probCutBeta)) {
            MoveList& pl = pcLists[ply];
            generateMoves(b, pl, true);
            MovePicker pcPicker(b, pl, ttMove, NO_MOVE, nullptr, ply);
            const int pcThresh = probCutBeta - staticEval;
            uint8_t pcSee = 0;
            Move m;
            while ((m = pcPicker.next(pcSee)).from != -1) {
                if (m.captured==EMPTY && m.flag!=PROMOTION && m.flag!=PROMO_CAPTURE) continue;
                if (pcSee == 2 && pcThresh >= 0) continue;
                if (!(pcSee == 1 && pcThresh <= 0) && !seeGE(b, m, pcThresh)) continue;
                Undo& pu = pcUndo[ply];
                makeMove(b, m, pu);
                prefetchTT(ttKey(b));
                int mover = 1-b.side;
                if (isSquareAttacked(b, kingSquare(b,mover), b.side)) { unmakeMove(b, m, pu); continue; }
                positionHistory.push_back(b.hash);
                moveStack[ply] = m;
                int pcScore = -quiescence(b, -probCutBeta, -probCutBeta+1, ply+1);
                if (pcScore >= probCutBeta && !stopFlag)
                    pcScore = -negamax(b, depth-4, -probCutBeta, -probCutBeta+1, ply+1, true, !cutNode);
                positionHistory.pop_back();
                unmakeMove(b, m, pu);
                if (stopFlag) return 0;
                if (pcScore >= probCutBeta && abs(pcScore) < MATE_THRESHOLD) {
                    storeTT(key, depth-3, scoreToTT(pcScore, ply), TT_BETA, m, evalRaw);
                    return pcScore;
                }
            }
        }
    }

    // Internal Iterative Reduction: no hash move means poor ordering, so search a bit shallower.
    if (depth >= 4 && ply > 0 && (pvNode || cutNode) && ttMove.from == -1) depth--;

    Move counter = NO_MOVE;
    if (ply > 0 && moveStack[ply-1].from != -1)
        counter = counterMoves[(int)moveStack[ply-1].piece][(int)moveStack[ply-1].to];

    int16_t (*ch)[64] = nullptr;      // continuation-history row for the previous move
    if (ply > 0 && moveStack[ply-1].from != -1)
        ch = contHist[(int)moveStack[ply-1].piece][(int)moveStack[ply-1].to];

    MoveList list; generateMoves(b, list, false);
    int16_t (*ch2)[64] = nullptr;     // follow-up continuation history (our move two plies back)
    if (ply > 1 && moveStack[ply-2].from != -1)
        ch2 = contHist2[(int)moveStack[ply-2].piece][(int)moveStack[ply-2].to];

    MovePicker picker(b, list, ttMove, counter, ch, ply<MAXPLY?ply:MAXPLY-1, ch2);

    int bestScore = -INF_SCORE;
    Move bestMove = NO_MOVE;
    int origAlpha = alpha;
    int legalCount = 0;
    Move quietsTried[64];
    int quietCount = 0;
    Move capturesTried[16];
    int captureCount = 0;

    uint8_t mSee = 0;
    Move m;
    while ((m = picker.next(mSee)).from != -1) {
        if (ply == 0 && restrictRootMoves && find(rootSearchMoves.begin(), rootSearchMoves.end(), m) == rootSearchMoves.end()) continue;
        if (hasExcluded && m == excluded) continue;
        bool isQuiet = (m.captured==EMPTY && m.flag!=PROMOTION && m.flag!=PROMO_CAPTURE);

        // Futility Pruning
        if (!inCheck && !pvNode && isQuiet && depth<=8 && legalCount>0 && abs(beta)<MATE_THRESHOLD && bestScore>-MATE_THRESHOLD) {
            if (eval + optFutilityMargin * depth <= alpha) continue;
        }

        // SEE pruning: at shallow depth in non-PV nodes, skip captures that lose too much material.
        if (!pvNode && !inCheck && depth<=6 && m.captured!=EMPTY &&
            m.flag!=PROMOTION && m.flag!=PROMO_CAPTURE &&
            legalCount>0 && bestScore > -MATE_THRESHOLD) {
            const int seeThresh = -optSeePruneCoeff * depth;
            if (mSee == 2 && seeThresh == 0) continue;
            if (!(mSee == 1 && seeThresh <= 0) && !seeGE(b, m, seeThresh)) continue;
        }

        // Quiet-move SEE pruning: skip quiet moves that walk a piece into a losing exchange.
        if (!pvNode && !inCheck && depth<=6 && isQuiet &&
            legalCount>0 && bestScore > -MATE_THRESHOLD && !seeGE(b, m, -optQuietSeeCoeff*depth*depth)) continue;

        // Singular extension: if the TT move is much better than every alternative, search it deeper.
        int extension = 0;
        if (ply > 0 && !hasExcluded && depth >= (ttPv ? 6 : 8) && ttHit && m == ttMove && ttFlagV != TT_ALPHA &&
            ttDepthV >= depth-3 && abs(ttScoreV) < MATE_THRESHOLD && ply < MAXPLY-2) {
            int sBeta = ttScoreV - 2*depth;
            excludedMove[ply] = m;
            int sScore = negamax(b, (depth-1)/2, sBeta-1, sBeta, ply, false, cutNode);
            excludedMove[ply] = NO_MOVE;
            if (stopFlag) return 0;
            if (sScore < sBeta) {
                extension = 1;
                if (!pvNode && sScore < sBeta - 24 && ply < 2*curRootDepth) extension = 2;   // very singular: double extension
            }
            else if (sBeta >= beta) return sBeta;      // multi-cut: even without the TT move we beat beta
            else if (ttScoreV >= beta) extension = -1;
        }

        // History pruning: at shallow depth in non-PV nodes, skip quiet moves with a very poor history record.
        if (!pvNode && !inCheck && isQuiet && depth<=4 && legalCount>0 && bestScore > -MATE_THRESHOLD) {
            int hs = history[m.piece][(int)m.to] + (ch ? ch[m.piece][(int)m.to] : 0) + (ch2 ? ch2[m.piece][(int)m.to] : 0);
            if (hs < -optHistPruneCoeff*depth) continue;
        }

        // Losing captures (SEE < 0) are searched late; reuse cached seeState from MovePicker.
        bool badCapture = false;
        if (m.captured != EMPTY && m.flag != PROMOTION && m.flag != PROMO_CAPTURE && depth >= 3 && legalCount > 0) {
            if (mSee == 2) badCapture = true;
            else if (mSee == 0) badCapture = !seeGE(b, m, 0);
        }

        Undo& u = undoStack[ply]; makeMove(b, m, u);
        prefetchTT(ttKey(b));
        int mover = 1-b.side;
        if (isSquareAttacked(b, kingSquare(b,mover), b.side)) { unmakeMove(b,m,u); continue; }
        legalCount++;
        positionHistory.push_back(b.hash);

        bool givesCheck = isInCheck(b, b.side);
        int newDepth = depth-1+extension;
        int score;
        moveStack[ply] = m;

        // Late Move Pruning: at shallow depth in non-PV nodes, skip late quiet moves
        // (never when in check, giving check, or when we are being mated).
        if (!pvNode && !inCheck && isQuiet && !givesCheck && depth<=5 &&
            legalCount > (improving ? 5 + 2*depth*depth : 3 + depth*depth) && bestScore > -MATE_THRESHOLD) {
            positionHistory.pop_back();
            unmakeMove(b, m, u);
            continue;
        }

        if (legalCount==1) {
            score = -negamax(b, newDepth, -beta, -alpha, ply+1, true, pvNode ? false : !cutNode);
        } else {
            int reduction = 0;
            // Late Move Reductions (LMR)
            if (depth >= 3 && legalCount > 1 && isQuiet && !inCheck && !givesCheck) {
                reduction = LMR_TABLE[min(depth, 63)][min(legalCount, 255)];
                if (pvNode) reduction--;
                {
                    int hs = history[m.piece][m.to] + (ch ? ch[m.piece][m.to] : 0) + (ch2 ? ch2[m.piece][m.to] : 0);
                    if (hs > 0) reduction -= 1 + (hs >= 4096 ? 1 : 0);
                    else if (hs <= -4096) reduction++;
                }
                if (cutNode) reduction++;                                                         // expected fail-high node: reduce more
                if (ttPv) reduction++;                                                            // already walked by a PV: reduce more
                if (!improving) reduction++;
                if (m == killers[ply][0] || m == killers[ply][1] || m == counter) reduction--;   // good-looking quiets: reduce less
                if (ttMove.from != -1 && ttMove.captured != EMPTY) reduction++;                  // TT move is a capture: other quiets are less likely best
                
                if (reduction < 0) reduction = 0;
                if (reduction > newDepth - 1) reduction = newDepth - 1;
            } else if (badCapture && legalCount > 2 && !inCheck && !givesCheck) {
                // Late losing captures: reduce a little (re-searched at full depth if they unexpectedly beat alpha)
                reduction = 1;
                if (!pvNode && legalCount > 5) reduction++;
                if (cutNode) reduction++;
                if (reduction > newDepth - 1) reduction = newDepth - 1;
                if (reduction < 0) reduction = 0;
            }
            
            score = -negamax(b, newDepth-reduction, -alpha-1, -alpha, ply+1, true, true);
            
            if (score>alpha && reduction>0) {
                score = -negamax(b, newDepth, -alpha-1, -alpha, ply+1, true, !cutNode);
            }
            if (score>alpha && score<beta) {
                score = -negamax(b, newDepth, -beta, -alpha, ply+1, true, false);
            }
        }

        positionHistory.pop_back();
        unmakeMove(b, m, u);
        if (stopFlag) return 0;

        if (score > bestScore) {
            bestScore = score; bestMove = m;
        }
        // At the root, remember a move that has been fully searched and beats the current alpha,
        // so an interrupted iteration can still contribute its result.
        if (ply == 0 && score > alpha) { rootBestMove = m; rootBestValid = true; }
        if (score > alpha) alpha = score;
        if (alpha >= beta) {
            if (isQuiet) {
                if (m != killers[ply][0]) { killers[ply][1]=killers[ply][0]; killers[ply][0]=m; }
                updateHistory(m.piece, (int)m.to, depth, true);
                updateContHist(ch, m.piece, (int)m.to, depth, true);
                updateContHist(ch2, m.piece, (int)m.to, depth, true);
                if (ply > 0 && moveStack[ply-1].from != -1)
                    counterMoves[(int)moveStack[ply-1].piece][(int)moveStack[ply-1].to] = m;
                for (int q=0; q<quietCount; q++)
                {
                    updateHistory(quietsTried[q].piece, (int)quietsTried[q].to, depth, false);
                    updateContHist(ch, quietsTried[q].piece, (int)quietsTried[q].to, depth, false);
                    updateContHist(ch2, quietsTried[q].piece, (int)quietsTried[q].to, depth, false);
                }
            } else if (m.captured != EMPTY) {
                updateCapHist(m, depth, true);
            }
            // captures tried earlier that failed to cut off get a malus (on any kind of cutoff)
            for (int q=0; q<captureCount; q++) updateCapHist(capturesTried[q], depth, false);
            break;
        }
        if (isQuiet && quietCount < 64) quietsTried[quietCount++] = m;
        else if (m.captured != EMPTY && captureCount < 16) capturesTried[captureCount++] = m;
    }

    if (legalCount==0) {
        if (hasExcluded) return alpha;     // the excluded move was the only legal move: "fails low" => singular
        return inCheck ? (-MATE_VALUE + ply) : 0;
    }

    if (hasExcluded) return bestScore;     // a verification search must not pollute the TT

    int flag = (bestScore<=origAlpha) ? TT_ALPHA : (bestScore>=beta ? TT_BETA : TT_EXACT);

    // Update correction history when the result is a trustworthy bound on the static eval.
    if (!inCheck && abs(bestScore) < MATE_THRESHOLD &&
        (bestMove.from == -1 || (bestMove.captured == EMPTY && bestMove.flag != PROMOTION && bestMove.flag != PROMO_CAPTURE)) &&
        !(flag == TT_ALPHA && bestScore >= staticEval) && !(flag == TT_BETA && bestScore <= staticEval)) {
        int diff = bestScore - rawEval;
        if (diff >  CORR_MAX/CORR_GRAIN) diff =  CORR_MAX/CORR_GRAIN;
        if (diff < -CORR_MAX/CORR_GRAIN) diff = -CORR_MAX/CORR_GRAIN;
        int weight = min(depth + 1, 16);
        int e = corrHist[b.side][corrIdx];
        e = (e * (CORR_GRAIN - weight) + diff * CORR_GRAIN * weight) / CORR_GRAIN;
        if (e >  CORR_MAX) e =  CORR_MAX;
        if (e < -CORR_MAX) e = -CORR_MAX;
        corrHist[b.side][corrIdx] = (int16_t)e;
    }
    // A search over only selected root moves is not a valid bound for the full position.
    if (!(ply == 0 && restrictRootMoves))
        storeTT(key, depth, scoreToTT(bestScore,ply), flag, bestMove, inCheck ? EVAL_NONE : evalRaw, ttPv ? 1 : 0);

    return bestScore;
}

struct SearchStats {
    uint64_t nodes = 0;
    int depth = 0;
    long long timeMs = 0;
    double nps = 0;
    int score = 0;
};


#ifdef _WIN32
#include <stdlib.h>
#define BSWAP64 _byteswap_uint64
#define BSWAP16 _byteswap_ushort
#else
#define BSWAP64 __builtin_bswap64
#define BSWAP16 __builtin_bswap16
#endif

struct PolyglotEntry {
    uint64_t key;
    uint16_t move;
    uint16_t weight;
    uint32_t learn;
};

uint64_t computePolyglotHash(const Board& b) {
    uint64_t hash = 0;
    for (int sq = 0; sq < 64; sq++) {
        int pc = b.mailbox[sq];
        if (pc != EMPTY) {
            int type = typeOf(pc);
            int color = colorOf(pc);
            int pivot = (color == WHITE) ? 1 : 0;
            int polyglot_piece = type * 2 + pivot;
            hash ^= POLYGLOT_RANDOM[64 * polyglot_piece + sq];
        }
    }
    if (b.castleRights & WK_SIDE) hash ^= POLYGLOT_RANDOM[768];
    if (b.castleRights & WQ_SIDE) hash ^= POLYGLOT_RANDOM[768 + 1];
    if (b.castleRights & BK_SIDE) hash ^= POLYGLOT_RANDOM[768 + 2];
    if (b.castleRights & BQ_SIDE) hash ^= POLYGLOT_RANDOM[768 + 3];
    
    if (b.epSquare != -1) {
        int ep_file = fileOf(b.epSquare);
        bool hasPawn = false;
        int ep_rank = rankOf(b.epSquare);
        if (b.side == WHITE) {
            int r = ep_rank - 1;
            if (ep_file > 0 && b.mailbox[r*8 + ep_file - 1] == WP) hasPawn = true;
            if (ep_file < 7 && b.mailbox[r*8 + ep_file + 1] == WP) hasPawn = true;
        } else {
            int r = ep_rank + 1;
            if (ep_file > 0 && b.mailbox[r*8 + ep_file - 1] == BP) hasPawn = true;
            if (ep_file < 7 && b.mailbox[r*8 + ep_file + 1] == BP) hasPawn = true;
        }
        if (hasPawn) {
            hash ^= POLYGLOT_RANDOM[772 + ep_file];
        }
    }
    
    if (b.side == WHITE) hash ^= POLYGLOT_RANDOM[780];
    return hash;
}

uint16_t getPolyglotMove(const Move& m) {
    int to = m.to;
    int from = m.from;
    int promo = 0;
    if (m.flag == PROMOTION || m.flag == PROMO_CAPTURE) {
        int t = typeOf(m.promo);
        if (t == PT_KNIGHT) promo = 1;
        else if (t == PT_BISHOP) promo = 2;
        else if (t == PT_ROOK) promo = 3;
        else if (t == PT_QUEEN) promo = 4;
    }
    if (m.flag == CASTLE_K) {
        if (m.piece == WK) { from = 4; to = 7; }
        else { from = 60; to = 63; }
    } else if (m.flag == CASTLE_Q) {
        if (m.piece == WK) { from = 4; to = 0; }
        else { from = 60; to = 56; }
    }
    // Polyglot numbers squares a8=0..h1=63; this engine uses a1=0..h8=63, so flip the rank (^56).
    // Without this, no move from a standard Polyglot book ever matches a legal move.
    return (to ^ 56) | ((from ^ 56) << 6) | (promo << 12);
}

// Cached Polyglot book state: loaded into RAM once (if <= 64 MB) or kept open as a persistent FILE*
// so probing does not reopen/close book.bin on every move.
struct BookCache {
    mutex mtx;
    bool initialized = false;
    vector<PolyglotEntry> entries;
    FILE* file = nullptr;
    long fileEntries = 0;
    ~BookCache() { if (file) fclose(file); }
};
static BookCache bookCache;

static void bookEnsureLoaded() {
    if (bookCache.initialized) return;
    bookCache.initialized = true;
    // Prefer a book shipped next to the executable (a GUI's working directory is arbitrary),
    // then fall back to the current directory.
    FILE* f = nullptr;
    if (!execDir.empty()) f = fopen((execDir + "book.bin").c_str(), "rb");
    if (!f) f = fopen("book.bin", "rb");
    if (!f) return;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return; }
    long size = ftell(f);
    if (size < (long)sizeof(PolyglotEntry)) { fclose(f); return; }
    long numEntries = size / (long)sizeof(PolyglotEntry);
    constexpr long MAX_RAM_BOOK_BYTES = 64L * 1024L * 1024L;
    if (size <= MAX_RAM_BOOK_BYTES && fseek(f, 0, SEEK_SET) == 0) {
        bookCache.entries.resize((size_t)numEntries);
        size_t got = fread(bookCache.entries.data(), sizeof(PolyglotEntry), (size_t)numEntries, f);
        bookCache.entries.resize(got);
        fclose(f);
    } else {
        bookCache.file = f;
        bookCache.fileEntries = numEntries;
    }
}

Move probeBook(Board& b) {
    lock_guard<mutex> guard(bookCache.mtx);
    bookEnsureLoaded();
    const bool inRam = !bookCache.entries.empty();
    const long numEntries = inRam ? (long)bookCache.entries.size() : bookCache.fileEntries;
    if (numEntries <= 0) return NO_MOVE;

    auto readEntry = [&](long idx, PolyglotEntry& out) -> bool {
        if (inRam) { out = bookCache.entries[(size_t)idx]; return true; }
        if (fseek(bookCache.file, idx * (long)sizeof(PolyglotEntry), SEEK_SET) != 0) return false;
        return fread(&out, sizeof(PolyglotEntry), 1, bookCache.file) == 1;
    };

    const uint64_t target = computePolyglotHash(b);
    long low = 0, high = numEntries - 1;
    long firstMatch = -1;
    while (low <= high) {
        long mid = low + (high - low) / 2;
        PolyglotEntry entry;
        if (!readEntry(mid, entry)) break;
        uint64_t key = BSWAP64(entry.key);
        if (key < target) low = mid + 1;
        else if (key > target) high = mid - 1;
        else { firstMatch = mid; high = mid - 1; }
    }
    if (firstMatch == -1) return NO_MOVE;

    std::vector<std::pair<Move, int>> candidates;
    int totalWeight = 0;
    std::vector<Move> legal;
    generateLegalMoves(b, legal);

    if (!inRam && fseek(bookCache.file, firstMatch * (long)sizeof(PolyglotEntry), SEEK_SET) != 0) return NO_MOVE;
    for (long idx = firstMatch; idx < numEntries; ++idx) {
        PolyglotEntry entry;
        if (inRam) entry = bookCache.entries[(size_t)idx];
        else if (fread(&entry, sizeof(PolyglotEntry), 1, bookCache.file) != 1) break;
        if (BSWAP64(entry.key) != target) break;

        uint16_t pgMove = BSWAP16(entry.move);
        uint16_t weight = BSWAP16(entry.weight);
        for (const Move& m : legal) {
            if (getPolyglotMove(m) == pgMove) {
                candidates.push_back({m, weight});
                totalWeight += weight;
                break;
            }
        }
    }
    if (candidates.empty()) return NO_MOVE;

    if (totalWeight > 0) {
        static thread_local std::mt19937 rng((uint32_t)std::chrono::steady_clock::now().time_since_epoch().count());
        std::uniform_int_distribution<int> dist(0, totalWeight - 1);
        int r = dist(rng);
        int sum = 0;
        for (auto& c : candidates) {
            sum += c.second;
            if (r < sum) return c.first;
        }
    }
    // Only zero-weight entries matched: a weight-0 book move is not playable, so fall through
    // to search instead of forcing candidates[0].
    return NO_MOVE;
}


string sqToStr(int sq);
int strToSq(const string& s);
string moveToStr(const Move& m);

string formatUciScore(int score){
    if (abs(score) >= MATE_THRESHOLD) {
        int pliesToMate = MATE_VALUE - abs(score);
        int movesToMate = (pliesToMate+1)/2;
        return "mate " + to_string(score > 0 ? movesToMate : -movesToMate);
    } else {
        return "cp " + to_string(score);
    }
}

string formatScore(int score){
    ostringstream oss;
    if (abs(score) >= MATE_THRESHOLD) {
        int pliesToMate = MATE_VALUE - abs(score);
        int movesToMate = (pliesToMate+1)/2;
        oss << (score>0 ? "mate " : "mate -") << movesToMate;
    } else {
        oss.setf(ios::fixed); oss.precision(2);
        oss << (score/100.0);
    }
    return oss.str();
}

// Per-mille table occupancy for the current search generation (UCI 'hashfull'). No sampling, no
// locks: see ttFilled.
inline int hashfullPerMille() {
    const size_t n = ttSize;
    if (!n) return 0;
    const long long used = ttFilled.load(std::memory_order_relaxed);
    return (int)(min<long long>(used, (long long)n) * 1000 / (long long)n);
}

// Reconstruct a principal variation by walking the TT from `root`. Every move is validated against
// the legal move list, so a stale or colliding entry can never produce an illegal PV move.
void extractPV(const Board& root, Move rootMove, vector<Move>& pv, int maxLen) {
    pv.clear();
    Board b = root;
    b.nnLazy = false;             // this is a throw-away copy: make/unmake eagerly so no pending update is left
    b.nnPend.valid = false;
    for (int i = 0; i < maxLen; i++) {
        uint64_t key = ttKey(b);
        // The root may be restricted by searchmoves, or replaced by a helper.
        Move candidate = rootMove;
        if (i != 0) {
            const TTEntry e = probeTT(key, &b);
            if (e.key != key || e.best.from == -1) break;
            candidate = e.best;
        }
        vector<Move> legal;
        generateLegalMoves(b, legal);
        Move m = NO_MOVE;
        for (const Move& lm : legal) if (lm == candidate) { m = lm; break; }
        if (m.from == -1) break;
        pv.push_back(m);
        Undo u;
        makeMove(b, m, u);
    }
}

int searchMaxDepth = MAX_SEARCH_DEPTH;   // only 'bench' lowers this

// ---------------------------------------------------------------------------
// Lazy SMP. 'Threads' > 1 starts helpers on the same position; they search with a full window
// (no aspiration), which explores a different tree from the main thread's narrow one and leaves
// bounds in the shared table for the main thread to cut with. The main thread's own search, and
// therefore its answer, can change due to helper TT hits.
// Workers retain their thread-local histories between moves. The owner waits
// before reusing a worker or changing any shared search configuration.
class SearchWorker {
    mutex m;
    condition_variable cv;
    function<void()> job;
    bool closing = false;
    thread worker;
    void loop() {
        unique_lock<mutex> lock(m);
        for (;;) {
            cv.wait(lock, [&]{ return closing || job; });
            if (closing) return;
            lock.unlock();
            job();
            lock.lock();
            job = nullptr;
            cv.notify_all();
        }
    }
public:
    void start(function<void()> task) {
        lock_guard<mutex> lock(m);
        if (!worker.joinable()) worker = thread(&SearchWorker::loop, this);
        job = std::move(task);
        cv.notify_one();
    }
    void wait() {
        unique_lock<mutex> lock(m);
        cv.wait(lock, [&]{ return !job; });
    }
    ~SearchWorker() {
        if (!worker.joinable()) return;
        wait();
        { lock_guard<mutex> lock(m); closing = true; }
        cv.notify_one();
        worker.join();
    }
};
SearchWorker workers[MAX_THREADS];

bool softScalingActive = false;          // current search scales the soft time limit (clock games)
inline uint64_t totalSearchNodes() {
    uint64_t n = nodeCount;
    for (int i = 0; i < searchThreads; ++i)
        if (i != threadId) n += published[i].count.load(memory_order_relaxed);
    return n;
}

// Everything that has to be decided once, before any thread of a search starts.
void prepareSearch(long long timeMs){
    ttEnsure();
    searchAge++;
    ttResetFill();          // every entry of the previous generation is now stale
    searchStartTimeMs = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now().time_since_epoch()).count();
    timeLimitMs = timeMs;
    hardLimitMs = (nextHardLimitMs > timeMs) ? nextHardLimitMs : timeMs;
    softScalingActive = nextSoftScaling;
    nextHardLimitMs = 0; nextSoftScaling = false;
    repetitionFloor = 0;
    rootHistorySize = positionHistory.size();
#ifdef USE_SYZYGY
    tbHits.store(0, memory_order_relaxed);
#endif
    budgetUsed.store(0, memory_order_relaxed);
    for (auto& worker : published) worker.count.store(0, memory_order_relaxed);
    rootPositionHistory = positionHistory;   // helpers need the game history to see repetitions
}

struct LazyNN {
    Board& b;
    explicit LazyNN(Board& x) : b(x) { b.nnLazy = NNUE::enabled; }
    // nnPend.save points at the Undo of the move that recorded the pending update, which lives in
    // the search stack and is gone once we return. Leaving it marked valid would let a later
    // flush() write 6.4 KB through that dangling pointer.
    ~LazyNN() { b.nnLazy = false; b.nnPend.valid = false; }
};

// Changed only with workers idle. Each worker clears its own TLS on next use.
uint64_t historyEpoch = 0;
Move searchRoot(Board& board, SearchStats& stats, bool isMain = true, int rootOutcome = EVAL_NONE){
    // WDL-only root filtering: use the search to choose a move among ties,
    // but do not report a heuristic score in place of the known outcome.
    auto reported = [rootOutcome](int score) {
        return rootOutcome == EVAL_NONE || abs(score) >= MATE_THRESHOLD ? score : rootOutcome;
    };
    static thread_local uint64_t localEpoch = 0;
    if (localEpoch != historyEpoch) {
        memset(history, 0, sizeof(history));
        memset(contHist, 0, sizeof(contHist));
        memset(contHist2, 0, sizeof(contHist2));
        memset(corrHist, 0, sizeof(corrHist));
        memset(capHist, 0, sizeof(capHist));
        localEpoch = historyEpoch;
    }
    nodeCount = 0;
    repetitionFloor = 0;
    if (!isMain) positionHistory = rootPositionHistory;
    // NOTE: stopFlag is deliberately NOT reset here. The caller ('go' / interactive mode) resets it
    // before starting the search; resetting it here would swallow a 'stop' that arrives early.
    curRootDepth = 0;
    nmpMinPly = 0;
    for (int p=0;p<MAXPLY;p++){ killers[p][0]=NO_MOVE; killers[p][1]=NO_MOVE; }
    for (int p=0;p<MAXPLY+4;p++) { moveStack[p]=NO_MOVE; excludedMove[p]=NO_MOVE; }
    for (int pc=0;pc<12;pc++) for (int sq=0;sq<64;sq++) counterMoves[pc][sq]=NO_MOVE;

    // No legal moves: nothing to search (checkmate/stalemate).
    {
        vector<Move> rootMoves;
        generateLegalMoves(board, rootMoves);
        if (restrictRootMoves) {
            rootMoves.erase(remove_if(rootMoves.begin(), rootMoves.end(), [](const Move& m) {
                return find(rootSearchMoves.begin(), rootSearchMoves.end(), m) == rootSearchMoves.end();
            }), rootMoves.end());
        }
        if (rootMoves.empty()) {
            stats = SearchStats();
            stats.score = isInCheck(board, board.side) ? -MATE_VALUE : 0;
            return NO_MOVE;
        }
    }

    LazyNN lazyNN(board);

    int depthReached = 0;
    int prevScore = 0;
    Move globalBestMove = NO_MOVE;
    Move lastIterBest = NO_MOVE;
    int stableCount = 0;

    // Lazy SMP depth diversity: stagger helper starting depths and skip complementary depths
    // so helpers populate the shared TT ahead of/around the main thread instead of mirroring it.
    auto helperSkip = [](int tid, int d) -> bool {
        if (d <= 2) return false;
        switch (tid & 3) {
            case 1: return (d & 1) == 1;              // 2, 4, 6, 8, ...
            case 2: return (d & 1) == 0;              // 1, 3, 5, 7, ...
            case 3: return (d % 3) == 0;              // 2, 4, 5, 7, 8, ...
            default: return ((d + tid) % 3) == 0;     // tid 4, 8, ...
        }
    };
    const int startDepth = isMain ? 1 : (1 + (threadId & 1));
    for (int depth=startDepth; depth<=searchMaxDepth; depth++){
        if (!isMain && depth < searchMaxDepth && helperSkip(threadId, depth)) continue;
        int score;
        rootBestValid = false;
        selDepth = 0;
        curRootDepth = depth;
        if (depth<=2 || !isMain) {
            score = negamax(board, depth, -INF_SCORE, INF_SCORE, 0, true);
        } else {
            int window = optAspirationWindow;
            int alpha = prevScore-window, beta = prevScore+window;
            while (true) {
                // A completed iteration must actually search the advertised depth.
                rootBestValid = false;
                score = negamax(board, depth, alpha, beta, 0, true);
                if (stopFlag) break;
                if (score <= alpha) { alpha = max(-INF_SCORE, alpha - window); window = min(INF_SCORE, window * 2); }
                else if (score >= beta) { beta = min(INF_SCORE, beta + window); window = min(INF_SCORE, window * 2); }
                else break;
            }
        }
        
        if (stopFlag) {
            // A partial aspiration search can have only bounds. Keep the last completed iteration.
            break;
        }
        
        int lastScore = prevScore;
        prevScore = score;
        depthReached = depth;
        
        // The TT may contain an older/deeper bound or a colliding entry; use the
        // move from this completed root search, not whatever happens to be in it.
        if (rootBestValid) globalBestMove = rootBestMove;

        if (!isMain) continue;
        const uint64_t nodes = totalSearchNodes();
        const bool wasPondering = ponderFlag.load();
        auto now = chrono::steady_clock::now();
        long long elapsed = max(0LL, chrono::duration_cast<chrono::milliseconds>(now.time_since_epoch()).count() - searchStartTimeMs.load());
        if (uciMode) {
            vector<Move> pv;
            extractPV(board, globalBestMove, pv, 32);
            cout << "info depth " << depth << " seldepth " << selDepth
                 << " score " << formatUciScore(reported(score))
                 << " nodes " << nodes;
            if (elapsed > 0) cout << " nps " << (nodes * 1000 / elapsed);
#ifdef USE_SYZYGY
            cout << " tbhits " << tbHits.load(memory_order_relaxed);
#endif
            cout << " hashfull " << hashfullPerMille();
            cout << " time " << elapsed;
            if (!pv.empty()) { cout << " pv"; for (const Move& m : pv) cout << ' ' << moveToStr(m); }
            else if (globalBestMove.from != -1) cout << " pv " << moveToStr(globalBestMove);
            cout << endl;
        } else {
            cout << "  info depth " << depth << " score " << formatScore(reported(score))
                 << " nodes " << nodes << " time " << elapsed << "ms" << endl;
        }

        if (softScalingActive) {
            // Clock game: stop earlier when the best move has been stable, later when it just changed or the score dropped.
            if (lastIterBest.from != -1 && globalBestMove == lastIterBest) stableCount++; else stableCount = 0;
            lastIterBest = globalBestMove;
            double f = 0.8;
            if (depth >= 6) {
                if (stableCount >= 4) f *= 0.7;
                else if (stableCount >= 2) f *= 0.85;
                else if (stableCount == 0) f *= 1.3;
                if (score < lastScore - 25) f *= 1.2;
            }
            long long optimum = (long long)(timeLimitMs * f);
            long long cap = hardLimitMs * 9 / 10;
            if (optimum > cap) optimum = cap;
            if (!wasPondering && elapsed >= optimum) break;
        } else if (!wasPondering && elapsed >= timeLimitMs) break;
        if (!ponderFlag && abs(score) >= MATE_THRESHOLD) break;
    }

    auto now = chrono::steady_clock::now();
    long long elapsed = chrono::duration_cast<chrono::milliseconds>(now.time_since_epoch()).count() - searchStartTimeMs.load();
    stats.nodes = nodeCount;
    stats.depth = depthReached;
    stats.timeMs = elapsed;
    stats.nps = elapsed>0 ? ((double)nodeCount / (elapsed/1000.0)) : (double)nodeCount;
    stats.score = reported(prevScore);

    // Stopped before the first iteration completed: fall back to the best fully searched root move
    // of the partial iteration instead of the first pseudo-legal move in generation order.
    if (globalBestMove.from < 0 && rootBestValid) globalBestMove = rootBestMove;

    // No root move completed either (stop raced the very start of the search): use the table's
    // best move for this position from an earlier search, if it is legal here.
    if (globalBestMove.from < 0) {
        const uint64_t key = ttKey(board);
        const TTEntry e = probeTT(key, &board);
        if (e.key == key && e.best.from != -1) {
            vector<Move> legal;
            generateLegalMoves(board, legal);
            for (const Move& lm : legal) {
                if (restrictRootMoves && find(rootSearchMoves.begin(), rootSearchMoves.end(), lm) == rootSearchMoves.end()) continue;
                if (lm == e.best) { globalBestMove = lm; break; }
            }
        }
    }

    // Still nothing (cold table and the stop landed before even one root move finished):
    // choose the legal move with the best static evaluation after the move, rather than the
    // first move in generation order. A handful of evaluations, so this stays prompt.
    if (globalBestMove.from < 0) {
        vector<Move> legal;
        generateLegalMoves(board, legal);
        int bestScore = -INF_SCORE;
        for (const Move& lm : legal) {
            if (restrictRootMoves && find(rootSearchMoves.begin(), rootSearchMoves.end(), lm) == rootSearchMoves.end()) continue;
            Undo u; makeMove(board, lm, u);
            int s;
            vector<Move> replies;
            generateLegalMoves(board, replies);
            if (replies.empty()) s = isInCheck(board, board.side) ? MATE_VALUE : 0;  // mate, or stalemate
            else s = -evaluate(board);   // side to move has flipped after makeMove
            unmakeMove(board, lm, u);
            if (s > bestScore) { bestScore = s; globalBestMove = lm; }
        }
    }

    if (globalBestMove.from < 0) {
        MoveList ml; generateMoves(board, ml, false);
        for (int i=0;i<ml.count;i++){
            if (restrictRootMoves && find(rootSearchMoves.begin(), rootSearchMoves.end(), ml.moves[i]) == rootSearchMoves.end()) continue;
            Undo u; makeMove(board, ml.moves[i], u);
            int mover = 1-board.side;
            bool ok = !isSquareAttacked(board, kingSquare(board,mover), board.side);
            unmakeMove(board, ml.moves[i], u);
            if (ok) { globalBestMove = ml.moves[i]; break; }
        }
    }
    return globalBestMove;
}

#ifdef USE_SYZYGY
// Match Fathom results to the engine's legal moves, including underpromotions.
static bool tbMatches(unsigned result, const Move& m) {
    if (TB_GET_FROM(result) != unsigned(m.from) || TB_GET_TO(result) != unsigned(m.to)) return false;
    unsigned promotion = (m.flag == PROMOTION || m.flag == PROMO_CAPTURE)
        ? TB_PROMOTES_QUEEN + PT_QUEEN - typeOf(m.promo) : TB_PROMOTES_NONE;
    return TB_GET_PROMOTES(result) == promotion && bool(TB_GET_EP(result)) == (m.flag == EP_CAPTURE);
}

// Fathom root probes (including conversion search) run before helpers start.
struct TbCandidate {
    Move move;
    int distance;
};

// Keep every move with the best outcome. DTZ orders the candidates, but a
// capture (even of our own queen) is not the same thing as a checkmate.
static vector<TbCandidate> tbCandidates(Board& b, bool root, bool& dtz, int& score) {
    vector<Move> legal;
    generateLegalMoves(b, legal);
    if (legal.empty()) return {};
    unsigned results[TB_MAX_MOVES];
    const unsigned result = tb_probe_root(b.colorBB[WHITE], b.colorBB[BLACK],
        b.pieceBB[WK]|b.pieceBB[BK], b.pieceBB[WQ]|b.pieceBB[BQ], b.pieceBB[WR]|b.pieceBB[BR],
        b.pieceBB[WB]|b.pieceBB[BB], b.pieceBB[WN]|b.pieceBB[BN], b.pieceBB[WP]|b.pieceBB[BP],
        tbRule50 ? b.halfmoveClock : 0, 0, tbEpSquare(b), b.side == WHITE, results);
    dtz = result != TB_RESULT_FAILED;
    // With a running clock WDL alone cannot tell us which moves beat the deadline.
    if (!dtz && (!root || (tbRule50 && b.halfmoveClock != 0) || tbProbeWDL(b) == TB_RESULT_FAILED)) return {};
    vector<TbCandidate> best;
    int bestRank = -1;
    for (const Move& m : legal) {
        if (root && restrictRootMoves && find(rootSearchMoves.begin(), rootSearchMoves.end(), m) == rootSearchMoves.end()) continue;
        int wdl = TB_DRAW, distance = 0;
        if (dtz) {
            const unsigned* entry = results;
            while (entry != end(results) && *entry != TB_RESULT_FAILED && !tbMatches(*entry, m)) ++entry;
            if (entry == end(results) || *entry == TB_RESULT_FAILED) return {};
            wdl = TB_GET_WDL(*entry);
            distance = TB_GET_DTZ(*entry);
        }
        Undo u;
        makeMove(b, m, u);
        const bool mate = isInCheck(b, b.side) && !hasLegalMove(b);
        const bool repetition = count(positionHistory.begin(), positionHistory.end(), b.hash) >= 2;
        if (mate) wdl = TB_WIN;
        else if (repetition) wdl = TB_DRAW;
        else if (!dtz) {
            unsigned child = tbProbeWDL(b);
            if (child == TB_RESULT_FAILED) { unmakeMove(b, m, u); return {}; }
            wdl = TB_WIN - child; // side to move has changed
        }
        unmakeMove(b, m, u);
        int rank = mate ? TB_WIN + 1 : wdl;
        if (rank > bestRank) {
            bestRank = rank;
            best.clear();
            score = mate ? MATE_VALUE - 1 : tbScore(wdl);
        }
        if (rank == bestRank) best.push_back({m, distance});
    }
    if (best.empty()) return {};
    tbHits.fetch_add(1, memory_order_relaxed);
    stable_sort(best.begin(), best.end(), [bestRank](const TbCandidate& a, const TbCandidate& b) {
        return bestRank > TB_DRAW ? a.distance < b.distance : a.distance > b.distance;
    });
    return best;
}

// Bounded AND/OR proof, independent of NNUE, TT bounds and WDL cutoffs.
// A single legal escape refutes a candidate. Only actual mate ends a proof;
// otherwise we retain the original DTZ fallback, even on stop or missing data.
struct TbMateSearch {
    SearchStats& stats;
    const chrono::steady_clock::time_point deadline;
    const uint64_t limit;

    bool expired() const {
        return stopFlag || stats.nodes >= limit || chrono::steady_clock::now() >= deadline;
    }

    Move solution = NO_MOVE;

    bool prove(Board& b, int left, bool attacking, const vector<TbCandidate>* root = nullptr) {
        if (expired()) return false;
        ++stats.nodes;
        if (!attacking && isInCheck(b, b.side) && !hasLegalMove(b)) return true;
        if (!left || (tbRule50 && b.halfmoveClock >= 100) || isRepetition(b)) return false;

        auto child = [&](const Move& move) {
            Undo undo;
            makeMove(b, move, undo);
            positionHistory.push_back(b.hash);
            bool forced = prove(b, left - 1, !attacking);
            positionHistory.pop_back();
            unmakeMove(b, move, undo);
            return forced;
        };
        if (!attacking) {
            vector<Move> replies;
            generateLegalMoves(b, replies);
            // Try captures first: a defender can often refute the short mate
            // immediately by taking an offered piece. Still verify every reply.
            partition(replies.begin(), replies.end(), [](Move m) { return m.captured != EMPTY; });
            for (const Move& reply : replies)
                if (!child(reply)) return false;
            return !replies.empty(); // stalemate
        }

        // The last attacking move only needs a legality and mate test. Avoid
        // probing all successor tables, especially on slow storage.
        if (left == 1) {
            MoveList list;
            generateMoves(b, list, false);
            for (int i = 0; i < list.count && !expired(); ++i) {
                Undo undo;
                makeMove(b, list.moves[i], undo);
                bool mate = !isInCheck(b, 1-b.side) && isInCheck(b, b.side) && !hasLegalMove(b);
                unmakeMove(b, list.moves[i], undo);
                if (mate) return true;
            }
            return false;
        }
        bool dtz;
        int score = 0;
        vector<TbCandidate> moves;
        if (!root) {
            moves = tbCandidates(b, false, dtz, score);
            if (score <= 0) return false;
        }
        for (const auto& candidate : root ? *root : moves) {
            // A mate must reach a reset or mate within the remaining horizon.
            if (candidate.distance > left || expired()) break;
            if (child(candidate.move)) {
                if (root) solution = candidate.move;
                return true;
            }
        }
        return false;
    }
};

static vector<Move> tbRoot(Board& b, SearchStats& stats) {
    if (!tbUsable(b) || insufficientMaterial(b) || (tbRule50 && b.halfmoveClock >= 100)) return {};
    LazyNN lazyNN(b);
    bool dtz = false;
    auto candidates = tbCandidates(b, true, dtz, stats.score);
    if (candidates.empty()) return {};
    if (uciMode) cout << "info string Syzygy root " << (dtz ? "DTZ" : "WDL (no DTZ)") << endl;
    if (!dtz) {
        // WDL only: let the ordinary search break ties between eligible moves.
        vector<Move> moves;
        for (const auto& c : candidates) moves.push_back(c.move);
        return moves;
    }
    if (stats.score == TB_WIN_SCORE) {
        // At most six moves to mate, an eighth of the planned time, and a small
        // node cap even for untimed searches. Never start parallel helpers here.
        auto deadline = chrono::steady_clock::time_point(chrono::milliseconds(
            searchStartTimeMs.load() + min(750LL, timeLimitMs / 8)));
        constexpr uint64_t maxNodes = 1536;
        TbMateSearch search{stats, deadline, nodeLimit ? min(nodeLimit, maxNodes) : maxNodes};
        for (int depth = 3; depth <= min(11, searchMaxDepth) && !search.expired(); depth += 2) {
            if (candidates.front().distance > depth) continue;
            if (search.prove(b, depth, true, &candidates)) {
                stats.depth = depth;
                stats.score = MATE_VALUE - depth;
                return {search.solution};
            }
        }
    }
    return {candidates.front().move};
}
#endif

// One search, with (Threads - 1) helpers filling the table on the way. The answer and its score are
// the main thread's own; the helpers leave their bounds and best moves in the shared table.
Move runSearch(Board& board, long long timeMs, SearchStats& stats){
    prepareSearch(timeMs);
    int rootOutcome = EVAL_NONE;
#ifdef USE_SYZYGY
    stats = SearchStats{};
    auto candidates = tbRoot(board, stats);
    if (candidates.size() == 1) {
        stats.depth = max(1, stats.depth);
        stats.timeMs = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now().time_since_epoch()).count() - searchStartTimeMs.load();
        stats.nps = stats.nodes * 1000.0 / max(1LL, stats.timeMs);
        if (uciMode) cout << "info depth " << stats.depth << " score " << formatUciScore(stats.score) << " time " << stats.timeMs
                          << " nodes " << stats.nodes << " tbhits " << tbHits.load() << " pv " << moveToStr(candidates.front()) << endl;
        return candidates.front();
    }
    const bool filtered = !candidates.empty();
    const bool previouslyRestricted = restrictRootMoves;
    if (filtered) {
        rootOutcome = stats.score;
        restrictRootMoves = true;
        rootSearchMoves.swap(candidates);
    }
#endif
    const int nThreads = searchThreads < 1 ? 1 : (searchThreads > MAX_THREADS ? MAX_THREADS : searchThreads);
    for (int i = 1; i < nThreads; ++i) {
        workers[i].start([board, i]() mutable {
            threadId = i;
            board.nnLazy = false;         // nothing pending: a stale pointer here belongs to another thread
            board.nnPend.valid = false;
            SearchStats helperStats;
            searchRoot(board, helperStats, false);
        });
    }
    Move best = searchRoot(board, stats, true, rootOutcome);
    if (nThreads > 1) {
        stopFlag = true; // main search finished (mate, soft budget, or depth)
        for (int i = 1; i < nThreads; ++i) workers[i].wait();
    }
#ifdef USE_SYZYGY
    if (filtered) {
        rootSearchMoves.swap(candidates);
        restrictRootMoves = previouslyRestricted;
    }
#endif
    stats.nodes = totalSearchNodes();
    stats.nps = stats.timeMs > 0 ? ((double)stats.nodes * 1000.0 / stats.timeMs) : (double)stats.nodes;
    return best;
}

// ============================================================================
// UI helpers
// ============================================================================
string sqToStr(int sq){ string s; s += char('a'+fileOf(sq)); s += char('1'+rankOf(sq)); return s; }
int strToSq(const string& s){ int f=s[0]-'a'; int r=s[1]-'1'; return r*8+f; }

string moveToStr(const Move& m){
    if (m.from < 0 || m.to < 0) return "0000";
    string s = sqToStr(m.from) + sqToStr(m.to);
    if (m.flag==PROMOTION || m.flag==PROMO_CAPTURE) {
        int t = typeOf(m.promo);
        char c = (t==PT_QUEEN)?'q':(t==PT_ROOK)?'r':(t==PT_BISHOP)?'b':'n';
        s += c;
    }
    return s;
}

string sqName(int sq){ string s; s += char('a' + fileOf(sq)); s += char('1' + rankOf(sq)); return s; }

// Position -> FEN. The engine itself never needed this, but the match harness does: a handful of
// fixed opening positions makes every game at a fixed node budget identical, so a "200 game" match
// is really a handful of games counted repeatedly.
string fenOf(const Board& b){
    const char* letters = "PNBRQKpnbrqk";
    string s;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            const int pc = b.mailbox[r*8+f];
            if (pc == EMPTY) { ++empty; continue; }
            if (empty) { s += char('0' + empty); empty = 0; }
            s += letters[pc];
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += (b.side == WHITE) ? " w " : " b ";
    string cast;
    if (b.castleRights & WK_SIDE) cast += 'K';
    if (b.castleRights & WQ_SIDE) cast += 'Q';
    if (b.castleRights & BK_SIDE) cast += 'k';
    if (b.castleRights & BQ_SIDE) cast += 'q';
    s += cast.empty() ? "-" : cast;
    s += ' ';
    s += (b.epSquare >= 0) ? sqName(b.epSquare) : string("-");
    s += ' ' + to_string(b.halfmoveClock) + ' ' + to_string(b.fullmoveNumber);
    return s;
}

void printBoard(const Board& b){
    const char* letters = "PNBRQKpnbrqk";
    cout << "\n";
    for (int r=7; r>=0; r--){
        cout << (r+1) << "   ";
        for (int f=0; f<8; f++){
            int sq=r*8+f;
            int pc=b.mailbox[sq];
            cout << (pc==EMPTY ? '.' : letters[pc]) << ' ';
        }
        cout << "\n";
    }
    cout << "\n    a b c d e f g h\n\n";
    cout << (b.side==WHITE ? "White" : "Black") << " to move.";
    if (isInCheck(b, b.side)) cout << "  (in check)";
    cout << "\n";
}

bool parseUserMove(Board& b, const vector<Move>& legal, const string& input, Move& out){
    if (input.size()!=4 && input.size()!=5) return false;
    (void)b;
    for (char c : input) if (c<' ') return false;
    if (input[0]<'a'||input[0]>'h') return false;
    if (input[2]<'a'||input[2]>'h') return false;
    if (input[1]<'1'||input[1]>'8') return false;
    if (input[3]<'1'||input[3]>'8') return false;
    int from = strToSq(input.substr(0,2));
    int to = strToSq(input.substr(2,2));
    char promoChar = 0;
    if (input.size()>=5) promoChar = tolower((unsigned char)input[4]);
    for (const Move& m : legal) {
        if (m.from!=from || m.to!=to) continue;
        bool isPromo = (m.flag==PROMOTION || m.flag==PROMO_CAPTURE);
        if (!isPromo && promoChar==0) { out=m; return true; }
        if (isPromo && promoChar!=0) {
            int t = typeOf(m.promo);
            char c = (t==PT_QUEEN)?'q':(t==PT_ROOK)?'r':(t==PT_BISHOP)?'b':'n';
            if (c==promoChar) { out=m; return true; }
        }
    }
    return false;
}

// ============================================================================
// UCI and Main
// ============================================================================
// Parse `fen` into `b`. Returns false and leaves `b` COMPLETELY UNTOUCHED on any error, so callers
// must check the result before using the board (an untouched/default Board has no king, and
// kingSquare() on it is undefined).
bool parseFen(Board& b, const string& fen) {
    istringstream input(fen);
    string placement, turn, castle, ep, half, full, extra;
    if (!(input >> placement >> turn >> castle >> ep)) return false;
    Board tmp{};
    fill(begin(tmp.mailbox), end(tmp.mailbox), EMPTY);
    int rank = 7, file = 0;
    const string pieces = "PNBRQKpnbrqk";
    for (char c : placement) {
        if (c == '/') { if (file != 8 || rank == 0) return false; --rank; file = 0; continue; }
        if (c >= '1' && c <= '8') { file += c - '0'; if (file > 8) return false; continue; }
        size_t pc = pieces.find(c);
        if (pc == string::npos || file >= 8) return false;
        int sq = rank * 8 + file++;
        tmp.mailbox[sq] = (int)pc;
        tmp.pieceBB[pc] |= sqBB(sq);
    }
    if (rank != 0 || file != 8 || (turn != "w" && turn != "b")) return false;
    if (popcount(tmp.pieceBB[WK]) != 1 || popcount(tmp.pieceBB[BK]) != 1 ||
        popcount(tmp.pieceBB[WP]) > 8 || popcount(tmp.pieceBB[BP]) > 8 ||
        ((tmp.pieceBB[WP] | tmp.pieceBB[BP]) & (RANK_MASKS[0] | RANK_MASKS[7]))) return false;
    tmp.side = turn == "w" ? WHITE : BLACK;
    tmp.castleRights = 0;
    if (castle != "-") for (char c : castle) {
        int right = c == 'K' ? WK_SIDE : c == 'Q' ? WQ_SIDE : c == 'k' ? BK_SIDE : c == 'q' ? BQ_SIDE : 0;
        if (!right || (tmp.castleRights & right)) return false;
        tmp.castleRights |= right;
    }
    if (((tmp.castleRights & (WK_SIDE | WQ_SIDE)) && tmp.mailbox[4] != WK) ||
        ((tmp.castleRights & (BK_SIDE | BQ_SIDE)) && tmp.mailbox[60] != BK) ||
        ((tmp.castleRights & WK_SIDE) && tmp.mailbox[7] != WR) ||
        ((tmp.castleRights & WQ_SIDE) && tmp.mailbox[0] != WR) ||
        ((tmp.castleRights & BK_SIDE) && tmp.mailbox[63] != BR) ||
        ((tmp.castleRights & BQ_SIDE) && tmp.mailbox[56] != BR)) return false;
    tmp.epSquare = -1;
    if (ep != "-") {
        if (ep.size()!=2 || ep[0]<'a' || ep[0]>'h' || ep[1] != (tmp.side == WHITE ? '6' : '3')) return false;
        tmp.epSquare = (ep[1]-'1') * 8 + ep[0]-'a';
        int cap = tmp.epSquare + (tmp.side == WHITE ? -8 : 8);
        if (tmp.mailbox[tmp.epSquare] != EMPTY || tmp.mailbox[cap] != makePiece(1-tmp.side, PT_PAWN)) return false;
    }
    tmp.halfmoveClock = 0; tmp.fullmoveNumber = 1;
    auto parseClock = [](const string& text, int minValue, int& out) {
        if (text.empty() || text.size() > 7) return false;
        int n = 0;
        for (char c : text) { if (c < '0' || c > '9') return false; n = n*10 + (c-'0'); }
        if (n < minValue || n > 1000000) return false;
        out = n; return true;
    };
    if (input >> half) {
        if (!parseClock(half, 0, tmp.halfmoveClock) || !(input >> full) || !parseClock(full, 1, tmp.fullmoveNumber) || (input >> extra)) return false;
    }
    updateOccupancies(tmp);
    if (popcount(tmp.colorBB[WHITE]) > 16 || popcount(tmp.colorBB[BLACK]) > 16 ||
        isSquareAttacked(tmp, kingSquare(tmp, 1-tmp.side), tmp.side)) return false;
    tmp.hash = computeHash(tmp);
    b = tmp;
    NNUE::refresh(b);
    return true;
}

void searchThreadFunc(Board board, long long budgetMs) {
    SearchStats stats;
    // Explicit search limits and searchmoves must not be bypassed by the book.
    Move best = (bypassBook || tbUsable(board)) ? NO_MOVE : probeBook(board);
    if (best.from != -1) {
        // Wait if pondering
        while (ponderFlag) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (uciMode) {
            cout << "bestmove " << moveToStr(best) << endl;
        } else {
            cout << "\nBook move played: " << moveToStr(best) << "\n";
            cout << "----------------------------------------\n";
        }
        return;
    }
    
    best = runSearch(board, budgetMs, stats);
    
    // If search finished extremely fast or hit depth limit while pondering
    while (ponderFlag) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    
    if (uciMode) {
        if (nodeLimit) {
            cout << "info nodes " << stats.nodes;
#ifdef USE_SYZYGY
            cout << " tbhits " << tbHits.load(memory_order_relaxed);
#endif
            cout << endl;
        }
        cout << "bestmove " << moveToStr(best) << endl;
    } else {
        cout << "\nEngine plays: " << moveToStr(best) << "\n";
        cout << "----------------------------------------\n";
        cout << "Depth reached : " << stats.depth << "\n";
        cout << "Nodes searched: " << stats.nodes << "\n";
        cout << "Time taken    : " << stats.timeMs << " ms\n";
        cout << "NPS           : " << (uint64_t)stats.nps << "\n";
        cout << "Score         : " << formatScore(stats.score) << "\n";
        cout << "----------------------------------------\n";
    }
}

// 'perft <depth>': the legal move count for every root move (what other engines call 'divide') and
// then the total, so a wrong number can be narrowed down to one move immediately. The legality test
// and the recursion are the same as the perft() the self-tests use, so the totals match them.
void perftCommand(Board& b, int depth) {
    const auto t0 = chrono::steady_clock::now();
    MoveList list;
    generateMoves(b, list, false);
    uint64_t total = 0;
    int legalMoves = 0;
    for (int i = 0; i < list.count; ++i) {
        const Move m = list.moves[i];
        Undo u;
        makeMove(b, m, u);
        const bool illegal = isSquareAttacked(b, kingSquare(b, 1 - b.side), b.side);
        const uint64_t n = (illegal || depth <= 1) ? (illegal ? 0ULL : 1ULL) : perft(b, depth - 1);
        unmakeMove(b, m, u);
        if (illegal) continue;
        ++legalMoves;
        total += n;
        cout << moveToStr(m) << ": " << n << endl;      // endl flushes, so a long run shows progress
    }
    const long long ms = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - t0).count();
    cout << "\nperft " << depth << " = " << total << "   (" << legalMoves << " root moves, " << ms << " ms, "
         << (long long)(total * 1000.0 / (double)(ms > 0 ? ms : 1)) << " nps)" << endl;
}

void uciLoop(string pending = "") {
    uciMode = true;
    // Pay the thread/TLS startup cost before a clocked go command (main worker plus any helpers
    // the default Threads setting will use).
    for (int i = 0; i < searchThreads && i < MAX_THREADS; ++i) {
        workers[i].start([]{});
        workers[i].wait();
    }

    Board board;
    setupStartPosition(board);
    positionHistory.clear();
    positionHistory.push_back(board.hash);
    
    string line;
    while (true) {
        // 'pending' is a command main() already consumed from stdin (e.g. the first "uci")
        if (!pending.empty()) { line = pending; pending.clear(); }
        else if (!getline(cin, line)) break;
        while (!line.empty() && (line.back()=='\r' || line.back()=='\n')) line.pop_back();
        if (line.empty()) continue;
        stringstream ss(line);
        string token;
        ss >> token;
        // Search uses the TT, histories, network and positionHistory globally.
        // Stop it before any command that mutates these shared objects. Wait for the helper
        // threads too, not just the main worker: they poll stopFlag and exit promptly, and
        // until they are idle a command such as setoption EvalFile / SyzygyPath / Hash or
        // ucinewgame could free or clear state they are still reading or writing.
        if (token == "position" || token == "ucinewgame" || token == "setoption" || token == "go") {
            stopFlag = true;
            ponderFlag = false;
            workers[0].wait();
            for (int i = 1; i < MAX_THREADS; ++i) workers[i].wait();
        }
        if (token == "uci") {
            cout << "id name Single-File C++ Chess Engine" << endl;
            cout << "id author You" << endl;
#ifdef USE_SYZYGY
            cout << "option name SyzygyPath type string default <empty>" << endl;
            cout << "option name SyzygyProbeLimit type spin default 5 min 0 max 7" << endl;
            cout << "option name SyzygyProbeDepth type spin default 1 min 0 max 64" << endl;
            cout << "option name Syzygy50MoveRule type check default true" << endl;
#endif
            cout << "option name Hash type spin default " << TT_DEFAULT_MB << " min 1 max 4096" << endl;
            cout << "option name Threads type spin default " << DEFAULT_THREADS << " min 1 max " << MAX_THREADS << endl;
            cout << "option name LMRDivisor type spin default " << optLMRDiv100 << " min 120 max 400" << endl;
            cout << "option name FutilityMargin type spin default " << optFutilityMargin << " min 40 max 300" << endl;
            cout << "option name RFPMargin type spin default " << optRFPMargin << " min 40 max 300" << endl;
            cout << "option name NullMoveBase type spin default " << optNullMoveBase << " min 1 max 6" << endl;
            cout << "option name AspirationWindow type spin default " << optAspirationWindow << " min 5 max 100" << endl;
            cout << "option name SeePruneCoeff type spin default " << optSeePruneCoeff << " min 0 max 300" << endl;
            cout << "option name QuietSeeCoeff type spin default " << optQuietSeeCoeff << " min 0 max 80" << endl;
            cout << "option name HistPruneCoeff type spin default " << optHistPruneCoeff << " min 500 max 8000" << endl;
            cout << "option name Ponder type check default false" << endl;
            cout << "option name UseNNUE type check default true" << endl;
            cout << "option name EvalFile type string default nn-6abd563d6cfa.nnue" << endl;
            cout << "info string " << (NNUE::enabled ? "NNUE active: " + NNUE::loadedPath : "NNUE inactive: classical evaluation") << endl;
            cout << "uciok" << endl;
        } else if (token == "isready") {
            ttEnsure();
            cout << "readyok" << endl;
        } else if (token == "memcap") {
            // Diagnostic only: reports what the Hash cap would do. Allocates nothing.
            const long long available = memAvailableMB();
            const int cap = hashCapMB(available);
            if (available <= 0)
                cout << "info string memcap: " << meminfoPath()
                     << " has no readable MemAvailable: no Hash cap on this platform" << endl;
            else
                cout << "info string memcap: MemAvailable " << available << " MB, Hash cap " << cap
                     << " MB (" << (100 / HASH_CAP_DIVISOR) << "% of MemAvailable), Hash now "
                     << ttSizeMB() << " MB; this command allocates nothing" << endl;
        } else if (token == "ucinewgame") {
            ++historyEpoch;
            searchAge = 0;                       // entries are all invalidated below; restart the age counter too
            ttClear();
            positionHistory.clear();
            positionHistory.push_back(board.hash);
        } else if (token == "setoption") {
            string w, name, value;
            ss >> w;                                           // "name"
            while (ss >> w && w != "value") name += (name.empty() ? "" : " ") + w;
            getline(ss, value);
            size_t a = value.find_first_not_of(" \t");
            value = (a == string::npos) ? "" : value.substr(a);
#ifdef USE_SYZYGY
            if (name == "SyzygyPath" || name == "SyzygyProbeLimit" ||
                name == "SyzygyProbeDepth" || name == "Syzygy50MoveRule") {
                try {
                    if (name == "SyzygyPath") {
                        const string message = tbSetPath(value);
                        cout << "info string " << message << endl;
                    }
                    else if (name == "SyzygyProbeLimit") tbLimit = clamp(stoi(value), 0, 7);
                    else if (name == "SyzygyProbeDepth") tbDepth = clamp(stoi(value), 0, 64);
                    else {
                        for (char& c : value) c = tolower((unsigned char)c);
                        if (value != "true" && value != "false" && value != "1" && value != "0") continue;
                        tbRule50 = value == "true" || value == "1";
                    }
                } catch (const exception&) { cout << "info string Invalid " << name << endl; continue; }
                // Cached bounds and learned corrections may depend on the old TB policy.
                ttClear();
                ++historyEpoch;
                continue;
            }
#endif
            if (name == "Hash") {
                long long mb = (long long)TT_DEFAULT_MB;
                try { mb = max(1LL, min(4096LL, stoll(value))); } catch (...) {}
                const long long available = memAvailableMB();
                const int cap = hashCapMB(available);
                if (cap > 0 && mb > cap) {
                    cout << "info string Hash capped to " << cap << " MB (requested " << mb
                         << " MB, available " << available << " MB)" << endl;
                    mb = cap;
                }
                try { ttResize((size_t)mb); cout << "info string Hash set to " << ttSizeMB() << " MB" << endl; }
                catch (const std::exception&) { cout << "info string Hash allocation failed, keeping " << ttSizeMB() << " MB" << endl; }
            } else if (name == "Threads") {
                int n = DEFAULT_THREADS;
                try { n = (int)max(1LL, min((long long)MAX_THREADS, stoll(value))); } catch (...) {}
                for (int i = searchThreads; i < n; ++i) {
                    workers[i].start([]{});
                    workers[i].wait();
                }
                searchThreads = n;
                cout << "info string Threads set to " << n << endl;
            } else if (name == "LMRDivisor" || name == "FutilityMargin" || name == "RFPMargin" ||
                       name == "NullMoveBase" || name == "AspirationWindow" || name == "SeePruneCoeff" ||
                       name == "QuietSeeCoeff" || name == "HistPruneCoeff") {
                // SPSA-tunable search constants (see tune.py). Applied immediately;
                // LMRDivisor also rebuilds the reduction table.
                int* target = nullptr;
                int lo = 0, hi = 0;
                if (name == "LMRDivisor")            { target = &optLMRDiv100;        lo = 120; hi = 400; }
                else if (name == "FutilityMargin")   { target = &optFutilityMargin;   lo = 40;  hi = 300; }
                else if (name == "RFPMargin")        { target = &optRFPMargin;        lo = 40;  hi = 300; }
                else if (name == "NullMoveBase")     { target = &optNullMoveBase;     lo = 1;   hi = 6; }
                else if (name == "AspirationWindow") { target = &optAspirationWindow; lo = 5;   hi = 100; }
                else if (name == "SeePruneCoeff")    { target = &optSeePruneCoeff;    lo = 0;   hi = 300; }
                else if (name == "QuietSeeCoeff")    { target = &optQuietSeeCoeff;    lo = 0;   hi = 80; }
                else                                 { target = &optHistPruneCoeff;   lo = 500; hi = 8000; }
                try {
                    *target = clamp(stoi(value), lo, hi);
                    if (name == "LMRDivisor") buildLMRTable();
                    cout << "info string " << name << " set to " << *target << endl;
                } catch (...) { cout << "info string Invalid " << name << endl; }
            } else if (name == "Ponder") {
                // Accepted for GUI compatibility; whether we ponder is decided by 'go ponder'.
            } else if (name == "UseNNUE") {
                string v = value; for (auto& ch : v) ch = tolower((unsigned char)ch);
                NNUE::useNNUE = (v == "true" || v == "1" || v == "on");
                NNUE::updateEnabled();
                NNUE::refresh(board);
                ttClear();
                ++historyEpoch;
                cout << "info string NNUE " << (NNUE::enabled ? "active" : "inactive") << endl;
            } else if (name == "EvalFile") {
                string err;
                if (NNUE::load(value, err)) {
                    NNUE::refresh(board);
                    ttClear();
                    ++historyEpoch;
                    cout << "info string NNUE loaded from " << NNUE::loadedPath << endl;
                }
                else cout << "info string NNUE load failed: " << err << endl;
            }
            (void)value;
        } else if (token == "position") {
            string opt;
            ss >> opt;
            bool hasMoves = false;
            if (opt == "startpos") {
                setupStartPosition(board);
                string t;
                if (ss >> t && t == "moves") hasMoves = true;
            } else if (opt == "fen") {
                string fen = "", f;
                while (ss >> f) {                    // read FEN fields until "moves" (or end of line)
                    if (f == "moves") { hasMoves = true; break; }
                    fen += f + " ";
                }
                if (!parseFen(board, fen)) { cout << "info string invalid FEN" << endl; continue; }
            } else { cout << "info string invalid position command" << endl; continue; }
            positionHistory.clear();
            positionHistory.push_back(board.hash);
            
            if (hasMoves) {
                // A GUI replays the game on every turn, on the player's clock.
                // Check king safety only for the requested pseudo-legal move,
                // not by applying NNUE updates for every possible alternative.
                string moveToken;
                vector<Move> candidates;
                while (ss >> moveToken) {
                    MoveList list;
                    generateMoves(board, list, false);
                    candidates.assign(list.moves, list.moves + list.count);
                    Move m = NO_MOVE;
                    if (parseUserMove(board, candidates, moveToken, m)) {
                        Undo u;
                        makeMove(board, m, u);
                        if (!isInCheck(board, 1-board.side)) {
                            positionHistory.push_back(board.hash);
                            continue;
                        }
                        unmakeMove(board, m, u);
                    }
                    cout << "info string invalid move " << moveToken << endl;
                    break;
                }
            }
        } else if (token == "perft") {
            long long depth = 0;
            if (!(ss >> depth) || depth < 1) { cout << "info string usage: perft <depth>" << endl; continue; }
            if (depth > 15) { cout << "info string perft depth limited to 15" << endl; depth = 15; }
            perftCommand(board, (int)depth);
        } else if (token == "ponderhit") {
            // Only reset the search clock when transitioning out of a real ponder search;
            // a stray ponderhit during normal search must not extend the time budget.
            if (ponderFlag.load()) {
                searchStartTimeMs = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now().time_since_epoch()).count();
                ponderFlag = false;
            }
        } else if (token == "go") {
            long long wtime = 0, btime = 0, winc = 0, binc = 0, movetime = 0, movestogo = 0;
            int requestedDepth = MAX_SEARCH_DEPTH;
            int mateDepth = MAX_SEARCH_DEPTH;
            nodeLimit = 0; rootSearchMoves.clear(); restrictRootMoves = false;
            bool isPonder = false, isInfinite = false, hasClock = false, hasDepth = false, hasMoveTime = false;
            vector<string> args; string param;
            while (ss >> param) args.push_back(param);
            auto isGoKeyword = [](const string& t) {
                return t == "wtime" || t == "btime" || t == "winc" || t == "binc" || t == "movetime" ||
                       t == "movestogo" || t == "depth" || t == "nodes" || t == "mate" ||
                       t == "ponder" || t == "infinite" || t == "searchmoves";
            };
            vector<Move> legal;
            for (size_t i=0; i<args.size(); ++i) {
                param = args[i];
                if (param == "ponder") isPonder = true;
                else if (param == "infinite") isInfinite = true;
                else if (param == "searchmoves") {
                    restrictRootMoves = true; generateLegalMoves(board, legal);
                    while (i+1 < args.size() && !isGoKeyword(args[i+1])) {
                        Move m = NO_MOVE; ++i;
                        if (parseUserMove(board, legal, args[i], m)) rootSearchMoves.push_back(m);
                        else cout << "info string invalid searchmove " << args[i] << endl;
                    }
                } else if (i+1 < args.size() && (param == "wtime" || param == "btime" || param == "winc" ||
                           param == "binc" || param == "movetime" || param == "movestogo" || param == "depth" || param == "nodes" || param == "mate")) {
                    long long v = 0;
                    try { v = min(1000000000LL, max(0LL, stoll(args[++i]))); } catch (...) { v = 0; }
                    if (param == "wtime") { wtime = v; hasClock = true; }
                    else if (param == "btime") { btime = v; hasClock = true; }
                    else if (param == "winc") winc = v;
                    else if (param == "binc") binc = v;
                    else if (param == "movetime") { movetime = v; hasMoveTime = true; }
                    else if (param == "movestogo") movestogo = v;
                    else if (param == "depth") { requestedDepth = (int)min((long long)MAX_SEARCH_DEPTH, max(1LL, v)); hasDepth = true; }
                    else if (param == "mate") { mateDepth = (int)clamp(2*v-1, 1LL, (long long)MAX_SEARCH_DEPTH); hasDepth = true; }
                    else if (param == "nodes") nodeLimit = (uint64_t)max(1LL, v);
                }
            }
            searchMaxDepth = min(requestedDepth, mateDepth);
            // No legal searchmoves given: search every move instead of answering 0000.
            if (rootSearchMoves.empty()) restrictRootMoves = false;
            // Analysis (go infinite) must search, not answer from the book.
            bypassBook = hasDepth || nodeLimit || restrictRootMoves || isInfinite;
            nextHardLimitMs = 0; nextSoftScaling = false;
            long long timeLimit = 1000;
            if (hasMoveTime) {
                timeLimit = max(1LL, movetime);
            } else if (hasClock) {
                long long time_left = (board.side == WHITE) ? wtime : btime;
                long long inc = (board.side == WHITE) ? winc : binc;
                long long divisor = (movestogo > 0) ? min(movestogo, 40LL) + 1 : 20;
                timeLimit = time_left / divisor + inc / 2;
                // never plan on more than about half of the remaining clock (with a small safety margin),
                // otherwise a big increment / tiny clock can lose on time
                long long cap = max(1LL, time_left / 2 - min(20LL, time_left / 4));
                if (timeLimit > cap) timeLimit = cap;
                timeLimit = max(timeLimit, min(5LL, cap));
                // clock game: allow up to 3x the planned time (but never more than 1/5 of the clock) to finish a promising iteration
                long long hard = min(timeLimit * 3, time_left / 5);
                nextHardLimitMs = (hard > timeLimit) ? hard : 0;
                nextSoftScaling = true;
            } else {
                timeLimit = (hasDepth || nodeLimit || isInfinite || isPonder) ? 1000000000LL : 5000;
            }
            if (hasMoveTime) { nextHardLimitMs = 0; nextSoftScaling = false; }
            
            ttEnsure();
            stopFlag = false;
            ponderFlag = isPonder || isInfinite;
            workers[0].start([board, timeLimit, game = positionHistory] {
                positionHistory = game; // UCI parser and worker have distinct TLS
                searchThreadFunc(board, timeLimit);
            });
        } else if (token == "stop") {
            stopFlag = true;
            ponderFlag = false;
            workers[0].wait();
        } else if (token == "quit") {
            stopFlag = true;
            ponderFlag = false;
            workers[0].wait();
            break;
        }
    }
    // On EOF, also stop an infinite/pondering search before waiting for its worker.
    stopFlag = true;
    ponderFlag = false;
    workers[0].wait();
}

int interactiveMain() {
    cout << "=================================================\n";
    cout << "        Single-File C++ Chess Engine\n";
    cout << "=================================================\n\n";

    {
        Board testBoard;
        setupStartPosition(testBoard);
        cout << "Running move-generator self-test (perft 4 from start position)...\n";
        uint64_t n = perft(testBoard, 4);
        if (n==197281ULL) cout << "Self-test PASSED (" << n << " nodes).\n\n";
        else cout << "WARNING: self-test result mismatch! Expected 197281, got " << n << "\n\n";
    }

    Board board;
    setupStartPosition(board);

    int userColor = WHITE;
    double timeSeconds = 3.0;

    string line;
    while (true) {
        cout << "Play as White or Black? (w/b): ";
        if (!getline(cin, line)) return 0;
        if (line.empty()) continue;
        char c = tolower((unsigned char)line[0]);
        if (c=='w') { userColor = WHITE; break; }
        if (c=='b') { userColor = BLACK; break; }
        cout << "Please enter 'w' or 'b'.\n";
    }

    while (true) {
        cout << "Engine thinking time per move in seconds (e.g. 3): ";
        if (!getline(cin, line)) return 0;
        try {
            double v = stod(line);
            if (v>0.01) { timeSeconds = v; break; }
        } catch(...) {}
        cout << "Please enter a positive number.\n";
    }

    cout << "\nStarting game. Enter moves in coordinate form, e.g. e2e4 or e7e8q.\n";
    cout << "Type 'moves' to list legal moves, 'quit' to exit.\n";

    positionHistory.clear();
    positionHistory.push_back(board.hash);

    while (true) {
        printBoard(board);

        vector<Move> legal;
        generateLegalMoves(board, legal);
        bool inChk = isInCheck(board, board.side);

        if (legal.empty()) {
            if (inChk) cout << "\nCheckmate! " << (board.side==WHITE ? "Black" : "White") << " wins.\n";
            else cout << "\nStalemate! The game is a draw.\n";
            break;
        }
        if (board.halfmoveClock>=100) { cout << "\nDraw by 50-move rule.\n"; break; }
        {
            int repCount=0;
            for (uint64_t h : positionHistory) if (h==board.hash) repCount++;
            if (repCount>=3) { cout << "\nDraw by threefold repetition.\n"; break; }
        }
        if (insufficientMaterial(board)) { cout << "\nDraw by insufficient material.\n"; break; }

        if (board.side == userColor) {
            Move chosen = NO_MOVE;
            while (true) {
                cout << "\nYour move: ";
                if (!getline(cin, line)) return 0;
                if (line.empty()) continue;
                string trimmed;
                for (char ch : line) if (!isspace((unsigned char)ch)) trimmed += tolower((unsigned char)ch);
                if (trimmed=="quit" || trimmed=="exit") { cout << "Goodbye!\n"; return 0; }
                if (trimmed=="moves") {
                    cout << "Legal moves:";
                    for (size_t i=0;i<legal.size();i++) cout << " " << moveToStr(legal[i]);
                    cout << "\n";
                    continue;
                }
                if (parseUserMove(board, legal, trimmed, chosen)) break;
                cout << "Invalid move. Try again (or type 'moves').\n";
            }
            Undo u; makeMove(board, chosen, u);
            positionHistory.push_back(board.hash);
        } else {
            stopFlag = false;
            // Run search synchronously in interactive mode for simplicity
            SearchStats stats;
            Move best = tbUsable(board) ? NO_MOVE : probeBook(board);
            if (best.from != -1) {
                cout << "\nBook move played: " << moveToStr(best) << "\n";
            } else {
                cout << "\nEngine is thinking (" << timeSeconds << "s)...\n";
                best = runSearch(board, (long long)(timeSeconds*1000.0), stats);
                cout << "\nEngine plays: " << moveToStr(best) << "\n";
                cout << "----------------------------------------\n";
                cout << "Depth reached : " << stats.depth << "\n";
                cout << "Nodes searched: " << stats.nodes << "\n";
                cout << "Time taken    : " << stats.timeMs << " ms\n";
                cout << "NPS           : " << (uint64_t)stats.nps << "\n";
                cout << "Score         : " << formatScore(stats.score) << "\n";
                cout << "----------------------------------------\n";
            }
            
            Undo u; makeMove(board, best, u);
            positionHistory.push_back(board.hash);
        }
    }

    return 0;
}

void trimStr(string& s) {
    size_t start = s.find_first_not_of(" \t\n\r");
    if (start == string::npos) { s.clear(); return; }
    size_t last = s.find_last_not_of(" \t\n\r");
    s = s.substr(start, last - start + 1);
}

// ----------------------------------------------------------------------------
// "nnuetest" mode:  ./engine nnuetest [netfile] [vectorfile]
// Evaluates every FEN in the vector file with the NNUE code and compares with the expected score.
// ----------------------------------------------------------------------------
int nnueTestMain(int argc, char* argv[]) {
    string netPath = (argc > 2) ? argv[2] : "nnue_512.bin";
    string vecPath = (argc > 3) ? argv[3] : "nnue_test_vectors.txt";
    string err;
    if (!NNUE::load(netPath, err)) { cout << "LOAD FAILED: " << err << endl; return 1; }
    cout << "Loaded " << netPath << " OK" << endl;

    ifstream in(vecPath);
    if (!in) { cout << "cannot open " << vecPath << endl; return 1; }
    string line; int total = 0, exact = 0, maxDiff = 0;
    while (getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        size_t tab = line.find('\t');
        if (tab == string::npos) continue;
        string fen = line.substr(0, tab);
        int expected = atoi(line.substr(tab + 1).c_str());
        Board b{};
        if (!parseFen(b, fen)) { cout << "invalid FEN in test vector: " << fen << endl; return 1; }
        int got = NNUE::evaluate(b);
        int diff = got - expected;
        total++;
        if (diff == 0) exact++;
        maxDiff = std::max(maxDiff, std::abs(diff));
        cout << (diff == 0 ? "OK   " : "DIFF ") << "got " << got << "  expected " << expected
             << "  (" << (diff >= 0 ? "+" : "") << diff << ")  " << fen << "\n";
    }
    cout << "\nPositions: " << total << "   exact matches: " << exact << "   max |diff|: " << maxDiff << endl;
    cout << (total > 0 && maxDiff <= 1 ? "RESULT: PASS" : "RESULT: FAIL") << endl;
    return (total > 0 && maxDiff <= 1) ? 0 : 1;
}

// ----------------------------------------------------------------------------
// "nnuecheck" mode:  ./engine nnuecheck [netfile] [depth]
// Walks the full legal-move tree (like perft) from several tricky positions and, at EVERY node
// (after each make and after each unmake), checks that the incrementally updated accumulators are
// identical to a from-scratch recompute and that both evaluations agree. Also tests null moves.
// ----------------------------------------------------------------------------
static uint64_t chkNodes = 0, chkBad = 0, chkNull = 0;
// The SF19 pre-position is reconstructed from a move only at flush. Check it directly for all
// pseudo-legal moves, including ones the search would discard without ever flushing an update.
static int chkS19Undo(Board& base) {
    MoveList list; generateMoves(base, list, false);
    const auto ref = NNUE::s19MakePosFrom(base.pieceBB);
    for (int i = 0; i < list.count; ++i) {
        const Move& m = list.moves[i];
        Board b = base; b.nnLazy = true; Undo u;
        const uint64_t moves = NNUE::s19StatMoves;
        makeMove(b, m, u);
        const auto pos = NNUE::s19PosBefore(b, m);
        bool ok = b.nnPend.valid && NNUE::s19StatMoves == moves && memcmp(pos.bb, ref.bb, sizeof(pos.bb)) == 0;
        ok = ok && pos.occ == ref.occ && pos.pawnTargets == ref.pawnTargets &&
             pos.minorSliderTargets == ref.minorSliderTargets && pos.queenTargets == ref.queenTargets;
        for (int sq = 0; ok && sq < 64; ++sq)
            if (NNUE::s19PieceBefore(b, m, sq) != base.mailbox[sq]) ok = false;
        unmakeMove(b, m, u);
        if (!ok || b.nnPend.valid || NNUE::s19StatMoves != moves) {
            cout << "MISMATCH SF19 undo reconstruction after " << moveToStr(m) << '\n';
            return -1;
        }
    }
    return list.count;
}
static void chkVerify(Board& b, const char* where, const Move* m) {
    chkNodes++;
    bool ok = NNUE::accumulatorsMatch(b);
    if (ok) ok = (NNUE::evaluateIncremental(b) == NNUE::evaluate(b));
    if (!ok) {
        chkBad++;
        if (chkBad <= 5) cout << "MISMATCH " << where << (m ? " after move " + moveToStr(*m) : string("")) << "\n";
    }
}
static uint64_t chkWalk(Board& b, int depth) {
    if (depth == 0) return 1;
    uint64_t nodes = 0;
    MoveList list; generateMoves(b, list, false);
    for (int i = 0; i < list.count; i++) {
        Undo u; makeMove(b, list.moves[i], u);
        int mover = 1 - b.side;
        if (!isSquareAttacked(b, kingSquare(b, mover), b.side)) {
            chkVerify(b, "make", &list.moves[i]);
            // null-move test: accumulators must be untouched, eval must still match the full recompute
            if (depth == 1 && !isInCheck(b, b.side)) {
                NullUndo nu; makeNullMove(b, nu);
                chkNull++;
                chkVerify(b, "nullmove", nullptr);
                unmakeNullMove(b, nu);
            }
            nodes += chkWalk(b, depth - 1);
        }
        unmakeMove(b, list.moves[i], u);
        chkVerify(b, "unmake", &list.moves[i]);
    }
    return nodes;
}
// "nnuelazy" mode:  ./engine nnuelazy [netfile]
// Random make / unmake / null-move / evaluate sequences in LAZY mode (like the search uses), with checks at
// random moments, so moves that are made and undone without ever being evaluated are covered too.
int nnueLazyMain(int argc, char* argv[]) {
    string netPath = (argc > 2) ? argv[2] : "";
    string err;
    if (!(netPath.empty() ? NNUE::tryLoadDefault(err, argv[0]) : NNUE::load(netPath, err))) { cout << "LOAD FAILED: " << err << endl; return 1; }
    const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"
    };
    std::mt19937_64 rng(20240607);
    uint64_t checks = 0, bad = 0, makes = 0, nulls = 0;
    static Undo ust[96]; static NullUndo nst[96]; static Move mst[96]; static bool isNull[96];
    for (const char* fen : fens) {
        for (int game = 0; game < 300; game++) {
            Board b;
            if (!parseFen(b, fen)) continue;      // contract: b is untouched when parsing fails
            b.nnLazy = true;
            int depth = 0;
            auto check = [&]() {
                checks++;
                bool ok = NNUE::accumulatorsMatch(b) && (NNUE::evaluateIncremental(b) == NNUE::evaluate(b));
                if (!ok) { bad++; if (bad <= 5) cout << "MISMATCH in " << fen << " (game " << game << ", depth " << depth << ")\n"; }
            };
            for (int step = 0; step < 400; step++) {
                int r = (int)(rng() % 100);
                if (r < 42 && depth < 90) {
                    vector<Move> legal; generateLegalMoves(b, legal);
                    if (!legal.empty()) {
                        Move m = legal[rng() % legal.size()];
                        makeMove(b, m, ust[depth]); mst[depth] = m; isNull[depth] = false; depth++; makes++;
                    }
                } else if (r < 47 && depth < 90 && !isInCheck(b, b.side)) {
                    makeNullMove(b, nst[depth]); isNull[depth] = true; depth++; nulls++;
                } else if (r < 85 && depth > 0) {
                    depth--;
                    if (isNull[depth]) unmakeNullMove(b, nst[depth]); else unmakeMove(b, mst[depth], ust[depth]);
                } else {
                    check();
                }
            }
            while (depth > 0) {
                depth--;
                if (isNull[depth]) unmakeNullMove(b, nst[depth]); else unmakeMove(b, mst[depth], ust[depth]);
                if (rng() % 3 == 0) check();
            }
            check();
        }
    }
    cout << "moves made: " << makes << "   null moves: " << nulls << "   checks: " << checks << "   mismatches: " << bad << endl;
    cout << (bad == 0 ? "RESULT: PASS (lazy accumulators identical to full recompute)" : "RESULT: FAIL") << endl;
    return bad == 0 ? 0 : 1;
}

int nnueCheckMain(int argc, char* argv[]) {
    string netPath = (argc > 2) ? argv[2] : "";
    int depth = (argc > 3) ? atoi(argv[3]) : 3;
    string err;
    if (!(netPath.empty() ? NNUE::tryLoadDefault(err, argv[0]) : NNUE::load(netPath, err))) { cout << "LOAD FAILED: " << err << endl; return 1; }
    struct T { const char* name; const char* fen; uint64_t expect; };   // expect = known perft(3) (0 = unknown)
    const T tests[] = {
        {"startpos",            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 8902},
        {"kiwipete (castling)", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 97862},
        {"endgame (en passant)","8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 2812},
        {"promotions",          "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 9467},
        {"promo + captures",    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 62379},
        {"middlegame",          "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 0},
        {"black to move (mirror)","r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", 9467},
    };
    int undoMoves = 0;
    auto checkUndo = [&](Board& b) {
        if (!NNUE::isSf19) return true;
        const int n = chkS19Undo(b);
        if (n < 0) return false;
        undoMoves += n;
        return true;
    };
    for (const T& t : tests) {
        Board b;
        if (!parseFen(b, t.fen)) { cout << "FAIL  " << t.name << ": invalid FEN\n"; return 1; }
        if (!checkUndo(b)) return 1;
        chkNodes = chkBad = chkNull = 0;
        uint64_t leaf = chkWalk(b, depth);
        bool perftOk = (depth != 3 || t.expect == 0 || leaf == t.expect);
        cout << (chkBad == 0 && perftOk ? "PASS  " : "FAIL  ") << t.name << ": leaf nodes " << leaf
             << (depth == 3 && t.expect ? (leaf == t.expect ? " (perft ok)" : " (PERFT MISMATCH, expected " + to_string(t.expect) + ")") : "")
             << ", checks " << chkNodes << ", null-move checks " << chkNull << ", mismatches " << chkBad << "\n";
        if (chkBad || !perftOk) return 1;
    }
    if (NNUE::isSf19) {
        const char* extra[] = {
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
            "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1", "4k3/P7/8/8/8/8/7p/4K3 b - - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1"
        };
        for (const char* fen : extra) {
            Board b; if (!parseFen(b, fen) || !checkUndo(b)) return 1;
        }
        cout << "SF19 undo reconstruction: " << undoMoves << " pseudo-legal moves matched without flushing\n";
    }
    cout << "RESULT: PASS (incremental accumulators identical to full recompute everywhere)" << endl;
    return 0;
}

// "randfen" mode:  ./engine randfen [count] [plies] [seed]
// Prints positions reached by playing random legal moves, one FEN per line. Feeding these to
// tools/match.py gives every game its own position, which is what makes a fixed node budget a
// meaningful A/B: otherwise the engines are deterministic and replay the same games.
int randFenMain(int argc, char* argv[]) {
    const int count = argc > 2 ? atoi(argv[2]) : 100;
    const int plies = argc > 3 ? atoi(argv[3]) : 8;
    const unsigned seed = argc > 4 ? (unsigned)strtoul(argv[4], nullptr, 10) : 1u;
    std::mt19937 rng(seed);
    for (int i = 0; i < count; ++i) {
        Board b{};
        if (!parseFen(b, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")) return 1;
        for (int k = 0; k < plies; ++k) {
            vector<Move> legal;
            generateLegalMoves(b, legal);
            if (legal.empty()) break;
            const Move m = legal[rng() % legal.size()];
            Undo u;
            makeMove(b, m, u);
        }
        cout << fenOf(b) << "\n";
    }
    return 0;
}

// "sf19eval" mode:  ./engine sf19eval <netfile> [fen ...]        (FENs also read from stdin)
// Prints the network's own internal unit value for each position -- the same number Stockfish's
// `eval` command reports as "(side to move, internal units)" -- next to the centipawn value the
// engine would use and the incrementally maintained one. This is how the port is checked against
// tools/sf19_ref.cpp and the Stockfish oracle.
int s19EvalMain(int argc, char* argv[]) {
    string netPath = (argc > 2) ? argv[2] : "";
    string err;
    if (!NNUE::load(netPath, err)) { cout << "LOAD FAILED: " << err << endl; return 1; }
    if (!NNUE::isSf19) { cout << "not a Stockfish 19 container: " << netPath << endl; return 1; }
    vector<string> positions;
    for (int i = 3; i < argc; ++i) positions.push_back(argv[i]);
    if (positions.empty()) {
        string line;
        while (getline(cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty() && line[0] != '#') positions.push_back(line);
        }
    }
    for (const string& fen : positions) {
        Board b{};
        if (!parseFen(b, fen)) { cout << "bad fen: " << fen << endl; continue; }
        const int internal = NNUE::s19EvaluateInternal(b);
        const int cpFull = NNUE::evaluate(b);
        const int cpIncremental = NNUE::evaluateIncremental(b);
        cout << "RESULT " << internal << "  cp " << cpFull
             << (cpFull == cpIncremental ? "" : "  INCREMENTAL MISMATCH " + to_string(cpIncremental))
             << "   " << fen << "\n";
    }
    return 0;
}

// "sf19speed" mode:  ./engine sf19speed <netfile> [iterations]
// Splits the cost of one search node into its two halves: the evaluation of a position and one
// make/unmake pair (which is what maintains the accumulators).
int s19SpeedMain(int argc, char* argv[]) {
    if (argc < 3) { cout << "usage: sf19speed <netfile> [iterations]" << endl; return 1; }
    string err;
    if (!NNUE::load(argv[2], err)) { cout << "LOAD FAILED: " << err << endl; return 1; }
    if (!NNUE::isSf19) { cout << "not a Stockfish 19 container" << endl; return 1; }
    int iters = atoi(argv[3] ? argv[3] : "200000");
    if (iters < 1) iters = 1;   // the timings below divide by iters
    Board b{};
    parseFen(b, "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R w KQ - 0 9");
    vector<Move> legal; generateLegalMoves(b, legal);
    volatile unsigned long long sink = 0;   // plain int overflowed (UB) at the default iteration count
    auto t0 = chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) sink += NNUE::evaluateIncremental(b);
    auto t1 = chrono::steady_clock::now();
    Move m = legal[0];
    Undo u;
    for (int i = 0; i < iters; ++i) { makeMove(b, m, u); unmakeMove(b, m, u); }
    auto t2 = chrono::steady_clock::now();
    // one weight row added to an accumulator, drawn from the whole 61 MB threat table so this is a
    // cold read -- the dominant cost of an accumulator update
    NNUE::S19Pos pos = NNUE::s19MakePos(b.mailbox);
    const Bitboard dirty = 0x000000000000FF00ULL;
    const Bitboard src = dirty | NNUE::s19AttackersOf(pos, dirty);
    int idx[512];
    int rows = 0;
    auto t3 = chrono::steady_clock::now();
    uint32_t rng = 12345;
    for (int i = 0; i < iters; ++i) {
        rng = rng * 1103515245u + 12345u;
        NNUE::s19RowAdd(b.nnAcc[0], NNUE::s19->threatW + (size_t)((rng >> 8) % NNUE::S19_THREATS) * NNUE::S19_L);
    }
    auto t4 = chrono::steady_clock::now();
    S19Tuple tuples[512];
    for (int i = 0; i < iters; ++i) sink += NNUE::s19ThreatTuples(pos, src, dirty, tuples, 512);
    auto t5 = chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) rows += NNUE::s19PairIndices(pos, 0, 60, idx, 512);
    auto t6 = chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) NNUE::s19RefreshSide(b, 0);
    makeMove(b, m, u);  // reconstruct from post-move state, as flush() does
    volatile Move probe = m;
    auto t7 = chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        Move next{probe.from, probe.to, probe.piece, probe.captured, probe.promo, probe.flag};
        sink += (int)NNUE::s19PosBefore(b, next).occ;
    }
    auto t8 = chrono::steady_clock::now();
    unmakeMove(b, m, u);
    int idxOut[512];
    for (int i = 0; i < iters; ++i) sink += NNUE::s19TupleIndices(tuples, 30, b.mailbox, 0, 60, idxOut);
    auto t9 = chrono::steady_clock::now();
    auto us = [](chrono::steady_clock::time_point a, chrono::steady_clock::time_point c) {
        return chrono::duration_cast<chrono::nanoseconds>(c - a).count() / 1000.0;
    };
    cout << "eval          " << us(t0, t1) / iters << " us/position\n";
    cout << "make+unmake   " << us(t1, t2) / iters << " us/move\n";
    cout << "one weight row" << " " << us(t3, t4) / iters * 1000 << " ns/row (cold, 61 MB table)\n";
    cout << "threat tuples " << us(t4, t5) / iters * 1000 << " ns/call\n";
    cout << "pair enum     " << us(t5, t6) / iters * 1000 << " ns/call (" << (rows / iters) << " pairs)\n";
    cout << "refresh side  " << us(t6, t7) / iters * 1000 << " ns/call\n";
    cout << "undo position " << us(t7, t8) / iters * 1000 << " ns/call\n";
    cout << "tuple->index  " << us(t8, t9) / iters * 1000 << " ns/call (30 tuples)\n";
    (void)sink;
    return 0;
}

// "sf19rowbench" mode: ./engine sf19rowbench [netfile] [rows-per-case]
// Measures hot/cold real feature rows and prefetch size/lookahead without altering search or counters.
int s19RowBenchMain(int argc, char* argv[]) {
    string net, err; int iterations = 16384;
    for (int i = 2; i < argc; ++i) {
        const string arg = argv[i];
        if (!arg.empty() && all_of(arg.begin(), arg.end(), [](unsigned char c) { return isdigit(c); })) iterations = atoi(arg.c_str());
        else net = arg;
    }
    if (net.empty() ? !NNUE::tryLoadDefault(err, argv[0]) : !NNUE::load(net, err)) {
        cerr << "NET LOAD FAILED: " << err << '\n'; return 1;
    }
    if (!NNUE::isSf19) { cerr << "sf19rowbench requires a Stockfish-19 network\n"; return 1; }
    return NNUE::s19RowBench(iterations);
}

// "sf19fc0bench" mode: ./engine sf19fc0bench [netfile] [iterations]
// Directly compares dense, packed sparse and portable fc0 kernels with real network weights.
struct S19Fc0BenchSample { uint8_t x[NNUE::S19_L]; int stack; };
struct S19Fc0BenchKernel {
    const char* name;
    void (*fn)(const int8_t*, const int8_t*, const uint8_t*, const int32_t*, int32_t*);
};
static void s19Fc0BenchPortableDense(const int8_t* w, const int8_t*, const uint8_t* x, const int32_t* bias, int32_t* out) {
    NNUE::s19DotAllPortable(w, x, bias, out, NNUE::S19_L2, NNUE::S19_L);
}
static void s19Fc0BenchActiveDense(const int8_t* w, const int8_t*, const uint8_t* x, const int32_t* bias, int32_t* out) {
    NNUE::s19Fc0Dense(w, x, bias, out);
}
static void s19Fc0BenchPortableSparse(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    uint8_t groups[NNUE::S19_FC0_GROUPS + 8]; const int n = NNUE::s19Fc0NonzeroGroups(x, groups);
    NNUE::s19Fc0SparsePortable(packed, x, bias, out, groups, n);
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static void s19Fc0BenchAvx2Dense(const int8_t* w, const int8_t*, const uint8_t* x, const int32_t* bias, int32_t* out) {
    NNUE::s19Fc0AllAVX2(w, x, bias, out, NNUE::S19_L2);
}
static void s19Fc0BenchAvx2Sparse(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    uint8_t groups[NNUE::S19_FC0_GROUPS + 8]; const int n = NNUE::s19Fc0NonzeroGroups(x, groups);
    NNUE::s19Fc0SparseAVX2(packed, x, bias, out, groups, n);
}
static void s19Fc0BenchVnniSparse(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    uint8_t groups[NNUE::S19_FC0_GROUPS + 8]; const int n = NNUE::s19Fc0NonzeroGroups(x, groups);
    NNUE::s19Fc0SparseVNNI(packed, x, bias, out, groups, n);
}
static void s19Fc0BenchVnniDirect(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    NNUE::s19Fc0SparseVNNIDirect(packed, x, bias, out);
}
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
static void s19Fc0BenchNeonDense(const int8_t* w, const int8_t*, const uint8_t* x, const int32_t* bias, int32_t* out) {
    NNUE::s19DotAllNeon(w, x, bias, out, NNUE::S19_L2, NNUE::S19_L);
}
static void s19Fc0BenchNeonSparse(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    uint8_t groups[NNUE::S19_FC0_GROUPS + 8]; const int n = NNUE::s19Fc0NonzeroGroups(x, groups);
    NNUE::s19Fc0SparseNeon(packed, x, bias, out, groups, n);
}
static void s19Fc0BenchDotprodDense(const int8_t* w, const int8_t*, const uint8_t* x, const int32_t* bias, int32_t* out) {
    NNUE::s19DotAllDotprod(w, x, bias, out, NNUE::S19_L2, NNUE::S19_L);
}
static void s19Fc0BenchDotprodSparse(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    uint8_t groups[NNUE::S19_FC0_GROUPS + 8]; const int n = NNUE::s19Fc0NonzeroGroups(x, groups);
    NNUE::s19Fc0SparseDotprodImpl<2>(packed, x, bias, out, groups, n);
}
static void s19Fc0BenchDotprodSparsePf0(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    uint8_t groups[NNUE::S19_FC0_GROUPS + 8]; const int n = NNUE::s19Fc0NonzeroGroups(x, groups);
    NNUE::s19Fc0SparseDotprodImpl<0>(packed, x, bias, out, groups, n);
}
static void s19Fc0BenchDotprodSparsePf1(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    uint8_t groups[NNUE::S19_FC0_GROUPS + 8]; const int n = NNUE::s19Fc0NonzeroGroups(x, groups);
    NNUE::s19Fc0SparseDotprodImpl<1>(packed, x, bias, out, groups, n);
}
static void s19Fc0BenchDotprodSparsePf4(const int8_t*, const int8_t* packed, const uint8_t* x, const int32_t* bias, int32_t* out) {
    uint8_t groups[NNUE::S19_FC0_GROUPS + 8]; const int n = NNUE::s19Fc0NonzeroGroups(x, groups);
    NNUE::s19Fc0SparseDotprodImpl<4>(packed, x, bias, out, groups, n);
}
#endif
int s19Fc0BenchMain(int argc, char* argv[]) {
    string net, err; int iterations = 10000;
    for (int i = 2; i < argc; ++i) {
        const string arg = argv[i];
        if (!arg.empty() && all_of(arg.begin(), arg.end(), [](unsigned char c) { return isdigit(c); })) iterations = atoi(arg.c_str());
        else net = arg;
    }
    if (net.empty() ? !NNUE::tryLoadDefault(err, argv[0]) : !NNUE::load(net, err)) {
        cerr << "NET LOAD FAILED: " << err << '\n'; return 1;
    }
    if (!NNUE::isSf19) { cerr << "sf19fc0bench requires a Stockfish-19 network\n"; return 1; }
    iterations = min(max(iterations, 128), 200000);
    vector<S19Fc0BenchSample> dense(1), sparse(1), real;
    dense[0].stack = sparse[0].stack = 0;
    for (int j = 0; j < NNUE::S19_L; ++j) dense[0].x[j] = 127;
    uint32_t rng = 0x6A09E667u;
    for (int g = 0; g < NNUE::S19_FC0_GROUPS; ++g) {
        rng = rng * 1664525u + 1013904223u;
        const bool zero = (rng >> 16) % 100 < 37;
        for (int k = 0; k < 4; ++k) {
            rng = rng * 1664525u + 1013904223u;
            sparse[0].x[g * 4 + k] = zero ? 0 : (uint8_t)((rng >> 16) & 127);
        }
    }
    const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R w KQ - 0 9",
        "8/8/4k3/8/2K5/4P3/8/8 w - - 0 1"
    };
    for (const char* fen : fens) {
        Board b; if (!parseFen(b, fen)) { cerr << "bad fc0 benchmark FEN\n"; return 1; }
        S19Fc0BenchSample s{}; s.stack = NNUE::s19->layerStack[NNUE::s19RawStack(b)];
        const int16_t* a0 = b.nnAcc[b.side], *a1 = b.nnAcc[1 - b.side];
        NNUE::s19TransformPortable(a0, s.x); NNUE::s19TransformPortable(a1, s.x + NNUE::S19_HALF);
        real.push_back(s);
    }
    S19Fc0BenchKernel kernels[12]; int nk = 0;
    kernels[nk++] = {"portable-dense", s19Fc0BenchPortableDense};
    kernels[nk++] = {"active-dense", s19Fc0BenchActiveDense};
    kernels[nk++] = {"portable-sparse", s19Fc0BenchPortableSparse};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (NNUE::s19HasAvx2()) {
        kernels[nk++] = {"avx2-dense", s19Fc0BenchAvx2Dense};
        kernels[nk++] = {"avx2-sparse", s19Fc0BenchAvx2Sparse};
    }
    if (NNUE::s19HasVNNI()) {
        kernels[nk++] = {"vnni-sparse", s19Fc0BenchVnniSparse};
        kernels[nk++] = {"vnni-direct", s19Fc0BenchVnniDirect};
    }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    kernels[nk++] = {"neon-dense", s19Fc0BenchNeonDense};
    kernels[nk++] = {"neon-sparse", s19Fc0BenchNeonSparse};
    if (NNUE::s19CpuHasDotprod()) {
        kernels[nk++] = {"dotprod-dense", s19Fc0BenchDotprodDense};
        kernels[nk++] = {"dotprod-sparse", s19Fc0BenchDotprodSparse};
        kernels[nk++] = {"dp-sparse-pf0", s19Fc0BenchDotprodSparsePf0};
        kernels[nk++] = {"dp-sparse-pf1", s19Fc0BenchDotprodSparsePf1};
        kernels[nk++] = {"dp-sparse-pf4", s19Fc0BenchDotprodSparsePf4};
    }
#endif
    struct Pattern { const char* name; const vector<S19Fc0BenchSample>* samples; };
    const Pattern patterns[] = {{"dense", &dense}, {"sparse37", &sparse}, {"real-fen", &real}};
    auto weights = [&](const S19Fc0BenchSample& s) { return &NNUE::s19->stacks[s.stack]; };
    auto packed = [&](const S19Fc0BenchSample& s) { return NNUE::s19->fc0SparseW + (size_t)s.stack * NNUE::S19_L2 * NNUE::S19_L; };
    volatile uint64_t sink = 0; bool ok = true;
    cout << "SF19 fc0 benchmark: " << iterations << " evaluations/case; median of 3; ns/evaluation (lower is better)\n";
    for (const Pattern& p : patterns) {
        int zeros = 0;
        for (const auto& s : *p.samples) {
            uint8_t groups[NNUE::S19_FC0_GROUPS + 8];
            zeros += NNUE::S19_FC0_GROUPS - NNUE::s19Fc0NonzeroGroups(s.x, groups);
        }
        cout << p.name << " zero 4-byte groups: " << fixed << setprecision(2) << (double)zeros / p.samples->size()
             << " / " << NNUE::S19_FC0_GROUPS << " (" << p.samples->size() << " samples)\n";
        double runs[12][3]{};
        for (int r = 0; r < 3; ++r) for (int q = 0; q < nk; ++q) {
            const int k = (q + r) % nk;
            int32_t out[NNUE::S19_L2];
            for (const auto& s : *p.samples) {
                int32_t ref[NNUE::S19_L2]; const auto* st = weights(s);
                s19Fc0BenchPortableDense(st->fc0w, packed(s), s.x, st->fc0b, ref);
                kernels[k].fn(st->fc0w, packed(s), s.x, st->fc0b, out);
                if (memcmp(ref, out, sizeof(ref))) { ok = false; cerr << "fc0 benchmark mismatch: " << p.name << ' ' << kernels[k].name << '\n'; }
            }
            const auto t0 = chrono::steady_clock::now();
            for (int i = 0; i < iterations; ++i) {
                const auto& s = (*p.samples)[i % p.samples->size()]; const auto* st = weights(s);
                kernels[k].fn(st->fc0w, packed(s), s.x, st->fc0b, out);
            }
            const auto t1 = chrono::steady_clock::now();
            runs[k][r] = chrono::duration_cast<chrono::nanoseconds>(t1 - t0).count() / (double)iterations;
            for (int o = 0; o < NNUE::S19_L2; ++o) sink ^= (uint64_t)(uint32_t)out[o];
        }
        for (int k = 0; k < nk; ++k) {
            double median[3] = {runs[k][0], runs[k][1], runs[k][2]}; std::sort(median, median + 3);
            cout << "  " << left << setw(18) << kernels[k].name << right << setw(10) << median[1]
                 << "   " << runs[k][0] << ' ' << runs[k][1] << ' ' << runs[k][2] << '\n';
        }
    }
    cout << "RESULT: " << (ok ? "MATCH" : "MISMATCH") << " (all kernels vs portable dense)\n";
    return ok ? 0 : 1;
}

// "sf19kernels" mode:  ./engine sf19kernels [rows]
// Tests row add/sub, register batches, transform and all dense kernels; needs no network or position.
int s19KernelsMain(char* argv[]) {
    int iters = 2048;
    if (argv[2] && isdigit((unsigned char)argv[2][0])) iters = atoi(argv[2]);
    if (iters < 1) iters = 1;
    return NNUE::s19KernelsSelfTest(iters) == 0 ? 0 : 1;
}

// "bench" mode: ./engine bench [depth]; sf19profile uses the same workload with opt-in sampling.
int benchMain(int depth, unsigned profileStride = 0) {
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R2QKB1R w KQ - 0 9",
        "8/8/4k3/8/2K5/4P3/8/8 w - - 0 1"
    };
    std::ostringstream sink;
    std::streambuf* oldBuf = cout.rdbuf();
    cout << "Bench: depth " << depth << ", " << (NNUE::enabled ? "NNUE" : "classical") << " evaluation" << endl;
    uint64_t totalNodes = 0, searchWallNs = 0;
    if (profileStride) Sf19Profile::init(profileStride);
    auto t0 = chrono::steady_clock::now();
    searchMaxDepth = depth;
    // Bench (and the finny/fc0/profile diagnostics built on it) is a single-threaded fingerprint:
    // helper threads would change node counts run-to-run and pollute the counters. The UCI/interactive
    // default stays DEFAULT_THREADS; only this workload is pinned to one thread.
    const int savedThreads = searchThreads;
    searchThreads = 1;
    for (const char* f : fens) {
        memset(history, 0, sizeof(history));
        memset(contHist, 0, sizeof(contHist));
            memset(contHist2, 0, sizeof(contHist2));
            memset(corrHist, 0, sizeof(corrHist));
            memset(capHist, 0, sizeof(capHist));
        ttClear();
        Board b;
        if (!parseFen(b, f)) { cout << "  invalid FEN: " << f << endl; continue; }
        positionHistory.clear(); positionHistory.push_back(b.hash);
        stopFlag = false; ponderFlag = false;
        SearchStats st;
        cout.rdbuf(sink.rdbuf());
        if (profileStride) {
            Sf19Profile::enable(true);
            const auto a = chrono::steady_clock::now();
            runSearch(b, 1000000000LL, st);
            const auto z = chrono::steady_clock::now();
            Sf19Profile::enable(false);
            searchWallNs += (uint64_t)chrono::duration_cast<chrono::nanoseconds>(z - a).count();
        } else runSearch(b, 1000000000LL, st);
        cout.rdbuf(oldBuf);
        totalNodes += st.nodes;
        cout << "  nodes " << st.nodes << "  depth " << st.depth << "   " << f << endl;
    }
    const auto t1 = chrono::steady_clock::now();
    double secs = chrono::duration_cast<chrono::milliseconds>(t1 - t0).count() / 1000.0;
    cout << "TOTAL nodes " << totalNodes << "   time " << secs << " s   nps " << (uint64_t)(totalNodes / (secs > 0 ? secs : 1)) << endl;
    if (NNUE::isSf19) {
        cout << "sf19 rows: " << NNUE::s19StatRows << " for " << NNUE::s19StatMoves << " updates + "
             << NNUE::s19StatRefresh << " refreshes ("
             << (NNUE::s19StatMoves ? (double)NNUE::s19StatRows / NNUE::s19StatMoves : 0.0) << " rows/update)\n";
        cout << "sf19 counters: evals " << NNUE::s19StatEval << " full evals " << NNUE::s19StatEvalFull
             << " refreshes " << NNUE::s19StatRefresh << " moves " << NNUE::s19StatMoves << endl;
        if (NNUE::s19FinnyStatsEnabled) NNUE::s19FinnyReport();
    }
    if (profileStride) Sf19Profile::report(searchWallNs);
    searchThreads = savedThreads;
    return 0;
}

// "sf19finnystats" mode: ./engine sf19finnystats [depth] [netfile]
// Runs the same search workload as bench and reports logical versus actually read Finny rows.
int s19FinnyStatsMain(int argc, char* argv[]) {
    string net, err; int depth = 10;
    for (int i = 2; i < argc; ++i) {
        const string arg = argv[i];
        if (!arg.empty() && all_of(arg.begin(), arg.end(), [](unsigned char c) { return isdigit(c); })) depth = atoi(arg.c_str());
        else net = arg;
    }
    if (depth < 1) { cerr << "sf19finnystats: depth must be positive\n"; return 1; }
    if (net.empty() ? !NNUE::tryLoadDefault(err, argv[0]) : !NNUE::load(net, err)) {
        cerr << "NET LOAD FAILED: " << err << '\n'; return 1;
    }
    if (!NNUE::isSf19) { cerr << "sf19finnystats requires a Stockfish-19 network\n"; return 1; }
    NNUE::s19FinnyStatsEnabled = true;
    return benchMain(depth);
}

// "sf19finnycheck" mode: ./engine sf19finnycheck [netfile] [games] [plies] [seed]
// Long random games; every position compares cached and incremental accumulators to a full rebuild.
int s19FinnyCheckMain(int argc, char* argv[]) {
    string net, err; int games = 64, plies = 256; uint64_t seed = 0xF17A1234ULL;
    int numeric = 0;
    for (int i = 2; i < argc; ++i) {
        const string arg = argv[i];
        if (!arg.empty() && all_of(arg.begin(), arg.end(), [](unsigned char c) { return isdigit(c); })) {
            if (numeric == 0) games = atoi(arg.c_str());
            else if (numeric == 1) plies = atoi(arg.c_str());
            else seed = strtoull(arg.c_str(), nullptr, 10);
            ++numeric;
        } else net = arg;
    }
    if (games < 1 || plies < 1) { cerr << "sf19finnycheck: games and plies must be positive\n"; return 1; }
    if (net.empty() ? !NNUE::tryLoadDefault(err, argv[0]) : !NNUE::load(net, err)) {
        cerr << "NET LOAD FAILED: " << err << '\n'; return 1;
    }
    if (!NNUE::isSf19) { cerr << "sf19finnycheck requires a Stockfish-19 network\n"; return 1; }
    NNUE::s19FinnyEnabled = true;
    const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
    };
    std::mt19937_64 rng(seed);
    uint64_t positions = 0, moves = 0, bad = 0, evalChecks = 0, targeted = 0;
    auto compare = [&](const Board& b, const char* label) {
        ++targeted;
        for (int p = 0; p < 2; ++p) {
            int16_t cached[NNUE::S19_L], full[NNUE::S19_L];
            NNUE::s19RefreshInto(b, p, cached);
            const int features = NNUE::s19RefreshFullInto(b, p, full);
            const int key = NNUE::s19FinnyIndex(p, kingSquare(b, p), NNUE::s19Block(b.pieceBB, p));
            if (memcmp(cached, full, sizeof(cached)) || memcmp(b.nnAcc[p], full, sizeof(full)) ||
                NNUE::s19FinnyCache[key].featureCount != features) {
                ++bad;
                if (bad <= 5) cout << "MISMATCH " << label << " perspective " << p << '\n';
            }
            const auto identicalBefore = NNUE::s19StatRowsRead;
            NNUE::s19RefreshInto(b, p, cached);
            if (NNUE::s19StatRowsRead != identicalBefore || memcmp(cached, full, sizeof(cached))) {
                ++bad;
                if (bad <= 5) cout << "MISMATCH identical " << label << " perspective " << p << '\n';
            }
        }
    };
    const char* pairs[][3] = {
        {"slider blocker", "4k3/8/8/8/n7/P7/8/R3K3 w - - 0 1", "4k3/8/8/8/n7/8/8/R3K3 w - - 0 1"},
        {"pawn colour", "4k3/8/8/8/8/1p6/P7/R3K3 w - - 0 1", "4k3/8/8/8/8/1P6/P7/R3K3 w - - 0 1"},
        {"en passant", "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "4k3/8/3P4/8/8/8/8/4K3 b - - 0 1"},
        {"castling", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 0 1"},
        {"material block", "4k3/8/8/8/8/8/P7/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/4K2Q w - - 0 1"}
    };
    for (const auto& pair : pairs) {
        Board a, b;
        if (!parseFen(a, pair[1]) || !parseFen(b, pair[2])) return 1;
        compare(a, pair[0]); compare(b, pair[0]); compare(a, pair[0]);
    }
    Board reloadBoard;
    if (!parseFen(reloadBoard, fens[0])) return 1;
    const auto oldGeneration = NNUE::s19FinnyGeneration.load(std::memory_order_relaxed);
    if (net.empty() ? !NNUE::tryLoadDefault(err, argv[0]) : !NNUE::load(net, err)) {
        cerr << "NET RELOAD FAILED: " << err << '\n'; return 1;
    }
    if (NNUE::s19FinnyGeneration.load(std::memory_order_relaxed) == oldGeneration) {
        ++bad; cout << "MISMATCH network reload generation\n";
    }
    const auto misses = NNUE::s19StatFinnyMisses;
    NNUE::s19RefreshInto(reloadBoard, WHITE, reloadBoard.nnAcc[WHITE]);
    NNUE::s19RefreshInto(reloadBoard, BLACK, reloadBoard.nnAcc[BLACK]);
    if (NNUE::s19StatFinnyMisses != misses + 2) { ++bad; cout << "MISMATCH network reload invalidation\n"; }
    compare(reloadBoard, "network reload");
    for (int game = 0; game < games; ++game) {
        Board b; if (!parseFen(b, fens[game % (sizeof(fens) / sizeof(fens[0]))])) return 1;
        b.nnLazy = (game & 1) != 0;
        auto check = [&](int ply) {
            ++positions;
            for (int p = 0; p < 2; ++p) {
                int16_t cached[NNUE::S19_L], full[NNUE::S19_L];
                NNUE::s19RefreshInto(b, p, cached);
                const int features = NNUE::s19RefreshFullInto(b, p, full);
                const int key = NNUE::s19FinnyIndex(p, kingSquare(b, p), NNUE::s19Block(b.pieceBB, p));
                if (memcmp(cached, full, sizeof(cached)) || memcmp(b.nnAcc[p], full, sizeof(full)) ||
                    NNUE::s19FinnyCache[key].featureCount != features) {
                    ++bad;
                    if (bad <= 5) cout << "MISMATCH game " << game << " ply " << ply << " perspective " << p
                                      << " cache features " << NNUE::s19FinnyCache[key].featureCount << " full " << features << '\n';
                }
                const auto identicalBefore = NNUE::s19StatRowsRead;
                NNUE::s19RefreshInto(b, p, cached);  // identical-occupancy hit
                if (NNUE::s19StatRowsRead != identicalBefore || memcmp(cached, full, sizeof(cached))) {
                    ++bad;
                    if (bad <= 5) cout << "MISMATCH identical cache game " << game << " ply " << ply << " perspective " << p << '\n';
                }
            }
            if ((ply & 15) == 0) {
                ++evalChecks;
                if (NNUE::evaluateIncremental(b) != NNUE::evaluate(b)) { ++bad; if (bad <= 5) cout << "MISMATCH evaluation game " << game << " ply " << ply << '\n'; }
            }
        };
        check(0);
        for (int ply = 1; ply <= plies; ++ply) {
            vector<Move> legal; generateLegalMoves(b, legal);
            if (legal.empty()) break;
            const Move m = legal[rng() % legal.size()]; Undo u;
            makeMove(b, m, u); NNUE::flush(b); ++moves;
            check(ply);
            if (bad > 5) break;
        }
        if (bad > 5) break;
    }
    cout << "SF19 Finny random check: games " << games << ", positions " << positions << ", moves " << moves
         << ", targeted " << targeted << ", evaluations " << evalChecks << ", mismatches " << bad << '\n';
    cout << "SF19 Finny cache: hits " << NNUE::s19StatFinnyHits << ", misses " << NNUE::s19StatFinnyMisses
         << ", fallbacks " << NNUE::s19StatFinnyFallbacks << ", identical " << NNUE::s19StatFinnySame << '\n';
    cout << "RESULT: " << (bad ? "FAIL" : "PASS") << " (cached and incremental accumulators vs full recompute)\n";
    return bad ? 1 : 0;
}

// "sf19fc0stats" mode: ./engine sf19fc0stats [depth] [netfile]
// Runs the same search workload as bench and reports aligned zero input groups before fc0.
int s19Fc0StatsMain(int argc, char* argv[]) {
    string net, err; int depth = 10;
    for (int i = 2; i < argc; ++i) {
        const string arg = argv[i];
        if (!arg.empty() && all_of(arg.begin(), arg.end(), [](unsigned char c) { return isdigit(c); })) depth = atoi(arg.c_str());
        else net = arg;
    }
    if (depth < 1) { cerr << "sf19fc0stats: depth must be positive\n"; return 1; }
    if (net.empty() ? !NNUE::tryLoadDefault(err, argv[0]) : !NNUE::load(net, err)) {
        cerr << "NET LOAD FAILED: " << err << '\n'; return 1;
    }
    if (!NNUE::isSf19) { cerr << "sf19fc0stats requires a Stockfish-19 network\n"; return 1; }
    NNUE::s19Fc0StatsReset(); NNUE::s19Fc0StatsEnabled = true;
    const int result = benchMain(depth);
    NNUE::s19Fc0StatsEnabled = false;
    NNUE::s19Fc0StatsReport();
    return result;
}

// "sf19profile" mode: ./engine sf19profile [depth] [sample-stride] [netfile]
// The stride and network can also be reversed; one call per 64 is timed by default.
int s19ProfileMain(int argc, char* argv[]) {
    if (!Sf19Profile::compiled) {
        cerr << "sf19profile: rebuild with make clean && make PROFILE=1 ARCH=''\n";
        return 1;
    }
    int depth = argc > 2 ? atoi(argv[2]) : 10;
    if (depth < 1) { cerr << "sf19profile: depth must be positive\n"; return 1; }
    unsigned stride = 64;
    string net;
    for (int i = 3; i < argc; ++i) {
        const string arg = argv[i];
        const bool numeric = !arg.empty() && all_of(arg.begin(), arg.end(), [](unsigned char c) { return isdigit(c); });
        if (numeric) {
            const long n = strtol(arg.c_str(), nullptr, 10);
            if (n < 1 || n > 1024 || (n & (n - 1))) {
                cerr << "sf19profile: sample stride must be a power of two from 1 to 1024\n"; return 1;
            }
            stride = (unsigned)n;
        } else net = arg;
    }
    if (!net.empty()) {
        string err;
        if (!NNUE::load(net, err)) { cerr << "NET LOAD FAILED: " << err << endl; return 1; }
    }
    if (!NNUE::isSf19) { cerr << "sf19profile requires a Stockfish-19 network\n"; return 1; }
    return benchMain(depth, stride);
}

int main(int argc, char* argv[]) {
    setbuf(stdout, NULL);
    setbuf(stdin, NULL);
    initTables();
    initZobrist();
    NNUE::s19InitPrefetch();          // NN_PREFETCH_LINES / MODE, read once
    NNUE::s19InitFc0Sparse();        // NN_FC0_SPARSE / MIN, read once
    NNUE::s19InitFinny();            // NN_FINNY / STATS, read once
    execDir = executableDir(argc > 0 ? argv[0] : "");
    memset(history, 0, sizeof(history));
    memset(capHist, 0, sizeof(capHist));
    
    if (argc > 1 && string(argv[1]) == "nnuetest") return nnueTestMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "nnuecheck") return nnueCheckMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "nnuelazy") return nnueLazyMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "randfen") return randFenMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "sf19eval") return s19EvalMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "sf19speed") return s19SpeedMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "sf19rowbench") return s19RowBenchMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "sf19finnystats") return s19FinnyStatsMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "sf19finnycheck") return s19FinnyCheckMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "sf19fc0stats") return s19Fc0StatsMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "sf19fc0bench") return s19Fc0BenchMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "sf19kernels") return s19KernelsMain(argv);

    {   // try to load the default network (quietly); boards created afterwards pick it up
        string msg; bool ok = NNUE::tryLoadDefault(msg, argv[0]);
        cerr << msg << endl; (void)ok;
    }

    if (argc > 1 && string(argv[1]) == "sf19profile") return s19ProfileMain(argc, argv);
    if (argc > 1 && string(argv[1]) == "bench") {
        // an optional third argument selects the network, so the two generations can be compared
        // with everything else (node counts, search) held fixed
        if (argc > 3) {
            string err;
            if (!NNUE::load(argv[3], err)) { cerr << "NET LOAD FAILED: " << err << endl; return 1; }
        }
        return benchMain(argc > 2 ? atoi(argv[2]) : 11);
    }

#ifdef USE_SYZYGY
    atexit(tb_free);
    if (const char* path = getenv("SYZYGY_PATH")) cerr << tbSetPath(path) << endl;
#endif
    if (argc > 1 && string(argv[1]) == "uci") {
        uciLoop();
        return 0;
    }

    // banner goes to stderr so it cannot pollute the UCI stream when a GUI starts us without arguments
    cerr << "Single-File C++ Chess Engine" << endl;
    cerr << "Type 'uci' for UCI mode, or press Enter / type 'play' for interactive mode." << endl;
    
    string line;
    if (getline(cin, line)) {
        trimStr(line);
        if (line == "play" || line == "") return interactiveMain();
        // Anything else is treated as a UCI session. Hand the first line over so it is not lost
        // (previously the first "uci"/"position" command was swallowed and uciok was printed twice).
        uciLoop(line);
        return 0;
    }
    return 0;
}
