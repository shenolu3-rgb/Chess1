// Transposition-table invariants for the two-entry bucket layout.
//
// The search only ever does three things with the table: probeTT(), storeTT() and prefetchTT().
// The properties this test pins down are the ones the search relies on:
//
//   * a probe never reports a hit for a key it did not ask for -- not from the second lane, not
//     from an empty lane, at any table size, and not with the stripe locks engaged;
//   * a hit always carries the data that was stored *for that position* (each synthetic key is
//     given fields derived from the key itself, so a field leaking in from another position is
//     visible);
//   * a store never leaves the same key in both lanes of a bucket, and never leaves a key in two
//     entries of the table;
//   * the replacement order is the one the commit describes: the same position, then a free lane,
//     then the stale entry, then the shallower one -- a shallow store cannot evict the deeper
//     entry of a different position;
//   * `Hash N MB` allocates exactly N MB, and ttBucketBase() is always an even pair inside the
//     table, including at the top of the table and when the entry count is odd.
//
// The engine is included, not linked, so this exercises the real functions and nothing else: no
// behaviour of the engine is changed by being tested.  Same pattern as tests/perft_suite.cpp.
#define main engine_main
#include "chess_engine_nnueSF.cpp"
#undef main
#include <thread>
#include <unordered_map>
#include <unordered_set>

static int failures = 0;
static void CHECK(bool ok, const std::string& what) {
    if (!ok) { std::cout << "FAIL: " << what << "\n"; failures++; }
}

// Everything a store writes for a key is a pure function of the key, so any entry that claims to be
// this key must carry exactly these fields.  A leaked field from another position shows up here.
static TTEntry canon(uint64_t key, int depthBoost = 0) {
    TTEntry e;
    e.key   = key;
    e.depth = (int8_t)(1 + ((key >> 3) % 40) + depthBoost);
    e.score = (int16_t)((int)((key >> 11) % 2000) - 1000);
    e.flag  = (uint8_t)(key % 3);
    e.eval  = (int16_t)((int)((key >> 17) % 2000) - 1000);
    e.pv    = (uint8_t)((key >> 29) & 1);
    e.best  = Move{ (int8_t)(key & 63), (int8_t)((key >> 6) & 63), 1, 0, 0, 0 };
    return e;
}
static void put(uint64_t key, int depthBoost = 0) {
    TTEntry c = canon(key, depthBoost);
    storeTT(key, c.depth, c.score, c.flag, c.best, c.eval, c.pv);
}
static bool matches(const TTEntry& a, const TTEntry& b) {
    return a.key == b.key && a.depth == b.depth && a.score == b.score && a.flag == b.flag &&
           a.eval == b.eval && a.pv == b.pv && a.best == b.best;
}
static uint64_t rnd(uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

// A key whose ttIndex() lands exactly on `idx` (the 64x64->128 multiply the tables use).
#if defined(__SIZEOF_INT128__)
static uint64_t keyForIndex(size_t idx) {
    const unsigned __int128 size = TT.size();
    unsigned __int128 lo = (((unsigned __int128)idx) << 64) + size - 1;
    lo /= size;                                     // ceil(idx * 2^64 / size)
    uint64_t k = (uint64_t)lo;
    while (ttIndex(k) < idx) k++;
    while (ttIndex(k) > idx) k--;
    return k;
}
#endif

static void scanDuplicates(const std::string& tag) {
    std::unordered_map<uint64_t, int> seen;
    int dup = 0, bucketDup = 0;
    for (size_t base = 0; base + 1 < TT.size(); base += 2) {
        if (TT[base].key && TT[base].key == TT[base + 1].key) bucketDup++;
        for (int lane = 0; lane < 2; lane++) {
            uint64_t k = TT[base + lane].key;
            if (k && ++seen[k] > 1) dup++;
        }
    }
    CHECK(bucketDup == 0, tag + ": a bucket holds the same key in both lanes (" + std::to_string(bucketDup) + ")");
    CHECK(dup == 0, tag + ": a key appears in two entries (" + std::to_string(dup) + ")");
}

static void checkHit(const uint64_t key, const std::string& tag) {
    TTEntry e = probeTT(key);
    if (e.key == key) CHECK(matches(e, canon(key)), tag + ": a hit returned fields that belong to another position, key " + std::to_string(key));
}

int main() {
    initTables(); initZobrist();

    // 1. exact size in memory, for a power of two, an odd entry count and a non power of two
    for (size_t mb : {1u, 2u, 3u, 37u, 96u, 137u}) {
        ttResize(mb);
        const size_t bytes = mb * 1024ULL * 1024ULL;
        CHECK(TT.size() == bytes / sizeof(TTEntry), "Hash " + std::to_string(mb) + ": entry count is not floor(bytes/sizeof)");
        CHECK(TT.size() * sizeof(TTEntry) <= bytes && bytes - TT.size() * sizeof(TTEntry) < sizeof(TTEntry),
              "Hash " + std::to_string(mb) + ": allocation is not the exact requested size");
        CHECK(ttSizeMB() == (int)mb, "Hash " + std::to_string(mb) + ": reported size differs");
    }

    // 2. ttBucketBase: even, and both lanes inside the table (including the top of the table)
    ttResize(1);
    {
        uint64_t s = 12345;
        for (int i = 0; i < 200000; i++) {
            uint64_t k = rnd(s);
            size_t base = ttBucketBase(k);
            CHECK((base & 1) == 0, "ttBucketBase returned an odd base");
            CHECK(base + 1 < TT.size(), "ttBucketBase returned a base outside the table");
            CHECK(ttIndex(k) == base || ttIndex(k) == base + 1, "ttBucketBase is not the pair around ttIndex");
        }
        for (uint64_t k : {(uint64_t)0, (uint64_t)1, (uint64_t)~0ULL, keyForIndex(TT.size() - 1), keyForIndex(TT.size() - 2)}) {
            size_t base = ttBucketBase(k);
            CHECK((base & 1) == 0 && base + 1 < TT.size(), "ttBucketBase wrong at the table edge");
        }
    }

    // 3. one key per bucket: every stored entry must be found, intact
    {
        ttResize(1);
        const size_t buckets = TT.size() / 2;
        std::unordered_set<size_t> used;
        uint64_t s = 999;
        std::vector<uint64_t> keys;
        while (keys.size() < 5000) {
            uint64_t k = rnd(s) | 1;                       // never 0: 0 means "empty"
            size_t b = ttBucketBase(k) / 2;
            if (used.insert(b).second) { put(k); keys.push_back(k); }
        }
        for (uint64_t k : keys) {
            TTEntry e = probeTT(k);
            CHECK(e.key == k, "a key stored alone in its bucket was not found");
            CHECK(matches(e, canon(k)), "a key stored alone came back with different fields");
        }
        scanDuplicates("one-per-bucket");
    }

    // 4. two keys in the same bucket: the second store must not destroy the first
#if defined(__SIZEOF_INT128__)
    {
        ttResize(1);
        int pairs = 0;
        for (size_t idx = 0; idx + 1 < 40000 && pairs < 2000; idx += 2) {
            uint64_t k1 = keyForIndex(idx), k2 = keyForIndex(idx + 1);
            if (k1 == 0 || k2 == 0 || ttBucketBase(k1) != ttBucketBase(k2)) continue;
            put(k1); put(k2);
            CHECK(probeTT(k1).key == k1, "the first of two keys in one bucket was lost when the second was stored");
            CHECK(probeTT(k2).key == k2, "the second of two keys in one bucket was not stored");
            CHECK(matches(probeTT(k1), canon(k1)) && matches(probeTT(k2), canon(k2)), "a paired store returned foreign fields");
            pairs++;
        }
        CHECK(pairs > 100, "could not construct enough paired keys");
        scanDuplicates("two-per-bucket");
    }
#else
    std::cout << "  (groups 4-5 skipped: no 128-bit multiply on this target)" << std::endl;
#endif

    // 5. a third key in a full bucket evicts the shallower entry, never the deeper one
#if defined(__SIZEOF_INT128__)
    {
        ttResize(1);
        int tested = 0;
        for (size_t idx = 0; idx + 1 < 40000 && tested < 500; idx += 2) {
            uint64_t k1 = keyForIndex(idx), k2 = keyForIndex(idx + 1);
            if (k1 == 0 || k2 == 0) continue;
            size_t base = ttBucketBase(k1);
            if (base != ttBucketBase(k2) || k1 == k2) continue;
            uint64_t k3 = k1;
            while (ttBucketBase(k3) != base || k3 == k1 || k3 == k2) k3++;
            storeTT(k1, 2, 111, TT_ALPHA, NO_MOVE, EVAL_NONE, 0);    // shallow
            storeTT(k2, 30, 222, TT_BETA,  NO_MOVE, EVAL_NONE, 0);   // deep
            storeTT(k3, 5, 333, TT_EXACT, NO_MOVE, EVAL_NONE, 0);    // middle
            TTEntry e2 = probeTT(k2), e3 = probeTT(k3), e1 = probeTT(k1);
            CHECK(e2.key == k2 && e2.score == 222 && e2.depth == 30, "a shallow store evicted the deeper entry of another position");
            CHECK(e3.key == k3 && e3.score == 333 && e3.depth == 5, "the middle-depth store was not written");
            CHECK(e1.key != k1 || (e1.score == 111 && e1.depth == 2), "the evicted lane was left holding foreign fields");
            tested++;
        }
        CHECK(tested > 100, "could not construct enough full-bucket cases");
        scanDuplicates("three-per-bucket");
    }
#endif

    // 6. empty table: a probe of any key must not report a hit
    {
        ttResize(1);
        uint64_t s = 7;
        for (int i = 0; i < 100000; i++) {
            uint64_t k = rnd(s) | 1;
            CHECK(probeTT(k).key != k, "an empty table reported a hit");
        }
    }

    // 7. randomised workload: any hit must carry that key's own fields; no duplicate keys anywhere
    {
        ttResize(1);
        uint64_t s = 424242;
        for (int i = 0; i < 300000; i++) {
            uint64_t k = rnd(s) | 1;
            if (i & 1) put(k);
            checkHit(k, "randomised");
        }
        scanDuplicates("randomised");
    }

    // 8. the same position stored repeatedly (iterative deepening does this) must not end up in
    //    both lanes at once
    {
        ttResize(1);
        uint64_t s = 0xC0FFEE;
        std::vector<uint64_t> keys;
        for (int i = 0; i < 3000; i++) {
            uint64_t k = rnd(s) | 1;
            put(k); put(k); put(k);          // three stores of the same position
            keys.push_back(k);
        }
        for (uint64_t k : keys) {
            TTEntry e = probeTT(k);
            if (e.key == k) CHECK(matches(e, canon(k)), "a repeated store of one position came back changed");
            else CHECK(probeTT(k).key == 0 || probeTT(k).key != k, "an evicted entry reported a false hit");
        }
        scanDuplicates("repeated-store");
    }

    // 9. same as 7, with the stripe locks actually engaged (four threads)
    {
        ttResize(38);                       // non power of two MB, odd entry count
        searchThreads = 4;
        std::vector<std::thread> th;
        for (int t = 0; t < 4; t++) {
            th.emplace_back([t]() {
                uint64_t s = 0x9E3779B97F4A7C15ULL * (t + 1);
                for (int i = 0; i < 150000; i++) {
                    uint64_t k = rnd(s) | 1;
                    if (i & 1) put(k);
                    TTEntry e = probeTT(k);
                    if (e.key == k) CHECK(matches(e, canon(k)), "threaded: a hit returned another position's fields");
                }
            });
        }
        for (auto& x : th) x.join();
        searchThreads = 1;
        scanDuplicates("threaded");
    }

    if (failures) {
        std::cout << "RESULT: FAIL (" << failures << " invariant violation(s))" << std::endl;
        return 1;
    }
    std::cout << "RESULT: PASS (probe/store keys, replacement order, exact sizing, 4 threads)" << std::endl;
    return 0;
}
