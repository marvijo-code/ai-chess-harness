#pragma once

#include "types.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace vijo {

enum Bound : uint8_t {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
};

struct TTEntry {
    uint64_t key;
    Move move;
    int16_t score;
    int16_t eval;
    int8_t depth;
    uint8_t gen_bound; // bits 0..1: Bound, bit 2: pv flag, bits 3..7: generation (0..31)

    Bound bound() const { return static_cast<Bound>(gen_bound & 3u); }
    bool pv() const { return (gen_bound & 4u) != 0; }
    uint8_t gen() const { return static_cast<uint8_t>(gen_bound >> 3); }
};

static_assert(sizeof(TTEntry) == 16, "TTEntry must be exactly 16 bytes");

// Lockless XOR-keyed atomic entry (16 bytes): key_xor_data stores (key ^ data).
// Concurrent readers verify (key_xor_data ^ data) == key so torn reads are rejected.
struct AtomicTTEntry {
    std::atomic<uint64_t> key_xor_data{0};
    std::atomic<uint64_t> data{0};
};

static_assert(sizeof(AtomicTTEntry) == 16, "AtomicTTEntry must be exactly 16 bytes");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "std::atomic<uint64_t> must be lock-free");

struct alignas(64) TTBucket {
    AtomicTTEntry entries[4];
};

static_assert(sizeof(TTBucket) == 64, "TTBucket must be exactly 64 bytes");

inline int score_to_tt(int score, int ply) {
    if (score >= SCORE_MATE_IN_MAX_PLY) return score + ply;
    if (score <= SCORE_MATED_IN_MAX_PLY) return score - ply;
    return score;
}

inline int score_from_tt(int score, int ply) {
    if (score >= SCORE_MATE_IN_MAX_PLY) return score - ply;
    if (score <= SCORE_MATED_IN_MAX_PLY) return score + ply;
    return score;
}

class TranspositionTable {
public:
    TranspositionTable();
    ~TranspositionTable();

    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize(size_t mb);
    void clear();
    void new_search();

    bool probe(uint64_t key, TTEntry& out) const;
    void store(uint64_t key, Move move, int score, int eval, int depth, Bound bound, int ply, bool is_pv = false);
    void prefetch(uint64_t key) const;
    int hashfull() const;
    size_t size_mb() const { return size_mb_; }

private:
    size_t index(uint64_t key) const;

    TTBucket* buckets_ = nullptr;
    size_t bucket_count_ = 0;
    size_t size_mb_ = 32;
    std::atomic<uint8_t> generation_{0};
};

} // namespace vijo
