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
    uint16_t key16;
    Move move;
    int16_t score;
    int16_t eval;
    int8_t depth;
    uint8_t gen_bound; // bits 0..1: Bound, bit 2: pv flag, bits 3..7: generation (0..31)

    Bound bound() const { return static_cast<Bound>(gen_bound & 3u); }
    bool pv() const { return (gen_bound & 4u) != 0; }
    uint8_t gen() const { return static_cast<uint8_t>(gen_bound >> 3); }
};

static_assert(sizeof(TTEntry) == 10, "TTEntry must be exactly 10 bytes");

constexpr int TT_CLUSTER_ENTRIES = 3;

// Lock-free SMP-safe 32-byte cluster holding 3 compact 10-byte TT entries (30 B) + 2 B pad.
// Each slot pairs an aligned atomic 64-bit payload (move/score/eval/depth/gen_bound) with an
// aligned atomic 16-bit XOR tag (key16 ^ fold16(data)), preventing torn payload or key/move reads.
struct alignas(32) TTCluster {
    std::atomic<uint64_t> data[TT_CLUSTER_ENTRIES]{};
    std::atomic<uint16_t> key_xor[TT_CLUSTER_ENTRIES]{};
    uint16_t pad = 0;
};

static_assert(sizeof(TTCluster) == 32, "TTCluster must be exactly 32 bytes");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "std::atomic<uint64_t> must be lock-free");
static_assert(std::atomic<uint16_t>::is_always_lock_free, "std::atomic<uint16_t> must be lock-free");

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
    void clear(int threads = 1);
    void new_search();

    bool probe(uint64_t key, TTEntry& out) const;
    void store(uint64_t key, Move move, int score, int eval, int depth, Bound bound, int ply, bool is_pv = false);
    void prefetch(uint64_t key) const;
    int hashfull() const;
    size_t size_mb() const { return size_mb_; }

private:
    size_t index(uint64_t key) const;

    TTCluster* clusters_ = nullptr;
    size_t cluster_count_ = 0;
    size_t size_mb_ = 32;
    std::atomic<uint8_t> generation_{0};
};

} // namespace vijo
