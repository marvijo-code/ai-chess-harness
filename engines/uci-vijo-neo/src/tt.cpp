#include "tt.hpp"

#include <algorithm>
#include <new>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace vijo {

namespace {

inline uint64_t pack_tt_data(Move move, int16_t score, int16_t eval, int8_t depth, uint8_t gen_bound) {
    return static_cast<uint64_t>(move)
         | (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16)
         | (static_cast<uint64_t>(static_cast<uint16_t>(eval)) << 32)
         | (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48)
         | (static_cast<uint64_t>(gen_bound) << 56);
}

inline TTEntry unpack_tt_entry(uint64_t key, uint64_t data) {
    TTEntry e{};
    e.key = key;
    e.move = static_cast<Move>(data & 0xFFFFULL);
    e.score = static_cast<int16_t>(static_cast<uint16_t>((data >> 16) & 0xFFFFULL));
    e.eval = static_cast<int16_t>(static_cast<uint16_t>((data >> 32) & 0xFFFFULL));
    e.depth = static_cast<int8_t>(static_cast<uint8_t>((data >> 48) & 0xFFULL));
    e.gen_bound = static_cast<uint8_t>((data >> 56) & 0xFFULL);
    return e;
}

inline Bound data_bound(uint64_t data) {
    return static_cast<Bound>((data >> 56) & 3u);
}

inline bool data_pv(uint64_t data) {
    return ((data >> 56) & 4u) != 0;
}

inline uint8_t data_gen(uint64_t data) {
    return static_cast<uint8_t>((data >> 59) & 31u);
}

inline int8_t data_depth(uint64_t data) {
    return static_cast<int8_t>(static_cast<uint8_t>((data >> 48) & 0xFFULL));
}

TTBucket* alloc_buckets(size_t count) {
    if (count == 0) return nullptr;
    // TTBucket is alignas(64); C++20 new[] honors over-alignment automatically
    // and default-initializes every AtomicTTEntry field to 0.
    return new (std::nothrow) TTBucket[count];
}

void free_buckets(TTBucket* ptr) {
    delete[] ptr;
}

} // namespace

TranspositionTable::TranspositionTable() {
    resize(32);
}

TranspositionTable::~TranspositionTable() {
    free_buckets(buckets_);
}

void TranspositionTable::resize(size_t mb) {
    mb = std::clamp<size_t>(mb, 1, 1024);
    size_t new_count = (mb * 1024ULL * 1024ULL) / sizeof(TTBucket);
    if (new_count == 0) new_count = 1;

    free_buckets(buckets_);
    buckets_ = alloc_buckets(new_count);
    bucket_count_ = buckets_ ? new_count : 0;
    size_mb_ = mb;
    generation_.store(0, std::memory_order_relaxed);
}

void TranspositionTable::clear() {
    if (buckets_ && bucket_count_ > 0) {
        for (size_t i = 0; i < bucket_count_; ++i) {
            for (int j = 0; j < 4; ++j) {
                buckets_[i].entries[j].key_xor_data.store(0, std::memory_order_relaxed);
                buckets_[i].entries[j].data.store(0, std::memory_order_relaxed);
            }
        }
    }
    generation_.store(0, std::memory_order_relaxed);
}

void TranspositionTable::new_search() {
    uint8_t cur = generation_.load(std::memory_order_relaxed);
    generation_.store(static_cast<uint8_t>((cur + 1) & 31u), std::memory_order_relaxed);
}

size_t TranspositionTable::index(uint64_t key) const {
#ifdef _MSC_VER
    unsigned __int64 hi = 0;
    _umul128(key, static_cast<unsigned __int64>(bucket_count_), &hi);
    return static_cast<size_t>(hi);
#else
    return static_cast<size_t>((static_cast<unsigned __int128>(key) * bucket_count_) >> 64);
#endif
}

void TranspositionTable::prefetch(uint64_t key) const {
    if (!buckets_) return;
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&buckets_[index(key)]);
#endif
}

bool TranspositionTable::probe(uint64_t key, TTEntry& out) const {
    if (!buckets_) return false;
    const TTBucket& bucket = buckets_[index(key)];
    for (int i = 0; i < 4; ++i) {
        uint64_t d = bucket.entries[i].data.load(std::memory_order_relaxed);
        uint64_t k = bucket.entries[i].key_xor_data.load(std::memory_order_relaxed) ^ d;
        if (k == key && data_bound(d) != BOUND_NONE) {
            out = unpack_tt_entry(k, d);
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(uint64_t key, Move move, int score, int eval, int depth, Bound bound, int ply, bool is_pv) {
    if (!buckets_) return;
    TTBucket& bucket = buckets_[index(key)];
    const uint8_t cur_gen = generation_.load(std::memory_order_relaxed);

    int target_idx = 0;
    uint64_t target_data = 0;
    bool found_same = false;
    int worst_value = 1000000;

    for (int i = 0; i < 4; ++i) {
        uint64_t d = bucket.entries[i].data.load(std::memory_order_relaxed);
        uint64_t k = bucket.entries[i].key_xor_data.load(std::memory_order_relaxed) ^ d;
        Bound b = data_bound(d);
        if (k == key && b != BOUND_NONE) {
            target_idx = i;
            target_data = d;
            found_same = true;
            break;
        }
        if (b == BOUND_NONE) {
            target_idx = i;
            target_data = d;
            break;
        }
        int age = static_cast<int>((cur_gen - data_gen(d)) & 31u);
        int val = static_cast<int>(data_depth(d)) + (data_pv(d) ? 2 : 0) - 8 * age;
        if (val < worst_value) {
            worst_value = val;
            target_idx = i;
            target_data = d;
        }
    }

    if (found_same) {
        TTEntry old = unpack_tt_entry(key, target_data);
        if (bound != BOUND_EXACT && old.gen() == cur_gen &&
            depth + 4 + (is_pv ? 2 : 0) < static_cast<int>(old.depth)) {
            if (move != MOVE_NONE && old.move == MOVE_NONE) {
                uint64_t updated = pack_tt_data(move, old.score, old.eval, old.depth, old.gen_bound);
                bucket.entries[target_idx].data.store(updated, std::memory_order_relaxed);
                bucket.entries[target_idx].key_xor_data.store(key ^ updated, std::memory_order_relaxed);
            }
            return;
        }
        if (move == MOVE_NONE) {
            move = old.move;
        }
        if (eval == SCORE_NONE && old.eval != SCORE_NONE) {
            eval = old.eval;
        }
        if (old.pv()) {
            is_pv = true;
        }
    }

    uint8_t gb = static_cast<uint8_t>((cur_gen << 3) | (is_pv ? 4u : 0u) | static_cast<uint8_t>(bound));
    uint64_t new_data = pack_tt_data(
        move,
        static_cast<int16_t>(score_to_tt(score, ply)),
        static_cast<int16_t>(eval),
        static_cast<int8_t>(std::clamp(depth, -128, 127)),
        gb
    );

    bucket.entries[target_idx].data.store(new_data, std::memory_order_relaxed);
    bucket.entries[target_idx].key_xor_data.store(key ^ new_data, std::memory_order_relaxed);
}

int TranspositionTable::hashfull() const {
    if (!buckets_ || bucket_count_ == 0) return 0;
    const uint8_t cur_gen = generation_.load(std::memory_order_relaxed);
    size_t sample_buckets = std::min<size_t>(bucket_count_, 250);
    int used = 0;
    for (size_t i = 0; i < sample_buckets; ++i) {
        for (int j = 0; j < 4; ++j) {
            uint64_t d = buckets_[i].entries[j].data.load(std::memory_order_relaxed);
            if (data_bound(d) != BOUND_NONE && data_gen(d) == cur_gen) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000ULL) / (sample_buckets * 4ULL));
}

} // namespace vijo
