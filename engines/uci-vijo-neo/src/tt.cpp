#include "tt.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#ifdef _MSC_VER
#include <intrin.h>
#include <malloc.h>
#endif

namespace vijo {

namespace {

TTBucket* alloc_buckets(size_t count) {
    size_t bytes = count * sizeof(TTBucket);
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, 64);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, bytes) != 0) ptr = nullptr;
#endif
    if (ptr) {
        std::memset(ptr, 0, bytes);
    }
    return static_cast<TTBucket*>(ptr);
}

void free_buckets(TTBucket* ptr) {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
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
    generation_ = 0;
}

void TranspositionTable::clear() {
    if (buckets_ && bucket_count_ > 0) {
        std::memset(buckets_, 0, bucket_count_ * sizeof(TTBucket));
    }
    generation_ = 0;
}

void TranspositionTable::new_search() {
    generation_ = static_cast<uint8_t>((generation_ + 1) & 31u);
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
        if (bucket.entries[i].key == key && bucket.entries[i].bound() != BOUND_NONE) {
            out = bucket.entries[i];
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(uint64_t key, Move move, int score, int eval, int depth, Bound bound, int ply, bool is_pv) {
    if (!buckets_) return;
    TTBucket& bucket = buckets_[index(key)];
    TTEntry* target = &bucket.entries[0];

    bool found_same = false;
    int worst_value = 1000000;

    for (int i = 0; i < 4; ++i) {
        TTEntry& e = bucket.entries[i];
        if (e.key == key && e.bound() != BOUND_NONE) {
            target = &e;
            found_same = true;
            break;
        }
        if (e.bound() == BOUND_NONE) {
            target = &e;
            break;
        }
        int age = static_cast<int>((generation_ - e.gen()) & 31u);
        int val = static_cast<int>(e.depth) + (e.pv() ? 2 : 0) - 8 * age;
        if (val < worst_value) {
            worst_value = val;
            target = &e;
        }
    }

    if (found_same) {
        if (bound != BOUND_EXACT && target->gen() == generation_ &&
            depth + 4 + (is_pv ? 2 : 0) < static_cast<int>(target->depth)) {
            if (move != MOVE_NONE && target->move == MOVE_NONE) {
                target->move = move;
            }
            return;
        }
        if (move == MOVE_NONE) {
            move = target->move;
        }
        if (eval == SCORE_NONE && target->eval != SCORE_NONE) {
            eval = target->eval;
        }
        if (target->pv()) {
            is_pv = true;
        }
    }

    target->key = key;
    target->move = move;
    target->score = static_cast<int16_t>(score_to_tt(score, ply));
    target->eval = static_cast<int16_t>(eval);
    target->depth = static_cast<int8_t>(std::clamp(depth, -128, 127));
    target->gen_bound = static_cast<uint8_t>((generation_ << 3) | (is_pv ? 4u : 0u) | static_cast<uint8_t>(bound));
}

int TranspositionTable::hashfull() const {
    if (!buckets_ || bucket_count_ == 0) return 0;
    size_t sample_buckets = std::min<size_t>(bucket_count_, 250);
    int used = 0;
    for (size_t i = 0; i < sample_buckets; ++i) {
        for (int j = 0; j < 4; ++j) {
            const TTEntry& e = buckets_[i].entries[j];
            if (e.bound() != BOUND_NONE && e.gen() == generation_) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000ULL) / (sample_buckets * 4ULL));
}

} // namespace vijo
