#include "tt.hpp"

#include <algorithm>
#include <new>
#include <thread>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace vijo {

namespace {

inline uint16_t fold16(uint64_t d) {
    uint32_t x = static_cast<uint32_t>(d ^ (d >> 32));
    return static_cast<uint16_t>(x ^ (x >> 16));
}

inline uint64_t pack_tt_data(Move move, int16_t score, int16_t eval, int8_t depth, uint8_t gen_bound) {
    return static_cast<uint64_t>(move)
         | (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16)
         | (static_cast<uint64_t>(static_cast<uint16_t>(eval)) << 32)
         | (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48)
         | (static_cast<uint64_t>(gen_bound) << 56);
}

inline TTEntry unpack_tt_entry(uint16_t key16, uint64_t data) {
    TTEntry e{};
    e.key16 = key16;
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

TTCluster* alloc_clusters(size_t count) {
    if (count == 0) return nullptr;
    // TTCluster is alignas(32); C++20 new[] honors over-alignment automatically
    // and zero-initializes every atomic slot to 0.
    return new (std::nothrow) TTCluster[count];
}

void free_clusters(TTCluster* ptr) {
    delete[] ptr;
}

} // namespace

TranspositionTable::TranspositionTable() {
    resize(32);
}

TranspositionTable::~TranspositionTable() {
    free_clusters(clusters_);
}

void TranspositionTable::resize(size_t mb) {
    mb = std::clamp<size_t>(mb, 1, 1024);
    size_t new_count = (mb * 1024ULL * 1024ULL) / sizeof(TTCluster);
    if (new_count == 0) new_count = 1;

    free_clusters(clusters_);
    clusters_ = alloc_clusters(new_count);
    cluster_count_ = clusters_ ? new_count : 0;
    size_mb_ = mb;
    generation_.store(0, std::memory_order_relaxed);
}

void TranspositionTable::clear(int threads) {
    if (clusters_ && cluster_count_ > 0) {
        auto clear_range = [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                for (int j = 0; j < TT_CLUSTER_ENTRIES; ++j) {
                    clusters_[i].data[j].store(0, std::memory_order_relaxed);
                    clusters_[i].key_xor[j].store(0, std::memory_order_relaxed);
                }
            }
        };

        int n_threads = std::clamp(threads, 1, 8);
        if (n_threads <= 1 || cluster_count_ < 65536) {
            clear_range(0, cluster_count_);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(n_threads - 1));
            size_t chunk = (cluster_count_ + static_cast<size_t>(n_threads) - 1) / static_cast<size_t>(n_threads);
            for (int t = 1; t < n_threads; ++t) {
                size_t begin = static_cast<size_t>(t) * chunk;
                size_t end = std::min(cluster_count_, begin + chunk);
                if (begin < end) {
                    workers.emplace_back(clear_range, begin, end);
                }
            }
            clear_range(0, std::min(cluster_count_, chunk));
            for (auto& th : workers) {
                if (th.joinable()) th.join();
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
    _umul128(key, static_cast<unsigned __int64>(cluster_count_), &hi);
    return static_cast<size_t>(hi);
#else
    return static_cast<size_t>((static_cast<unsigned __int128>(key) * cluster_count_) >> 64);
#endif
}

void TranspositionTable::prefetch(uint64_t key) const {
    if (!clusters_) return;
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&clusters_[index(key)]);
#endif
}

bool TranspositionTable::probe(uint64_t key, TTEntry& out) const {
    if (!clusters_) return false;
    const TTCluster& cluster = clusters_[index(key)];
    const uint16_t key16 = static_cast<uint16_t>(key);
    for (int i = 0; i < TT_CLUSTER_ENTRIES; ++i) {
        uint64_t d = cluster.data[i].load(std::memory_order_relaxed);
        if (data_bound(d) == BOUND_NONE) continue;
        uint16_t k = static_cast<uint16_t>(cluster.key_xor[i].load(std::memory_order_relaxed) ^ fold16(d));
        if (k == key16) {
            out = unpack_tt_entry(k, d);
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(uint64_t key, Move move, int score, int eval, int depth, Bound bound, int ply, bool is_pv) {
    if (!clusters_) return;
    TTCluster& cluster = clusters_[index(key)];
    const uint16_t key16 = static_cast<uint16_t>(key);
    const uint8_t cur_gen = generation_.load(std::memory_order_relaxed);

    int target_idx = 0;
    uint64_t target_data = 0;
    bool found_same = false;
    int worst_value = 1000000;

    for (int i = 0; i < TT_CLUSTER_ENTRIES; ++i) {
        uint64_t d = cluster.data[i].load(std::memory_order_relaxed);
        Bound b = data_bound(d);
        if (b == BOUND_NONE) {
            target_idx = i;
            target_data = d;
            break;
        }
        uint16_t k = static_cast<uint16_t>(cluster.key_xor[i].load(std::memory_order_relaxed) ^ fold16(d));
        if (k == key16) {
            target_idx = i;
            target_data = d;
            found_same = true;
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
        TTEntry old = unpack_tt_entry(key16, target_data);
        if (bound != BOUND_EXACT && old.gen() == cur_gen &&
            depth + 4 + (is_pv ? 2 : 0) < static_cast<int>(old.depth)) {
            if (move != MOVE_NONE && old.move == MOVE_NONE) {
                uint64_t updated = pack_tt_data(move, old.score, old.eval, old.depth, old.gen_bound);
                cluster.data[target_idx].store(updated, std::memory_order_relaxed);
                cluster.key_xor[target_idx].store(static_cast<uint16_t>(key16 ^ fold16(updated)), std::memory_order_relaxed);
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

    cluster.data[target_idx].store(new_data, std::memory_order_relaxed);
    cluster.key_xor[target_idx].store(static_cast<uint16_t>(key16 ^ fold16(new_data)), std::memory_order_relaxed);
}

int TranspositionTable::hashfull() const {
    if (!clusters_ || cluster_count_ == 0) return 0;
    const uint8_t cur_gen = generation_.load(std::memory_order_relaxed);
    size_t sample_clusters = std::min<size_t>(cluster_count_, 334);
    int used = 0;
    for (size_t i = 0; i < sample_clusters; ++i) {
        for (int j = 0; j < TT_CLUSTER_ENTRIES; ++j) {
            uint64_t d = clusters_[i].data[j].load(std::memory_order_relaxed);
            if (data_bound(d) != BOUND_NONE && data_gen(d) == cur_gen) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000ULL) / (sample_clusters * static_cast<size_t>(TT_CLUSTER_ENTRIES)));
}

} // namespace vijo
