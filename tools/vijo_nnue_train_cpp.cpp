// Standalone C++17 OpenMP + AVX2 Pure/Residual NNUE v3 trainer for uci-vijo-neo.
// Trains (K*768 -> H)x2 -> B SCReLU networks (default: Pure (8x768 -> 512)x2 -> 8,
// exact 6,308,928-byte VNNUE03 binary with flags=0 matching engines/uci-vijo-neo).
//
// Build (standalone pure trainer):
//   g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Werror tools/vijo_nnue_train_cpp.cpp -o vijo_nnue_train_cpp
// Build (linked with exact uci-vijo-neo classical Evaluator for --mode residual on TSVs):
//   g++ -O3 -march=native -fopenmp -std=c++20 -DVIJO_TRAINER_LINK_ENGINE_EVAL -Iengines/uci-vijo-neo/src
//       -Wall -Wextra -Werror tools/vijo_nnue_train_cpp.cpp
//       engines/uci-vijo-neo/src/bitboard.cpp engines/uci-vijo-neo/src/zobrist.cpp
//       engines/uci-vijo-neo/src/position.cpp engines/uci-vijo-neo/src/movegen.cpp
//       engines/uci-vijo-neo/src/eval.cpp -o vijo_nnue_train_cpp
//
// Input formats (repeatable --input):
//   - Plain TSV / pipe file or stdin "-" (`FEN\tcp[\twdl]`)
//   - Fast binary cache `.vcache` (magic "VIJOCAC1" + 32-byte records, via --save-cache / --load-cache)
//   - Raw 32-byte VijoTrainSample `.bin` shards (matching engines/uci-vijo-neo/nnue_train/format.py)

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifndef _WIN32
#include <unistd.h>
#endif

#ifdef VIJO_TRAINER_LINK_ENGINE_EVAL
#include "bitboard.hpp"
#include "eval.hpp"
#include "position.hpp"
#include "zobrist.hpp"
#endif

namespace {

// =========================================================================
// Exact .vnnue v3 binary contract matching engines/uci-vijo-neo/src/nnue.{hpp,cpp}
// =========================================================================
constexpr char MAGIC_V3[8] = {'V', 'N', 'N', 'U', 'E', '0', '3', '\0'};
constexpr uint32_t VERSION_V3 = 3u;
constexpr int INPUT_SIZE = 768;
constexpr int MAX_KING_BUCKETS = 8;
constexpr int MAX_HIDDEN_SIZE = 512;
constexpr int MAX_OUT_BUCKETS = 8;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int DEFAULT_EVAL_SCALE = 400;
constexpr uint32_t FLAG_RESIDUAL = 1u;
constexpr uint32_t FLAG_WDL_TRAINED = 2u;
constexpr uint32_t FLAG_WIDE_RESIDUAL = 4u;
constexpr size_t HEADER_V3_BYTES = 48;

constexpr float FT_FLOAT_CLAMP = 1.98f;
constexpr float FT_PART_CLAMP = 1.50f;
constexpr int OUT_W_INT_MAX = 127;
constexpr float OUT_W_FLOAT_CLAMP = static_cast<float>(OUT_W_INT_MAX) / static_cast<float>(QB);
constexpr int OUT_B_INT_MAX = 32767;
constexpr float OUT_B_FLOAT_CLAMP = static_cast<float>(OUT_B_INT_MAX) / static_cast<float>(QA * QB);

constexpr char CACHE_MAGIC[8] = {'V', 'I', 'J', 'O', 'C', 'A', 'C', '1'};
constexpr uint8_t WDL_EVAL_ONLY = 255u;
constexpr uint8_t SAMPLE_FLAG_HAS_CLASSICAL = 1u;
constexpr uint8_t SAMPLE_FLAG_HAS_FRAC_WDL = 4u;

#pragma pack(push, 1)
struct TrainRecord {
    uint64_t occ;
    uint8_t pieces[16];
    int16_t score_white;
    uint8_t wdl;
    uint8_t stm;
    uint8_t ply;
    uint8_t flags;
    int16_t extra;
};
#pragma pack(pop)

static_assert(sizeof(TrainRecord) == 32, "TrainRecord must be exact 32 bytes");

// 32-byte aligned allocator for AVX2 vectors
template <typename T>
struct AlignedVec {
    T* ptr = nullptr;
    size_t n = 0;

    AlignedVec() = default;
    explicit AlignedVec(size_t count, T init_val = T{}) { resize(count, init_val); }
    ~AlignedVec() { reset(); }

    AlignedVec(const AlignedVec&) = delete;
    AlignedVec& operator=(const AlignedVec&) = delete;

    AlignedVec(AlignedVec&& o) noexcept : ptr(o.ptr), n(o.n) {
        o.ptr = nullptr;
        o.n = 0;
    }
    AlignedVec& operator=(AlignedVec&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            n = o.n;
            o.ptr = nullptr;
            o.n = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr) {
            ::operator delete[](ptr, std::align_val_t{32});
            ptr = nullptr;
            n = 0;
        }
    }

    void resize(size_t count, T init_val = T{}) {
        reset();
        if (count == 0) return;
        const size_t padded = ((count * sizeof(T) + 31ULL) & ~size_t(31ULL)) / sizeof(T);
        ptr = static_cast<T*>(::operator new[](padded * sizeof(T), std::align_val_t{32}));
        n = count;
        std::fill_n(ptr, padded, init_val);
    }

    void zero() noexcept {
        if (ptr && n > 0) std::memset(ptr, 0, n * sizeof(T));
    }

    void copy_from(const AlignedVec<T>& src) {
        if (n != src.n) resize(src.n);
        if (n > 0) std::memcpy(ptr, src.ptr, n * sizeof(T));
    }

    T* data() noexcept { return ptr; }
    const T* data() const noexcept { return ptr; }
    size_t size() const noexcept { return n; }
    T& operator[](size_t i) noexcept { return ptr[i]; }
    const T& operator[](size_t i) const noexcept { return ptr[i]; }
};

// =========================================================================
// Deterministic PRNG (SplitMix64 + Box-Muller normal)
// =========================================================================
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    float next_normal(float stddev) {
        double u1 = std::max(1e-12, next_uniform());
        double u2 = next_uniform();
        double r = std::sqrt(-2.0 * std::log(u1));
        return static_cast<float>(r * std::cos(6.28318530717958647692 * u2) * stddev);
    }
};

// =========================================================================
// Self-contained SHA-256 (zero external dependencies)
// =========================================================================
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        total_len_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_len_ += len;
        size_t idx = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, static_cast<size_t>(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            idx += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (idx + 64 <= len) {
            compress(data + idx);
            idx += 64;
        }
        if (idx < len) {
            const size_t rem = len - idx;
            std::memcpy(buf_, data + idx, rem);
            buf_len_ = rem;
        }
    }

    std::string final_hex() {
        const uint64_t total_bits = total_len_ * 8ULL;
        uint8_t pad[72] = {};
        pad[0] = 0x80u;
        const size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
        update(pad, pad_len);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        }
        update(len_be, 8);

        static const char HEX[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            uint32_t v = h_[i];
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + j)] = HEX[(v >> (28 - 4 * j)) & 0xFu];
            }
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];

        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8] = {};
    uint64_t total_len_ = 0;
    uint8_t buf_[64] = {};
    size_t buf_len_ = 0;
};

// =========================================================================
// Exact NNUE v3 Indexing Helpers (matching engines/uci-vijo-neo/src/nnue.hpp)
// =========================================================================
inline int output_bucket(int piece_count, int num_buckets) {
    if (num_buckets <= 1) return 0;
    const int div = (32 + num_buckets - 1) / num_buckets;
    const int b = (std::max(piece_count, 2) - 2) / div;
    return std::clamp(b, 0, num_buckets - 1);
}

inline int king_mirror_mask(int persp, int ksq, bool mirrored) {
    if (!mirrored) return 0;
    const int rel_ksq = (persp == 0) ? ksq : (ksq ^ 56);
    return ((rel_ksq & 7) >= 4) ? 7 : 0;
}

inline int king_bucket(int persp, int ksq, int num_king_buckets, bool mirrored) {
    if (num_king_buckets <= 1) return 0;
    const int rel_ksq = (persp == 0) ? ksq : (ksq ^ 56);
    const int m_mask = mirrored ? (((rel_ksq & 7) >= 4) ? 7 : 0) : 0;
    const int m_ksq = rel_ksq ^ m_mask;
    const int f = m_ksq & 7;
    const int r = m_ksq >> 3;
    if (num_king_buckets == 8) {
        if (r == 0) return (f <= 1) ? 0 : 1;
        if (r == 1) return (f <= 1) ? 2 : 3;
        if (r == 2) return (f <= 1) ? 4 : 5;
        if (r == 3) return 6;
        return 7;
    }
    int b;
    if (r <= 1) {
        b = (f <= 1) ? 0 : 1;
    } else if (r <= 3) {
        b = 2;
    } else {
        b = 3;
    }
    return std::min(b, num_king_buckets - 1);
}

struct KingLuts {
    int kb[2][64] = {};
    int mir[2][64] = {};
    int num_kb = 8;
    int num_ob = 8;
    bool mirrored = true;

    void init(int king_buckets, int out_buckets, bool mir_flag) {
        num_kb = king_buckets;
        num_ob = out_buckets;
        mirrored = mir_flag;
        for (int p = 0; p < 2; ++p) {
            for (int sq = 0; sq < 64; ++sq) {
                kb[p][sq] = king_bucket(p, sq, king_buckets, mir_flag);
                mir[p][sq] = king_mirror_mask(p, sq, mir_flag);
            }
        }
    }
};

struct DecodedPos {
    uint16_t stm_f[32];
    uint16_t opp_f[32];
    int n_pieces = 0;
    int out_b = 0;
    float score_stm = 0.0f;
    float target_wdl = 0.5f;
    float classical_logit = 0.0f;
};

inline float fast_sigmoid(float x) {
    if (x > 40.0f) return 1.0f;
    if (x < -40.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

inline void decode_record(
    const TrainRecord& rec,
    const KingLuts& luts,
    float inv_eval_scale,
    float wdl_lambda,
    bool is_residual,
    DecodedPos& out
) {
    uint64_t bb = rec.occ;
    int n = 0;
    int sqs[32];
    uint8_t nibs[32];
    int wksq = 4;
    int bksq = 60;

    while (bb && n < 32) {
        int sq = __builtin_ctzll(bb);
        bb &= bb - 1ULL;
        uint8_t bv = rec.pieces[n >> 1];
        uint8_t nib = ((n & 1) == 0) ? (bv & 0x0Fu) : ((bv >> 4) & 0x0Fu);
        sqs[n] = sq;
        nibs[n] = nib;
        if (nib == 5u) wksq = sq;
        else if (nib == 11u) bksq = sq;
        ++n;
    }

    const int stm = rec.stm & 1;
    const int opp = stm ^ 1;
    const int ksq_stm = (stm == 0) ? wksq : bksq;
    const int ksq_opp = (stm == 0) ? bksq : wksq;
    const int kb_stm = luts.kb[stm][ksq_stm];
    const int mir_stm = luts.mir[stm][ksq_stm];
    const int kb_opp = luts.kb[opp][ksq_opp];
    const int mir_opp = luts.mir[opp][ksq_opp];
    const int base_stm = kb_stm * INPUT_SIZE;
    const int base_opp = kb_opp * INPUT_SIZE;

    for (int i = 0; i < n; ++i) {
        const uint8_t nib = nibs[i];
        const int pcol = (nib >= 6u) ? 1 : 0;
        const int pt = (nib >= 6u) ? (static_cast<int>(nib) - 6) : static_cast<int>(nib);
        const int sq = sqs[i];

        const int rel_c_stm = (pcol != stm) ? 1 : 0;
        const int rel_sq_stm = ((stm == 0) ? sq : (sq ^ 56)) ^ mir_stm;
        out.stm_f[i] = static_cast<uint16_t>(base_stm + rel_c_stm * 384 + pt * 64 + rel_sq_stm);

        const int rel_c_opp = 1 - rel_c_stm;
        const int rel_sq_opp = ((stm == 0) ? (sq ^ 56) : sq) ^ mir_opp;
        out.opp_f[i] = static_cast<uint16_t>(base_opp + rel_c_opp * 384 + pt * 64 + rel_sq_opp);
    }

    out.n_pieces = n;
    out.out_b = output_bucket(n, luts.num_ob);

    const float s_white = static_cast<float>(rec.score_white);
    const float s_stm = (stm == 0) ? s_white : -s_white;
    out.score_stm = s_stm;

    const float score_wdl = fast_sigmoid(s_stm * inv_eval_scale);
    float target = score_wdl;

    if (wdl_lambda > 0.0f) {
        bool has_wdl = false;
        float wdl_white = 0.5f;
        if ((rec.flags & SAMPLE_FLAG_HAS_FRAC_WDL) != 0u) {
            has_wdl = true;
            wdl_white = std::clamp(static_cast<float>(rec.extra) * 1e-4f, 0.0f, 1.0f);
        } else if (rec.wdl <= 2u) {
            has_wdl = true;
            wdl_white = static_cast<float>(rec.wdl) * 0.5f;
        }
        if (has_wdl) {
            const float wdl_stm = (stm == 0) ? wdl_white : (1.0f - wdl_white);
            target = (1.0f - wdl_lambda) * score_wdl + wdl_lambda * wdl_stm;
        }
    }
    out.target_wdl = std::clamp(target, 1e-6f, 1.0f - 1e-6f);

    if (is_residual && ((rec.flags & SAMPLE_FLAG_HAS_CLASSICAL) != 0u)) {
        const float cl_white = static_cast<float>(rec.extra);
        const float cl_stm = (stm == 0) ? cl_white : -cl_white;
        out.classical_logit = cl_stm * inv_eval_scale;
    } else {
        out.classical_logit = 0.0f;
    }
}

// =========================================================================
// Fast C++ FEN + TSV / Pipe / Binary-Cache / .bin Ingestion
// =========================================================================
inline int piece_char_to_nibble(char ch) {
    switch (ch) {
        case 'P': return 0;
        case 'N': return 1;
        case 'B': return 2;
        case 'R': return 3;
        case 'Q': return 4;
        case 'K': return 5;
        case 'p': return 6;
        case 'n': return 7;
        case 'b': return 8;
        case 'r': return 9;
        case 'q': return 10;
        case 'k': return 11;
        default: return -1;
    }
}

#ifdef VIJO_TRAINER_LINK_ENGINE_EVAL
bool eval_fen_classical_white(
    const char* fen_start,
    size_t fen_len,
    vijo::Evaluator& evaluator,
    int& cl_stm_out,
    int& cl_white_out
) {
    while (fen_len > 0 && (fen_start[0] == ' ' || fen_start[0] == '\t')) {
        ++fen_start;
        --fen_len;
    }
    while (fen_len > 0 && (fen_start[fen_len - 1] == ' ' || fen_start[fen_len - 1] == '\t' ||
                           fen_start[fen_len - 1] == '\r' || fen_start[fen_len - 1] == '\n')) {
        --fen_len;
    }
    if (fen_len < 10) return false;

    std::string fen(fen_start, fen_len);
    int spaces = 0;
    for (size_t i = 0; i < fen.size(); ++i) {
        if (fen[i] == ' ' && (i == 0 || fen[i - 1] != ' ')) ++spaces;
    }
    if (spaces == 1) fen += " - -";
    else if (spaces == 2) fen += " -";

    vijo::Position pos;
    if (!pos.set_fen(fen)) {
        return false;
    }
    const int cl_stm = evaluator.evaluate(pos);
    cl_stm_out = cl_stm;
    cl_white_out = (pos.side_to_move() == vijo::WHITE) ? cl_stm : -cl_stm;
    return true;
}

bool eval_record_classical_white(
    const TrainRecord& rec,
    vijo::Evaluator& evaluator,
    int& cl_white_out
) {
    static constexpr char NIB_TO_CHAR[12] = {
        'P', 'N', 'B', 'R', 'Q', 'K',
        'p', 'n', 'b', 'r', 'q', 'k'
    };
    char board[64];
    std::memset(board, 0, sizeof(board));
    uint64_t bb = rec.occ;
    int n = 0;
    while (bb && n < 32) {
        int sq = __builtin_ctzll(bb);
        bb &= bb - 1ULL;
        uint8_t bv = rec.pieces[n >> 1];
        uint8_t nib = ((n & 1) == 0) ? (bv & 0x0Fu) : ((bv >> 4) & 0x0Fu);
        if (nib < 12u) board[sq] = NIB_TO_CHAR[nib];
        ++n;
    }

    std::string fen;
    fen.reserve(96);
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            char ch = board[r * 8 + f];
            if (ch == 0) {
                ++empty;
            } else {
                if (empty > 0) {
                    fen.push_back(static_cast<char>('0' + empty));
                    empty = 0;
                }
                fen.push_back(ch);
            }
        }
        if (empty > 0) fen.push_back(static_cast<char>('0' + empty));
        if (r > 0) fen.push_back('/');
    }
    fen += ((rec.stm & 1u) == 0u) ? " w - - 0 1" : " b - - 0 1";

    vijo::Position pos;
    if (!pos.set_fen(fen)) return false;
    const int cl_stm = evaluator.evaluate(pos);
    cl_white_out = (pos.side_to_move() == vijo::WHITE) ? cl_stm : -cl_stm;
    return true;
}
#endif

bool parse_tsv_line(
    const char* line,
    size_t len,
    bool pov_is_stm,
    int max_abs_cp,
    bool compute_classical,
    TrainRecord& out
#ifdef VIJO_TRAINER_LINK_ENGINE_EVAL
    , vijo::Evaluator* evaluator = nullptr
#endif
) {
    // Strip trailing \r / \n / spaces
    while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' || line[len - 1] == ' ' || line[len - 1] == '\t')) {
        --len;
    }
    if (len < 10) return false;

    // Detect delimiter: prefer '\t', fallback to '|'
    const char* d1 = static_cast<const char*>(std::memchr(line, '\t', len));
    char delim = '\t';
    if (!d1) {
        d1 = static_cast<const char*>(std::memchr(line, '|', len));
        delim = '|';
        if (!d1) return false;
    }

    const char* fen_start = line;
    const size_t fen_len = static_cast<size_t>(d1 - fen_start);
    if (fen_len < 10) return false;

    // Parse FEN board placement + side to move
    int8_t board[64];
    std::memset(board, -1, sizeof(board));
    int rank = 7;
    int file = 0;
    size_t pos = 0;
    int wk_cnt = 0;
    int bk_cnt = 0;
    int total_pieces = 0;

    while (pos < fen_len && fen_start[pos] != ' ') {
        char ch = fen_start[pos++];
        if (ch == '/') {
            if (file != 8 || rank == 0) return false;
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += (ch - '0');
            if (file > 8) return false;
        } else {
            int nib = piece_char_to_nibble(ch);
            if (nib < 0 || file >= 8) return false;
            board[rank * 8 + file] = static_cast<int8_t>(nib);
            if (nib == 5) ++wk_cnt;
            else if (nib == 11) ++bk_cnt;
            ++total_pieces;
            ++file;
        }
    }
    if (rank != 0 || file != 8 || wk_cnt != 1 || bk_cnt != 1 || total_pieces < 2 || total_pieces > 32) {
        return false;
    }

    while (pos < fen_len && fen_start[pos] == ' ') ++pos;
    if (pos >= fen_len) return false;
    uint8_t stm = 0;
    if (fen_start[pos] == 'w') stm = 0;
    else if (fen_start[pos] == 'b') stm = 1;
    else return false;

    // Parse cp column
    const char* col2 = d1 + 1;
    const char* end = line + len;
    if (col2 >= end) return false;
    const char* d2 = static_cast<const char*>(std::memchr(col2, delim, static_cast<size_t>(end - col2)));
    const char* col2_end = d2 ? d2 : end;

    while (col2 < col2_end && (*col2 == ' ' || *col2 == '\t')) ++col2;
    if (col2 >= col2_end) return false;

    // Fast strtod/strtol into local buffer
    char cp_buf[64];
    size_t cp_len = static_cast<size_t>(col2_end - col2);
    if (cp_len >= sizeof(cp_buf)) cp_len = sizeof(cp_buf) - 1;
    std::memcpy(cp_buf, col2, cp_len);
    cp_buf[cp_len] = '\0';
    char* cp_endptr = nullptr;
    double cp_val = std::strtod(cp_buf, &cp_endptr);
    if (cp_endptr == cp_buf || !std::isfinite(cp_val)) return false;

    if (max_abs_cp > 0 && std::abs(cp_val) > static_cast<double>(max_abs_cp)) {
        return false;
    }
    double cp_white_d = (pov_is_stm && stm == 1) ? -cp_val : cp_val;
    int cp_white = static_cast<int>(std::llround(std::clamp(cp_white_d, -30000.0, 30000.0)));

    // Parse optional WDL column
    uint8_t wdl_byte = WDL_EVAL_ONLY;
    uint8_t flags = 0u;
    int16_t extra = 0;

    if (d2 && d2 + 1 < end) {
        const char* col3 = d2 + 1;
        const char* d3 = static_cast<const char*>(std::memchr(col3, delim, static_cast<size_t>(end - col3)));
        const char* col3_end = d3 ? d3 : end;
        while (col3 < col3_end && (*col3 == ' ' || *col3 == '\t')) ++col3;
        while (col3_end > col3 && (col3_end[-1] == ' ' || col3_end[-1] == '\t')) --col3_end;
        const size_t wlen = static_cast<size_t>(col3_end - col3);
        if (wlen > 0) {
            std::string_view wsv(col3, wlen);
            bool parsed_wdl = false;
            double wdl_white = 0.5;
            if (wsv == "1-0") {
                wdl_white = 1.0;
                parsed_wdl = true;
            } else if (wsv == "0-1") {
                wdl_white = 0.0;
                parsed_wdl = true;
            } else if (wsv == "1/2-1/2") {
                wdl_white = 0.5;
                parsed_wdl = true;
            } else if (wsv != "-" && wsv != "none" && wsv != "None") {
                char wbuf[64];
                size_t cl = std::min(wlen, sizeof(wbuf) - 1);
                std::memcpy(wbuf, col3, cl);
                wbuf[cl] = '\0';
                char* wend = nullptr;
                double wv = std::strtod(wbuf, &wend);
                if (wend != wbuf && std::isfinite(wv) && wv >= 0.0 && wv <= 1.0) {
                    wdl_white = (pov_is_stm && stm == 1) ? (1.0 - wv) : wv;
                    parsed_wdl = true;
                }
            }
            if (parsed_wdl) {
                if (std::abs(wdl_white - 0.0) < 1e-5) {
                    wdl_byte = 0u;
                } else if (std::abs(wdl_white - 0.5) < 1e-5) {
                    wdl_byte = 1u;
                } else if (std::abs(wdl_white - 1.0) < 1e-5) {
                    wdl_byte = 2u;
                } else {
                    wdl_byte = WDL_EVAL_ONLY;
                    flags |= SAMPLE_FLAG_HAS_FRAC_WDL;
                    extra = static_cast<int16_t>(std::llround(std::clamp(wdl_white, 0.0, 1.0) * 10000.0));
                }
            }
        }
    }

    // Pack into exact 32-byte TrainRecord in LSB square order (a1=0..h8=63)
    std::memset(&out, 0, sizeof(out));
    uint64_t occ = 0ULL;
    int idx = 0;
    for (int sq = 0; sq < 64; ++sq) {
        if (board[sq] >= 0) {
            occ |= (1ULL << sq);
            uint8_t nib = static_cast<uint8_t>(board[sq]);
            if ((idx & 1) == 0) {
                out.pieces[idx >> 1] = nib;
            } else {
                out.pieces[idx >> 1] |= static_cast<uint8_t>(nib << 4);
            }
            ++idx;
        }
    }
    out.occ = occ;
    out.score_white = static_cast<int16_t>(cp_white);
    out.wdl = wdl_byte;
    out.stm = stm;
    out.ply = 0u;
    out.flags = flags;
    out.extra = extra;

    if (compute_classical) {
#ifdef VIJO_TRAINER_LINK_ENGINE_EVAL
        if (!evaluator) return false;
        int cl_stm = 0;
        int cl_white = 0;
        if (!eval_fen_classical_white(fen_start, fen_len, *evaluator, cl_stm, cl_white)) {
            return false;
        }
        out.flags = static_cast<uint8_t>((out.flags & static_cast<uint8_t>(~SAMPLE_FLAG_HAS_FRAC_WDL)) |
                                         SAMPLE_FLAG_HAS_CLASSICAL);
        out.extra = static_cast<int16_t>(std::clamp(cl_white, -30000, 30000));
#else
        return false;
#endif
    }
    return true;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t sl = std::strlen(suffix);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suffix) == 0;
}

bool load_binary_cache(const std::string& path, std::vector<TrainRecord>& dst, size_t max_positions) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8] = {};
    uint64_t count = 0;
    if (!in.read(magic, 8) || std::memcmp(magic, CACHE_MAGIC, 8) != 0) return false;
    if (!in.read(reinterpret_cast<char*>(&count), sizeof(count))) return false;
    size_t to_read = static_cast<size_t>(count);
    if (max_positions > 0 && dst.size() < max_positions) {
        to_read = std::min(to_read, max_positions - dst.size());
    } else if (max_positions > 0 && dst.size() >= max_positions) {
        return true;
    }
    const size_t old_sz = dst.size();
    dst.resize(old_sz + to_read);
    if (to_read > 0 && !in.read(reinterpret_cast<char*>(dst.data() + old_sz),
                                static_cast<std::streamsize>(to_read * sizeof(TrainRecord)))) {
        dst.resize(old_sz);
        return false;
    }
    return true;
}

bool save_binary_cache(const std::string& path, const std::vector<TrainRecord>& src) {
#ifndef _WIN32
    std::string tmp = path + "." + std::to_string(static_cast<long long>(::getpid())) + ".tmp";
#else
    std::string tmp = path + ".tmp";
#endif
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    const uint64_t count = static_cast<uint64_t>(src.size());
    out.write(CACHE_MAGIC, 8);
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    if (!src.empty()) {
        out.write(reinterpret_cast<const char*>(src.data()),
                  static_cast<std::streamsize>(src.size() * sizeof(TrainRecord)));
    }
    out.flush();
    if (!out) {
        std::remove(tmp.c_str());
        return false;
    }
    out.close();
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

bool load_raw_vbin(const std::string& path, std::vector<TrainRecord>& dst, size_t max_positions) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    std::streamsize sz = in.tellg();
    if (sz < 0 || (static_cast<size_t>(sz) % sizeof(TrainRecord)) != 0) return false;
    size_t count = static_cast<size_t>(sz) / sizeof(TrainRecord);
    if (max_positions > 0) {
        if (dst.size() >= max_positions) return true;
        count = std::min(count, max_positions - dst.size());
    }
    in.seekg(0, std::ios::beg);
    const size_t old_sz = dst.size();
    dst.resize(old_sz + count);
    if (count > 0 && !in.read(reinterpret_cast<char*>(dst.data() + old_sz),
                              static_cast<std::streamsize>(count * sizeof(TrainRecord)))) {
        dst.resize(old_sz);
        return false;
    }
    return true;
}

bool load_tsv_stream(
    FILE* fp,
    bool pov_is_stm,
    int max_abs_cp,
    bool compute_classical,
    int threads,
    size_t max_positions,
    std::vector<TrainRecord>& dst,
    size_t& skipped_out
) {
    static constexpr size_t BUF_SZ = 1 << 20; // 1 MB read buffer
    std::vector<char> io_buf(BUF_SZ);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

#ifdef VIJO_TRAINER_LINK_ENGINE_EVAL
    if (compute_classical) {
        static constexpr size_t CHUNK_LINES = 16384;
        std::vector<std::string> chunk;
        chunk.reserve(CHUNK_LINES);
        std::vector<TrainRecord> chunk_recs;
        std::vector<uint8_t> chunk_ok;
        char line_buf[4096];

        auto flush_chunk = [&]() {
            const size_t m = chunk.size();
            if (m == 0) return;
            chunk_recs.resize(m);
            chunk_ok.assign(m, 0u);
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, threads))
#endif
            {
                vijo::Evaluator ev;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (size_t i = 0; i < m; ++i) {
                    if (parse_tsv_line(chunk[i].c_str(), chunk[i].size(), pov_is_stm, max_abs_cp,
                                       true, chunk_recs[i], &ev)) {
                        chunk_ok[i] = 1u;
                    }
                }
            }
            for (size_t i = 0; i < m; ++i) {
                if (max_positions > 0 && dst.size() >= max_positions) break;
                if (chunk_ok[i]) {
                    dst.push_back(chunk_recs[i]);
                } else {
                    ++skipped_out;
                }
            }
            chunk.clear();
        };

        while (std::fgets(line_buf, sizeof(line_buf), fp) != nullptr) {
            if (max_positions > 0 && dst.size() >= max_positions) break;
            chunk.emplace_back(line_buf);
            const size_t cap = (max_positions > 0)
                ? std::min(CHUNK_LINES, max_positions - dst.size() + 64)
                : CHUNK_LINES;
            if (chunk.size() >= cap) {
                flush_chunk();
                if (max_positions > 0 && dst.size() >= max_positions) break;
            }
        }
        flush_chunk();
        return !std::ferror(fp);
    }
#else
    (void)threads;
    if (compute_classical) {
        std::cerr << "[vijo-nnue-cpp] Error: --mode residual on TSV requires engine classical eval linkage "
                  << "(-DVIJO_TRAINER_LINK_ENGINE_EVAL)\n";
        return false;
    }
#endif

    char line_buf[4096];
    TrainRecord rec{};
    while (std::fgets(line_buf, sizeof(line_buf), fp) != nullptr) {
        if (max_positions > 0 && dst.size() >= max_positions) break;
        size_t len = std::strlen(line_buf);
        if (parse_tsv_line(line_buf, len, pov_is_stm, max_abs_cp, false, rec)) {
            dst.push_back(rec);
        } else {
            ++skipped_out;
        }
    }
    return !std::ferror(fp);
}

bool load_input_auto(
    const std::string& path,
    bool pov_is_stm,
    int max_abs_cp,
    bool compute_classical,
    int threads,
    size_t max_positions,
    std::vector<TrainRecord>& dst,
    size_t& skipped_out
) {
    if (path == "-") {
        return load_tsv_stream(stdin, pov_is_stm, max_abs_cp, compute_classical, threads, max_positions, dst, skipped_out);
    }

    // Check magic for VIJOCAC1 binary cache first
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) return false;
        char magic[8] = {};
        if (probe.read(magic, 8) && std::memcmp(magic, CACHE_MAGIC, 8) == 0) {
            return load_binary_cache(path, dst, max_positions);
        }
    }

    // Raw 32-byte VijoTrainSample shard
    if (ends_with(path, ".bin") || ends_with(path, ".vbin")) {
        return load_raw_vbin(path, dst, max_positions);
    }

    // Plain TSV / EPD file
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    bool ok = load_tsv_stream(fp, pov_is_stm, max_abs_cp, compute_classical, threads, max_positions, dst, skipped_out);
    std::fclose(fp);
    return ok;
}

bool ensure_classical_scores(std::vector<TrainRecord>& recs, int threads, size_t& already_present, size_t& reconstructed) {
    already_present = 0;
    reconstructed = 0;
    std::vector<size_t> missing_idx;
    for (size_t i = 0; i < recs.size(); ++i) {
        if ((recs[i].flags & SAMPLE_FLAG_HAS_CLASSICAL) != 0u) {
            ++already_present;
        } else {
            missing_idx.push_back(i);
        }
    }
    if (missing_idx.empty()) return true;

#ifdef VIJO_TRAINER_LINK_ENGINE_EVAL
    size_t ok_cnt = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, threads)) reduction(+ : ok_cnt)
#endif
    {
        vijo::Evaluator ev;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (size_t k = 0; k < missing_idx.size(); ++k) {
            TrainRecord& r = recs[missing_idx[k]];
            int cl_white = 0;
            if (eval_record_classical_white(r, ev, cl_white)) {
                r.flags = static_cast<uint8_t>((r.flags & static_cast<uint8_t>(~SAMPLE_FLAG_HAS_FRAC_WDL)) |
                                               SAMPLE_FLAG_HAS_CLASSICAL);
                r.extra = static_cast<int16_t>(std::clamp(cl_white, -30000, 30000));
                ++ok_cnt;
            }
        }
    }
    reconstructed = ok_cnt;
    return ok_cnt == missing_idx.size();
#else
    (void)threads;
    std::cerr << "[vijo-nnue-cpp] Error: " << missing_idx.size()
              << " records lack SAMPLE_FLAG_HAS_CLASSICAL; compile with -DVIJO_TRAINER_LINK_ENGINE_EVAL\n";
    return false;
#endif
}

// =========================================================================
// AVX2 / Portable Scalar Kernels
// =========================================================================
const char* simd_backend_name() {
#ifdef __AVX2__
    return "AVX2";
#else
    return "SCALAR";
#endif
}

inline void vec_add_inplace(float* __restrict dst, const float* __restrict src, int H) {
#ifdef __AVX2__
    for (int i = 0; i < H; i += 32) {
        __m256 d0 = _mm256_load_ps(dst + i + 0);
        __m256 d1 = _mm256_load_ps(dst + i + 8);
        __m256 d2 = _mm256_load_ps(dst + i + 16);
        __m256 d3 = _mm256_load_ps(dst + i + 24);
        d0 = _mm256_add_ps(d0, _mm256_load_ps(src + i + 0));
        d1 = _mm256_add_ps(d1, _mm256_load_ps(src + i + 8));
        d2 = _mm256_add_ps(d2, _mm256_load_ps(src + i + 16));
        d3 = _mm256_add_ps(d3, _mm256_load_ps(src + i + 24));
        _mm256_store_ps(dst + i + 0, d0);
        _mm256_store_ps(dst + i + 8, d1);
        _mm256_store_ps(dst + i + 16, d2);
        _mm256_store_ps(dst + i + 24, d3);
    }
#else
    for (int i = 0; i < H; ++i) {
        dst[i] += src[i];
    }
#endif
}

inline float screlu_forward_dot(
    const float* __restrict acc_us,
    const float* __restrict acc_them,
    const float* __restrict ow_us,
    const float* __restrict ow_them,
    int H
) {
#ifdef __AVX2__
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    for (int i = 0; i < H; i += 16) {
        __m256 cu0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i), v_zero), v_one);
        __m256 ct0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i), v_zero), v_one);
        __m256 cu1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i + 8), v_zero), v_one);
        __m256 ct1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i + 8), v_zero), v_one);

        __m256 hu0 = _mm256_mul_ps(cu0, cu0);
        __m256 ht0 = _mm256_mul_ps(ct0, ct0);
        __m256 hu1 = _mm256_mul_ps(cu1, cu1);
        __m256 ht1 = _mm256_mul_ps(ct1, ct1);

        sum0 = _mm256_fmadd_ps(hu0, _mm256_load_ps(ow_us + i), sum0);
        sum1 = _mm256_fmadd_ps(ht0, _mm256_load_ps(ow_them + i), sum1);
        sum0 = _mm256_fmadd_ps(hu1, _mm256_load_ps(ow_us + i + 8), sum0);
        sum1 = _mm256_fmadd_ps(ht1, _mm256_load_ps(ow_them + i + 8), sum1);
    }

    __m256 s = _mm256_add_ps(sum0, sum1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 v4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(v4);
    __m128 v2 = _mm_add_ps(v4, shuf);
    shuf = _mm_movehl_ps(shuf, v2);
    return _mm_cvtss_f32(_mm_add_ss(v2, shuf));
#else
    float sum = 0.0f;
    for (int i = 0; i < H; ++i) {
        float cu = std::clamp(acc_us[i], 0.0f, 1.0f);
        float ct = std::clamp(acc_them[i], 0.0f, 1.0f);
        sum += (cu * cu) * ow_us[i] + (ct * ct) * ow_them[i];
    }
    return sum;
#endif
}

inline void screlu_backward_fused(
    const float* __restrict acc_us,
    const float* __restrict acc_them,
    const float* __restrict ow_us,
    const float* __restrict ow_them,
    float d_raw,
    float* __restrict grad_ow_us,
    float* __restrict grad_ow_them,
    float* __restrict grad_fb,
    float* __restrict d_acc_us,
    float* __restrict d_acc_them,
    int H
) {
#ifdef __AVX2__
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_dr = _mm256_set1_ps(d_raw);
    const __m256 v_2dr = _mm256_set1_ps(2.0f * d_raw);

    for (int i = 0; i < H; i += 8) {
        __m256 au = _mm256_load_ps(acc_us + i);
        __m256 at = _mm256_load_ps(acc_them + i);
        __m256 wu = _mm256_load_ps(ow_us + i);
        __m256 wt = _mm256_load_ps(ow_them + i);

        __m256 cu = _mm256_min_ps(_mm256_max_ps(au, v_zero), v_one);
        __m256 ct = _mm256_min_ps(_mm256_max_ps(at, v_zero), v_one);
        __m256 hu = _mm256_mul_ps(cu, cu);
        __m256 ht = _mm256_mul_ps(ct, ct);

        __m256 gwu = _mm256_fmadd_ps(v_dr, hu, _mm256_load_ps(grad_ow_us + i));
        __m256 gwt = _mm256_fmadd_ps(v_dr, ht, _mm256_load_ps(grad_ow_them + i));
        _mm256_store_ps(grad_ow_us + i, gwu);
        _mm256_store_ps(grad_ow_them + i, gwt);

        // Derivative of clamp(x, 0, 1)^2 is 2*x for 0 < x < 1, else 0
        __m256 mu = _mm256_and_ps(_mm256_cmp_ps(au, v_zero, _CMP_GT_OQ),
                                  _mm256_cmp_ps(au, v_one, _CMP_LT_OQ));
        __m256 mt = _mm256_and_ps(_mm256_cmp_ps(at, v_zero, _CMP_GT_OQ),
                                  _mm256_cmp_ps(at, v_one, _CMP_LT_OQ));

        __m256 dau = _mm256_and_ps(mu, _mm256_mul_ps(_mm256_mul_ps(v_2dr, cu), wu));
        __m256 dat = _mm256_and_ps(mt, _mm256_mul_ps(_mm256_mul_ps(v_2dr, ct), wt));
        _mm256_store_ps(d_acc_us + i, dau);
        _mm256_store_ps(d_acc_them + i, dat);

        __m256 gfb = _mm256_add_ps(_mm256_load_ps(grad_fb + i), _mm256_add_ps(dau, dat));
        _mm256_store_ps(grad_fb + i, gfb);
    }
#else
    const float two_dr = 2.0f * d_raw;
    for (int i = 0; i < H; ++i) {
        float au = acc_us[i];
        float at = acc_them[i];
        float cu = std::clamp(au, 0.0f, 1.0f);
        float ct = std::clamp(at, 0.0f, 1.0f);
        grad_ow_us[i] += d_raw * (cu * cu);
        grad_ow_them[i] += d_raw * (ct * ct);
        float dau = (au > 0.0f && au < 1.0f) ? (two_dr * cu * ow_us[i]) : 0.0f;
        float dat = (at > 0.0f && at < 1.0f) ? (two_dr * ct * ow_them[i]) : 0.0f;
        d_acc_us[i] = dau;
        d_acc_them[i] = dat;
        grad_fb[i] += dau + dat;
    }
#endif
}

// Vectorized AdamW step + clamp on a contiguous aligned slice of length N (multiple of 8 for AVX2)
inline void adamw_step_clamp(
    float* __restrict param,
    const float* __restrict grad,
    float* __restrict m,
    float* __restrict v,
    int N,
    float lr,
    float wd,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_bc2,
    float eps,
    float clamp_abs
) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float decay = 1.0f - lr * wd;

#ifdef __AVX2__
    const __m256 vb1 = _mm256_set1_ps(beta1);
    const __m256 v1mb1 = _mm256_set1_ps(one_m_b1);
    const __m256 vb2 = _mm256_set1_ps(beta2);
    const __m256 v1mb2 = _mm256_set1_ps(one_m_b2);
    const __m256 vib1 = _mm256_set1_ps(inv_bc1);
    const __m256 vib2 = _mm256_set1_ps(inv_bc2);
    const __m256 veps = _mm256_set1_ps(eps);
    const __m256 vlr = _mm256_set1_ps(lr);
    const __m256 vdec = _mm256_set1_ps(decay);
    const __m256 vhi = _mm256_set1_ps(clamp_abs);
    const __m256 vlo = _mm256_set1_ps(-clamp_abs);

    int i = 0;
    for (; i + 8 <= N; i += 8) {
        __m256 g = _mm256_load_ps(grad + i);
        __m256 mi = _mm256_fmadd_ps(v1mb1, g, _mm256_mul_ps(vb1, _mm256_load_ps(m + i)));
        __m256 vi = _mm256_fmadd_ps(v1mb2, _mm256_mul_ps(g, g), _mm256_mul_ps(vb2, _mm256_load_ps(v + i)));
        _mm256_store_ps(m + i, mi);
        _mm256_store_ps(v + i, vi);

        __m256 mhat = _mm256_mul_ps(mi, vib1);
        __m256 vhat = _mm256_mul_ps(vi, vib2);
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(vhat), veps);
        __m256 step_v = _mm256_mul_ps(vlr, _mm256_div_ps(mhat, denom));
        __m256 p = _mm256_fnmadd_ps(step_v, _mm256_set1_ps(1.0f), _mm256_mul_ps(_mm256_load_ps(param + i), vdec));
        p = _mm256_min_ps(_mm256_max_ps(p, vlo), vhi);
        _mm256_store_ps(param + i, p);
    }
    for (; i < N; ++i) {
        float g = grad[i];
        float mi = beta1 * m[i] + one_m_b1 * g;
        float vi = beta2 * v[i] + one_m_b2 * g * g;
        m[i] = mi;
        v[i] = vi;
        float p = param[i] * decay - lr * (mi * inv_bc1) / (std::sqrt(vi * inv_bc2) + eps);
        param[i] = std::clamp(p, -clamp_abs, clamp_abs);
    }
#else
    for (int i = 0; i < N; ++i) {
        float g = grad[i];
        float mi = beta1 * m[i] + one_m_b1 * g;
        float vi = beta2 * v[i] + one_m_b2 * g * g;
        m[i] = mi;
        v[i] = vi;
        float p = param[i] * decay - lr * (mi * inv_bc1) / (std::sqrt(vi * inv_bc2) + eps);
        param[i] = std::clamp(p, -clamp_abs, clamp_abs);
    }
#endif
}

// =========================================================================
// Model State + Quantized Export + Verification
// =========================================================================
struct ModelWeights {
    int K = 8;
    int H = 512;
    int B = 8;
    bool factorized = true;

    AlignedVec<float> ft_shared;  // [768 * H] when factorized
    AlignedVec<float> ft_bucket;  // [K * 768 * H] when factorized
    AlignedVec<float> ft_eff;     // [K * 768 * H] (folded W_shared + W_bucket, or direct FT weights)
    AlignedVec<float> ft_bias;    // [H]
    AlignedVec<float> out_w;      // [B * 2 * H]
    AlignedVec<float> out_b;      // [B]

    void init(int king_buckets, int hidden, int out_buckets, bool use_factorized, bool is_residual, uint64_t seed) {
        K = king_buckets;
        H = hidden;
        B = out_buckets;
        factorized = use_factorized && (K > 1);

        const size_t total_ft = static_cast<size_t>(K) * INPUT_SIZE * static_cast<size_t>(H);
        const size_t shared_ft = static_cast<size_t>(INPUT_SIZE) * static_cast<size_t>(H);
        const size_t out_w_cnt = static_cast<size_t>(B) * 2ULL * static_cast<size_t>(H);

        ft_eff.resize(total_ft, 0.0f);
        ft_bias.resize(static_cast<size_t>(H), 0.05f);
        out_w.resize(out_w_cnt, 0.0f);
        out_b.resize(static_cast<size_t>(B), 0.0f);

        SplitMix64 rng(seed);
        const float ft_std = 1.0f / std::sqrt(32.0f);
        const float out_std = is_residual
            ? (0.10f / std::sqrt(static_cast<float>(H)))
            : (1.0f / std::sqrt(static_cast<float>(H)));

        if (factorized) {
            ft_shared.resize(shared_ft, 0.0f);
            ft_bucket.resize(total_ft, 0.0f);
            for (size_t i = 0; i < shared_ft; ++i) {
                ft_shared[i] = std::clamp(rng.next_normal(ft_std), -FT_PART_CLAMP, FT_PART_CLAMP);
            }
            refold();
        } else {
            ft_shared.reset();
            ft_bucket.reset();
            for (size_t i = 0; i < total_ft; ++i) {
                ft_eff[i] = std::clamp(rng.next_normal(ft_std), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
            }
        }

        for (size_t i = 0; i < out_w_cnt; ++i) {
            out_w[i] = std::clamp(rng.next_normal(out_std), -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
        }
    }

    void refold() {
        if (!factorized) return;
        const size_t plane = static_cast<size_t>(INPUT_SIZE) * static_cast<size_t>(H);
        for (int kb = 0; kb < K; ++kb) {
            const size_t off = static_cast<size_t>(kb) * plane;
            for (size_t i = 0; i < plane; ++i) {
                ft_eff[off + i] = ft_shared[i] + ft_bucket[off + i];
            }
        }
    }
};

struct Snapshot {
    AlignedVec<float> ft_eff;
    AlignedVec<float> ft_bias;
    AlignedVec<float> out_w;
    AlignedVec<float> out_b;

    void capture(const ModelWeights& m) {
        ft_eff.copy_from(m.ft_eff);
        ft_bias.copy_from(m.ft_bias);
        out_w.copy_from(m.out_w);
        out_b.copy_from(m.out_b);
    }
};

struct SwaAccum {
    std::vector<double> ft_eff;
    std::vector<double> ft_bias;
    std::vector<double> out_w;
    std::vector<double> out_b;
    int count = 0;

    void add(const ModelWeights& m) {
        if (count == 0) {
            ft_eff.assign(m.ft_eff.size(), 0.0);
            ft_bias.assign(m.ft_bias.size(), 0.0);
            out_w.assign(m.out_w.size(), 0.0);
            out_b.assign(m.out_b.size(), 0.0);
        }
        for (size_t i = 0; i < ft_eff.size(); ++i) ft_eff[i] += static_cast<double>(m.ft_eff[i]);
        for (size_t i = 0; i < ft_bias.size(); ++i) ft_bias[i] += static_cast<double>(m.ft_bias[i]);
        for (size_t i = 0; i < out_w.size(); ++i) out_w[i] += static_cast<double>(m.out_w[i]);
        for (size_t i = 0; i < out_b.size(); ++i) out_b[i] += static_cast<double>(m.out_b[i]);
        ++count;
    }

    void to_snapshot(Snapshot& dst) const {
        const double inv = 1.0 / static_cast<double>(std::max(1, count));
        dst.ft_eff.resize(ft_eff.size());
        dst.ft_bias.resize(ft_bias.size());
        dst.out_w.resize(out_w.size());
        dst.out_b.resize(out_b.size());
        for (size_t i = 0; i < ft_eff.size(); ++i) {
            dst.ft_eff[i] = std::clamp(static_cast<float>(ft_eff[i] * inv), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (size_t i = 0; i < ft_bias.size(); ++i) {
            dst.ft_bias[i] = std::clamp(static_cast<float>(ft_bias[i] * inv), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (size_t i = 0; i < out_w.size(); ++i) {
            dst.out_w[i] = std::clamp(static_cast<float>(out_w[i] * inv), -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
        }
        for (size_t i = 0; i < out_b.size(); ++i) {
            dst.out_b[i] = std::clamp(static_cast<float>(out_b[i] * inv), -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
        }
    }
};

struct QuantizedV3 {
    int K = 8;
    bool mirrored = true;
    int H = 512;
    int B = 8;
    int eval_scale = DEFAULT_EVAL_SCALE;
    uint32_t flags = 0u;
    std::vector<int16_t> ft_w;
    std::vector<int16_t> ft_b;
    std::vector<int16_t> out_w;
    std::vector<int16_t> out_b;
};

QuantizedV3 quantize_snapshot(
    const Snapshot& snap,
    int K,
    bool mirrored,
    int H,
    int B,
    int eval_scale,
    uint32_t flags
) {
    QuantizedV3 q;
    q.K = K;
    q.mirrored = mirrored;
    q.H = H;
    q.B = B;
    q.eval_scale = eval_scale;
    q.flags = flags;

    q.ft_w.resize(snap.ft_eff.size());
    for (size_t i = 0; i < snap.ft_eff.size(); ++i) {
        double v = std::clamp(static_cast<double>(snap.ft_eff[i]), -static_cast<double>(FT_FLOAT_CLAMP), static_cast<double>(FT_FLOAT_CLAMP));
        long long iv = std::llround(v * static_cast<double>(QA));
        q.ft_w[i] = static_cast<int16_t>(std::clamp(iv, -32767LL, 32767LL));
    }

    q.ft_b.resize(snap.ft_bias.size());
    for (size_t i = 0; i < snap.ft_bias.size(); ++i) {
        double v = std::clamp(static_cast<double>(snap.ft_bias[i]), -static_cast<double>(FT_FLOAT_CLAMP), static_cast<double>(FT_FLOAT_CLAMP));
        long long iv = std::llround(v * static_cast<double>(QA));
        q.ft_b[i] = static_cast<int16_t>(std::clamp(iv, -32767LL, 32767LL));
    }

    q.out_w.resize(snap.out_w.size());
    for (size_t i = 0; i < snap.out_w.size(); ++i) {
        double v = std::clamp(static_cast<double>(snap.out_w[i]), -static_cast<double>(OUT_W_FLOAT_CLAMP), static_cast<double>(OUT_W_FLOAT_CLAMP));
        long long iv = std::llround(v * static_cast<double>(QB));
        q.out_w[i] = static_cast<int16_t>(std::clamp(iv, static_cast<long long>(-OUT_W_INT_MAX), static_cast<long long>(OUT_W_INT_MAX)));
    }

    q.out_b.resize(snap.out_b.size());
    for (size_t i = 0; i < snap.out_b.size(); ++i) {
        double v = static_cast<double>(snap.out_b[i]);
        long long iv = std::llround(v * static_cast<double>(QA * QB));
        q.out_b[i] = static_cast<int16_t>(std::clamp(iv, static_cast<long long>(-OUT_B_INT_MAX), static_cast<long long>(OUT_B_INT_MAX)));
    }
    return q;
}

inline void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_i16_le(uint8_t* p, int16_t v) {
    uint16_t u = static_cast<uint16_t>(v);
    p[0] = static_cast<uint8_t>(u & 0xFFu);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
}

bool write_vnnue_v3(const std::string& path, const QuantizedV3& q, size_t& bytes_out, std::string& sha256_out) {
    const size_t payload_i16 = q.ft_w.size() + q.ft_b.size() + q.out_w.size() + q.out_b.size();
    const size_t total_bytes = HEADER_V3_BYTES + payload_i16 * 2ULL;

    std::vector<uint8_t> buf(total_bytes, 0u);
    std::memcpy(buf.data(), MAGIC_V3, 8);
    write_u32_le(buf.data() + 8, VERSION_V3);
    write_u32_le(buf.data() + 12, static_cast<uint32_t>(INPUT_SIZE));
    write_u32_le(buf.data() + 16, static_cast<uint32_t>(q.K));
    write_u32_le(buf.data() + 20, q.mirrored ? 1u : 0u);
    write_u32_le(buf.data() + 24, static_cast<uint32_t>(q.H));
    write_u32_le(buf.data() + 28, static_cast<uint32_t>(q.B));
    write_u32_le(buf.data() + 32, static_cast<uint32_t>(QA));
    write_u32_le(buf.data() + 36, static_cast<uint32_t>(QB));
    write_u32_le(buf.data() + 40, static_cast<uint32_t>(q.eval_scale));
    write_u32_le(buf.data() + 44, q.flags);

    uint8_t* ptr = buf.data() + HEADER_V3_BYTES;
    for (int16_t v : q.ft_w) {
        write_i16_le(ptr, v);
        ptr += 2;
    }
    for (int16_t v : q.ft_b) {
        write_i16_le(ptr, v);
        ptr += 2;
    }
    for (int16_t v : q.out_w) {
        write_i16_le(ptr, v);
        ptr += 2;
    }
    for (int16_t v : q.out_b) {
        write_i16_le(ptr, v);
        ptr += 2;
    }

    Sha256 sha;
    sha.update(buf.data(), buf.size());
    sha256_out = sha.final_hex();
    bytes_out = buf.size();

#ifndef _WIN32
    std::string tmp = path + "." + std::to_string(static_cast<long long>(::getpid())) + ".tmp";
#else
    std::string tmp = path + ".tmp";
#endif
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.flush();
    if (!out) {
        std::remove(tmp.c_str());
        return false;
    }
    out.close();
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

// Exact integer forward pass matching engines/uci-vijo-neo/src/nnue.cpp::evaluate_scalar
int eval_quantized_int(const QuantizedV3& q, const DecodedPos& pos) {
    const int H = q.H;
    int16_t acc_us[MAX_HIDDEN_SIZE];
    int16_t acc_them[MAX_HIDDEN_SIZE];
    std::memcpy(acc_us, q.ft_b.data(), static_cast<size_t>(H) * sizeof(int16_t));
    std::memcpy(acc_them, q.ft_b.data(), static_cast<size_t>(H) * sizeof(int16_t));

    for (int p = 0; p < pos.n_pieces; ++p) {
        const int16_t* ru = q.ft_w.data() + static_cast<size_t>(pos.stm_f[p]) * static_cast<size_t>(H);
        const int16_t* rt = q.ft_w.data() + static_cast<size_t>(pos.opp_f[p]) * static_cast<size_t>(H);
        for (int i = 0; i < H; ++i) {
            acc_us[i] = static_cast<int16_t>(static_cast<uint16_t>(acc_us[i]) + static_cast<uint16_t>(ru[i]));
            acc_them[i] = static_cast<int16_t>(static_cast<uint16_t>(acc_them[i]) + static_cast<uint16_t>(rt[i]));
        }
    }

    const int16_t* wu = q.out_w.data() + static_cast<size_t>(pos.out_b) * 2ULL * static_cast<size_t>(H);
    const int16_t* wt = wu + H;
    int64_t sum_us = 0;
    int64_t sum_them = 0;
    for (int i = 0; i < H; ++i) {
        int32_t vu = std::clamp<int32_t>(acc_us[i], 0, QA);
        int32_t vt = std::clamp<int32_t>(acc_them[i], 0, QA);
        sum_us += static_cast<int64_t>(vu * vu) * static_cast<int64_t>(wu[i]);
        sum_them += static_cast<int64_t>(vt * vt) * static_cast<int64_t>(wt[i]);
    }
    const int64_t total = sum_us + sum_them + static_cast<int64_t>(q.out_b[pos.out_b]) * QA;
    return static_cast<int>((total * q.eval_scale) / (static_cast<int64_t>(QA) * QA * QB));
}

// =========================================================================
// Validation Pass (Float and Quantized)
// =========================================================================
struct ValMetrics {
    double wdl_mse = 0.0;
    double rmse_cp = 0.0;
};

ValMetrics evaluate_val_float(
    const float* ft_eff,
    const float* ft_bias,
    const float* out_w,
    const float* out_b,
    int H,
    const std::vector<TrainRecord>& records,
    const std::vector<uint32_t>& indices,
    const KingLuts& luts,
    float eval_scale,
    float wdl_lambda,
    bool is_residual,
    float res_scale,
    float clamp_logit,
    int threads
) {
    const float inv_scale = 1.0f / eval_scale;
    const size_t n = indices.size();
    double mse_sum = 0.0;
    double sq_cp_sum = 0.0;

#ifdef _OPENMP
#pragma omp parallel num_threads(threads) reduction(+ : mse_sum, sq_cp_sum)
#endif
    {
        alignas(32) float acc_us[MAX_HIDDEN_SIZE];
        alignas(32) float acc_them[MAX_HIDDEN_SIZE];
        DecodedPos pos;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (size_t idx_i = 0; idx_i < n; ++idx_i) {
            const TrainRecord& rec = records[indices[idx_i]];
            decode_record(rec, luts, inv_scale, wdl_lambda, is_residual, pos);

            std::memcpy(acc_us, ft_bias, static_cast<size_t>(H) * sizeof(float));
            std::memcpy(acc_them, ft_bias, static_cast<size_t>(H) * sizeof(float));
            for (int p = 0; p < pos.n_pieces; ++p) {
                vec_add_inplace(acc_us, ft_eff + static_cast<size_t>(pos.stm_f[p]) * static_cast<size_t>(H), H);
                vec_add_inplace(acc_them, ft_eff + static_cast<size_t>(pos.opp_f[p]) * static_cast<size_t>(H), H);
            }

            const float* wu = out_w + static_cast<size_t>(pos.out_b) * 2ULL * static_cast<size_t>(H);
            const float* wt = wu + H;
            const float raw = screlu_forward_dot(acc_us, acc_them, wu, wt, H) + out_b[pos.out_b];
            float eff_raw = raw * res_scale;
            if (is_residual && clamp_logit > 0.0f) {
                eff_raw = std::clamp(eff_raw, -clamp_logit, clamp_logit);
            }
            const float logit = is_residual ? (pos.classical_logit + eff_raw) : raw;
            const float pred = fast_sigmoid(logit);
            const double diff = static_cast<double>(pred - pos.target_wdl);
            mse_sum += diff * diff;

            const double pred_cp = static_cast<double>(logit * eval_scale);
            const double cp_diff = pred_cp - static_cast<double>(pos.score_stm);
            sq_cp_sum += cp_diff * cp_diff;
        }
    }

    const double denom = static_cast<double>(std::max<size_t>(1, n));
    return {mse_sum / denom, std::sqrt(sq_cp_sum / denom)};
}

ValMetrics evaluate_val_quantized(
    const QuantizedV3& q,
    const std::vector<TrainRecord>& records,
    const std::vector<uint32_t>& indices,
    const KingLuts& luts,
    float wdl_lambda,
    bool is_residual,
    bool is_wide_residual,
    int residual_clamp,
    size_t max_check = 4096
) {
    const size_t n = std::min(indices.size(), max_check);
    const float eval_scale = static_cast<float>(q.eval_scale);
    const float inv_scale = 1.0f / eval_scale;
    const float lazy_skip = is_wide_residual ? 1200.0f : 500.0f;
    double mse_sum = 0.0;
    double sq_cp_sum = 0.0;
    DecodedPos pos;

    for (size_t i = 0; i < n; ++i) {
        decode_record(records[indices[i]], luts, inv_scale, wdl_lambda, is_residual, pos);
        const int nn_cp = eval_quantized_int(q, pos);
        float total_cp = static_cast<float>(nn_cp);
        if (is_residual) {
            const float cl_cp = pos.classical_logit * eval_scale;
            if (std::abs(cl_cp) >= lazy_skip) {
                total_cp = cl_cp;
            } else {
                int res_cp = is_wide_residual ? nn_cp : ((nn_cp * 5) / 8);
                if (residual_clamp > 0) {
                    res_cp = std::clamp(res_cp, -residual_clamp, residual_clamp);
                }
                total_cp = cl_cp + static_cast<float>(res_cp);
            }
        }
        const float pred = fast_sigmoid(total_cp * inv_scale);
        const double diff = static_cast<double>(pred - pos.target_wdl);
        mse_sum += diff * diff;
        const double cp_diff = static_cast<double>(total_cp) - static_cast<double>(pos.score_stm);
        sq_cp_sum += cp_diff * cp_diff;
    }

    const double denom = static_cast<double>(std::max<size_t>(1, n));
    return {mse_sum / denom, std::sqrt(sq_cp_sum / denom)};
}

// =========================================================================
// CLI Configuration + JSON Escape
// =========================================================================
struct Config {
    std::vector<std::string> inputs;
    std::vector<std::string> val_inputs;
    std::string out_path = "vijo-neo-v6-cpu.vnnue";
    std::string save_cache;
    std::string load_cache;
    std::string mode = "pure";
    std::string pov = "white";
    std::string eval_fens;

    int king_buckets = 8;
    int hidden = 512;
    int out_buckets = 8;
    int residual_clamp = -1; // -1 = auto (500 for H>=512 residual, 140 for H<=256 residual, 0 for pure)
    bool mirrored = true;
    bool factorized = true;

    int epochs = 25;
    int swa_epochs = 5;
    int batch_size = 16384;
    int threads = 3;
    float lr = 1e-3f;
    float lr_min = 1e-5f;
    float weight_decay = 1e-4f;
    float wd_bucket = 1e-3f;
    bool wd_bucket_explicit = false;
    float eval_scale = 400.0f;
    float wdl_lambda = 0.0f;
    float val_split = 0.05f;
    int max_abs_cp = 0;
    size_t max_positions = 0;
    uint64_t seed = 42ULL;
    bool quiet = false;
};

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n"
        << "  --input <path|->         TSV (FEN\\tcp[\\twdl]), .bin shard, or .vcache (repeatable)\n"
        << "  --val-input <path>       Optional explicit held-out validation file (repeatable)\n"
        << "  --load-cache <path>      Load pre-parsed VIJOCAC1 binary cache\n"
        << "  --save-cache <path>      Save parsed records to VIJOCAC1 binary cache\n"
        << "  --out <path.vnnue>       Output .vnnue v3 binary path (default: vijo-neo-v6-cpu.vnnue)\n"
        << "  --king-buckets <1|4|8>   King buckets (default: 8)\n"
        << "  --hidden <128|256|512>   Hidden layer size per perspective (default: 512)\n"
        << "  --out-buckets <1..8>     Piece-count output buckets (default: 8)\n"
        << "  --mode <pure|residual>   Export flags mode (default: pure -> flags=0)\n"
        << "  --residual-clamp <N>     Residual clamp cp (default: auto 500 for H>=512, 140 for H<=256)\n"
        << "  --eval-fens <path|->     Diagnostic: print exact engine classical evals for FEN lines and exit\n"
        << "  --mirrored / --no-mirrored Horizontal king mirroring (default: mirrored)\n"
        << "  --factorized / --no-factorized Shared+bucket factorized FT (default: factorized)\n"
        << "  --pov <white|stm>        TSV eval/WDL POV (default: white)\n"
        << "  --epochs <N>             Training epochs (default: 25)\n"
        << "  --swa-epochs <N>         SWA window over final N epochs (default: 5)\n"
        << "  --batch-size <N>         Mini-batch size (default: 16384)\n"
        << "  --threads <N>            OpenMP thread count (default: 3)\n"
        << "  --lr <F>                 Initial AdamW learning rate (default: 0.001)\n"
        << "  --lr-min <F>             Cosine minimum learning rate (default: 1e-5)\n"
        << "  --weight-decay <F>       AdamW weight decay (default: 1e-4)\n"
        << "  --wd-bucket <F>          AdamW bucket weight decay when factorized (default: 1e-3)\n"
        << "  --eval-scale <F>         Sigmoid / export eval scale cp (default: 400.0)\n"
        << "  --wdl-lambda <F>         WDL blend weight when WDL column present (default: 0.0)\n"
        << "  --val-split <F>          Held-out validation fraction (default: 0.05)\n"
        << "  --max-abs-cp <N>         Drop TSV rows with |cp| > N (0 = keep all)\n"
        << "  --max-positions <N>      Cap total loaded training+val records (0 = unlimited)\n"
        << "  --seed <N>               Deterministic RNG seed (default: 42)\n"
        << "  --quiet                  Suppress per-epoch stderr progress logs\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--input" || arg == "--data") {
            const char* v = need("--input");
            if (!v) return false;
            cfg.inputs.emplace_back(v);
        } else if (arg == "--val-input" || arg == "--val-data") {
            const char* v = need("--val-input");
            if (!v) return false;
            cfg.val_inputs.emplace_back(v);
        } else if (arg == "--out") {
            const char* v = need("--out");
            if (!v) return false;
            cfg.out_path = v;
        } else if (arg == "--save-cache") {
            const char* v = need("--save-cache");
            if (!v) return false;
            cfg.save_cache = v;
        } else if (arg == "--load-cache") {
            const char* v = need("--load-cache");
            if (!v) return false;
            cfg.load_cache = v;
        } else if (arg == "--mode") {
            const char* v = need("--mode");
            if (!v) return false;
            cfg.mode = v;
        } else if (arg == "--residual-clamp") {
            const char* v = need("--residual-clamp");
            if (!v) return false;
            cfg.residual_clamp = std::atoi(v);
        } else if (arg == "--eval-fens") {
            const char* v = need("--eval-fens");
            if (!v) return false;
            cfg.eval_fens = v;
        } else if (arg == "--pov") {
            const char* v = need("--pov");
            if (!v) return false;
            cfg.pov = v;
        } else if (arg == "--king-buckets") {
            const char* v = need("--king-buckets");
            if (!v) return false;
            cfg.king_buckets = std::atoi(v);
        } else if (arg == "--hidden") {
            const char* v = need("--hidden");
            if (!v) return false;
            cfg.hidden = std::atoi(v);
        } else if (arg == "--out-buckets") {
            const char* v = need("--out-buckets");
            if (!v) return false;
            cfg.out_buckets = std::atoi(v);
        } else if (arg == "--mirrored") {
            cfg.mirrored = true;
        } else if (arg == "--no-mirrored") {
            cfg.mirrored = false;
        } else if (arg == "--factorized") {
            cfg.factorized = true;
        } else if (arg == "--no-factorized") {
            cfg.factorized = false;
        } else if (arg == "--epochs") {
            const char* v = need("--epochs");
            if (!v) return false;
            cfg.epochs = std::atoi(v);
        } else if (arg == "--swa-epochs") {
            const char* v = need("--swa-epochs");
            if (!v) return false;
            cfg.swa_epochs = std::atoi(v);
        } else if (arg == "--batch-size") {
            const char* v = need("--batch-size");
            if (!v) return false;
            cfg.batch_size = std::atoi(v);
        } else if (arg == "--threads") {
            const char* v = need("--threads");
            if (!v) return false;
            cfg.threads = std::atoi(v);
        } else if (arg == "--lr") {
            const char* v = need("--lr");
            if (!v) return false;
            cfg.lr = std::strtof(v, nullptr);
        } else if (arg == "--lr-min") {
            const char* v = need("--lr-min");
            if (!v) return false;
            cfg.lr_min = std::strtof(v, nullptr);
        } else if (arg == "--weight-decay") {
            const char* v = need("--weight-decay");
            if (!v) return false;
            cfg.weight_decay = std::strtof(v, nullptr);
        } else if (arg == "--wd-bucket") {
            const char* v = need("--wd-bucket");
            if (!v) return false;
            cfg.wd_bucket = std::strtof(v, nullptr);
            cfg.wd_bucket_explicit = true;
        } else if (arg == "--eval-scale") {
            const char* v = need("--eval-scale");
            if (!v) return false;
            cfg.eval_scale = std::strtof(v, nullptr);
        } else if (arg == "--wdl-lambda") {
            const char* v = need("--wdl-lambda");
            if (!v) return false;
            cfg.wdl_lambda = std::strtof(v, nullptr);
        } else if (arg == "--val-split") {
            const char* v = need("--val-split");
            if (!v) return false;
            cfg.val_split = std::strtof(v, nullptr);
        } else if (arg == "--max-abs-cp") {
            const char* v = need("--max-abs-cp");
            if (!v) return false;
            cfg.max_abs_cp = std::atoi(v);
        } else if (arg == "--max-positions") {
            const char* v = need("--max-positions");
            if (!v) return false;
            cfg.max_positions = static_cast<size_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--seed") {
            const char* v = need("--seed");
            if (!v) return false;
            cfg.seed = static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--quiet") {
            cfg.quiet = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }

    if (!cfg.wd_bucket_explicit && cfg.weight_decay == 0.0f) {
        cfg.wd_bucket = 0.0f;
    }
    if (cfg.king_buckets != 1 && cfg.king_buckets != 4 && cfg.king_buckets != 8) {
        std::cerr << "Invalid --king-buckets (expected 1, 4, or 8)\n";
        return false;
    }
    if (cfg.hidden != 128 && cfg.hidden != 256 && cfg.hidden != 512) {
        std::cerr << "Invalid --hidden (expected 128, 256, or 512)\n";
        return false;
    }
    if (cfg.out_buckets < 1 || cfg.out_buckets > MAX_OUT_BUCKETS) {
        std::cerr << "Invalid --out-buckets (expected 1..8)\n";
        return false;
    }
    if (cfg.mode != "pure" && cfg.mode != "residual") {
        std::cerr << "Invalid --mode (expected pure or residual)\n";
        return false;
    }
    if (cfg.pov != "white" && cfg.pov != "stm") {
        std::cerr << "Invalid --pov (expected white or stm)\n";
        return false;
    }
    if (cfg.epochs < 1 || cfg.batch_size < 1 || cfg.threads < 1) {
        std::cerr << "Invalid epochs/batch-size/threads\n";
        return false;
    }
    if (cfg.eval_scale < 1.0f || cfg.eval_scale > 4096.0f) {
        std::cerr << "Invalid --eval-scale (expected 1..4096)\n";
        return false;
    }
    if (cfg.residual_clamp < -1 || cfg.residual_clamp > 4000) {
        std::cerr << "Invalid --residual-clamp (expected 0..4000)\n";
        return false;
    }
    if (cfg.mode == "residual") {
        if (cfg.residual_clamp < 0) {
            cfg.residual_clamp = (cfg.hidden >= 512) ? 500 : 140;
        }
    } else {
        cfg.residual_clamp = 0;
    }
    if (cfg.eval_fens.empty() && cfg.inputs.empty() && cfg.load_cache.empty()) {
        std::cerr << "Must provide at least one --input <path|-> or --load-cache <path>\n";
        return false;
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

struct EpochStat {
    int epoch = 0;
    double train_loss = 0.0;
    double val_loss = 0.0;
    double val_rmse_cp = 0.0;
    double lr = 0.0;
    double pos_per_sec = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        return 2;
    }

#ifdef VIJO_TRAINER_LINK_ENGINE_EVAL
    vijo::bb::init();
    vijo::zobrist::init();
#endif

    if (!cfg.eval_fens.empty()) {
#ifdef VIJO_TRAINER_LINK_ENGINE_EVAL
        FILE* fp = (cfg.eval_fens == "-") ? stdin : std::fopen(cfg.eval_fens.c_str(), "rb");
        if (!fp) {
            std::cerr << "[vijo-nnue-cpp] Failed to open --eval-fens file: " << cfg.eval_fens << "\n";
            return 1;
        }
        vijo::Evaluator ev;
        char line_buf[4096];
        while (std::fgets(line_buf, sizeof(line_buf), fp) != nullptr) {
            size_t len = std::strlen(line_buf);
            while (len > 0 && (line_buf[len - 1] == '\n' || line_buf[len - 1] == '\r')) --len;
            if (len == 0) continue;
            const char* tab = static_cast<const char*>(std::memchr(line_buf, '\t', len));
            const size_t fen_len = tab ? static_cast<size_t>(tab - line_buf) : len;
            int cl_stm = 0;
            int cl_white = 0;
            if (eval_fen_classical_white(line_buf, fen_len, ev, cl_stm, cl_white)) {
                std::cout.write(line_buf, static_cast<std::streamsize>(fen_len));
                std::cout << "\t" << cl_stm << "\t" << cl_white << "\n";
            }
        }
        if (fp != stdin) std::fclose(fp);
        return 0;
#else
        std::cerr << "[vijo-nnue-cpp] Error: --eval-fens requires -DVIJO_TRAINER_LINK_ENGINE_EVAL\n";
        return 1;
#endif
    }

    const auto t_start = std::chrono::steady_clock::now();
    const bool pov_is_stm = (cfg.pov == "stm");
    const bool is_residual = (cfg.mode == "residual");
    const bool is_wide_residual = is_residual && (cfg.residual_clamp > 140 || cfg.hidden >= 512);
    const float res_scale = (is_residual && !is_wide_residual) ? (5.0f / 8.0f) : 1.0f;
    const float clamp_logit = (is_residual && cfg.residual_clamp > 0)
        ? (static_cast<float>(cfg.residual_clamp) / cfg.eval_scale)
        : 0.0f;

    // 1. Ingest training records
    std::vector<TrainRecord> records;
    size_t skipped_lines = 0;

    if (!cfg.load_cache.empty()) {
        if (!load_binary_cache(cfg.load_cache, records, cfg.max_positions)) {
            std::cerr << "[vijo-nnue-cpp] Failed to load binary cache: " << cfg.load_cache << "\n";
            return 1;
        }
    }
    for (const std::string& inp : cfg.inputs) {
        if (!load_input_auto(inp, pov_is_stm, cfg.max_abs_cp, is_residual, cfg.threads, cfg.max_positions, records, skipped_lines)) {
            std::cerr << "[vijo-nnue-cpp] Failed to read input: " << inp << "\n";
            return 1;
        }
    }

    size_t cl_present = 0;
    size_t cl_reconstructed = 0;
    if (is_residual) {
        if (!ensure_classical_scores(records, cfg.threads, cl_present, cl_reconstructed)) {
            std::cerr << "[vijo-nnue-cpp] Failed to populate classical evals for residual training\n";
            return 1;
        }
    }

    if (!cfg.save_cache.empty()) {
        if (!save_binary_cache(cfg.save_cache, records)) {
            std::cerr << "[vijo-nnue-cpp] Warning: failed to write cache " << cfg.save_cache << "\n";
        }
    }

    std::vector<TrainRecord> explicit_val;
    size_t val_skipped = 0;
    for (const std::string& vp : cfg.val_inputs) {
        if (!load_input_auto(vp, pov_is_stm, cfg.max_abs_cp, is_residual, cfg.threads, 0, explicit_val, val_skipped)) {
            std::cerr << "[vijo-nnue-cpp] Failed to read val input: " << vp << "\n";
            return 1;
        }
    }
    if (is_residual && !explicit_val.empty()) {
        size_t vp_pres = 0;
        size_t vp_rec = 0;
        if (!ensure_classical_scores(explicit_val, cfg.threads, vp_pres, vp_rec)) {
            std::cerr << "[vijo-nnue-cpp] Failed to populate classical evals for validation set\n";
            return 1;
        }
        cl_present += vp_pres;
        cl_reconstructed += vp_rec;
    }

    if (records.size() < 2) {
        std::cerr << "[vijo-nnue-cpp] Not enough valid training positions loaded (" << records.size() << ")\n";
        return 1;
    }

    const auto t_loaded = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t_loaded - t_start).count();

    // 2. Build train / val index split (deterministic)
    std::vector<uint32_t> train_idx;
    std::vector<uint32_t> val_idx;
    const std::vector<TrainRecord>* val_records_ptr = &records;

    if (!explicit_val.empty()) {
        train_idx.resize(records.size());
        for (size_t i = 0; i < records.size(); ++i) train_idx[i] = static_cast<uint32_t>(i);
        val_idx.resize(explicit_val.size());
        for (size_t i = 0; i < explicit_val.size(); ++i) val_idx[i] = static_cast<uint32_t>(i);
        val_records_ptr = &explicit_val;
    } else {
        std::vector<uint32_t> all_idx(records.size());
        for (size_t i = 0; i < records.size(); ++i) all_idx[i] = static_cast<uint32_t>(i);
        SplitMix64 split_rng(cfg.seed ^ 0xA5A5A5A5A5A5A5A5ULL);
        for (size_t i = all_idx.size() - 1; i > 0; --i) {
            size_t j = static_cast<size_t>(split_rng.next_u64() % (i + 1));
            std::swap(all_idx[i], all_idx[j]);
        }
        size_t val_n = static_cast<size_t>(std::llround(static_cast<double>(records.size()) * cfg.val_split));
        val_n = std::clamp<size_t>(val_n, 1, records.size() - 1);
        size_t train_n = records.size() - val_n;
        train_idx.assign(all_idx.begin(), all_idx.begin() + static_cast<std::ptrdiff_t>(train_n));
        val_idx.assign(all_idx.begin() + static_cast<std::ptrdiff_t>(train_n), all_idx.end());
    }

    const size_t total_positions = records.size() + explicit_val.size();
    const size_t train_n = train_idx.size();
    const size_t val_n = val_idx.size();

    KingLuts luts;
    luts.init(cfg.king_buckets, cfg.out_buckets, cfg.mirrored);

    const int K = cfg.king_buckets;
    const int H = cfg.hidden;
    const int B = cfg.out_buckets;
    const size_t total_ft = static_cast<size_t>(K) * INPUT_SIZE * static_cast<size_t>(H);
    const size_t shared_ft = static_cast<size_t>(INPUT_SIZE) * static_cast<size_t>(H);
    const size_t out_w_cnt = static_cast<size_t>(B) * 2ULL * static_cast<size_t>(H);

    ModelWeights model;
    model.init(K, H, B, cfg.factorized, is_residual, cfg.seed);
    const bool use_fact = model.factorized;

    // AdamW moments
    AlignedVec<float> m_ft_sh, v_ft_sh, m_ft_bk, v_ft_bk;
    if (use_fact) {
        m_ft_sh.resize(shared_ft, 0.0f);
        v_ft_sh.resize(shared_ft, 0.0f);
        m_ft_bk.resize(total_ft, 0.0f);
        v_ft_bk.resize(total_ft, 0.0f);
    } else {
        m_ft_bk.resize(total_ft, 0.0f);
        v_ft_bk.resize(total_ft, 0.0f);
    }
    AlignedVec<float> m_fb(static_cast<size_t>(H), 0.0f);
    AlignedVec<float> v_fb(static_cast<size_t>(H), 0.0f);
    AlignedVec<float> m_ow(out_w_cnt, 0.0f);
    AlignedVec<float> v_ow(out_w_cnt, 0.0f);
    AlignedVec<float> m_ob(static_cast<size_t>(B), 0.0f);
    AlignedVec<float> v_ob(static_cast<size_t>(B), 0.0f);

    // Per-thread gradient accumulators (12.5 MB / thread for K=8, H=512; zero inner-loop atomics)
    const int threads = cfg.threads;
    std::vector<AlignedVec<float>> t_grad_ft(static_cast<size_t>(threads));
    std::vector<AlignedVec<float>> t_grad_fb(static_cast<size_t>(threads));
    std::vector<AlignedVec<float>> t_grad_ow(static_cast<size_t>(threads));
    std::vector<AlignedVec<float>> t_grad_ob(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        t_grad_ft[t].resize(total_ft, 0.0f);
        t_grad_fb[t].resize(static_cast<size_t>(H), 0.0f);
        t_grad_ow[t].resize(out_w_cnt, 0.0f);
        t_grad_ob[t].resize(static_cast<size_t>(B), 0.0f);
    }

    if (!cfg.quiet) {
        std::cerr << "[vijo-nnue-cpp] Loaded " << total_positions << " positions (" << train_n << " train, "
                  << val_n << " val, skipped=" << skipped_lines << ") in " << std::fixed << std::setprecision(2)
                  << load_s << "s | arch=(" << K << "x768->" << H << ")x2->" << B
                  << " mode=" << cfg.mode
                  << (is_residual ? (" clamp=" + std::to_string(cfg.residual_clamp) + (is_wide_residual ? " wide=1" : " wide=0")) : "")
                  << " fact=" << (use_fact ? 1 : 0)
                  << " threads=" << threads << " simd=" << simd_backend_name() << "\n";
    }

    const ValMetrics init_val = evaluate_val_float(
        model.ft_eff.data(), model.ft_bias.data(), model.out_w.data(), model.out_b.data(),
        H, *val_records_ptr, val_idx, luts, cfg.eval_scale, cfg.wdl_lambda, is_residual, res_scale, clamp_logit, threads
    );

    double best_val_loss = init_val.wdl_mse;
    double best_val_rmse = init_val.rmse_cp;
    Snapshot best_snap;
    best_snap.capture(model);

    const int swa_k = (cfg.swa_epochs > 0) ? std::min(cfg.swa_epochs, cfg.epochs) : 0;
    const int swa_start = cfg.epochs - swa_k + 1;
    SwaAccum swa;

    constexpr float BETA1 = 0.9f;
    constexpr float BETA2 = 0.999f;
    constexpr float EPS = 1e-8f;
    double b1_pow = 1.0;
    double b2_pow = 1.0;
    const float inv_eval_scale = 1.0f / cfg.eval_scale;

    std::vector<EpochStat> history;
    history.reserve(static_cast<size_t>(cfg.epochs));
    double last_train_loss = 0.0;
    double total_train_pos = 0.0;
    const auto t_train_start = std::chrono::steady_clock::now();

    AlignedVec<float> red_fb(static_cast<size_t>(H), 0.0f);
    AlignedVec<float> red_ow(out_w_cnt, 0.0f);
    AlignedVec<float> red_ob(static_cast<size_t>(B), 0.0f);

    for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
        const auto t_ep = std::chrono::steady_clock::now();
        const float lr_now = cfg.lr_min + 0.5f * (cfg.lr - cfg.lr_min) *
            (1.0f + std::cos(3.14159265358979323846f * static_cast<float>(epoch - 1) / static_cast<float>(std::max(1, cfg.epochs))));

        // Deterministic per-epoch shuffle
        SplitMix64 ep_rng(cfg.seed + static_cast<uint64_t>(epoch) * 0x9E3779B97F4A7C15ULL);
        for (size_t i = train_n - 1; i > 0; --i) {
            size_t j = static_cast<size_t>(ep_rng.next_u64() % (i + 1));
            std::swap(train_idx[i], train_idx[j]);
        }

        double train_loss_sum = 0.0;

        for (size_t b_start = 0; b_start < train_n; b_start += static_cast<size_t>(cfg.batch_size)) {
            const size_t b_end = std::min(train_n, b_start + static_cast<size_t>(cfg.batch_size));
            const size_t m_b = b_end - b_start;
            const float inv_mb = 1.0f / static_cast<float>(m_b);

            double batch_loss_sum = 0.0;

            // Parallel forward + backward into per-thread gradient buffers (zero atomics!)
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) reduction(+ : batch_loss_sum)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                float* g_ft = t_grad_ft[tid].data();
                float* g_fb = t_grad_fb[tid].data();
                float* g_ow = t_grad_ow[tid].data();
                float* g_ob = t_grad_ob[tid].data();

                std::memset(g_ft, 0, total_ft * sizeof(float));
                std::memset(g_fb, 0, static_cast<size_t>(H) * sizeof(float));
                std::memset(g_ow, 0, out_w_cnt * sizeof(float));
                std::memset(g_ob, 0, static_cast<size_t>(B) * sizeof(float));

                alignas(32) float acc_us[MAX_HIDDEN_SIZE];
                alignas(32) float acc_them[MAX_HIDDEN_SIZE];
                alignas(32) float d_acc_us[MAX_HIDDEN_SIZE];
                alignas(32) float d_acc_them[MAX_HIDDEN_SIZE];
                DecodedPos pos;

                const float* ft_w = model.ft_eff.data();
                const float* ft_b = model.ft_bias.data();
                const float* ow_all = model.out_w.data();
                const float* ob_all = model.out_b.data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (size_t j = b_start; j < b_end; ++j) {
                    decode_record(records[train_idx[j]], luts, inv_eval_scale, cfg.wdl_lambda, is_residual, pos);

                    std::memcpy(acc_us, ft_b, static_cast<size_t>(H) * sizeof(float));
                    std::memcpy(acc_them, ft_b, static_cast<size_t>(H) * sizeof(float));

                    const int np = pos.n_pieces;
                    for (int p = 0; p < np; ++p) {
                        const float* ru = ft_w + static_cast<size_t>(pos.stm_f[p]) * static_cast<size_t>(H);
                        const float* rt = ft_w + static_cast<size_t>(pos.opp_f[p]) * static_cast<size_t>(H);
#ifdef __AVX2__
                        if (p + 1 < np) {
                            _mm_prefetch(reinterpret_cast<const char*>(ft_w + static_cast<size_t>(pos.stm_f[p + 1]) * static_cast<size_t>(H)), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ft_w + static_cast<size_t>(pos.opp_f[p + 1]) * static_cast<size_t>(H)), _MM_HINT_T0);
                        }
#endif
                        vec_add_inplace(acc_us, ru, H);
                        vec_add_inplace(acc_them, rt, H);
                    }

                    const size_t ob_off = static_cast<size_t>(pos.out_b) * 2ULL * static_cast<size_t>(H);
                    const float* wu = ow_all + ob_off;
                    const float* wt = wu + H;
                    const float raw = screlu_forward_dot(acc_us, acc_them, wu, wt, H) + ob_all[pos.out_b];
                    const float scaled_raw = raw * res_scale;
                    float eff_raw = scaled_raw;
                    if (is_residual && clamp_logit > 0.0f) {
                        eff_raw = std::clamp(eff_raw, -clamp_logit, clamp_logit);
                    }
                    const float logit = is_residual ? (pos.classical_logit + eff_raw) : raw;
                    const float pred = fast_sigmoid(logit);
                    const float diff = pred - pos.target_wdl;
                    batch_loss_sum += static_cast<double>(diff) * static_cast<double>(diff);

                    const float d_logit = 2.0f * inv_mb * diff * pred * (1.0f - pred);
                    float d_raw = d_logit * res_scale;
                    if (is_residual && clamp_logit > 0.0f) {
                        if ((scaled_raw > clamp_logit && d_logit < 0.0f) ||
                            (scaled_raw < -clamp_logit && d_logit > 0.0f)) {
                            d_raw = 0.0f;
                        }
                    }
                    g_ob[pos.out_b] += d_raw;

                    screlu_backward_fused(
                        acc_us, acc_them, wu, wt, d_raw,
                        g_ow + ob_off, g_ow + ob_off + H, g_fb,
                        d_acc_us, d_acc_them, H
                    );

                    for (int p = 0; p < np; ++p) {
                        float* gu = g_ft + static_cast<size_t>(pos.stm_f[p]) * static_cast<size_t>(H);
                        float* gt = g_ft + static_cast<size_t>(pos.opp_f[p]) * static_cast<size_t>(H);
#ifdef __AVX2__
                        if (p + 1 < np) {
                            _mm_prefetch(reinterpret_cast<const char*>(g_ft + static_cast<size_t>(pos.stm_f[p + 1]) * static_cast<size_t>(H)), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(g_ft + static_cast<size_t>(pos.opp_f[p + 1]) * static_cast<size_t>(H)), _MM_HINT_T0);
                        }
#endif
                        vec_add_inplace(gu, d_acc_us, H);
                        vec_add_inplace(gt, d_acc_them, H);
                    }
                }
            }

            train_loss_sum += batch_loss_sum;

            // Bias-correction factors for AdamW step
            b1_pow *= static_cast<double>(BETA1);
            b2_pow *= static_cast<double>(BETA2);
            const float inv_bc1 = static_cast<float>(1.0 / (1.0 - b1_pow));
            const float inv_bc2 = static_cast<float>(1.0 / (1.0 - b2_pow));

            // Parallel FT gradient reduction + AdamW + Clamp + Refold
            if (use_fact) {
                const size_t plane = static_cast<size_t>(INPUT_SIZE) * static_cast<size_t>(H);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
                {
                    alignas(32) float g_shared_row[MAX_HIDDEN_SIZE];
                    alignas(32) float g_bucket_row[MAX_HIDDEN_SIZE];

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (int f = 0; f < INPUT_SIZE; ++f) {
                        const size_t sh_off = static_cast<size_t>(f) * static_cast<size_t>(H);
                        std::memset(g_shared_row, 0, static_cast<size_t>(H) * sizeof(float));

                        for (int kb = 0; kb < K; ++kb) {
                            const size_t row_off = static_cast<size_t>(kb) * plane + sh_off;
                            std::memcpy(g_bucket_row, t_grad_ft[0].data() + row_off, static_cast<size_t>(H) * sizeof(float));
                            for (int t = 1; t < threads; ++t) {
                                vec_add_inplace(g_bucket_row, t_grad_ft[t].data() + row_off, H);
                            }
                            vec_add_inplace(g_shared_row, g_bucket_row, H);

                            adamw_step_clamp(
                                model.ft_bucket.data() + row_off,
                                g_bucket_row,
                                m_ft_bk.data() + row_off,
                                v_ft_bk.data() + row_off,
                                H, lr_now, cfg.wd_bucket, BETA1, BETA2, inv_bc1, inv_bc2, EPS, FT_PART_CLAMP
                            );
                        }

                        adamw_step_clamp(
                            model.ft_shared.data() + sh_off,
                            g_shared_row,
                            m_ft_sh.data() + sh_off,
                            v_ft_sh.data() + sh_off,
                            H, lr_now, cfg.weight_decay, BETA1, BETA2, inv_bc1, inv_bc2, EPS, FT_PART_CLAMP
                        );

                        // Refold W_eff[kb*768 + f] = W_shared[f] + W_bucket[kb*768 + f]
                        const float* sh_ptr = model.ft_shared.data() + sh_off;
                        for (int kb = 0; kb < K; ++kb) {
                            const size_t row_off = static_cast<size_t>(kb) * plane + sh_off;
                            const float* bk_ptr = model.ft_bucket.data() + row_off;
                            float* eff_ptr = model.ft_eff.data() + row_off;
#ifdef __AVX2__
                            for (int i = 0; i < H; i += 8) {
                                __m256 s = _mm256_add_ps(_mm256_load_ps(sh_ptr + i), _mm256_load_ps(bk_ptr + i));
                                _mm256_store_ps(eff_ptr + i, s);
                            }
#else
                            for (int i = 0; i < H; ++i) {
                                eff_ptr[i] = sh_ptr[i] + bk_ptr[i];
                            }
#endif
                        }
                    }
                }
            } else {
                const size_t total_rows = static_cast<size_t>(K) * INPUT_SIZE;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
                {
                    alignas(32) float g_row[MAX_HIDDEN_SIZE];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (size_t r = 0; r < total_rows; ++r) {
                        const size_t row_off = r * static_cast<size_t>(H);
                        std::memcpy(g_row, t_grad_ft[0].data() + row_off, static_cast<size_t>(H) * sizeof(float));
                        for (int t = 1; t < threads; ++t) {
                            vec_add_inplace(g_row, t_grad_ft[t].data() + row_off, H);
                        }
                        adamw_step_clamp(
                            model.ft_eff.data() + row_off,
                            g_row,
                            m_ft_bk.data() + row_off,
                            v_ft_bk.data() + row_off,
                            H, lr_now, cfg.weight_decay, BETA1, BETA2, inv_bc1, inv_bc2, EPS, FT_FLOAT_CLAMP
                        );
                    }
                }
            }

            // Reduce & update tiny dense params (ft_bias, out_w, out_b)
            std::memcpy(red_fb.data(), t_grad_fb[0].data(), static_cast<size_t>(H) * sizeof(float));
            std::memcpy(red_ow.data(), t_grad_ow[0].data(), out_w_cnt * sizeof(float));
            std::memcpy(red_ob.data(), t_grad_ob[0].data(), static_cast<size_t>(B) * sizeof(float));
            for (int t = 1; t < threads; ++t) {
                vec_add_inplace(red_fb.data(), t_grad_fb[t].data(), H);
                for (size_t i = 0; i < out_w_cnt; ++i) red_ow[i] += t_grad_ow[t][i];
                for (int b = 0; b < B; ++b) red_ob[b] += t_grad_ob[t][b];
            }

            adamw_step_clamp(model.ft_bias.data(), red_fb.data(), m_fb.data(), v_fb.data(),
                             H, lr_now, 0.0f, BETA1, BETA2, inv_bc1, inv_bc2, EPS, FT_FLOAT_CLAMP);
            adamw_step_clamp(model.out_w.data(), red_ow.data(), m_ow.data(), v_ow.data(),
                             static_cast<int>(out_w_cnt), lr_now, cfg.weight_decay, BETA1, BETA2, inv_bc1, inv_bc2, EPS, OUT_W_FLOAT_CLAMP);
            adamw_step_clamp(model.out_b.data(), red_ob.data(), m_ob.data(), v_ob.data(),
                             B, lr_now, 0.0f, BETA1, BETA2, inv_bc1, inv_bc2, EPS, OUT_B_FLOAT_CLAMP);
        }

        const double train_loss = train_loss_sum / static_cast<double>(std::max<size_t>(1, train_n));
        last_train_loss = train_loss;

        const ValMetrics val_m = evaluate_val_float(
            model.ft_eff.data(), model.ft_bias.data(), model.out_w.data(), model.out_b.data(),
            H, *val_records_ptr, val_idx, luts, cfg.eval_scale, cfg.wdl_lambda, is_residual, res_scale, clamp_logit, threads
        );

        if (val_m.wdl_mse < best_val_loss) {
            best_val_loss = val_m.wdl_mse;
            best_val_rmse = val_m.rmse_cp;
            best_snap.capture(model);
        }

        if (swa_k > 0 && epoch >= swa_start) {
            swa.add(model);
        }

        const double ep_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ep).count();
        const double pos_per_sec = static_cast<double>(train_n) / std::max(1e-6, ep_s);
        total_train_pos += static_cast<double>(train_n);

        history.push_back({epoch, train_loss, val_m.wdl_mse, val_m.rmse_cp, static_cast<double>(lr_now), pos_per_sec});

        if (!cfg.quiet) {
            std::cerr << "[vijo-nnue-cpp] epoch=" << epoch << "/" << cfg.epochs
                      << " train_loss=" << std::fixed << std::setprecision(6) << train_loss
                      << " val_loss=" << val_m.wdl_mse
                      << " val_rmse_cp=" << std::setprecision(1) << val_m.rmse_cp
                      << " lr=" << std::scientific << std::setprecision(3) << lr_now
                      << " speed=" << std::fixed << std::setprecision(0) << pos_per_sec << " pos/s\n";
        }
    }

    const double train_elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_train_start).count();
    const double overall_pos_per_sec = total_train_pos / std::max(1e-6, train_elapsed_s);

    // Evaluate SWA snapshot and select best
    bool swa_used = false;
    double swa_val_loss = -1.0;
    double final_val_loss = best_val_loss;
    double final_val_rmse = best_val_rmse;
    Snapshot final_snap;
    final_snap.ft_eff.copy_from(best_snap.ft_eff);
    final_snap.ft_bias.copy_from(best_snap.ft_bias);
    final_snap.out_w.copy_from(best_snap.out_w);
    final_snap.out_b.copy_from(best_snap.out_b);

    if (swa.count >= 2) {
        Snapshot swa_snap;
        swa.to_snapshot(swa_snap);
        const ValMetrics swa_m = evaluate_val_float(
            swa_snap.ft_eff.data(), swa_snap.ft_bias.data(), swa_snap.out_w.data(), swa_snap.out_b.data(),
            H, *val_records_ptr, val_idx, luts, cfg.eval_scale, cfg.wdl_lambda, is_residual, res_scale, clamp_logit, threads
        );
        swa_val_loss = swa_m.wdl_mse;
        if (swa_m.wdl_mse <= best_val_loss) {
            swa_used = true;
            final_val_loss = swa_m.wdl_mse;
            final_val_rmse = swa_m.rmse_cp;
            final_snap = std::move(swa_snap);
        }
    }

    // Export exact VNNUE03 binary
    const uint32_t export_flags = is_residual
        ? (FLAG_RESIDUAL | FLAG_WDL_TRAINED | (is_wide_residual ? FLAG_WIDE_RESIDUAL : 0u))
        : 0u;
    const int export_scale = static_cast<int>(std::llround(cfg.eval_scale));
    QuantizedV3 qnet = quantize_snapshot(final_snap, K, cfg.mirrored, H, B, export_scale, export_flags);

    size_t net_bytes = 0;
    std::string sha256;
    if (!write_vnnue_v3(cfg.out_path, qnet, net_bytes, sha256)) {
        std::cerr << "[vijo-nnue-cpp] Failed to write .vnnue file: " << cfg.out_path << "\n";
        return 1;
    }

    const ValMetrics q_val = evaluate_val_quantized(
        qnet, *val_records_ptr, val_idx, luts, cfg.wdl_lambda, is_residual, is_wide_residual, cfg.residual_clamp
    );
    const double total_elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Emit clean JSON summary to stdout
    std::cout << std::fixed;
    std::cout << "{\n";
    std::cout << "  \"ok\": true,\n";
    std::cout << "  \"format\": \"vnnue-v3\",\n";
    std::cout << "  \"mode\": \"" << cfg.mode << "\",\n";
    std::cout << "  \"flags\": " << export_flags << ",\n";
    std::cout << "  \"wide_residual\": " << (is_wide_residual ? "true" : "false") << ",\n";
    std::cout << "  \"residual_clamp\": " << cfg.residual_clamp << ",\n";
    std::cout << "  \"classical_positions\": " << (cl_present + cl_reconstructed) << ",\n";
    std::cout << "  \"king_buckets\": " << K << ",\n";
    std::cout << "  \"mirrored\": " << (cfg.mirrored ? "true" : "false") << ",\n";
    std::cout << "  \"hidden_size\": " << H << ",\n";
    std::cout << "  \"out_buckets\": " << B << ",\n";
    std::cout << "  \"eval_scale\": " << export_scale << ",\n";
    std::cout << "  \"factorized\": " << (use_fact ? "true" : "false") << ",\n";
    std::cout << "  \"threads\": " << threads << ",\n";
    std::cout << "  \"simd_backend\": \"" << simd_backend_name() << "\",\n";
    std::cout << "  \"positions\": " << total_positions << ",\n";
    std::cout << "  \"train_n\": " << train_n << ",\n";
    std::cout << "  \"val_n\": " << val_n << ",\n";
    std::cout << "  \"skipped_lines\": " << skipped_lines << ",\n";
    std::cout << "  \"epochs\": " << cfg.epochs << ",\n";
    std::cout << "  \"swa_epochs\": " << swa.count << ",\n";
    std::cout << "  \"swa_used\": " << (swa_used ? "true" : "false") << ",\n";
    std::cout << "  \"load_s\": " << std::setprecision(3) << load_s << ",\n";
    std::cout << "  \"train_elapsed_s\": " << std::setprecision(3) << train_elapsed_s << ",\n";
    std::cout << "  \"elapsed_s\": " << std::setprecision(3) << total_elapsed_s << ",\n";
    std::cout << "  \"pos_per_sec\": " << std::setprecision(1) << overall_pos_per_sec << ",\n";
    std::cout << "  \"train_loss\": " << std::setprecision(7) << last_train_loss << ",\n";
    std::cout << "  \"val_loss_before\": " << std::setprecision(7) << init_val.wdl_mse << ",\n";
    std::cout << "  \"val_loss\": " << std::setprecision(7) << final_val_loss << ",\n";
    std::cout << "  \"val_loss_best\": " << std::setprecision(7) << best_val_loss << ",\n";
    if (swa_val_loss >= 0.0) {
        std::cout << "  \"val_loss_swa\": " << std::setprecision(7) << swa_val_loss << ",\n";
    } else {
        std::cout << "  \"val_loss_swa\": null,\n";
    }
    std::cout << "  \"val_rmse_cp\": " << std::setprecision(2) << final_val_rmse << ",\n";
    std::cout << "  \"val_loss_quant\": " << std::setprecision(7) << q_val.wdl_mse << ",\n";
    std::cout << "  \"val_rmse_cp_quant\": " << std::setprecision(2) << q_val.rmse_cp << ",\n";
    std::cout << "  \"net_path\": \"" << json_escape(cfg.out_path) << "\",\n";
    std::cout << "  \"net_bytes\": " << net_bytes << ",\n";
    std::cout << "  \"sha256\": \"" << sha256 << "\",\n";
    std::cout << "  \"history\": [\n";
    for (size_t i = 0; i < history.size(); ++i) {
        const auto& h = history[i];
        std::cout << "    {\"epoch\": " << h.epoch
                  << ", \"train_loss\": " << std::setprecision(7) << h.train_loss
                  << ", \"val_loss\": " << std::setprecision(7) << h.val_loss
                  << ", \"val_rmse_cp\": " << std::setprecision(2) << h.val_rmse_cp
                  << ", \"lr\": " << std::setprecision(8) << h.lr
                  << ", \"pos_per_sec\": " << std::setprecision(1) << h.pos_per_sec
                  << "}" << ((i + 1 < history.size()) ? "," : "") << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
    return 0;
}
