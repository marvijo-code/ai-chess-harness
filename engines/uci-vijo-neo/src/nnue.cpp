#include "nnue.hpp"
#include "bitboard.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#if defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace vijo::nnue {

namespace {

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int16_t read_i16_le(const uint8_t* p) {
    uint16_t u = static_cast<uint16_t>(p[0]) |
                 (static_cast<uint16_t>(p[1]) << 8);
    return static_cast<int16_t>(u);
}

void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_i16_le(uint8_t* p, int16_t v) {
    uint16_t u = static_cast<uint16_t>(v);
    p[0] = static_cast<uint8_t>(u & 0xFFu);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::string executable_dir(const std::string& argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
#if defined(_WIN32)
    char buf[4096] = {};
    DWORD n = GetModuleFileNameA(nullptr, buf, sizeof(buf) - 1);
    if (n > 0 && n < sizeof(buf)) {
        fs::path p(buf);
        if (p.has_parent_path()) return p.parent_path().string();
    }
#elif defined(__linux__)
    char buf[4096] = {};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0 && static_cast<size_t>(n) < sizeof(buf)) {
        buf[n] = '\0';
        fs::path p(buf);
        if (p.has_parent_path()) return p.parent_path().string();
    }
#endif
    if (!argv0.empty()) {
        fs::path p = fs::weakly_canonical(fs::path(argv0), ec);
        if (!ec && p.has_parent_path()) return p.parent_path().string();
    }
    return {};
}

// =========================================================================
// Templated Vectorized Accumulator Kernels (H = 128, 256, or 512, bit-identical)
// =========================================================================

template <int H>
void acc_add_inplace_t(int16_t* dst, const int16_t* w) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
        v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 0)));
        v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#elif defined(__SSE2__) || defined(_M_X64)
    for (int i = 0; i < H; i += 32) {
        __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i + 0));
        __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i + 8));
        __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i + 16));
        __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i + 24));
        v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(w + i + 0)));
        v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(w + i + 8)));
        v2 = _mm_add_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(w + i + 16)));
        v3 = _mm_add_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(w + i + 24)));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 0), v0);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 8), v1);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 16), v2);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 24), v3);
    }
#else
    for (int i = 0; i < H; ++i) {
        dst[i] = static_cast<int16_t>(static_cast<uint16_t>(dst[i]) + static_cast<uint16_t>(w[i]));
    }
#endif
}

template <int H>
void acc_sub_inplace_t(int16_t* dst, const int16_t* w) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
        v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 0)));
        v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#elif defined(__SSE2__) || defined(_M_X64)
    for (int i = 0; i < H; i += 32) {
        __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i + 0));
        __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i + 8));
        __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i + 16));
        __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i + 24));
        v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(w + i + 0)));
        v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(w + i + 8)));
        v2 = _mm_sub_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(w + i + 16)));
        v3 = _mm_sub_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(w + i + 24)));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 0), v0);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 8), v1);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 16), v2);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 24), v3);
    }
#else
    for (int i = 0; i < H; ++i) {
        dst[i] = static_cast<int16_t>(static_cast<uint16_t>(dst[i]) - static_cast<uint16_t>(w[i]));
    }
#endif
}

template <int H>
void acc_add_sub_t(const int16_t* src, int16_t* dst, const int16_t* add0, const int16_t* sub0) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 0)));
        v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 48)));
        v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 0)));
        v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 48)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#elif defined(__SSE2__) || defined(_M_X64)
    for (int i = 0; i < H; i += 32) {
        __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 0));
        __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 8));
        __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 24));
        v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 0)));
        v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 8)));
        v2 = _mm_add_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 16)));
        v3 = _mm_add_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 24)));
        v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 0)));
        v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 8)));
        v2 = _mm_sub_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 16)));
        v3 = _mm_sub_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 24)));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 0), v0);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 8), v1);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 16), v2);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 24), v3);
    }
#else
    for (int i = 0; i < H; ++i) {
        uint16_t v = static_cast<uint16_t>(src[i]) + static_cast<uint16_t>(add0[i]) - static_cast<uint16_t>(sub0[i]);
        dst[i] = static_cast<int16_t>(v);
    }
#endif
}

template <int H>
void apply_finny_lists_t(const NnueWeights& weights, int16_t* acc,
                         const uint16_t* add_feats, int n_add,
                         const uint16_t* sub_feats, int n_sub) {
    int i = 0;
    const int pairs = std::min(n_add, n_sub);
    for (; i < pairs; ++i) {
        acc_add_sub_t<H>(acc, acc, weights.ft_row(add_feats[i]), weights.ft_row(sub_feats[i]));
    }
    for (int a = i; a < n_add; ++a) {
        acc_add_inplace_t<H>(acc, weights.ft_row(add_feats[a]));
    }
    for (int s = i; s < n_sub; ++s) {
        acc_sub_inplace_t<H>(acc, weights.ft_row(sub_feats[s]));
    }
}

template <int H>
void acc_add_sub_sub_t(const int16_t* src, int16_t* dst,
                       const int16_t* add0, const int16_t* sub0, const int16_t* sub1) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 0)));
        v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 48)));
        v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 0)));
        v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 48)));
        v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i + 0)));
        v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i + 48)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#elif defined(__SSE2__) || defined(_M_X64)
    for (int i = 0; i < H; i += 32) {
        __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 0));
        __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 8));
        __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 24));
        v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 0)));
        v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 8)));
        v2 = _mm_add_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 16)));
        v3 = _mm_add_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 24)));
        v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 0)));
        v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 8)));
        v2 = _mm_sub_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 16)));
        v3 = _mm_sub_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 24)));
        v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(sub1 + i + 0)));
        v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(sub1 + i + 8)));
        v2 = _mm_sub_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(sub1 + i + 16)));
        v3 = _mm_sub_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(sub1 + i + 24)));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 0), v0);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 8), v1);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 16), v2);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 24), v3);
    }
#else
    for (int i = 0; i < H; ++i) {
        uint16_t v = static_cast<uint16_t>(src[i]) + static_cast<uint16_t>(add0[i]) -
                     static_cast<uint16_t>(sub0[i]) - static_cast<uint16_t>(sub1[i]);
        dst[i] = static_cast<int16_t>(v);
    }
#endif
}

template <int H>
void acc_add_add_sub_sub_t(const int16_t* src, int16_t* dst,
                           const int16_t* add0, const int16_t* add1,
                           const int16_t* sub0, const int16_t* sub1) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 0)));
        v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i + 48)));
        v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(add1 + i + 0)));
        v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(add1 + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(add1 + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(add1 + i + 48)));
        v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 0)));
        v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i + 48)));
        v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i + 0)));
        v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i + 48)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
#elif defined(__SSE2__) || defined(_M_X64)
    for (int i = 0; i < H; i += 32) {
        __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 0));
        __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 8));
        __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 24));
        v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 0)));
        v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 8)));
        v2 = _mm_add_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 16)));
        v3 = _mm_add_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(add0 + i + 24)));
        v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(add1 + i + 0)));
        v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(add1 + i + 8)));
        v2 = _mm_add_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(add1 + i + 16)));
        v3 = _mm_add_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(add1 + i + 24)));
        v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 0)));
        v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 8)));
        v2 = _mm_sub_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 16)));
        v3 = _mm_sub_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(sub0 + i + 24)));
        v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(sub1 + i + 0)));
        v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(sub1 + i + 8)));
        v2 = _mm_sub_epi16(v2, _mm_load_si128(reinterpret_cast<const __m128i*>(sub1 + i + 16)));
        v3 = _mm_sub_epi16(v3, _mm_load_si128(reinterpret_cast<const __m128i*>(sub1 + i + 24)));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 0), v0);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 8), v1);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 16), v2);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 24), v3);
    }
#else
    for (int i = 0; i < H; ++i) {
        uint16_t v = static_cast<uint16_t>(src[i]) + static_cast<uint16_t>(add0[i]) +
                     static_cast<uint16_t>(add1[i]) - static_cast<uint16_t>(sub0[i]) -
                     static_cast<uint16_t>(sub1[i]);
        dst[i] = static_cast<int16_t>(v);
    }
#endif
}

template <int H>
int evaluate_simd_flat_t(const NnueWeights& weights, const int16_t* acc_us, const int16_t* acc_them, int bucket) {
    const int16_t* w_us = weights.out_weights[bucket][0];
    const int16_t* w_them = weights.out_weights[bucket][1];

#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(static_cast<int16_t>(QA));
    __m256i sum_us_v = _mm256_setzero_si256();
    __m256i sum_them_v = _mm256_setzero_si256();

    for (int i = 0; i < H; i += 32) {
        __m256i au0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_us + i));
        __m256i at0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_them + i));
        __m256i wu0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_us + i));
        __m256i wt0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_them + i));

        __m256i au1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_us + i + 16));
        __m256i at1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_them + i + 16));
        __m256i wu1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_us + i + 16));
        __m256i wt1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_them + i + 16));

        __m256i vu0 = _mm256_min_epi16(_mm256_max_epi16(au0, zero), qa);
        __m256i vt0 = _mm256_min_epi16(_mm256_max_epi16(at0, zero), qa);
        __m256i vu1 = _mm256_min_epi16(_mm256_max_epi16(au1, zero), qa);
        __m256i vt1 = _mm256_min_epi16(_mm256_max_epi16(at1, zero), qa);

        __m256i p_us0 = _mm256_madd_epi16(vu0, _mm256_mullo_epi16(vu0, wu0));
        __m256i p_them0 = _mm256_madd_epi16(vt0, _mm256_mullo_epi16(vt0, wt0));
        __m256i p_us1 = _mm256_madd_epi16(vu1, _mm256_mullo_epi16(vu1, wu1));
        __m256i p_them1 = _mm256_madd_epi16(vt1, _mm256_mullo_epi16(vt1, wt1));

        sum_us_v = _mm256_add_epi32(sum_us_v, _mm256_add_epi32(p_us0, p_us1));
        sum_them_v = _mm256_add_epi32(sum_them_v, _mm256_add_epi32(p_them0, p_them1));
    }

    // Safe 128-bit fold (max |lane| <= 1.06e9 < INT32_MAX even for H=512), then exact int64 horizontal sum
    __m128i us_128 = _mm_add_epi32(_mm256_castsi256_si128(sum_us_v), _mm256_extracti128_si256(sum_us_v, 1));
    __m128i th_128 = _mm_add_epi32(_mm256_castsi256_si128(sum_them_v), _mm256_extracti128_si256(sum_them_v, 1));
    alignas(16) int32_t lu[4];
    alignas(16) int32_t lt[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(lu), us_128);
    _mm_store_si128(reinterpret_cast<__m128i*>(lt), th_128);

    int64_t sum_us = static_cast<int64_t>(lu[0]) + lu[1] + lu[2] + lu[3];
    int64_t sum_them = static_cast<int64_t>(lt[0]) + lt[1] + lt[2] + lt[3];
#elif defined(__SSE2__) || defined(_M_X64)
    const __m128i zero = _mm_setzero_si128();
    const __m128i qa = _mm_set1_epi16(static_cast<int16_t>(QA));
    __m128i sum_us_v = _mm_setzero_si128();
    __m128i sum_them_v = _mm_setzero_si128();

    for (int i = 0; i < H; i += 8) {
        __m128i au = _mm_load_si128(reinterpret_cast<const __m128i*>(acc_us + i));
        __m128i at = _mm_load_si128(reinterpret_cast<const __m128i*>(acc_them + i));
        __m128i wu = _mm_load_si128(reinterpret_cast<const __m128i*>(w_us + i));
        __m128i wt = _mm_load_si128(reinterpret_cast<const __m128i*>(w_them + i));

        __m128i vu = _mm_min_epi16(_mm_max_epi16(au, zero), qa);
        __m128i vt = _mm_min_epi16(_mm_max_epi16(at, zero), qa);

        __m128i p_us = _mm_madd_epi16(vu, _mm_mullo_epi16(vu, wu));
        __m128i p_them = _mm_madd_epi16(vt, _mm_mullo_epi16(vt, wt));

        sum_us_v = _mm_add_epi32(sum_us_v, p_us);
        sum_them_v = _mm_add_epi32(sum_them_v, p_them);
    }

    alignas(16) int32_t lanes_us[4];
    alignas(16) int32_t lanes_them[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes_us), sum_us_v);
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes_them), sum_them_v);

    int64_t sum_us = static_cast<int64_t>(lanes_us[0]) + lanes_us[1] + lanes_us[2] + lanes_us[3];
    int64_t sum_them = static_cast<int64_t>(lanes_them[0]) + lanes_them[1] + lanes_them[2] + lanes_them[3];
#else
    int64_t sum_us = 0;
    int64_t sum_them = 0;
    for (int i = 0; i < H; ++i) {
        int32_t vu = std::clamp<int32_t>(acc_us[i], 0, QA);
        int32_t vt = std::clamp<int32_t>(acc_them[i], 0, QA);
        sum_us += static_cast<int64_t>(vu * vu) * static_cast<int64_t>(w_us[i]);
        sum_them += static_cast<int64_t>(vt * vt) * static_cast<int64_t>(w_them[i]);
    }
#endif

    int64_t total = sum_us + sum_them + static_cast<int64_t>(weights.out_biases[bucket]) * QA;
    return static_cast<int>((total * weights.eval_scale) / (static_cast<int64_t>(QA) * QA * QB));
}

template <int H>
void apply_delta_flat_t(const NnueWeights& weights,
                        const int16_t* src_w, const int16_t* src_b,
                        int16_t* dst_w, int16_t* dst_b,
                        const NnueDelta& delta) {
    if (delta.num_add == 1 && delta.num_sub == 1) {
        acc_add_sub_t<H>(src_w, dst_w,
                         weights.ft_row(delta.add_feat[WHITE][0]),
                         weights.ft_row(delta.sub_feat[WHITE][0]));
        acc_add_sub_t<H>(src_b, dst_b,
                         weights.ft_row(delta.add_feat[BLACK][0]),
                         weights.ft_row(delta.sub_feat[BLACK][0]));
    } else if (delta.num_add == 1 && delta.num_sub == 2) {
        acc_add_sub_sub_t<H>(src_w, dst_w,
                             weights.ft_row(delta.add_feat[WHITE][0]),
                             weights.ft_row(delta.sub_feat[WHITE][0]),
                             weights.ft_row(delta.sub_feat[WHITE][1]));
        acc_add_sub_sub_t<H>(src_b, dst_b,
                             weights.ft_row(delta.add_feat[BLACK][0]),
                             weights.ft_row(delta.sub_feat[BLACK][0]),
                             weights.ft_row(delta.sub_feat[BLACK][1]));
    } else if (delta.num_add == 2 && delta.num_sub == 2) {
        acc_add_add_sub_sub_t<H>(src_w, dst_w,
                                 weights.ft_row(delta.add_feat[WHITE][0]),
                                 weights.ft_row(delta.add_feat[WHITE][1]),
                                 weights.ft_row(delta.sub_feat[WHITE][0]),
                                 weights.ft_row(delta.sub_feat[WHITE][1]));
        acc_add_add_sub_sub_t<H>(src_b, dst_b,
                                 weights.ft_row(delta.add_feat[BLACK][0]),
                                 weights.ft_row(delta.add_feat[BLACK][1]),
                                 weights.ft_row(delta.sub_feat[BLACK][0]),
                                 weights.ft_row(delta.sub_feat[BLACK][1]));
    } else {
        std::memcpy(dst_w, src_w, static_cast<size_t>(H) * sizeof(int16_t));
        std::memcpy(dst_b, src_b, static_cast<size_t>(H) * sizeof(int16_t));
    }
}

template <int H>
void apply_persp_delta_flat_t(const NnueWeights& weights,
                              const int16_t* src, int16_t* dst,
                              const PerspDelta& delta) {
    if (delta.num_add == 1 && delta.num_sub == 1) {
        acc_add_sub_t<H>(src, dst,
                         weights.ft_row(delta.add_feat[0]),
                         weights.ft_row(delta.sub_feat[0]));
    } else if (delta.num_add == 1 && delta.num_sub == 2) {
        acc_add_sub_sub_t<H>(src, dst,
                             weights.ft_row(delta.add_feat[0]),
                             weights.ft_row(delta.sub_feat[0]),
                             weights.ft_row(delta.sub_feat[1]));
    } else if (delta.num_add == 2 && delta.num_sub == 2) {
        acc_add_add_sub_sub_t<H>(src, dst,
                                 weights.ft_row(delta.add_feat[0]),
                                 weights.ft_row(delta.add_feat[1]),
                                 weights.ft_row(delta.sub_feat[0]),
                                 weights.ft_row(delta.sub_feat[1]));
    } else {
        std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(int16_t));
    }
}

inline void apply_persp_delta_flat(const NnueWeights& weights,
                                   const int16_t* src, int16_t* dst,
                                   const PerspDelta& delta) {
    if (weights.hidden_size == 128) {
        apply_persp_delta_flat_t<128>(weights, src, dst, delta);
    } else if (weights.hidden_size == 256) {
        apply_persp_delta_flat_t<256>(weights, src, dst, delta);
    } else {
        apply_persp_delta_flat_t<512>(weights, src, dst, delta);
    }
}

void refresh_flat(const NnueWeights& weights, const Position& pos, int16_t* dst_w, int16_t* dst_b) {
    const int H = weights.hidden_size;
    std::memcpy(dst_w, weights.ft_biases, static_cast<size_t>(H) * sizeof(int16_t));
    std::memcpy(dst_b, weights.ft_biases, static_cast<size_t>(H) * sizeof(int16_t));

    const Square wk = pos.king_sq(WHITE);
    const Square bk = pos.king_sq(BLACK);
    const int kb_w = king_bucket(WHITE, wk, weights.king_buckets, weights.mirrored);
    const int mir_w = king_mirror_mask(WHITE, wk, weights.mirrored);
    const int kb_b = king_bucket(BLACK, bk, weights.king_buckets, weights.mirrored);
    const int mir_b = king_mirror_mask(BLACK, bk, weights.mirrored);

    Bitboard occ = pos.pieces();
    if (H == 128) {
        while (occ) {
            Square sq = bb::pop_lsb(occ);
            Piece p = pos.piece_on(sq);
            acc_add_inplace_t<128>(dst_w, weights.ft_row(feature_index_kb(WHITE, kb_w, mir_w, p, sq)));
            acc_add_inplace_t<128>(dst_b, weights.ft_row(feature_index_kb(BLACK, kb_b, mir_b, p, sq)));
        }
    } else if (H == 256) {
        while (occ) {
            Square sq = bb::pop_lsb(occ);
            Piece p = pos.piece_on(sq);
            acc_add_inplace_t<256>(dst_w, weights.ft_row(feature_index_kb(WHITE, kb_w, mir_w, p, sq)));
            acc_add_inplace_t<256>(dst_b, weights.ft_row(feature_index_kb(BLACK, kb_b, mir_b, p, sq)));
        }
    } else {
        while (occ) {
            Square sq = bb::pop_lsb(occ);
            Piece p = pos.piece_on(sq);
            acc_add_inplace_t<512>(dst_w, weights.ft_row(feature_index_kb(WHITE, kb_w, mir_w, p, sq)));
            acc_add_inplace_t<512>(dst_b, weights.ft_row(feature_index_kb(BLACK, kb_b, mir_b, p, sq)));
        }
    }
}

inline void apply_delta_flat(const NnueWeights& weights,
                             const int16_t* src_w, const int16_t* src_b,
                             int16_t* dst_w, int16_t* dst_b,
                             const NnueDelta& delta) {
    if (weights.hidden_size == 128) {
        apply_delta_flat_t<128>(weights, src_w, src_b, dst_w, dst_b, delta);
    } else if (weights.hidden_size == 256) {
        apply_delta_flat_t<256>(weights, src_w, src_b, dst_w, dst_b, delta);
    } else {
        apply_delta_flat_t<512>(weights, src_w, src_b, dst_w, dst_b, delta);
    }
}

inline int evaluate_flat(const NnueWeights& weights, const int16_t* acc_w, const int16_t* acc_b,
                         Color stm, int piece_count) {
    const int bucket = output_bucket(piece_count, weights.out_buckets);
    const int16_t* acc_us = (stm == WHITE) ? acc_w : acc_b;
    const int16_t* acc_them = (stm == WHITE) ? acc_b : acc_w;
    if (weights.hidden_size == 128) {
        return evaluate_simd_flat_t<128>(weights, acc_us, acc_them, bucket);
    }
    if (weights.hidden_size == 256) {
        return evaluate_simd_flat_t<256>(weights, acc_us, acc_them, bucket);
    }
    return evaluate_simd_flat_t<512>(weights, acc_us, acc_them, bucket);
}

} // namespace

const char* simd_backend_name() {
#if defined(__AVX2__)
    return "AVX2";
#elif defined(__SSE2__) || defined(_M_X64)
    return "SSE2";
#else
    return "SCALAR";
#endif
}

std::string find_default_eval_file(const std::string& argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> candidates;

    std::string exe_dir = executable_dir(argv0);
    static const char* NAMES[7] = {"vijo-neo-v6-gpu.vnnue", "vijo-neo-v6-8kb-res.vnnue", "vijo-neo-v5-kb-res.vnnue", "vijo-neo-v4-res.vnnue", "vijo-neo-v3-res.vnnue", "vijo-neo-v2.vnnue", "vijo-neo-v1.vnnue"};
    for (const char* name : NAMES) {
        if (!exe_dir.empty()) {
            fs::path ed(exe_dir);
            candidates.push_back(ed / ".." / "nets" / name);
            candidates.push_back(ed / "nets" / name);
            candidates.push_back(ed / ".." / "weights" / name);
            candidates.push_back(ed / "weights" / name);
            candidates.push_back(ed / "engines" / "uci-vijo-neo" / "nets" / name);
            candidates.push_back(ed / "engines" / "uci-vijo-neo" / "weights" / name);
        }
        candidates.push_back(fs::path("engines") / "uci-vijo-neo" / "nets" / name);
        candidates.push_back(fs::path("nets") / name);
        candidates.push_back(fs::path("engines") / "uci-vijo-neo" / "weights" / name);
        candidates.push_back(fs::path("weights") / name);
    }

    for (const auto& c : candidates) {
        if (fs::is_regular_file(c, ec) && !ec) {
            fs::path canon = fs::weakly_canonical(c, ec);
            return ec ? c.string() : canon.string();
        }
    }
    return {};
}

std::shared_ptr<const NnueWeights> load_weights(const std::string& path, std::string* error_out) {
    auto fail = [&](const std::string& msg) -> std::shared_ptr<const NnueWeights> {
        if (error_out) *error_out = msg;
        return nullptr;
    };

    if (path.empty()) return fail("empty path");

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return fail("cannot open file: " + path);

    std::streamsize sz = in.tellg();
    if (sz < static_cast<std::streamsize>(HEADER_BYTES_32)) return fail("file too small");
    size_t file_size = static_cast<size_t>(sz);

    std::vector<uint8_t> raw(file_size);
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(file_size))) {
        return fail("failed to read .vnnue payload");
    }

    if (std::memcmp(raw.data(), FORMAT_MAGIC_V3, 8) == 0) {
        if (file_size < HEADER_BYTES_48) return fail("truncated .vnnue v3-kb header");
        uint32_t version      = read_u32_le(raw.data() + 8);
        uint32_t input_size   = read_u32_le(raw.data() + 12);
        uint32_t king_buckets = read_u32_le(raw.data() + 16);
        uint32_t mirrored     = read_u32_le(raw.data() + 20);
        uint32_t hidden_size  = read_u32_le(raw.data() + 24);
        uint32_t out_buckets  = read_u32_le(raw.data() + 28);
        uint32_t qa           = read_u32_le(raw.data() + 32);
        uint32_t qb           = read_u32_le(raw.data() + 36);
        uint32_t eval_scale   = read_u32_le(raw.data() + 40);
        uint32_t flags        = read_u32_le(raw.data() + 44);

        if (version != FORMAT_VERSION_V3) return fail("unsupported .vnnue v3-kb version: " + std::to_string(version));
        if (input_size != static_cast<uint32_t>(INPUT_SIZE)) return fail("invalid input_size");
        if (king_buckets < 1u || king_buckets > static_cast<uint32_t>(MAX_KING_BUCKETS)) {
            return fail("invalid king_buckets: " + std::to_string(king_buckets));
        }
        if (mirrored > 1u) return fail("invalid mirrored flag");
        if (hidden_size != 128u && hidden_size != 256u && hidden_size != 512u) {
            return fail("invalid v3-kb hidden_size (expected 128, 256, or 512)");
        }
        if (out_buckets < 1u || out_buckets > static_cast<uint32_t>(MAX_OUT_BUCKETS)) return fail("invalid out_buckets");
        if (qa != static_cast<uint32_t>(QA)) return fail("invalid QA");
        if (qb != static_cast<uint32_t>(QB)) return fail("invalid QB");
        if (eval_scale == 0 || eval_scale > 4096) return fail("invalid eval_scale");
        if ((flags & ~FLAG_KNOWN_MASK) != 0u) return fail("unsupported .vnnue v3-kb flags: " + std::to_string(flags));

        const size_t expected_sz = HEADER_BYTES_48 + payload_bytes_v3(
            static_cast<int>(king_buckets), static_cast<int>(hidden_size), static_cast<int>(out_buckets));
        if (file_size != expected_sz) {
            return fail("unexpected .vnnue v3-kb file size: " + std::to_string(file_size) +
                        " (expected " + std::to_string(expected_sz) + ")");
        }

        auto weights = std::make_shared<NnueWeights>();
        const size_t ft_w_count = static_cast<size_t>(king_buckets) * static_cast<size_t>(INPUT_SIZE) * static_cast<size_t>(hidden_size);
        weights->alloc_ft_weights(ft_w_count);
        std::memset(weights->ft_biases, 0, sizeof(weights->ft_biases));
        std::memset(weights->out_weights, 0, sizeof(weights->out_weights));
        std::memset(weights->out_biases, 0, sizeof(weights->out_biases));
        weights->king_buckets = static_cast<int32_t>(king_buckets);
        weights->mirrored = (mirrored != 0u);
        weights->hidden_size = static_cast<int32_t>(hidden_size);
        weights->out_buckets = static_cast<int32_t>(out_buckets);
        weights->eval_scale = static_cast<int32_t>(eval_scale);
        weights->format_version = version;
        weights->flags = flags;
        weights->path = path;

        const uint8_t* ptr = raw.data() + HEADER_BYTES_48;
        for (size_t i = 0; i < ft_w_count; ++i) {
            weights->ft_weights[i] = read_i16_le(ptr);
            ptr += 2;
        }
        for (int i = 0; i < weights->hidden_size; ++i) {
            weights->ft_biases[i] = read_i16_le(ptr);
            ptr += 2;
        }
        for (int b = 0; b < weights->out_buckets; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < weights->hidden_size; ++i) {
                    int16_t w = read_i16_le(ptr);
                    ptr += 2;
                    weights->out_weights[b][p][i] = std::clamp<int16_t>(w, -127, 127);
                }
            }
        }
        for (int b = 0; b < weights->out_buckets; ++b) {
            weights->out_biases[b] = read_i16_le(ptr);
            ptr += 2;
        }
        return weights;
    }

    if (std::memcmp(raw.data(), FORMAT_MAGIC_V2, 8) == 0) {
        if (file_size < HEADER_BYTES_36) return fail("truncated .vnnue v2 header");
        uint32_t version     = read_u32_le(raw.data() + 8);
        uint32_t input_size  = read_u32_le(raw.data() + 12);
        uint32_t hidden_size = read_u32_le(raw.data() + 16);
        uint32_t out_buckets = read_u32_le(raw.data() + 20);
        uint32_t qa          = read_u32_le(raw.data() + 24);
        uint32_t qb          = read_u32_le(raw.data() + 28);
        uint32_t eval_scale  = read_u32_le(raw.data() + 32);

        if (version != FORMAT_VERSION_V2 && version != FORMAT_VERSION_V3) {
            return fail("unsupported .vnnue v2/v3 version: " + std::to_string(version));
        }
        if (input_size != static_cast<uint32_t>(INPUT_SIZE)) return fail("invalid input_size");
        if (hidden_size != 128u && hidden_size != 256u && hidden_size != 512u) {
            return fail("invalid v2/v3 hidden_size (expected 128, 256, or 512)");
        }
        if (out_buckets < 1u || out_buckets > static_cast<uint32_t>(MAX_OUT_BUCKETS)) return fail("invalid out_buckets");
        if (qa != static_cast<uint32_t>(QA)) return fail("invalid QA");
        if (qb != static_cast<uint32_t>(QB)) return fail("invalid QB");
        if (eval_scale == 0 || eval_scale > 4096) return fail("invalid eval_scale");

        const size_t payload_sz = payload_bytes_v2(static_cast<int>(hidden_size), static_cast<int>(out_buckets));
        const size_t expected_36 = HEADER_BYTES_36 + payload_sz;
        const size_t expected_40 = HEADER_BYTES_40 + payload_sz;
        size_t header_size = HEADER_BYTES_36;
        uint32_t flags = 0u;
        if (version == FORMAT_VERSION_V3) {
            if (file_size != expected_40) {
                return fail("unexpected .vnnue v3 file size: " + std::to_string(file_size) +
                            " (expected " + std::to_string(expected_40) + ")");
            }
            header_size = HEADER_BYTES_40;
            flags = read_u32_le(raw.data() + 36);
        } else if (file_size == expected_40) {
            header_size = HEADER_BYTES_40;
            flags = read_u32_le(raw.data() + 36);
        } else if (file_size != expected_36) {
            return fail("unexpected .vnnue v2 file size: " + std::to_string(file_size) +
                        " (expected " + std::to_string(expected_36) + ")");
        }
        if ((flags & ~FLAG_RESIDUAL) != 0u) {
            return fail("unsupported .vnnue flags: " + std::to_string(flags));
        }

        auto weights = std::make_shared<NnueWeights>();
        const size_t ft_w_count = static_cast<size_t>(INPUT_SIZE) * static_cast<size_t>(hidden_size);
        weights->alloc_ft_weights(ft_w_count);
        std::memset(weights->ft_biases, 0, sizeof(weights->ft_biases));
        std::memset(weights->out_weights, 0, sizeof(weights->out_weights));
        std::memset(weights->out_biases, 0, sizeof(weights->out_biases));
        weights->hidden_size = static_cast<int32_t>(hidden_size);
        weights->out_buckets = static_cast<int32_t>(out_buckets);
        weights->eval_scale = static_cast<int32_t>(eval_scale);
        weights->format_version = version;
        weights->flags = flags;
        weights->path = path;

        const uint8_t* ptr = raw.data() + header_size;
        for (size_t i = 0; i < ft_w_count; ++i) {
            weights->ft_weights[i] = read_i16_le(ptr);
            ptr += 2;
        }
        for (int i = 0; i < weights->hidden_size; ++i) {
            weights->ft_biases[i] = read_i16_le(ptr);
            ptr += 2;
        }
        for (int b = 0; b < weights->out_buckets; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < weights->hidden_size; ++i) {
                    int16_t w = read_i16_le(ptr);
                    ptr += 2;
                    weights->out_weights[b][p][i] = std::clamp<int16_t>(w, -127, 127);
                }
            }
        }
        for (int b = 0; b < weights->out_buckets; ++b) {
            weights->out_biases[b] = read_i16_le(ptr);
            ptr += 2;
        }
        return weights;
    }

    if (std::memcmp(raw.data(), FORMAT_MAGIC, 8) != 0) {
        return fail("invalid .vnnue magic");
    }

    if (file_size != FILE_BYTES_V1_32 && file_size != FILE_BYTES_V1_36) {
        return fail("unexpected .vnnue file size: " + std::to_string(file_size) +
                    " (expected " + std::to_string(FILE_BYTES_V1_32) +
                    " or " + std::to_string(FILE_BYTES_V1_36) + ")");
    }

    size_t header_size = (file_size == FILE_BYTES_V1_36) ? HEADER_BYTES_36 : HEADER_BYTES_32;

    uint32_t version     = read_u32_le(raw.data() + 8);
    uint32_t input_size  = read_u32_le(raw.data() + 12);
    uint32_t hidden_size = read_u32_le(raw.data() + 16);
    uint32_t qa          = read_u32_le(raw.data() + 20);
    uint32_t qb          = read_u32_le(raw.data() + 24);
    uint32_t eval_scale  = read_u32_le(raw.data() + 28);

    if (version != FORMAT_VERSION) return fail("unsupported .vnnue version: " + std::to_string(version));
    if (input_size != static_cast<uint32_t>(INPUT_SIZE)) return fail("invalid input_size");
    if (hidden_size != static_cast<uint32_t>(HIDDEN_SIZE)) return fail("invalid hidden_size");
    if (qa != static_cast<uint32_t>(QA)) return fail("invalid QA");
    if (qb != static_cast<uint32_t>(QB)) return fail("invalid QB");
    if (eval_scale == 0 || eval_scale > 4096) return fail("invalid eval_scale");

    auto weights = std::make_shared<NnueWeights>();
    constexpr size_t FT_W_COUNT = static_cast<size_t>(INPUT_SIZE) * HIDDEN_SIZE;
    weights->alloc_ft_weights(FT_W_COUNT);
    weights->hidden_size = HIDDEN_SIZE;
    weights->out_buckets = 1;
    weights->eval_scale = static_cast<int32_t>(eval_scale);
    weights->format_version = FORMAT_VERSION;
    weights->path = path;

    const uint8_t* ptr = raw.data() + header_size;

    for (size_t i = 0; i < FT_W_COUNT; ++i) {
        weights->ft_weights[i] = read_i16_le(ptr);
        ptr += 2;
    }

    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        weights->ft_biases[i] = read_i16_le(ptr);
        ptr += 2;
    }

    // Clamp out_weights defensively to [-127, 127] so v * w fits strictly in int16_t
    for (int p = 0; p < 2; ++p) {
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            int16_t w = read_i16_le(ptr);
            ptr += 2;
            weights->out_weights[0][p][i] = std::clamp<int16_t>(w, -127, 127);
        }
    }

    weights->out_biases[0] = read_i16_le(ptr);
    return weights;
}

void refresh(const NnueWeights& weights, const Position& pos, NnueAccumulator& acc) {
    refresh_flat(weights, pos, acc.values[WHITE], acc.values[BLACK]);
}

void apply_delta(const NnueWeights& weights, const NnueAccumulator& src,
                 NnueAccumulator& dst, const NnueDelta& delta) {
    apply_delta_flat(weights, src.values[WHITE], src.values[BLACK],
                     dst.values[WHITE], dst.values[BLACK], delta);
}

void apply_move(const NnueWeights& weights, const Position& pos_before, Move m,
                const NnueAccumulator& src, NnueAccumulator& dst) {
    NnueDelta d = make_delta(pos_before, m);
    apply_delta(weights, src, dst, d);
}

void NnueAccStack::invalidate_finny() {
    finny_weights_id_ = 0;
    for (int c = 0; c < COLOR_NB; ++c) {
        for (int kb = 0; kb < MAX_KING_BUCKETS; ++kb) {
            finny_[c][kb][0].valid = false;
            finny_[c][kb][1].valid = false;
        }
    }
}

void NnueAccStack::refresh_persp_finny(const NnueWeights& weights, const Position& pos,
                                       Color persp, int kb, int mir, int16_t* dst) {
    if (finny_weights_id_ != weights.id) {
        invalidate_finny();
        finny_weights_id_ = weights.id;
    }

    const int mir_idx = (mir != 0) ? 1 : 0;
    FinnyEntry& fe = finny_[static_cast<int>(persp)][kb][mir_idx];
    const int H = weights.hidden_size;

    if (!fe.valid) {
        std::memcpy(fe.acc, weights.ft_biases, static_cast<size_t>(H) * sizeof(int16_t));
        fe.by_color[WHITE] = 0;
        fe.by_color[BLACK] = 0;
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) fe.by_type[pt] = 0;
        fe.valid = true;
    }

    uint16_t add_feats[32];
    uint16_t sub_feats[32];
    int n_add = 0;
    int n_sub = 0;

    for (int pci = 0; pci < COLOR_NB; ++pci) {
        const Color pc = static_cast<Color>(pci);
        for (int pti = PAWN; pti <= KING; ++pti) {
            const PieceType pt = static_cast<PieceType>(pti);
            const Bitboard prev = fe.by_color[pci] & fe.by_type[pti];
            const Bitboard curr = pos.pieces(pc, pt);
            if (prev == curr) continue;
            Bitboard removed = prev & ~curr;
            Bitboard added   = curr & ~prev;
            const Piece piece = make_piece(pc, pt);
            while (removed) {
                Square sq = bb::pop_lsb(removed);
                sub_feats[n_sub++] = static_cast<uint16_t>(feature_index_kb(persp, kb, mir, piece, sq));
            }
            while (added) {
                Square sq = bb::pop_lsb(added);
                add_feats[n_add++] = static_cast<uint16_t>(feature_index_kb(persp, kb, mir, piece, sq));
            }
        }
    }

    if (n_add > 0 || n_sub > 0) {
        if (H == 128) {
            apply_finny_lists_t<128>(weights, fe.acc, add_feats, n_add, sub_feats, n_sub);
        } else if (H == 256) {
            apply_finny_lists_t<256>(weights, fe.acc, add_feats, n_add, sub_feats, n_sub);
        } else {
            apply_finny_lists_t<512>(weights, fe.acc, add_feats, n_add, sub_feats, n_sub);
        }
        fe.by_color[WHITE] = pos.pieces(WHITE);
        fe.by_color[BLACK] = pos.pieces(BLACK);
        for (int pt = PAWN; pt <= KING; ++pt) {
            fe.by_type[pt] = pos.pieces(static_cast<PieceType>(pt));
        }
    }

    std::memcpy(dst, fe.acc, static_cast<size_t>(H) * sizeof(int16_t));
}

void NnueAccStack::reset(const NnueWeights& weights, const Position& root_pos) {
    stride_ = weights.hidden_size;
    const Square wk = root_pos.king_sq(WHITE);
    const Square bk = root_pos.king_sq(BLACK);
    ksq_[0][WHITE] = static_cast<uint8_t>(wk);
    ksq_[0][BLACK] = static_cast<uint8_t>(bk);
    slot_[0][WHITE] = 0;
    slot_[0][BLACK] = 0;
    recs_[0] = {};
    has_delta_[0] = 0;
    computed_[0][WHITE] = 1;
    computed_[0][BLACK] = 1;

    const int kb_w = king_bucket(WHITE, wk, weights.king_buckets, weights.mirrored);
    const int mir_w = king_mirror_mask(WHITE, wk, weights.mirrored);
    const int kb_b = king_bucket(BLACK, bk, weights.king_buckets, weights.mirrored);
    const int mir_b = king_mirror_mask(BLACK, bk, weights.mirrored);
    refresh_persp_finny(weights, root_pos, WHITE, kb_w, mir_w, slot_ptr(0, WHITE));
    refresh_persp_finny(weights, root_pos, BLACK, kb_b, mir_b, slot_ptr(0, BLACK));

    std::memset(computed_ + 1, 0, static_cast<size_t>(STACK_SIZE - 1) * sizeof(computed_[0]));
}

void NnueAccStack::ensure_computed_ptrs(const NnueWeights& weights, const Position& pos, int ply,
                                        const int16_t*& out_w, const int16_t*& out_b) {
    const bool kb_mode = weights.is_king_bucketed();

    for (int ci = 0; ci < COLOR_NB; ++ci) {
        const Color c = static_cast<Color>(ci);
        if (computed_[ply][ci]) continue;

        const Square target_ksq = static_cast<Square>(ksq_[ply][ci]);
        const int target_kb = kb_mode ? king_bucket(c, target_ksq, weights.king_buckets, weights.mirrored) : 0;
        const int target_mir = kb_mode ? king_mirror_mask(c, target_ksq, weights.mirrored) : 0;

        bool need_refresh = false;
        int base = ply;
        while (base > 0 && !computed_[base][ci]) {
            if (kb_mode) {
                if (has_delta_[base]) {
                    need_refresh = true;
                    break;
                }
                Square prev_ksq = static_cast<Square>(ksq_[base - 1][ci]);
                if (prev_ksq != target_ksq) {
                    if (king_bucket(c, prev_ksq, weights.king_buckets, weights.mirrored) != target_kb ||
                        king_mirror_mask(c, prev_ksq, weights.mirrored) != target_mir) {
                        need_refresh = true;
                        break;
                    }
                }
            }
            --base;
        }

        if (need_refresh) {
            slot_[ply][ci] = static_cast<uint8_t>(ply);
            refresh_persp_finny(weights, pos, c, target_kb, target_mir, slot_ptr(ply, c));
            computed_[ply][ci] = 1;
            // Back-propagate refreshed accumulator up to the crossing ply `base` so all siblings
            // in this subtree reuse it incrementally instead of re-refreshing from scratch!
            for (int p = ply; p > base; --p) {
                if (has_delta_[p]) break;
                int cur_slot = slot_[p][ci];
                if (recs_[p].move == MOVE_NONE) {
                    slot_[p - 1][ci] = static_cast<uint8_t>(p - 1);
                    std::memcpy(slot_ptr(p - 1, c), slot_ptr(cur_slot, c),
                                static_cast<size_t>(weights.hidden_size) * sizeof(int16_t));
                } else {
                    PerspDelta pd = decode_move_rec_persp(recs_[p], c, target_kb, target_mir);
                    PerspDelta inv{};
                    inv.num_add = pd.num_sub;
                    inv.num_sub = pd.num_add;
                    for (uint8_t k = 0; k < pd.num_sub; ++k) inv.add_feat[k] = pd.sub_feat[k];
                    for (uint8_t k = 0; k < pd.num_add; ++k) inv.sub_feat[k] = pd.add_feat[k];
                    // Note: for captures (num_sub=2, num_add=1), inv has num_add=2, num_sub=1;
                    // handle generic (num_add, num_sub) cleanly!
                    if (inv.num_add == 2 && inv.num_sub == 1) {
                        // src + add0 + add1 - sub0: do (src + add0 - sub0) then += add1
                        PerspDelta step1{};
                        step1.num_add = 1;
                        step1.num_sub = 1;
                        step1.add_feat[0] = inv.add_feat[0];
                        step1.sub_feat[0] = inv.sub_feat[0];
                        slot_[p - 1][ci] = static_cast<uint8_t>(p - 1);
                        int16_t* dst = slot_ptr(p - 1, c);
                        apply_persp_delta_flat(weights, slot_ptr(cur_slot, c), dst, step1);
                        if (weights.hidden_size == 128) acc_add_inplace_t<128>(dst, weights.ft_row(inv.add_feat[1]));
                        else if (weights.hidden_size == 256) acc_add_inplace_t<256>(dst, weights.ft_row(inv.add_feat[1]));
                        else acc_add_inplace_t<512>(dst, weights.ft_row(inv.add_feat[1]));
                    } else {
                        slot_[p - 1][ci] = static_cast<uint8_t>(p - 1);
                        apply_persp_delta_flat(weights, slot_ptr(cur_slot, c), slot_ptr(p - 1, c), inv);
                    }
                }
                computed_[p - 1][ci] = 1;
            }
        } else {
            for (int p = base + 1; p <= ply; ++p) {
                int prev_slot = slot_[p - 1][ci];
                if (has_delta_[p]) {
                    const NnueDelta& d = deltas_[p];
                    if (d.num_add == 0 && d.num_sub == 0) {
                        slot_[p][ci] = static_cast<uint8_t>(prev_slot);
                    } else {
                        PerspDelta pd{};
                        pd.num_add = d.num_add;
                        pd.num_sub = d.num_sub;
                        for (uint8_t k = 0; k < d.num_add; ++k) pd.add_feat[k] = d.add_feat[ci][k];
                        for (uint8_t k = 0; k < d.num_sub; ++k) pd.sub_feat[k] = d.sub_feat[ci][k];
                        slot_[p][ci] = static_cast<uint8_t>(p);
                        apply_persp_delta_flat(weights, slot_ptr(prev_slot, c), slot_ptr(p, c), pd);
                    }
                } else if (recs_[p].move == MOVE_NONE) {
                    // Zero-copy null move aliasing!
                    slot_[p][ci] = static_cast<uint8_t>(prev_slot);
                } else {
                    slot_[p][ci] = static_cast<uint8_t>(p);
                    PerspDelta pd = decode_move_rec_persp(recs_[p], c, target_kb, target_mir);
                    apply_persp_delta_flat(weights, slot_ptr(prev_slot, c), slot_ptr(p, c), pd);
                }
                computed_[p][ci] = 1;
            }
        }
    }

    out_w = slot_ptr(slot_[ply][WHITE], WHITE);
    out_b = slot_ptr(slot_[ply][BLACK], BLACK);
}

int NnueAccStack::evaluate_ply(const NnueWeights& weights, const Position& pos, int ply) {
    const int16_t* acc_w = nullptr;
    const int16_t* acc_b = nullptr;
    ensure_computed_ptrs(weights, pos, ply, acc_w, acc_b);
    return evaluate_flat(weights, acc_w, acc_b, pos.side_to_move(), bb::popcount(pos.pieces()));
}

void NnueAccStack::materialize_to(const NnueWeights& weights, const Position& pos, int ply, NnueAccumulator& out) {
    const int16_t* acc_w = nullptr;
    const int16_t* acc_b = nullptr;
    ensure_computed_ptrs(weights, pos, ply, acc_w, acc_b);
    const size_t bytes = static_cast<size_t>(weights.hidden_size) * sizeof(int16_t);
    std::memcpy(out.values[WHITE], acc_w, bytes);
    std::memcpy(out.values[BLACK], acc_b, bytes);
}

int evaluate_scalar(const NnueWeights& weights, const NnueAccumulator& acc, Color stm, int piece_count) {
    const int bucket = output_bucket(piece_count, weights.out_buckets);
    const int H = weights.hidden_size;
    const int16_t* acc_us = acc.values[stm];
    const int16_t* acc_them = acc.values[~stm];
    const int16_t* w_us = weights.out_weights[bucket][0];
    const int16_t* w_them = weights.out_weights[bucket][1];

    int64_t sum_us = 0;
    int64_t sum_them = 0;
    for (int i = 0; i < H; ++i) {
        int32_t vu = std::clamp<int32_t>(acc_us[i], 0, QA);
        int32_t vt = std::clamp<int32_t>(acc_them[i], 0, QA);
        sum_us += static_cast<int64_t>(vu * vu) * static_cast<int64_t>(w_us[i]);
        sum_them += static_cast<int64_t>(vt * vt) * static_cast<int64_t>(w_them[i]);
    }

    int64_t total = sum_us + sum_them + static_cast<int64_t>(weights.out_biases[bucket]) * QA;
    return static_cast<int>((total * weights.eval_scale) / (static_cast<int64_t>(QA) * QA * QB));
}

int evaluate(const NnueWeights& weights, const NnueAccumulator& acc, Color stm, int piece_count) {
    return evaluate_flat(weights, acc.values[WHITE], acc.values[BLACK], stm, piece_count);
}

bool write_synthetic_vnnue(const std::string& path, bool include_reserved_field, uint64_t seed) {
    size_t header_size = include_reserved_field ? HEADER_BYTES_36 : HEADER_BYTES_32;
    std::vector<uint8_t> buf(header_size + PAYLOAD_BYTES, 0);

    std::memcpy(buf.data(), FORMAT_MAGIC, 8);
    write_u32_le(buf.data() + 8, FORMAT_VERSION);
    write_u32_le(buf.data() + 12, INPUT_SIZE);
    write_u32_le(buf.data() + 16, HIDDEN_SIZE);
    write_u32_le(buf.data() + 20, QA);
    write_u32_le(buf.data() + 24, QB);
    write_u32_le(buf.data() + 28, EVAL_SCALE);
    if (include_reserved_field) {
        write_u32_le(buf.data() + 32, 0);
    }

    uint64_t rng = seed;
    uint8_t* ptr = buf.data() + header_size;

    constexpr size_t FT_W_COUNT = static_cast<size_t>(INPUT_SIZE) * HIDDEN_SIZE;
    for (size_t i = 0; i < FT_W_COUNT; ++i) {
        int16_t w = static_cast<int16_t>(static_cast<int>(splitmix64(rng) % 193ULL) - 96);
        write_i16_le(ptr, w);
        ptr += 2;
    }

    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int16_t b = static_cast<int16_t>(static_cast<int>(splitmix64(rng) % 129ULL) - 32);
        write_i16_le(ptr, b);
        ptr += 2;
    }

    for (int p = 0; p < 2; ++p) {
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            int16_t w = static_cast<int16_t>(static_cast<int>(splitmix64(rng) % 255ULL) - 127);
            write_i16_le(ptr, w);
            ptr += 2;
        }
    }

    int16_t out_bias = static_cast<int16_t>(static_cast<int>(splitmix64(rng) % 101ULL) - 50);
    write_i16_le(ptr, out_bias);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return static_cast<bool>(out);
}

ParityReport run_parity_check(const std::shared_ptr<const NnueWeights>& weights_opt, int target_plies) {
    ParityReport rep;
    rep.backend = simd_backend_name();

    std::shared_ptr<const NnueWeights> weights = weights_opt;
    if (!weights) {
        auto synthetic = std::make_shared<NnueWeights>();
        synthetic->king_buckets = KING_BUCKETS_V3;
        synthetic->mirrored = true;
        synthetic->hidden_size = HIDDEN_SIZE_V2;
        synthetic->out_buckets = OUT_BUCKETS_V2;
        synthetic->eval_scale = EVAL_SCALE;
        synthetic->format_version = FORMAT_VERSION_V3;
        synthetic->flags = FLAG_RESIDUAL | FLAG_WDL_TRAINED;
        uint64_t rng = 0x56494A4F3033ULL;
        const size_t ft_cnt = static_cast<size_t>(KING_BUCKETS_V3) * INPUT_SIZE * HIDDEN_SIZE_V2;
        synthetic->alloc_ft_weights(ft_cnt);
        for (size_t i = 0; i < ft_cnt; ++i) {
            synthetic->ft_weights[i] = static_cast<int16_t>(static_cast<int>(splitmix64(rng) % 193ULL) - 96);
        }
        for (int i = 0; i < HIDDEN_SIZE_V2; ++i) {
            synthetic->ft_biases[i] = static_cast<int16_t>(static_cast<int>(splitmix64(rng) % 129ULL) - 32);
        }
        for (int b = 0; b < OUT_BUCKETS_V2; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < HIDDEN_SIZE_V2; ++i) {
                    synthetic->out_weights[b][p][i] = static_cast<int16_t>(static_cast<int>(splitmix64(rng) % 255ULL) - 127);
                }
            }
            synthetic->out_biases[b] = static_cast<int16_t>(static_cast<int>(splitmix64(rng) % 101ULL) - 50);
        }
        weights = synthetic;
    }

    const int H = weights->hidden_size;

    static const char* TEST_FENS[] = {
        Position::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "4k3/1P4P1/8/3pP3/8/8/1p4p1/R3K2R w KQ d6 0 1"
    };

    auto stack = std::make_unique<NnueAccStack>();
    NnueAccumulator ref_acc{};
    uint64_t rng = 0x123456789ABCDEF0ULL;
    bool hash_ok = true;

    int fen_idx = 0;
    while (rep.plies_checked < target_plies) {
        Position pos;
        pos.set_fen(TEST_FENS[fen_idx % (sizeof(TEST_FENS) / sizeof(TEST_FENS[0]))]);
        ++fen_idx;

        stack->reset(*weights, pos);

        int ply = 0;
        int max_walk = std::min(80, MAX_PLY - 4);
        while (ply < max_walk && rep.plies_checked < target_plies) {
            if (pos.minor_hash() != pos.compute_minor_hash_scratch() ||
                pos.major_hash() != pos.compute_major_hash_scratch()) {
                hash_ok = false;
            }
            NnueAccumulator inc_acc{};
            stack->materialize_to(*weights, pos, ply, inc_acc);
            refresh(*weights, pos, ref_acc);

            for (int c = 0; c < COLOR_NB; ++c) {
                for (int i = 0; i < H; ++i) {
                    int diff = std::abs(static_cast<int>(inc_acc.values[c][i]) - static_cast<int>(ref_acc.values[c][i]));
                    if (diff > rep.max_acc_diff) rep.max_acc_diff = diff;
                }
            }

            const int pc = bb::popcount(pos.pieces());
            int cp_simd = stack->evaluate_ply(*weights, pos, ply);
            int cp_scalar = evaluate_scalar(*weights, ref_acc, pos.side_to_move(), pc);
            int cp_diff = std::abs(cp_simd - cp_scalar);
            if (cp_diff > rep.max_cp_diff) rep.max_cp_diff = cp_diff;

            ++rep.plies_checked;

            if (!pos.in_check() && ply + 1 < max_walk && (rep.plies_checked % 17 == 0)) {
                stack->push_null(ply + 1);
                pos.make_null_move();
                if (pos.minor_hash() != pos.compute_minor_hash_scratch() ||
                    pos.major_hash() != pos.compute_major_hash_scratch()) {
                    hash_ok = false;
                }
                NnueAccumulator null_acc{};
                stack->materialize_to(*weights, pos, ply + 1, null_acc);
                refresh(*weights, pos, ref_acc);
                for (int c = 0; c < COLOR_NB; ++c) {
                    for (int i = 0; i < H; ++i) {
                        int diff = std::abs(static_cast<int>(null_acc.values[c][i]) - static_cast<int>(ref_acc.values[c][i]));
                        if (diff > rep.max_acc_diff) rep.max_acc_diff = diff;
                    }
                }
                const int npc = bb::popcount(pos.pieces());
                int null_simd = stack->evaluate_ply(*weights, pos, ply + 1);
                int null_scalar = evaluate_scalar(*weights, ref_acc, pos.side_to_move(), npc);
                int ndiff = std::abs(null_simd - null_scalar);
                if (ndiff > rep.max_cp_diff) rep.max_cp_diff = ndiff;
                pos.unmake_null_move();
                if (pos.minor_hash() != pos.compute_minor_hash_scratch() ||
                    pos.major_hash() != pos.compute_major_hash_scratch()) {
                    hash_ok = false;
                }
                ++rep.null_moves_checked;
            }

            MoveList list;
            movegen::generate_legal(pos, list);
            if (list.count == 0 || pos.is_fifty_move_draw() || pos.is_insufficient_material()) {
                break;
            }

            Move chosen = list.moves[splitmix64(rng) % static_cast<uint64_t>(list.count)];
            uint64_t rsel = splitmix64(rng) & 7ULL;
            if (rsel == 0ULL) {
                for (int i = 0; i < list.count; ++i) {
                    Move m = list.moves[i];
                    if (is_castle(m) || is_ep(m) || is_promotion(m)) {
                        chosen = m;
                        break;
                    }
                }
            } else if (rsel == 1ULL) {
                // Stress-test king moves across mirror and bucket boundaries
                for (int i = 0; i < list.count; ++i) {
                    Move m = list.moves[i];
                    if (piece_type(pos.piece_on(move_from(m))) == KING) {
                        chosen = m;
                        break;
                    }
                }
            }

            stack->push_move(ply + 1, chosen, pos.piece_on(move_from(chosen)), pos.piece_on(move_to(chosen)));
            pos.make_move(chosen);
            ++ply;

            if (ply < max_walk - 1 && (splitmix64(rng) & 3ULL) == 0) {
                MoveList list2;
                movegen::generate_legal(pos, list2);
                if (list2.count > 0) {
                    Move chosen2 = list2.moves[splitmix64(rng) % static_cast<uint64_t>(list2.count)];
                    stack->push_move(ply + 1, chosen2, pos.piece_on(move_from(chosen2)), pos.piece_on(move_to(chosen2)));
                    pos.make_move(chosen2);
                    ++ply;
                }
            }
        }
    }

    rep.passed = (rep.plies_checked >= target_plies && rep.max_acc_diff == 0 && rep.max_cp_diff == 0 && hash_ok);
    return rep;
}

} // namespace vijo::nnue
