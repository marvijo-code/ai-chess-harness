#include "transformer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace vijo::tf {

namespace {

constexpr char VTF_MAGIC[8] = {'V', 'I', 'J', 'O', 'T', 'F', '0', '1'};
constexpr uint32_t VTF_VERSION = 1;
constexpr size_t VTF_HEADER_SIZE = 64;

inline float silu_f(float x) {
    float xc = std::clamp(x, -40.0f, 40.0f);
    return x / (1.0f + std::exp(-xc));
}

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

// Accurate AVX2 expf(x) (Cody-Waite range reduction + degree-6 polynomial, < 2e-7 rel error).
inline __m256 exp256_ps(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2ef), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    __m256 pow2n = _mm256_castsi256_ps(emm0);
    return _mm256_mul_ps(p, pow2n);
}

inline void silu_add_inplace_avx2(float* x, const float* add, int n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 lo = _mm256_set1_ps(-40.0f);
    const __m256 hi = _mm256_set1_ps(40.0f);
    const __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(add + i));
        __m256 vc = _mm256_min_ps(_mm256_max_ps(v, lo), hi);
        __m256 neg = _mm256_sub_ps(zero, vc);
        __m256 denom = _mm256_add_ps(one, exp256_ps(neg));
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, denom));
    }
    for (; i < n; ++i) x[i] = silu_f(x[i] + add[i]);
}

inline void swiglu_inplace_avx2(float* gate, const float* up, int n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 lo = _mm256_set1_ps(-40.0f);
    const __m256 hi = _mm256_set1_ps(40.0f);
    const __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 gc = _mm256_min_ps(_mm256_max_ps(g, lo), hi);
        __m256 denom = _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(zero, gc)));
        __m256 s = _mm256_div_ps(g, denom);
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(s, u));
    }
    for (; i < n; ++i) gate[i] = silu_f(gate[i]) * up[i];
}

inline void add_inplace_avx2(float* dst, const float* src, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}
#endif

inline void softmax_inplace(float* v, int n) {
#if defined(__AVX2__)
    if (n >= 16) {
        __m256 vmax = _mm256_loadu_ps(v);
        int i = 8;
        for (; i + 8 <= n; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(v + i));
        }
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 m4 = _mm_max_ps(lo, hi);
        __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        float max_v = _mm_cvtss_f32(m1);
        for (; i < n; ++i) {
            if (v[i] > max_v) max_v = v[i];
        }

        __m256 vmv = _mm256_set1_ps(max_v);
        __m256 vsum = _mm256_setzero_ps();
        i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(v + i), vmv));
            _mm256_storeu_ps(v + i, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float sum = hsum256_ps(vsum);
        for (; i < n; ++i) {
            float e = std::exp(v[i] - max_v);
            v[i] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        __m256 vinv = _mm256_set1_ps(inv);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vinv));
        }
        for (; i < n; ++i) v[i] *= inv;
        return;
    }
#endif
    float max_v = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > max_v) max_v = v[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = std::exp(v[i] - max_v);
        v[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) {
        v[i] *= inv;
    }
}

void rmsnorm_tokens(const float* x, const float* w, float* out, int n_tokens, int dim) {
    for (int t = 0; t < n_tokens; ++t) {
        const float* xr = x + static_cast<size_t>(t) * dim;
        float* yr = out + static_cast<size_t>(t) * dim;
        float ss = 0.0f;
#if defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= dim; i += 16) {
            __m256 vx0 = _mm256_loadu_ps(xr + i);
            __m256 vx1 = _mm256_loadu_ps(xr + i + 8);
            acc0 = _mm256_fmadd_ps(vx0, vx0, acc0);
            acc1 = _mm256_fmadd_ps(vx1, vx1, acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        for (; i + 8 <= dim; i += 8) {
            __m256 vx = _mm256_loadu_ps(xr + i);
            acc0 = _mm256_fmadd_ps(vx, vx, acc0);
        }
        ss = hsum256_ps(acc0);
        for (; i < dim; ++i) ss += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + RMS_EPS);
        __m256 vinv = _mm256_set1_ps(inv);
        i = 0;
        for (; i + 8 <= dim; i += 8) {
            __m256 vx = _mm256_loadu_ps(xr + i);
            __m256 vw = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(yr + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        for (; i < dim; ++i) yr[i] = (xr[i] * inv) * w[i];
#else
        for (int i = 0; i < dim; ++i) ss += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + RMS_EPS);
        for (int i = 0; i < dim; ++i) yr[i] = (xr[i] * inv) * w[i];
#endif
    }
}

inline float dot_f32(const float* a, const float* b, int n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

#if defined(__AVX2__)
inline void store_panel_row(float* y_row, int r, int out_dim, bool full_panel, __m256 c0, __m256 c1) {
    if (full_panel) {
        _mm256_storeu_ps(y_row + r, c0);
        _mm256_storeu_ps(y_row + r + 8, c1);
    } else {
        alignas(32) float tmp[16];
        _mm256_store_ps(tmp, c0);
        _mm256_store_ps(tmp + 8, c1);
        const int rem = out_dim - r;
        std::memcpy(y_row + r, tmp, static_cast<size_t>(rem) * sizeof(float));
    }
}
#endif

// y[n_tokens, out_dim] = x[n_tokens, in_dim] @ W_pre_scaled[out_dim, in_dim]^T + bias
void linear_int8(const float* __restrict__ x, const QuantLinear& ql, float* __restrict__ y, int n_tokens) {
    const int out_dim = ql.out_dim;
    const int in_dim = ql.in_dim;
    const float* __restrict__ wp_all = ql.w_packed.data();
    const float* __restrict__ biases = ql.has_bias ? ql.bias_padded.data() : nullptr;

    if (!ql.packed_16) {
        // Small output layers (out_dim < 16: val_pool=1, pol_promo=3, val_fc2=3, mlh_fc2=1)
        for (int t = 0; t < n_tokens; ++t) {
            const float* xt = x + static_cast<size_t>(t) * in_dim;
            float* yt = y + static_cast<size_t>(t) * out_dim;
            for (int r = 0; r < out_dim; ++r) {
                const float* wr = wp_all + static_cast<size_t>(r) * in_dim;
                yt[r] = dot_f32(xt, wr, in_dim) + (biases ? biases[r] : 0.0f);
            }
        }
        return;
    }

#if defined(__AVX2__)
    const int n_panels = ql.out_padded / 16;

    // Register-blocked 6x16 AVX2 FMA GEMM with token-outer order:
    // 6 rows of X (6-18 KB) stay 100% resident in L1d across all output panels,
    // 15 YMM registers live (zero spills), single write to Y per panel.
    int t = 0;
    for (; t + 6 <= n_tokens; t += 6) {
        const float* __restrict__ x0 = x + static_cast<size_t>(t + 0) * in_dim;
        const float* __restrict__ x1 = x + static_cast<size_t>(t + 1) * in_dim;
        const float* __restrict__ x2 = x + static_cast<size_t>(t + 2) * in_dim;
        const float* __restrict__ x3 = x + static_cast<size_t>(t + 3) * in_dim;
        const float* __restrict__ x4 = x + static_cast<size_t>(t + 4) * in_dim;
        const float* __restrict__ x5 = x + static_cast<size_t>(t + 5) * in_dim;

        float* __restrict__ y0 = y + static_cast<size_t>(t + 0) * out_dim;
        float* __restrict__ y1 = y + static_cast<size_t>(t + 1) * out_dim;
        float* __restrict__ y2 = y + static_cast<size_t>(t + 2) * out_dim;
        float* __restrict__ y3 = y + static_cast<size_t>(t + 3) * out_dim;
        float* __restrict__ y4 = y + static_cast<size_t>(t + 4) * out_dim;
        float* __restrict__ y5 = y + static_cast<size_t>(t + 5) * out_dim;

        for (int nb = 0; nb < n_panels; ++nb) {
            const int r = nb * 16;
            const bool full_panel = (r + 16 <= out_dim);
            const float* __restrict__ wp = wp_all + static_cast<size_t>(nb) * static_cast<size_t>(in_dim) * 16ULL;

            __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
            if (biases) {
                __m256 b0 = _mm256_load_ps(biases + r);
                __m256 b1 = _mm256_load_ps(biases + r + 8);
                c00 = b0; c01 = b1;
                c10 = b0; c11 = b1;
                c20 = b0; c21 = b1;
                c30 = b0; c31 = b1;
                c40 = b0; c41 = b1;
                c50 = b0; c51 = b1;
            } else {
                c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
                c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
                c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
                c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
                c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
                c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
            }

            for (int k = 0; k < in_dim; ++k, wp += 16) {
                __m256 b0 = _mm256_load_ps(wp);
                __m256 b1 = _mm256_load_ps(wp + 8);
                __m256 a;
                a = _mm256_broadcast_ss(x0 + k); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
                a = _mm256_broadcast_ss(x1 + k); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
                a = _mm256_broadcast_ss(x2 + k); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
                a = _mm256_broadcast_ss(x3 + k); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
                a = _mm256_broadcast_ss(x4 + k); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
                a = _mm256_broadcast_ss(x5 + k); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
            }

            store_panel_row(y0, r, out_dim, full_panel, c00, c01);
            store_panel_row(y1, r, out_dim, full_panel, c10, c11);
            store_panel_row(y2, r, out_dim, full_panel, c20, c21);
            store_panel_row(y3, r, out_dim, full_panel, c30, c31);
            store_panel_row(y4, r, out_dim, full_panel, c40, c41);
            store_panel_row(y5, r, out_dim, full_panel, c50, c51);
        }
    }

    if (t + 4 <= n_tokens) {
        const float* __restrict__ x0 = x + static_cast<size_t>(t + 0) * in_dim;
        const float* __restrict__ x1 = x + static_cast<size_t>(t + 1) * in_dim;
        const float* __restrict__ x2 = x + static_cast<size_t>(t + 2) * in_dim;
        const float* __restrict__ x3 = x + static_cast<size_t>(t + 3) * in_dim;
        float* __restrict__ y0 = y + static_cast<size_t>(t + 0) * out_dim;
        float* __restrict__ y1 = y + static_cast<size_t>(t + 1) * out_dim;
        float* __restrict__ y2 = y + static_cast<size_t>(t + 2) * out_dim;
        float* __restrict__ y3 = y + static_cast<size_t>(t + 3) * out_dim;

        for (int nb = 0; nb < n_panels; ++nb) {
            const int r = nb * 16;
            const bool full_panel = (r + 16 <= out_dim);
            const float* __restrict__ wp = wp_all + static_cast<size_t>(nb) * static_cast<size_t>(in_dim) * 16ULL;

            __m256 c00, c01, c10, c11, c20, c21, c30, c31;
            if (biases) {
                __m256 b0 = _mm256_load_ps(biases + r);
                __m256 b1 = _mm256_load_ps(biases + r + 8);
                c00 = b0; c01 = b1;
                c10 = b0; c11 = b1;
                c20 = b0; c21 = b1;
                c30 = b0; c31 = b1;
            } else {
                c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
                c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
                c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
                c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
            }

            for (int k = 0; k < in_dim; ++k, wp += 16) {
                __m256 b0 = _mm256_load_ps(wp);
                __m256 b1 = _mm256_load_ps(wp + 8);
                __m256 a;
                a = _mm256_broadcast_ss(x0 + k); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
                a = _mm256_broadcast_ss(x1 + k); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
                a = _mm256_broadcast_ss(x2 + k); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
                a = _mm256_broadcast_ss(x3 + k); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
            }

            store_panel_row(y0, r, out_dim, full_panel, c00, c01);
            store_panel_row(y1, r, out_dim, full_panel, c10, c11);
            store_panel_row(y2, r, out_dim, full_panel, c20, c21);
            store_panel_row(y3, r, out_dim, full_panel, c30, c31);
        }
        t += 4;
    }

    if (t + 2 <= n_tokens) {
        const float* __restrict__ x0 = x + static_cast<size_t>(t + 0) * in_dim;
        const float* __restrict__ x1 = x + static_cast<size_t>(t + 1) * in_dim;
        float* __restrict__ y0 = y + static_cast<size_t>(t + 0) * out_dim;
        float* __restrict__ y1 = y + static_cast<size_t>(t + 1) * out_dim;

        for (int nb = 0; nb < n_panels; ++nb) {
            const int r = nb * 16;
            const bool full_panel = (r + 16 <= out_dim);
            const float* __restrict__ wp = wp_all + static_cast<size_t>(nb) * static_cast<size_t>(in_dim) * 16ULL;

            __m256 c00, c01, c10, c11;
            if (biases) {
                __m256 b0 = _mm256_load_ps(biases + r);
                __m256 b1 = _mm256_load_ps(biases + r + 8);
                c00 = b0; c01 = b1;
                c10 = b0; c11 = b1;
            } else {
                c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
                c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
            }

            for (int k = 0; k < in_dim; ++k, wp += 16) {
                __m256 b0 = _mm256_load_ps(wp);
                __m256 b1 = _mm256_load_ps(wp + 8);
                __m256 a0 = _mm256_broadcast_ss(x0 + k);
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                __m256 a1 = _mm256_broadcast_ss(x1 + k);
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
            }

            store_panel_row(y0, r, out_dim, full_panel, c00, c01);
            store_panel_row(y1, r, out_dim, full_panel, c10, c11);
        }
        t += 2;
    }

    for (; t < n_tokens; ++t) {
        const float* __restrict__ x0 = x + static_cast<size_t>(t) * in_dim;
        float* __restrict__ y0 = y + static_cast<size_t>(t) * out_dim;

        for (int nb = 0; nb < n_panels; ++nb) {
            const int r = nb * 16;
            const bool full_panel = (r + 16 <= out_dim);
            const float* __restrict__ wp = wp_all + static_cast<size_t>(nb) * static_cast<size_t>(in_dim) * 16ULL;

            __m256 c0 = biases ? _mm256_load_ps(biases + r) : _mm256_setzero_ps();
            __m256 c1 = biases ? _mm256_load_ps(biases + r + 8) : _mm256_setzero_ps();
            int k = 0;
            for (; k + 2 <= in_dim; k += 2, wp += 32) {
                __m256 a0 = _mm256_broadcast_ss(x0 + k);
                c0 = _mm256_fmadd_ps(a0, _mm256_load_ps(wp), c0);
                c1 = _mm256_fmadd_ps(a0, _mm256_load_ps(wp + 8), c1);
                __m256 a1 = _mm256_broadcast_ss(x0 + k + 1);
                c0 = _mm256_fmadd_ps(a1, _mm256_load_ps(wp + 16), c0);
                c1 = _mm256_fmadd_ps(a1, _mm256_load_ps(wp + 24), c1);
            }
            for (; k < in_dim; ++k, wp += 16) {
                __m256 a0 = _mm256_broadcast_ss(x0 + k);
                c0 = _mm256_fmadd_ps(a0, _mm256_load_ps(wp), c0);
                c1 = _mm256_fmadd_ps(a0, _mm256_load_ps(wp + 8), c1);
            }
            store_panel_row(y0, r, out_dim, full_panel, c0, c1);
        }
    }
#else
    const int n_panels = ql.out_padded / 16;
    for (int t = 0; t < n_tokens; ++t) {
        const float* xt = x + static_cast<size_t>(t) * in_dim;
        float* yt = y + static_cast<size_t>(t) * out_dim;
        for (int nb = 0; nb < n_panels; ++nb) {
            const int r = nb * 16;
            const int rem = std::min(16, out_dim - r);
            float acc[16];
            for (int j = 0; j < rem; ++j) acc[j] = biases ? biases[r + j] : 0.0f;
            const float* wp = wp_all + static_cast<size_t>(nb) * static_cast<size_t>(in_dim) * 16ULL;
            for (int k = 0; k < in_dim; ++k, wp += 16) {
                const float xv = xt[k];
                for (int j = 0; j < rem; ++j) acc[j] += xv * wp[j];
            }
            for (int j = 0; j < rem; ++j) yt[r + j] = acc[j];
        }
    }
#endif
}

bool read_bytes(const uint8_t* buf, size_t total, size_t& off, void* dst, size_t n) {
    if (off + n > total) return false;
    std::memcpy(dst, buf + off, n);
    off += n;
    return true;
}

bool read_f32_vec(const uint8_t* buf, size_t total, size_t& off, std::vector<float>& dst, size_t count) {
    dst.resize(count);
    return read_bytes(buf, total, off, dst.data(), count * sizeof(float));
}

bool read_qlinear(
    const uint8_t* buf,
    size_t total,
    size_t& off,
    QuantLinear& ql,
    int out_dim,
    int in_dim,
    bool has_bias
) {
    ql.out_dim = out_dim;
    ql.in_dim = in_dim;
    ql.has_bias = has_bias;
    const size_t q_count = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    std::vector<int8_t> raw_q(q_count);
    std::vector<float> raw_scale(static_cast<size_t>(out_dim));
    if (!read_bytes(buf, total, off, raw_q.data(), q_count)) return false;
    if (!read_bytes(buf, total, off, raw_scale.data(), static_cast<size_t>(out_dim) * sizeof(float))) return false;

    std::vector<float> raw_bias;
    if (has_bias) {
        if (!read_f32_vec(buf, total, off, raw_bias, static_cast<size_t>(out_dim))) return false;
    }

    if (out_dim >= 16) {
        ql.packed_16 = true;
        const int n_panels = (out_dim + 15) / 16;
        ql.out_padded = n_panels * 16;
        ql.w_packed.alloc(static_cast<size_t>(n_panels) * static_cast<size_t>(in_dim) * 16ULL);
        float* wp = ql.w_packed.data();
        for (int nb = 0; nb < n_panels; ++nb) {
            const int r0 = nb * 16;
            for (int k = 0; k < in_dim; ++k) {
                float* dst = wp + (static_cast<size_t>(nb) * static_cast<size_t>(in_dim) + static_cast<size_t>(k)) * 16ULL;
                for (int j = 0; j < 16; ++j) {
                    const int r = r0 + j;
                    if (r < out_dim) {
                        dst[j] = static_cast<float>(raw_q[static_cast<size_t>(r) * in_dim + k]) * raw_scale[static_cast<size_t>(r)];
                    } else {
                        dst[j] = 0.0f;
                    }
                }
            }
        }
        if (has_bias) {
            ql.bias_padded.alloc(static_cast<size_t>(ql.out_padded));
            std::memset(ql.bias_padded.data(), 0, static_cast<size_t>(ql.out_padded) * sizeof(float));
            std::memcpy(ql.bias_padded.data(), raw_bias.data(), static_cast<size_t>(out_dim) * sizeof(float));
        } else {
            ql.bias_padded.reset();
        }
    } else {
        ql.packed_16 = false;
        ql.out_padded = out_dim;
        ql.w_packed.alloc(q_count);
        float* wp = ql.w_packed.data();
        for (int r = 0; r < out_dim; ++r) {
            const float sc = raw_scale[static_cast<size_t>(r)];
            const int8_t* src = raw_q.data() + static_cast<size_t>(r) * in_dim;
            float* dst = wp + static_cast<size_t>(r) * in_dim;
            for (int k = 0; k < in_dim; ++k) {
                dst[k] = static_cast<float>(src[k]) * sc;
            }
        }
        if (has_bias) {
            ql.bias_padded.alloc(static_cast<size_t>(out_dim));
            std::memcpy(ql.bias_padded.data(), raw_bias.data(), static_cast<size_t>(out_dim) * sizeof(float));
        } else {
            ql.bias_padded.reset();
        }
    }

    return true;
}

} // namespace

std::string ModelConfig::preset_name() const {
    if (d_model == 128 && n_layers == 4 && n_heads == 4 && d_ff == 384 && smolgen_dim == 32) return "micro";
    if (d_model == 256 && n_layers == 6 && n_heads == 8 && d_ff == 768 && smolgen_dim == 32) return "base";
    if (d_model == 384 && n_layers == 8 && n_heads == 8 && d_ff == 1024 && smolgen_dim == 48) return "strong";
    return "custom_d" + std::to_string(d_model) + "_l" + std::to_string(n_layers);
}

const char* simd_backend_name() {
#if defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

void EvalScratch::ensure(const ModelConfig& cfg) {
    const size_t d = cfg.d_model;
    const size_t ff = cfg.d_ff;
    const size_t hd = cfg.head_dim();
    if (tokens.size() == NUM_SQUARES * IN_FEATURES && x.size() == NUM_SQUARES * d &&
        ffn_gate.size() == NUM_SQUARES * ff && smol_bias.size() == cfg.n_heads * 4096ULL &&
        q_head.size() == NUM_SQUARES * hd) {
        return;
    }
    tokens.assign(NUM_SQUARES * IN_FEATURES, 0.0f);
    x.assign(NUM_SQUARES * d, 0.0f);
    h.assign(NUM_SQUARES * d, 0.0f);
    qkv.assign(NUM_SQUARES * 3 * d, 0.0f);
    ctx.assign(NUM_SQUARES * d, 0.0f);
    proj.assign(NUM_SQUARES * d, 0.0f);
    ffn_gate.assign(NUM_SQUARES * ff, 0.0f);
    ffn_up.assign(NUM_SQUARES * ff, 0.0f);
    g_pool.assign(d, 0.0f);
    smol1_out.assign(cfg.smolgen_dim, 0.0f);
    smol2_out.assign(cfg.n_heads * cfg.smolgen_dim, 0.0f);
    smol_bias.assign(cfg.n_heads * 4096ULL, 0.0f);
    attn_score.assign(4096, 0.0f);
    q_head.assign(NUM_SQUARES * hd, 0.0f);
    k_head.assign(NUM_SQUARES * hd, 0.0f);
    v_head.assign(NUM_SQUARES * hd, 0.0f);
    pol_q.assign(NUM_SQUARES * cfg.d_pol, 0.0f);
    pol_k.assign(NUM_SQUARES * cfg.d_pol, 0.0f);
    val_pool_l.assign(NUM_SQUARES, 0.0f);
    val_pooled.assign(d, 0.0f);
    vh.assign(cfg.d_val, 0.0f);
    mh.assign(cfg.d_mlh, 0.0f);
}

std::shared_ptr<const TransformerWeights> load_vtf(const std::string& path, std::string* error_out) {
    auto fail = [&](const std::string& msg) -> std::shared_ptr<const TransformerWeights> {
        if (error_out) *error_out = msg;
        return nullptr;
    };

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) return fail("cannot_open_file");

    const std::streamsize sz = in.tellg();
    if (sz < static_cast<std::streamsize>(VTF_HEADER_SIZE)) return fail("file_too_small");

    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(raw.data()), sz)) return fail("read_error");

    size_t off = 0;
    char magic[8];
    if (!read_bytes(raw.data(), raw.size(), off, magic, 8)) return fail("header_eof");
    if (std::memcmp(magic, VTF_MAGIC, 8) != 0) return fail("bad_magic");

    uint32_t fields[11];
    uint64_t payload_bytes = 0;
    uint32_t reserved = 0;
    if (!read_bytes(raw.data(), raw.size(), off, fields, sizeof(fields))) return fail("header_eof");
    if (!read_bytes(raw.data(), raw.size(), off, &payload_bytes, sizeof(payload_bytes))) return fail("header_eof");
    if (!read_bytes(raw.data(), raw.size(), off, &reserved, sizeof(reserved))) return fail("header_eof");

    if (fields[0] != VTF_VERSION) return fail("unsupported_version");

    auto w = std::make_shared<TransformerWeights>();
    w->file_bytes = raw.size();
    w->cfg.d_model = fields[1];
    w->cfg.n_layers = fields[2];
    w->cfg.n_heads = fields[3];
    w->cfg.d_ff = fields[4];
    w->cfg.smolgen_dim = fields[5];
    w->cfg.d_pol = fields[6];
    w->cfg.d_val = fields[7];
    w->cfg.d_mlh = fields[8];
    w->cfg.in_features = fields[9];
    w->cfg.flags = fields[10];

    const auto& c = w->cfg;
    if (c.d_model == 0 || c.d_model > 1024 || c.n_layers == 0 || c.n_layers > 32 ||
        c.n_heads == 0 || (c.d_model % c.n_heads) != 0 || c.d_ff == 0 || c.d_ff > 4096 ||
        c.smolgen_dim == 0 || c.d_pol == 0 || c.d_val == 0 || c.d_mlh == 0 ||
        c.in_features != IN_FEATURES) {
        return fail("invalid_model_dims");
    }
    if (VTF_HEADER_SIZE + payload_bytes != raw.size()) return fail("payload_size_mismatch");

    const uint8_t* ptr = raw.data();
    const size_t total = raw.size();

    if (!read_qlinear(ptr, total, off, w->in_proj, c.d_model, c.in_features, true)) return fail("eof_in_proj");
    if (!read_f32_vec(ptr, total, off, w->pos_emb, NUM_SQUARES * static_cast<size_t>(c.d_model))) return fail("eof_pos_emb");
    if (!read_qlinear(ptr, total, off, w->smol_basis, 4096, c.smolgen_dim, false)) return fail("eof_smol_basis");

    w->blocks.resize(c.n_layers);
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        auto& b = w->blocks[l];
        if (!read_f32_vec(ptr, total, off, b.norm1_w, c.d_model)) return fail("eof_norm1");
        if (!read_qlinear(ptr, total, off, b.qkv, 3 * c.d_model, c.d_model, false)) return fail("eof_qkv");
        if (!read_qlinear(ptr, total, off, b.smol1, c.smolgen_dim, c.d_model, false)) return fail("eof_smol1");
        if (!read_qlinear(ptr, total, off, b.smol2, c.n_heads * c.smolgen_dim, c.smolgen_dim, false)) return fail("eof_smol2");
        if (!read_qlinear(ptr, total, off, b.attn_out, c.d_model, c.d_model, false)) return fail("eof_attn_out");
        if (!read_f32_vec(ptr, total, off, b.norm2_w, c.d_model)) return fail("eof_norm2");
        if (!read_qlinear(ptr, total, off, b.ffn_gate, c.d_ff, c.d_model, false)) return fail("eof_ffn_gate");
        if (!read_qlinear(ptr, total, off, b.ffn_up, c.d_ff, c.d_model, false)) return fail("eof_ffn_up");
        if (!read_qlinear(ptr, total, off, b.ffn_down, c.d_model, c.d_ff, false)) return fail("eof_ffn_down");
    }

    if (!read_f32_vec(ptr, total, off, w->final_norm_w, c.d_model)) return fail("eof_final_norm");
    if (!read_qlinear(ptr, total, off, w->pol_q, c.d_pol, c.d_model, true)) return fail("eof_pol_q");
    if (!read_qlinear(ptr, total, off, w->pol_k, c.d_pol, c.d_model, true)) return fail("eof_pol_k");
    if (!read_qlinear(ptr, total, off, w->pol_promo, 3, c.d_model, true)) return fail("eof_pol_promo");
    if (!read_qlinear(ptr, total, off, w->val_pool, 1, c.d_model, true)) return fail("eof_val_pool");
    if (!read_qlinear(ptr, total, off, w->val_fc1, c.d_val, c.d_model, true)) return fail("eof_val_fc1");
    if (!read_qlinear(ptr, total, off, w->val_fc2, 3, c.d_val, true)) return fail("eof_val_fc2");
    if (!read_qlinear(ptr, total, off, w->mlh_fc1, c.d_mlh, c.d_model, true)) return fail("eof_mlh_fc1");
    if (!read_qlinear(ptr, total, off, w->mlh_fc2, 1, c.d_mlh, true)) return fail("eof_mlh_fc2");

    if (off != total) return fail("trailing_bytes");
    return w;
}

void position_to_tokens(const Position& pos, float* out_tokens) {
    std::memset(out_tokens, 0, sizeof(float) * NUM_SQUARES * IN_FEATURES);
    const Color stm = pos.side_to_move();

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const Piece p = pos.piece_on(static_cast<Square>(sq));
        if (p != NO_PIECE) {
            const int rel_sq = static_cast<int>(relative_square(stm, static_cast<Square>(sq)));
            const int pt = static_cast<int>(piece_type(p)) - 1;
            const int feat = (piece_color(p) == stm) ? pt : (6 + pt);
            out_tokens[rel_sq * IN_FEATURES + feat] = 1.0f;
        }
    }

    if (pos.ep_square() != SQ_NONE) {
        const int ep_rel = static_cast<int>(relative_square(stm, pos.ep_square()));
        out_tokens[ep_rel * IN_FEATURES + 12] = 1.0f;
    }

    const uint8_t cr = pos.castling_rights();
    const float us_k = ((stm == WHITE) ? (cr & WK_CASTLE) : (cr & BK_CASTLE)) ? 1.0f : 0.0f;
    const float us_q = ((stm == WHITE) ? (cr & WQ_CASTLE) : (cr & BQ_CASTLE)) ? 1.0f : 0.0f;
    const float th_k = ((stm == WHITE) ? (cr & BK_CASTLE) : (cr & WK_CASTLE)) ? 1.0f : 0.0f;
    const float th_q = ((stm == WHITE) ? (cr & BQ_CASTLE) : (cr & WQ_CASTLE)) ? 1.0f : 0.0f;
    const float r50 = static_cast<float>(std::clamp(pos.halfmove_clock(), 0, 100)) / 100.0f;

    for (int rel_sq = 0; rel_sq < NUM_SQUARES; ++rel_sq) {
        float* row = out_tokens + rel_sq * IN_FEATURES;
        row[13] = us_k;
        row[14] = us_q;
        row[15] = th_k;
        row[16] = th_q;
        row[17] = r50;
        row[18] = static_cast<float>(rel_sq >> 3) / 7.0f;
        row[19] = static_cast<float>(rel_sq & 7) / 7.0f;
    }
}

void forward(const TransformerWeights& w, const Position& pos, EvalScratch& s, EvalOutput& out) {
    const ModelConfig& cfg = w.cfg;
    s.ensure(cfg);

    const int d_model = static_cast<int>(cfg.d_model);
    const int n_heads = static_cast<int>(cfg.n_heads);
    const int head_dim = static_cast<int>(cfg.head_dim());
    const int d_ff = static_cast<int>(cfg.d_ff);
    const int smol_dim = static_cast<int>(cfg.smolgen_dim);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    position_to_tokens(pos, s.tokens.data());

    // Input embedding: silu(in_proj(tokens) + pos_emb)
    linear_int8(s.tokens.data(), w.in_proj, s.x.data(), NUM_SQUARES);
#if defined(__AVX2__)
    silu_add_inplace_avx2(s.x.data(), w.pos_emb.data(), NUM_SQUARES * d_model);
#else
    for (int i = 0; i < NUM_SQUARES * d_model; ++i) {
        s.x[i] = silu_f(s.x[i] + w.pos_emb[i]);
    }
#endif

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const QuantBlock& blk = w.blocks[l];

        // 1. Pre-RMSNorm + QKV
        rmsnorm_tokens(s.x.data(), blk.norm1_w.data(), s.h.data(), NUM_SQUARES, d_model);
        linear_int8(s.h.data(), blk.qkv, s.qkv.data(), NUM_SQUARES);

        // 2. Smolgen: global pool -> bottleneck -> shared 64x64 basis -> per-head bias
        std::memset(s.g_pool.data(), 0, sizeof(float) * d_model);
        for (int t = 0; t < NUM_SQUARES; ++t) {
            const float* hr = s.h.data() + static_cast<size_t>(t) * d_model;
#if defined(__AVX2__)
            add_inplace_avx2(s.g_pool.data(), hr, d_model);
#else
            for (int c = 0; c < d_model; ++c) s.g_pool[c] += hr[c];
#endif
        }
        const float inv_sq = 1.0f / static_cast<float>(NUM_SQUARES);
        for (int c = 0; c < d_model; ++c) s.g_pool[c] *= inv_sq;

        linear_int8(s.g_pool.data(), blk.smol1, s.smol1_out.data(), 1);
        for (int i = 0; i < smol_dim; ++i) s.smol1_out[i] = silu_f(s.smol1_out[i]);
        linear_int8(s.smol1_out.data(), blk.smol2, s.smol2_out.data(), 1);
        linear_int8(s.smol2_out.data(), w.smol_basis, s.smol_bias.data(), n_heads);

        // 3. Multi-head self-attention with contiguous L1-resident Q/K/V slices per head
        const int stride_qkv = 3 * d_model;
        for (int hi = 0; hi < n_heads; ++hi) {
            const int h_off = hi * head_dim;
            const float* sb = s.smol_bias.data() + static_cast<size_t>(hi) * 4096;

            float* qh = s.q_head.data();
            float* kh = s.k_head.data();
            float* vh = s.v_head.data();
            for (int sq = 0; sq < NUM_SQUARES; ++sq) {
                const float* base = s.qkv.data() + static_cast<size_t>(sq) * stride_qkv + h_off;
                std::memcpy(qh + static_cast<size_t>(sq) * head_dim, base, sizeof(float) * head_dim);
                std::memcpy(kh + static_cast<size_t>(sq) * head_dim, base + d_model, sizeof(float) * head_dim);
                std::memcpy(vh + static_cast<size_t>(sq) * head_dim, base + 2 * d_model, sizeof(float) * head_dim);
            }

            for (int qi = 0; qi < NUM_SQUARES; ++qi) {
                const float* qv = qh + static_cast<size_t>(qi) * head_dim;
                float* row_scores = s.attn_score.data() + static_cast<size_t>(qi) * NUM_SQUARES;
                const float* sb_row = sb + static_cast<size_t>(qi) * NUM_SQUARES;

#if defined(__AVX2__)
                // 4 keys at a time to reuse qv in registers
                for (int ki = 0; ki < NUM_SQUARES; ki += 4) {
                    const float* k0 = kh + static_cast<size_t>(ki + 0) * head_dim;
                    const float* k1 = kh + static_cast<size_t>(ki + 1) * head_dim;
                    const float* k2 = kh + static_cast<size_t>(ki + 2) * head_dim;
                    const float* k3 = kh + static_cast<size_t>(ki + 3) * head_dim;
                    __m256 d0 = _mm256_setzero_ps();
                    __m256 d1 = _mm256_setzero_ps();
                    __m256 d2 = _mm256_setzero_ps();
                    __m256 d3 = _mm256_setzero_ps();
                    int d = 0;
                    for (; d + 8 <= head_dim; d += 8) {
                        __m256 vq = _mm256_loadu_ps(qv + d);
                        d0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k0 + d), d0);
                        d1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k1 + d), d1);
                        d2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k2 + d), d2);
                        d3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k3 + d), d3);
                    }
                    float s0 = hsum256_ps(d0);
                    float s1 = hsum256_ps(d1);
                    float s2 = hsum256_ps(d2);
                    float s3 = hsum256_ps(d3);
                    for (; d < head_dim; ++d) {
                        float qd = qv[d];
                        s0 += qd * k0[d];
                        s1 += qd * k1[d];
                        s2 += qd * k2[d];
                        s3 += qd * k3[d];
                    }
                    row_scores[ki + 0] = s0 * attn_scale + sb_row[ki + 0];
                    row_scores[ki + 1] = s1 * attn_scale + sb_row[ki + 1];
                    row_scores[ki + 2] = s2 * attn_scale + sb_row[ki + 2];
                    row_scores[ki + 3] = s3 * attn_scale + sb_row[ki + 3];
                }
#else
                for (int ki = 0; ki < NUM_SQUARES; ++ki) {
                    const float* kv = kh + static_cast<size_t>(ki) * head_dim;
                    row_scores[ki] = dot_f32(qv, kv, head_dim) * attn_scale + sb_row[ki];
                }
#endif
                softmax_inplace(row_scores, NUM_SQUARES);

                float* dst = s.ctx.data() + static_cast<size_t>(qi) * d_model + h_off;
#if defined(__AVX2__)
                if (head_dim == 32) {
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();
                    for (int vi = 0; vi < NUM_SQUARES; ++vi) {
                        __m256 vp = _mm256_broadcast_ss(row_scores + vi);
                        const float* vv = vh + static_cast<size_t>(vi) * 32ULL;
                        a0 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 0), a0);
                        a1 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 8), a1);
                        a2 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 16), a2);
                        a3 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 24), a3);
                    }
                    _mm256_storeu_ps(dst + 0, a0);
                    _mm256_storeu_ps(dst + 8, a1);
                    _mm256_storeu_ps(dst + 16, a2);
                    _mm256_storeu_ps(dst + 24, a3);
                } else if (head_dim == 48) {
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();
                    __m256 a4 = _mm256_setzero_ps();
                    __m256 a5 = _mm256_setzero_ps();
                    for (int vi = 0; vi < NUM_SQUARES; ++vi) {
                        __m256 vp = _mm256_broadcast_ss(row_scores + vi);
                        const float* vv = vh + static_cast<size_t>(vi) * 48ULL;
                        a0 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 0), a0);
                        a1 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 8), a1);
                        a2 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 16), a2);
                        a3 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 24), a3);
                        a4 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 32), a4);
                        a5 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + 40), a5);
                    }
                    _mm256_storeu_ps(dst + 0, a0);
                    _mm256_storeu_ps(dst + 8, a1);
                    _mm256_storeu_ps(dst + 16, a2);
                    _mm256_storeu_ps(dst + 24, a3);
                    _mm256_storeu_ps(dst + 32, a4);
                    _mm256_storeu_ps(dst + 40, a5);
                } else {
                    std::memset(dst, 0, sizeof(float) * head_dim);
                    for (int vi = 0; vi < NUM_SQUARES; ++vi) {
                        __m256 vp = _mm256_broadcast_ss(row_scores + vi);
                        const float* vv = vh + static_cast<size_t>(vi) * head_dim;
                        int d = 0;
                        for (; d + 8 <= head_dim; d += 8) {
                            _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + d), _mm256_loadu_ps(dst + d)));
                        }
                        for (; d < head_dim; ++d) dst[d] += row_scores[vi] * vv[d];
                    }
                }
#else
                std::memset(dst, 0, sizeof(float) * head_dim);
                for (int vi = 0; vi < NUM_SQUARES; ++vi) {
                    const float p = row_scores[vi];
                    const float* vv = vh + static_cast<size_t>(vi) * head_dim;
                    for (int d = 0; d < head_dim; ++d) dst[d] += p * vv[d];
                }
#endif
            }
        }

        linear_int8(s.ctx.data(), blk.attn_out, s.proj.data(), NUM_SQUARES);
#if defined(__AVX2__)
        add_inplace_avx2(s.x.data(), s.proj.data(), NUM_SQUARES * d_model);
#else
        for (int i = 0; i < NUM_SQUARES * d_model; ++i) s.x[i] += s.proj[i];
#endif

        // 4. Pre-RMSNorm + SwiGLU FFN
        rmsnorm_tokens(s.x.data(), blk.norm2_w.data(), s.h.data(), NUM_SQUARES, d_model);
        linear_int8(s.h.data(), blk.ffn_gate, s.ffn_gate.data(), NUM_SQUARES);
        linear_int8(s.h.data(), blk.ffn_up, s.ffn_up.data(), NUM_SQUARES);
#if defined(__AVX2__)
        swiglu_inplace_avx2(s.ffn_gate.data(), s.ffn_up.data(), NUM_SQUARES * d_ff);
#else
        for (int i = 0; i < NUM_SQUARES * d_ff; ++i) {
            s.ffn_gate[i] = silu_f(s.ffn_gate[i]) * s.ffn_up[i];
        }
#endif
        linear_int8(s.ffn_gate.data(), blk.ffn_down, s.proj.data(), NUM_SQUARES);
#if defined(__AVX2__)
        add_inplace_avx2(s.x.data(), s.proj.data(), NUM_SQUARES * d_model);
#else
        for (int i = 0; i < NUM_SQUARES * d_model; ++i) s.x[i] += s.proj[i];
#endif
    }

    // Final RMSNorm (in-place via s.h)
    rmsnorm_tokens(s.x.data(), w.final_norm_w.data(), s.h.data(), NUM_SQUARES, d_model);

    // Policy Head: bilinear from-to + underpromotion bias on tokens 56..63
    const int d_pol = static_cast<int>(cfg.d_pol);
    const float pol_scale = 1.0f / std::sqrt(static_cast<float>(d_pol));
    linear_int8(s.h.data(), w.pol_q, s.pol_q.data(), NUM_SQUARES);
    linear_int8(s.h.data(), w.pol_k, s.pol_k.data(), NUM_SQUARES);
    for (int f = 0; f < NUM_SQUARES; ++f) {
        const float* qf = s.pol_q.data() + static_cast<size_t>(f) * d_pol;
        float* row = out.from_to_logits.data() + static_cast<size_t>(f) * NUM_SQUARES;
#if defined(__AVX2__)
        for (int t = 0; t < NUM_SQUARES; t += 4) {
            const float* k0 = s.pol_k.data() + static_cast<size_t>(t + 0) * d_pol;
            const float* k1 = s.pol_k.data() + static_cast<size_t>(t + 1) * d_pol;
            const float* k2 = s.pol_k.data() + static_cast<size_t>(t + 2) * d_pol;
            const float* k3 = s.pol_k.data() + static_cast<size_t>(t + 3) * d_pol;
            __m256 d0 = _mm256_setzero_ps();
            __m256 d1 = _mm256_setzero_ps();
            __m256 d2 = _mm256_setzero_ps();
            __m256 d3 = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= d_pol; d += 8) {
                __m256 vq = _mm256_loadu_ps(qf + d);
                d0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k0 + d), d0);
                d1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k1 + d), d1);
                d2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k2 + d), d2);
                d3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k3 + d), d3);
            }
            float s0 = hsum256_ps(d0);
            float s1 = hsum256_ps(d1);
            float s2 = hsum256_ps(d2);
            float s3 = hsum256_ps(d3);
            for (; d < d_pol; ++d) {
                float qd = qf[d];
                s0 += qd * k0[d];
                s1 += qd * k1[d];
                s2 += qd * k2[d];
                s3 += qd * k3[d];
            }
            row[t + 0] = s0 * pol_scale;
            row[t + 1] = s1 * pol_scale;
            row[t + 2] = s2 * pol_scale;
            row[t + 3] = s3 * pol_scale;
        }
#else
        for (int t = 0; t < NUM_SQUARES; ++t) {
            const float* kt = s.pol_k.data() + static_cast<size_t>(t) * d_pol;
            row[t] = dot_f32(qf, kt, d_pol) * pol_scale;
        }
#endif
    }
    linear_int8(s.h.data() + 56ULL * d_model, w.pol_promo, out.promo_bias.data(), 8);

    // WDL Value Head: attention-weighted global pool -> MLP -> [Loss, Draw, Win]
    linear_int8(s.h.data(), w.val_pool, s.val_pool_l.data(), NUM_SQUARES);
    softmax_inplace(s.val_pool_l.data(), NUM_SQUARES);
    std::memset(s.val_pooled.data(), 0, sizeof(float) * d_model);
    for (int t = 0; t < NUM_SQUARES; ++t) {
        const float wt = s.val_pool_l[t];
        const float* hr = s.h.data() + static_cast<size_t>(t) * d_model;
#if defined(__AVX2__)
        __m256 vw = _mm256_set1_ps(wt);
        int c = 0;
        for (; c + 8 <= d_model; c += 8) {
            _mm256_storeu_ps(
                s.val_pooled.data() + c,
                _mm256_fmadd_ps(vw, _mm256_loadu_ps(hr + c), _mm256_loadu_ps(s.val_pooled.data() + c))
            );
        }
        for (; c < d_model; ++c) s.val_pooled[c] += wt * hr[c];
#else
        for (int c = 0; c < d_model; ++c) s.val_pooled[c] += wt * hr[c];
#endif
    }

    linear_int8(s.val_pooled.data(), w.val_fc1, s.vh.data(), 1);
    for (uint32_t i = 0; i < cfg.d_val; ++i) s.vh[i] = silu_f(s.vh[i]);
    linear_int8(s.vh.data(), w.val_fc2, out.wdl_logits.data(), 1);

    out.wdl_probs = out.wdl_logits;
    softmax_inplace(out.wdl_probs.data(), 3);
    out.value = out.wdl_probs[2] - out.wdl_probs[0];

    // MLH Head
    linear_int8(s.val_pooled.data(), w.mlh_fc1, s.mh.data(), 1);
    for (uint32_t i = 0; i < cfg.d_mlh; ++i) s.mh[i] = silu_f(s.mh[i]);
    float mlh_raw = 0.0f;
    linear_int8(s.mh.data(), w.mlh_fc2, &mlh_raw, 1);
    out.mlh = softplus_f(mlh_raw);
}

float move_logit(const EvalOutput& out, Move m, Color stm) {
    const int rel_from = static_cast<int>(relative_square(stm, move_from(m)));
    const int rel_to = static_cast<int>(relative_square(stm, move_to(m)));
    float logit = out.from_to_logits[static_cast<size_t>(rel_from) * NUM_SQUARES + rel_to];
    if (is_promotion(m)) {
        const PieceType pt = promo_piece_type(m);
        if (pt == KNIGHT) logit += out.promo_bias[(rel_to & 7) * 3 + 0];
        else if (pt == BISHOP) logit += out.promo_bias[(rel_to & 7) * 3 + 1];
        else if (pt == ROOK) logit += out.promo_bias[(rel_to & 7) * 3 + 2];
    }
    return logit;
}

int value_to_cp(float value) {
    const float q = std::clamp(0.5f * (value + 1.0f), 0.0005f, 0.9995f);
    const float cp = EVAL_SCALE_CP * std::log(q / (1.0f - q));
    return std::clamp(static_cast<int>(std::lround(cp)), -4000, 4000);
}

} // namespace vijo::tf
