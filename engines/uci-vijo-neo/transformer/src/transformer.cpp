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

inline void softmax_inplace(float* v, int n) {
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
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= dim; i += 8) {
            __m256 vx = _mm256_loadu_ps(xr + i);
            acc = _mm256_fmadd_ps(vx, vx, acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        ss = _mm_cvtss_f32(s1);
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

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}
#endif

// y[n_tokens, out_dim] = x[n_tokens, in_dim] @ W_q[out_dim, in_dim]^T * scale + bias
void linear_int8(const float* x, const QuantLinear& ql, float* y, int n_tokens) {
    const int out_dim = ql.out_dim;
    const int in_dim = ql.in_dim;
    const int8_t* wq = ql.q.data();
    const float* scales = ql.scale.data();
    const float* biases = ql.has_bias ? ql.bias.data() : nullptr;

#if defined(__AVX2__)
    int t = 0;
    for (; t + 4 <= n_tokens; t += 4) {
        const float* x0 = x + static_cast<size_t>(t + 0) * in_dim;
        const float* x1 = x + static_cast<size_t>(t + 1) * in_dim;
        const float* x2 = x + static_cast<size_t>(t + 2) * in_dim;
        const float* x3 = x + static_cast<size_t>(t + 3) * in_dim;
        float* y0 = y + static_cast<size_t>(t + 0) * out_dim;
        float* y1 = y + static_cast<size_t>(t + 1) * out_dim;
        float* y2 = y + static_cast<size_t>(t + 2) * out_dim;
        float* y3 = y + static_cast<size_t>(t + 3) * out_dim;

        for (int r = 0; r < out_dim; ++r) {
            const int8_t* wr = wq + static_cast<size_t>(r) * in_dim;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= in_dim; c += 8) {
                __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wr + c));
                __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + c), wf, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c), wf, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + c), wf, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + c), wf, a3);
            }
            float s0 = hsum256_ps(a0);
            float s1 = hsum256_ps(a1);
            float s2 = hsum256_ps(a2);
            float s3 = hsum256_ps(a3);
            for (; c < in_dim; ++c) {
                float wf = static_cast<float>(wr[c]);
                s0 += x0[c] * wf;
                s1 += x1[c] * wf;
                s2 += x2[c] * wf;
                s3 += x3[c] * wf;
            }
            float sc = scales[r];
            float b = biases ? biases[r] : 0.0f;
            y0[r] = s0 * sc + b;
            y1[r] = s1 * sc + b;
            y2[r] = s2 * sc + b;
            y3[r] = s3 * sc + b;
        }
    }
    for (; t < n_tokens; ++t) {
        const float* xt = x + static_cast<size_t>(t) * in_dim;
        float* yt = y + static_cast<size_t>(t) * out_dim;
        for (int r = 0; r < out_dim; ++r) {
            const int8_t* wr = wq + static_cast<size_t>(r) * in_dim;
            __m256 acc = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= in_dim; c += 8) {
                __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wr + c));
                __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(xt + c), wf, acc);
            }
            float sum = hsum256_ps(acc);
            for (; c < in_dim; ++c) sum += xt[c] * static_cast<float>(wr[c]);
            yt[r] = sum * scales[r] + (biases ? biases[r] : 0.0f);
        }
    }
#else
    for (int t = 0; t < n_tokens; ++t) {
        const float* xt = x + static_cast<size_t>(t) * in_dim;
        float* yt = y + static_cast<size_t>(t) * out_dim;
        for (int r = 0; r < out_dim; ++r) {
            const int8_t* wr = wq + static_cast<size_t>(r) * in_dim;
            float sum = 0.0f;
            for (int c = 0; c < in_dim; ++c) {
                sum += xt[c] * static_cast<float>(wr[c]);
            }
            yt[r] = sum * scales[r] + (biases ? biases[r] : 0.0f);
        }
    }
#endif
}

inline float dot_f32(const float* a, const float* b, int n) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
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
    ql.q.resize(q_count);
    if (!read_bytes(buf, total, off, ql.q.data(), q_count)) return false;
    if (!read_f32_vec(buf, total, off, ql.scale, static_cast<size_t>(out_dim))) return false;
    if (has_bias) {
        if (!read_f32_vec(buf, total, off, ql.bias, static_cast<size_t>(out_dim))) return false;
    } else {
        ql.bias.clear();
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
    if (tokens.size() == NUM_SQUARES * IN_FEATURES && x.size() == NUM_SQUARES * d &&
        ffn_gate.size() == NUM_SQUARES * ff && smol_bias.size() == cfg.n_heads * 4096ULL) {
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
    for (int i = 0; i < NUM_SQUARES * d_model; ++i) {
        s.x[i] = silu_f(s.x[i] + w.pos_emb[i]);
    }

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const QuantBlock& blk = w.blocks[l];

        // 1. Pre-RMSNorm + QKV
        rmsnorm_tokens(s.x.data(), blk.norm1_w.data(), s.h.data(), NUM_SQUARES, d_model);
        linear_int8(s.h.data(), blk.qkv, s.qkv.data(), NUM_SQUARES);

        // 2. Smolgen: global pool -> bottleneck -> shared 64x64 basis -> per-head bias
        std::fill(s.g_pool.begin(), s.g_pool.end(), 0.0f);
        for (int t = 0; t < NUM_SQUARES; ++t) {
            const float* hr = s.h.data() + static_cast<size_t>(t) * d_model;
            for (int c = 0; c < d_model; ++c) s.g_pool[c] += hr[c];
        }
        const float inv_sq = 1.0f / static_cast<float>(NUM_SQUARES);
        for (int c = 0; c < d_model; ++c) s.g_pool[c] *= inv_sq;

        linear_int8(s.g_pool.data(), blk.smol1, s.smol1_out.data(), 1);
        for (int i = 0; i < smol_dim; ++i) s.smol1_out[i] = silu_f(s.smol1_out[i]);
        linear_int8(s.smol1_out.data(), blk.smol2, s.smol2_out.data(), 1);
        linear_int8(s.smol2_out.data(), w.smol_basis, s.smol_bias.data(), n_heads);

        // 3. Multi-head self-attention
        const int stride_qkv = 3 * d_model;
        for (int hi = 0; hi < n_heads; ++hi) {
            const int h_off = hi * head_dim;
            const float* sb = s.smol_bias.data() + static_cast<size_t>(hi) * 4096;

            for (int qi = 0; qi < NUM_SQUARES; ++qi) {
                const float* qv = s.qkv.data() + static_cast<size_t>(qi) * stride_qkv + h_off;
                float* row_scores = s.attn_score.data() + static_cast<size_t>(qi) * NUM_SQUARES;
                const float* sb_row = sb + static_cast<size_t>(qi) * NUM_SQUARES;
                for (int ki = 0; ki < NUM_SQUARES; ++ki) {
                    const float* kv = s.qkv.data() + static_cast<size_t>(ki) * stride_qkv + d_model + h_off;
                    row_scores[ki] = dot_f32(qv, kv, head_dim) * attn_scale + sb_row[ki];
                }
                softmax_inplace(row_scores, NUM_SQUARES);

                float* dst = s.ctx.data() + static_cast<size_t>(qi) * d_model + h_off;
                std::memset(dst, 0, sizeof(float) * head_dim);
                for (int vi = 0; vi < NUM_SQUARES; ++vi) {
                    const float p = row_scores[vi];
                    const float* vv = s.qkv.data() + static_cast<size_t>(vi) * stride_qkv + 2 * d_model + h_off;
#if defined(__AVX2__)
                    __m256 vp = _mm256_set1_ps(p);
                    int d = 0;
                    for (; d + 8 <= head_dim; d += 8) {
                        __m256 cur = _mm256_loadu_ps(dst + d);
                        __m256 vval = _mm256_loadu_ps(vv + d);
                        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vp, vval, cur));
                    }
                    for (; d < head_dim; ++d) dst[d] += p * vv[d];
#else
                    for (int d = 0; d < head_dim; ++d) dst[d] += p * vv[d];
#endif
                }
            }
        }

        linear_int8(s.ctx.data(), blk.attn_out, s.proj.data(), NUM_SQUARES);
        for (int i = 0; i < NUM_SQUARES * d_model; ++i) s.x[i] += s.proj[i];

        // 4. Pre-RMSNorm + SwiGLU FFN
        rmsnorm_tokens(s.x.data(), blk.norm2_w.data(), s.h.data(), NUM_SQUARES, d_model);
        linear_int8(s.h.data(), blk.ffn_gate, s.ffn_gate.data(), NUM_SQUARES);
        linear_int8(s.h.data(), blk.ffn_up, s.ffn_up.data(), NUM_SQUARES);
        for (int i = 0; i < NUM_SQUARES * d_ff; ++i) {
            s.ffn_gate[i] = silu_f(s.ffn_gate[i]) * s.ffn_up[i];
        }
        linear_int8(s.ffn_gate.data(), blk.ffn_down, s.proj.data(), NUM_SQUARES);
        for (int i = 0; i < NUM_SQUARES * d_model; ++i) s.x[i] += s.proj[i];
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
        for (int t = 0; t < NUM_SQUARES; ++t) {
            const float* kt = s.pol_k.data() + static_cast<size_t>(t) * d_pol;
            row[t] = dot_f32(qf, kt, d_pol) * pol_scale;
        }
    }
    linear_int8(s.h.data() + 56ULL * d_model, w.pol_promo, out.promo_bias.data(), 8);

    // WDL Value Head: attention-weighted global pool -> MLP -> [Loss, Draw, Win]
    linear_int8(s.h.data(), w.val_pool, s.val_pool_l.data(), NUM_SQUARES);
    softmax_inplace(s.val_pool_l.data(), NUM_SQUARES);
    std::fill(s.val_pooled.begin(), s.val_pooled.end(), 0.0f);
    for (int t = 0; t < NUM_SQUARES; ++t) {
        const float wt = s.val_pool_l[t];
        const float* hr = s.h.data() + static_cast<size_t>(t) * d_model;
        for (int c = 0; c < d_model; ++c) s.val_pooled[c] += wt * hr[c];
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
