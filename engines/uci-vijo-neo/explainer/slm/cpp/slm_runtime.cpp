#include "slm_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <unordered_set>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace vijo_slm {

namespace {

constexpr size_t MAX_PIECE_BYTES = 64;

inline uint16_t read_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t read_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float read_f32(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t pair_key(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    __m128i shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
    sum = _mm_add_epi32(sum, shuf);
    shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_epi32(sum, shuf);
    return _mm_cvtsi128_si32(sum);
}

// Quantize float32 activation vector to symmetric 15-bit int16 ([-32767, 32767]).
// Relative precision is ~1.5e-5 (< 5e-5 logit parity vs fp32) while allowing
// 16-wide AVX2 _mm256_cvtepi8_epi16 + _mm256_madd_epi16 (zero int32 overflow up to 4096 cols).
inline float quantize_f32_to_i16(const float* x, int16_t* xq, uint32_t cols) {
    __m256 vmax = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    uint32_t c = 0;
    for (; c + 8 <= cols; c += 8) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + c));
        vmax = _mm256_max_ps(vmax, v);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    float max_abs = 0.0f;
    for (int i = 0; i < 8; ++i) {
        if (tmp[i] > max_abs) max_abs = tmp[i];
    }
    for (; c < cols; ++c) {
        float a = std::fabs(x[c]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0f) {
        std::memset(xq, 0, static_cast<size_t>(cols) * sizeof(int16_t));
        return 0.0f;
    }
    const float inv_scale = 32767.0f / max_abs;
    const __m256 v_inv = _mm256_set1_ps(inv_scale);
    c = 0;
    for (; c + 16 <= cols; c += 16) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), v_inv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 8), v_inv));
        __m256i packed = _mm256_packs_epi32(i0, i1);
        packed = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xq + c), packed);
    }
    for (; c < cols; ++c) {
        int v = static_cast<int>(std::lrintf(x[c] * inv_scale));
        xq[c] = static_cast<int16_t>(std::clamp(v, -32767, 32767));
    }
    return max_abs / 32767.0f;
}

// 2-row dual-accumulator AVX2 INT8 x INT16 -> INT32 matvec using pre-quantized int16 input xq.
// Two sequential weight streams maximize L3/DRAM prefetch bandwidth with zero YMM spills.
void matvec_q8_i16(const QMatrix& mat, const int16_t* xq, float x_scale, float* out) {
    const uint32_t rows = mat.rows;
    const uint32_t cols = mat.cols;
    const int8_t* W = mat.weights.data();
    const float* S = mat.scales.data();

    if (x_scale == 0.0f) {
        std::memset(out, 0, static_cast<size_t>(rows) * sizeof(float));
        return;
    }

    uint32_t r = 0;
    for (; r + 2 <= rows; r += 2) {
        const int8_t* w0 = W + static_cast<size_t>(r + 0) * cols;
        const int8_t* w1 = W + static_cast<size_t>(r + 1) * cols;

        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i b0 = _mm256_setzero_si256();
        __m256i b1 = _mm256_setzero_si256();

        uint32_t c = 0;
        for (; c + 32 <= cols; c += 32) {
            __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + c));
            __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + c + 16));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + c))), vx0));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + c))), vx0));
            b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + c + 16))), vx1));
            b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + c + 16))), vx1));
        }
        for (; c + 16 <= cols; c += 16) {
            __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + c));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + c))), vx0));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + c))), vx0));
        }
        int32_t s0 = hsum256_epi32(_mm256_add_epi32(a0, b0));
        int32_t s1 = hsum256_epi32(_mm256_add_epi32(a1, b1));
        for (; c < cols; ++c) {
            int32_t xv = static_cast<int32_t>(xq[c]);
            s0 += static_cast<int32_t>(w0[c]) * xv;
            s1 += static_cast<int32_t>(w1[c]) * xv;
        }
        out[r + 0] = static_cast<float>(s0) * (S[r + 0] * x_scale);
        out[r + 1] = static_cast<float>(s1) * (S[r + 1] * x_scale);
    }
    for (; r < rows; ++r) {
        const int8_t* wr = W + static_cast<size_t>(r) * cols;
        __m256i a0 = _mm256_setzero_si256();
        uint32_t c = 0;
        for (; c + 16 <= cols; c += 16) {
            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + c));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c))), vx));
        }
        int32_t s0 = hsum256_epi32(a0);
        for (; c < cols; ++c) s0 += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(xq[c]);
        out[r] = static_cast<float>(s0) * (S[r] * x_scale);
    }
}

void matvec_q8_f32(const QMatrix& mat, const float* x, float* out) {
    alignas(32) int16_t xq_stack[2048];
    std::vector<int16_t> xq_heap;
    int16_t* xq = xq_stack;
    if (mat.cols > 2048) {
        xq_heap.resize(mat.cols);
        xq = xq_heap.data();
    }
    const float x_scale = quantize_f32_to_i16(x, xq, mat.cols);
    matvec_q8_i16(mat, xq, x_scale, out);
}

// 4-token batched prefill matmul using pre-quantized int16 inputs.
void matmul_q8_i16_batch4(const QMatrix& mat, const int16_t* xq, const float* xs, float* out4) {
    const uint32_t rows = mat.rows;
    const uint32_t cols = mat.cols;
    const int8_t* W = mat.weights.data();
    const float* S = mat.scales.data();

    const int16_t* q0 = xq + static_cast<size_t>(0) * cols;
    const int16_t* q1 = xq + static_cast<size_t>(1) * cols;
    const int16_t* q2 = xq + static_cast<size_t>(2) * cols;
    const int16_t* q3 = xq + static_cast<size_t>(3) * cols;

    float* o0 = out4 + static_cast<size_t>(0) * rows;
    float* o1 = out4 + static_cast<size_t>(1) * rows;
    float* o2 = out4 + static_cast<size_t>(2) * rows;
    float* o3 = out4 + static_cast<size_t>(3) * rows;

    for (uint32_t r = 0; r < rows; ++r) {
        const int8_t* wr = W + static_cast<size_t>(r) * cols;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();

        uint32_t c = 0;
        for (; c + 16 <= cols; c += 16) {
            __m256i vw = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c)));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + c))));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + c))));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + c))));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + c))));
        }
        int32_t s0 = hsum256_epi32(a0);
        int32_t s1 = hsum256_epi32(a1);
        int32_t s2 = hsum256_epi32(a2);
        int32_t s3 = hsum256_epi32(a3);
        for (; c < cols; ++c) {
            int32_t wv = static_cast<int32_t>(wr[c]);
            s0 += wv * static_cast<int32_t>(q0[c]);
            s1 += wv * static_cast<int32_t>(q1[c]);
            s2 += wv * static_cast<int32_t>(q2[c]);
            s3 += wv * static_cast<int32_t>(q3[c]);
        }
        float sc = S[r];
        o0[r] = static_cast<float>(s0) * (sc * xs[0]);
        o1[r] = static_cast<float>(s1) * (sc * xs[1]);
        o2[r] = static_cast<float>(s2) * (sc * xs[2]);
        o3[r] = static_cast<float>(s3) * (sc * xs[3]);
    }
}

void matmul_q8_f32_batch4(const QMatrix& mat, const float* x4, float* out4) {
    const uint32_t cols = mat.cols;
    alignas(32) int16_t xq_stack[4 * 2048];
    std::vector<int16_t> xq_heap;
    int16_t* xq = xq_stack;
    if (cols > 2048) {
        xq_heap.resize(static_cast<size_t>(4) * cols);
        xq = xq_heap.data();
    }
    float xs[4];
    for (uint32_t b = 0; b < 4; ++b) {
        xs[b] = quantize_f32_to_i16(x4 + static_cast<size_t>(b) * cols, xq + static_cast<size_t>(b) * cols, cols);
    }
    matmul_q8_i16_batch4(mat, xq, xs, out4);
}
#else
void matvec_q8_f32(const QMatrix& mat, const float* x, float* out) {
    const uint32_t rows = mat.rows;
    const uint32_t cols = mat.cols;
    const int8_t* W = mat.weights.data();
    const float* S = mat.scales.data();
    for (uint32_t r = 0; r < rows; ++r) {
        const int8_t* wr = W + static_cast<size_t>(r) * cols;
        float acc = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += static_cast<float>(wr[c]) * x[c];
        }
        out[r] = acc * S[r];
    }
}

void matmul_q8_f32_batch4(const QMatrix& mat, const float* x4, float* out4) {
    const uint32_t rows = mat.rows;
    const uint32_t cols = mat.cols;
    for (uint32_t b = 0; b < 4; ++b) {
        matvec_q8_f32(mat, x4 + static_cast<size_t>(b) * cols, out4 + static_cast<size_t>(b) * rows);
    }
}
#endif

void rmsnorm_f32(const float* x, const float* weight, float* out, uint32_t dim, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        ss += x[i] * x[i];
    }
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

inline float dot_f32(const float* a, const float* b, uint32_t len) {
#if defined(__AVX2__)
    uint32_t i = 0;
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= len; i += 8) {
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
#endif
    }
    float total = hsum256_ps(acc);
    for (; i < len; ++i) total += a[i] * b[i];
    return total;
#else
    float total = 0.0f;
    for (uint32_t i = 0; i < len; ++i) total += a[i] * b[i];
    return total;
#endif
}

std::string strip_san_suffix(const std::string& s) {
    size_t end = s.size();
    while (end > 0 && (s[end - 1] == '+' || s[end - 1] == '#' || s[end - 1] == '!' || s[end - 1] == '?')) {
        --end;
    }
    return s.substr(0, end);
}

bool is_square_str(const std::string& s) {
    return s.size() == 2 && s[0] >= 'a' && s[0] <= 'h' && s[1] >= '1' && s[1] <= '8';
}

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return out;
}

bool contains_word_ci(const std::string& lower_text, const std::string& needle) {
    size_t pos = 0;
    while ((pos = lower_text.find(needle, pos)) != std::string::npos) {
        bool left_ok = (pos == 0) || !std::isalnum(static_cast<unsigned char>(lower_text[pos - 1]));
        size_t after = pos + needle.size();
        bool right_ok = (after >= lower_text.size()) || !std::isalnum(static_cast<unsigned char>(lower_text[after]));
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
}

bool has_tag_vec(const std::vector<std::string>& tags, const char* target) {
    for (const auto& t : tags) {
        if (t == target) return true;
    }
    return false;
}

// Minimal recursive-descent JSON reader for EXPLAIN_FACTS v1 objects.
class MiniJson {
public:
    explicit MiniJson(const std::string& s) : s_(s) {}

    bool parse_root_object(ParsedExplainFacts& out, std::string* err) {
        skip_ws();
        if (!consume('{')) return fail("expected '{'", err);
        skip_ws();
        if (consume('}')) return true;

        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return fail("expected string key", err);
            skip_ws();
            if (!consume(':')) return fail("expected ':'", err);
            skip_ws();

            if (key == "version") {
                int v = 1;
                if (!parse_int(v)) return fail("bad version", err);
                out.version = v;
            } else if (key == "move_uci") {
                if (!parse_string(out.move_uci)) return fail("bad move_uci", err);
            } else if (key == "move_san") {
                if (!parse_string(out.move_san)) return fail("bad move_san", err);
            } else if (key == "score_cp") {
                if (consume_literal("null")) {
                    out.score_cp.reset();
                } else {
                    int v = 0;
                    if (!parse_int(v)) return fail("bad score_cp", err);
                    out.score_cp = v;
                }
            } else if (key == "mate_in") {
                if (consume_literal("null")) {
                    out.mate_in.reset();
                } else {
                    int v = 0;
                    if (!parse_int(v)) return fail("bad mate_in", err);
                    out.mate_in = v;
                }
            } else if (key == "pv_san") {
                if (!parse_string_array(out.pv_san)) return fail("bad pv_san", err);
            } else if (key == "tactical_tags") {
                if (!parse_string_array(out.tactical_tags)) return fail("bad tactical_tags", err);
            } else if (key == "positional_tags") {
                if (!parse_string_array(out.positional_tags)) return fail("bad positional_tags", err);
            } else if (key == "key_squares") {
                if (!parse_string_array(out.key_squares)) return fail("bad key_squares", err);
            } else if (key == "plain_template") {
                if (!parse_string(out.plain_template)) return fail("bad plain_template", err);
            } else if (key == "runner_up") {
                if (consume_literal("null")) {
                    out.runner_up.reset();
                } else {
                    ParsedRunnerUp ru;
                    if (!parse_runner_up(ru)) return fail("bad runner_up", err);
                    out.runner_up = std::move(ru);
                }
            } else {
                if (!skip_value()) return fail("bad field value", err);
            }

            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) return true;
            return fail("expected ',' or '}'", err);
        }
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    bool fail(const char* msg, std::string* err) {
        if (err) *err = msg;
        return false;
    }

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool consume(char ch) {
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool consume_literal(const char* lit) {
        size_t i = 0;
        while (lit[i]) {
            if (pos_ + i >= s_.size() || s_[pos_ + i] != lit[i]) return false;
            ++i;
        }
        pos_ += i;
        return true;
    }

    bool parse_string(std::string& out) {
        out.clear();
        if (!consume('"')) return false;
        while (pos_ < s_.size()) {
            char ch = s_[pos_++];
            if (ch == '"') return true;
            if (ch == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u':
                        if (pos_ + 4 > s_.size()) return false;
                        pos_ += 4;
                        out.push_back('?');
                        break;
                    default:
                        return false;
                }
            } else {
                out.push_back(ch);
            }
        }
        return false;
    }

    bool parse_int(int& out) {
        skip_ws();
        size_t start = pos_;
        if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) ++pos_;
        size_t digits_start = pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ == digits_start) return false;
        try {
            out = std::stoi(s_.substr(start, pos_ - start));
            return true;
        } catch (...) {
            return false;
        }
    }

    bool parse_string_array(std::vector<std::string>& out) {
        out.clear();
        if (!consume('[')) return false;
        skip_ws();
        if (consume(']')) return true;
        while (true) {
            skip_ws();
            std::string item;
            if (!parse_string(item)) return false;
            out.push_back(std::move(item));
            skip_ws();
            if (consume(',')) continue;
            if (consume(']')) return true;
            return false;
        }
    }

    bool parse_runner_up(ParsedRunnerUp& ru) {
        if (!consume('{')) return false;
        skip_ws();
        if (consume('}')) return true;
        while (true) {
            skip_ws();
            std::string k;
            if (!parse_string(k)) return false;
            skip_ws();
            if (!consume(':')) return false;
            skip_ws();
            if (k == "move_san") {
                if (!parse_string(ru.move_san)) return false;
            } else if (k == "margin_cp") {
                if (!parse_int(ru.margin_cp)) return false;
            } else {
                if (!skip_value()) return false;
            }
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) return true;
            return false;
        }
    }

    bool skip_value() {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (consume('}')) return true;
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                skip_ws();
                if (consume(',')) continue;
                if (consume('}')) return true;
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                skip_ws();
                if (consume(',')) continue;
                if (consume(']')) return true;
                return false;
            }
        }
        if (consume_literal("true") || consume_literal("false") || consume_literal("null")) {
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            if (s_[pos_] == '-') ++pos_;
            while (pos_ < s_.size() &&
                   (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                    s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            return true;
        }
        return false;
    }
};

} // namespace

// ---------------- VtokTokenizer ----------------

bool VtokTokenizer::load_from_bytes(const uint8_t* data, size_t size, std::string* err) {
    if (size < 20) {
        if (err) *err = "vtok data too short";
        return false;
    }
    if (std::memcmp(data, "VTOK", 4) != 0) {
        if (err) *err = "invalid vtok magic";
        return false;
    }
    uint32_t version = read_u32(data + 4);
    uint32_t vocab_size = read_u32(data + 8);
    uint32_t num_special = read_u32(data + 12);
    uint32_t num_merges = read_u32(data + 16);
    if (version != VTOK_VERSION) {
        if (err) *err = "unsupported vtok version";
        return false;
    }
    if (vocab_size != num_special + 256 + num_merges) {
        if (err) *err = "corrupt vtok vocab_size";
        return false;
    }

    size_t offset = 20;
    num_special_ = num_special;
    special_tokens_.clear();
    id_to_bytes_.clear();
    merge_rank_.clear();
    id_to_bytes_.reserve(vocab_size);

    for (uint32_t i = 0; i < num_special; ++i) {
        if (offset + 2 > size) {
            if (err) *err = "truncated vtok special token length";
            return false;
        }
        uint16_t slen = read_u16(data + offset);
        offset += 2;
        if (offset + slen > size) {
            if (err) *err = "truncated vtok special token bytes";
            return false;
        }
        std::string tok(reinterpret_cast<const char*>(data + offset), slen);
        offset += slen;
        special_tokens_.push_back(tok);
        id_to_bytes_.push_back(std::move(tok));
    }

    for (int b = 0; b < 256; ++b) {
        id_to_bytes_.emplace_back(1, static_cast<char>(b));
    }

    uint32_t base_vocab = num_special + 256;
    if (offset + static_cast<size_t>(num_merges) * 4 > size) {
        if (err) *err = "truncated vtok merges table";
        return false;
    }
    merge_rank_.reserve(num_merges * 2 + 16);
    for (uint32_t rank = 0; rank < num_merges; ++rank) {
        uint16_t left = read_u16(data + offset);
        uint16_t right = read_u16(data + offset + 2);
        offset += 4;
        if (left >= id_to_bytes_.size() || right >= id_to_bytes_.size()) {
            if (err) *err = "invalid merge token id in vtok";
            return false;
        }
        uint32_t new_id = base_vocab + rank;
        merge_rank_[pair_key(left, right)] = {rank, new_id};
        id_to_bytes_.push_back(id_to_bytes_[left] + id_to_bytes_[right]);
    }

    return true;
}

bool VtokTokenizer::load_from_file(const std::string& path, std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open vtok file: " + path;
        return false;
    }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return load_from_bytes(buf.data(), buf.size(), err);
}

void VtokTokenizer::encode_piece(const uint8_t* ptr, size_t len, std::vector<int>& out) const {
    if (len == 0) return;
    std::vector<uint32_t> ids;
    ids.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        ids.push_back(num_special_ + static_cast<uint32_t>(ptr[i]));
    }
    if (ids.size() >= 2 && !merge_rank_.empty()) {
        std::vector<uint32_t> next_ids;
        next_ids.reserve(ids.size());
        while (ids.size() >= 2) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            uint32_t best_left = 0;
            uint32_t best_right = 0;
            uint32_t best_new = 0;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                auto it = merge_rank_.find(pair_key(ids[i], ids[i + 1]));
                if (it != merge_rank_.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    best_new = it->second.second;
                    best_left = ids[i];
                    best_right = ids[i + 1];
                }
            }
            if (best_rank == std::numeric_limits<uint32_t>::max()) break;
            next_ids.clear();
            size_t i = 0;
            while (i < ids.size()) {
                if (i + 1 < ids.size() && ids[i] == best_left && ids[i + 1] == best_right) {
                    next_ids.push_back(best_new);
                    i += 2;
                } else {
                    next_ids.push_back(ids[i]);
                    i += 1;
                }
            }
            ids.swap(next_ids);
        }
    }
    for (uint32_t id : ids) {
        out.push_back(static_cast<int>(id));
    }
}

std::vector<int> VtokTokenizer::encode_text(const std::string& text) const {
    std::vector<int> out;
    if (text.empty()) return out;
    const auto* data = reinterpret_cast<const uint8_t*>(text.data());
    const size_t n = text.size();
    size_t start = 0;
    for (size_t i = 1; i < n; ++i) {
        if (data[i] == 0x20 || (i - start) >= MAX_PIECE_BYTES) {
            encode_piece(data + start, i - start, out);
            start = i;
        }
    }
    if (start < n) {
        encode_piece(data + start, n - start, out);
    }
    return out;
}

std::vector<int> VtokTokenizer::encode_prompt(const std::string& facts_prompt) const {
    std::vector<int> out;
    out.push_back(TOK_BOS);
    out.push_back(TOK_FACTS);
    std::vector<int> body = encode_text(facts_prompt);
    out.insert(out.end(), body.begin(), body.end());
    out.push_back(TOK_EXPLAIN);
    return out;
}

std::string VtokTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string out;
    const int vsz = static_cast<int>(id_to_bytes_.size());
    for (int tid : ids) {
        if (tid < 0 || tid >= vsz) continue;
        if (skip_special && tid < static_cast<int>(num_special_)) continue;
        out += id_to_bytes_[static_cast<size_t>(tid)];
    }
    return out;
}

// ---------------- EXPLAIN_FACTS JSON + Fidelity Gate ----------------

std::string ParsedExplainFacts::format_prompt() const {
    std::ostringstream oss;
    oss << "mv=" << (move_san.empty() ? "0000" : move_san);
    oss << " sc=" << (score_cp.has_value() ? std::to_string(*score_cp) : "none");
    oss << " mt=" << (mate_in.has_value() ? std::to_string(*mate_in) : "none");

    auto join_vec = [](const std::vector<std::string>& v, size_t cap) -> std::string {
        if (v.empty()) return "none";
        std::string s;
        size_t limit = std::min(v.size(), cap);
        for (size_t i = 0; i < limit; ++i) {
            if (i > 0) s.push_back(',');
            s += v[i];
        }
        return s;
    };

    oss << " pv=" << join_vec(pv_san, 4);
    oss << " tac=" << join_vec(tactical_tags, 32);
    oss << " pos=" << join_vec(positional_tags, 32);
    oss << " sq=" << join_vec(key_squares, 8);
    oss << " ru=";
    if (runner_up.has_value() && !runner_up->move_san.empty()) {
        oss << runner_up->move_san << ":";
        if (runner_up->margin_cp >= 0) oss << "+";
        oss << runner_up->margin_cp;
    } else {
        oss << "none";
    }
    return oss.str();
}

bool parse_explain_facts_json(const std::string& json_str, ParsedExplainFacts& out, std::string* err) {
    out = ParsedExplainFacts{};
    std::string trimmed = json_str;
    const std::string prefix = "info string EXPLAIN_FACTS ";
    if (trimmed.rfind(prefix, 0) == 0) {
        trimmed = trimmed.substr(prefix.size());
    }
    MiniJson parser(trimmed);
    return parser.parse_root_object(out, err);
}

bool check_factual_consistency(
    const ParsedExplainFacts& facts,
    const std::string& explanation,
    std::string* fail_reason) {
    auto reject = [&](const std::string& r) {
        if (fail_reason) *fail_reason = r;
        return false;
    };

    // Trim whitespace
    size_t s0 = 0;
    while (s0 < explanation.size() && std::isspace(static_cast<unsigned char>(explanation[s0]))) ++s0;
    size_t s1 = explanation.size();
    while (s1 > s0 && std::isspace(static_cast<unsigned char>(explanation[s1 - 1]))) --s1;
    if (s0 >= s1) return reject("empty_explanation");
    std::string text = explanation.substr(s0, s1 - s0);

    // Pure printable ASCII only (automatically rejects em/en dash UTF-8 bytes >= 0x80).
    for (unsigned char ch : text) {
        if (ch < 32 || ch >= 127) return reject("non_ascii_or_control_char");
    }

    // Build allowed squares & allowed SAN moves from EXPLAIN_FACTS.
    std::unordered_set<std::string> allowed_sq;
    std::unordered_set<std::string> allowed_san;

    auto add_squares_from = [&](const std::string& tok) {
        for (size_t i = 0; i + 1 < tok.size(); ++i) {
            if (tok[i] >= 'a' && tok[i] <= 'h' && tok[i + 1] >= '1' && tok[i + 1] <= '8') {
                allowed_sq.insert(tok.substr(i, 2));
            }
        }
    };
    auto add_san = [&](const std::string& san) {
        if (san.empty() || san == "0000") return;
        allowed_san.insert(san);
        allowed_san.insert(strip_san_suffix(san));
        add_squares_from(san);
    };

    if (facts.move_uci.size() >= 4 && facts.move_uci != "0000") {
        std::string f = facts.move_uci.substr(0, 2);
        std::string t = facts.move_uci.substr(2, 2);
        if (is_square_str(f)) allowed_sq.insert(f);
        if (is_square_str(t)) allowed_sq.insert(t);
    }
    for (const auto& sq : facts.key_squares) {
        if (is_square_str(sq)) allowed_sq.insert(sq);
    }
    add_san(facts.move_san);
    for (const auto& pm : facts.pv_san) add_san(pm);
    if (facts.runner_up.has_value()) add_san(facts.runner_up->move_san);

    // Must mention chosen move SAN.
    if (!facts.move_san.empty() && facts.move_san != "0000") {
        std::string bare = strip_san_suffix(facts.move_san);
        if (text.find(facts.move_san) == std::string::npos && text.find(bare) == std::string::npos) {
            return reject("missing_chosen_move:" + facts.move_san);
        }
    }

    // Tokenize on whitespace and check word cap, squares, and SAN moves.
    std::istringstream iss(text);
    std::string raw_tok;
    int word_count = 0;
    while (iss >> raw_tok) {
        ++word_count;
        if (word_count > 45) return reject("too_long_words");

        // Strip leading/trailing punctuation except chess notation symbols (+, #, =, -)
        size_t a = 0;
        size_t b = raw_tok.size();
        while (a < b && (raw_tok[a] == '(' || raw_tok[a] == '"' || raw_tok[a] == '\'' || raw_tok[a] == '[')) ++a;
        while (b > a && (raw_tok[b - 1] == '.' || raw_tok[b - 1] == ',' || raw_tok[b - 1] == ';' ||
                         raw_tok[b - 1] == ':' || raw_tok[b - 1] == ')' || raw_tok[b - 1] == ']' ||
                         raw_tok[b - 1] == '"' || raw_tok[b - 1] == '\'')) {
            --b;
        }
        std::string tok = raw_tok.substr(a, b - a);
        if (tok.empty()) continue;

        std::string bare = strip_san_suffix(tok);

        // Castling SAN check
        if (bare == "O-O" || bare == "O-O-O") {
            if (allowed_san.find(bare) == allowed_san.end()) {
                return reject("unsupported_san:" + tok);
            }
            continue;
        }

        // Standalone square or pawn push (e.g., e4, e4+)
        if (is_square_str(bare)) {
            if (allowed_sq.find(bare) == allowed_sq.end()) {
                return reject("unsupported_square:" + bare);
            }
            continue;
        }

        // Piece move / pawn capture / promotion check (e.g. Nf3, Qxd5+, exd8=Q+, e8=Q)
        bool looks_like_san = false;
        if (bare.size() >= 3 && (bare[0] == 'K' || bare[0] == 'Q' || bare[0] == 'R' || bare[0] == 'B' || bare[0] == 'N')) {
            // Contains a square [a-h][1-8]
            for (size_t i = 1; i + 1 < bare.size(); ++i) {
                if (bare[i] >= 'a' && bare[i] <= 'h' && bare[i + 1] >= '1' && bare[i + 1] <= '8') {
                    looks_like_san = true;
                    break;
                }
            }
        } else if (bare.size() >= 4 && bare[0] >= 'a' && bare[0] <= 'h' && bare[1] == 'x' &&
                   bare[2] >= 'a' && bare[2] <= 'h' && bare[3] >= '1' && bare[3] <= '8') {
            looks_like_san = true;
        } else if (bare.size() == 4 && bare[0] >= 'a' && bare[0] <= 'h' && (bare[1] == '1' || bare[1] == '8') &&
                   bare[2] == '=') {
            looks_like_san = true;
        }

        if (looks_like_san) {
            if (allowed_san.find(tok) == allowed_san.end() && allowed_san.find(bare) == allowed_san.end()) {
                return reject("unsupported_san:" + tok);
            }
        }
    }

    // Tactical / positional claim verification
    std::string low = to_lower_ascii(text);
    if ((contains_word_ci(low, "fork") || contains_word_ci(low, "forks") || contains_word_ci(low, "forking")) &&
        !has_tag_vec(facts.tactical_tags, "fork")) {
        return reject("unsupported_tactical_claim:fork");
    }
    if ((contains_word_ci(low, "pin") || contains_word_ci(low, "pins") || contains_word_ci(low, "pinned") ||
         contains_word_ci(low, "pinning")) &&
        !has_tag_vec(facts.tactical_tags, "pin")) {
        return reject("unsupported_tactical_claim:pin");
    }
    if ((contains_word_ci(low, "skewer") || contains_word_ci(low, "skewers") || contains_word_ci(low, "skewering")) &&
        !has_tag_vec(facts.tactical_tags, "skewer")) {
        return reject("unsupported_tactical_claim:skewer");
    }
    if ((low.find("discovered attack") != std::string::npos || low.find("discovered check") != std::string::npos) &&
        !has_tag_vec(facts.tactical_tags, "discovered_attack")) {
        return reject("unsupported_tactical_claim:discovered_attack");
    }
    if ((contains_word_ci(low, "sacrifice") || contains_word_ci(low, "sacrifices") ||
         contains_word_ci(low, "sacrificing")) &&
        !has_tag_vec(facts.tactical_tags, "sacrifice")) {
        return reject("unsupported_tactical_claim:sacrifice");
    }
    if ((contains_word_ci(low, "promotes") || contains_word_ci(low, "promotion")) &&
        !has_tag_vec(facts.tactical_tags, "promotion")) {
        return reject("unsupported_tactical_claim:promotion");
    }
    if ((contains_word_ci(low, "castles") || contains_word_ci(low, "castling")) &&
        !has_tag_vec(facts.positional_tags, "castling")) {
        return reject("unsupported_positional_claim:castling");
    }
    if (low.find("passed pawn") != std::string::npos && !has_tag_vec(facts.positional_tags, "passed_pawn_push")) {
        return reject("unsupported_positional_claim:passed_pawn_push");
    }
    if (low.find("open file") != std::string::npos && !has_tag_vec(facts.positional_tags, "rook_open_file")) {
        return reject("unsupported_positional_claim:rook_open_file");
    }
    if ((low.find("seventh rank") != std::string::npos || low.find("7th rank") != std::string::npos) &&
        !has_tag_vec(facts.positional_tags, "rook_7th_rank")) {
        return reject("unsupported_positional_claim:rook_7th_rank");
    }
    if (low.find("bishop pair") != std::string::npos && !has_tag_vec(facts.positional_tags, "bishop_pair")) {
        return reject("unsupported_positional_claim:bishop_pair");
    }
    if ((low.find("delivers checkmate") != std::string::npos || low.find("immediate checkmate") != std::string::npos) &&
        !has_tag_vec(facts.tactical_tags, "checkmate")) {
        return reject("unsupported_tactical_claim:checkmate");
    }

    return true;
}

std::string sanitize_ascii_comment(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    bool last_space = true;
    for (size_t i = 0; i < text.size(); ++i) {
        unsigned char ch = static_cast<unsigned char>(text[i]);
        // Replace UTF-8 em dash (E2 80 94) / en dash (E2 80 93) with ASCII hyphen
        if (ch == 0xE2 && i + 2 < text.size() &&
            static_cast<unsigned char>(text[i + 1]) == 0x80 &&
            (static_cast<unsigned char>(text[i + 2]) == 0x93 || static_cast<unsigned char>(text[i + 2]) == 0x94)) {
            out.push_back('-');
            last_space = false;
            i += 2;
            continue;
        }
        if (ch == '\r' || ch == '\n' || ch == '\t' || ch == ' ') {
            if (!last_space) {
                out.push_back(' ');
                last_space = true;
            }
        } else if (ch >= 32 && ch < 127) {
            out.push_back(static_cast<char>(ch));
            last_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string base64_encode(const std::string& input) {
    static constexpr char TABLE[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((input.size() + 2) / 3) * 4);
    size_t i = 0;
    const size_t n = input.size();
    while (i + 3 <= n) {
        uint32_t v = (static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8) |
                     static_cast<uint32_t>(static_cast<unsigned char>(input[i + 2]));
        out.push_back(TABLE[(v >> 18) & 63]);
        out.push_back(TABLE[(v >> 12) & 63]);
        out.push_back(TABLE[(v >> 6) & 63]);
        out.push_back(TABLE[v & 63]);
        i += 3;
    }
    if (i < n) {
        uint32_t v = static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16;
        if (i + 1 < n) v |= static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8;
        out.push_back(TABLE[(v >> 18) & 63]);
        out.push_back(TABLE[(v >> 12) & 63]);
        out.push_back(i + 1 < n ? TABLE[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

// ---------------- SlmRuntime ----------------

bool SlmRuntime::load(const std::string& vslm_path, const std::string& vtok_path, std::string* err) {
    std::ifstream ifs(vslm_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open vslm file: " + vslm_path;
        return false;
    }

    uint8_t hdr_buf[64];
    if (!ifs.read(reinterpret_cast<char*>(hdr_buf), 64)) {
        if (err) *err = "vslm file shorter than 64-byte header";
        return false;
    }
    if (std::memcmp(hdr_buf, "VSLM", 4) != 0) {
        if (err) *err = "invalid vslm magic";
        return false;
    }

    hdr_.version = read_u32(hdr_buf + 4);
    hdr_.vocab_size = read_u32(hdr_buf + 8);
    hdr_.d_model = read_u32(hdr_buf + 12);
    hdr_.n_layers = read_u32(hdr_buf + 16);
    hdr_.n_heads = read_u32(hdr_buf + 20);
    hdr_.n_kv_heads = read_u32(hdr_buf + 24);
    hdr_.d_ff = read_u32(hdr_buf + 28);
    hdr_.max_seq_len = read_u32(hdr_buf + 32);
    hdr_.rope_theta = read_f32(hdr_buf + 36);
    hdr_.rms_eps = read_f32(hdr_buf + 40);
    hdr_.quant_mode = read_u32(hdr_buf + 44);
    hdr_.embedded_vtok_bytes = read_u32(hdr_buf + 48);

    if (hdr_.version != VSLM_VERSION) {
        if (err) *err = "unsupported vslm version";
        return false;
    }
    if (hdr_.quant_mode != QUANT_MODE_PER_ROW_INT8) {
        if (err) *err = "unsupported quant_mode";
        return false;
    }
    if (hdr_.d_model == 0 || hdr_.n_heads == 0 || hdr_.n_kv_heads == 0 ||
        hdr_.d_model % hdr_.n_heads != 0 || hdr_.n_heads % hdr_.n_kv_heads != 0 ||
        hdr_.head_dim() % 2 != 0) {
        if (err) *err = "invalid vslm dimensions";
        return false;
    }

    auto read_fvec = [&](std::vector<float>& dst, uint32_t len) -> bool {
        dst.resize(len);
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(len) * sizeof(float)));
    };
    auto read_qmat = [&](QMatrix& dst, uint32_t rows, uint32_t cols) -> bool {
        dst.rows = rows;
        dst.cols = cols;
        dst.scales.resize(rows);
        dst.weights.resize(static_cast<size_t>(rows) * cols);
        if (!ifs.read(reinterpret_cast<char*>(dst.scales.data()), static_cast<std::streamsize>(rows) * sizeof(float))) {
            return false;
        }
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst.weights.data()), static_cast<std::streamsize>(dst.weights.size())));
    };

    const uint32_t dm = hdr_.d_model;
    const uint32_t kv = hdr_.kv_dim();
    const uint32_t ff = hdr_.d_ff;

    if (!read_qmat(tok_emb_, hdr_.vocab_size, dm)) {
        if (err) *err = "truncated tok_emb";
        return false;
    }

    layers_.clear();
    layers_.resize(hdr_.n_layers);
    for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
        auto& lw = layers_[l];
        if (!read_fvec(lw.attn_norm, dm) ||
            !read_qmat(lw.wq, dm, dm) ||
            !read_qmat(lw.wk, kv, dm) ||
            !read_qmat(lw.wv, kv, dm) ||
            !read_qmat(lw.wo, dm, dm) ||
            !read_fvec(lw.ffn_norm, dm) ||
            !read_qmat(lw.w_gate, ff, dm) ||
            !read_qmat(lw.w_up, ff, dm) ||
            !read_qmat(lw.w_down, dm, ff)) {
            if (err) *err = "truncated layer weights at layer " + std::to_string(l);
            return false;
        }
    }

    if (!read_fvec(final_norm_, dm)) {
        if (err) *err = "truncated final_norm";
        return false;
    }

    if (!vtok_path.empty()) {
        if (!tokenizer_.load_from_file(vtok_path, err)) return false;
    } else if (hdr_.embedded_vtok_bytes > 0) {
        std::vector<uint8_t> vtok_buf(hdr_.embedded_vtok_bytes);
        if (!ifs.read(reinterpret_cast<char*>(vtok_buf.data()), static_cast<std::streamsize>(hdr_.embedded_vtok_bytes))) {
            if (err) *err = "truncated embedded vtok";
            return false;
        }
        if (!tokenizer_.load_from_bytes(vtok_buf.data(), vtok_buf.size(), err)) {
            return false;
        }
    }

    init_buffers();
    return true;
}

size_t SlmRuntime::param_count() const {
    const size_t dm = hdr_.d_model;
    const size_t kv = hdr_.kv_dim();
    const size_t ff = hdr_.d_ff;
    const size_t per_layer = 2 * dm + dm * dm + kv * dm + kv * dm + dm * dm + 3 * ff * dm;
    return static_cast<size_t>(hdr_.vocab_size) * dm + static_cast<size_t>(hdr_.n_layers) * per_layer + dm;
}

void SlmRuntime::init_buffers() {
    const uint32_t dm = hdr_.d_model;
    const uint32_t kv = hdr_.kv_dim();
    const uint32_t ff = hdr_.d_ff;
    const uint32_t hd = hdr_.head_dim();
    const uint32_t half = hd / 2;
    const uint32_t msl = hdr_.max_seq_len;

    rope_cos_.resize(static_cast<size_t>(msl) * half);
    rope_sin_.resize(static_cast<size_t>(msl) * half);
    for (uint32_t p = 0; p < msl; ++p) {
        for (uint32_t j = 0; j < half; ++j) {
            double inv_freq = 1.0 / std::pow(static_cast<double>(hdr_.rope_theta), 2.0 * static_cast<double>(j) / static_cast<double>(hd));
            double ang = static_cast<double>(p) * inv_freq;
            rope_cos_[static_cast<size_t>(p) * half + j] = static_cast<float>(std::cos(ang));
            rope_sin_[static_cast<size_t>(p) * half + j] = static_cast<float>(std::sin(ang));
        }
    }

    k_cache_.assign(hdr_.n_layers, std::vector<float>(static_cast<size_t>(msl) * kv, 0.0f));
    v_cache_.assign(hdr_.n_layers, std::vector<float>(static_cast<size_t>(msl) * kv, 0.0f));

    x_.assign(dm, 0.0f);
    xn_.assign(dm, 0.0f);
    q_.assign(dm, 0.0f);
    k_.assign(kv, 0.0f);
    v_.assign(kv, 0.0f);
    attn_out_.assign(dm, 0.0f);
    proj_.assign(dm, 0.0f);
    gate_.assign(ff, 0.0f);
    up_.assign(ff, 0.0f);
    scores_.assign(msl, 0.0f);
    logits_.assign(hdr_.vocab_size, 0.0f);

    bx_.assign(static_cast<size_t>(4) * dm, 0.0f);
    bxn_.assign(static_cast<size_t>(4) * dm, 0.0f);
    bq_.assign(static_cast<size_t>(4) * dm, 0.0f);
    bk_.assign(static_cast<size_t>(4) * kv, 0.0f);
    bv_.assign(static_cast<size_t>(4) * kv, 0.0f);
    battn_.assign(static_cast<size_t>(4) * dm, 0.0f);
    bproj_.assign(static_cast<size_t>(4) * dm, 0.0f);
    bgate_.assign(static_cast<size_t>(4) * ff, 0.0f);
    bup_.assign(static_cast<size_t>(4) * ff, 0.0f);
}

void SlmRuntime::apply_rope_inplace(float* vec, uint32_t n_heads, int pos) const {
    const uint32_t hd = hdr_.head_dim();
    const uint32_t half = hd / 2;
    const float* c = rope_cos_.data() + static_cast<size_t>(pos) * half;
    const float* s = rope_sin_.data() + static_cast<size_t>(pos) * half;

    for (uint32_t h = 0; h < n_heads; ++h) {
        float* vh = vec + static_cast<size_t>(h) * hd;
        for (uint32_t j = 0; j < half; ++j) {
            float x1 = vh[j];
            float x2 = vh[j + half];
            vh[j] = x1 * c[j] - x2 * s[j];
            vh[j + half] = x1 * s[j] + x2 * c[j];
        }
    }
}

void SlmRuntime::run_layer_single(uint32_t layer_idx, int pos) {
    const auto& lw = layers_[layer_idx];
    const uint32_t dm = hdr_.d_model;
    const uint32_t kv = hdr_.kv_dim();
    const uint32_t ff = hdr_.d_ff;
    const uint32_t hd = hdr_.head_dim();
    const uint32_t n_rep = hdr_.n_rep();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    rmsnorm_f32(x_.data(), lw.attn_norm.data(), xn_.data(), dm, hdr_.rms_eps);

#if defined(__AVX2__)
    {
        alignas(32) int16_t xq_buf[2048];
        std::vector<int16_t> xq_heap;
        int16_t* xq = xq_buf;
        if (dm > 2048) {
            xq_heap.resize(dm);
            xq = xq_heap.data();
        }
        float xsc = quantize_f32_to_i16(xn_.data(), xq, dm);
        matvec_q8_i16(lw.wq, xq, xsc, q_.data());
        matvec_q8_i16(lw.wk, xq, xsc, k_.data());
        matvec_q8_i16(lw.wv, xq, xsc, v_.data());
    }
#else
    matvec_q8_f32(lw.wq, xn_.data(), q_.data());
    matvec_q8_f32(lw.wk, xn_.data(), k_.data());
    matvec_q8_f32(lw.wv, xn_.data(), v_.data());
#endif

    apply_rope_inplace(q_.data(), hdr_.n_heads, pos);
    apply_rope_inplace(k_.data(), hdr_.n_kv_heads, pos);

    float* kc = k_cache_[layer_idx].data();
    float* vc = v_cache_[layer_idx].data();
    std::memcpy(kc + static_cast<size_t>(pos) * kv, k_.data(), static_cast<size_t>(kv) * sizeof(float));
    std::memcpy(vc + static_cast<size_t>(pos) * kv, v_.data(), static_cast<size_t>(kv) * sizeof(float));

    const int seq_len = pos + 1;
    for (uint32_t h = 0; h < hdr_.n_heads; ++h) {
        const uint32_t kvh = h / n_rep;
        const float* qh = q_.data() + static_cast<size_t>(h) * hd;

        float max_s = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < seq_len; ++t) {
            const float* kh = kc + static_cast<size_t>(t) * kv + static_cast<size_t>(kvh) * hd;
            float sc = dot_f32(qh, kh, hd) * attn_scale;
            scores_[static_cast<size_t>(t)] = sc;
            if (sc > max_s) max_s = sc;
        }

        float sum_e = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            float e = std::exp(scores_[static_cast<size_t>(t)] - max_s);
            scores_[static_cast<size_t>(t)] = e;
            sum_e += e;
        }
        const float inv_sum = 1.0f / sum_e;

        float* oh = attn_out_.data() + static_cast<size_t>(h) * hd;
        std::memset(oh, 0, static_cast<size_t>(hd) * sizeof(float));
        for (int t = 0; t < seq_len; ++t) {
            const float p = scores_[static_cast<size_t>(t)] * inv_sum;
            const float* vh = vc + static_cast<size_t>(t) * kv + static_cast<size_t>(kvh) * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                oh[d] += p * vh[d];
            }
        }
    }

    matvec_q8_f32(lw.wo, attn_out_.data(), proj_.data());
    for (uint32_t i = 0; i < dm; ++i) x_[i] += proj_[i];

    rmsnorm_f32(x_.data(), lw.ffn_norm.data(), xn_.data(), dm, hdr_.rms_eps);
#if defined(__AVX2__)
    {
        alignas(32) int16_t xq_buf[2048];
        std::vector<int16_t> xq_heap;
        int16_t* xq = xq_buf;
        if (dm > 2048) {
            xq_heap.resize(dm);
            xq = xq_heap.data();
        }
        float xsc = quantize_f32_to_i16(xn_.data(), xq, dm);
        matvec_q8_i16(lw.w_gate, xq, xsc, gate_.data());
        matvec_q8_i16(lw.w_up, xq, xsc, up_.data());
    }
#else
    matvec_q8_f32(lw.w_gate, xn_.data(), gate_.data());
    matvec_q8_f32(lw.w_up, xn_.data(), up_.data());
#endif

    for (uint32_t i = 0; i < ff; ++i) {
        float g = gate_[i];
        float silu = g / (1.0f + std::exp(-g));
        gate_[i] = silu * up_[i];
    }

    matvec_q8_f32(lw.w_down, gate_.data(), proj_.data());
    for (uint32_t i = 0; i < dm; ++i) x_[i] += proj_[i];
}

void SlmRuntime::run_layer_batch4(uint32_t layer_idx, int start_pos) {
    const auto& lw = layers_[layer_idx];
    const uint32_t dm = hdr_.d_model;
    const uint32_t kv = hdr_.kv_dim();
    const uint32_t ff = hdr_.d_ff;
    const uint32_t hd = hdr_.head_dim();
    const uint32_t n_rep = hdr_.n_rep();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    for (uint32_t b = 0; b < 4; ++b) {
        rmsnorm_f32(bx_.data() + static_cast<size_t>(b) * dm, lw.attn_norm.data(),
                    bxn_.data() + static_cast<size_t>(b) * dm, dm, hdr_.rms_eps);
    }

#if defined(__AVX2__)
    {
        alignas(32) int16_t xq_buf[4 * 2048];
        std::vector<int16_t> xq_heap;
        int16_t* xq = xq_buf;
        if (dm > 2048) {
            xq_heap.resize(static_cast<size_t>(4) * dm);
            xq = xq_heap.data();
        }
        float xs[4];
        for (uint32_t b = 0; b < 4; ++b) {
            xs[b] = quantize_f32_to_i16(bxn_.data() + static_cast<size_t>(b) * dm, xq + static_cast<size_t>(b) * dm, dm);
        }
        matmul_q8_i16_batch4(lw.wq, xq, xs, bq_.data());
        matmul_q8_i16_batch4(lw.wk, xq, xs, bk_.data());
        matmul_q8_i16_batch4(lw.wv, xq, xs, bv_.data());
    }
#else
    matmul_q8_f32_batch4(lw.wq, bxn_.data(), bq_.data());
    matmul_q8_f32_batch4(lw.wk, bxn_.data(), bk_.data());
    matmul_q8_f32_batch4(lw.wv, bxn_.data(), bv_.data());
#endif

    float* kc = k_cache_[layer_idx].data();
    float* vc = v_cache_[layer_idx].data();

    for (uint32_t b = 0; b < 4; ++b) {
        int pos = start_pos + static_cast<int>(b);
        float* qb = bq_.data() + static_cast<size_t>(b) * dm;
        float* kb = bk_.data() + static_cast<size_t>(b) * kv;
        float* vb = bv_.data() + static_cast<size_t>(b) * kv;

        apply_rope_inplace(qb, hdr_.n_heads, pos);
        apply_rope_inplace(kb, hdr_.n_kv_heads, pos);

        std::memcpy(kc + static_cast<size_t>(pos) * kv, kb, static_cast<size_t>(kv) * sizeof(float));
        std::memcpy(vc + static_cast<size_t>(pos) * kv, vb, static_cast<size_t>(kv) * sizeof(float));

        const int seq_len = pos + 1;
        for (uint32_t h = 0; h < hdr_.n_heads; ++h) {
            const uint32_t kvh = h / n_rep;
            const float* qh = qb + static_cast<size_t>(h) * hd;

            float max_s = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < seq_len; ++t) {
                const float* kh = kc + static_cast<size_t>(t) * kv + static_cast<size_t>(kvh) * hd;
                float sc = dot_f32(qh, kh, hd) * attn_scale;
                scores_[static_cast<size_t>(t)] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                float e = std::exp(scores_[static_cast<size_t>(t)] - max_s);
                scores_[static_cast<size_t>(t)] = e;
                sum_e += e;
            }
            const float inv_sum = 1.0f / sum_e;
            float* oh = battn_.data() + static_cast<size_t>(b) * dm + static_cast<size_t>(h) * hd;
            std::memset(oh, 0, static_cast<size_t>(hd) * sizeof(float));
            for (int t = 0; t < seq_len; ++t) {
                const float p = scores_[static_cast<size_t>(t)] * inv_sum;
                const float* vh = vc + static_cast<size_t>(t) * kv + static_cast<size_t>(kvh) * hd;
                for (uint32_t d = 0; d < hd; ++d) {
                    oh[d] += p * vh[d];
                }
            }
        }
    }

    matmul_q8_f32_batch4(lw.wo, battn_.data(), bproj_.data());
    for (size_t i = 0; i < static_cast<size_t>(4) * dm; ++i) bx_[i] += bproj_[i];

    for (uint32_t b = 0; b < 4; ++b) {
        rmsnorm_f32(bx_.data() + static_cast<size_t>(b) * dm, lw.ffn_norm.data(),
                    bxn_.data() + static_cast<size_t>(b) * dm, dm, hdr_.rms_eps);
    }
#if defined(__AVX2__)
    {
        alignas(32) int16_t xq_buf[4 * 2048];
        std::vector<int16_t> xq_heap;
        int16_t* xq = xq_buf;
        if (dm > 2048) {
            xq_heap.resize(static_cast<size_t>(4) * dm);
            xq = xq_heap.data();
        }
        float xs[4];
        for (uint32_t b = 0; b < 4; ++b) {
            xs[b] = quantize_f32_to_i16(bxn_.data() + static_cast<size_t>(b) * dm, xq + static_cast<size_t>(b) * dm, dm);
        }
        matmul_q8_i16_batch4(lw.w_gate, xq, xs, bgate_.data());
        matmul_q8_i16_batch4(lw.w_up, xq, xs, bup_.data());
    }
#else
    matmul_q8_f32_batch4(lw.w_gate, bxn_.data(), bgate_.data());
    matmul_q8_f32_batch4(lw.w_up, bxn_.data(), bup_.data());
#endif

    for (size_t i = 0; i < static_cast<size_t>(4) * ff; ++i) {
        float g = bgate_[i];
        bgate_[i] = (g / (1.0f + std::exp(-g))) * bup_[i];
    }

    matmul_q8_f32_batch4(lw.w_down, bgate_.data(), bproj_.data());
    for (size_t i = 0; i < static_cast<size_t>(4) * dm; ++i) bx_[i] += bproj_[i];
}

const std::vector<float>& SlmRuntime::forward_token(int token_id, int pos, bool compute_logits) {
    const uint32_t dm = hdr_.d_model;
    const uint32_t tid = (token_id >= 0 && static_cast<uint32_t>(token_id) < hdr_.vocab_size)
                             ? static_cast<uint32_t>(token_id)
                             : 0;
    const int8_t* erow = tok_emb_.weights.data() + static_cast<size_t>(tid) * dm;
    const float esc = tok_emb_.scales[tid];
    for (uint32_t i = 0; i < dm; ++i) {
        x_[i] = static_cast<float>(erow[i]) * esc;
    }

    for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
        run_layer_single(l, pos);
    }

    if (compute_logits) {
        rmsnorm_f32(x_.data(), final_norm_.data(), xn_.data(), dm, hdr_.rms_eps);
        matvec_q8_f32(tok_emb_, xn_.data(), logits_.data());
    }
    return logits_;
}

const std::vector<float>& SlmRuntime::prefill(const std::vector<int>& prompt_ids) {
    const uint32_t dm = hdr_.d_model;
    const size_t n = std::min(prompt_ids.size(), static_cast<size_t>(hdr_.max_seq_len));
    if (n == 0) return logits_;

    size_t pos = 0;
    // Batched 4-token prefill for prompt chunks
    while (pos + 4 <= n) {
        for (uint32_t b = 0; b < 4; ++b) {
            int raw_id = prompt_ids[pos + b];
            uint32_t tid = (raw_id >= 0 && static_cast<uint32_t>(raw_id) < hdr_.vocab_size)
                               ? static_cast<uint32_t>(raw_id)
                               : 0;
            const int8_t* erow = tok_emb_.weights.data() + static_cast<size_t>(tid) * dm;
            const float esc = tok_emb_.scales[tid];
            float* dst = bx_.data() + static_cast<size_t>(b) * dm;
            for (uint32_t i = 0; i < dm; ++i) {
                dst[i] = static_cast<float>(erow[i]) * esc;
            }
        }
        for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
            run_layer_batch4(l, static_cast<int>(pos));
        }
        pos += 4;
    }

    if (pos == n) {
        std::memcpy(x_.data(), bx_.data() + static_cast<size_t>(3) * dm, static_cast<size_t>(dm) * sizeof(float));
        rmsnorm_f32(x_.data(), final_norm_.data(), xn_.data(), dm, hdr_.rms_eps);
        matvec_q8_f32(tok_emb_, xn_.data(), logits_.data());
        return logits_;
    }

    for (; pos < n; ++pos) {
        bool last = (pos + 1 == n);
        forward_token(prompt_ids[pos], static_cast<int>(pos), last);
    }
    return logits_;
}

std::vector<int> SlmRuntime::generate(
    const std::vector<int>& prompt_ids,
    int max_new_tokens,
    float temperature,
    uint64_t seed) {
    std::vector<int> generated;
    if (prompt_ids.empty() || max_new_tokens <= 0) return generated;

    std::mt19937_64 rng(seed);
    auto select_token = [&](const std::vector<float>& logits) -> int {
        if (temperature <= 1e-6f) {
            int best_id = 0;
            float best_val = logits[0];
            for (size_t i = 1; i < logits.size(); ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = static_cast<int>(i);
                }
            }
            return best_id;
        }
        float max_v = *std::max_element(logits.begin(), logits.end());
        double sum = 0.0;
        std::vector<double> probs(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            double p = std::exp(static_cast<double>(logits[i] - max_v) / static_cast<double>(temperature));
            probs[i] = p;
            sum += p;
        }
        std::uniform_real_distribution<double> dist(0.0, sum);
        double r = dist(rng);
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= r) return static_cast<int>(i);
        }
        return static_cast<int>(probs.size() - 1);
    };

    const size_t clamped_prompt = std::min(prompt_ids.size(), static_cast<size_t>(hdr_.max_seq_len));
    std::vector<int> p_ids(prompt_ids.begin(), prompt_ids.begin() + static_cast<std::ptrdiff_t>(clamped_prompt));

    const auto& first_logits = prefill(p_ids);
    int next_id = select_token(first_logits);
    int pos = static_cast<int>(p_ids.size());

    generated.reserve(static_cast<size_t>(max_new_tokens));
    for (int step = 0; step < max_new_tokens; ++step) {
        if (next_id == TOK_EOS || pos >= static_cast<int>(hdr_.max_seq_len)) break;
        generated.push_back(next_id);
        const auto& step_logits = forward_token(next_id, pos, true);
        ++pos;
        next_id = select_token(step_logits);
    }
    return generated;
}

ExplainOutput SlmRuntime::explain_facts_json(
    const std::string& facts_json,
    int max_new_tokens,
    float temperature,
    uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    ExplainOutput res;

    ParsedExplainFacts facts;
    std::string parse_err;
    if (!parse_explain_facts_json(facts_json, facts, &parse_err)) {
        res.used_fallback = true;
        res.fail_reason = "json_parse_error:" + parse_err;
        res.comment = "Move selected.";
        res.thinking = res.comment;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    std::string prompt = facts.format_prompt();
    std::vector<int> prompt_ids = tokenizer_.encode_prompt(prompt);
    res.prompt_tokens = static_cast<int>(prompt_ids.size());

    std::vector<int> gen_ids = generate(prompt_ids, max_new_tokens, temperature, seed);
    res.generated_tokens = static_cast<int>(gen_ids.size());
    res.raw_generated = sanitize_ascii_comment(tokenizer_.decode(gen_ids, true));

    std::string fail_reason;
    if (check_factual_consistency(facts, res.raw_generated, &fail_reason)) {
        res.comment = res.raw_generated;
        res.used_fallback = false;
    } else {
        res.used_fallback = true;
        res.fail_reason = fail_reason;
        res.comment = sanitize_ascii_comment(
            facts.plain_template.empty() ? (facts.move_san + " is the selected move.") : facts.plain_template);
    }

    std::ostringstream think;
    think << "MOVE: " << facts.move_san << " (" << facts.move_uci << ")\n";
    think << "EXPLANATION: " << res.comment << "\n";
    if (!facts.pv_san.empty()) {
        think << "PV:";
        for (const auto& pm : facts.pv_san) think << " " << pm;
        think << "\n";
    }
    think << "SOURCE: " << (res.used_fallback ? "plain_template_fallback" : "vijo_explainer_slm") << "\n";
    res.thinking = think.str();

    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace vijo_slm
