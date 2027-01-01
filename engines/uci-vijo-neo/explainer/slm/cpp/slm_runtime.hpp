#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vijo_slm {

constexpr uint32_t VTOK_VERSION = 1;
constexpr uint32_t VSLM_VERSION = 1;
constexpr uint32_t QUANT_MODE_PER_ROW_INT8 = 1;

constexpr int TOK_PAD = 0;
constexpr int TOK_BOS = 1;
constexpr int TOK_EOS = 2;
constexpr int TOK_FACTS = 3;
constexpr int TOK_EXPLAIN = 4;

struct SlmHeader {
    uint32_t version = 0;
    uint32_t vocab_size = 0;
    uint32_t d_model = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t d_ff = 0;
    uint32_t max_seq_len = 0;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-5f;
    uint32_t quant_mode = 0;
    uint32_t embedded_vtok_bytes = 0;

    uint32_t head_dim() const { return d_model / n_heads; }
    uint32_t kv_dim() const { return n_kv_heads * head_dim(); }
    uint32_t n_rep() const { return n_heads / n_kv_heads; }
};

struct QMatrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> scales;   // [rows]
    std::vector<int8_t> weights; // [rows * cols]
};

struct LayerWeights {
    std::vector<float> attn_norm;
    QMatrix wq;
    QMatrix wk;
    QMatrix wv;
    QMatrix wo;
    std::vector<float> ffn_norm;
    QMatrix w_gate;
    QMatrix w_up;
    QMatrix w_down;
};

class VtokTokenizer {
public:
    bool load_from_bytes(const uint8_t* data, size_t size, std::string* err = nullptr);
    bool load_from_file(const std::string& path, std::string* err = nullptr);

    bool loaded() const { return !id_to_bytes_.empty(); }
    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_bytes_.size()); }

    std::vector<int> encode_text(const std::string& text) const;
    std::vector<int> encode_prompt(const std::string& facts_prompt) const;
    std::string decode(const std::vector<int>& ids, bool skip_special = true) const;

private:
    uint32_t num_special_ = 0;
    std::vector<std::string> special_tokens_;
    std::vector<std::string> id_to_bytes_;
    // Key: (uint64_t(left) << 32) | right -> (rank, new_id)
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> merge_rank_;

    void encode_piece(const uint8_t* ptr, size_t len, std::vector<int>& out) const;
};

struct ParsedRunnerUp {
    std::string move_san;
    int margin_cp = 0;
};

struct ParsedExplainFacts {
    int version = 1;
    std::string move_uci;
    std::string move_san;
    std::optional<int> score_cp;
    std::optional<int> mate_in;
    std::vector<std::string> pv_san;
    std::vector<std::string> tactical_tags;
    std::vector<std::string> positional_tags;
    std::vector<std::string> key_squares;
    std::optional<ParsedRunnerUp> runner_up;
    std::string plain_template;

    std::string format_prompt() const;
};

bool parse_explain_facts_json(const std::string& json_str, ParsedExplainFacts& out, std::string* err = nullptr);

bool check_factual_consistency(
    const ParsedExplainFacts& facts,
    const std::string& explanation,
    std::string* fail_reason = nullptr);

std::string sanitize_ascii_comment(const std::string& text);
std::string base64_encode(const std::string& input);

struct ExplainOutput {
    std::string comment;
    std::string thinking;
    std::string raw_generated;
    std::string fail_reason;
    bool used_fallback = false;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double elapsed_ms = 0.0;
};

class SlmRuntime {
public:
    bool load(const std::string& vslm_path, const std::string& vtok_path = "", std::string* err = nullptr);

    const SlmHeader& header() const { return hdr_; }
    const VtokTokenizer& tokenizer() const { return tokenizer_; }
    size_t param_count() const;

    // Prefill prompt tokens into KV cache and compute logits for the last prompt token.
    const std::vector<float>& prefill(const std::vector<int>& prompt_ids);

    // Run a single autoregressive decode step at position `pos` (updating KV cache).
    const std::vector<float>& forward_token(int token_id, int pos, bool compute_logits = true);

    // Generate up to max_new_tokens given prompt token IDs.
    std::vector<int> generate(
        const std::vector<int>& prompt_ids,
        int max_new_tokens = 45,
        float temperature = 0.0f,
        uint64_t seed = 42);

    // End-to-end grounded explanation from EXPLAIN_FACTS JSON with fallback safety gate.
    ExplainOutput explain_facts_json(
        const std::string& facts_json,
        int max_new_tokens = 45,
        float temperature = 0.0f,
        uint64_t seed = 42);

private:
    SlmHeader hdr_;
    QMatrix tok_emb_;
    std::vector<LayerWeights> layers_;
    std::vector<float> final_norm_;
    VtokTokenizer tokenizer_;

    // Precomputed RoPE tables [max_seq_len * (head_dim / 2)]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    // Preallocated KV caches: [n_layers][max_seq_len * kv_dim]
    std::vector<std::vector<float>> k_cache_;
    std::vector<std::vector<float>> v_cache_;

    // Preallocated single-token scratch buffers
    std::vector<float> x_;
    std::vector<float> xn_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_out_;
    std::vector<float> proj_;
    std::vector<float> gate_;
    std::vector<float> up_;
    std::vector<float> scores_;
    std::vector<float> logits_;

    // Preallocated 4-token batch prefill scratch buffers
    std::vector<float> bx_;
    std::vector<float> bxn_;
    std::vector<float> bq_;
    std::vector<float> bk_;
    std::vector<float> bv_;
    std::vector<float> battn_;
    std::vector<float> bproj_;
    std::vector<float> bgate_;
    std::vector<float> bup_;

    void init_buffers();
    void apply_rope_inplace(float* vec, uint32_t n_heads, int pos) const;
    void run_layer_single(uint32_t layer_idx, int pos);
    void run_layer_batch4(uint32_t layer_idx, int start_pos);
};

} // namespace vijo_slm
