#pragma once

#include "position.hpp"
#include "types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vijo::tf {

constexpr int NUM_SQUARES = 64;
constexpr int IN_FEATURES = 20;
constexpr float RMS_EPS = 1e-5f;
constexpr float EVAL_SCALE_CP = 200.0f;

struct ModelConfig {
    uint32_t d_model = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t d_ff = 0;
    uint32_t smolgen_dim = 0;
    uint32_t d_pol = 0;
    uint32_t d_val = 0;
    uint32_t d_mlh = 0;
    uint32_t in_features = IN_FEATURES;
    uint32_t flags = 0;

    uint32_t head_dim() const { return n_heads > 0 ? (d_model / n_heads) : 0; }
    std::string preset_name() const;
};

struct QuantLinear {
    int out_dim = 0;
    int in_dim = 0;
    bool has_bias = false;
    std::vector<int8_t> q;
    std::vector<float> scale;
    std::vector<float> bias;
};

struct QuantBlock {
    std::vector<float> norm1_w;
    QuantLinear qkv;
    QuantLinear smol1;
    QuantLinear smol2;
    QuantLinear attn_out;
    std::vector<float> norm2_w;
    QuantLinear ffn_gate;
    QuantLinear ffn_up;
    QuantLinear ffn_down;
};

struct TransformerWeights {
    ModelConfig cfg;
    QuantLinear in_proj;
    std::vector<float> pos_emb; // [64 * d_model]
    QuantLinear smol_basis;     // [4096, smolgen_dim]
    std::vector<QuantBlock> blocks;
    std::vector<float> final_norm_w;
    QuantLinear pol_q;
    QuantLinear pol_k;
    QuantLinear pol_promo;
    QuantLinear val_pool;
    QuantLinear val_fc1;
    QuantLinear val_fc2;
    QuantLinear mlh_fc1;
    QuantLinear mlh_fc2;
    size_t file_bytes = 0;
};

struct EvalOutput {
    std::array<float, NUM_SQUARES * NUM_SQUARES> from_to_logits{};
    std::array<float, 8 * 3> promo_bias{};
    std::array<float, 3> wdl_logits{}; // [Loss, Draw, Win]
    std::array<float, 3> wdl_probs{};  // [Loss, Draw, Win]
    float value = 0.0f;                // P(Win) - P(Loss) in [-1, 1]
    float mlh = 40.0f;                 // predicted remaining plies
};

struct EvalScratch {
    std::vector<float> tokens;     // [64 * 20]
    std::vector<float> x;          // [64 * d_model]
    std::vector<float> h;          // [64 * d_model]
    std::vector<float> qkv;        // [64 * 3 * d_model]
    std::vector<float> ctx;        // [64 * d_model]
    std::vector<float> proj;       // [64 * d_model]
    std::vector<float> ffn_gate;   // [64 * d_ff]
    std::vector<float> ffn_up;     // [64 * d_ff]
    std::vector<float> g_pool;     // [d_model]
    std::vector<float> smol1_out;  // [smolgen_dim]
    std::vector<float> smol2_out;  // [n_heads * smolgen_dim]
    std::vector<float> smol_bias;  // [n_heads * 4096]
    std::vector<float> attn_score; // [4096]
    std::vector<float> pol_q;      // [64 * d_pol]
    std::vector<float> pol_k;      // [64 * d_pol]
    std::vector<float> val_pool_l; // [64]
    std::vector<float> val_pooled; // [d_model]
    std::vector<float> vh;         // [d_val]
    std::vector<float> mh;         // [d_mlh]

    void ensure(const ModelConfig& cfg);
};

const char* simd_backend_name();

std::shared_ptr<const TransformerWeights> load_vtf(const std::string& path, std::string* error_out = nullptr);

void position_to_tokens(const Position& pos, float* out_tokens);

void forward(const TransformerWeights& w, const Position& pos, EvalScratch& scratch, EvalOutput& out);

float move_logit(const EvalOutput& out, Move m, Color stm);

int value_to_cp(float value);

} // namespace vijo::tf
