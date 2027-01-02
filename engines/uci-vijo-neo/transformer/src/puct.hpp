#pragma once

#include "eval.hpp"
#include "position.hpp"
#include "search.hpp"
#include "slm_runtime.hpp"
#include "transformer.hpp"
#include "tt.hpp"
#include "types.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vijo::tf {

enum class SearchMode {
    Hybrid,
    Puct,
};

struct PuctConfig {
    SearchMode search_mode = SearchMode::Hybrid;
    uint64_t max_nodes = 256;
    bool zero_search = false;
    float cpuct = 1.75f;
    float fpu_reduction = 0.33f;
    int tactical_guard_depth = 3;
    int threads = 1;
    bool explain_moves = true;
};

struct PolicyEntry {
    Move move = MOVE_NONE;
    float prior = 0.0f;
    uint32_t visits = 0;
    float q = 0.0f;
};

struct PuctResult {
    Move best_move = MOVE_NONE;
    int score_cp = 0;
    int mate_in = 0; // >0 forced mate for us, <0 forced mated, 0 = normal
    std::array<int, 3> wdl_permille{0, 1000, 0}; // [Win, Draw, Loss] UCI order!
    float mlh = 40.0f;
    int depth = 1;
    int seldepth = 1;
    uint64_t nodes = 0;
    uint64_t time_ms = 0;
    std::vector<Move> pv;
    std::vector<PolicyEntry> top_policy;
    Move runner_up_move = MOVE_NONE;
    int runner_up_score = SCORE_NONE;
    float chosen_policy_prob = -1.0f;
    bool tactical_override = false;
    bool tf_hybrid_pick = false;
    uint64_t tf_eval_ms = 0;
    std::string model_label = "fallback_hce";
};

class PuctSearcher {
public:
    explicit PuctSearcher(std::atomic<bool>& stop_flag);

    void clear();
    void request_stop();
    void set_hash_mb(int mb);
    bool load_model(const std::string& path, std::string* error_out = nullptr);
    bool auto_load_model(const std::string& argv0 = "");
    std::shared_ptr<const TransformerWeights> weights() const { return weights_; }
    const std::string& model_path() const { return model_path_; }

    bool load_explainer_model(const std::string& path, std::string* error_out = nullptr);
    bool auto_load_explainer_model(const std::string& argv0 = "");
    bool explainer_loaded() const { return slm_runtime_ != nullptr; }
    const std::string& explainer_model_path() const { return explainer_model_path_; }

    bool set_eval_file(const std::string& path, std::string* error_out = nullptr);
    bool auto_load_eval_file(const std::string& argv0 = "");
    void set_use_nnue(bool enable);
    bool use_nnue() const { return guard_searcher_.use_nnue(); }
    bool nnue_active() const { return guard_searcher_.nnue_active(); }
    const std::string& eval_file_path() const { return eval_file_path_; }

    PuctResult search(
        Position pos,
        const SearchLimits& limits,
        const PuctConfig& cfg,
        bool silent = false
    );

private:
    struct Node {
        uint32_t visits = 0;
        double w_sum = 0.0;
        double mlh_sum = 0.0;
        float nn_value = 0.0f;
        std::array<float, 3> nn_wdl{0.0f, 1.0f, 0.0f}; // [Loss, Draw, Win]
        float nn_mlh = 40.0f;
        uint32_t first_edge = 0;
        uint16_t num_edges = 0;
        bool expanded = false;
        bool terminal = false;
        float terminal_value = 0.0f;

        float mean_q() const { return visits > 0 ? static_cast<float>(w_sum / static_cast<double>(visits)) : nn_value; }
        float mean_mlh() const { return visits > 0 ? static_cast<float>(mlh_sum / static_cast<double>(visits)) : nn_mlh; }
    };

    struct Edge {
        Move move = MOVE_NONE;
        float prior = 0.0f;
        int32_t child = -1;
        bool allows_mate1 = false;
        int16_t tactical_delta_cp = 0;
    };

    void evaluate_and_expand(int32_t node_idx, Position& pos, bool is_root, int tactical_guard_depth);
    void annotate_root_tactics(int32_t root_idx, Position& pos, int tactical_guard_depth);
    Move find_mate_in_1(Position& pos) const;
    bool opponent_has_mate_in_1(Position& pos) const;
    int quick_tactical_eval_cp(Position& pos, int depth, uint64_t nodes);
    std::vector<Move> extract_pv(int32_t root_idx, int max_len = 8) const;
    std::vector<Move> extract_tt_pv(Position pos, Move root_move, int max_len = 8) const;
    PuctResult search_hybrid(
        Position pos,
        const SearchLimits& limits,
        const PuctConfig& cfg,
        bool silent,
        std::chrono::steady_clock::time_point t0
    );
    void emit_move_explanation(const Position& pos, const PuctResult& res);

    std::atomic<bool>& stop_flag_;
    std::atomic<bool> guard_stop_{false};
    TranspositionTable guard_tt_;
    Searcher guard_searcher_;
    Evaluator fallback_eval_;
    EvalScratch scratch_;
    std::shared_ptr<const TransformerWeights> weights_;
    std::string model_path_;
    std::string eval_file_path_;
    std::unique_ptr<vijo_slm::SlmRuntime> slm_runtime_;
    std::string explainer_model_path_;

    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    int last_tf_ms_ = 150;
};

} // namespace vijo::tf
