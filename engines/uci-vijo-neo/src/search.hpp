#pragma once

#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "position.hpp"
#include "tt.hpp"
#include "types.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vijo {

struct SearchLimits {
    int wtime = -1;
    int btime = -1;
    int winc = 0;
    int binc = 0;
    int movestogo = 0;
    int movetime = -1;
    int depth = MAX_PLY - 1;
    uint64_t nodes = 0;
    bool infinite = false;
    int move_overhead = 20;
};

struct SearchResult {
    Move best_move = MOVE_NONE;
    int score = 0;
    int depth = 0;
    int seldepth = 0;
    uint64_t nodes = 0;
    uint64_t time_ms = 0;
};

double get_rss_mb();

class Searcher {
public:
    Searcher(TranspositionTable& tt, std::atomic<bool>& stop_flag);

    void clear();
    void set_threads(int threads);
    int threads() const { return threads_; }
    void set_root_priors(const Move* moves, const float* priors, int count);
    void clear_root_priors();
    bool set_eval_file(const std::string& path, std::string* error_out = nullptr);
    bool auto_load_eval_file(const std::string& argv0 = "");
    void set_use_nnue(bool enable);
    bool use_nnue() const { return use_nnue_; }
    bool nnue_active() const { return use_nnue_ && nnue_weights_ != nullptr; }
    std::shared_ptr<const nnue::NnueWeights> nnue_weights() const { return nnue_weights_; }

    SearchResult go(Position pos, const SearchLimits& limits, bool silent = false);

private:
    static constexpr size_t CORR_HIST_SIZE = 16384;
    static constexpr size_t CORR_HIST_MASK = CORR_HIST_SIZE - 1;
    static constexpr size_t PAWN_HIST_SIZE = 128;
    static constexpr size_t PAWN_HIST_MASK = PAWN_HIST_SIZE - 1;
    static constexpr size_t RES_CACHE_SIZE = 32768; // 32K * 8B = 256 KB (L2-resident)
    static constexpr size_t RES_CACHE_MASK = RES_CACHE_SIZE - 1;
    static constexpr int16_t RES_CACHE_EMPTY = 32767;

    struct StackEntry {
        int static_eval = SCORE_NONE;
        int corr_abs = 0;
        Move excluded = MOVE_NONE;
        Move current_move = MOVE_NONE;
        int moved_piece = -1;
        Square moved_to = SQ_NONE;
        int double_extensions = 0;
        int cutoff_cnt = 0;
        uint8_t moved_from_att = 0;
        uint8_t moved_to_att = 0;
    };

    struct WorkerState {
        Evaluator eval;
        std::unique_ptr<nnue::NnueAccStack> nnue_stack;
        std::shared_ptr<const nnue::NnueWeights> active_nnue;
        const nnue::NnueWeights* res_cache_weights = nullptr;
        std::unique_ptr<uint64_t[]> res_cache;
        int16_t history[COLOR_NB][SQ_NB][SQ_NB][2][2] = {};
        int16_t cap_hist[12][SQ_NB][PIECE_TYPE_NB] = {};
        std::unique_ptr<int16_t[]> pawn_hist;
        std::unique_ptr<int16_t[]> cont_hist;
        int16_t pawn_corr[COLOR_NB][CORR_HIST_SIZE] = {};
        int16_t non_pawn_corr[COLOR_NB][COLOR_NB][CORR_HIST_SIZE] = {};
        int16_t minor_corr[COLOR_NB][CORR_HIST_SIZE] = {};
        int16_t major_corr[COLOR_NB][CORR_HIST_SIZE] = {};
        std::unique_ptr<int16_t[]> cont_corr;
        Move killers[MAX_PLY + 4][2] = {};
        Move countermoves[12][SQ_NB] = {};
        Move pv_table[MAX_PLY + 1][MAX_PLY + 1] = {};
        int pv_length[MAX_PLY + 1] = {};
        StackEntry stack_buf[MAX_PLY + 12] = {};
        uint64_t nodes = 0;
        int seldepth = 0;
        int completed_depth = 0;
        int nmp_min_ply = 0;
        uint64_t root_nodes[SQ_NB][SQ_NB] = {};
        bool is_main = true;
        int thread_id = 0;
        Move best_move = MOVE_NONE;
        int best_score = 0;
        alignas(64) std::atomic<uint64_t> shared_nodes{0};

        WorkerState();
        void clear();
        void sync_nnue_weights(const std::shared_ptr<const nnue::NnueWeights>& w);
        int16_t& pawn_hist_entry(size_t pawn_idx, int piece_idx, Square to);
        int16_t pawn_hist_value(size_t pawn_idx, int piece_idx, Square to) const;
        int16_t& cont_entry(int p1, Square to1, int p2, Square to2);
        int16_t cont_value(int p1, Square to1, int p2, Square to2) const;
        int16_t& cont_corr_entry(int p2, Square to2, int p1, Square to1);
        int16_t cont_corr_value(int p2, Square to2, int p1, Square to1) const;
    };

    static void init_lmr_table();

    void ensure_helper_workers();
    uint64_t total_nodes() const;
    void run_helper(WorkerState& w, Position pos, int max_depth,
                    const std::shared_ptr<const nnue::NnueWeights>& search_nnue);

    void check_time(WorkerState& w);
    int elapsed_ms() const;

    int evaluate_raw(WorkerState& w, const Position& pos, int ply) const;
    int evaluate_raw(WorkerState& w, const Position& pos, int ply, int alpha, int beta, bool* was_lazy,
                     int res_alpha = -SCORE_INF, int res_beta = SCORE_INF) const;
    int adjust_eval(const WorkerState& w, const Position& pos, int raw_eval, const StackEntry* ss = nullptr,
                    int* corr_out = nullptr) const;
    void update_corr_hist(WorkerState& w, const Position& pos, int depth, int static_eval, int best_score, const StackEntry* ss);

    int qsearch(WorkerState& w, Position& pos, int alpha, int beta, int ply, StackEntry* ss, int qs_ply = 0);
    int negamax(WorkerState& w, Position& pos, int depth, int alpha, int beta, int ply, bool pv_node, StackEntry* ss, bool cut_node, bool in_check);

    void score_moves(WorkerState& w, const Position& pos, const MoveList& list, int* scores, Move tt_move, int ply, const StackEntry* ss) const;
    void score_captures(const WorkerState& w, const Position& pos, const MoveList& list, int* scores) const;
    void score_quiets(const WorkerState& w, const Position& pos, const MoveList& list, int* scores, const StackEntry* ss) const;
    void apply_root_prior_bonuses(const MoveList& list, int* scores, bool evasions) const;
    int root_policy_rank(Move m, float* prob_out = nullptr) const;
    static void pick_next_move(MoveList& list, int* scores, int idx);

    static void update_history_entry(int16_t& entry, int bonus);
    void update_capture_histories(WorkerState& w, const Position& pos, Move best, const Move* caps, int cap_cnt, int bonus, int malus);

    struct RootPriorEntry {
        Move move = MOVE_NONE;
        int bonus = 0;
    };

    TranspositionTable& tt_;
    std::atomic<bool>& stop_flag_;
    WorkerState main_worker_;
    std::vector<std::unique_ptr<WorkerState>> helper_workers_;
    int threads_ = 1;
    std::string eval_file_;
    std::shared_ptr<const nnue::NnueWeights> nnue_weights_;
    bool use_nnue_ = true;
    RootPriorEntry root_priors_[MAX_MOVES] = {};
    int root_prior_count_ = 0;
    Move root_top_policy_[3] = {MOVE_NONE, MOVE_NONE, MOVE_NONE};
    float root_top_policy_prob_[3] = {0.0f, 0.0f, 0.0f};
    int root_top_policy_count_ = 0;

    std::chrono::steady_clock::time_point start_time_;
    int64_t soft_limit_ms_ = 0;
    int64_t hard_limit_ms_ = 0;
    uint64_t max_nodes_ = 0;
    bool use_time_limit_ = false;
    bool use_soft_limit_ = false;
    std::atomic<int> main_completed_depth_{0};
};

} // namespace vijo
