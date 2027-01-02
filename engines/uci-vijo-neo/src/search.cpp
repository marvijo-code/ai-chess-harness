#include "search.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace vijo {

namespace {

constexpr int MAX_HISTORY = 16384;
constexpr int CORR_HIST_SCALE = 128;
constexpr int CORR_HIST_MAX = 16384;
constexpr size_t PAWN_HIST_TOTAL = 128ULL * 12ULL * 64ULL;
constexpr size_t CONT_HIST_SIZE = 12ULL * 64ULL * 12ULL * 64ULL;
constexpr size_t CONT_CORR_SIZE = 6ULL * 64ULL * 12ULL * 64ULL;
constexpr int LMR_SCALE = 64;

constexpr int MVV_VALUE[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 950, 10000};

int LMR_TABLE[64][64] = {};
bool LMR_INITIALIZED = false;

int clamp_eval(int score) {
    return std::clamp(score, SCORE_MATED_IN_MAX_PLY + 1, SCORE_MATE_IN_MAX_PLY - 1);
}

inline int scale_pure_nnue_eval(const Position& pos, int cp) {
    int mat = bb::popcount(pos.pieces(PAWN))
            + 3 * bb::popcount(pos.pieces(KNIGHT) | pos.pieces(BISHOP))
            + 5 * bb::popcount(pos.pieces(ROOK))
            + 9 * bb::popcount(pos.pieces(QUEEN));
    mat = std::min(mat, 84);
    int scale = 768 + 5 * mat; // [0.75x bare endgame .. ~1.13x full board, 1.16x cap]
    int64_t scaled = (static_cast<int64_t>(cp) * scale) / 1024;
    int hmc = pos.halfmove_clock();
    if (hmc > 20) {
        scaled = (scaled * (200 - std::min(hmc, 100))) / 180;
    }
    return clamp_eval(static_cast<int>(std::clamp<int64_t>(
        scaled, SCORE_MATED_IN_MAX_PLY + 1, SCORE_MATE_IN_MAX_PLY - 1)));
}

std::string format_score(int score) {
    if (score >= SCORE_MATE_IN_MAX_PLY) {
        int plies = SCORE_MATE - score;
        int moves = (plies + 1) / 2;
        return "mate " + std::to_string(moves);
    }
    if (score <= SCORE_MATED_IN_MAX_PLY) {
        int plies = SCORE_MATE + score;
        int moves = (plies + 1) / 2;
        return "mate -" + std::to_string(moves);
    }
    return "cp " + std::to_string(score);
}

int score_to_telemetry_cp(int score) {
    if (score >= SCORE_MATE_IN_MAX_PLY) return 30000;
    if (score <= SCORE_MATED_IN_MAX_PLY) return -30000;
    return score;
}

inline int history_bonus(int depth) {
    return std::min(22 * depth * depth + 160 * depth - 130, 2400);
}

inline int history_malus(int depth) {
    return std::min(16 * depth * depth + 120 * depth - 90, 1800);
}

} // namespace

double get_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            unsigned long kb = 0;
            if (std::sscanf(line.c_str() + 6, "%lu", &kb) == 1) {
                return static_cast<double>(kb) / 1024.0;
            }
        }
    }
    return 0.0;
#endif
}

Searcher::WorkerState::WorkerState()
    : nnue_stack(std::make_unique<nnue::NnueAccStack>()),
      res_cache(std::make_unique<uint64_t[]>(RES_CACHE_SIZE)),
      pawn_hist(std::make_unique<int16_t[]>(PAWN_HIST_TOTAL)),
      cont_hist(std::make_unique<int16_t[]>(CONT_HIST_SIZE)),
      cont_corr(std::make_unique<int16_t[]>(CONT_CORR_SIZE)) {
    clear();
}

void Searcher::WorkerState::clear() {
    eval.clear_pawn_hash();
    std::fill_n(res_cache.get(), RES_CACHE_SIZE, static_cast<uint64_t>(static_cast<uint16_t>(RES_CACHE_EMPTY)));
    res_cache_weights = nullptr;
    std::memset(history, 0, sizeof(history));
    std::memset(cap_hist, 0, sizeof(cap_hist));
    std::memset(pawn_hist.get(), 0, PAWN_HIST_TOTAL * sizeof(int16_t));
    std::memset(cont_hist.get(), 0, CONT_HIST_SIZE * sizeof(int16_t));
    std::memset(pawn_corr, 0, sizeof(pawn_corr));
    std::memset(non_pawn_corr, 0, sizeof(non_pawn_corr));
    std::memset(minor_corr, 0, sizeof(minor_corr));
    std::memset(major_corr, 0, sizeof(major_corr));
    std::memset(cont_corr.get(), 0, CONT_CORR_SIZE * sizeof(int16_t));
    std::memset(killers, 0, sizeof(killers));
    std::memset(countermoves, 0, sizeof(countermoves));
    std::memset(pv_table, 0, sizeof(pv_table));
    std::memset(pv_length, 0, sizeof(pv_length));
    std::memset(root_nodes, 0, sizeof(root_nodes));
    nodes = 0;
    seldepth = 0;
    completed_depth = 0;
    nmp_min_ply = 0;
    best_move = MOVE_NONE;
    best_score = 0;
    shared_nodes.store(0, std::memory_order_relaxed);
}

void Searcher::WorkerState::sync_nnue_weights(const std::shared_ptr<const nnue::NnueWeights>& w) {
    active_nnue = w;
    const nnue::NnueWeights* ptr = w.get();
    if (ptr != res_cache_weights) {
        std::fill_n(res_cache.get(), RES_CACHE_SIZE, static_cast<uint64_t>(static_cast<uint16_t>(RES_CACHE_EMPTY)));
        if (nnue_stack) nnue_stack->invalidate_finny();
        res_cache_weights = ptr;
    }
}

int16_t& Searcher::WorkerState::pawn_hist_entry(size_t pawn_idx, int piece_idx, Square to) {
    size_t idx = (pawn_idx * 12ULL + static_cast<size_t>(piece_idx)) * 64ULL + static_cast<size_t>(to);
    return pawn_hist[idx];
}

int16_t Searcher::WorkerState::pawn_hist_value(size_t pawn_idx, int piece_idx, Square to) const {
    if (piece_idx < 0 || to == SQ_NONE) return 0;
    size_t idx = (pawn_idx * 12ULL + static_cast<size_t>(piece_idx)) * 64ULL + static_cast<size_t>(to);
    return pawn_hist[idx];
}

int16_t& Searcher::WorkerState::cont_entry(int p1, Square to1, int p2, Square to2) {
    size_t idx = (((static_cast<size_t>(p1) * 64ULL + static_cast<size_t>(to1)) * 12ULL +
                   static_cast<size_t>(p2)) * 64ULL + static_cast<size_t>(to2));
    return cont_hist[idx];
}

int16_t Searcher::WorkerState::cont_value(int p1, Square to1, int p2, Square to2) const {
    if (p1 < 0 || to1 == SQ_NONE || p2 < 0 || to2 == SQ_NONE) return 0;
    size_t idx = (((static_cast<size_t>(p1) * 64ULL + static_cast<size_t>(to1)) * 12ULL +
                   static_cast<size_t>(p2)) * 64ULL + static_cast<size_t>(to2));
    return cont_hist[idx];
}

int16_t& Searcher::WorkerState::cont_corr_entry(int p2, Square to2, int p1, Square to1) {
    size_t pt2 = static_cast<size_t>(p2 % 6);
    size_t idx = (((pt2 * 64ULL + static_cast<size_t>(to2)) * 12ULL +
                   static_cast<size_t>(p1)) * 64ULL + static_cast<size_t>(to1));
    return cont_corr[idx];
}

int16_t Searcher::WorkerState::cont_corr_value(int p2, Square to2, int p1, Square to1) const {
    if (p2 < 0 || to2 == SQ_NONE || p1 < 0 || to1 == SQ_NONE) return 0;
    size_t pt2 = static_cast<size_t>(p2 % 6);
    size_t idx = (((pt2 * 64ULL + static_cast<size_t>(to2)) * 12ULL +
                   static_cast<size_t>(p1)) * 64ULL + static_cast<size_t>(to1));
    return cont_corr[idx];
}

void Searcher::init_lmr_table() {
    if (LMR_INITIALIZED) return;
    for (int d = 1; d < 64; ++d) {
        for (int m = 1; m < 64; ++m) {
            LMR_TABLE[d][m] = static_cast<int>(
                (0.90 + std::log(static_cast<double>(d)) *
                        std::log(static_cast<double>(m)) / 1.92) * LMR_SCALE);
        }
    }
    LMR_INITIALIZED = true;
}

Searcher::Searcher(TranspositionTable& tt, std::atomic<bool>& stop_flag)
    : tt_(tt), stop_flag_(stop_flag) {
    init_lmr_table();
}

void Searcher::clear() {
    main_worker_.clear();
    for (auto& hw : helper_workers_) {
        hw->clear();
    }
    clear_root_priors();
}

void Searcher::set_root_priors(const Move* moves, const float* priors, int count) {
    root_top_policy_count_ = 0;
    for (int k = 0; k < 3; ++k) {
        root_top_policy_[k] = MOVE_NONE;
        root_top_policy_prob_[k] = 0.0f;
    }
    if (!moves || !priors || count <= 0) {
        root_prior_count_ = 0;
        return;
    }
    int n = std::min(count, MAX_MOVES);
    int out = 0;
    for (int i = 0; i < n; ++i) {
        Move m = moves[i];
        float p = priors[i];
        if (m == MOVE_NONE || !(p > 0.0f)) continue;
        float clamped_p = std::clamp(p, 0.0f, 1.0f);
        int bonus = static_cast<int>(std::lround(clamped_p * 24000.0f));
        if (bonus > 0) {
            root_priors_[out++] = {m, bonus};
        }
        // Maintain top-3 root policy moves sorted descending by prior
        for (int k = 0; k < 3; ++k) {
            if (clamped_p > root_top_policy_prob_[k]) {
                for (int s = 2; s > k; --s) {
                    root_top_policy_[s] = root_top_policy_[s - 1];
                    root_top_policy_prob_[s] = root_top_policy_prob_[s - 1];
                }
                root_top_policy_[k] = m;
                root_top_policy_prob_[k] = clamped_p;
                if (root_top_policy_count_ < 3) ++root_top_policy_count_;
                break;
            }
        }
    }
    root_prior_count_ = out;
}

void Searcher::clear_root_priors() {
    root_prior_count_ = 0;
    root_top_policy_count_ = 0;
    for (int k = 0; k < 3; ++k) {
        root_top_policy_[k] = MOVE_NONE;
        root_top_policy_prob_[k] = 0.0f;
    }
}

int Searcher::root_policy_rank(Move m, float* prob_out) const {
    for (int k = 0; k < root_top_policy_count_; ++k) {
        if (root_top_policy_[k] == m) {
            if (prob_out) *prob_out = root_top_policy_prob_[k];
            return k;
        }
    }
    return -1;
}

void Searcher::apply_root_prior_bonuses(const MoveList& list, int* scores, bool evasions) const {
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (evasions && (is_tactical(m) || scores[i] >= 3000000)) {
            continue;
        }
        for (int j = 0; j < root_prior_count_; ++j) {
            if (root_priors_[j].move == m) {
                scores[i] += root_priors_[j].bonus;
                break;
            }
        }
    }
}

void Searcher::set_threads(int threads) {
    threads_ = std::clamp(threads, 1, 8);
    if (threads_ > 1 && helper_workers_.size() > static_cast<size_t>(threads_ - 1)) {
        helper_workers_.resize(static_cast<size_t>(threads_ - 1));
    }
}

void Searcher::ensure_helper_workers() {
    const size_t need = static_cast<size_t>(std::max(0, threads_ - 1));
    while (helper_workers_.size() < need) {
        auto hw = std::make_unique<WorkerState>();
        hw->is_main = false;
        hw->thread_id = static_cast<int>(helper_workers_.size()) + 1;
        if (!eval_file_.empty()) {
            hw->eval.set_eval_file(eval_file_);
        }
        helper_workers_.push_back(std::move(hw));
    }
    if (helper_workers_.size() > need) {
        helper_workers_.resize(need);
    }
}

uint64_t Searcher::total_nodes() const {
    uint64_t sum = main_worker_.nodes;
    if (threads_ > 1) {
        const size_t active = std::min(helper_workers_.size(), static_cast<size_t>(threads_ - 1));
        for (size_t i = 0; i < active; ++i) {
            sum += helper_workers_[i]->shared_nodes.load(std::memory_order_relaxed);
        }
    }
    return sum;
}

bool Searcher::set_eval_file(const std::string& path, std::string* error_out) {
    eval_file_ = path;
    main_worker_.eval.set_eval_file(path);
    for (auto& hw : helper_workers_) {
        hw->eval.set_eval_file(path);
    }
    if (path.empty()) {
        nnue_weights_.reset();
        return true;
    }
    auto loaded = nnue::load_weights(path, error_out);
    if (!loaded) {
        nnue_weights_.reset();
        return false;
    }
    nnue_weights_ = std::move(loaded);
    return true;
}

bool Searcher::auto_load_eval_file(const std::string& argv0) {
    if (!eval_file_.empty()) return nnue_weights_ != nullptr;
    std::string candidate = nnue::find_default_eval_file(argv0);
    if (candidate.empty()) return false;
    auto loaded = nnue::load_weights(candidate);
    if (!loaded) return false;
    nnue_weights_ = std::move(loaded);
    return true;
}

void Searcher::set_use_nnue(bool enable) {
    use_nnue_ = enable;
}

int Searcher::evaluate_raw(WorkerState& w, const Position& pos, int ply) const {
    if (w.active_nnue) {
        if (w.active_nnue->is_residual()) {
            int base = w.eval.evaluate(pos);
            if (std::abs(base) >= nnue::residual_lazy_skip_cp(*w.active_nnue)) {
                return clamp_eval(base);
            }
            const uint64_t h = pos.hash();
            const uint64_t tag = h & ~0xFFFFULL;
            uint64_t& slot = w.res_cache[h & RES_CACHE_MASK];
            const uint64_t entry = slot;
            int raw_res;
            if ((entry & ~0xFFFFULL) == tag && static_cast<int16_t>(entry & 0xFFFFULL) != RES_CACHE_EMPTY) {
                raw_res = static_cast<int16_t>(entry & 0xFFFFULL);
            } else {
                raw_res = w.nnue_stack->evaluate_ply(*w.active_nnue, pos, ply);
                int16_t clamped = static_cast<int16_t>(std::clamp(raw_res, -30000, 30000));
                slot = tag | static_cast<uint16_t>(clamped);
            }
            int res = nnue::scale_clamp_residual(raw_res, pos.halfmove_clock(), *w.active_nnue);
            return clamp_eval(base + res);
        }
        int cp = w.nnue_stack->evaluate_ply(*w.active_nnue, pos, ply);
        return scale_pure_nnue_eval(pos, cp);
    }
    return clamp_eval(w.eval.evaluate(pos));
}

int Searcher::evaluate_raw(WorkerState& w, const Position& pos, int ply, int alpha, int beta, bool* was_lazy,
                           int res_alpha, int res_beta) const {
    if (w.active_nnue) {
        if (w.active_nnue->is_residual()) {
            bool lazy_hit = false;
            int base_a = alpha;
            int base_b = beta;
            if (w.active_nnue->is_wide_residual()) {
                base_a = (alpha > -SCORE_MATE_IN_MAX_PLY)
                    ? std::max(-SCORE_INF, alpha - nnue::RESIDUAL_WIDE_CLAMP_CP)
                    : -SCORE_INF;
                base_b = (beta < SCORE_MATE_IN_MAX_PLY)
                    ? std::min(SCORE_INF, beta + nnue::RESIDUAL_WIDE_CLAMP_CP)
                    : SCORE_INF;
            }
            int base = w.eval.evaluate(pos, base_a, base_b, &lazy_hit);
            if (lazy_hit) {
                if (was_lazy) *was_lazy = true;
                return clamp_eval(base);
            }
            if (std::abs(base) >= nnue::residual_lazy_skip_cp(*w.active_nnue)) {
                if (was_lazy) *was_lazy = false;
                return clamp_eval(base);
            }
            const int margin = nnue::residual_lazy_margin_cp(*w.active_nnue);
            const int ra = (res_alpha > -SCORE_MATE_IN_MAX_PLY) ? res_alpha : alpha;
            const int rb = (res_beta < SCORE_MATE_IN_MAX_PLY) ? res_beta : beta;
            if ((ra > -SCORE_MATE_IN_MAX_PLY && base + margin <= ra) ||
                (rb < SCORE_MATE_IN_MAX_PLY && base - margin >= rb)) {
                if (was_lazy) *was_lazy = true;
                return clamp_eval(base);
            }
            if (was_lazy) *was_lazy = false;
            const uint64_t h = pos.hash();
            const uint64_t tag = h & ~0xFFFFULL;
            uint64_t& slot = w.res_cache[h & RES_CACHE_MASK];
            const uint64_t entry = slot;
            int raw_res;
            if ((entry & ~0xFFFFULL) == tag && static_cast<int16_t>(entry & 0xFFFFULL) != RES_CACHE_EMPTY) {
                raw_res = static_cast<int16_t>(entry & 0xFFFFULL);
            } else {
                raw_res = w.nnue_stack->evaluate_ply(*w.active_nnue, pos, ply);
                int16_t clamped = static_cast<int16_t>(std::clamp(raw_res, -30000, 30000));
                slot = tag | static_cast<uint16_t>(clamped);
            }
            int res = nnue::scale_clamp_residual(raw_res, pos.halfmove_clock(), *w.active_nnue);
            return clamp_eval(base + res);
        }
        if (was_lazy) *was_lazy = false;
        int cp = w.nnue_stack->evaluate_ply(*w.active_nnue, pos, ply);
        return scale_pure_nnue_eval(pos, cp);
    }
    return clamp_eval(w.eval.evaluate(pos, alpha, beta, was_lazy));
}

int Searcher::adjust_eval(const WorkerState& w, const Position& pos, int raw_eval, const StackEntry* ss,
                          int* corr_out) const {
    Color stm = pos.side_to_move();
    int p_corr = static_cast<int>(w.pawn_corr[stm][pos.pawn_hash() & CORR_HIST_MASK]);
    int wp_corr = static_cast<int>(w.non_pawn_corr[stm][WHITE][pos.non_pawn_hash(WHITE) & CORR_HIST_MASK]);
    int bp_corr = static_cast<int>(w.non_pawn_corr[stm][BLACK][pos.non_pawn_hash(BLACK) & CORR_HIST_MASK]);
    int m_corr = static_cast<int>(w.minor_corr[stm][pos.minor_hash() & CORR_HIST_MASK]);
    int maj_corr = static_cast<int>(w.major_corr[stm][pos.major_hash() & CORR_HIST_MASK]);
    int c2_corr = 0;
    if (ss != nullptr) {
        c2_corr = static_cast<int>(w.cont_corr_value(
            (ss - 2)->moved_piece, (ss - 2)->moved_to,
            (ss - 1)->moved_piece, (ss - 1)->moved_to));
    }

    int corr = (p_corr * 28 + wp_corr * 24 + bp_corr * 24 + m_corr * 18 + maj_corr * 18 +
                c2_corr * 16) / (CORR_HIST_SCALE * 96);
    corr = std::clamp(corr, -256, 256);
    if (corr_out != nullptr) *corr_out = corr;
    return clamp_eval(raw_eval + corr);
}

void Searcher::update_corr_hist(WorkerState& w, const Position& pos, int depth, int static_eval, int best_score, const StackEntry* ss) {
    Color stm = pos.side_to_move();
    int diff = std::clamp(best_score - static_eval, -512, 512);
    int bonus = std::clamp(diff * depth * 12, -CORR_HIST_MAX / 4, CORR_HIST_MAX / 4);
    if (bonus == 0) return;

    auto update_entry = [&](int16_t& entry, int b) {
        int cur = static_cast<int>(entry);
        int updated = cur + b - (cur * std::abs(b)) / CORR_HIST_MAX;
        entry = static_cast<int16_t>(std::clamp(updated, -CORR_HIST_MAX, CORR_HIST_MAX));
    };

    update_entry(w.pawn_corr[stm][pos.pawn_hash() & CORR_HIST_MASK], bonus);
    update_entry(w.non_pawn_corr[stm][WHITE][pos.non_pawn_hash(WHITE) & CORR_HIST_MASK], bonus);
    update_entry(w.non_pawn_corr[stm][BLACK][pos.non_pawn_hash(BLACK) & CORR_HIST_MASK], bonus);
    update_entry(w.minor_corr[stm][pos.minor_hash() & CORR_HIST_MASK], bonus);
    update_entry(w.major_corr[stm][pos.major_hash() & CORR_HIST_MASK], bonus);
    if (ss != nullptr &&
        (ss - 2)->moved_piece >= 0 && (ss - 2)->moved_to != SQ_NONE &&
        (ss - 1)->moved_piece >= 0 && (ss - 1)->moved_to != SQ_NONE) {
        update_entry(w.cont_corr_entry(
            (ss - 2)->moved_piece, (ss - 2)->moved_to,
            (ss - 1)->moved_piece, (ss - 1)->moved_to), bonus);
    }
}

int Searcher::elapsed_ms() const {
    auto now = std::chrono::steady_clock::now();
    return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count());
}

void Searcher::check_time(WorkerState& w) {
    if (!w.is_main) {
        w.shared_nodes.store(w.nodes, std::memory_order_relaxed);
        return;
    }
    if (w.completed_depth < 1) return;

    if (max_nodes_ > 0) {
        uint64_t tn = (threads_ > 1) ? total_nodes() : w.nodes;
        if (tn >= max_nodes_) {
            stop_flag_.store(true, std::memory_order_relaxed);
            return;
        }
    }
    if (use_time_limit_ && elapsed_ms() >= hard_limit_ms_) {
        stop_flag_.store(true, std::memory_order_relaxed);
    }
}

void Searcher::update_history_entry(int16_t& entry, int bonus) {
    int clamped = std::clamp(bonus, -MAX_HISTORY, MAX_HISTORY);
    int cur = static_cast<int>(entry);
    int updated = cur + clamped - (cur * std::abs(clamped)) / MAX_HISTORY;
    entry = static_cast<int16_t>(std::clamp(updated, -MAX_HISTORY, MAX_HISTORY));
}

void Searcher::update_capture_histories(WorkerState& w, const Position& pos, Move best,
                                        const Move* caps, int cap_cnt, int bonus, int malus) {
    auto get_cap_pt = [&](Move m) -> PieceType {
        if (is_ep(m)) return PAWN;
        Piece cap = pos.piece_on(move_to(m));
        return cap != NO_PIECE ? piece_type(cap) : PAWN;
    };

    if (best != MOVE_NONE && bonus != 0) {
        Piece best_p = pos.piece_on(move_from(best));
        if (best_p != NO_PIECE) {
            update_history_entry(
                w.cap_hist[piece_index(best_p)][move_to(best)][get_cap_pt(best)], bonus);
        }
    }

    if (malus != 0) {
        for (int i = 0; i < cap_cnt; ++i) {
            Move m = caps[i];
            if (m == best) continue;
            Piece p = pos.piece_on(move_from(m));
            if (p != NO_PIECE) {
                update_history_entry(
                    w.cap_hist[piece_index(p)][move_to(m)][get_cap_pt(m)], -malus);
            }
        }
    }
}

void Searcher::score_captures(const WorkerState& w, const Position& pos,
                              const MoveList& list, int* scores) const {
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        Piece attacker = pos.piece_on(move_from(m));
        PieceType victim_pt = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
        int mvv_lva = MVV_VALUE[victim_pt] * 16 - MVV_VALUE[piece_type(attacker)];
        if (is_promotion(m)) {
            mvv_lva += MVV_VALUE[promo_piece_type(m)] * 12;
        }
        int ch = (attacker != NO_PIECE)
            ? static_cast<int>(w.cap_hist[piece_index(attacker)][move_to(m)][victim_pt]) / 16
            : 0;
        scores[i] = mvv_lva + ch;
    }
}

void Searcher::score_quiets(const WorkerState& w, const Position& pos,
                            const MoveList& list, int* scores, const StackEntry* ss) const {
    Color stm = pos.side_to_move();
    Bitboard threats = bb::pawn_attacks_bb(~stm, pos.pieces(~stm, PAWN));
    size_t pawn_idx = static_cast<size_t>(pos.pawn_hash() & PAWN_HIST_MASK);
    int p1 = (ss - 1)->moved_piece;
    Square t1 = (ss - 1)->moved_to;
    int p2 = (ss - 2)->moved_piece;
    Square t2 = (ss - 2)->moved_to;
    int p4 = (ss - 4)->moved_piece;
    Square t4 = (ss - 4)->moved_to;
    int p6 = (ss - 6)->moved_piece;
    Square t6 = (ss - 6)->moved_to;

    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        Square from = move_from(m);
        Square to = move_to(m);
        int fa = (threats & bb::square_bb(from)) != 0 ? 1 : 0;
        int ta = (threats & bb::square_bb(to)) != 0 ? 1 : 0;
        Piece pc = pos.piece_on(from);
        int p_idx = (pc != NO_PIECE) ? piece_index(pc) : -1;
        int h = static_cast<int>(w.history[stm][from][to][fa][ta]);
        if (p_idx >= 0) {
            h += static_cast<int>(w.pawn_hist_value(pawn_idx, p_idx, to));
            h += static_cast<int>(w.cont_value(p1, t1, p_idx, to));
            h += static_cast<int>(w.cont_value(p2, t2, p_idx, to));
            h += static_cast<int>(w.cont_value(p4, t4, p_idx, to)) / 2;
            h += static_cast<int>(w.cont_value(p6, t6, p_idx, to)) / 4;
        }
        scores[i] = h;
    }
}

void Searcher::score_moves(WorkerState& w, const Position& pos, const MoveList& list,
                           int* scores, Move tt_move, int ply, const StackEntry* ss) const {
    Color stm = pos.side_to_move();
    Bitboard threats = bb::pawn_attacks_bb(~stm, pos.pieces(~stm, PAWN));
    size_t pawn_idx = static_cast<size_t>(pos.pawn_hash() & PAWN_HIST_MASK);
    Move killer0 = w.killers[ply][0];
    Move killer1 = w.killers[ply][1];
    Move counter = ((ss - 1)->moved_piece >= 0 && (ss - 1)->moved_to != SQ_NONE)
        ? w.countermoves[(ss - 1)->moved_piece][(ss - 1)->moved_to]
        : MOVE_NONE;
    int p1 = (ss - 1)->moved_piece;
    Square t1 = (ss - 1)->moved_to;
    int p2 = (ss - 2)->moved_piece;
    Square t2 = (ss - 2)->moved_to;
    int p4 = (ss - 4)->moved_piece;
    Square t4 = (ss - 4)->moved_to;
    int p6 = (ss - 6)->moved_piece;
    Square t6 = (ss - 6)->moved_to;

    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (m == tt_move) {
            scores[i] = 10000000;
            continue;
        }

        if (is_tactical(m)) {
            Piece attacker = pos.piece_on(move_from(m));
            PieceType victim_pt = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
            int mvv_lva = MVV_VALUE[victim_pt] * 16 - MVV_VALUE[piece_type(attacker)];
            if (is_promotion(m)) {
                mvv_lva += MVV_VALUE[promo_piece_type(m)] * 12;
            }
            int ch = (attacker != NO_PIECE)
                ? static_cast<int>(w.cap_hist[piece_index(attacker)][move_to(m)][victim_pt]) / 16
                : 0;

            if (pos.see_ge(m, 0)) {
                scores[i] = 5000000 + mvv_lva + ch;
            } else {
                scores[i] = -1000000 + mvv_lva + ch;
            }
        } else if (m == killer0) {
            scores[i] = 4000000;
        } else if (m == killer1) {
            scores[i] = 3900000;
        } else if (m == counter) {
            scores[i] = 3800000;
        } else {
            Square from = move_from(m);
            Square to = move_to(m);
            int fa = (threats & bb::square_bb(from)) != 0 ? 1 : 0;
            int ta = (threats & bb::square_bb(to)) != 0 ? 1 : 0;
            Piece pc = pos.piece_on(from);
            int p_idx = (pc != NO_PIECE) ? piece_index(pc) : -1;
            int h = static_cast<int>(w.history[stm][from][to][fa][ta]);
            if (p_idx >= 0) {
                h += static_cast<int>(w.pawn_hist_value(pawn_idx, p_idx, to));
                h += static_cast<int>(w.cont_value(p1, t1, p_idx, to));
                h += static_cast<int>(w.cont_value(p2, t2, p_idx, to));
                h += static_cast<int>(w.cont_value(p4, t4, p_idx, to)) / 2;
                h += static_cast<int>(w.cont_value(p6, t6, p_idx, to)) / 4;
            }
            scores[i] = h;
        }
    }
}

void Searcher::pick_next_move(MoveList& list, int* scores, int idx) {
    int best_i = idx;
    int best_s = scores[idx];
    for (int i = idx + 1; i < list.count; ++i) {
        if (scores[i] > best_s) {
            best_s = scores[i];
            best_i = i;
        }
    }
    if (best_i != idx) {
        std::swap(list.moves[idx], list.moves[best_i]);
        std::swap(scores[idx], scores[best_i]);
    }
}

int Searcher::qsearch(WorkerState& w, Position& pos, int alpha, int beta, int ply, StackEntry* ss, int qs_ply) {
    ++w.nodes;
    if ((w.nodes & 511ULL) == 0) check_time(w);
    if (stop_flag_.load(std::memory_order_relaxed)) return 0;

    if (ply > w.seldepth) w.seldepth = ply;

    if (ply >= MAX_PLY - 1) {
        return adjust_eval(w, pos, evaluate_raw(w, pos, ply), ss);
    }

    if (pos.is_repetition(ply) || pos.is_fifty_move_draw() || pos.is_insufficient_material()) {
        return SCORE_DRAW;
    }

    bool pv_node = (beta - alpha > 1);
    bool in_check = pos.in_check();
    bool search_checks = (!in_check && qs_ply == 0);
    int tt_depth = (in_check || search_checks) ? 0 : -1;

    // TT probe
    TTEntry tte{};
    bool tt_hit = tt_.probe(pos.hash(), tte);
    Move tt_move = tt_hit ? tte.move : MOVE_NONE;
    int tt_score = tt_hit ? score_from_tt(tte.score, ply) : SCORE_NONE;
    bool tt_pv = pv_node || (tt_hit && tte.pv());

    if (tt_hit && !pv_node && static_cast<int>(tte.depth) >= tt_depth && pos.halfmove_clock() < 90) {
        Bound b = tte.bound();
        if (b == BOUND_EXACT ||
            (b == BOUND_LOWER && tt_score >= beta) ||
            (b == BOUND_UPPER && tt_score <= alpha)) {
            return tt_score;
        }
    }

    int orig_alpha = alpha;
    int best_score = -SCORE_INF;
    int raw_eval = SCORE_NONE;
    int tt_raw_eval = SCORE_NONE;
    int stand_pat = SCORE_NONE;

    if (!in_check) {
        bool eval_lazy = false;
        if (tt_hit && tte.eval != SCORE_NONE) {
            raw_eval = tte.eval;
        } else {
            int lazy_a = (alpha > -SCORE_MATE_IN_MAX_PLY) ? (alpha - 1150) : -SCORE_INF;
            int lazy_b = (beta < SCORE_MATE_IN_MAX_PLY) ? (beta + 120) : SCORE_INF;
            raw_eval = evaluate_raw(w, pos, ply, lazy_a, lazy_b, &eval_lazy, alpha, beta);
        }
        tt_raw_eval = eval_lazy ? SCORE_NONE : raw_eval;
        stand_pat = adjust_eval(w, pos, raw_eval, ss);

        best_score = stand_pat;
        if (tt_hit && std::abs(tt_score) < SCORE_MATE_IN_MAX_PLY) {
            Bound b = tte.bound();
            if ((b == BOUND_LOWER && tt_score > best_score) ||
                (b == BOUND_UPPER && tt_score < best_score) ||
                b == BOUND_EXACT) {
                best_score = tt_score;
            }
        }

        if (best_score >= beta) {
            if (!tt_hit) {
                tt_.store(pos.hash(), MOVE_NONE, best_score, tt_raw_eval, tt_depth, BOUND_LOWER, ply, tt_pv);
            }
            return best_score;
        }
        if (best_score > alpha) {
            alpha = best_score;
        }
    }

    MoveList list;
    if (in_check) {
        movegen::generate_all(pos, list);
    } else {
        movegen::generate_captures(pos, list);
        if (search_checks) {
            MoveList quiets;
            movegen::generate_quiets(pos, quiets);
            for (int i = 0; i < quiets.count; ++i) {
                if (pos.gives_check(quiets.moves[i])) {
                    list.push(quiets.moves[i]);
                }
            }
        }
        if (list.count == 0) {
            Bound bound = (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
            tt_.store(pos.hash(), MOVE_NONE, best_score, tt_raw_eval, tt_depth, bound, ply, tt_pv);
            return best_score;
        }
    }

    Color qstm = pos.side_to_move();
    Bitboard q_threats = (in_check || search_checks) ? bb::pawn_attacks_bb(~qstm, pos.pieces(~qstm, PAWN)) : 0ULL;
    int scores[MAX_MOVES];
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (m == tt_move) {
            scores[i] = 10000000;
        } else if (is_tactical(m)) {
            Piece att = pos.piece_on(move_from(m));
            PieceType vic = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
            int sc = MVV_VALUE[vic] * 16 - MVV_VALUE[piece_type(att)];
            if (is_promotion(m)) sc += MVV_VALUE[promo_piece_type(m)] * 12;
            if (att != NO_PIECE) {
                sc += static_cast<int>(w.cap_hist[piece_index(att)][move_to(m)][vic]) / 16;
            }
            scores[i] = 5000000 + sc;
        } else {
            Square f = move_from(m);
            Square t = move_to(m);
            int fa = (q_threats & bb::square_bb(f)) != 0 ? 1 : 0;
            int ta = (q_threats & bb::square_bb(t)) != 0 ? 1 : 0;
            scores[i] = static_cast<int>(w.history[qstm][f][t][fa][ta]);
        }
    }

    Bitboard pinned = in_check ? 0ULL : pos.pinned_pieces(pos.side_to_move());
    Move best_move = MOVE_NONE;
    int legal_moves = 0;

    for (int i = 0; i < list.count; ++i) {
        pick_next_move(list, scores, i);
        Move m = list.moves[i];

        if (!pos.is_legal_fast(m, pinned, in_check)) continue;
        ++legal_moves;

        if (!in_check) {
            if (is_tactical(m)) {
                // Delta pruning & equal-trade futility pruning for captures
                if (!is_promotion(m)) {
                    PieceType vic = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
                    if (stand_pat + MVV_VALUE[vic] + 190 < alpha) {
                        continue;
                    }
                    if (stand_pat + 120 <= alpha && !pos.see_ge(m, 1)) {
                        continue;
                    }
                }
            }
            // SEE < 0 pruning for both captures and ply-0 quiet checks
            if (!pos.see_ge(m, 0)) {
                continue;
            }
        }

        Piece moved = pos.piece_on(move_from(m));
        ss->current_move = m;
        ss->moved_piece = (moved != NO_PIECE) ? piece_index(moved) : -1;
        ss->moved_to = move_to(m);

        if (w.active_nnue) {
            w.nnue_stack->push_move(ply + 1, m, moved, pos.piece_on(move_to(m)));
        }
        pos.make_move(m);
        tt_.prefetch(pos.hash());
        int score = -qsearch(w, pos, -beta, -alpha, ply + 1, ss + 1, qs_ply + 1);
        pos.unmake_move();

        if (stop_flag_.load(std::memory_order_relaxed)) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    break;
                }
            }
        }
    }

    if (in_check && legal_moves == 0) {
        return -SCORE_MATE + ply;
    }

    Bound bound = (best_score >= beta) ? BOUND_LOWER :
                  (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
    tt_.store(pos.hash(), best_move, best_score,
              in_check ? SCORE_NONE : tt_raw_eval, tt_depth, bound, ply, tt_pv);

    return best_score;
}

int Searcher::negamax(WorkerState& w, Position& pos, int depth, int alpha, int beta,
                      int ply, bool pv_node, StackEntry* ss, bool cut_node, bool in_check) {
    w.pv_length[ply] = 0;

    if (ply > w.seldepth) w.seldepth = ply;

    if ((w.nodes & 511ULL) == 0) check_time(w);
    if (stop_flag_.load(std::memory_order_relaxed)) return 0;

    bool root_node = (ply == 0);

    // Check extension
    if (in_check && ply < MAX_PLY - 2) {
        ++depth;
    }

    if (depth <= 0) {
        return qsearch(w, pos, alpha, beta, ply, ss);
    }

    ++w.nodes;

    if (!root_node) {
        if (pos.is_repetition(ply) || pos.is_fifty_move_draw() || pos.is_insufficient_material()) {
            return SCORE_DRAW;
        }
        if (ply >= MAX_PLY - 1) {
            return adjust_eval(w, pos, evaluate_raw(w, pos, ply), ss);
        }

        // Mate distance pruning
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta = std::min(beta, SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    Move excluded = ss->excluded;

    // TT probe
    TTEntry tte{};
    bool tt_hit = (excluded == MOVE_NONE) && tt_.probe(pos.hash(), tte);
    Move tt_move = tt_hit ? tte.move : MOVE_NONE;
    int tt_score = tt_hit ? score_from_tt(tte.score, ply) : SCORE_NONE;
    int tt_depth = tt_hit ? static_cast<int>(tte.depth) : -1;
    Bound tt_bound = tt_hit ? tte.bound() : BOUND_NONE;
    bool tt_pv = pv_node || (tt_hit && tte.pv());
    bool tt_capture = (tt_move != MOVE_NONE && is_tactical(tt_move));

    if (!pv_node && tt_hit && tt_depth >= depth && pos.halfmove_clock() < 90) {
        if (tt_bound == BOUND_EXACT ||
            (tt_bound == BOUND_LOWER && tt_score >= beta) ||
            (tt_bound == BOUND_UPPER && tt_score <= alpha)) {
            if (tt_bound == BOUND_LOWER && tt_score >= beta && tt_move != MOVE_NONE) {
                if (!is_tactical(tt_move)) {
                    Color stm = pos.side_to_move();
                    Bitboard epa = bb::pawn_attacks_bb(~stm, pos.pieces(~stm, PAWN));
                    Square tf = move_from(tt_move);
                    Square tt_to = move_to(tt_move);
                    int tfa = (epa & bb::square_bb(tf)) != 0 ? 1 : 0;
                    int tta = (epa & bb::square_bb(tt_to)) != 0 ? 1 : 0;
                    update_history_entry(w.history[stm][tf][tt_to][tfa][tta], history_bonus(depth) / 4);
                } else {
                    Piece att = pos.piece_on(move_from(tt_move));
                    if (att != NO_PIECE) {
                        PieceType vic = is_ep(tt_move) ? PAWN : piece_type(pos.piece_on(move_to(tt_move)));
                        update_history_entry(w.cap_hist[piece_index(att)][move_to(tt_move)][vic], history_bonus(depth) / 4);
                    }
                }
            }
            return tt_score;
        }
    }

    // Static evaluation (raw + multi-term correction history) & TT-refined eval & improving flag
    int raw_eval = SCORE_NONE;
    int tt_raw_eval = SCORE_NONE;
    int static_eval = SCORE_NONE;
    int eval = SCORE_NONE;
    int corr_abs = 0;
    bool eval_lazy = false;
    if (in_check) {
        ss->static_eval = SCORE_NONE;
        ss->corr_abs = 0;
    } else if (excluded != MOVE_NONE && ss->static_eval != SCORE_NONE) {
        static_eval = ss->static_eval;
        corr_abs = ss->corr_abs;
        eval = static_eval;
    } else {
        if (tt_hit && tte.eval != SCORE_NONE) {
            raw_eval = tte.eval;
        } else if (!pv_node && excluded == MOVE_NONE) {
            int lazy_a = (alpha > -SCORE_MATE_IN_MAX_PLY) ? (alpha - 120) : -SCORE_INF;
            int lazy_b = (beta < SCORE_MATE_IN_MAX_PLY) ? (beta + 120) : SCORE_INF;
            raw_eval = evaluate_raw(w, pos, ply, lazy_a, lazy_b, &eval_lazy, alpha, beta);
        } else {
            raw_eval = evaluate_raw(w, pos, ply);
        }
        tt_raw_eval = eval_lazy ? SCORE_NONE : raw_eval;
        int eval_corr = 0;
        static_eval = adjust_eval(w, pos, raw_eval, ss, &eval_corr);
        corr_abs = std::abs(eval_corr);
        ss->static_eval = static_eval;
        ss->corr_abs = corr_abs;

        eval = static_eval;
        if (tt_hit && std::abs(tt_score) < SCORE_MATE_IN_MAX_PLY) {
            if ((tt_bound == BOUND_LOWER && tt_score > eval) ||
                (tt_bound == BOUND_UPPER && tt_score < eval) ||
                tt_bound == BOUND_EXACT) {
                eval = tt_score;
            }
        }
    }

    bool improving = false;
    bool opp_worsening = false;
    if (!in_check) {
        if (ply >= 2 && (ss - 2)->static_eval != SCORE_NONE) {
            improving = (static_eval > (ss - 2)->static_eval);
        } else if (ply >= 4 && (ss - 4)->static_eval != SCORE_NONE) {
            improving = (static_eval > (ss - 4)->static_eval);
        }
        if (ply >= 1 && (ss - 1)->static_eval != SCORE_NONE) {
            opp_worsening = (static_eval + (ss - 1)->static_eval > 1);
            if (!root_node && excluded == MOVE_NONE &&
                (ss - 1)->current_move != MOVE_NONE && !is_tactical((ss - 1)->current_move)) {
                int gain = -(static_eval + (ss - 1)->static_eval) + 25;
                int eval_bonus = std::clamp(gain * 2, -250, 250);
                if (std::abs(eval_bonus) >= 24) {
                    Move pm = (ss - 1)->current_move;
                    update_history_entry(
                        w.history[~pos.side_to_move()][move_from(pm)][move_to(pm)]
                                 [(ss - 1)->moved_from_att][(ss - 1)->moved_to_att],
                        eval_bonus);
                }
            }
        }
    }

    // Clear child killers so sibling branches do not contaminate ply + 1
    if (excluded == MOVE_NONE) {
        w.killers[ply + 1][0] = MOVE_NONE;
        w.killers[ply + 1][1] = MOVE_NONE;
    }

    // Internal Iterative Reductions (IIR)
    if (excluded == MOVE_NONE) {
        if (depth >= 4 && tt_move == MOVE_NONE) {
            --depth;
        } else if (cut_node && depth >= 7 && tt_depth < depth - 3) {
            --depth;
        }
    }

    // Whole-node pruning (non-PV, not in check, not singular search)
    bool mate_threat = false;
    if (!pv_node && !in_check && excluded == MOVE_NONE) {
        // 1. Reverse Futility Pruning (RFP) with mate-safe guard, fail-soft return, and tt_pv/improving margins
        if (depth <= 8 && eval < SCORE_MATE_IN_MAX_PLY && std::abs(beta) < SCORE_MATE_IN_MAX_PLY) {
            int rfp_margin = 75 * depth - (improving ? 45 : 0) - (opp_worsening ? 15 : 0) + (tt_pv ? 25 : 0);
            if (eval - rfp_margin >= beta) {
                return (eval + beta) / 2;
            }
        }

        // 2. Low-depth Razoring (depth <= 2)
        if (depth <= 2 && alpha < SCORE_MATE_IN_MAX_PLY && eval + 260 + 220 * depth <= alpha) {
            int r_score = qsearch(w, pos, alpha, alpha + 1, ply, ss);
            if (stop_flag_.load(std::memory_order_relaxed)) return 0;
            if (r_score <= alpha) {
                return r_score;
            }
        }

        // 3. Null-Move Pruning (NMP) with adaptive R, mate-threat detection, single-piece endgame zugzwang guard
        Color nmp_stm = pos.side_to_move();
        Bitboard own_non_pawn = pos.pieces(nmp_stm) &
            ~(pos.pieces(nmp_stm, PAWN) | pos.pieces(nmp_stm, KING));
        if (ply >= w.nmp_min_ply &&
            depth >= 3 &&
            beta < SCORE_MATE_IN_MAX_PLY &&
            beta > SCORE_MATED_IN_MAX_PLY &&
            eval >= beta &&
            static_eval >= beta - 20 * depth + (improving ? 0 : 15) &&
            (ss - 1)->current_move != MOVE_NONE &&
            own_non_pawn != 0 &&
            !(tt_hit && tt_bound == BOUND_UPPER && tt_score < beta && tt_depth >= depth - 3)) {
            int r = 3 + depth / 3 + std::min((eval - beta) / 180, 3);
            ss->current_move = MOVE_NONE;
            ss->moved_piece = -1;
            ss->moved_to = SQ_NONE;
            ss->moved_from_att = 0;
            ss->moved_to_att = 0;
            (ss + 1)->double_extensions = ss->double_extensions;

            if (w.active_nnue) {
                w.nnue_stack->push_null(ply + 1);
            }
            pos.make_null_move();
            tt_.prefetch(pos.hash());
            int null_score = -negamax(w, pos, depth - 1 - r, -beta, -beta + 1, ply + 1, false, ss + 1, !cut_node, false);
            pos.unmake_null_move();

            if (stop_flag_.load(std::memory_order_relaxed)) return 0;

            if (null_score >= beta) {
                if (null_score >= SCORE_MATE_IN_MAX_PLY) null_score = beta;
                const bool single_non_pawn = (own_non_pawn & (own_non_pawn - 1)) == 0;
                const int verify_depth = single_non_pawn ? 10 : 12;
                if (depth < verify_depth || w.nmp_min_ply > 0) {
                    return null_score;
                }
                // High-depth or single-piece-endgame verification search to catch zugzwang
                w.nmp_min_ply = ply + (3 * std::max(1, depth - r)) / 4;
                int v_score = negamax(w, pos, depth - 1 - r, beta - 1, beta, ply, false, ss, false, false);
                w.nmp_min_ply = 0;
                if (stop_flag_.load(std::memory_order_relaxed)) return 0;
                if (v_score >= beta) {
                    return null_score;
                }
            } else if (null_score <= SCORE_MATED_IN_MAX_PLY) {
                mate_threat = true;
            }
        }

        // 4. ProbCut (mate-safe pc_beta, TT upper-bound skip, SEE >= pc_beta - eval)
        if (depth >= 5 && std::abs(beta) < SCORE_MATE_IN_MAX_PLY) {
            int pc_beta = std::min(beta + 175 - (improving ? 35 : 0), SCORE_MATE_IN_MAX_PLY - 1);
            int pc_depth = depth - 4;
            if (!(tt_hit && tt_depth >= pc_depth && (tt_bound & BOUND_UPPER) && tt_score < pc_beta)) {
                MoveList caps;
                movegen::generate_captures(pos, caps);
                int cap_scores[MAX_MOVES];
                score_captures(w, pos, caps, cap_scores);
                Bitboard pc_pinned = pos.pinned_pieces(pos.side_to_move());
                int pc_see_thresh = std::max(0, pc_beta - eval);

                for (int i = 0; i < caps.count; ++i) {
                    pick_next_move(caps, cap_scores, i);
                    Move m = caps.moves[i];
                    if (!pos.is_legal_fast(m, pc_pinned, false)) continue;
                    if (!pos.see_ge(m, pc_see_thresh)) continue;

                    bool pc_chk = pos.gives_check(m);
                    Piece moved = pos.piece_on(move_from(m));
                    ss->current_move = m;
                    ss->moved_piece = (moved != NO_PIECE) ? piece_index(moved) : -1;
                    ss->moved_to = move_to(m);
                    (ss + 1)->double_extensions = ss->double_extensions;

                    if (w.active_nnue) {
                        w.nnue_stack->push_move(ply + 1, m, moved, pos.piece_on(move_to(m)));
                    }
                    pos.make_move(m);
                    tt_.prefetch(pos.hash());
                    int pc_score = -qsearch(w, pos, -pc_beta, -pc_beta + 1, ply + 1, ss + 1, 1);
                    if (!stop_flag_.load(std::memory_order_relaxed) && pc_score >= pc_beta) {
                        pc_score = -negamax(w, pos, pc_depth, -pc_beta, -pc_beta + 1, ply + 1, false, ss + 1, !cut_node, pc_chk);
                    }
                    pos.unmake_move();

                    if (stop_flag_.load(std::memory_order_relaxed)) return 0;

                    if (pc_score >= pc_beta) {
                        tt_.store(pos.hash(), m, pc_score, tt_raw_eval, pc_depth + 1, BOUND_LOWER, ply, tt_pv);
                        return pc_score;
                    }
                }
            }
        }
    }

    // Staged Move Picking with skip_quiets fast-path and cached quiet scores
    Move killer0 = w.killers[ply][0];
    Move killer1 = w.killers[ply][1];
    Move counter = ((ss - 1)->moved_piece >= 0 && (ss - 1)->moved_to != SQ_NONE)
        ? w.countermoves[(ss - 1)->moved_piece][(ss - 1)->moved_to]
        : MOVE_NONE;

    enum PickStage {
        STAGE_TT,
        STAGE_GEN_CAPS,
        STAGE_GOOD_CAPS,
        STAGE_KILLER0,
        STAGE_KILLER1,
        STAGE_COUNTER,
        STAGE_GEN_QUIETS,
        STAGE_QUIETS,
        STAGE_BAD_CAPS,
        STAGE_EVASIONS_GEN,
        STAGE_EVASIONS,
        STAGE_DONE
    };

    PickStage stage = (tt_move != MOVE_NONE && tt_move != excluded && pos.is_pseudo_legal(tt_move))
        ? STAGE_TT
        : (in_check ? STAGE_EVASIONS_GEN : STAGE_GEN_CAPS);

    MoveList stage_list;
    int stage_scores[MAX_MOVES];
    int stage_idx = 0;

    Move bad_caps[MAX_MOVES];
    int bad_cap_cnt = 0;
    int bad_cap_idx = 0;
    bool skip_quiets = false;

    auto next_move = [&](Move& out_move, bool& out_good_cap, int& out_qhist, bool& out_has_qhist) -> bool {
        out_good_cap = false;
        out_qhist = 0;
        out_has_qhist = false;
        while (stage != STAGE_DONE) {
            switch (stage) {
                case STAGE_TT:
                    stage = in_check ? STAGE_EVASIONS_GEN : STAGE_GEN_CAPS;
                    out_move = tt_move;
                    out_good_cap = is_tactical(tt_move);
                    return true;

                case STAGE_EVASIONS_GEN:
                    movegen::generate_all(pos, stage_list);
                    score_moves(w, pos, stage_list, stage_scores, tt_move, ply, ss);
                    if (root_node && root_prior_count_ > 0) {
                        apply_root_prior_bonuses(stage_list, stage_scores, true);
                    }
                    stage_idx = 0;
                    stage = STAGE_EVASIONS;
                    break;

                case STAGE_EVASIONS:
                    while (stage_idx < stage_list.count) {
                        pick_next_move(stage_list, stage_scores, stage_idx);
                        Move m = stage_list.moves[stage_idx];
                        int sc = stage_scores[stage_idx];
                        ++stage_idx;
                        if (m == tt_move) continue;
                        out_move = m;
                        out_good_cap = is_tactical(m) && sc >= 4000000;
                        if (!is_tactical(m) && sc < 3000000) {
                            out_qhist = sc;
                            out_has_qhist = true;
                        }
                        return true;
                    }
                    stage = STAGE_DONE;
                    break;

                case STAGE_GEN_CAPS:
                    movegen::generate_captures(pos, stage_list);
                    score_captures(w, pos, stage_list, stage_scores);
                    stage_idx = 0;
                    stage = STAGE_GOOD_CAPS;
                    break;

                case STAGE_GOOD_CAPS:
                    while (stage_idx < stage_list.count) {
                        pick_next_move(stage_list, stage_scores, stage_idx);
                        Move m = stage_list.moves[stage_idx++];
                        if (m == tt_move) continue;
                        Piece att = pos.piece_on(move_from(m));
                        PieceType vic = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
                        int ch = (att != NO_PIECE) ? static_cast<int>(w.cap_hist[piece_index(att)][move_to(m)][vic]) : 0;
                        int good_see_thresh = -std::clamp(ch / 128, -80, 80);
                        if (pos.see_ge(m, good_see_thresh)) {
                            out_move = m;
                            out_good_cap = true;
                            return true;
                        }
                        if (bad_cap_cnt < MAX_MOVES) {
                            bad_caps[bad_cap_cnt++] = m;
                        }
                    }
                    stage = STAGE_KILLER0;
                    break;

                case STAGE_KILLER0:
                    stage = STAGE_KILLER1;
                    if (!skip_quiets && killer0 != MOVE_NONE && killer0 != tt_move &&
                        !is_tactical(killer0) && pos.is_pseudo_legal(killer0)) {
                        out_move = killer0;
                        return true;
                    }
                    break;

                case STAGE_KILLER1:
                    stage = STAGE_COUNTER;
                    if (!skip_quiets && killer1 != MOVE_NONE && killer1 != tt_move && killer1 != killer0 &&
                        !is_tactical(killer1) && pos.is_pseudo_legal(killer1)) {
                        out_move = killer1;
                        return true;
                    }
                    break;

                case STAGE_COUNTER:
                    stage = STAGE_GEN_QUIETS;
                    if (!skip_quiets && counter != MOVE_NONE && counter != tt_move &&
                        counter != killer0 && counter != killer1 &&
                        !is_tactical(counter) && pos.is_pseudo_legal(counter)) {
                        out_move = counter;
                        return true;
                    }
                    break;

                case STAGE_GEN_QUIETS:
                    movegen::generate_quiets(pos, stage_list);
                    if (!skip_quiets) {
                        score_quiets(w, pos, stage_list, stage_scores, ss);
                        if (root_node && root_prior_count_ > 0) {
                            apply_root_prior_bonuses(stage_list, stage_scores, false);
                        }
                    }
                    stage_idx = 0;
                    stage = STAGE_QUIETS;
                    break;

                case STAGE_QUIETS:
                    if (skip_quiets) {
                        // Fast scan remaining quiets without sorting; never drop quiet checks
                        while (stage_idx < stage_list.count) {
                            Move m = stage_list.moves[stage_idx++];
                            if (m == tt_move || m == killer0 || m == killer1 || m == counter) continue;
                            if (pos.gives_check(m)) {
                                out_move = m;
                                return true;
                            }
                        }
                        stage = STAGE_BAD_CAPS;
                        break;
                    }
                    while (stage_idx < stage_list.count) {
                        pick_next_move(stage_list, stage_scores, stage_idx);
                        Move m = stage_list.moves[stage_idx];
                        int sc = stage_scores[stage_idx];
                        ++stage_idx;
                        if (m == tt_move || m == killer0 || m == killer1 || m == counter) continue;
                        out_move = m;
                        out_qhist = sc;
                        out_has_qhist = true;
                        return true;
                    }
                    stage = STAGE_BAD_CAPS;
                    break;

                case STAGE_BAD_CAPS:
                    if (bad_cap_idx < bad_cap_cnt) {
                        out_move = bad_caps[bad_cap_idx++];
                        out_good_cap = false;
                        return true;
                    }
                    stage = STAGE_DONE;
                    break;

                case STAGE_DONE:
                    return false;
            }
        }
        return false;
    };

    Bitboard pinned = in_check ? 0ULL : pos.pinned_pieces(pos.side_to_move());
    Color node_stm = pos.side_to_move();
    Bitboard enemy_pawn_att = bb::pawn_attacks_bb(~node_stm, pos.pieces(~node_stm, PAWN));
    size_t node_pawn_idx = static_cast<size_t>(pos.pawn_hash() & PAWN_HIST_MASK);
    (ss + 1)->cutoff_cnt = 0;

    Move quiets_tried[MAX_MOVES];
    int quiet_cnt = 0;
    Move caps_tried[MAX_MOVES];
    int cap_cnt = 0;
    int quiet_pieces[MAX_MOVES];

    int orig_alpha = alpha;
    int best_score = -SCORE_INF;
    Move best_move = MOVE_NONE;
    int legal_moves = 0;
    int moves_searched = 0;

    Move m = MOVE_NONE;
    bool good_cap = false;
    int cached_qhist = 0;
    bool has_qhist = false;
    while (next_move(m, good_cap, cached_qhist, has_qhist)) {
        if (m == excluded) continue;
        if (!pos.is_legal_fast(m, pinned, in_check)) continue;
        ++legal_moves;

        bool tactical = is_tactical(m);
        bool quiet = !tactical;
        bool is_queen_promo = is_promotion(m) && promo_piece_type(m) == QUEEN;
        bool gives_chk = pos.gives_check(m);
        bool is_killer_or_counter = (m == killer0 || m == killer1 || m == counter);

        Square m_from = move_from(m);
        Square m_to = move_to(m);
        int m_fa = (enemy_pawn_att & bb::square_bb(m_from)) != 0 ? 1 : 0;
        int m_ta = (enemy_pawn_att & bb::square_bb(m_to)) != 0 ? 1 : 0;

        Piece moved = pos.piece_on(m_from);
        int moved_idx = (moved != NO_PIECE) ? piece_index(moved) : -1;
        int quiet_hist = 0;
        int cap_hist_val = 0;
        PieceType cap_vic = NO_PIECE_TYPE;
        if (quiet) {
            if (has_qhist) {
                quiet_hist = cached_qhist;
            } else {
                quiet_hist = static_cast<int>(w.history[node_stm][m_from][m_to][m_fa][m_ta]);
                if (moved_idx >= 0) {
                    quiet_hist += static_cast<int>(w.pawn_hist_value(node_pawn_idx, moved_idx, m_to));
                    quiet_hist += static_cast<int>(w.cont_value((ss - 1)->moved_piece, (ss - 1)->moved_to, moved_idx, m_to));
                    quiet_hist += static_cast<int>(w.cont_value((ss - 2)->moved_piece, (ss - 2)->moved_to, moved_idx, m_to));
                    quiet_hist += static_cast<int>(w.cont_value((ss - 4)->moved_piece, (ss - 4)->moved_to, moved_idx, m_to)) / 2;
                    quiet_hist += static_cast<int>(w.cont_value((ss - 6)->moved_piece, (ss - 6)->moved_to, moved_idx, m_to)) / 4;
                }
            }
        } else {
            cap_vic = is_ep(m) ? PAWN : piece_type(pos.piece_on(m_to));
            if (moved_idx >= 0) {
                cap_hist_val = static_cast<int>(w.cap_hist[moved_idx][m_to][cap_vic]);
            }
        }

        // Move-loop pruning (non-PV, non-root, have at least one non-mated move)
        if (!root_node && !pv_node && best_score > SCORE_MATED_IN_MAX_PLY) {
            int lmr_r = (depth < 64 && moves_searched < 64) ? (LMR_TABLE[depth][moves_searched] / LMR_SCALE) : 0;
            int lmr_depth = std::max(0, depth - lmr_r);

            if (quiet && !in_check && !gives_chk) {
                // History-aware Late Move Pruning (LMP) with monotonic skip_quiets fast-path
                if (!mate_threat && depth <= 8) {
                    int lmp_limit = (3 + depth * depth) / (improving ? 1 : 2);
                    if (w.thread_id > 0 && (w.thread_id & 1) && (depth & 1)) {
                        ++lmp_limit;
                    }
                    int hist_adj = std::clamp(quiet_hist / 4096, -2, 3);
                    int adj_lmp_limit = std::max(1, lmp_limit + hist_adj);
                    if (moves_searched >= adj_lmp_limit) {
                        if (has_qhist || moves_searched >= lmp_limit + 3) {
                            skip_quiets = true;
                        }
                        continue;
                    }
                }
                // History-offset Futility Pruning (tighter when not improving; disabled on mate threats)
                if (!mate_threat && lmr_depth <= 7 &&
                    eval + 100 + (improving ? 90 : 70) * lmr_depth + quiet_hist / 128 <= alpha) {
                    continue;
                }
                // Improving-aware History Pruning at shallow depth
                if (!mate_threat && depth <= 5 && !is_killer_or_counter &&
                    quiet_hist < (improving ? -3400 : -2500) * depth) {
                    continue;
                }
            } else if (tactical && !in_check && !gives_chk && !is_queen_promo && !mate_threat) {
                // Capture Futility Pruning at shallow depth (non-check, non-queen-promo)
                if (lmr_depth <= 5 &&
                    eval + 160 + 95 * lmr_depth + MVV_VALUE[cap_vic] + cap_hist_val / 32 <= alpha) {
                    continue;
                }
            }

            // SEE Pruning in main search (quiet uses lmr_depth; tactical uses cap_hist)
            if (!in_check && depth <= 8 && moves_searched > 0 && !(is_queen_promo && gives_chk)) {
                int see_thresh = quiet
                    ? (-20 * lmr_depth * lmr_depth)
                    : (-85 * depth - std::clamp(cap_hist_val / 32, -120, 120));
                if (!pos.see_ge(m, see_thresh)) {
                    continue;
                }
            }
        }

        // Singular Extensions (with Multi-Cut, bounded Double/Triple Extensions, and Strong Negative Extensions)
        int extension = 0;
        if (!root_node &&
            depth >= 6 &&
            m == tt_move &&
            excluded == MOVE_NONE &&
            tt_hit &&
            tt_depth >= depth - 3 &&
            (tt_bound & BOUND_LOWER) &&
            std::abs(tt_score) < SCORE_MATE_IN_MAX_PLY) {
            int s_beta = std::max(-SCORE_MATE + 1, tt_score - 2 * depth);
            int s_depth = (depth - 1) / 2;

            ss->excluded = m;
            int s_score = negamax(w, pos, s_depth, s_beta - 1, s_beta, ply, false, ss, cut_node, in_check);
            ss->excluded = MOVE_NONE;

            if (stop_flag_.load(std::memory_order_relaxed)) return 0;

            if (s_score < s_beta) {
                extension = 1;
                if (!pv_node &&
                    !tt_capture &&
                    s_score < s_beta - 140 &&
                    ss->double_extensions < 6 &&
                    ply < MAX_PLY - 5) {
                    extension = 3;
                } else if (!pv_node &&
                    s_score < s_beta - 22 &&
                    ss->double_extensions < 8 &&
                    ply < MAX_PLY - 4) {
                    extension = 2;
                }
            } else if (s_beta >= beta) {
                return s_beta; // Multi-Cut pruning
            } else if (tt_score >= beta) {
                extension = -2; // Strong negative extension on non-singular fail-high TT move
            } else if (cut_node || tt_score <= alpha) {
                extension = -1; // Negative extension on non-singular cut-node or fail-low TT move
            }
        } else if (!root_node && extension == 0 && ply < MAX_PLY - 4 &&
                   moved != NO_PIECE && piece_type(moved) == PAWN &&
                   relative_rank(node_stm, m_to) == 6 &&
                   pos.see_ge(m, 0)) {
            extension = 1; // SEE-safe 7th-rank passed/advanced pawn push extension
        }

        ss->current_move = m;
        ss->moved_piece = moved_idx;
        ss->moved_to = m_to;
        ss->moved_from_att = static_cast<uint8_t>(m_fa);
        ss->moved_to_att = static_cast<uint8_t>(m_ta);
        (ss + 1)->double_extensions = ss->double_extensions + (extension >= 2 ? 1 : 0);

        int new_depth = std::max(0, depth - 1 + extension);
        uint64_t nodes_before = root_node ? w.nodes : 0;

        if (w.active_nnue) {
            w.nnue_stack->push_move(ply + 1, m, moved, pos.piece_on(m_to));
        }
        pos.make_move(m);
        tt_.prefetch(pos.hash());

        int score = 0;
        if (moves_searched == 0) {
            score = -negamax(w, pos, new_depth, -beta, -alpha, ply + 1, pv_node, ss + 1, !pv_node && !cut_node, gives_chk);
        } else {
            // Fractional History-adjusted Late Move Reductions (LMR) for quiets and captures
            // with root Transformer top-3 policy protection and cutnode / tt_pv awareness
            int r = 0;
            bool do_lmr = false;
            float root_pol_prob = 0.0f;
            int root_pol_rank = (root_node && root_top_policy_count_ > 0)
                ? root_policy_rank(m, &root_pol_prob)
                : -1;
            const bool protect_root_top1 = (root_pol_rank == 0 && root_pol_prob >= 0.25f);
            const bool protect_root_top3 = (root_pol_rank >= 0 && root_pol_prob >= 0.08f);

            if (!is_queen_promo && !protect_root_top1) {
                if (depth >= 3 && moves_searched >= (pv_node ? 3 : 1) && (quiet || !good_cap)) {
                    do_lmr = true;
                } else if (depth == 2 && moves_searched >= (pv_node ? 4 : 2) && quiet && !gives_chk) {
                    do_lmr = true;
                } else if (depth >= 4 && moves_searched >= 2 && !pv_node && tactical && !gives_chk) {
                    do_lmr = true;
                }
            }

            if (do_lmr) {
                int d_idx = std::min(depth, 63);
                int m_idx = std::min(moves_searched, 63);
                int r_scaled = LMR_TABLE[d_idx][m_idx];

                if (tt_pv) r_scaled -= LMR_SCALE;
                if (tt_pv && tt_hit && tt_score <= alpha) r_scaled += LMR_SCALE;
                if (!improving) r_scaled += LMR_SCALE;
                if (is_killer_or_counter) r_scaled -= LMR_SCALE;
                if (gives_chk) r_scaled -= LMR_SCALE;
                if (in_check) r_scaled -= LMR_SCALE;
                if (mate_threat) r_scaled -= LMR_SCALE;
                if (cut_node) r_scaled += LMR_SCALE;
                if (tt_capture && quiet) r_scaled += LMR_SCALE;
                if ((ss + 1)->cutoff_cnt > 3) r_scaled += LMR_SCALE;
                if (protect_root_top3) r_scaled -= 2 * LMR_SCALE;
                if (corr_abs > 0) {
                    // Gently reduce LMR in positions where correction history flags high eval volatility
                    r_scaled -= std::min((corr_abs * LMR_SCALE) / 140, LMR_SCALE);
                }
                if (w.thread_id > 0) {
                    r_scaled += (((depth + ply + w.thread_id) & 1) ? -(LMR_SCALE / 2) : (LMR_SCALE / 3));
                }
                if (quiet) {
                    r_scaled -= std::clamp((quiet_hist * LMR_SCALE) / 6400, -2 * LMR_SCALE, 3 * LMR_SCALE);
                } else {
                    if (good_cap) r_scaled -= (LMR_SCALE * 3) / 2;
                    r_scaled -= std::clamp((cap_hist_val * LMR_SCALE) / 4500, -2 * LMR_SCALE, 2 * LMR_SCALE);
                }
                int max_r = protect_root_top3
                    ? std::min(1, std::max(0, new_depth - 1))
                    : std::max(0, new_depth - 1);
                r = std::clamp(r_scaled / LMR_SCALE, 0, max_r);
            }

            // Reduced zero-window search
            score = -negamax(w, pos, new_depth - r, -alpha - 1, -alpha, ply + 1, false, ss + 1, true, gives_chk);

            // Re-search at full (or deeper/shallower) depth zero-window if reduced search beat alpha
            if (score > alpha && r > 0 && !stop_flag_.load(std::memory_order_relaxed)) {
                bool do_deeper = (!in_check && new_depth >= 5 &&
                                  best_score > SCORE_MATED_IN_MAX_PLY &&
                                  score > best_score + 40 + 2 * new_depth &&
                                  ply < MAX_PLY - 4);
                bool do_shallower = (r >= 2 && new_depth >= 5 &&
                                     best_score > SCORE_MATED_IN_MAX_PLY &&
                                     score < best_score + new_depth);
                int research_depth = new_depth + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0);
                if (research_depth > new_depth - r) {
                    score = -negamax(w, pos, research_depth, -alpha - 1, -alpha, ply + 1, false, ss + 1, !cut_node, gives_chk);
                }
            }

            // Re-search with full window on PV node
            if (score > alpha && score < beta && pv_node && !stop_flag_.load(std::memory_order_relaxed)) {
                score = -negamax(w, pos, new_depth, -beta, -alpha, ply + 1, true, ss + 1, false, gives_chk);
            }
        }

        pos.unmake_move();

        if (root_node) {
            w.root_nodes[m_from][m_to] += (w.nodes - nodes_before);
        }

        if (stop_flag_.load(std::memory_order_relaxed)) return 0;

        ++moves_searched;

        if (quiet && quiet_cnt < MAX_MOVES) {
            quiets_tried[quiet_cnt] = m;
            quiet_pieces[quiet_cnt] = moved_idx;
            ++quiet_cnt;
        } else if (tactical && cap_cnt < MAX_MOVES) {
            caps_tried[cap_cnt++] = m;
        }

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;

                // Update triangular PV table
                w.pv_table[ply][0] = m;
                int child_len = w.pv_length[ply + 1];
                for (int j = 0; j < child_len; ++j) {
                    w.pv_table[ply][j + 1] = w.pv_table[ply + 1][j];
                }
                w.pv_length[ply] = child_len + 1;

                if (alpha >= beta) {
                    if (excluded == MOVE_NONE) {
                        ++ss->cutoff_cnt;
                    }
                    int bonus_depth = depth + ((best_score > beta + 80 || (!in_check && static_eval <= alpha)) ? 1 : 0);
                    int bonus = history_bonus(bonus_depth);
                    int malus = history_malus(bonus_depth);

                    if (quiet) {
                        // Update killers, countermove, threat butterfly + pawn + 1/2/4/6-ply continuation history
                        if (w.killers[ply][0] != m) {
                            w.killers[ply][1] = w.killers[ply][0];
                            w.killers[ply][0] = m;
                        }
                        if ((ss - 1)->moved_piece >= 0 && (ss - 1)->moved_to != SQ_NONE) {
                            w.countermoves[(ss - 1)->moved_piece][(ss - 1)->moved_to] = m;
                        }

                        for (int q = 0; q < quiet_cnt; ++q) {
                            Move qm = quiets_tried[q];
                            int qp = quiet_pieces[q];
                            int delta = (qm == m) ? bonus : -malus;
                            Square qf = move_from(qm);
                            Square qt = move_to(qm);
                            int qfa = (enemy_pawn_att & bb::square_bb(qf)) != 0 ? 1 : 0;
                            int qta = (enemy_pawn_att & bb::square_bb(qt)) != 0 ? 1 : 0;

                            update_history_entry(w.history[node_stm][qf][qt][qfa][qta], delta);
                            if (qp >= 0) {
                                update_history_entry(w.pawn_hist_entry(node_pawn_idx, qp, qt), delta);
                                if ((ss - 1)->moved_piece >= 0 && (ss - 1)->moved_to != SQ_NONE) {
                                    update_history_entry(
                                        w.cont_entry((ss - 1)->moved_piece, (ss - 1)->moved_to, qp, qt),
                                        delta);
                                }
                                if ((ss - 2)->moved_piece >= 0 && (ss - 2)->moved_to != SQ_NONE) {
                                    update_history_entry(
                                        w.cont_entry((ss - 2)->moved_piece, (ss - 2)->moved_to, qp, qt),
                                        delta);
                                }
                                if ((ss - 4)->moved_piece >= 0 && (ss - 4)->moved_to != SQ_NONE) {
                                    update_history_entry(
                                        w.cont_entry((ss - 4)->moved_piece, (ss - 4)->moved_to, qp, qt),
                                        delta / 2);
                                }
                                if ((ss - 6)->moved_piece >= 0 && (ss - 6)->moved_to != SQ_NONE) {
                                    update_history_entry(
                                        w.cont_entry((ss - 6)->moved_piece, (ss - 6)->moved_to, qp, qt),
                                        delta / 4);
                                }
                            }
                        }
                        // Penalize failed captures tried before this quiet cutoff
                        if (cap_cnt > 0) {
                            update_capture_histories(w, pos, MOVE_NONE, caps_tried, cap_cnt, 0, malus / 2);
                        }
                    } else {
                        update_capture_histories(w, pos, m, caps_tried, cap_cnt, bonus, malus);
                        // Also penalize quiet moves that failed before this tactical cutoff
                        int q_malus = -(malus / 2);
                        for (int q = 0; q < quiet_cnt; ++q) {
                            Move qm = quiets_tried[q];
                            int qp = quiet_pieces[q];
                            Square qf = move_from(qm);
                            Square qt = move_to(qm);
                            int qfa = (enemy_pawn_att & bb::square_bb(qf)) != 0 ? 1 : 0;
                            int qta = (enemy_pawn_att & bb::square_bb(qt)) != 0 ? 1 : 0;
                            update_history_entry(w.history[node_stm][qf][qt][qfa][qta], q_malus);
                            if (qp >= 0) {
                                update_history_entry(w.pawn_hist_entry(node_pawn_idx, qp, qt), q_malus);
                                if ((ss - 1)->moved_piece >= 0 && (ss - 1)->moved_to != SQ_NONE) {
                                    update_history_entry(
                                        w.cont_entry((ss - 1)->moved_piece, (ss - 1)->moved_to, qp, qt),
                                        q_malus);
                                }
                                if ((ss - 2)->moved_piece >= 0 && (ss - 2)->moved_to != SQ_NONE) {
                                    update_history_entry(
                                        w.cont_entry((ss - 2)->moved_piece, (ss - 2)->moved_to, qp, qt),
                                        q_malus);
                                }
                                if ((ss - 4)->moved_piece >= 0 && (ss - 4)->moved_to != SQ_NONE) {
                                    update_history_entry(
                                        w.cont_entry((ss - 4)->moved_piece, (ss - 4)->moved_to, qp, qt),
                                        q_malus / 2);
                                }
                                if ((ss - 6)->moved_piece >= 0 && (ss - 6)->moved_to != SQ_NONE) {
                                    update_history_entry(
                                        w.cont_entry((ss - 6)->moved_piece, (ss - 6)->moved_to, qp, qt),
                                        q_malus / 4);
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    if (legal_moves == 0) {
        if (excluded != MOVE_NONE) return alpha;
        return in_check ? (-SCORE_MATE + ply) : SCORE_DRAW;
    }

    if (excluded == MOVE_NONE) {
        Bound bound = (best_score >= beta) ? BOUND_LOWER :
                      (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
        tt_.store(pos.hash(), best_move, best_score, tt_raw_eval, depth, bound, ply, tt_pv);

        if (!in_check && !eval_lazy &&
            (best_move == MOVE_NONE || !is_tactical(best_move)) &&
            std::abs(best_score) < SCORE_MATE_IN_MAX_PLY &&
            std::abs(static_eval) < SCORE_MATE_IN_MAX_PLY &&
            !(bound == BOUND_LOWER && best_score <= static_eval) &&
            !(bound == BOUND_UPPER && best_score >= static_eval)) {
            update_corr_hist(w, pos, depth, static_eval, best_score, ss);
        }
    }

    return best_score;
}

void Searcher::run_helper(WorkerState& w, Position pos, int max_depth,
                          const std::shared_ptr<const nnue::NnueWeights>& search_nnue) {
    w.nodes = 0;
    w.shared_nodes.store(0, std::memory_order_relaxed);
    w.seldepth = 0;
    w.completed_depth = 0;
    w.best_move = MOVE_NONE;
    w.best_score = 0;
    w.nmp_min_ply = 0;
    w.is_main = false;
    w.sync_nnue_weights(search_nnue);
    std::memset(w.killers, 0, sizeof(w.killers));
    if (search_nnue) {
        w.nnue_stack->reset(*search_nnue, pos);
    }
    for (auto& s : w.stack_buf) {
        s.static_eval = SCORE_NONE;
        s.corr_abs = 0;
        s.excluded = MOVE_NONE;
        s.current_move = MOVE_NONE;
        s.moved_piece = -1;
        s.moved_to = SQ_NONE;
        s.double_extensions = 0;
        s.cutoff_cnt = 0;
        s.moved_from_att = 0;
        s.moved_to_att = 0;
    }
    StackEntry* hss = &w.stack_buf[6];
    const bool h_in_check = pos.in_check();
    const int tid = w.thread_id;

    static constexpr int SKIP_SIZE[8]  = {1, 1, 2, 2, 2, 2, 3, 3};
    static constexpr int SKIP_PHASE[8] = {0, 1, 0, 1, 2, 3, 0, 1};
    const int skip_size = SKIP_SIZE[tid & 7];
    const int skip_phase = SKIP_PHASE[tid & 7];

    int prev_score = 0;
    int d = 1 + (tid & 1);
    const int helper_limit = std::min(MAX_PLY - 1, std::max(max_depth + 4, 16));
    while (d <= helper_limit && !stop_flag_.load(std::memory_order_relaxed)) {
        w.seldepth = 0;

        int alpha = -SCORE_INF;
        int beta = SCORE_INF;
        int delta = 14 + 5 * (tid % 4);

        if (d >= 4 && std::abs(prev_score) < SCORE_MATE_IN_MAX_PLY) {
            alpha = std::max(-SCORE_INF, prev_score - delta);
            beta = std::min(SCORE_INF, prev_score + delta);
        }

        int score = 0;
        int fail_high_cnt = 0;
        while (!stop_flag_.load(std::memory_order_relaxed)) {
            int asp_depth = std::max(1, d - std::min(fail_high_cnt, 3));
            score = negamax(w, pos, asp_depth, alpha, beta, 0, true, hss, false, h_in_check);
            if (stop_flag_.load(std::memory_order_relaxed)) break;

            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-SCORE_INF, alpha - delta);
                delta += delta / 2 + 5;
                fail_high_cnt = 0;
            } else if (score >= beta) {
                beta = std::min(SCORE_INF, beta + delta);
                delta += delta / 2 + 5;
                if (std::abs(score) < SCORE_MATE_IN_MAX_PLY) ++fail_high_cnt;
            } else {
                break;
            }

            if (delta > 500) {
                alpha = -SCORE_INF;
                beta = SCORE_INF;
                fail_high_cnt = 0;
            }
        }

        if (stop_flag_.load(std::memory_order_relaxed)) break;

        w.completed_depth = d;
        w.best_score = score;
        if (w.pv_length[0] > 0 && w.pv_table[0][0] != MOVE_NONE) {
            w.best_move = w.pv_table[0][0];
        }
        prev_score = score;

        // Lazy SMP depth staggering: Stockfish-style skip schedule + avoid duplicating main depth
        ++d;
        if (d < helper_limit) {
            int main_d = main_completed_depth_.load(std::memory_order_relaxed);
            if (d <= main_d) {
                d = std::min(helper_limit, main_d + 1 + ((tid + main_d) & 1));
            } else if (d > 2 && ((d + skip_phase) / skip_size) % 2 == 0) {
                ++d;
            }
        }
    }

    w.shared_nodes.store(w.nodes, std::memory_order_relaxed);
}

SearchResult Searcher::go(Position pos, const SearchLimits& limits, bool silent) {
    start_time_ = std::chrono::steady_clock::now();
    stop_flag_.store(false, std::memory_order_relaxed);
    tt_.new_search();
    main_completed_depth_.store(0, std::memory_order_relaxed);

    // Snapshot immutable NNUE weights for this search (shared lock-free across threads)
    std::shared_ptr<const nnue::NnueWeights> search_nnue = use_nnue_ ? nnue_weights_ : nullptr;
    const char* nnue_state = search_nnue ? "on" : "off";

    // Check legal moves at root
    MoveList root_moves;
    movegen::generate_legal(pos, root_moves);
    if (root_moves.count == 0) {
        SearchResult empty{};
        if (!silent) {
            std::cout << "info string vijo_neo version=" << ENGINE_VERSION
                      << " nnue=" << nnue_state
                      << " rss_mb=" << std::fixed << std::setprecision(1) << get_rss_mb()
                      << " hash_mb=" << tt_.size_mb()
                      << " threads=" << threads_
                      << " depth=0 nodes=0 nps=0 score_cp=0\n";
            std::cout << "bestmove 0000" << std::endl;
        }
        return empty;
    }

    // Configure time limits (with sudden-death inc==0 safety for 3+0 games)
    use_time_limit_ = false;
    use_soft_limit_ = false;
    soft_limit_ms_ = 0;
    hard_limit_ms_ = 0;
    max_nodes_ = limits.nodes;

    int max_depth = std::clamp(limits.depth, 1, MAX_PLY - 1);
    int overhead = std::max(0, limits.move_overhead);

    bool fixed_time = (limits.movetime >= 0);
    bool fixed_depth = (limits.depth < MAX_PLY - 1);
    bool fixed_nodes = (limits.nodes > 0);
    bool is_clock_game = !limits.infinite && !fixed_time &&
                         ((pos.side_to_move() == WHITE && limits.wtime >= 0) ||
                          (pos.side_to_move() == BLACK && limits.btime >= 0));
    int my_time = -1;
    int my_inc = 0;
    bool sd_low_clock = false;
    bool sd_emergency_single = false;

    if (fixed_time) {
        use_time_limit_ = true;
        hard_limit_ms_ = std::max(1, limits.movetime - overhead);
        soft_limit_ms_ = hard_limit_ms_;
    } else if (is_clock_game) {
        my_time = (pos.side_to_move() == WHITE) ? limits.wtime : limits.btime;
        my_inc = (pos.side_to_move() == WHITE) ? limits.winc : limits.binc;
        int safe_overhead = overhead + (my_inc == 0 ? 45 : 20);
        int sudden_death_reserve = (my_inc == 0) ? std::min(my_time / 12, 800) : 0;
        int time_left = std::max(1, my_time - safe_overhead - sudden_death_reserve);
        sd_low_clock = (my_inc == 0 && my_time < 12000);
        sd_emergency_single = (my_inc == 0 && my_time <= 3000);

        int fm = std::max(1, pos.fullmove_number());
        int mtg = 30;
        if (limits.movestogo > 0) {
            mtg = std::min(limits.movestogo, 50);
        } else if (my_inc == 0) {
            // Sudden-death (e.g., 3+0, 1+0): pace cleanly over long 120-move games
            mtg = std::clamp(46 - fm / 4, 26, 44);
        } else {
            mtg = std::clamp(32 - fm / 4, 20, 32);
        }

        int64_t base = static_cast<int64_t>(time_left) / mtg + (static_cast<int64_t>(my_inc) * 3) / 4;
        if (my_inc == 0) {
            if (my_time <= 1000) {
                // Ultra-low-clock emergency mode: play 100+ instant moves on the final second without flagging
                max_depth = std::min(max_depth, my_time <= 300 ? 3 : 4);
                hard_limit_ms_ = 4;
                soft_limit_ms_ = 2;
            } else if (my_time <= 3000) {
                hard_limit_ms_ = std::max<int64_t>(6, static_cast<int64_t>(time_left) / 35);
                soft_limit_ms_ = std::max<int64_t>(4, static_cast<int64_t>(time_left) / 55);
            } else if (my_time <= 8000) {
                hard_limit_ms_ = std::max<int64_t>(15, static_cast<int64_t>(time_left) / 25);
                soft_limit_ms_ = std::max<int64_t>(10, static_cast<int64_t>(time_left) / 40);
            } else {
                int64_t hard_cap = std::max<int64_t>(1, static_cast<int64_t>(time_left) / 8);
                hard_limit_ms_ = std::clamp<int64_t>(
                    std::min<int64_t>(base * 3, hard_cap), 1, time_left);
                soft_limit_ms_ = std::clamp<int64_t>((base * 70) / 100, 1, hard_limit_ms_);
            }
        } else {
            hard_limit_ms_ = std::min<int64_t>(
                (static_cast<int64_t>(time_left) * 3) / 5,
                std::max<int64_t>(base * 3, static_cast<int64_t>(time_left) / 6));
            if (my_time < 800) {
                hard_limit_ms_ = std::min<int64_t>(hard_limit_ms_, std::max<int64_t>(10, static_cast<int64_t>(time_left) / 3));
            }
            hard_limit_ms_ = std::clamp<int64_t>(hard_limit_ms_, 1, time_left);
            soft_limit_ms_ = std::clamp<int64_t>((base * 70) / 100, 1, hard_limit_ms_);
        }
        use_time_limit_ = true;
        use_soft_limit_ = true;
    }

    // Single legal move fast reply (only in clock games, not fixed movetime/depth/infinite)
    bool single_legal_fast = (root_moves.count == 1 && is_clock_game && !fixed_depth && !fixed_nodes);
    if (single_legal_fast) {
        max_depth = std::min(max_depth, 4);
    }

    // Prepare main worker
    main_worker_.nodes = 0;
    main_worker_.shared_nodes.store(0, std::memory_order_relaxed);
    main_worker_.seldepth = 0;
    main_worker_.completed_depth = 0;
    main_worker_.best_move = root_moves.moves[0];
    main_worker_.best_score = 0;
    main_worker_.nmp_min_ply = 0;
    main_worker_.is_main = true;
    main_worker_.thread_id = 0;
    main_worker_.sync_nnue_weights(search_nnue);
    std::memset(main_worker_.killers, 0, sizeof(main_worker_.killers));
    std::memset(main_worker_.root_nodes, 0, sizeof(main_worker_.root_nodes));
    if (search_nnue) {
        main_worker_.nnue_stack->reset(*search_nnue, pos);
    }
    for (auto& s : main_worker_.stack_buf) {
        s.static_eval = SCORE_NONE;
        s.corr_abs = 0;
        s.excluded = MOVE_NONE;
        s.current_move = MOVE_NONE;
        s.moved_piece = -1;
        s.moved_to = SQ_NONE;
        s.double_extensions = 0;
        s.cutoff_cnt = 0;
        s.moved_from_att = 0;
        s.moved_to_att = 0;
    }
    StackEntry* root_ss = &main_worker_.stack_buf[6];

    // Snapshot immutable root position BEFORE launching helpers (prevents pos.history_ race)
    const Position base_pos = pos;

    // RAII guard ensures all Lazy SMP helper threads stop and join on every exit path
    struct HelperJoinGuard {
        std::atomic<bool>& stop;
        std::vector<std::thread> threads;

        void stop_and_join() {
            if (threads.empty()) return;
            stop.store(true, std::memory_order_relaxed);
            for (auto& th : threads) {
                if (th.joinable()) th.join();
            }
            threads.clear();
        }
        ~HelperJoinGuard() { stop_and_join(); }
    };

    HelperJoinGuard helper_guard{stop_flag_, {}};
    const bool use_helpers = (threads_ > 1 && !single_legal_fast && !sd_emergency_single);
    if (use_helpers) {
        ensure_helper_workers();
        helper_guard.threads.reserve(static_cast<size_t>(threads_ - 1));
        for (int t = 1; t < threads_; ++t) {
            WorkerState* hw_ptr = helper_workers_[static_cast<size_t>(t - 1)].get();
            hw_ptr->shared_nodes.store(0, std::memory_order_relaxed);
            hw_ptr->completed_depth = 0;
            hw_ptr->best_move = MOVE_NONE;
            hw_ptr->best_score = 0;
            Position helper_pos = base_pos; // copied synchronously on main thread
            helper_guard.threads.emplace_back(
                [this, hw_ptr, hpos = std::move(helper_pos), max_depth, search_nnue]() mutable {
                    run_helper(*hw_ptr, std::move(hpos), max_depth, search_nnue);
                });
        }
    }

    Move best_move = root_moves.moves[0];
    int best_score = 0;
    int prev_score = 0;
    double avg_score = 0.0;
    bool has_avg_score = false;
    int best_move_stability = 0;
    bool root_in_check = pos.in_check();

    // Iterative Deepening with Aspiration Windows
    for (int depth = 1; depth <= max_depth; ++depth) {
        main_worker_.seldepth = 0;
        std::memset(main_worker_.root_nodes, 0, sizeof(main_worker_.root_nodes));
        uint64_t iter_start_nodes = main_worker_.nodes;

        int alpha = -SCORE_INF;
        int beta = SCORE_INF;
        int delta = 16;

        if (depth >= 4 && std::abs(prev_score) < SCORE_MATE_IN_MAX_PLY) {
            alpha = std::max(-SCORE_INF, prev_score - delta);
            beta = std::min(SCORE_INF, prev_score + delta);
        }

        int score = 0;
        int fail_high_cnt = 0;
        while (true) {
            int asp_depth = std::max(1, depth - std::min(fail_high_cnt, 3));
            score = negamax(main_worker_, pos, asp_depth, alpha, beta, 0, true, root_ss, false, root_in_check);
            if (stop_flag_.load(std::memory_order_relaxed) && main_worker_.completed_depth >= 1) {
                break;
            }

            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-SCORE_INF, alpha - delta);
                delta += delta / 2 + 5;
                fail_high_cnt = 0;
            } else if (score >= beta) {
                beta = std::min(SCORE_INF, beta + delta);
                delta += delta / 2 + 5;
                if (std::abs(score) < SCORE_MATE_IN_MAX_PLY) ++fail_high_cnt;
            } else {
                break;
            }

            if (delta > 500) {
                alpha = -SCORE_INF;
                beta = SCORE_INF;
                fail_high_cnt = 0;
            }
        }

        if (stop_flag_.load(std::memory_order_relaxed) && main_worker_.completed_depth >= 1) {
            break;
        }

        main_worker_.completed_depth = depth;
        main_completed_depth_.store(depth, std::memory_order_relaxed);
        if (main_worker_.pv_length[0] > 0 && main_worker_.pv_table[0][0] != MOVE_NONE) {
            Move iter_best = main_worker_.pv_table[0][0];
            if (iter_best == best_move) {
                ++best_move_stability;
            } else {
                best_move = iter_best;
                best_move_stability = 0;
            }
        }
        best_score = score;
        main_worker_.best_move = best_move;
        main_worker_.best_score = best_score;

        int ms = elapsed_ms();
        uint64_t tn = total_nodes();
        uint64_t nps = (ms > 0) ? (tn * 1000ULL) / static_cast<uint64_t>(ms) : tn * 1000ULL;

        if (!silent) {
            std::cout << "info depth " << depth
                      << " seldepth " << main_worker_.seldepth
                      << " score " << format_score(best_score)
                      << " nodes " << tn
                      << " nps " << nps
                      << " time " << ms
                      << " hashfull " << tt_.hashfull()
                      << " pv";
            for (int i = 0; i < main_worker_.pv_length[0]; ++i) {
                std::cout << ' ' << move_to_uci(main_worker_.pv_table[0][i]);
            }
            std::cout << std::endl;
        }

        // Stop early on forced mate found within reasonable depth
        if (use_soft_limit_ && depth >= 5 && std::abs(best_score) >= SCORE_MATE_IN_MAX_PLY) {
            int mate_plies = SCORE_MATE - std::abs(best_score);
            if (depth >= mate_plies + 2) {
                break;
            }
        }

        // Emergency sudden-death low-clock fast exit as soon as soft limit is hit
        if (use_soft_limit_ && sd_emergency_single && ms >= soft_limit_ms_) {
            break;
        }

        // Adaptive soft time cap: best-move stability + node-fraction TM + score-drop scaling
        if (use_soft_limit_ && depth >= 5) {
            static constexpr double STABILITY_SCALE[6] = {1.35, 1.15, 1.00, 0.90, 0.80, 0.72};
            double scale = STABILITY_SCALE[std::min(best_move_stability, 5)];

            uint64_t iter_nodes = std::max<uint64_t>(1, main_worker_.nodes - iter_start_nodes);
            uint64_t bm_nodes = main_worker_.root_nodes[move_from(best_move)][move_to(best_move)];
            double bm_frac = static_cast<double>(bm_nodes) / static_cast<double>(iter_nodes);
            double node_scale = std::clamp((1.50 - bm_frac) * 1.15, 0.55, 1.50);
            scale *= node_scale;

            int iter_drop = prev_score - best_score;
            int avg_drop = (has_avg_score && std::abs(best_score) < SCORE_MATE_IN_MAX_PLY)
                ? static_cast<int>(std::lround(avg_score - static_cast<double>(best_score)))
                : iter_drop;
            int drop = std::max(iter_drop, avg_drop);
            if (depth >= 6 && best_move_stability >= 4 && bm_frac > 0.70 &&
                std::abs(best_score - prev_score) <= 15 && std::abs(avg_drop) <= 20) {
                double easy_cap = (bm_frac > 0.85) ? 0.55 : 0.68;
                scale = std::min(scale, easy_cap);
            } else if (!sd_low_clock) {
                if (my_inc == 0) {
                    if (drop >= 100) scale *= 1.45;
                    else if (drop >= 50) scale *= 1.28;
                    else if (drop >= 25) scale *= 1.15;
                } else {
                    if (drop >= 100) scale *= 1.55;
                    else if (drop >= 50) scale *= 1.32;
                    else if (drop >= 20) scale *= 1.15;
                }
            }

            // Hybrid Transformer root policy dynamic TM:
            // trim slightly on strong stable agreement; allow bounded extension on complex middlegame disagreement
            if (root_top_policy_count_ > 0 && depth >= 6 && !sd_emergency_single) {
                const Move tf_top = root_top_policy_[0];
                const float tf_prob = root_top_policy_prob_[0];
                if (best_move == tf_top && tf_prob >= 0.35f &&
                    best_move_stability >= 2 && std::abs(best_score - prev_score) <= 20) {
                    scale *= 0.88;
                } else if (best_move != tf_top && tf_prob >= 0.30f && !sd_low_clock &&
                           std::abs(best_score) < 350 &&
                           pos.fullmove_number() >= 6 && pos.fullmove_number() <= 45) {
                    scale *= 1.15;
                }
            }

            if (sd_low_clock) {
                scale = std::clamp(scale, 0.40, 1.00);
            } else if (my_inc == 0) {
                scale = std::clamp(scale, 0.42, 1.45);
            } else {
                scale = std::clamp(scale, 0.42, 2.30);
            }

            int64_t effective_soft = std::min<int64_t>(
                hard_limit_ms_,
                static_cast<int64_t>(static_cast<double>(soft_limit_ms_) * scale));
            if (ms >= effective_soft) {
                break;
            }
        }

        if (depth >= 4 && std::abs(best_score) < SCORE_MATE_IN_MAX_PLY) {
            if (!has_avg_score) {
                avg_score = static_cast<double>(best_score);
                has_avg_score = true;
            } else {
                avg_score = 0.65 * avg_score + 0.35 * static_cast<double>(best_score);
            }
        }
        prev_score = best_score;
    }

    helper_guard.stop_and_join();

    int final_depth = main_worker_.completed_depth;
    int final_seldepth = main_worker_.seldepth;

    // Best-thread voting across completed Lazy SMP workers (only when Threads > 1 and not fixed-depth)
    if (use_helpers && !fixed_depth) {
        std::vector<const WorkerState*> valid_workers;
        valid_workers.reserve(static_cast<size_t>(threads_));
        if (main_worker_.completed_depth > 0 && main_worker_.best_move != MOVE_NONE &&
            base_pos.is_legal(main_worker_.best_move)) {
            valid_workers.push_back(&main_worker_);
        }
        const size_t active = std::min(helper_workers_.size(), static_cast<size_t>(threads_ - 1));
        for (size_t i = 0; i < active; ++i) {
            const WorkerState* hw = helper_workers_[i].get();
            if (hw->completed_depth > 0 && hw->best_move != MOVE_NONE &&
                base_pos.is_legal(hw->best_move)) {
                valid_workers.push_back(hw);
            }
        }

        if (valid_workers.size() > 1) {
            const WorkerState* best_w = &main_worker_;
            // Priority 1: shortest forced winning mate found by any thread
            const WorkerState* mate_w = nullptr;
            bool any_non_mated = false;
            for (const WorkerState* w : valid_workers) {
                if (w->best_score > SCORE_MATED_IN_MAX_PLY) any_non_mated = true;
                if (w->best_score >= SCORE_MATE_IN_MAX_PLY) {
                    if (!mate_w || w->best_score > mate_w->best_score ||
                        (w->best_score == mate_w->best_score && w->completed_depth > mate_w->completed_depth)) {
                        mate_w = w;
                    }
                }
            }
            if (mate_w) {
                best_w = mate_w;
            } else if (!any_non_mated) {
                // Priority 2a: all threads see forced mated -> pick longest survival (highest score)
                for (const WorkerState* w : valid_workers) {
                    if (w->best_score > best_w->best_score ||
                        (w->best_score == best_w->best_score && w->completed_depth > best_w->completed_depth)) {
                        best_w = w;
                    }
                }
            } else {
                // Priority 2b: depth-weighted score voting across non-mated threads
                std::vector<const WorkerState*> pool;
                pool.reserve(valid_workers.size());
                int min_score = SCORE_INF;
                for (const WorkerState* w : valid_workers) {
                    if (w->best_score <= SCORE_MATED_IN_MAX_PLY) continue;
                    pool.push_back(w);
                    if (w->best_score < min_score) min_score = w->best_score;
                }
                int64_t best_vote = -1;
                best_w = pool[0];
                for (const WorkerState* w : pool) {
                    int64_t vote = 0;
                    for (const WorkerState* o : pool) {
                        if (o->best_move == w->best_move) {
                            vote += static_cast<int64_t>(o->best_score - min_score + 14) * o->completed_depth;
                        }
                    }
                    if (vote > best_vote ||
                        (vote == best_vote && w->completed_depth > best_w->completed_depth) ||
                        (vote == best_vote && w->completed_depth == best_w->completed_depth &&
                         w->best_score > best_w->best_score)) {
                        best_vote = vote;
                        best_w = w;
                    }
                }
            }

            const bool adopt_helper = (best_w != &main_worker_) && (
                best_w->best_score >= SCORE_MATE_IN_MAX_PLY ||
                (main_worker_.best_score <= SCORE_MATED_IN_MAX_PLY && best_w->best_score > main_worker_.best_score) ||
                best_w->completed_depth > main_worker_.completed_depth ||
                (best_w->completed_depth == main_worker_.completed_depth &&
                 best_w->best_score > main_worker_.best_score + 15));

            if (adopt_helper) {
                best_move = best_w->best_move;
                best_score = best_w->best_score;
                final_depth = best_w->completed_depth;
                final_seldepth = std::max(main_worker_.seldepth, best_w->seldepth);
                if (!silent) {
                    int ms = elapsed_ms();
                    uint64_t tn = total_nodes();
                    uint64_t nps = (ms > 0) ? (tn * 1000ULL) / static_cast<uint64_t>(ms) : tn * 1000ULL;
                    std::cout << "info depth " << final_depth
                              << " seldepth " << final_seldepth
                              << " score " << format_score(best_score)
                              << " nodes " << tn
                              << " nps " << nps
                              << " time " << ms
                              << " hashfull " << tt_.hashfull()
                              << " pv";
                    for (int i = 0; i < best_w->pv_length[0]; ++i) {
                        std::cout << ' ' << move_to_uci(best_w->pv_table[0][i]);
                    }
                    std::cout << std::endl;
                }
            }
        }
    }

    int final_ms = elapsed_ms();
    uint64_t final_nodes = total_nodes();
    uint64_t final_nps = (final_ms > 0) ? (final_nodes * 1000ULL) / static_cast<uint64_t>(final_ms) : final_nodes * 1000ULL;

    if (!silent) {
        std::cout << "info string vijo_neo version=" << ENGINE_VERSION
                  << " nnue=" << nnue_state
                  << " rss_mb=" << std::fixed << std::setprecision(1) << get_rss_mb()
                  << " hash_mb=" << tt_.size_mb()
                  << " threads=" << threads_
                  << " depth=" << final_depth
                  << " nodes=" << final_nodes
                  << " nps=" << final_nps
                  << " score_cp=" << score_to_telemetry_cp(best_score)
                  << "\n";
        std::cout << "bestmove " << move_to_uci(best_move) << std::endl;
    }

    SearchResult res;
    res.best_move = best_move;
    res.score = best_score;
    res.depth = final_depth;
    res.seldepth = final_seldepth;
    res.nodes = final_nodes;
    res.time_ms = static_cast<uint64_t>(final_ms);
    return res;
}

} // namespace vijo
