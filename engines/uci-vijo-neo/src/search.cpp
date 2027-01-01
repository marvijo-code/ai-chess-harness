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
constexpr int CORR_HIST_SCALE = 256;
constexpr int CORR_HIST_MAX = 16384;
constexpr size_t CONT_HIST_SIZE = 12ULL * 64ULL * 12ULL * 64ULL;

constexpr int MVV_VALUE[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 950, 10000};

int LMR_TABLE[64][64] = {};
bool LMR_INITIALIZED = false;

int clamp_eval(int score) {
    return std::clamp(score, SCORE_MATED_IN_MAX_PLY + 1, SCORE_MATE_IN_MAX_PLY - 1);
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
      cont_hist(std::make_unique<int16_t[]>(CONT_HIST_SIZE)) {
    clear();
}

void Searcher::WorkerState::clear() {
    eval.clear_pawn_hash();
    std::memset(history, 0, sizeof(history));
    std::memset(cap_hist, 0, sizeof(cap_hist));
    std::memset(cont_hist.get(), 0, CONT_HIST_SIZE * sizeof(int16_t));
    std::memset(pawn_corr, 0, sizeof(pawn_corr));
    std::memset(non_pawn_corr, 0, sizeof(non_pawn_corr));
    std::memset(killers, 0, sizeof(killers));
    std::memset(countermoves, 0, sizeof(countermoves));
    std::memset(pv_table, 0, sizeof(pv_table));
    std::memset(pv_length, 0, sizeof(pv_length));
    nodes = 0;
    seldepth = 0;
    completed_depth = 0;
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

void Searcher::init_lmr_table() {
    if (LMR_INITIALIZED) return;
    for (int d = 1; d < 64; ++d) {
        for (int m = 1; m < 64; ++m) {
            LMR_TABLE[d][m] = static_cast<int>(0.75 + std::log(static_cast<double>(d)) *
                                                        std::log(static_cast<double>(m)) / 2.25);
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
}

void Searcher::set_threads(int threads) {
    threads_ = std::clamp(threads, 1, 64);
}

bool Searcher::set_eval_file(const std::string& path, std::string* error_out) {
    eval_file_ = path;
    main_worker_.eval.set_eval_file(path);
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
        const nnue::NnueAccumulator& acc = w.nnue_stack->ensure_computed(*w.active_nnue, ply);
        return clamp_eval(nnue::evaluate(*w.active_nnue, acc, pos.side_to_move()));
    }
    return clamp_eval(w.eval.evaluate(pos));
}

int Searcher::adjust_eval(const WorkerState& w, const Position& pos, int raw_eval) const {
    Color stm = pos.side_to_move();
    int p_corr = static_cast<int>(w.pawn_corr[stm][pos.pawn_hash() & CORR_HIST_MASK]);
    int wp_corr = static_cast<int>(w.non_pawn_corr[stm][WHITE][pos.non_pawn_hash(WHITE) & CORR_HIST_MASK]);
    int bp_corr = static_cast<int>(w.non_pawn_corr[stm][BLACK][pos.non_pawn_hash(BLACK) & CORR_HIST_MASK]);

    int corr = (p_corr * 4 + wp_corr * 3 + bp_corr * 3) / (CORR_HIST_SCALE * 4);
    return clamp_eval(raw_eval + corr);
}

void Searcher::update_corr_hist(WorkerState& w, const Position& pos, int depth, int static_eval, int best_score) {
    Color stm = pos.side_to_move();
    int weight = std::min(depth * depth + 2 * depth + 1, 128);
    int scaled_diff = std::clamp((best_score - static_eval) * CORR_HIST_SCALE,
                                 -CORR_HIST_MAX * 4, CORR_HIST_MAX * 4);

    auto update_entry = [&](int16_t& entry) {
        int cur = static_cast<int>(entry);
        int updated = (cur * (256 - weight) + scaled_diff * weight) / 256;
        entry = static_cast<int16_t>(std::clamp(updated, -CORR_HIST_MAX, CORR_HIST_MAX));
    };

    update_entry(w.pawn_corr[stm][pos.pawn_hash() & CORR_HIST_MASK]);
    update_entry(w.non_pawn_corr[stm][WHITE][pos.non_pawn_hash(WHITE) & CORR_HIST_MASK]);
    update_entry(w.non_pawn_corr[stm][BLACK][pos.non_pawn_hash(BLACK) & CORR_HIST_MASK]);
}

int Searcher::elapsed_ms() const {
    auto now = std::chrono::steady_clock::now();
    return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count());
}

void Searcher::check_time(WorkerState& w) {
    if (!w.is_main) return;
    if (w.completed_depth < 1) return;

    if (max_nodes_ > 0 && w.nodes >= max_nodes_) {
        stop_flag_.store(true, std::memory_order_relaxed);
        return;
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
                                        const Move* caps, int cap_cnt, int depth) {
    int bonus = std::min(depth * depth * 16, 2000);
    auto get_cap_pt = [&](Move m) -> PieceType {
        if (is_ep(m)) return PAWN;
        Piece cap = pos.piece_on(move_to(m));
        return cap != NO_PIECE ? piece_type(cap) : PAWN;
    };

    Piece best_p = pos.piece_on(move_from(best));
    if (best_p != NO_PIECE) {
        update_history_entry(
            w.cap_hist[piece_index(best_p)][move_to(best)][get_cap_pt(best)], bonus);
    }

    for (int i = 0; i < cap_cnt; ++i) {
        Move m = caps[i];
        if (m == best) continue;
        Piece p = pos.piece_on(move_from(m));
        if (p != NO_PIECE) {
            update_history_entry(
                w.cap_hist[piece_index(p)][move_to(m)][get_cap_pt(m)], -bonus);
        }
    }
}

void Searcher::score_moves(WorkerState& w, const Position& pos, const MoveList& list,
                           int* scores, Move tt_move, int ply, const StackEntry* ss) const {
    Color stm = pos.side_to_move();
    Move killer0 = w.killers[ply][0];
    Move killer1 = w.killers[ply][1];
    Move counter = ((ss - 1)->moved_piece >= 0 && (ss - 1)->moved_to != SQ_NONE)
        ? w.countermoves[(ss - 1)->moved_piece][(ss - 1)->moved_to]
        : MOVE_NONE;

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
            Piece pc = pos.piece_on(from);
            int p_idx = (pc != NO_PIECE) ? piece_index(pc) : -1;
            int h = static_cast<int>(w.history[stm][from][to]);
            h += static_cast<int>(w.cont_value((ss - 1)->moved_piece, (ss - 1)->moved_to, p_idx, to));
            h += static_cast<int>(w.cont_value((ss - 2)->moved_piece, (ss - 2)->moved_to, p_idx, to));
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

int Searcher::qsearch(WorkerState& w, Position& pos, int alpha, int beta, int ply, StackEntry* ss) {
    ++w.nodes;
    if ((w.nodes & 2047ULL) == 0) check_time(w);
    if (stop_flag_.load(std::memory_order_relaxed)) return 0;

    if (ply > w.seldepth) w.seldepth = ply;

    if (ply >= MAX_PLY - 1) {
        return adjust_eval(w, pos, evaluate_raw(w, pos, ply));
    }

    if (pos.is_repetition(ply) || pos.is_fifty_move_draw() || pos.is_insufficient_material()) {
        return SCORE_DRAW;
    }

    bool pv_node = (beta - alpha > 1);
    bool in_check = pos.in_check();

    // TT probe
    TTEntry tte{};
    bool tt_hit = tt_.probe(pos.hash(), tte);
    Move tt_move = tt_hit ? tte.move : MOVE_NONE;
    int tt_score = tt_hit ? score_from_tt(tte.score, ply) : SCORE_NONE;

    if (tt_hit && !pv_node) {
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
    int stand_pat = SCORE_NONE;

    if (!in_check) {
        if (tt_hit && tte.eval != SCORE_NONE) {
            raw_eval = tte.eval;
        } else {
            raw_eval = evaluate_raw(w, pos, ply);
        }
        stand_pat = adjust_eval(w, pos, raw_eval);

        best_score = stand_pat;
        if (tt_hit) {
            Bound b = tte.bound();
            if ((b == BOUND_LOWER && tt_score > best_score) ||
                (b == BOUND_UPPER && tt_score < best_score) ||
                b == BOUND_EXACT) {
                best_score = tt_score;
            }
        }

        if (best_score >= beta) {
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
    }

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
            scores[i] = 5000000 + sc;
        } else {
            scores[i] = static_cast<int>(w.history[pos.side_to_move()][move_from(m)][move_to(m)]);
        }
    }

    Move best_move = MOVE_NONE;
    int legal_moves = 0;

    for (int i = 0; i < list.count; ++i) {
        pick_next_move(list, scores, i);
        Move m = list.moves[i];

        if (!pos.is_legal(m)) continue;
        ++legal_moves;

        if (!in_check) {
            // Delta pruning
            if (!is_promotion(m)) {
                PieceType vic = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
                if (stand_pat + MVV_VALUE[vic] + 200 < alpha) {
                    continue;
                }
            }
            // SEE < 0 pruning in qsearch
            if (!pos.see_ge(m, 0)) {
                continue;
            }
        }

        Piece moved = pos.piece_on(move_from(m));
        ss->current_move = m;
        ss->moved_piece = (moved != NO_PIECE) ? piece_index(moved) : -1;
        ss->moved_to = move_to(m);

        if (w.active_nnue) {
            w.nnue_stack->push_delta(ply + 1, nnue::make_delta(pos, m));
        }
        pos.make_move(m);
        tt_.prefetch(pos.hash());
        int score = -qsearch(w, pos, -beta, -alpha, ply + 1, ss + 1);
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
              in_check ? SCORE_NONE : raw_eval, 0, bound, ply);

    return best_score;
}

int Searcher::negamax(WorkerState& w, Position& pos, int depth, int alpha, int beta,
                      int ply, bool pv_node, StackEntry* ss, bool cut_node) {
    w.pv_length[ply] = 0;

    if (ply > w.seldepth) w.seldepth = ply;

    if ((w.nodes & 2047ULL) == 0) check_time(w);
    if (stop_flag_.load(std::memory_order_relaxed)) return 0;

    bool root_node = (ply == 0);
    bool in_check = pos.in_check();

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
            return adjust_eval(w, pos, evaluate_raw(w, pos, ply));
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

    if (!pv_node && tt_hit && tt_depth >= depth) {
        if (tt_bound == BOUND_EXACT ||
            (tt_bound == BOUND_LOWER && tt_score >= beta) ||
            (tt_bound == BOUND_UPPER && tt_score <= alpha)) {
            return tt_score;
        }
    }

    // Static evaluation (raw + correction history) & improving flag
    int raw_eval = SCORE_NONE;
    int static_eval = SCORE_NONE;
    if (in_check) {
        ss->static_eval = SCORE_NONE;
    } else {
        if (tt_hit && tte.eval != SCORE_NONE) {
            raw_eval = tte.eval;
        } else {
            raw_eval = evaluate_raw(w, pos, ply);
        }
        static_eval = adjust_eval(w, pos, raw_eval);
        ss->static_eval = static_eval;
    }

    bool improving = false;
    if (!in_check) {
        if (ply >= 2 && (ss - 2)->static_eval != SCORE_NONE) {
            improving = (static_eval > (ss - 2)->static_eval);
        } else if (ply >= 4 && (ss - 4)->static_eval != SCORE_NONE) {
            improving = (static_eval > (ss - 4)->static_eval);
        }
    }

    // Internal Iterative Reductions (IIR)
    if (depth >= 4 && tt_move == MOVE_NONE && excluded == MOVE_NONE) {
        --depth;
    }

    // Whole-node pruning (non-PV, not in check, not singular search)
    if (!pv_node && !in_check && excluded == MOVE_NONE) {
        // 1. Reverse Futility Pruning (RFP)
        if (depth <= 7 && static_eval < SCORE_MATE_IN_MAX_PLY) {
            int rfp_margin = 75 * depth - (improving ? 50 : 0);
            if (static_eval - rfp_margin >= beta) {
                return static_eval;
            }
        }

        // 2. Razoring
        if (depth <= 3 && static_eval + 220 * depth <= alpha) {
            int r_score = qsearch(w, pos, alpha, beta, ply, ss);
            if (stop_flag_.load(std::memory_order_relaxed)) return 0;
            if (r_score <= alpha) {
                return r_score;
            }
        }

        // 3. Null-Move Pruning (NMP) with adaptive R and zugzwang guard
        if (depth >= 3 && static_eval >= beta &&
            (ss - 1)->current_move != MOVE_NONE &&
            pos.has_non_pawn_material(pos.side_to_move())) {
            int r = 3 + depth / 4 + std::min((static_eval - beta) / 200, 3);
            ss->current_move = MOVE_NONE;
            ss->moved_piece = -1;
            ss->moved_to = SQ_NONE;
            (ss + 1)->double_extensions = ss->double_extensions;

            if (w.active_nnue) {
                w.nnue_stack->push_null(ply + 1);
            }
            pos.make_null_move();
            tt_.prefetch(pos.hash());
            int null_score = -negamax(w, pos, depth - 1 - r, -beta, -beta + 1, ply + 1, false, ss + 1, !cut_node);
            pos.unmake_null_move();

            if (stop_flag_.load(std::memory_order_relaxed)) return 0;

            if (null_score >= beta) {
                if (null_score >= SCORE_MATE_IN_MAX_PLY) null_score = beta;
                return null_score;
            }
        }

        // 4. ProbCut
        if (depth >= 5 && std::abs(beta) < SCORE_MATE_IN_MAX_PLY) {
            int pc_beta = beta + 200;
            int pc_depth = depth - 4;
            if (!(tt_hit && tt_depth >= pc_depth && (tt_bound & BOUND_LOWER) && tt_score < pc_beta)) {
                MoveList caps;
                movegen::generate_captures(pos, caps);
                int cap_scores[MAX_MOVES];
                score_moves(w, pos, caps, cap_scores, tt_move, ply, ss);

                for (int i = 0; i < caps.count; ++i) {
                    pick_next_move(caps, cap_scores, i);
                    Move m = caps.moves[i];
                    if (!pos.is_legal(m)) continue;
                    if (!pos.see_ge(m, pc_beta - static_eval)) continue;

                    Piece moved = pos.piece_on(move_from(m));
                    ss->current_move = m;
                    ss->moved_piece = (moved != NO_PIECE) ? piece_index(moved) : -1;
                    ss->moved_to = move_to(m);
                    (ss + 1)->double_extensions = ss->double_extensions;

                    if (w.active_nnue) {
                        w.nnue_stack->push_delta(ply + 1, nnue::make_delta(pos, m));
                    }
                    pos.make_move(m);
                    tt_.prefetch(pos.hash());
                    int pc_score = -qsearch(w, pos, -pc_beta, -pc_beta + 1, ply + 1, ss + 1);
                    if (!stop_flag_.load(std::memory_order_relaxed) && pc_score >= pc_beta) {
                        pc_score = -negamax(w, pos, pc_depth, -pc_beta, -pc_beta + 1, ply + 1, false, ss + 1, !cut_node);
                    }
                    pos.unmake_move();

                    if (stop_flag_.load(std::memory_order_relaxed)) return 0;

                    if (pc_score >= pc_beta) {
                        tt_.store(pos.hash(), m, pc_score, raw_eval, pc_depth + 1, BOUND_LOWER, ply);
                        return pc_score;
                    }
                }
            }
        }
    }

    // Generate & score moves
    MoveList list;
    movegen::generate_all(pos, list);
    int scores[MAX_MOVES];
    score_moves(w, pos, list, scores, tt_move, ply, ss);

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

    Move killer0 = w.killers[ply][0];
    Move killer1 = w.killers[ply][1];
    Move counter = ((ss - 1)->moved_piece >= 0 && (ss - 1)->moved_to != SQ_NONE)
        ? w.countermoves[(ss - 1)->moved_piece][(ss - 1)->moved_to]
        : MOVE_NONE;

    for (int i = 0; i < list.count; ++i) {
        pick_next_move(list, scores, i);
        Move m = list.moves[i];

        if (m == excluded) continue;
        if (!pos.is_legal(m)) continue;
        ++legal_moves;

        bool tactical = is_tactical(m);
        bool quiet = !tactical;
        bool gives_chk = pos.gives_check(m);
        bool is_killer_or_counter = (m == killer0 || m == killer1 || m == counter);

        Piece moved = pos.piece_on(move_from(m));
        int moved_idx = (moved != NO_PIECE) ? piece_index(moved) : -1;
        int quiet_hist = 0;
        if (quiet) {
            Square from = move_from(m);
            Square to = move_to(m);
            quiet_hist = static_cast<int>(w.history[pos.side_to_move()][from][to]);
            if (moved_idx >= 0) {
                quiet_hist += static_cast<int>(w.cont_value((ss - 1)->moved_piece, (ss - 1)->moved_to, moved_idx, to));
                quiet_hist += static_cast<int>(w.cont_value((ss - 2)->moved_piece, (ss - 2)->moved_to, moved_idx, to));
            }
        }

        // Move-loop pruning (non-root, have at least one non-mated move)
        if (!root_node && best_score > SCORE_MATED_IN_MAX_PLY) {
            int lmr_r = (depth < 64 && moves_searched < 64) ? LMR_TABLE[depth][moves_searched] : 0;
            int lmr_depth = std::max(0, depth - lmr_r);

            if (quiet && !in_check && !gives_chk) {
                // Late Move Pruning (LMP)
                if (depth <= 6) {
                    int lmp_limit = (3 + depth * depth) / (improving ? 1 : 2);
                    if (moves_searched >= lmp_limit) continue;
                }
                // Futility Pruning (tighter when not improving)
                if (lmr_depth <= 6 && static_eval + 110 + (improving ? 95 : 75) * lmr_depth <= alpha) {
                    continue;
                }
                // History Pruning at shallow depth
                if (depth <= 3 && !is_killer_or_counter && quiet_hist < -3500 * depth) {
                    continue;
                }
            }

            // SEE Pruning in main search
            if (!in_check && depth <= 7 && moves_searched > 0) {
                int see_thresh = quiet ? (-20 * depth * depth) : (-90 * depth);
                if (!pos.see_ge(m, see_thresh)) {
                    continue;
                }
            }
        }

        // Singular Extensions (with Multi-Cut and bounded Double Extensions)
        int extension = 0;
        if (!root_node &&
            depth >= 7 &&
            m == tt_move &&
            excluded == MOVE_NONE &&
            tt_hit &&
            tt_depth >= depth - 3 &&
            (tt_bound & BOUND_LOWER) &&
            std::abs(tt_score) < SCORE_MATE_IN_MAX_PLY) {
            int s_beta = std::max(-SCORE_MATE + 1, tt_score - 2 * depth);
            int s_depth = (depth - 1) / 2;

            ss->excluded = m;
            int s_score = negamax(w, pos, s_depth, s_beta - 1, s_beta, ply, false, ss, cut_node);
            ss->excluded = MOVE_NONE;

            if (stop_flag_.load(std::memory_order_relaxed)) return 0;

            if (s_score < s_beta) {
                extension = 1;
                constexpr int double_margin = 20;
                if (!pv_node &&
                    s_score < s_beta - double_margin &&
                    ss->double_extensions < 6 &&
                    ply < MAX_PLY - 4) {
                    extension = 2;
                }
            } else if (s_beta >= beta) {
                return s_beta; // Multi-Cut pruning
            } else if (tt_score >= beta) {
                extension = -1; // Negative extension
            } else if (cut_node) {
                extension = -2;
            }
        }

        ss->current_move = m;
        ss->moved_piece = moved_idx;
        ss->moved_to = move_to(m);
        (ss + 1)->double_extensions = ss->double_extensions + (extension >= 2 ? 1 : 0);

        int new_depth = depth - 1 + extension;

        if (w.active_nnue) {
            w.nnue_stack->push_delta(ply + 1, nnue::make_delta(pos, m));
        }
        pos.make_move(m);
        tt_.prefetch(pos.hash());

        int score = 0;
        if (moves_searched == 0) {
            score = -negamax(w, pos, new_depth, -beta, -alpha, ply + 1, pv_node, ss + 1, false);
        } else {
            // History-adjusted Late Move Reductions (LMR)
            int r = 0;
            bool good_cap = tactical && scores[i] >= 4000000;
            if (depth >= 3 && moves_searched >= (pv_node ? 3 : 2) && (quiet || !good_cap)) {
                int d_idx = std::min(depth, 63);
                int m_idx = std::min(moves_searched, 63);
                r = LMR_TABLE[d_idx][m_idx];

                if (pv_node) --r;
                if (!improving) ++r;
                if (is_killer_or_counter) --r;
                if (gives_chk) --r;
                if (cut_node) ++r;
                if (quiet) {
                    int hist_adj = std::clamp(quiet_hist / 6144, -2, 2);
                    r -= hist_adj;
                }
                r = std::clamp(r, 0, std::max(0, new_depth - 1));
            }

            // Reduced zero-window search
            score = -negamax(w, pos, new_depth - r, -alpha - 1, -alpha, ply + 1, false, ss + 1, true);

            // Re-search at full depth zero-window if reduced search beat alpha
            if (score > alpha && r > 0 && !stop_flag_.load(std::memory_order_relaxed)) {
                score = -negamax(w, pos, new_depth, -alpha - 1, -alpha, ply + 1, false, ss + 1, !cut_node);
            }

            // Re-search with full window on PV node
            if (score > alpha && score < beta && pv_node && !stop_flag_.load(std::memory_order_relaxed)) {
                score = -negamax(w, pos, new_depth, -beta, -alpha, ply + 1, true, ss + 1, false);
            }
        }

        pos.unmake_move();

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
                    if (quiet) {
                        // Update killers, countermove, butterfly + 1-ply/2-ply continuation history
                        int bonus = std::min(depth * depth * 16, 2000);
                        Color stm = pos.side_to_move();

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
                            int delta = (qm == m) ? bonus : -bonus;
                            Square qf = move_from(qm);
                            Square qt = move_to(qm);

                            update_history_entry(w.history[stm][qf][qt], delta);
                            if (qp >= 0) {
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
                            }
                        }
                    } else {
                        update_capture_histories(w, pos, m, caps_tried, cap_cnt, depth);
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
        tt_.store(pos.hash(), best_move, best_score, raw_eval, depth, bound, ply);

        if (!in_check &&
            (best_move == MOVE_NONE || !is_tactical(best_move)) &&
            std::abs(best_score) < SCORE_MATE_IN_MAX_PLY &&
            std::abs(static_eval) < SCORE_MATE_IN_MAX_PLY &&
            !(bound == BOUND_LOWER && best_score <= static_eval) &&
            !(bound == BOUND_UPPER && best_score >= static_eval)) {
            update_corr_hist(w, pos, depth, static_eval, best_score);
        }
    }

    return best_score;
}

SearchResult Searcher::go(Position pos, const SearchLimits& limits, bool silent) {
    start_time_ = std::chrono::steady_clock::now();
    stop_flag_.store(false, std::memory_order_relaxed);
    tt_.new_search();
    total_helper_nodes_.store(0, std::memory_order_relaxed);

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

    // Configure time limits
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

    if (fixed_time) {
        use_time_limit_ = true;
        hard_limit_ms_ = std::max(1, limits.movetime - overhead);
        soft_limit_ms_ = hard_limit_ms_;
    } else if (is_clock_game) {
        int my_time = (pos.side_to_move() == WHITE) ? limits.wtime : limits.btime;
        int my_inc = (pos.side_to_move() == WHITE) ? limits.winc : limits.binc;
        int time_left = std::max(1, my_time - overhead);
        int mtg = (limits.movestogo > 0) ? std::min(limits.movestogo, 50) : 28;
        int64_t base = static_cast<int64_t>(time_left) / mtg + (static_cast<int64_t>(my_inc) * 3) / 4;
        hard_limit_ms_ = std::min<int64_t>(
            (static_cast<int64_t>(time_left) * 4) / 5,
            std::max<int64_t>(base * 3, static_cast<int64_t>(time_left) / 5));
        hard_limit_ms_ = std::clamp<int64_t>(hard_limit_ms_, 1, time_left);
        soft_limit_ms_ = std::clamp<int64_t>((base * 7) / 10, 1, hard_limit_ms_);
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
    main_worker_.seldepth = 0;
    main_worker_.completed_depth = 0;
    main_worker_.is_main = true;
    main_worker_.active_nnue = search_nnue;
    if (search_nnue) {
        main_worker_.nnue_stack->reset(*search_nnue, pos);
    }
    for (auto& s : main_worker_.stack_buf) {
        s.static_eval = SCORE_NONE;
        s.excluded = MOVE_NONE;
        s.current_move = MOVE_NONE;
        s.moved_piece = -1;
        s.moved_to = SQ_NONE;
        s.double_extensions = 0;
    }
    StackEntry* root_ss = &main_worker_.stack_buf[4];

    // Optional Lazy SMP helpers when Threads > 1
    std::vector<std::thread> helpers;
    std::atomic<bool> helper_stop{false};
    if (threads_ > 1 && !single_legal_fast) {
        helpers.reserve(static_cast<size_t>(threads_ - 1));
        for (int t = 1; t < threads_; ++t) {
            helpers.emplace_back([&, t]() {
                WorkerState hw;
                hw.is_main = false;
                hw.active_nnue = search_nnue;
                if (!eval_file_.empty()) hw.eval.set_eval_file(eval_file_);
                Position hpos = pos;
                if (search_nnue) {
                    hw.nnue_stack->reset(*search_nnue, hpos);
                }
                for (auto& s : hw.stack_buf) {
                    s.static_eval = SCORE_NONE;
                    s.excluded = MOVE_NONE;
                    s.current_move = MOVE_NONE;
                    s.moved_piece = -1;
                    s.moved_to = SQ_NONE;
                    s.double_extensions = 0;
                }
                StackEntry* hss = &hw.stack_buf[4];
                for (int d = 1 + (t & 1); d <= max_depth; ++d) {
                    if (stop_flag_.load(std::memory_order_relaxed) ||
                        helper_stop.load(std::memory_order_relaxed)) {
                        break;
                    }
                    negamax(hw, hpos, d, -SCORE_INF, SCORE_INF, 0, true, hss, false);
                    hw.completed_depth = d;
                }
                total_helper_nodes_.fetch_add(hw.nodes, std::memory_order_relaxed);
            });
        }
    }

    Move best_move = root_moves.moves[0];
    int best_score = 0;
    int prev_score = 0;
    int best_move_stability = 0;

    // Iterative Deepening with Aspiration Windows
    for (int depth = 1; depth <= max_depth; ++depth) {
        main_worker_.seldepth = 0;

        int alpha = -SCORE_INF;
        int beta = SCORE_INF;
        int delta = 18;

        if (depth >= 4 && std::abs(prev_score) < SCORE_MATE_IN_MAX_PLY) {
            alpha = std::max(-SCORE_INF, prev_score - delta);
            beta = std::min(SCORE_INF, prev_score + delta);
        }

        int score = 0;
        while (true) {
            score = negamax(main_worker_, pos, depth, alpha, beta, 0, true, root_ss, false);
            if (stop_flag_.load(std::memory_order_relaxed) && main_worker_.completed_depth >= 1) {
                break;
            }

            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-SCORE_INF, alpha - delta);
                delta += delta / 2 + 5;
            } else if (score >= beta) {
                beta = std::min(SCORE_INF, beta + delta);
                delta += delta / 2 + 5;
            } else {
                break;
            }

            if (delta > 500) {
                alpha = -SCORE_INF;
                beta = SCORE_INF;
            }
        }

        if (stop_flag_.load(std::memory_order_relaxed) && main_worker_.completed_depth >= 1) {
            break;
        }

        main_worker_.completed_depth = depth;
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

        int ms = elapsed_ms();
        uint64_t total_nodes = main_worker_.nodes + total_helper_nodes_.load(std::memory_order_relaxed);
        uint64_t nps = (ms > 0) ? (total_nodes * 1000ULL) / static_cast<uint64_t>(ms) : total_nodes * 1000ULL;

        if (!silent) {
            std::cout << "info depth " << depth
                      << " seldepth " << main_worker_.seldepth
                      << " score " << format_score(best_score)
                      << " nodes " << total_nodes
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

        // Adaptive soft time cap with stability and score-drop scaling
        if (use_soft_limit_ && depth >= 5) {
            double scale = 1.0;
            if (best_move_stability == 0) scale *= 1.35;
            else if (best_move_stability >= 4) scale *= 0.80;

            int drop = prev_score - best_score;
            if (drop >= 80) scale *= 1.50;
            else if (drop >= 30) scale *= 1.25;

            int64_t effective_soft = std::min<int64_t>(
                hard_limit_ms_,
                static_cast<int64_t>(static_cast<double>(soft_limit_ms_) * scale));
            if (ms >= effective_soft) {
                break;
            }
        }

        prev_score = best_score;
    }

    helper_stop.store(true, std::memory_order_relaxed);
    stop_flag_.store(true, std::memory_order_relaxed);
    for (auto& th : helpers) {
        if (th.joinable()) th.join();
    }

    int final_ms = elapsed_ms();
    uint64_t final_nodes = main_worker_.nodes + total_helper_nodes_.load(std::memory_order_relaxed);
    uint64_t final_nps = (final_ms > 0) ? (final_nodes * 1000ULL) / static_cast<uint64_t>(final_ms) : final_nodes * 1000ULL;

    if (!silent) {
        std::cout << "info string vijo_neo version=" << ENGINE_VERSION
                  << " nnue=" << nnue_state
                  << " rss_mb=" << std::fixed << std::setprecision(1) << get_rss_mb()
                  << " hash_mb=" << tt_.size_mb()
                  << " threads=" << threads_
                  << " depth=" << main_worker_.completed_depth
                  << " nodes=" << final_nodes
                  << " nps=" << final_nps
                  << " score_cp=" << score_to_telemetry_cp(best_score)
                  << "\n";
        std::cout << "bestmove " << move_to_uci(best_move) << std::endl;
    }

    SearchResult res;
    res.best_move = best_move;
    res.score = best_score;
    res.depth = main_worker_.completed_depth;
    res.seldepth = main_worker_.seldepth;
    res.nodes = final_nodes;
    res.time_ms = static_cast<uint64_t>(final_ms);
    return res;
}

} // namespace vijo
