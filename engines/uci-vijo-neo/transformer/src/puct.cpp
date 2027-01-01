#include "puct.hpp"
#include "explain_facts.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace vijo::tf {

namespace {

constexpr int PIECE_CP[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 950, 10000};

std::array<int, 3> wdl_probs_to_uci_permille(const std::array<float, 3>& ldw) {
    // Internal order is [Loss, Draw, Win]; UCI WDL order is [Win, Draw, Loss] summing to 1000.
    int w = std::clamp(static_cast<int>(std::lround(ldw[2] * 1000.0f)), 0, 1000);
    int l = std::clamp(static_cast<int>(std::lround(ldw[0] * 1000.0f)), 0, 1000 - w);
    int d = std::max(0, 1000 - w - l);
    return {w, d, l};
}

std::array<float, 3> cp_to_ldw_probs(int cp) {
    float win_p = 1.0f / (1.0f + std::exp(-(static_cast<float>(cp) - 100.0f) / 140.0f));
    float loss_p = 1.0f / (1.0f + std::exp(-(-static_cast<float>(cp) - 100.0f) / 140.0f));
    float draw_p = std::max(0.02f, 1.0f - win_p - loss_p);
    float sum = loss_p + draw_p + win_p;
    return {loss_p / sum, draw_p / sum, win_p / sum};
}

std::string format_top_policy(const std::vector<PolicyEntry>& top) {
    if (top.empty()) return "none";
    std::ostringstream oss;
    const size_t lim = std::min<size_t>(top.size(), 3);
    for (size_t i = 0; i < lim; ++i) {
        if (i > 0) oss << ",";
        oss << move_to_uci(top[i].move) << ":" << std::fixed << std::setprecision(2) << top[i].prior;
    }
    return oss.str();
}

int64_t compute_time_budget_ms(const Position& pos, const SearchLimits& limits) {
    if (limits.movetime > 0) {
        return std::max<int64_t>(5, limits.movetime - limits.move_overhead);
    }
    const int rem = (pos.side_to_move() == WHITE) ? limits.wtime : limits.btime;
    const int inc = (pos.side_to_move() == WHITE) ? limits.winc : limits.binc;
    if (rem <= 0) return -1;
    int mtg = limits.movestogo > 0 ? std::clamp(limits.movestogo, 1, 60) : 28;
    int64_t budget = static_cast<int64_t>(rem) / mtg + (static_cast<int64_t>(inc) * 7) / 10;
    budget = std::min<int64_t>(budget, std::max<int64_t>(10, rem / 4));
    budget = std::max<int64_t>(10, budget - limits.move_overhead);
    return budget;
}

} // namespace

PuctSearcher::PuctSearcher(std::atomic<bool>& stop_flag)
    : stop_flag_(stop_flag),
      guard_searcher_(guard_tt_, guard_stop_) {
    guard_tt_.resize(4);
    guard_searcher_.set_threads(1);
    guard_searcher_.set_use_nnue(false);
    nodes_.reserve(4096);
    edges_.reserve(16384);
}

void PuctSearcher::clear() {
    guard_tt_.clear();
    guard_searcher_.clear();
    fallback_eval_.clear_pawn_hash();
    nodes_.clear();
    edges_.clear();
}

void PuctSearcher::set_hash_mb(int mb) {
    guard_tt_.resize(static_cast<size_t>(std::clamp(mb, 1, 64)));
}

bool PuctSearcher::load_model(const std::string& path, std::string* error_out) {
    if (path.empty()) {
        weights_.reset();
        model_path_.clear();
        return true;
    }
    auto loaded = load_vtf(path, error_out);
    if (!loaded) return false;
    weights_ = std::move(loaded);
    model_path_ = path;
    scratch_.ensure(weights_->cfg);
    return true;
}

bool PuctSearcher::auto_load_model(const std::string& argv0) {
    std::vector<std::filesystem::path> candidates;
    if (!argv0.empty()) {
        std::error_code ec;
        auto exe_dir = std::filesystem::weakly_canonical(argv0, ec).parent_path();
        if (!exe_dir.empty()) {
            candidates.push_back(exe_dir / "vijo-neo-tf.vtf");
            candidates.push_back(exe_dir / ".." / "vijo-neo-tf.vtf");
            candidates.push_back(exe_dir / ".." / ".." / "nets" / "vijo-neo-tf.vtf");
        }
    }
    candidates.push_back("vijo-neo-tf.vtf");
    candidates.push_back("nets/vijo-neo-tf.vtf");
    for (const auto& cand : candidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(cand, ec)) {
            if (load_model(cand.string(), nullptr)) return true;
        }
    }
    return false;
}

bool PuctSearcher::load_explainer_model(const std::string& path, std::string* error_out) {
    if (path.empty()) {
        slm_runtime_.reset();
        explainer_model_path_.clear();
        return true;
    }
    try {
        auto rt = std::make_unique<vijo_slm::SlmRuntime>();
        if (!rt->load(path, "", error_out)) {
            return false;
        }
        slm_runtime_ = std::move(rt);
        explainer_model_path_ = path;
        return true;
    } catch (const std::exception& ex) {
        if (error_out) *error_out = ex.what();
        return false;
    } catch (...) {
        if (error_out) *error_out = "unknown error loading vslm";
        return false;
    }
}

bool PuctSearcher::auto_load_explainer_model(const std::string& argv0) {
    std::vector<std::filesystem::path> candidates;
    if (!argv0.empty()) {
        std::error_code ec;
        auto exe_dir = std::filesystem::weakly_canonical(argv0, ec).parent_path();
        if (!exe_dir.empty()) {
            candidates.push_back(exe_dir / "vijo-neo-explainer-v1.vslm");
            candidates.push_back(exe_dir / ".." / "vijo-neo-explainer-v1.vslm");
            candidates.push_back(exe_dir / ".." / ".." / "nets" / "vijo-neo-explainer-v1.vslm");
            candidates.push_back(exe_dir / ".." / ".." / "explainer" / "slm" / "vijo-neo-explainer-v1.vslm");
        }
    }
    candidates.push_back("vijo-neo-explainer-v1.vslm");
    candidates.push_back("nets/vijo-neo-explainer-v1.vslm");
    candidates.push_back("../../nets/vijo-neo-explainer-v1.vslm");
    for (const auto& cand : candidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(cand, ec)) {
            if (load_explainer_model(cand.string(), nullptr)) return true;
        }
    }
    return false;
}

void PuctSearcher::emit_move_explanation(const Position& pos, const PuctResult& res) {
    if (res.best_move == MOVE_NONE) return;
    try {
        vijo::ExplainContext ctx;
        ctx.best_move = res.best_move;
        ctx.score = res.score_cp;
        ctx.pv = res.pv;
        ctx.runner_up_move = res.runner_up_move;
        ctx.runner_up_score = res.runner_up_score;
        ctx.wdl = res.wdl_permille;
        if (res.chosen_policy_prob >= 0.0f) {
            ctx.policy_prob = static_cast<double>(res.chosen_policy_prob);
        }

        vijo::ExplainFacts facts = vijo::extract_explain_facts(pos, ctx);
        std::string facts_json = vijo::format_explain_facts_json(facts);
        std::cout << "info string EXPLAIN_FACTS " << facts_json << "\n";

        std::string comment;
        std::string thinking;
        if (slm_runtime_) {
            vijo_slm::ExplainOutput out = slm_runtime_->explain_facts_json(facts_json, 45, 0.0f, 42);
            comment = vijo_slm::sanitize_ascii_comment(out.comment);
            thinking = out.thinking;
        } else {
            const std::string fallback = facts.plain_template.empty()
                                             ? (facts.move_san + " is the selected move.")
                                             : facts.plain_template;
            comment = vijo_slm::sanitize_ascii_comment(fallback);
            std::ostringstream think;
            think << "MOVE: " << facts.move_san << " (" << facts.move_uci << ")\n";
            think << "EXPLANATION: " << comment << "\n";
            think << "WDL: " << res.wdl_permille[0] << "/" << res.wdl_permille[1] << "/" << res.wdl_permille[2] << "\n";
            think << "TOP_POLICY: " << format_top_policy(res.top_policy) << "\n";
            if (!facts.pv_san.empty()) {
                think << "PV:";
                for (const auto& pm : facts.pv_san) think << " " << pm;
                think << "\n";
            }
            think << "SOURCE: plain_template_v1\n";
            thinking = think.str();
        }

        if (comment.empty()) {
            comment = facts.move_san + " is the selected move.";
        }
        std::cout << "info string COMMENT " << comment << "\n";
        std::cout << "info string THINKING_B64 " << vijo_slm::base64_encode(thinking) << "\n";
    } catch (...) {
        // Post-search explanation must never block or crash UCI output.
    }
}

Move PuctSearcher::find_mate_in_1(Position& pos) const {
    MoveList legal;
    movegen::generate_legal(pos, legal);
    MoveList replies;
    for (int i = 0; i < legal.count; ++i) {
        Move m = legal.moves[i];
        if (!pos.gives_check(m)) continue;
        pos.make_move(m);
        replies.clear();
        movegen::generate_legal(pos, replies);
        bool mated = (replies.count == 0 && pos.in_check());
        pos.unmake_move();
        if (mated) return m;
    }
    return MOVE_NONE;
}

bool PuctSearcher::opponent_has_mate_in_1(Position& pos) const {
    return find_mate_in_1(pos) != MOVE_NONE;
}

int PuctSearcher::quick_tactical_eval_cp(Position& pos, int depth, uint64_t nodes) {
    guard_stop_.store(false, std::memory_order_relaxed);
    SearchLimits lim;
    lim.depth = std::clamp(depth, 1, 6);
    lim.nodes = std::max<uint64_t>(64, nodes);
    SearchResult res = guard_searcher_.go(pos, lim, true);
    return res.score;
}

void PuctSearcher::evaluate_and_expand(int32_t node_idx, Position& pos, bool is_root, int tactical_guard_depth) {
    MoveList legal;
    movegen::generate_legal(pos, legal);

    Node& node = nodes_[node_idx];
    node.expanded = true;

    if (legal.count == 0) {
        node.terminal = true;
        node.terminal_value = pos.in_check() ? -1.0f : 0.0f;
        node.nn_value = node.terminal_value;
        node.nn_wdl = pos.in_check() ? std::array<float, 3>{1.0f, 0.0f, 0.0f}
                                     : std::array<float, 3>{0.0f, 1.0f, 0.0f};
        node.nn_mlh = 0.0f;
        return;
    }

    if (!is_root && (pos.is_fifty_move_draw() || pos.is_insufficient_material() || pos.is_repetition(0))) {
        node.terminal = true;
        node.terminal_value = 0.0f;
        node.nn_value = 0.0f;
        node.nn_wdl = {0.0f, 1.0f, 0.0f};
        node.nn_mlh = 0.0f;
        return;
    }

    const uint32_t first_e = static_cast<uint32_t>(edges_.size());
    node.first_edge = first_e;
    node.num_edges = static_cast<uint16_t>(legal.count);
    edges_.resize(first_e + static_cast<size_t>(legal.count));

    std::vector<float> logits(static_cast<size_t>(legal.count), 0.0f);

    if (weights_) {
        EvalOutput eo;
        forward(*weights_, pos, scratch_, eo);
        node.nn_value = eo.value;
        node.nn_wdl = eo.wdl_probs;
        node.nn_mlh = eo.mlh;
        const Color stm = pos.side_to_move();
        for (int i = 0; i < legal.count; ++i) {
            logits[i] = move_logit(eo, legal.moves[i], stm);
        }
    } else {
        // Fallback when no .vtf model is loaded: HCE value + MVV/SEE heuristic priors
        int hce_cp = fallback_eval_.evaluate(pos);
        node.nn_wdl = cp_to_ldw_probs(hce_cp);
        node.nn_value = node.nn_wdl[2] - node.nn_wdl[0];
        node.nn_mlh = 40.0f;
        for (int i = 0; i < legal.count; ++i) {
            Move m = legal.moves[i];
            float sc = 0.0f;
            if (is_capture(m)) {
                Piece cap = pos.piece_on(move_to(m));
                int gain = cap != NO_PIECE ? PIECE_CP[piece_type(cap)] : 100;
                sc += pos.see_ge(m, 0) ? (1.2f + gain / 400.0f) : -0.8f;
            }
            if (is_promotion(m)) sc += (promo_piece_type(m) == QUEEN ? 2.5f : 0.4f);
            if (pos.gives_check(m)) sc += 0.6f;
            if (is_castle(m)) sc += 0.5f;
            logits[i] = sc;
        }
    }

    // Softmax over legal move logits
    float max_l = logits[0];
    for (int i = 1; i < legal.count; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    float sum_e = 0.0f;
    for (int i = 0; i < legal.count; ++i) {
        logits[i] = std::exp(std::clamp(logits[i] - max_l, -30.0f, 0.0f));
        sum_e += logits[i];
    }
    const float inv_sum = 1.0f / std::max(sum_e, 1e-12f);
    for (int i = 0; i < legal.count; ++i) {
        Edge& e = edges_[first_e + static_cast<size_t>(i)];
        e.move = legal.moves[i];
        e.prior = logits[i] * inv_sum;
        e.child = -1;
        e.allows_mate1 = false;
        e.tactical_delta_cp = 0;
    }

    if (is_root && tactical_guard_depth > 0) {
        annotate_root_tactics(node_idx, pos, tactical_guard_depth);
    }
}

void PuctSearcher::annotate_root_tactics(int32_t root_idx, Position& pos, int tactical_guard_depth) {
    const Node& root = nodes_[root_idx];
    MoveList caps;

    for (uint16_t i = 0; i < root.num_edges; ++i) {
        Edge& e = edges_[root.first_edge + i];
        Move m = e.move;

        int captured_val = 0;
        if (is_capture(m)) {
            Piece cap = pos.piece_on(move_to(m));
            captured_val = (cap != NO_PIECE) ? PIECE_CP[piece_type(cap)] : 100;
            if (!pos.see_ge(m, -160)) {
                e.tactical_delta_cp = static_cast<int16_t>(e.tactical_delta_cp - 260);
            }
        }

        pos.make_move(m);

        // 1. Check if this move allows an immediate mate-in-1
        if (opponent_has_mate_in_1(pos)) {
            e.allows_mate1 = true;
            e.tactical_delta_cp = -10000;
            pos.unmake_move();
            continue;
        }

        // 2. Check if we left a valuable piece hanging to a winning opponent capture
        if (tactical_guard_depth >= 1) {
            caps.clear();
            movegen::generate_captures(pos, caps);
            int worst_hang = 0;
            for (int c = 0; c < caps.count; ++c) {
                Move om = caps.moves[c];
                if (!pos.is_legal(om)) continue;
                Piece victim = pos.piece_on(move_to(om));
                int v_val = (victim != NO_PIECE) ? PIECE_CP[piece_type(victim)] : 100;
                if (v_val < 280) continue;
                if (pos.see_ge(om, 200)) {
                    int net_loss = v_val - captured_val;
                    if (net_loss > worst_hang) worst_hang = net_loss;
                }
            }
            if (worst_hang >= 240) {
                e.tactical_delta_cp = static_cast<int16_t>(std::max(-3000, static_cast<int>(e.tactical_delta_cp) - worst_hang));
            }
        }

        pos.unmake_move();
    }
}

std::vector<Move> PuctSearcher::extract_pv(int32_t root_idx, int max_len) const {
    std::vector<Move> pv;
    int32_t cur = root_idx;
    for (int step = 0; step < max_len; ++step) {
        if (cur < 0 || static_cast<size_t>(cur) >= nodes_.size()) break;
        const Node& n = nodes_[cur];
        if (!n.expanded || n.num_edges == 0) break;

        int best_e = -1;
        uint32_t best_v = 0;
        float best_p = -1.0f;
        for (uint16_t i = 0; i < n.num_edges; ++i) {
            const Edge& e = edges_[n.first_edge + i];
            uint32_t v = (e.child >= 0) ? nodes_[e.child].visits : 0;
            if (v > best_v || (v == best_v && e.prior > best_p)) {
                best_v = v;
                best_p = e.prior;
                best_e = static_cast<int>(n.first_edge + i);
            }
        }
        if (best_e < 0) break;
        pv.push_back(edges_[best_e].move);
        if (edges_[best_e].child < 0) break;
        cur = edges_[best_e].child;
    }
    return pv;
}

PuctResult PuctSearcher::search(
    Position pos,
    const SearchLimits& limits,
    const PuctConfig& cfg,
    bool silent
) {
    auto t0 = std::chrono::steady_clock::now();
    stop_flag_.store(false, std::memory_order_relaxed);

    PuctResult res;
    res.model_label = weights_ ? weights_->cfg.preset_name() : "fallback_hce";

    MoveList legal;
    movegen::generate_legal(pos, legal);
    if (legal.count == 0) {
        if (!silent) std::cout << "bestmove 0000" << std::endl;
        return res;
    }

    // Immediate 1-legal-move fast exit (still run 1 root eval for rich telemetry)
    const bool zero_mode = cfg.zero_search || (limits.nodes == 1);
    uint64_t node_budget = 1;
    if (!zero_mode) {
        if (limits.nodes > 0) {
            node_budget = limits.nodes;
        } else {
            node_budget = std::max<uint64_t>(1, cfg.max_nodes);
        }
    }
    const int64_t time_budget_ms = compute_time_budget_ms(pos, limits);

    // Tactical Safety Net Stage 1: instant mate-in-1 check
    if (cfg.tactical_guard_depth >= 1) {
        Move m1 = find_mate_in_1(pos);
        if (m1 != MOVE_NONE) {
            res.best_move = m1;
            res.mate_in = 1;
            res.score_cp = SCORE_MATE - 1;
            res.wdl_permille = {1000, 0, 0};
            res.mlh = 1.0f;
            res.depth = 1;
            res.seldepth = 1;
            res.nodes = 1;
            res.pv = {m1};
            res.top_policy = {{m1, 1.0f, 1, 1.0f}};
            res.chosen_policy_prob = 1.0f;
            res.tactical_override = true;
            auto t1 = std::chrono::steady_clock::now();
            res.time_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
            if (!silent) {
                std::cout << "info depth 1 seldepth 1 score mate 1 wdl 1000 0 0 nodes 1 nps 1000 time "
                          << res.time_ms << " pv " << move_to_uci(m1) << "\n";
                std::cout << "info string vijo_neo version=0.3.0-tf mode=transformer_puct nodes=1 rss_mb="
                          << std::fixed << std::setprecision(1) << get_rss_mb()
                          << " top_policy=" << move_to_uci(m1) << ":1.00 wdl=1000/0/0 mlh=1.0"
                          << " model=" << res.model_label << " guard=mate1 simd=" << simd_backend_name() << "\n";
                if (cfg.explain_moves) {
                    emit_move_explanation(pos, res);
                }
                std::cout << "bestmove " << move_to_uci(m1) << std::endl;
            }
            return res;
        }
    }

    // Tactical Safety Net Stage 2: shallow forced mate detector (mate-in-2/3)
    if (cfg.tactical_guard_depth >= 2 && !zero_mode) {
        guard_stop_.store(false, std::memory_order_relaxed);
        SearchLimits glim;
        glim.depth = std::min(cfg.tactical_guard_depth, 4);
        glim.nodes = 1500;
        SearchResult gres = guard_searcher_.go(pos, glim, true);
        if (gres.score >= SCORE_MATE_IN_MAX_PLY && gres.best_move != MOVE_NONE && pos.is_legal(gres.best_move)) {
            int plies = SCORE_MATE - gres.score;
            int mate_moves = std::max(1, (plies + 1) / 2);
            res.best_move = gres.best_move;
            res.mate_in = mate_moves;
            res.score_cp = gres.score;
            res.wdl_permille = {1000, 0, 0};
            res.mlh = static_cast<float>(plies);
            res.depth = gres.depth;
            res.seldepth = gres.seldepth;
            res.nodes = 1;
            res.pv = {gres.best_move};
            res.top_policy = {{gres.best_move, 1.0f, 1, 1.0f}};
            res.chosen_policy_prob = 1.0f;
            res.tactical_override = true;
            auto t1 = std::chrono::steady_clock::now();
            res.time_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
            if (!silent) {
                std::cout << "info depth " << res.depth << " seldepth " << res.seldepth
                          << " score mate " << mate_moves << " wdl 1000 0 0 nodes 1 nps 1000 time "
                          << res.time_ms << " pv " << move_to_uci(res.best_move) << "\n";
                std::cout << "info string vijo_neo version=0.3.0-tf mode=transformer_puct nodes=1 rss_mb="
                          << std::fixed << std::setprecision(1) << get_rss_mb()
                          << " top_policy=" << move_to_uci(res.best_move) << ":1.00 wdl=1000/0/0 mlh="
                          << std::fixed << std::setprecision(1) << res.mlh
                          << " model=" << res.model_label << " guard=forced_mate simd=" << simd_backend_name() << "\n";
                if (cfg.explain_moves) {
                    emit_move_explanation(pos, res);
                }
                std::cout << "bestmove " << move_to_uci(res.best_move) << std::endl;
            }
            return res;
        }
    }

    // Build fresh PUCT tree rooted at current position
    nodes_.clear();
    edges_.clear();
    nodes_.emplace_back();
    evaluate_and_expand(0, pos, true, cfg.tactical_guard_depth);
    nodes_[0].visits = 1;
    nodes_[0].w_sum = nodes_[0].nn_value;
    nodes_[0].mlh_sum = nodes_[0].nn_mlh;

    uint64_t eval_nodes = 1;
    int max_seldepth = 1;

    // Low-Node Guided PUCT loop
    if (!zero_mode && legal.count > 1) {
        std::vector<int32_t> path_nodes;
        path_nodes.reserve(64);

        while (eval_nodes < node_budget && !stop_flag_.load(std::memory_order_relaxed)) {
            if (time_budget_ms > 0 && (eval_nodes & 7ULL) == 0) {
                auto now = std::chrono::steady_clock::now();
                int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count();
                if (elapsed >= time_budget_ms) break;
            }

            path_nodes.clear();
            int32_t cur = 0;
            path_nodes.push_back(cur);
            int ply = 0;

            // Selection
            while (nodes_[cur].expanded && !nodes_[cur].terminal && nodes_[cur].num_edges > 0) {
                const Node& parent = nodes_[cur];
                const float parent_q = parent.mean_q();
                const float parent_mlh = parent.mean_mlh();
                const float sqrt_n = std::sqrt(static_cast<float>(std::max<uint32_t>(1, parent.visits)));
                const float cpuct = cfg.cpuct + std::log((static_cast<float>(parent.visits) + 19652.0f + 1.0f) / 19652.0f);

                // First Play Urgency (FPU) reduction
                float visited_policy = 0.0f;
                for (uint16_t i = 0; i < parent.num_edges; ++i) {
                    const Edge& e = edges_[parent.first_edge + i];
                    if (e.child >= 0 && nodes_[e.child].visits > 0) visited_policy += e.prior;
                }
                const float fpu_q = parent_q - cfg.fpu_reduction * std::sqrt(std::max(0.0f, visited_policy));

                int best_edge_idx = -1;
                float best_score = -1e9f;

                for (uint16_t i = 0; i < parent.num_edges; ++i) {
                    const Edge& e = edges_[parent.first_edge + i];
                    uint32_t child_v = 0;
                    float q = fpu_q;
                    float mlh_bonus = 0.0f;
                    if (e.child >= 0 && nodes_[e.child].visits > 0) {
                        const Node& ch = nodes_[e.child];
                        child_v = ch.visits;
                        q = -ch.mean_q();
                        // MLH tie-breaking: prefer faster wins / slower losses
                        float d_mlh = (ch.mean_mlh() + 1.0f) - parent_mlh;
                        float urgency = std::clamp(parent_q * 0.002f, -0.002f, 0.002f);
                        mlh_bonus = std::clamp(-urgency * d_mlh, -0.04f, 0.04f);
                    }

                    float tactical_adj = 0.0f;
                    if (cur == 0) {
                        if (e.allows_mate1) tactical_adj = -2.0f;
                        else if (e.tactical_delta_cp < -200) tactical_adj = -0.35f;
                    }

                    float u = cpuct * e.prior * sqrt_n / (1.0f + static_cast<float>(child_v));
                    float score = q + mlh_bonus + tactical_adj + u;
                    if (score > best_score) {
                        best_score = score;
                        best_edge_idx = static_cast<int>(parent.first_edge + i);
                    }
                }

                if (best_edge_idx < 0) break;

                Move mv = edges_[best_edge_idx].move;
                pos.make_move(mv);
                ++ply;

                int32_t next_node = edges_[best_edge_idx].child;
                if (next_node < 0) {
                    next_node = static_cast<int32_t>(nodes_.size());
                    edges_[best_edge_idx].child = next_node;
                    nodes_.emplace_back();
                    evaluate_and_expand(next_node, pos, false, 0);
                    ++eval_nodes;
                    path_nodes.push_back(next_node);
                    cur = next_node;
                    break;
                }
                path_nodes.push_back(next_node);
                cur = next_node;
                if (ply >= MAX_PLY - 4) break;
            }

            if (ply + 1 > max_seldepth) max_seldepth = ply + 1;

            // Backpropagation
            float leaf_v = nodes_[cur].terminal ? nodes_[cur].terminal_value : nodes_[cur].nn_value;
            float leaf_mlh = nodes_[cur].terminal ? 0.0f : nodes_[cur].nn_mlh;

            for (int i = static_cast<int>(path_nodes.size()) - 1; i >= 0; --i) {
                Node& n = nodes_[path_nodes[i]];
                n.visits += 1;
                n.w_sum += static_cast<double>(leaf_v);
                n.mlh_sum += static_cast<double>(leaf_mlh);
                leaf_v = -leaf_v;
                leaf_mlh += 1.0f;
            }

            for (int p = 0; p < ply; ++p) pos.unmake_move();
        }
    }

    // Collect root candidates sorted by visits (or prior in zero-search mode)
    const Node& root = nodes_[0];
    std::vector<uint16_t> order(root.num_edges);
    for (uint16_t i = 0; i < root.num_edges; ++i) order[i] = i;

    auto edge_rank_key = [&](uint16_t idx) -> std::pair<float, float> {
        const Edge& e = edges_[root.first_edge + idx];
        if (zero_mode) {
            float pen = e.allows_mate1 ? -10.0f : (e.tactical_delta_cp < -200 ? -0.5f : 0.0f);
            return {e.prior + pen, e.prior};
        }
        uint32_t vis = (e.child >= 0) ? nodes_[e.child].visits : 0;
        float q = (e.child >= 0 && vis > 0) ? -nodes_[e.child].mean_q() : -1.0f;
        float adj = e.allows_mate1 ? -100000.0f : 0.0f;
        return {static_cast<float>(vis) + adj, q + 0.1f * e.prior};
    };

    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        return edge_rank_key(a) > edge_rank_key(b);
    });

    // Tactical Safety Net Stage 3: verify top candidates do not blunder into a forced tactical loss
    uint16_t chosen_rel = order[0];
    int top_tac_cp[4] = {0, 0, 0, 0};
    bool has_top_tac = false;
    if (cfg.tactical_guard_depth >= 2 && order.size() > 1 && !stop_flag_.load(std::memory_order_relaxed)) {
        const size_t check_k = std::min<size_t>(order.size(), zero_mode ? 3 : 4);
        has_top_tac = true;
        for (size_t k = 0; k < check_k; ++k) {
            const Edge& e = edges_[root.first_edge + order[k]];
            pos.make_move(e.move);
            // Opponent's shallow tactical score -> negate for our POV
            int opp_cp = quick_tactical_eval_cp(pos, std::min(cfg.tactical_guard_depth, 3), 350);
            pos.unmake_move();
            top_tac_cp[k] = -opp_cp;
        }
        int primary_cp = top_tac_cp[0];
        if (primary_cp <= SCORE_MATED_IN_MAX_PLY || primary_cp < -250) {
            size_t best_k = 0;
            for (size_t k = 1; k < check_k; ++k) {
                if (top_tac_cp[k] > top_tac_cp[best_k] + 220) {
                    best_k = k;
                }
            }
            if (best_k != 0) {
                chosen_rel = order[best_k];
                res.tactical_override = true;
            }
        }
    }

    const Edge& chosen_edge = edges_[root.first_edge + chosen_rel];
    res.best_move = chosen_edge.move;
    res.chosen_policy_prob = chosen_edge.prior;

    // Identify runner-up root move and score from second-ranked root edge
    for (uint16_t rel : order) {
        if (rel == chosen_rel) continue;
        const Edge& ru_edge = edges_[root.first_edge + rel];
        res.runner_up_move = ru_edge.move;
        if (ru_edge.child >= 0 && nodes_[ru_edge.child].visits > 0) {
            res.runner_up_score = value_to_cp(-nodes_[ru_edge.child].mean_q());
        } else if (ru_edge.allows_mate1) {
            res.runner_up_score = -(SCORE_MATE - 2);
        }
        if (res.tactical_override && has_top_tac && rel == order[0]) {
            if (res.runner_up_score == SCORE_NONE || top_tac_cp[0] < res.runner_up_score) {
                res.runner_up_score = top_tac_cp[0];
            }
        }
        break;
    }

    float final_val = root.mean_q();
    float final_mlh = root.mean_mlh();
    if (chosen_edge.child >= 0 && nodes_[chosen_edge.child].visits > 0) {
        final_val = -nodes_[chosen_edge.child].mean_q();
        final_mlh = nodes_[chosen_edge.child].mean_mlh() + 1.0f;
    }

    res.score_cp = value_to_cp(final_val);
    res.wdl_permille = wdl_probs_to_uci_permille(root.nn_wdl);
    res.mlh = final_mlh;
    res.nodes = eval_nodes;
    res.seldepth = max_seldepth;
    res.depth = std::max(1, static_cast<int>(std::lround(std::log2(static_cast<double>(eval_nodes) + 1.0))));

    // Build top_policy sorted by pure Transformer prior for telemetry
    std::vector<uint16_t> prior_ord(root.num_edges);
    for (uint16_t i = 0; i < root.num_edges; ++i) prior_ord[i] = i;
    std::sort(prior_ord.begin(), prior_ord.end(), [&](uint16_t a, uint16_t b) {
        return edges_[root.first_edge + a].prior > edges_[root.first_edge + b].prior;
    });
    const size_t top_n = std::min<size_t>(prior_ord.size(), 5);
    res.top_policy.reserve(top_n);
    for (size_t i = 0; i < top_n; ++i) {
        const Edge& e = edges_[root.first_edge + prior_ord[i]];
        uint32_t vis = (e.child >= 0) ? nodes_[e.child].visits : 0;
        float q = (e.child >= 0 && vis > 0) ? -nodes_[e.child].mean_q() : root.nn_value;
        res.top_policy.push_back({e.move, e.prior, vis, q});
    }

    if (res.tactical_override) {
        res.pv = {res.best_move};
    } else {
        res.pv = extract_pv(0, 8);
        if (res.pv.empty() || res.pv[0] != res.best_move) {
            res.pv.clear();
            res.pv.push_back(res.best_move);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    res.time_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    const uint64_t nps = (res.time_ms > 0) ? (res.nodes * 1000ULL) / res.time_ms : res.nodes * 1000ULL;

    if (!silent) {
        std::cout << "info depth " << res.depth
                  << " seldepth " << res.seldepth
                  << " score cp " << res.score_cp
                  << " wdl " << res.wdl_permille[0] << " " << res.wdl_permille[1] << " " << res.wdl_permille[2]
                  << " nodes " << res.nodes
                  << " nps " << nps
                  << " time " << res.time_ms
                  << " pv";
        for (Move mv : res.pv) std::cout << " " << move_to_uci(mv);
        std::cout << "\n";

        std::cout << "info string vijo_neo version=0.3.0-tf mode="
                  << (zero_mode ? "transformer_zero_search" : "transformer_puct")
                  << " nodes=" << res.nodes
                  << " rss_mb=" << std::fixed << std::setprecision(1) << get_rss_mb()
                  << " top_policy=" << format_top_policy(res.top_policy)
                  << " wdl=" << res.wdl_permille[0] << "/" << res.wdl_permille[1] << "/" << res.wdl_permille[2]
                  << " mlh=" << std::fixed << std::setprecision(1) << res.mlh
                  << " model=" << res.model_label
                  << " guard_depth=" << cfg.tactical_guard_depth
                  << " guard_override=" << (res.tactical_override ? "1" : "0")
                  << " simd=" << simd_backend_name()
                  << "\n";

        if (cfg.explain_moves) {
            emit_move_explanation(pos, res);
        }

        std::cout << "bestmove " << move_to_uci(res.best_move) << std::endl;
    }

    return res;
}

} // namespace vijo::tf
