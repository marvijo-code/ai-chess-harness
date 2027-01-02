// Pure C++20 AVX2 Sparse NNUE v1 CPU Trainer for uci-vijo-neo (v0.14.0)
//
// Exact frozen .vnnue v1 contract:
//   Perspective HalfKP-768: (768 -> 512)x2 -> 1 with SCReLU (clamp(x, 0, 1)^2)
//   QA = 255, QB = 64, EVAL_SCALE = 400, file size = 789,538 bytes (32-byte header)
//
// Supports:
//   - Direct streaming extraction from .pgn.gz / .pgn with [%eval ...] annotations
//     (legal SAN parsing, non-check, SEE-quiet filter, game-level 10% held-out split)
//   - Direct loading of 32-byte VijoTrainSample .vbin / .bin shards
//   - Multi-threaded AVX2 sparse forward/backward + mini-batch AdamW + cosine LR
//   - Quantization-safe weight clamping matching nnue.cpp int16 AVX2 bounds
//   - Atomic .vnnue export + built-in float vs quantized int16 AVX2 parity verifier
//
// Usage:
//   nnue_train_cpu --pgn-gz /home/marvijo/data/gm_eval/lichess_DrNykterstein.pgn.gz --out /home/marvijo/data/vijo_nets/vijo-neo-v1.vnnue --epochs 30 --batch-size 1024 --lr 0.0025 -t 2
//   nnue_train_cpu --verify-parity 2000 --net /home/marvijo/data/vijo_nets/vijo-neo-v1.vnnue --pgn-gz /home/marvijo/data/gm_eval/lichess_DrNykterstein.pgn.gz

#include "../src/bitboard.hpp"
#include "../src/eval.hpp"
#include "../src/movegen.hpp"
#include "../src/nnue.hpp"
#include "../src/position.hpp"
#include "../src/types.hpp"
#include "../src/zobrist.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

using namespace vijo;

namespace {

constexpr int INPUT_SIZE  = nnue::INPUT_SIZE;   // 768
constexpr int HIDDEN_SIZE = nnue::HIDDEN_SIZE;  // 512
constexpr int QA          = nnue::QA;           // 255
constexpr int QB          = nnue::QB;           // 64
constexpr int EVAL_SCALE  = nnue::EVAL_SCALE;   // 400

// Quantization-safe float bounds matching format.py and nnue.cpp int16 AVX2 invariants
constexpr float FT_FLOAT_CLAMP    = 1.98f;
constexpr int   OUT_W_INT_MAX     = 127;
constexpr float OUT_W_FLOAT_CLAMP = static_cast<float>(OUT_W_INT_MAX) / static_cast<float>(QB); // 1.984375
constexpr int   OUT_B_INT_MAX     = 32767;
constexpr float OUT_B_FLOAT_CLAMP = static_cast<float>(OUT_B_INT_MAX) / static_cast<float>(QA * QB);

constexpr double PI_VAL = 3.14159265358979323846;

inline float fast_sigmoid(float x) {
    float c = std::clamp(x, -20.0f, 20.0f);
    return 1.0f / (1.0f + std::exp(-c));
}

inline double stable_bce(double logit, double target) {
    double m = std::max(logit, 0.0);
    return m - logit * target + std::log1p(std::exp(-std::abs(logit)));
}

// =========================================================================
// Compact Training Sample (inline feature indices for cache-local streaming)
// =========================================================================
struct TrainSample {
    uint16_t stm_feats[32];
    uint16_t opp_feats[32];
    uint8_t  count = 0;
    uint8_t  is_val = 0;
    uint8_t  stm = 0;
    uint8_t  pad = 0;
    int16_t  eval_stm_cp = 0; // STM-POV centipawns
    float    wdl_stm = 0.5f;  // STM-POV result in {0.0, 0.5, 1.0}
    float    target = 0.5f;   // Blended WDL target
};

// 32-byte packed VijoTrainSample record matching format.py / datagen.cpp
#pragma pack(push, 1)
struct VbinRecord {
    uint64_t occ;
    uint8_t  pieces[16];
    int16_t  score;
    uint8_t  wdl;
    uint8_t  stm;
    uint8_t  ply;
    uint8_t  flags;
    uint16_t extra;
};
#pragma pack(pop)
static_assert(sizeof(VbinRecord) == 32, "VbinRecord must be 32 bytes");

struct EvalMetrics {
    double bce = 0.0;
    double mse = 0.0;
    double eval_mse = 0.0; // MSE vs pure sigmoid(eval_cp / 400)
    double rmse_cp = 0.0;
    double mean_abs_pred = 0.0;
    double mean_abs_sf = 0.0;
    size_t count = 0;
};

// =========================================================================
// Lightweight Persistent Thread Pool (zero spawn overhead per mini-batch)
// =========================================================================
class ParallelPool {
public:
    explicit ParallelPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~ParallelPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int size() const { return n_threads_; }

    void run(const std::function<void(int)>& fn) {
        if (n_threads_ <= 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &fn;
            remaining_ = n_threads_ - 1;
            ++gen_;
        }
        cv_start_.notify_all();

        // Main thread runs worker 0
        fn(0);

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        task_ = nullptr;
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            const std::function<void(int)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                fn = task_;
            }
            if (fn) (*fn)(tid);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    const std::function<void(int)>* task_ = nullptr;
    uint64_t gen_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
};

// =========================================================================
// Chess Position Quiet Filter & Feature Extraction
// =========================================================================
bool is_tactically_quiet(const Position& pos) {
    if (pos.in_check()) return false;
    MoveList list;
    movegen::generate_legal(pos, list);
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (is_promotion(m)) return false;
        if (is_capture(m) && pos.see_ge(m, 50)) return false;
    }
    return true;
}

void extract_nnue_sample(const Position& pos, int eval_white_cp, float res_white,
                         double eval_blend, bool is_val, TrainSample& s, bool mirror_files = false) {
    Color stm = pos.side_to_move();
    Color opp = ~stm;

    int eval_stm = (stm == WHITE) ? eval_white_cp : -eval_white_cp;
    float wdl_stm = (stm == WHITE) ? res_white : (1.0f - res_white);

    s.count = 0;
    s.is_val = is_val ? 1 : 0;
    s.stm = static_cast<uint8_t>(stm);
    s.pad = 0;
    s.eval_stm_cp = static_cast<int16_t>(std::clamp(eval_stm, -15000, 15000));
    s.wdl_stm = wdl_stm;
    double sf_wdl = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(eval_stm) / static_cast<double>(EVAL_SCALE), -20.0, 20.0)));
    s.target = static_cast<float>(std::clamp(eval_blend * sf_wdl + (1.0 - eval_blend) * static_cast<double>(wdl_stm), 1e-6, 1.0 - 1e-6));

    Bitboard occ = pos.pieces();
    while (occ && s.count < 32) {
        Square sq = bb::pop_lsb(occ);
        Piece p = pos.piece_on(sq);
        Square msq = mirror_files ? static_cast<Square>(static_cast<int>(sq) ^ 7) : sq;
        s.stm_feats[s.count] = static_cast<uint16_t>(nnue::feature_index(stm, p, msq));
        s.opp_feats[s.count] = static_cast<uint16_t>(nnue::feature_index(opp, p, msq));
        ++s.count;
    }
}

// Fast exact SAN move parser against legal move list
Move parse_san_move(const Position& pos, const std::string& raw_san) {
    if (raw_san.empty()) return MOVE_NONE;
    std::string san = raw_san;
    while (!san.empty() && (san.back() == '+' || san.back() == '#' || san.back() == '!' || san.back() == '?')) {
        san.pop_back();
    }
    if (san.empty()) return MOVE_NONE;

    MoveList list;
    movegen::generate_legal(pos, list);

    if (san == "O-O" || san == "0-0") {
        for (int i = 0; i < list.count; ++i) {
            if (move_flag(list.moves[i]) == MF_KING_CASTLE) return list.moves[i];
        }
        return MOVE_NONE;
    }
    if (san == "O-O-O" || san == "0-0-0") {
        for (int i = 0; i < list.count; ++i) {
            if (move_flag(list.moves[i]) == MF_QUEEN_CASTLE) return list.moves[i];
        }
        return MOVE_NONE;
    }

    PieceType promo_pt = NO_PIECE_TYPE;
    size_t eq_pos = san.find('=');
    if (eq_pos != std::string::npos && eq_pos + 1 < san.size()) {
        char pc = static_cast<char>(std::toupper(static_cast<unsigned char>(san[eq_pos + 1])));
        if (pc == 'Q') promo_pt = QUEEN;
        else if (pc == 'R') promo_pt = ROOK;
        else if (pc == 'B') promo_pt = BISHOP;
        else if (pc == 'N') promo_pt = KNIGHT;
        san.resize(eq_pos);
    } else if (san.size() >= 3) {
        char last = san.back();
        if (last == 'Q' || last == 'R' || last == 'B' || last == 'N') {
            char prev = san[san.size() - 2];
            if (prev == '1' || prev == '8') {
                if (last == 'Q') promo_pt = QUEEN;
                else if (last == 'R') promo_pt = ROOK;
                else if (last == 'B') promo_pt = BISHOP;
                else if (last == 'N') promo_pt = KNIGHT;
                san.pop_back();
            }
        }
    }

    if (san.size() < 2) return MOVE_NONE;
    char to_f_ch = san[san.size() - 2];
    char to_r_ch = san[san.size() - 1];
    if (to_f_ch < 'a' || to_f_ch > 'h' || to_r_ch < '1' || to_r_ch > '8') return MOVE_NONE;
    Square to_sq = make_square(to_f_ch - 'a', to_r_ch - '1');

    PieceType pt = PAWN;
    size_t idx = 0;
    char first = san[0];
    if (first == 'N') { pt = KNIGHT; idx = 1; }
    else if (first == 'B') { pt = BISHOP; idx = 1; }
    else if (first == 'R') { pt = ROOK; idx = 1; }
    else if (first == 'Q') { pt = QUEEN; idx = 1; }
    else if (first == 'K') { pt = KING; idx = 1; }

    int from_file = -1;
    int from_rank = -1;
    for (size_t i = idx; i + 2 < san.size(); ++i) {
        char c = san[i];
        if (c == 'x' || c == ':') continue;
        if (c >= 'a' && c <= 'h') from_file = c - 'a';
        else if (c >= '1' && c <= '8') from_rank = c - '1';
    }

    Move match = MOVE_NONE;
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (move_to(m) != to_sq) continue;
        Square fsq = move_from(m);
        if (piece_type(pos.piece_on(fsq)) != pt) continue;
        if (from_file >= 0 && file_of(fsq) != from_file) continue;
        if (from_rank >= 0 && rank_of(fsq) != from_rank) continue;
        if (promo_pt != NO_PIECE_TYPE) {
            if (!is_promotion(m) || promo_piece_type(m) != promo_pt) continue;
        } else {
            if (is_promotion(m)) continue;
        }
        match = m;
        break;
    }
    return match;
}

bool parse_eval_comment(const std::string& comment, int& eval_white_cp_out) {
    size_t pos = comment.find("[%eval ");
    if (pos == std::string::npos) return false;
    pos += 7;
    while (pos < comment.size() && std::isspace(static_cast<unsigned char>(comment[pos]))) ++pos;
    if (pos >= comment.size() || comment[pos] == '#') return false; // skip mate scores
    const char* start = comment.c_str() + pos;
    char* end = nullptr;
    double val = std::strtod(start, &end);
    if (end == start || !std::isfinite(val)) return false;
    eval_white_cp_out = static_cast<int>(std::lround(val * 100.0));
    return true;
}

struct LoadStats {
    size_t games_total = 0;
    size_t games_used = 0;
    size_t eval_plies_seen = 0;
    size_t skipped_see = 0;
    size_t train_count = 0;
    size_t val_count = 0;
    EvalMetrics classical_val;
};

bool make_imbalanced_pos(const Position& src, std::mt19937_64& rng, Position& dst) {
    // Collect all non-king squares
    Square sqs[30];
    int n = 0;
    Bitboard occ = src.pieces() ^ src.pieces(KING);
    while (occ && n < 30) {
        sqs[n++] = bb::pop_lsb(occ);
    }
    if (n < 2) return false;

    // Pick 1 (75%) or 2 (25%) pieces to remove to break material collinearity across all piece types
    int drop_cnt = ((rng() & 3ULL) == 0 && n >= 4) ? 2 : 1;
    Square drop0 = sqs[rng() % static_cast<uint64_t>(n)];
    Square drop1 = SQ_NONE;
    if (drop_cnt == 2) {
        drop1 = sqs[rng() % static_cast<uint64_t>(n)];
        if (drop1 == drop0) drop1 = SQ_NONE;
    }

    static constexpr char PC_CHAR[16] = {
        '.', 'P', 'N', 'B', 'R', 'Q', 'K', '.',
        '.', 'p', 'n', 'b', 'r', 'q', 'k', '.'
    };

    std::string fen;
    fen.reserve(80);
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Square sq = make_square(f, r);
            Piece p = (sq == drop0 || sq == drop1) ? NO_PIECE : src.piece_on(sq);
            if (p == NO_PIECE) {
                ++empty;
            } else {
                if (empty > 0) {
                    fen.push_back(static_cast<char>('0' + empty));
                    empty = 0;
                }
                fen.push_back(PC_CHAR[static_cast<int>(p) & 15]);
            }
        }
        if (empty > 0) fen.push_back(static_cast<char>('0' + empty));
        if (r > 0) fen.push_back('/');
    }
    fen += (src.side_to_move() == WHITE) ? " w - - 0 1" : " b - - 0 1";
    if (!dst.set_fen(fen)) return false;
    if (dst.in_check()) return false;
    Color opp = ~dst.side_to_move();
    if (dst.is_square_attacked(dst.king_sq(opp), dst.side_to_move())) return false;
    return true;
}

bool load_from_pgn_stream(FILE* fp,
                          int min_ply,
                          int max_abs_cp,
                          int max_per_game,
                          size_t max_samples,
                          double eval_blend,
                          bool skip_see_filter,
                          bool measure_classical_val,
                          bool mirror_aug,
                          double imbalance_aug,
                          std::vector<TrainSample>& samples,
                          std::vector<std::string>* parity_fens,
                          size_t max_parity_fens,
                          LoadStats& stats) {
    if (!fp) return false;

    std::mt19937_64 aug_rng(0x56494A4F303134ULL);
    const uint64_t imbal_thresh = static_cast<uint64_t>(std::clamp(imbalance_aug, 0.0, 1.0) * 10000.0);

    std::vector<char> line_buf(65536);
    bool in_headers = false;
    bool has_moves = false;
    std::string result_str;
    std::string variant_str;
    std::string custom_fen;
    std::string movetext;
    movetext.reserve(8192);

    Evaluator classical_ev;

    auto process_game = [&]() {
        if (!has_moves) return;
        ++stats.games_total;

        float res_white = -1.0f;
        if (result_str == "1-0") res_white = 1.0f;
        else if (result_str == "0-1") res_white = 0.0f;
        else if (result_str == "1/2-1/2") res_white = 0.5f;

        if (res_white < 0.0f) return;
        if (!variant_str.empty() && variant_str != "Standard") return;
        if (!custom_fen.empty()) return;
        if (movetext.find("[%eval ") == std::string::npos) return;

        size_t gidx = stats.games_used++;
        bool is_val = (gidx % 10 == 0);

        Position pos;
        pos.set_startpos();
        int ply = 0;
        int kept_this_game = 0;

        const size_t n = movetext.size();
        size_t i = 0;
        bool last_move_ok = false;

        while (i < n) {
            if (max_samples > 0 && samples.size() >= max_samples) break;
            if (max_per_game > 0 && kept_this_game >= max_per_game) break;

            char c = movetext[i];
            if (std::isspace(static_cast<unsigned char>(c))) {
                ++i;
                continue;
            }
            if (c == '{') {
                size_t close = movetext.find('}', i + 1);
                if (close == std::string::npos) break;
                if (last_move_ok && ply >= min_ply) {
                    int eval_cp = 0;
                    if (parse_eval_comment(movetext.substr(i + 1, close - i - 1), eval_cp)) {
                        ++stats.eval_plies_seen;
                        if (std::abs(eval_cp) <= max_abs_cp) {
                            if (!skip_see_filter && !is_tactically_quiet(pos)) {
                                ++stats.skipped_see;
                            } else if (skip_see_filter && pos.in_check()) {
                                ++stats.skipped_see;
                            } else {
                                TrainSample s;
                                extract_nnue_sample(pos, eval_cp, res_white, eval_blend, is_val, s);
                                samples.push_back(s);
                                ++kept_this_game;
                                if (is_val) {
                                    ++stats.val_count;
                                    if (parity_fens && parity_fens->size() < max_parity_fens) {
                                        parity_fens->push_back(pos.to_fen());
                                    }
                                    if (measure_classical_val) {
                                        int cl_cp = classical_ev.evaluate(pos); // STM-POV
                                        double logit = static_cast<double>(cl_cp) / static_cast<double>(EVAL_SCALE);
                                        double p = 1.0 / (1.0 + std::exp(-std::clamp(logit, -20.0, 20.0)));
                                        double sf_wdl = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(s.eval_stm_cp) / static_cast<double>(EVAL_SCALE), -20.0, 20.0)));
                                        stats.classical_val.bce += stable_bce(logit, s.target);
                                        double d = p - s.target;
                                        stats.classical_val.mse += d * d;
                                        double de = p - sf_wdl;
                                        stats.classical_val.eval_mse += de * de;
                                        double dcp = static_cast<double>(cl_cp) - static_cast<double>(s.eval_stm_cp);
                                        stats.classical_val.rmse_cp += dcp * dcp;
                                        stats.classical_val.mean_abs_pred += std::abs(static_cast<double>(cl_cp));
                                        stats.classical_val.mean_abs_sf += std::abs(static_cast<double>(s.eval_stm_cp));
                                        ++stats.classical_val.count;
                                    }
                                } else {
                                    ++stats.train_count;
                                    if (mirror_aug && pos.castling_rights() == 0 && pos.ep_square() == SQ_NONE) {
                                        TrainSample sm;
                                        extract_nnue_sample(pos, eval_cp, res_white, eval_blend, false, sm, true);
                                        samples.push_back(sm);
                                        ++stats.train_count;
                                    }
                                    if (imbal_thresh > 0 && (aug_rng() % 10000ULL) < imbal_thresh) {
                                        Position imbal_pos;
                                        if (make_imbalanced_pos(pos, aug_rng, imbal_pos)) {
                                            int im_stm_cp = std::clamp(classical_ev.evaluate(imbal_pos), -max_abs_cp, max_abs_cp);
                                            int im_w_cp = (imbal_pos.side_to_move() == WHITE) ? im_stm_cp : -im_stm_cp;
                                            TrainSample si;
                                            extract_nnue_sample(imbal_pos, im_w_cp, 0.5f, 1.0, false, si, false);
                                            samples.push_back(si);
                                            ++stats.train_count;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                last_move_ok = false;
                i = close + 1;
                continue;
            }
            if (c == '(') {
                int depth = 1;
                ++i;
                while (i < n && depth > 0) {
                    if (movetext[i] == '(') ++depth;
                    else if (movetext[i] == ')') --depth;
                    else if (movetext[i] == '{') {
                        size_t cl = movetext.find('}', i + 1);
                        if (cl == std::string::npos) { i = n; break; }
                        i = cl;
                    }
                    ++i;
                }
                continue;
            }
            if (c == ';') {
                while (i < n && movetext[i] != '\n') ++i;
                continue;
            }

            size_t tok_start = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(movetext[i])) &&
                   movetext[i] != '{' && movetext[i] != '(' && movetext[i] != ')') {
                ++i;
            }
            std::string tok = movetext.substr(tok_start, i - tok_start);
            if (tok.empty()) continue;
            if (tok[0] == '$') continue;
            if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") break;

            // Strip leading move number like "12." or "12..."
            size_t dot = tok.rfind('.');
            if (dot != std::string::npos) {
                bool all_digits_dots = true;
                for (size_t k = 0; k <= dot; ++k) {
                    if (!std::isdigit(static_cast<unsigned char>(tok[k])) && tok[k] != '.') {
                        all_digits_dots = false;
                        break;
                    }
                }
                if (all_digits_dots) {
                    tok = tok.substr(dot + 1);
                    if (tok.empty()) continue;
                }
            }

            Move m = parse_san_move(pos, tok);
            if (m == MOVE_NONE) {
                break; // abort malformed game cleanly
            }
            pos.make_move(m);
            ++ply;
            last_move_ok = true;
        }
    };

    auto reset_game = [&]() {
        result_str.clear();
        variant_str.clear();
        custom_fen.clear();
        movetext.clear();
        has_moves = false;
    };

    while (std::fgets(line_buf.data(), static_cast<int>(line_buf.size()), fp)) {
        if (max_samples > 0 && samples.size() >= max_samples) break;
        const char* p = line_buf.data();
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '[') {
            if (has_moves) {
                process_game();
                reset_game();
            }
            in_headers = true;
            // Parse [Tag "Value"]
            const char* q1 = std::strchr(p, '"');
            const char* q2 = q1 ? std::strrchr(q1 + 1, '"') : nullptr;
            if (q1 && q2 && q2 > q1) {
                if (std::strncmp(p, "[Result ", 8) == 0) {
                    result_str.assign(q1 + 1, static_cast<size_t>(q2 - q1 - 1));
                } else if (std::strncmp(p, "[Variant ", 9) == 0) {
                    variant_str.assign(q1 + 1, static_cast<size_t>(q2 - q1 - 1));
                } else if (std::strncmp(p, "[FEN ", 5) == 0) {
                    custom_fen.assign(q1 + 1, static_cast<size_t>(q2 - q1 - 1));
                }
            }
        } else if (*p == '\r' || *p == '\n' || *p == '\0') {
            if (in_headers) {
                in_headers = false;
            } else if (has_moves) {
                process_game();
                reset_game();
            }
        } else {
            in_headers = false;
            has_moves = true;
            movetext.append(p);
            movetext.push_back(' ');
        }
    }
    if (has_moves && (max_samples == 0 || samples.size() < max_samples)) {
        process_game();
    }

    if (stats.classical_val.count > 0) {
        double inv = 1.0 / static_cast<double>(stats.classical_val.count);
        stats.classical_val.bce *= inv;
        stats.classical_val.mse *= inv;
        stats.classical_val.eval_mse *= inv;
        stats.classical_val.rmse_cp = std::sqrt(stats.classical_val.rmse_cp * inv);
        stats.classical_val.mean_abs_pred *= inv;
        stats.classical_val.mean_abs_sf *= inv;
    }
    return !samples.empty();
}

bool load_from_vbin(const std::string& path,
                    size_t max_samples,
                    double eval_blend,
                    std::vector<TrainSample>& samples,
                    LoadStats& stats) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    std::streamsize sz = in.tellg();
    if (sz <= 0 || (sz % 32) != 0) return false;
    size_t n_rec = static_cast<size_t>(sz) / 32;
    if (max_samples > 0 && n_rec > max_samples) n_rec = max_samples;
    in.seekg(0, std::ios::beg);

    std::vector<VbinRecord> buf(std::min<size_t>(n_rec, 65536));
    size_t read_total = 0;
    samples.reserve(samples.size() + n_rec);

    while (read_total < n_rec) {
        size_t chunk = std::min(buf.size(), n_rec - read_total);
        if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(chunk * sizeof(VbinRecord)))) {
            break;
        }
        for (size_t i = 0; i < chunk; ++i) {
            const VbinRecord& r = buf[i];
            if (r.stm > 1 || r.wdl > 2) continue;

            TrainSample s;
            s.stm = r.stm;
            s.is_val = (((read_total + i) / 64) % 10 == 0) ? 1 : 0; // block-level 10% holdout
            int eval_stm = (r.stm == 0) ? static_cast<int>(r.score) : -static_cast<int>(r.score);
            float res_w = static_cast<float>(r.wdl) * 0.5f;
            float wdl_stm = (r.stm == 0) ? res_w : (1.0f - res_w);
            s.eval_stm_cp = static_cast<int16_t>(std::clamp(eval_stm, -15000, 15000));
            s.wdl_stm = wdl_stm;
            double sf_wdl = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(eval_stm) / static_cast<double>(EVAL_SCALE), -20.0, 20.0)));
            s.target = static_cast<float>(std::clamp(eval_blend * sf_wdl + (1.0 - eval_blend) * static_cast<double>(wdl_stm), 1e-6, 1.0 - 1e-6));

            uint64_t occ = r.occ;
            uint8_t idx = 0;
            bool ok = true;
            while (occ && idx < 32) {
                Square sq = bb::pop_lsb(occ);
                uint8_t byte_v = r.pieces[idx >> 1];
                uint8_t nib = ((idx & 1) == 0) ? (byte_v & 0x0Fu) : ((byte_v >> 4) & 0x0Fu);
                if (nib >= 12) { ok = false; break; }
                Color pc = (nib < 6) ? WHITE : BLACK;
                PieceType pt = static_cast<PieceType>((nib % 6) + 1);
                Piece p = make_piece(pc, pt);
                Color stm_c = static_cast<Color>(r.stm);
                s.stm_feats[idx] = static_cast<uint16_t>(nnue::feature_index(stm_c, p, sq));
                s.opp_feats[idx] = static_cast<uint16_t>(nnue::feature_index(~stm_c, p, sq));
                ++idx;
            }
            if (!ok || occ != 0 || idx == 0) continue;
            s.count = idx;
            samples.push_back(s);
            if (s.is_val) ++stats.val_count;
            else ++stats.train_count;
        }
        read_total += chunk;
    }
    return !samples.empty();
}

// =========================================================================
// Float NNUE Model + AVX2 Sparse Forward / Backward / AdamW
// =========================================================================
struct alignas(32) FloatNnue {
    alignas(32) float ft_w[INPUT_SIZE * HIDDEN_SIZE];
    alignas(32) float ft_b[HIDDEN_SIZE];
    alignas(32) float out_w[2][HIDDEN_SIZE];
    float out_b = 0.0f;

    void init_random(uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> dist_ft(0.0f, 0.06f);
        std::normal_distribution<float> dist_out(0.0f, 0.03f);

        for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; ++i) {
            ft_w[i] = std::clamp(dist_ft(rng), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            ft_b[i] = 0.05f;
        }
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                out_w[p][i] = std::clamp(dist_out(rng), -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
            }
        }
        out_b = 0.0f;
    }

    // Build quantization-snapped shadow copy for Straight-Through QAT
    void quantize_shadow(FloatNnue& dst, bool quantize_ft) const {
        constexpr float qa_f = static_cast<float>(QA);
        constexpr float inv_qa = 1.0f / qa_f;
        constexpr float qb_f = static_cast<float>(QB);
        constexpr float inv_qb = 1.0f / qb_f;
        constexpr float qaqb_f = static_cast<float>(QA * QB);
        constexpr float inv_qaqb = 1.0f / qaqb_f;

        if (quantize_ft) {
#if defined(__AVX2__)
            const __m256 vqa = _mm256_set1_ps(qa_f);
            const __m256 viqa = _mm256_set1_ps(inv_qa);
            const __m256 vhi = _mm256_set1_ps(FT_FLOAT_CLAMP);
            const __m256 vlo = _mm256_set1_ps(-FT_FLOAT_CLAMP);
            for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; i += 8) {
                __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(ft_w + i), vlo), vhi);
                __m256 q = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(x, vqa), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), viqa);
                _mm256_store_ps(dst.ft_w + i, q);
            }
            for (int i = 0; i < HIDDEN_SIZE; i += 8) {
                __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(ft_b + i), vlo), vhi);
                __m256 q = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(x, vqa), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), viqa);
                _mm256_store_ps(dst.ft_b + i, q);
            }
#else
            for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; ++i) {
                float x = std::clamp(ft_w[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
                dst.ft_w[i] = std::round(x * qa_f) * inv_qa;
            }
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                float x = std::clamp(ft_b[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
                dst.ft_b[i] = std::round(x * qa_f) * inv_qa;
            }
#endif
        } else {
            std::memcpy(dst.ft_w, ft_w, sizeof(ft_w));
            std::memcpy(dst.ft_b, ft_b, sizeof(ft_b));
        }

        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                float x = std::clamp(out_w[p][i], -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
                float q = std::clamp(std::round(x * qb_f), -static_cast<float>(OUT_W_INT_MAX), static_cast<float>(OUT_W_INT_MAX));
                dst.out_w[p][i] = q * inv_qb;
            }
        }
        float ob = std::clamp(out_b, -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
        dst.out_b = std::clamp(std::round(ob * qaqb_f), -static_cast<float>(OUT_B_INT_MAX), static_cast<float>(OUT_B_INT_MAX)) * inv_qaqb;
    }

    void clamp_weights() {
        for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; ++i) {
            ft_w[i] = std::clamp(ft_w[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            ft_b[i] = std::clamp(ft_b[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                out_w[p][i] = std::clamp(out_w[p][i], -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
            }
        }
        out_b = std::clamp(out_b, -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
    }
};

struct alignas(32) GradAccum {
    alignas(32) float d_ft_w[INPUT_SIZE * HIDDEN_SIZE];
    alignas(32) float d_ft_b[HIDDEN_SIZE];
    alignas(32) float d_out_w[2][HIDDEN_SIZE];
    float d_out_b = 0.0f;

    void zero() {
        std::memset(d_ft_w, 0, sizeof(d_ft_w));
        std::memset(d_ft_b, 0, sizeof(d_ft_b));
        std::memset(d_out_w, 0, sizeof(d_out_w));
        d_out_b = 0.0f;
    }
};

struct alignas(32) AdamState {
    alignas(32) float m_ft_w[INPUT_SIZE * HIDDEN_SIZE];
    alignas(32) float v_ft_w[INPUT_SIZE * HIDDEN_SIZE];
    alignas(32) float m_ft_b[HIDDEN_SIZE];
    alignas(32) float v_ft_b[HIDDEN_SIZE];
    alignas(32) float m_out_w[2][HIDDEN_SIZE];
    alignas(32) float v_out_w[2][HIDDEN_SIZE];
    float m_out_b = 0.0f;
    float v_out_b = 0.0f;

    void zero() {
        std::memset(this, 0, sizeof(*this));
    }
};

inline void vec_add_512(float* __restrict dst, const float* __restrict src) {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 32) {
        __m256 a0 = _mm256_load_ps(dst + i + 0);
        __m256 a1 = _mm256_load_ps(dst + i + 8);
        __m256 a2 = _mm256_load_ps(dst + i + 16);
        __m256 a3 = _mm256_load_ps(dst + i + 24);
        a0 = _mm256_add_ps(a0, _mm256_load_ps(src + i + 0));
        a1 = _mm256_add_ps(a1, _mm256_load_ps(src + i + 8));
        a2 = _mm256_add_ps(a2, _mm256_load_ps(src + i + 16));
        a3 = _mm256_add_ps(a3, _mm256_load_ps(src + i + 24));
        _mm256_store_ps(dst + i + 0, a0);
        _mm256_store_ps(dst + i + 8, a1);
        _mm256_store_ps(dst + i + 16, a2);
        _mm256_store_ps(dst + i + 24, a3);
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) dst[i] += src[i];
#endif
}

inline float forward_float_only(const FloatNnue& net, const TrainSample& s) {
    alignas(32) float acc_us[HIDDEN_SIZE];
    alignas(32) float acc_them[HIDDEN_SIZE];
    std::memcpy(acc_us, net.ft_b, sizeof(acc_us));
    std::memcpy(acc_them, net.ft_b, sizeof(acc_them));

    const int cnt = s.count;
    for (int k = 0; k < cnt; ++k) {
        vec_add_512(acc_us, net.ft_w + static_cast<size_t>(s.stm_feats[k]) * HIDDEN_SIZE);
        vec_add_512(acc_them, net.ft_w + static_cast<size_t>(s.opp_feats[k]) * HIDDEN_SIZE);
    }

#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256 cu0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i), vzero), vone);
        __m256 ct0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i), vzero), vone);
        __m256 cu1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i + 8), vzero), vone);
        __m256 ct1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i + 8), vzero), vone);

        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(cu0, cu0), _mm256_load_ps(net.out_w[0] + i), sum0);
        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(ct0, ct0), _mm256_load_ps(net.out_w[1] + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(cu1, cu1), _mm256_load_ps(net.out_w[0] + i + 8), sum1);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(ct1, ct1), _mm256_load_ps(net.out_w[1] + i + 8), sum1);
    }
    __m256 st = _mm256_add_ps(sum0, sum1);
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, st);
    float logit = net.out_b + lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
    return logit;
#else
    float logit = net.out_b;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        float cu = std::clamp(acc_us[i], 0.0f, 1.0f);
        float ct = std::clamp(acc_them[i], 0.0f, 1.0f);
        logit += (cu * cu) * net.out_w[0][i] + (ct * ct) * net.out_w[1][i];
    }
    return logit;
#endif
}

inline double forward_backward_sample(const FloatNnue& net, const TrainSample& s,
                                      bool use_mse_loss, GradAccum& g) {
    alignas(32) float acc_us[HIDDEN_SIZE];
    alignas(32) float acc_them[HIDDEN_SIZE];
    std::memcpy(acc_us, net.ft_b, sizeof(acc_us));
    std::memcpy(acc_them, net.ft_b, sizeof(acc_them));

    const int cnt = s.count;
    for (int k = 0; k < cnt; ++k) {
        vec_add_512(acc_us, net.ft_w + static_cast<size_t>(s.stm_feats[k]) * HIDDEN_SIZE);
        vec_add_512(acc_them, net.ft_w + static_cast<size_t>(s.opp_feats[k]) * HIDDEN_SIZE);
    }

    alignas(32) float c_us[HIDDEN_SIZE];
    alignas(32) float c_them[HIDDEN_SIZE];
    float logit = net.out_b;

#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256 cu0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i), vzero), vone);
        __m256 ct0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i), vzero), vone);
        __m256 cu1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i + 8), vzero), vone);
        __m256 ct1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i + 8), vzero), vone);
        _mm256_store_ps(c_us + i, cu0);
        _mm256_store_ps(c_them + i, ct0);
        _mm256_store_ps(c_us + i + 8, cu1);
        _mm256_store_ps(c_them + i + 8, ct1);

        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(cu0, cu0), _mm256_load_ps(net.out_w[0] + i), sum0);
        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(ct0, ct0), _mm256_load_ps(net.out_w[1] + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(cu1, cu1), _mm256_load_ps(net.out_w[0] + i + 8), sum1);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(ct1, ct1), _mm256_load_ps(net.out_w[1] + i + 8), sum1);
    }
    __m256 st = _mm256_add_ps(sum0, sum1);
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, st);
    logit += lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        c_us[i] = std::clamp(acc_us[i], 0.0f, 1.0f);
        c_them[i] = std::clamp(acc_them[i], 0.0f, 1.0f);
        logit += (c_us[i] * c_us[i]) * net.out_w[0][i] + (c_them[i] * c_them[i]) * net.out_w[1][i];
    }
#endif

    float p = fast_sigmoid(logit);
    float diff = p - s.target;
    float d_logit = use_mse_loss ? (2.0f * diff * p * (1.0f - p)) : diff;
    g.d_out_b += d_logit;

    alignas(32) float d_acc_us[HIDDEN_SIZE];
    alignas(32) float d_acc_them[HIDDEN_SIZE];

#if defined(__AVX2__)
    const __m256 vdl   = _mm256_set1_ps(d_logit);
    const __m256 v2dl  = _mm256_set1_ps(2.0f * d_logit);
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256 cu0 = _mm256_load_ps(c_us + i);
        __m256 ct0 = _mm256_load_ps(c_them + i);
        __m256 cu1 = _mm256_load_ps(c_us + i + 8);
        __m256 ct1 = _mm256_load_ps(c_them + i + 8);

        // d_out_w += d_logit * c^2
        _mm256_store_ps(g.d_out_w[0] + i,     _mm256_fmadd_ps(vdl, _mm256_mul_ps(cu0, cu0), _mm256_load_ps(g.d_out_w[0] + i)));
        _mm256_store_ps(g.d_out_w[1] + i,     _mm256_fmadd_ps(vdl, _mm256_mul_ps(ct0, ct0), _mm256_load_ps(g.d_out_w[1] + i)));
        _mm256_store_ps(g.d_out_w[0] + i + 8, _mm256_fmadd_ps(vdl, _mm256_mul_ps(cu1, cu1), _mm256_load_ps(g.d_out_w[0] + i + 8)));
        _mm256_store_ps(g.d_out_w[1] + i + 8, _mm256_fmadd_ps(vdl, _mm256_mul_ps(ct1, ct1), _mm256_load_ps(g.d_out_w[1] + i + 8)));

        // d_acc = (acc in (0,1)) ? 2 * d_logit * c * out_w : 0
        // Note: c == 0 when acc <= 0, so masking (c < 1) handles both ends branchlessly!
        __m256 mu0 = _mm256_cmp_ps(cu0, vone, _CMP_LT_OQ);
        __m256 mt0 = _mm256_cmp_ps(ct0, vone, _CMP_LT_OQ);
        __m256 mu1 = _mm256_cmp_ps(cu1, vone, _CMP_LT_OQ);
        __m256 mt1 = _mm256_cmp_ps(ct1, vone, _CMP_LT_OQ);

        __m256 dau0 = _mm256_mul_ps(_mm256_mul_ps(v2dl, _mm256_and_ps(mu0, cu0)), _mm256_load_ps(net.out_w[0] + i));
        __m256 dat0 = _mm256_mul_ps(_mm256_mul_ps(v2dl, _mm256_and_ps(mt0, ct0)), _mm256_load_ps(net.out_w[1] + i));
        __m256 dau1 = _mm256_mul_ps(_mm256_mul_ps(v2dl, _mm256_and_ps(mu1, cu1)), _mm256_load_ps(net.out_w[0] + i + 8));
        __m256 dat1 = _mm256_mul_ps(_mm256_mul_ps(v2dl, _mm256_and_ps(mt1, ct1)), _mm256_load_ps(net.out_w[1] + i + 8));

        _mm256_store_ps(d_acc_us + i,       dau0);
        _mm256_store_ps(d_acc_them + i,     dat0);
        _mm256_store_ps(d_acc_us + i + 8,   dau1);
        _mm256_store_ps(d_acc_them + i + 8, dat1);

        // d_ft_b += d_acc_us + d_acc_them
        _mm256_store_ps(g.d_ft_b + i,     _mm256_add_ps(_mm256_load_ps(g.d_ft_b + i),     _mm256_add_ps(dau0, dat0)));
        _mm256_store_ps(g.d_ft_b + i + 8, _mm256_add_ps(_mm256_load_ps(g.d_ft_b + i + 8), _mm256_add_ps(dau1, dat1)));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        g.d_out_w[0][i] += d_logit * c_us[i] * c_us[i];
        g.d_out_w[1][i] += d_logit * c_them[i] * c_them[i];
        float dau = (c_us[i] < 1.0f) ? (2.0f * d_logit * c_us[i] * net.out_w[0][i]) : 0.0f;
        float dat = (c_them[i] < 1.0f) ? (2.0f * d_logit * c_them[i] * net.out_w[1][i]) : 0.0f;
        d_acc_us[i] = dau;
        d_acc_them[i] = dat;
        g.d_ft_b[i] += dau + dat;
    }
#endif

    // Scatter-add sparse feature gradients
    for (int k = 0; k < cnt; ++k) {
        vec_add_512(g.d_ft_w + static_cast<size_t>(s.stm_feats[k]) * HIDDEN_SIZE, d_acc_us);
        vec_add_512(g.d_ft_w + static_cast<size_t>(s.opp_feats[k]) * HIDDEN_SIZE, d_acc_them);
    }

    return use_mse_loss ? static_cast<double>(diff) * static_cast<double>(diff)
                        : stable_bce(static_cast<double>(logit), static_cast<double>(s.target));
}

// AVX2 AdamW update on a contiguous float slice (summing thread gradients in-place)
void adamw_update_slice(float* __restrict w,
                        float* __restrict m,
                        float* __restrict v,
                        const std::vector<const float*>& g_ptrs,
                        size_t offset,
                        size_t count,
                        float inv_bs,
                        float lr,
                        float wd,
                        float b1,
                        float b2,
                        float inv_b1_corr,
                        float inv_b2_corr,
                        float eps,
                        float clamp_lim) {
    const float one_m_b1 = 1.0f - b1;
    const float one_m_b2 = 1.0f - b2;
    const float decay = 1.0f - lr * wd;
    const size_t n_g = g_ptrs.size();

#if defined(__AVX2__)
    const __m256 v_inv_bs = _mm256_set1_ps(inv_bs);
    const __m256 v_b1     = _mm256_set1_ps(b1);
    const __m256 v_1mb1   = _mm256_set1_ps(one_m_b1);
    const __m256 v_b2     = _mm256_set1_ps(b2);
    const __m256 v_1mb2   = _mm256_set1_ps(one_m_b2);
    const __m256 v_ib1c   = _mm256_set1_ps(inv_b1_corr);
    const __m256 v_ib2c   = _mm256_set1_ps(inv_b2_corr);
    const __m256 v_lr     = _mm256_set1_ps(lr);
    const __m256 v_decay  = _mm256_set1_ps(decay);
    const __m256 v_eps    = _mm256_set1_ps(eps);
    const __m256 v_hi     = _mm256_set1_ps(clamp_lim);
    const __m256 v_lo     = _mm256_set1_ps(-clamp_lim);

    const size_t vec_end = count & ~size_t(7);
    for (size_t i = 0; i < vec_end; i += 8) {
        size_t idx = offset + i;
        __m256 g = _mm256_load_ps(g_ptrs[0] + idx);
        for (size_t t = 1; t < n_g; ++t) {
            g = _mm256_add_ps(g, _mm256_load_ps(g_ptrs[t] + idx));
        }
        g = _mm256_mul_ps(g, v_inv_bs);

        __m256 mv = _mm256_fmadd_ps(v_b1, _mm256_load_ps(m + idx), _mm256_mul_ps(v_1mb1, g));
        __m256 vv = _mm256_fmadd_ps(v_b2, _mm256_load_ps(v + idx), _mm256_mul_ps(v_1mb2, _mm256_mul_ps(g, g)));
        _mm256_store_ps(m + idx, mv);
        _mm256_store_ps(v + idx, vv);

        __m256 mhat = _mm256_mul_ps(mv, v_ib1c);
        __m256 vhat = _mm256_mul_ps(vv, v_ib2c);
        __m256 step = _mm256_div_ps(_mm256_mul_ps(v_lr, mhat), _mm256_add_ps(_mm256_sqrt_ps(vhat), v_eps));
        __m256 nw   = _mm256_fmsub_ps(_mm256_load_ps(w + idx), v_decay, step);
        nw = _mm256_min_ps(_mm256_max_ps(nw, v_lo), v_hi);
        _mm256_store_ps(w + idx, nw);
    }
    for (size_t i = vec_end; i < count; ++i) {
        size_t idx = offset + i;
        float g = 0.0f;
        for (size_t t = 0; t < n_g; ++t) g += g_ptrs[t][idx];
        g *= inv_bs;
        m[idx] = b1 * m[idx] + one_m_b1 * g;
        v[idx] = b2 * v[idx] + one_m_b2 * g * g;
        float mhat = m[idx] * inv_b1_corr;
        float vhat = v[idx] * inv_b2_corr;
        float nw = w[idx] * decay - lr * mhat / (std::sqrt(vhat) + eps);
        w[idx] = std::clamp(nw, -clamp_lim, clamp_lim);
    }
#else
    for (size_t i = 0; i < count; ++i) {
        size_t idx = offset + i;
        float g = 0.0f;
        for (size_t t = 0; t < n_g; ++t) g += g_ptrs[t][idx];
        g *= inv_bs;
        m[idx] = b1 * m[idx] + one_m_b1 * g;
        v[idx] = b2 * v[idx] + one_m_b2 * g * g;
        float mhat = m[idx] * inv_b1_corr;
        float vhat = v[idx] * inv_b2_corr;
        float nw = w[idx] * decay - lr * mhat / (std::sqrt(vhat) + eps);
        w[idx] = std::clamp(nw, -clamp_lim, clamp_lim);
    }
#endif
}

EvalMetrics evaluate_float_split(const FloatNnue& net,
                                 const std::vector<TrainSample>& samples,
                                 const std::vector<uint32_t>& indices,
                                 ParallelPool& pool) {
    const int n_t = pool.size();
    std::vector<EvalMetrics> partial(static_cast<size_t>(n_t));
    const size_t total = indices.size();

    pool.run([&](int tid) {
        size_t lo = (total * static_cast<size_t>(tid)) / static_cast<size_t>(n_t);
        size_t hi = (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_t);
        EvalMetrics m;
        for (size_t k = lo; k < hi; ++k) {
            const TrainSample& s = samples[indices[k]];
            float logit = forward_float_only(net, s);
            double p = static_cast<double>(fast_sigmoid(logit));
            double sf_wdl = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(s.eval_stm_cp) / static_cast<double>(EVAL_SCALE), -20.0, 20.0)));
            m.bce += stable_bce(static_cast<double>(logit), static_cast<double>(s.target));
            double d = p - static_cast<double>(s.target);
            m.mse += d * d;
            double de = p - sf_wdl;
            m.eval_mse += de * de;
            double pred_cp = static_cast<double>(logit) * static_cast<double>(EVAL_SCALE);
            double dcp = pred_cp - static_cast<double>(s.eval_stm_cp);
            m.rmse_cp += dcp * dcp;
            m.mean_abs_pred += std::abs(pred_cp);
            m.mean_abs_sf += std::abs(static_cast<double>(s.eval_stm_cp));
            ++m.count;
        }
        partial[static_cast<size_t>(tid)] = m;
    });

    EvalMetrics out;
    for (const auto& pm : partial) {
        out.bce += pm.bce;
        out.mse += pm.mse;
        out.eval_mse += pm.eval_mse;
        out.rmse_cp += pm.rmse_cp;
        out.mean_abs_pred += pm.mean_abs_pred;
        out.mean_abs_sf += pm.mean_abs_sf;
        out.count += pm.count;
    }
    if (out.count > 0) {
        double inv = 1.0 / static_cast<double>(out.count);
        out.bce *= inv;
        out.mse *= inv;
        out.eval_mse *= inv;
        out.rmse_cp = std::sqrt(out.rmse_cp * inv);
        out.mean_abs_pred *= inv;
        out.mean_abs_sf *= inv;
    }
    return out;
}

// =========================================================================
// Exact .vnnue v1 Quantizer, Atomic Writer & Parity Verifier
// =========================================================================
void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_i16_le(uint8_t* p, int16_t v) {
    uint16_t u = static_cast<uint16_t>(v);
    p[0] = static_cast<uint8_t>(u & 0xFFu);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
}

bool export_vnnue_atomic(const FloatNnue& net, const std::string& out_path, std::string* err_out = nullptr) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(out_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
        if (ec) {
            if (err_out) *err_out = "failed to create parent directory: " + ec.message();
            return false;
        }
    }

    std::vector<uint8_t> buf(nnue::FILE_BYTES_V1_32, 0);
    std::memcpy(buf.data(), nnue::FORMAT_MAGIC, 8);
    write_u32_le(buf.data() + 8,  nnue::FORMAT_VERSION);
    write_u32_le(buf.data() + 12, INPUT_SIZE);
    write_u32_le(buf.data() + 16, HIDDEN_SIZE);
    write_u32_le(buf.data() + 20, QA);
    write_u32_le(buf.data() + 24, QB);
    write_u32_le(buf.data() + 28, EVAL_SCALE);

    uint8_t* ptr = buf.data() + nnue::HEADER_BYTES_32;

    for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; ++i) {
        double v = std::clamp(static_cast<double>(net.ft_w[i]), -static_cast<double>(FT_FLOAT_CLAMP), static_cast<double>(FT_FLOAT_CLAMP));
        int q = static_cast<int>(std::llround(v * QA));
        q = std::clamp(q, -32767, 32767);
        write_i16_le(ptr, static_cast<int16_t>(q));
        ptr += 2;
    }

    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        double v = std::clamp(static_cast<double>(net.ft_b[i]), -static_cast<double>(FT_FLOAT_CLAMP), static_cast<double>(FT_FLOAT_CLAMP));
        int q = static_cast<int>(std::llround(v * QA));
        q = std::clamp(q, -32767, 32767);
        write_i16_le(ptr, static_cast<int16_t>(q));
        ptr += 2;
    }

    for (int side = 0; side < 2; ++side) {
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            double v = std::clamp(static_cast<double>(net.out_w[side][i]), -static_cast<double>(OUT_W_FLOAT_CLAMP), static_cast<double>(OUT_W_FLOAT_CLAMP));
            int q = static_cast<int>(std::llround(v * QB));
            q = std::clamp(q, -OUT_W_INT_MAX, OUT_W_INT_MAX);
            write_i16_le(ptr, static_cast<int16_t>(q));
            ptr += 2;
        }
    }

    double ob = std::clamp(static_cast<double>(net.out_b), -static_cast<double>(OUT_B_FLOAT_CLAMP), static_cast<double>(OUT_B_FLOAT_CLAMP));
    int ob_q = static_cast<int>(std::llround(ob * QA * QB));
    ob_q = std::clamp(ob_q, -OUT_B_INT_MAX, OUT_B_INT_MAX);
    write_i16_le(ptr, static_cast<int16_t>(ob_q));
    ptr += 2;

    if (static_cast<size_t>(ptr - buf.data()) != nnue::FILE_BYTES_V1_32) {
        if (err_out) *err_out = "internal serialization size mismatch";
        return false;
    }

    std::string tmp_path = out_path + ".tmp";
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            if (err_out) *err_out = "cannot open temp file: " + tmp_path;
            return false;
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        out.flush();
        if (!out) {
            if (err_out) *err_out = "failed writing temp file: " + tmp_path;
            return false;
        }
    }

    fs::rename(tmp_path, out_path, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        if (err_out) *err_out = "atomic rename failed: " + ec.message();
        return false;
    }
    return true;
}

void dequantize_weights_to_float(const nnue::NnueWeights& qw, FloatNnue& fn) {
    constexpr float inv_qa = 1.0f / static_cast<float>(QA);
    constexpr float inv_qb = 1.0f / static_cast<float>(QB);
    constexpr float inv_qaqb = 1.0f / static_cast<float>(QA * QB);
    for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; ++i) {
        fn.ft_w[i] = static_cast<float>(qw.ft_weights[i]) * inv_qa;
    }
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        fn.ft_b[i] = static_cast<float>(qw.ft_biases[i]) * inv_qa;
    }
    for (int side = 0; side < 2; ++side) {
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            fn.out_w[side][i] = static_cast<float>(qw.out_weights[side][i]) * inv_qb;
        }
    }
    fn.out_b = static_cast<float>(qw.out_bias) * inv_qaqb;
}

// Compute quantized int16 accumulator directly from TrainSample features
void refresh_sample_int16(const nnue::NnueWeights& qw, const TrainSample& s, nnue::NnueAccumulator& acc) {
    Color stm = static_cast<Color>(s.stm);
    Color opp = ~stm;
    std::memcpy(acc.values[stm], qw.ft_biases, HIDDEN_SIZE * sizeof(int16_t));
    std::memcpy(acc.values[opp], qw.ft_biases, HIDDEN_SIZE * sizeof(int16_t));

    for (int k = 0; k < s.count; ++k) {
        const int16_t* wu = qw.ft_row(s.stm_feats[k]);
        const int16_t* wt = qw.ft_row(s.opp_feats[k]);
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            acc.values[stm][i] = static_cast<int16_t>(acc.values[stm][i] + wu[i]);
            acc.values[opp][i] = static_cast<int16_t>(acc.values[opp][i] + wt[i]);
        }
    }
}

struct ParitySummary {
    bool passed = false;
    int checked = 0;
    int max_float_int_diff = 0;
    double mean_float_int_diff = 0.0;
    int max_simd_scalar_diff = 0;
    int over_5cp = 0;
};

ParitySummary verify_float_vs_quantized(const FloatNnue& fnet,
                                        const nnue::NnueWeights& qw,
                                        const std::vector<TrainSample>& samples,
                                        const std::vector<uint32_t>& indices,
                                        int limit) {
    ParitySummary rep;
    int n = std::min<int>(limit, static_cast<int>(indices.size()));
    double sum_diff = 0.0;
    nnue::NnueAccumulator acc{};

    for (int k = 0; k < n; ++k) {
        const TrainSample& s = samples[indices[static_cast<size_t>(k)]];
        float logit = forward_float_only(fnet, s);
        int float_cp = static_cast<int>(std::lround(static_cast<double>(logit) * static_cast<double>(EVAL_SCALE)));

        refresh_sample_int16(qw, s, acc);
        int simd_cp = nnue::evaluate(qw, acc, static_cast<Color>(s.stm));
        int scalar_cp = nnue::evaluate_scalar(qw, acc, static_cast<Color>(s.stm));

        int ss_diff = std::abs(simd_cp - scalar_cp);
        if (ss_diff > rep.max_simd_scalar_diff) rep.max_simd_scalar_diff = ss_diff;

        int fi_diff = std::abs(float_cp - simd_cp);
        if (fi_diff > rep.max_float_int_diff) rep.max_float_int_diff = fi_diff;
        if (fi_diff > 5) ++rep.over_5cp;
        sum_diff += static_cast<double>(fi_diff);
        ++rep.checked;
    }

    rep.mean_float_int_diff = rep.checked > 0 ? (sum_diff / static_cast<double>(rep.checked)) : 0.0;
    rep.passed = (rep.checked > 0 && rep.max_simd_scalar_diff == 0 &&
                  rep.max_float_int_diff <= 10 && rep.mean_float_int_diff < 1.5);
    return rep;
}

EvalMetrics evaluate_quantized_split(const nnue::NnueWeights& qw,
                                     const std::vector<TrainSample>& samples,
                                     const std::vector<uint32_t>& indices,
                                     ParallelPool& pool) {
    const int n_t = pool.size();
    std::vector<EvalMetrics> partial(static_cast<size_t>(n_t));
    const size_t total = indices.size();

    pool.run([&](int tid) {
        size_t lo = (total * static_cast<size_t>(tid)) / static_cast<size_t>(n_t);
        size_t hi = (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_t);
        EvalMetrics m;
        nnue::NnueAccumulator acc{};
        for (size_t k = lo; k < hi; ++k) {
            const TrainSample& s = samples[indices[k]];
            refresh_sample_int16(qw, s, acc);
            int q_cp = nnue::evaluate(qw, acc, static_cast<Color>(s.stm));
            double logit = static_cast<double>(q_cp) / static_cast<double>(EVAL_SCALE);
            double p = 1.0 / (1.0 + std::exp(-std::clamp(logit, -20.0, 20.0)));
            double sf_wdl = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(s.eval_stm_cp) / static_cast<double>(EVAL_SCALE), -20.0, 20.0)));
            m.bce += stable_bce(logit, static_cast<double>(s.target));
            double d = p - static_cast<double>(s.target);
            m.mse += d * d;
            double de = p - sf_wdl;
            m.eval_mse += de * de;
            double dcp = static_cast<double>(q_cp) - static_cast<double>(s.eval_stm_cp);
            m.rmse_cp += dcp * dcp;
            m.mean_abs_pred += std::abs(static_cast<double>(q_cp));
            m.mean_abs_sf += std::abs(static_cast<double>(s.eval_stm_cp));
            ++m.count;
        }
        partial[static_cast<size_t>(tid)] = m;
    });

    EvalMetrics out;
    for (const auto& pm : partial) {
        out.bce += pm.bce;
        out.mse += pm.mse;
        out.eval_mse += pm.eval_mse;
        out.rmse_cp += pm.rmse_cp;
        out.mean_abs_pred += pm.mean_abs_pred;
        out.mean_abs_sf += pm.mean_abs_sf;
        out.count += pm.count;
    }
    if (out.count > 0) {
        double inv = 1.0 / static_cast<double>(out.count);
        out.bce *= inv;
        out.mse *= inv;
        out.eval_mse *= inv;
        out.rmse_cp = std::sqrt(out.rmse_cp * inv);
        out.mean_abs_pred *= inv;
        out.mean_abs_sf *= inv;
    }
    return out;
}

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

bool load_dataset(const std::string& pgn_gz_path,
                  const std::string& pgn_path,
                  const std::string& vbin_path,
                  int min_ply,
                  int max_abs_cp,
                  int max_per_game,
                  size_t max_samples,
                  double eval_blend,
                  bool skip_see_filter,
                  bool measure_classical_val,
                  bool mirror_aug,
                  double imbalance_aug,
                  std::vector<TrainSample>& samples,
                  std::vector<std::string>* parity_fens,
                  size_t max_parity_fens,
                  LoadStats& stats) {
    if (!vbin_path.empty()) {
        return load_from_vbin(vbin_path, max_samples, eval_blend, samples, stats);
    }
    if (!pgn_gz_path.empty()) {
        std::string cmd = "gzip -dc " + shell_quote(pgn_gz_path);
        FILE* fp = popen(cmd.c_str(), "r");
        if (!fp) return false;
        bool ok = load_from_pgn_stream(fp, min_ply, max_abs_cp, max_per_game, max_samples,
                                       eval_blend, skip_see_filter, measure_classical_val, mirror_aug, imbalance_aug,
                                       samples, parity_fens, max_parity_fens, stats);
        pclose(fp);
        return ok;
    }
    if (!pgn_path.empty()) {
        FILE* fp = std::fopen(pgn_path.c_str(), "r");
        if (!fp) return false;
        bool ok = load_from_pgn_stream(fp, min_ply, max_abs_cp, max_per_game, max_samples,
                                       eval_blend, skip_see_filter, measure_classical_val, mirror_aug, imbalance_aug,
                                       samples, parity_fens, max_parity_fens, stats);
        std::fclose(fp);
        return ok;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    bb::init();
    zobrist::init();

    std::string pgn_gz_path;
    std::string pgn_path;
    std::string vbin_path;
    std::string out_path = "/home/marvijo/data/vijo_nets/vijo-neo-v1.vnnue";
    std::string out_json;
    std::string verify_net_path;

    int epochs = 30;
    int batch_size = 1024;
    int threads = 2;
    int min_ply = 8;
    int max_abs_cp = 2500;
    int max_per_game = 0;
    size_t max_samples = 0;
    int verify_parity = 0;
    uint64_t seed = 42;
    float lr = 0.0025f;
    float weight_decay = 1e-4f;
    double eval_blend = 0.85;
    bool use_mse_loss = false;
    bool skip_see_filter = false;
    bool measure_classical = true;
    bool mirror_aug = true;
    double imbalance_aug = 0.30;
    bool use_qat = true;
    int eval_every = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (arg == "--pgn-gz") pgn_gz_path = next();
        else if (arg == "--pgn") pgn_path = next();
        else if (arg == "--vbin") vbin_path = next();
        else if (arg == "--out") out_path = next();
        else if (arg == "--out-json") out_json = next();
        else if (arg == "--net") verify_net_path = next();
        else if (arg == "--epochs") epochs = std::stoi(next());
        else if (arg == "--batch-size") batch_size = std::max(32, std::stoi(next()));
        else if (arg == "-t" || arg == "--threads") threads = std::clamp(std::stoi(next()), 1, 4);
        else if (arg == "--min-ply") min_ply = std::max(0, std::stoi(next()));
        else if (arg == "--max-abs-cp") max_abs_cp = std::max(100, std::stoi(next()));
        else if (arg == "--max-per-game") max_per_game = std::max(0, std::stoi(next()));
        else if (arg == "--max-samples") max_samples = static_cast<size_t>(std::stoull(next()));
        else if (arg == "--lr") lr = std::stof(next());
        else if (arg == "--weight-decay") weight_decay = std::stof(next());
        else if (arg == "--eval-blend") eval_blend = std::clamp(std::stod(next()), 0.0, 1.0);
        else if (arg == "--loss") {
            std::string lm = next();
            use_mse_loss = (lm == "mse");
        }
        else if (arg == "--seed") seed = static_cast<uint64_t>(std::stoull(next()));
        else if (arg == "--skip-see-filter") skip_see_filter = true;
        else if (arg == "--no-classical-val") measure_classical = false;
        else if (arg == "--no-mirror-aug") mirror_aug = false;
        else if (arg == "--imbalance-aug") imbalance_aug = std::clamp(std::stod(next()), 0.0, 1.0);
        else if (arg == "--no-qat") use_qat = false;
        else if (arg == "--eval-every") eval_every = std::max(1, std::stoi(next()));
        else if (arg == "--verify-parity") verify_parity = std::stoi(next());
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: nnue_train_cpu (--pgn-gz <file> | --pgn <file> | --vbin <file>) [options]\n"
                      << "  --out <path>          Output .vnnue path (default: /home/marvijo/data/vijo_nets/vijo-neo-v1.vnnue)\n"
                      << "  --out-json <path>     Optional training summary JSON path\n"
                      << "  --epochs <N>          Training epochs (default: 30)\n"
                      << "  --batch-size <N>      Mini-batch size (default: 1024)\n"
                      << "  -t, --threads <N>     Worker threads (default: 2)\n"
                      << "  --lr <F>              Peak AdamW learning rate (default: 0.0025)\n"
                      << "  --weight-decay <F>    AdamW weight decay (default: 1e-4)\n"
                      << "  --eval-blend <F>      Blend eval WDL vs game result (default: 0.85)\n"
                      << "  --loss bce|mse        WDL loss function (default: bce)\n"
                      << "  --min-ply <N>         Minimum game ply (default: 8)\n"
                      << "  --max-abs-cp <N>      Max abs eval cp (default: 2500)\n"
                      << "  --max-per-game <N>    Max positions per game (0=all)\n"
                      << "  --max-samples <N>     Cap total samples loaded (0=all)\n"
                      << "  --verify-parity <N>   Standalone quantized parity check on N positions (requires --net)\n";
            return 0;
        }
    }

    // Standalone quantized parity verification mode
    if (verify_parity > 0) {
        std::string net_file = verify_net_path.empty() ? out_path : verify_net_path;
        std::string err;
        auto qw = nnue::load_weights(net_file, &err);
        if (!qw) {
            std::cerr << "PARITY FAIL: cannot load " << net_file << " (" << err << ")\n";
            return 1;
        }

        auto fnet = std::make_unique<FloatNnue>();
        dequantize_weights_to_float(*qw, *fnet);

        std::vector<TrainSample> psamples;
        LoadStats lstats;
        if (!pgn_gz_path.empty() || !pgn_path.empty() || !vbin_path.empty()) {
            size_t cap = static_cast<size_t>(std::max(verify_parity * 2, 4000));
            load_dataset(pgn_gz_path, pgn_path, vbin_path, min_ply, max_abs_cp, 0, cap,
                         eval_blend, skip_see_filter, false, false, 0.0, psamples, nullptr, 0, lstats);
        } else {
            // Generate deterministic varied positions via legal random walks
            static const char* SEEDS[] = {
                Position::STARTPOS_FEN,
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"
            };
            std::mt19937_64 rng(seed);
            int idx = 0;
            while (static_cast<int>(psamples.size()) < verify_parity) {
                Position pos;
                pos.set_fen(SEEDS[idx++ % 5]);
                for (int step = 0; step < 60 && static_cast<int>(psamples.size()) < verify_parity; ++step) {
                    TrainSample s;
                    extract_nnue_sample(pos, 0, 0.5f, 1.0, true, s);
                    psamples.push_back(s);
                    MoveList list;
                    movegen::generate_legal(pos, list);
                    if (list.count == 0) break;
                    pos.make_move(list.moves[rng() % static_cast<uint64_t>(list.count)]);
                }
            }
        }

        std::vector<uint32_t> idxs(psamples.size());
        std::iota(idxs.begin(), idxs.end(), 0u);
        ParitySummary psum = verify_float_vs_quantized(*fnet, *qw, psamples, idxs, verify_parity);

        // Also run full incremental accumulator + SIMD vs scalar parity check on the loaded net
        nnue::ParityReport inc_rep = nnue::run_parity_check(qw, 10000);

        std::cout << "PARITY_CHECK net=" << net_file
                  << " backend=" << nnue::simd_backend_name()
                  << " checked=" << psum.checked
                  << " max_diff_cp=" << psum.max_float_int_diff
                  << " mean_diff_cp=" << std::fixed << std::setprecision(4) << psum.mean_float_int_diff
                  << " simd_vs_scalar_max=" << psum.max_simd_scalar_diff
                  << " inc_plies=" << inc_rep.plies_checked
                  << " inc_max_acc_diff=" << inc_rep.max_acc_diff
                  << " inc_max_cp_diff=" << inc_rep.max_cp_diff
                  << " status=" << ((psum.passed && inc_rep.passed) ? "PASS" : "FAIL")
                  << "\n";
        return (psum.passed && inc_rep.passed) ? 0 : 2;
    }

    if (pgn_gz_path.empty() && pgn_path.empty() && vbin_path.empty()) {
        std::cerr << "Error: specify one of --pgn-gz, --pgn, or --vbin\n";
        return 1;
    }

    auto t_start = std::chrono::steady_clock::now();
    std::vector<TrainSample> samples;
    samples.reserve(max_samples > 0 ? max_samples : 1100000);
    LoadStats lstats;

    std::cout << "[nnue_train_cpu] Loading dataset (simd=" << nnue::simd_backend_name()
              << ", threads=" << threads
              << ", arch=(768->512)x2->1 SCReLU, eval_blend=" << eval_blend
              << ", loss=" << (use_mse_loss ? "mse" : "bce") << ")...\n" << std::flush;

    if (!load_dataset(pgn_gz_path, pgn_path, vbin_path, min_ply, max_abs_cp, max_per_game,
                      max_samples, eval_blend, skip_see_filter, measure_classical, mirror_aug, imbalance_aug,
                      samples, nullptr, 0, lstats)) {
        std::cerr << "Error: failed to load any training samples\n";
        return 1;
    }

    auto t_loaded = std::chrono::steady_clock::now();
    double load_sec = std::chrono::duration<double>(t_loaded - t_start).count();

    std::cout << "[nnue_train_cpu] Loaded " << samples.size() << " quiet positions in "
              << std::fixed << std::setprecision(2) << load_sec << "s"
              << " (games=" << lstats.games_used << "/" << lstats.games_total
              << ", eval_plies=" << lstats.eval_plies_seen
              << ", see_filtered=" << lstats.skipped_see
              << ", train=" << lstats.train_count
              << ", val=" << lstats.val_count << ")\n" << std::flush;

    if (lstats.classical_val.count > 0) {
        std::cout << std::fixed << std::setprecision(6)
                  << "[nnue_train_cpu] Classical eval.cpp baseline on held-out val (" << lstats.classical_val.count << " pos): "
                  << "val_bce=" << lstats.classical_val.bce
                  << " val_mse=" << lstats.classical_val.mse
                  << " eval_mse=" << lstats.classical_val.eval_mse
                  << " val_rmse_cp=" << std::setprecision(1) << lstats.classical_val.rmse_cp
                  << " mean|pred|=" << lstats.classical_val.mean_abs_pred
                  << " mean|sf|=" << lstats.classical_val.mean_abs_sf << "\n" << std::flush;
    }

    if (lstats.train_count < 1000 || lstats.val_count < 100) {
        std::cerr << "Error: insufficient train/val samples\n";
        return 1;
    }

    std::vector<uint32_t> train_idx;
    std::vector<uint32_t> val_idx;
    train_idx.reserve(lstats.train_count);
    val_idx.reserve(lstats.val_count);
    for (uint32_t i = 0; i < static_cast<uint32_t>(samples.size()); ++i) {
        if (samples[i].is_val) val_idx.push_back(i);
        else train_idx.push_back(i);
    }

    auto net = std::make_unique<FloatNnue>();
    auto qnet = std::make_unique<FloatNnue>();
    auto best_net = std::make_unique<FloatNnue>();
    auto adam = std::make_unique<AdamState>();
    net->init_random(seed);
    adam->zero();

    std::vector<std::unique_ptr<GradAccum>> tgrads;
    for (int t = 0; t < threads; ++t) {
        tgrads.push_back(std::make_unique<GradAccum>());
    }
    std::vector<const float*> g_ftw_ptrs(static_cast<size_t>(threads));
    std::vector<const float*> g_ftb_ptrs(static_cast<size_t>(threads));
    std::vector<const float*> g_ow0_ptrs(static_cast<size_t>(threads));
    std::vector<const float*> g_ow1_ptrs(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        g_ftw_ptrs[static_cast<size_t>(t)] = tgrads[static_cast<size_t>(t)]->d_ft_w;
        g_ftb_ptrs[static_cast<size_t>(t)] = tgrads[static_cast<size_t>(t)]->d_ft_b;
        g_ow0_ptrs[static_cast<size_t>(t)] = tgrads[static_cast<size_t>(t)]->d_out_w[0];
        g_ow1_ptrs[static_cast<size_t>(t)] = tgrads[static_cast<size_t>(t)]->d_out_w[1];
    }

    ParallelPool pool(threads);

    EvalMetrics init_val = evaluate_float_split(*net, samples, val_idx, pool);
    double best_val_metric = use_mse_loss ? init_val.mse : init_val.bce;
    int best_epoch = 0;
    std::memcpy(best_net.get(), net.get(), sizeof(FloatNnue));

    std::cout << std::fixed << std::setprecision(6)
              << "[nnue_train_cpu] Init | val_bce=" << init_val.bce
              << " val_mse=" << init_val.mse
              << " eval_mse=" << init_val.eval_mse
              << " val_rmse_cp=" << std::setprecision(1) << init_val.rmse_cp << "\n" << std::flush;

    std::mt19937_64 shuffle_rng(seed + 101);
    const size_t n_train = train_idx.size();
    const size_t steps_per_epoch = (n_train + static_cast<size_t>(batch_size) - 1) / static_cast<size_t>(batch_size);
    const size_t total_steps = static_cast<size_t>(epochs) * steps_per_epoch;
    const size_t warmup_steps = std::min<size_t>(steps_per_epoch / 2, 250);
    const float lr_min = lr * 0.02f;

    constexpr float BETA1 = 0.9f;
    constexpr float BETA2 = 0.999f;
    constexpr float EPS   = 1e-8f;
    size_t global_step = 0;

    auto t_train_start = std::chrono::steady_clock::now();

    for (int ep = 1; ep <= epochs; ++ep) {
        auto t_ep0 = std::chrono::steady_clock::now();
        std::shuffle(train_idx.begin(), train_idx.end(), shuffle_rng);

        double train_loss_sum = 0.0;
        std::vector<double> t_loss(static_cast<size_t>(threads), 0.0);

        for (size_t b_start = 0; b_start < n_train; b_start += static_cast<size_t>(batch_size)) {
            const size_t b_end = std::min(b_start + static_cast<size_t>(batch_size), n_train);
            const size_t b_len = b_end - b_start;
            ++global_step;

            // Compute learning rate (linear warmup -> cosine annealing)
            float lr_now = lr;
            if (warmup_steps > 0 && global_step <= warmup_steps) {
                lr_now = lr * static_cast<float>(global_step) / static_cast<float>(warmup_steps);
            } else {
                double prog = static_cast<double>(global_step - warmup_steps) /
                              static_cast<double>(std::max<size_t>(1, total_steps - warmup_steps));
                prog = std::clamp(prog, 0.0, 1.0);
                lr_now = lr_min + 0.5f * (lr - lr_min) * static_cast<float>(1.0 + std::cos(PI_VAL * prog));
            }

            // Straight-Through QAT: forward/backward uses exact quantization-grid weights
            const FloatNnue* fwd_net = net.get();
            if (use_qat) {
                bool quant_ft = (ep * 2 >= epochs);
                net->quantize_shadow(*qnet, quant_ft);
                fwd_net = qnet.get();
            }

            // Parallel sparse forward + backward
            pool.run([&](int tid) {
                auto& g = *tgrads[static_cast<size_t>(tid)];
                g.zero();
                size_t lo = b_start + (b_len * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
                size_t hi = b_start + (b_len * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
                double local_loss = 0.0;
                for (size_t k = lo; k < hi; ++k) {
                    local_loss += forward_backward_sample(*fwd_net, samples[train_idx[k]], use_mse_loss, g);
                }
                t_loss[static_cast<size_t>(tid)] = local_loss;
            });

            for (int t = 0; t < threads; ++t) train_loss_sum += t_loss[static_cast<size_t>(t)];

            // Parallel AVX2 AdamW update
            const float inv_bs = 1.0f / static_cast<float>(b_len);
            const float inv_b1_corr = 1.0f / (1.0f - std::pow(BETA1, static_cast<float>(global_step)));
            const float inv_b2_corr = 1.0f / (1.0f - std::pow(BETA2, static_cast<float>(global_step)));

            constexpr size_t FT_TOTAL = static_cast<size_t>(INPUT_SIZE) * HIDDEN_SIZE;
            pool.run([&](int tid) {
                size_t lo = (FT_TOTAL * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
                size_t hi = (FT_TOTAL * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
                // Keep 8-float alignment for AVX2
                lo &= ~size_t(7);
                if (tid + 1 < threads) hi &= ~size_t(7);
                adamw_update_slice(net->ft_w, adam->m_ft_w, adam->v_ft_w, g_ftw_ptrs,
                                   lo, hi - lo, inv_bs, lr_now, weight_decay,
                                   BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, FT_FLOAT_CLAMP);
            });

            // Small parameter updates on main thread (512 + 1024 + 1 floats)
            adamw_update_slice(net->ft_b, adam->m_ft_b, adam->v_ft_b, g_ftb_ptrs,
                               0, HIDDEN_SIZE, inv_bs, lr_now, 0.0f,
                               BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, FT_FLOAT_CLAMP);
            adamw_update_slice(net->out_w[0], adam->m_out_w[0], adam->v_out_w[0], g_ow0_ptrs,
                               0, HIDDEN_SIZE, inv_bs, lr_now, weight_decay,
                               BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, OUT_W_FLOAT_CLAMP);
            adamw_update_slice(net->out_w[1], adam->m_out_w[1], adam->v_out_w[1], g_ow1_ptrs,
                               0, HIDDEN_SIZE, inv_bs, lr_now, weight_decay,
                               BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, OUT_W_FLOAT_CLAMP);

            float g_ob = 0.0f;
            for (int t = 0; t < threads; ++t) g_ob += tgrads[static_cast<size_t>(t)]->d_out_b;
            g_ob *= inv_bs;
            adam->m_out_b = BETA1 * adam->m_out_b + (1.0f - BETA1) * g_ob;
            adam->v_out_b = BETA2 * adam->v_out_b + (1.0f - BETA2) * g_ob * g_ob;
            float mhat_ob = adam->m_out_b * inv_b1_corr;
            float vhat_ob = adam->v_out_b * inv_b2_corr;
            net->out_b = std::clamp(net->out_b - lr_now * mhat_ob / (std::sqrt(vhat_ob) + EPS),
                                    -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
        }

        auto t_ep1 = std::chrono::steady_clock::now();
        double ep_sec = std::chrono::duration<double>(t_ep1 - t_ep0).count();
        double pos_per_sec = static_cast<double>(n_train) / std::max(1e-6, ep_sec);
        double train_loss = train_loss_sum / static_cast<double>(n_train);

        if (ep % eval_every == 0 || ep == epochs) {
            // Evaluate exact quantized-grid forward pass so best checkpoint picks best exported .vnnue
            net->quantize_shadow(*qnet, true);
            EvalMetrics vm = evaluate_float_split(*qnet, samples, val_idx, pool);
            double metric = use_mse_loss ? vm.mse : vm.bce;
            bool is_best = metric < best_val_metric;
            if (is_best) {
                best_val_metric = metric;
                best_epoch = ep;
                std::memcpy(best_net.get(), qnet.get(), sizeof(FloatNnue));
            }
            std::cout << "Epoch " << std::setw(2) << ep << "/" << epochs
                      << " | train_loss=" << std::fixed << std::setprecision(6) << train_loss
                      << " | val_bce=" << vm.bce
                      << " val_mse=" << vm.mse
                      << " eval_mse=" << vm.eval_mse
                      << " val_rmse_cp=" << std::setprecision(1) << vm.rmse_cp
                      << " | " << std::setprecision(0) << pos_per_sec << " pos/s ("
                      << std::setprecision(1) << ep_sec << "s)"
                      << (is_best ? " *" : "") << "\n" << std::flush;
        }
    }

    auto t_train_end = std::chrono::steady_clock::now();
    double train_sec = std::chrono::duration<double>(t_train_end - t_train_start).count();

    // Atomic export of best checkpoint
    best_net->clamp_weights();
    std::string export_err;
    if (!export_vnnue_atomic(*best_net, out_path, &export_err)) {
        std::cerr << "Error exporting .vnnue: " << export_err << "\n";
        return 1;
    }

    // Reload exported .vnnue and verify exact quantized parity + full quantized val metrics
    std::string load_err;
    auto qw = nnue::load_weights(out_path, &load_err);
    if (!qw) {
        std::cerr << "Error reloading exported .vnnue: " << load_err << "\n";
        return 1;
    }

    ParitySummary psum = verify_float_vs_quantized(*best_net, *qw, samples, val_idx, 2000);
    EvalMetrics q_val = evaluate_quantized_split(*qw, samples, val_idx, pool);
    nnue::ParityReport inc_rep = nnue::run_parity_check(qw, 10000);

    std::cout << "\n=== FINAL TRAINED NNUE v1 (" << out_path << ") ===\n"
              << "Best epoch      : " << best_epoch << "/" << epochs << " (train_sec="
              << std::fixed << std::setprecision(1) << train_sec << "s)\n"
              << std::setprecision(6)
              << "Quantized Val   : val_bce=" << q_val.bce
              << " | val_mse=" << q_val.mse
              << " | eval_mse=" << q_val.eval_mse
              << " | val_rmse_cp=" << std::setprecision(1) << q_val.rmse_cp
              << " | mean|pred|=" << q_val.mean_abs_pred
              << " mean|sf|=" << q_val.mean_abs_sf << "\n";
    if (lstats.classical_val.count > 0) {
        std::cout << std::setprecision(6)
                  << "Classical v0.13 : val_bce=" << lstats.classical_val.bce
                  << " | val_mse=" << lstats.classical_val.mse
                  << " | eval_mse=" << lstats.classical_val.eval_mse
                  << " | val_rmse_cp=" << std::setprecision(1) << lstats.classical_val.rmse_cp << "\n"
                  << std::setprecision(6)
                  << "Delta (NNUE-Cl) : val_bce=" << std::showpos << (q_val.bce - lstats.classical_val.bce)
                  << " | val_mse=" << (q_val.mse - lstats.classical_val.mse)
                  << " | val_rmse_cp=" << std::setprecision(1) << (q_val.rmse_cp - lstats.classical_val.rmse_cp)
                  << std::noshowpos << "\n";
    }
    std::cout << "Parity (2000)   : max_diff=" << psum.max_float_int_diff << " cp"
              << " | mean_diff=" << std::setprecision(4) << psum.mean_float_int_diff << " cp"
              << " | simd_vs_scalar=" << psum.max_simd_scalar_diff
              << " | inc_10k_plies=" << (inc_rep.passed ? "PASS" : "FAIL")
              << " | status=" << ((psum.passed && inc_rep.passed) ? "PASS" : "FAIL") << "\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        if (jf) {
            jf << std::fixed << std::setprecision(6)
               << "{\n"
               << "  \"out_path\": \"" << out_path << "\",\n"
               << "  \"file_bytes\": " << nnue::FILE_BYTES_V1_32 << ",\n"
               << "  \"simd\": \"" << nnue::simd_backend_name() << "\",\n"
               << "  \"total_samples\": " << samples.size() << ",\n"
               << "  \"train_samples\": " << train_idx.size() << ",\n"
               << "  \"val_samples\": " << val_idx.size() << ",\n"
               << "  \"see_filtered\": " << lstats.skipped_see << ",\n"
               << "  \"epochs\": " << epochs << ",\n"
               << "  \"best_epoch\": " << best_epoch << ",\n"
               << "  \"batch_size\": " << batch_size << ",\n"
               << "  \"lr\": " << lr << ",\n"
               << "  \"eval_blend\": " << eval_blend << ",\n"
               << "  \"train_seconds\": " << std::setprecision(2) << train_sec << ",\n"
               << std::setprecision(6)
               << "  \"classical_val_bce\": " << lstats.classical_val.bce << ",\n"
               << "  \"classical_val_mse\": " << lstats.classical_val.mse << ",\n"
               << "  \"classical_val_rmse_cp\": " << std::setprecision(2) << lstats.classical_val.rmse_cp << ",\n"
               << std::setprecision(6)
               << "  \"quantized_val_bce\": " << q_val.bce << ",\n"
               << "  \"quantized_val_mse\": " << q_val.mse << ",\n"
               << "  \"quantized_eval_mse\": " << q_val.eval_mse << ",\n"
               << "  \"quantized_val_rmse_cp\": " << std::setprecision(2) << q_val.rmse_cp << ",\n"
               << "  \"parity_checked\": " << psum.checked << ",\n"
               << "  \"parity_max_diff_cp\": " << psum.max_float_int_diff << ",\n"
               << "  \"parity_mean_diff_cp\": " << std::setprecision(4) << psum.mean_float_int_diff << ",\n"
               << "  \"parity_simd_vs_scalar\": " << psum.max_simd_scalar_diff << ",\n"
               << "  \"parity_passed\": " << ((psum.passed && inc_rep.passed) ? "true" : "false") << "\n"
               << "}\n";
        }
    }

    return (psum.passed && inc_rep.passed) ? 0 : 2;
}
