// Pure C++20 AVX2 Sparse NNUE v2/v3-KB-Residual CPU Trainer + In-Memory Datagen for uci-vijo-neo (v0.19.0)
//
// .vnnue v2/v3 architectures:
//   v2/v2-res: Perspective HalfKP-768: (768 -> 128|256)x2 -> 8 piece-count output buckets, SCReLU
//   v3-kb:     Mirrored 4/8-King-Bucket: (K*768 -> 256)x2 -> 8 piece-count output buckets, SCReLU (magic "VNNUE03\0")
//   QA = 255, QB = 64, EVAL_SCALE = 400
//
// In-memory hybrid corpus (zero temp disk bloat):
//   1. Quiet GM [%eval] positions streamed from .pgn.gz / .pgn (game-level 10% held-out GM val split)
//   2. Classical depth-3/4 self-play search-tree games (random openings + exploration + held-out SP val split)
//   3. Search-scored synthetic endgames & 1-2 piece material imbalances (strictly quiet-verified)
//
// Usage:
//   nnue_train_cpu --pgn-gz /home/marvijo/data/gm_eval/lichess_DrNykterstein.pgn.gz --out /home/marvijo/data/vijo_nets/vijo-neo-v2.vnnue --epochs 24 --batch-size 2048 --lr 0.004 -t 2
//   nnue_train_cpu --verify-parity 2000 --net /home/marvijo/data/vijo_nets/vijo-neo-v2.vnnue

#include "../src/bitboard.hpp"
#include "../src/eval.hpp"
#include "../src/movegen.hpp"
#include "../src/nnue.hpp"
#include "../src/position.hpp"
#include "../src/search.hpp"
#include "../src/tt.hpp"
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

constexpr int INPUT_SIZE  = nnue::INPUT_SIZE;      // 768
constexpr int HIDDEN_V2   = nnue::HIDDEN_SIZE_V2;  // 256
constexpr int BUCKETS_V2  = nnue::OUT_BUCKETS_V2;  // 8
constexpr int QA          = nnue::QA;              // 255
constexpr int QB          = nnue::QB;              // 64
constexpr int EVAL_SCALE  = nnue::EVAL_SCALE;      // 400

// Quantization-safe float bounds matching nnue.cpp int16 AVX2 invariants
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
enum SampleSplit : uint8_t {
    SPLIT_TRAIN        = 0,
    SPLIT_VAL_GM       = 1,
    SPLIT_VAL_SP       = 2,
    SPLIT_TRAIN_SP     = 3,
    SPLIT_TRAIN_EG     = 4,
    SPLIT_TRAIN_ANCHOR = 5
};

struct TrainSample {
    uint16_t stm_feats[32];
    uint16_t opp_feats[32];
    uint8_t  count = 0;
    uint8_t  split = SPLIT_TRAIN;
    uint8_t  stm = 0;
    uint8_t  bucket = 0;
    int16_t  eval_stm_cp = 0;      // Target STM-POV centipawns
    int16_t  classical_stm_cp = 0; // Precomputed classical eval.cpp STM-POV centipawns
    float    wdl_stm = 0.5f;       // STM-POV result in {0.0, 0.5, 1.0}
    float    target = 0.5f;        // Blended WDL target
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
    double eval_mse = 0.0;
    double rmse_cp = 0.0;
    double mean_abs_pred = 0.0;
    double mean_abs_sf = 0.0;
    double sum_pred = 0.0;
    double sum_pred2 = 0.0;
    size_t count = 0;

    double std_pred() const {
        if (count < 2) return 0.0;
        double mean = sum_pred / static_cast<double>(count);
        double var = std::max(0.0, (sum_pred2 / static_cast<double>(count)) - mean * mean);
        return std::sqrt(var);
    }
};

// =========================================================================
// Lightweight Persistent Thread Pool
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
                         double eval_blend, SampleSplit split, TrainSample& s,
                         bool mirror_files = false, int classical_stm_cp = 0,
                         int king_buckets = 1, bool mirrored = false) {
    Color stm = pos.side_to_move();
    Color opp = ~stm;

    int eval_stm = (stm == WHITE) ? eval_white_cp : -eval_white_cp;
    float wdl_stm = (stm == WHITE) ? res_white : (1.0f - res_white);

    s.count = 0;
    s.split = split;
    s.stm = static_cast<uint8_t>(stm);
    s.eval_stm_cp = static_cast<int16_t>(std::clamp(eval_stm, -15000, 15000));
    s.classical_stm_cp = static_cast<int16_t>(std::clamp(classical_stm_cp, -15000, 15000));
    s.wdl_stm = wdl_stm;
    double sf_wdl = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(eval_stm) / static_cast<double>(EVAL_SCALE), -20.0, 20.0)));
    s.target = static_cast<float>(std::clamp(eval_blend * sf_wdl + (1.0 - eval_blend) * static_cast<double>(wdl_stm), 1e-6, 1.0 - 1e-6));

    Square k_stm = pos.king_sq(stm);
    Square k_opp = pos.king_sq(opp);
    Square mk_stm = mirror_files ? static_cast<Square>(static_cast<int>(k_stm) ^ 7) : k_stm;
    Square mk_opp = mirror_files ? static_cast<Square>(static_cast<int>(k_opp) ^ 7) : k_opp;
    int kb_stm = nnue::king_bucket(stm, mk_stm, king_buckets, mirrored);
    int mir_stm = nnue::king_mirror_mask(stm, mk_stm, mirrored);
    int kb_opp = nnue::king_bucket(opp, mk_opp, king_buckets, mirrored);
    int mir_opp = nnue::king_mirror_mask(opp, mk_opp, mirrored);

    Bitboard occ = pos.pieces();
    while (occ && s.count < 32) {
        Square sq = bb::pop_lsb(occ);
        Piece p = pos.piece_on(sq);
        Square msq = mirror_files ? static_cast<Square>(static_cast<int>(sq) ^ 7) : sq;
        s.stm_feats[s.count] = static_cast<uint16_t>(nnue::feature_index_kb(stm, kb_stm, mir_stm, p, msq));
        s.opp_feats[s.count] = static_cast<uint16_t>(nnue::feature_index_kb(opp, kb_opp, mir_opp, p, msq));
        ++s.count;
    }
    s.bucket = static_cast<uint8_t>(nnue::output_bucket(s.count, BUCKETS_V2));
}

void accumulate_eval_metric(EvalMetrics& m, double pred_cp, int target_cp, float target_wdl) {
    double logit = pred_cp / static_cast<double>(EVAL_SCALE);
    double p = 1.0 / (1.0 + std::exp(-std::clamp(logit, -20.0, 20.0)));
    double sf_wdl = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(target_cp) / static_cast<double>(EVAL_SCALE), -20.0, 20.0)));
    m.bce += stable_bce(logit, static_cast<double>(target_wdl));
    double d = p - static_cast<double>(target_wdl);
    m.mse += d * d;
    double de = p - sf_wdl;
    m.eval_mse += de * de;
    double dcp = pred_cp - static_cast<double>(target_cp);
    m.rmse_cp += dcp * dcp;
    m.mean_abs_pred += std::abs(pred_cp);
    m.mean_abs_sf += std::abs(static_cast<double>(target_cp));
    m.sum_pred += pred_cp;
    m.sum_pred2 += pred_cp * pred_cp;
    ++m.count;
}

void finalize_eval_metric(EvalMetrics& m) {
    if (m.count == 0) return;
    double inv = 1.0 / static_cast<double>(m.count);
    m.bce *= inv;
    m.mse *= inv;
    m.eval_mse *= inv;
    m.rmse_cp = std::sqrt(m.rmse_cp * inv);
    m.mean_abs_pred *= inv;
    m.mean_abs_sf *= inv;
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
    if (pos >= comment.size() || comment[pos] == '#') return false;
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
    size_t train_gm = 0;
    size_t val_gm = 0;
    size_t train_sp = 0;
    size_t val_sp = 0;
    size_t train_eg = 0;
    size_t train_anchor = 0;
    EvalMetrics classical_gm_val;
    EvalMetrics classical_sp_val;
    EvalMetrics compare_gm_val;
    EvalMetrics compare_sp_val;
};

int eval_compare_net_pos(const nnue::NnueWeights& cw, const Position& pos, int cl_cp, nnue::NnueAccumulator& acc) {
    nnue::refresh(cw, pos, acc);
    int raw = nnue::evaluate(cw, acc, pos.side_to_move(), bb::popcount(pos.pieces()));
    if (cw.is_residual()) {
        if (std::abs(cl_cp) >= nnue::residual_lazy_skip_cp(cw)) return cl_cp;
        return cl_cp + nnue::scale_clamp_residual(raw, 0, cw);
    }
    return raw;
}

std::string build_fen_from_board(const std::array<Piece, 64>& board, Color stm) {
    static constexpr char PC_CHAR[16] = {
        '.', 'P', 'N', 'B', 'R', 'Q', 'K', '.',
        '.', 'p', 'n', 'b', 'r', 'q', 'k', '.'
    };
    std::string fen;
    fen.reserve(80);
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board[make_square(f, r)];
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
    fen += (stm == WHITE) ? " w - - 0 1" : " b - - 0 1";
    return fen;
}

bool make_imbalanced_pos(const Position& src, std::mt19937_64& rng, Position& dst) {
    Square sqs[30];
    int n = 0;
    Bitboard occ = src.pieces() ^ src.pieces(KING);
    while (occ && n < 30) {
        sqs[n++] = bb::pop_lsb(occ);
    }
    if (n < 2) return false;

    int drop_cnt = ((rng() % 10ULL) < 3ULL && n >= 4) ? 2 : 1;
    Square drop0 = sqs[rng() % static_cast<uint64_t>(n)];
    Square drop1 = SQ_NONE;
    if (drop_cnt == 2) {
        drop1 = sqs[rng() % static_cast<uint64_t>(n)];
        if (drop1 == drop0) drop1 = SQ_NONE;
    }

    std::array<Piece, 64> board{};
    board.fill(NO_PIECE);
    for (int sq = 0; sq < 64; ++sq) {
        if (sq == drop0 || sq == drop1) continue;
        board[sq] = src.piece_on(static_cast<Square>(sq));
    }

    Color stm = ((rng() & 1ULL) == 0) ? WHITE : BLACK;
    if (!dst.set_fen(build_fen_from_board(board, stm))) return false;
    if (dst.in_check()) return false;
    if (dst.is_square_attacked(dst.king_sq(~stm), stm)) return false;
    return true;
}

bool make_synthetic_endgame_pos(std::mt19937_64& rng, Position& dst) {
    std::array<Piece, 64> board{};
    board.fill(NO_PIECE);
    uint64_t occ = 0ULL;

    auto pick_sq = [&](int min_r, int max_r) -> int {
        for (int tries = 0; tries < 40; ++tries) {
            int r = min_r + static_cast<int>(rng() % static_cast<uint64_t>(max_r - min_r + 1));
            int f = static_cast<int>(rng() & 7ULL);
            int sq = r * 8 + f;
            if (!(occ & (1ULL << sq))) {
                occ |= (1ULL << sq);
                return sq;
            }
        }
        return -1;
    };

    // Place non-adjacent kings
    int wk = pick_sq(0, 7);
    int bk = -1;
    for (int tries = 0; tries < 40; ++tries) {
        int cand = static_cast<int>(rng() & 63ULL);
        if (cand == wk) continue;
        int df = std::abs((cand & 7) - (wk & 7));
        int dr = std::abs((cand >> 3) - (wk >> 3));
        if (df <= 1 && dr <= 1) continue;
        bk = cand;
        occ |= (1ULL << bk);
        break;
    }
    if (wk < 0 || bk < 0) return false;
    board[wk] = W_KING;
    board[bk] = B_KING;

    Color strong = ((rng() & 1ULL) == 0) ? WHITE : BLACK;
    Color weak = ~strong;
    auto place = [&](Color c, PieceType pt) -> bool {
        int min_r = (pt == PAWN) ? 1 : 0;
        int max_r = (pt == PAWN) ? 6 : 7;
        int sq = pick_sq(min_r, max_r);
        if (sq < 0) return false;
        board[sq] = make_piece(c, pt);
        return true;
    };

    int kind = static_cast<int>(rng() % 14ULL);
    switch (kind) {
        case 0: // K+Q vs K (+ optional pawn)
            if (!place(strong, QUEEN)) return false;
            if ((rng() & 3ULL) == 0) place(strong, PAWN);
            break;
        case 1: // K+R vs K (+ optional pawn)
            if (!place(strong, ROOK)) return false;
            if ((rng() & 3ULL) == 0) place(strong, PAWN);
            break;
        case 2: // K+B+N vs K or K+2B vs K
            if (!place(strong, BISHOP)) return false;
            if (!place(strong, (rng() & 1ULL) ? KNIGHT : BISHOP)) return false;
            break;
        case 3: // K+P / K+2P vs K / K+P
            if (!place(strong, PAWN)) return false;
            if ((rng() & 1ULL) == 0) place(strong, PAWN);
            if ((rng() & 1ULL) == 0) place(weak, PAWN);
            break;
        case 4: // K+R+P vs K+R (+ optional extra pawns)
            if (!place(strong, ROOK) || !place(weak, ROOK) || !place(strong, PAWN)) return false;
            if ((rng() & 1ULL) == 0) { place(strong, PAWN); place(weak, PAWN); }
            if ((rng() & 1ULL) == 0) { place(strong, PAWN); place(weak, PAWN); }
            break;
        case 5: // K+Q+P vs K+Q (+ optional pawns)
            if (!place(strong, QUEEN) || !place(weak, QUEEN) || !place(strong, PAWN)) return false;
            if ((rng() & 1ULL) == 0) { place(strong, PAWN); place(weak, PAWN); }
            break;
        case 6: // 2R vs Q (+ 0..3 pawns each)
            if (!place(strong, ROOK) || !place(strong, ROOK) || !place(weak, QUEEN)) return false;
            for (int p = 0; p < static_cast<int>(rng() % 4ULL); ++p) {
                place(strong, PAWN); place(weak, PAWN);
            }
            break;
        case 7: // Q vs R+minor (+ pawns)
            if (!place(strong, QUEEN) || !place(weak, ROOK) || !place(weak, (rng() & 1ULL) ? BISHOP : KNIGHT)) return false;
            for (int p = 0; p < static_cast<int>(rng() % 3ULL); ++p) {
                place(strong, PAWN); place(weak, PAWN);
            }
            break;
        case 8: // R vs minor (+ pawns)
            if (!place(strong, ROOK) || !place(weak, (rng() & 1ULL) ? BISHOP : KNIGHT)) return false;
            for (int p = 0; p < static_cast<int>(1 + (rng() % 3ULL)); ++p) {
                place(strong, PAWN); place(weak, PAWN);
            }
            break;
        case 9: // Minor endgame (B vs B / OCB / B vs N / N vs N + pawns)
            if (!place(strong, (rng() & 1ULL) ? BISHOP : KNIGHT)) return false;
            if (!place(weak, (rng() & 1ULL) ? BISHOP : KNIGHT)) return false;
            for (int p = 0; p < static_cast<int>(1 + (rng() % 4ULL)); ++p) {
                place(strong, PAWN); place(weak, PAWN);
            }
            if ((rng() & 1ULL) == 0) place(strong, PAWN);
            break;
        case 10: // Material up a minor piece in endgame (+ pawns)
            if (!place(strong, (rng() & 1ULL) ? BISHOP : KNIGHT)) return false;
            for (int p = 0; p < static_cast<int>(1 + (rng() % 4ULL)); ++p) {
                place(strong, PAWN); place(weak, PAWN);
            }
            break;
        case 11: // Rook + minor vs Rook (+ pawns)
            if (!place(strong, ROOK) || !place(weak, ROOK) || !place(strong, (rng() & 1ULL) ? BISHOP : KNIGHT)) return false;
            for (int p = 0; p < static_cast<int>(1 + (rng() % 3ULL)); ++p) {
                place(strong, PAWN); place(weak, PAWN);
            }
            break;
        case 12: // Pure pawn endgame (2..5 pawns each)
            for (int p = 0; p < static_cast<int>(2 + (rng() % 4ULL)); ++p) place(strong, PAWN);
            for (int p = 0; p < static_cast<int>(1 + (rng() % 4ULL)); ++p) place(weak, PAWN);
            break;
        default: // Asymmetric middlegame/endgame (R+Q vs R+2minor + pawns)
            if (!place(strong, ROOK) || !place(strong, QUEEN) || !place(weak, ROOK) ||
                !place(weak, BISHOP) || !place(weak, KNIGHT)) return false;
            for (int p = 0; p < static_cast<int>(2 + (rng() % 3ULL)); ++p) {
                place(strong, PAWN); place(weak, PAWN);
            }
            break;
    }

    Color stm = ((rng() & 1ULL) == 0) ? WHITE : BLACK;
    if (!dst.set_fen(build_fen_from_board(board, stm))) return false;
    if (dst.in_check()) return false;
    if (dst.is_square_attacked(dst.king_sq(~stm), stm)) return false;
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
                          int king_buckets,
                          bool mirrored,
                          const nnue::NnueWeights* compare_weights,
                          std::vector<TrainSample>& samples,
                          std::vector<std::string>* seed_fens,
                          size_t max_seed_fens,
                          LoadStats& stats) {
    if (!fp) return false;

    std::vector<char> line_buf(65536);
    bool in_headers = false;
    bool has_moves = false;
    std::string result_str;
    std::string variant_str;
    std::string custom_fen;
    std::string movetext;
    movetext.reserve(8192);

    Evaluator classical_ev;
    nnue::NnueAccumulator cmp_acc{};
    uint64_t seed_counter = 0;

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
                                int cl_cp = classical_ev.evaluate(pos);
                                TrainSample s;
                                extract_nnue_sample(pos, eval_cp, res_white, eval_blend,
                                                    is_val ? SPLIT_VAL_GM : SPLIT_TRAIN, s, false, cl_cp,
                                                    king_buckets, mirrored);
                                samples.push_back(s);
                                ++kept_this_game;
                                if (is_val) {
                                    ++stats.val_gm;
                                    if (measure_classical_val) {
                                        accumulate_eval_metric(stats.classical_gm_val, static_cast<double>(cl_cp),
                                                               s.eval_stm_cp, s.target);
                                    }
                                    if (compare_weights) {
                                        int cmp_cp = eval_compare_net_pos(*compare_weights, pos, cl_cp, cmp_acc);
                                        accumulate_eval_metric(stats.compare_gm_val, static_cast<double>(cmp_cp),
                                                               s.eval_stm_cp, s.target);
                                    }
                                } else {
                                    ++stats.train_gm;
                                    if (seed_fens && seed_fens->size() < max_seed_fens && (++seed_counter % 19ULL) == 0) {
                                        seed_fens->push_back(pos.to_fen());
                                    }
                                    if (mirror_aug && !mirrored && pos.castling_rights() == 0 && pos.ep_square() == SQ_NONE) {
                                        TrainSample sm;
                                        extract_nnue_sample(pos, eval_cp, res_white, eval_blend, SPLIT_TRAIN, sm, true, cl_cp,
                                                            king_buckets, mirrored);
                                        samples.push_back(sm);
                                        ++stats.train_gm;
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
            if (m == MOVE_NONE) break;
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

    return !samples.empty();
}

// =========================================================================
// In-Memory Search-Tree Self-Play & Endgame/Imbalance Datagen
// =========================================================================
void generate_selfplay_samples(size_t target_samples,
                               int search_depth,
                               double max_seconds,
                               int threads,
                               uint64_t seed,
                               bool mirror_aug,
                               double sp_eval_blend,
                               int king_buckets,
                               bool mirrored,
                               const std::string& selfplay_net_path,
                               const nnue::NnueWeights* compare_weights,
                               const std::vector<std::string>& seed_fens,
                               std::vector<TrainSample>& samples,
                               LoadStats& stats) {
    if (target_samples == 0 || max_seconds <= 0.0) return;

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> produced{0};
    std::atomic<size_t> games_done{0};

    // Ensure global LMR table is initialized once before spawning workers
    {
        TranspositionTable init_tt;
        init_tt.resize(1);
        std::atomic<bool> init_stop{false};
        Searcher init_s(init_tt, init_stop);
    }

    std::vector<std::vector<TrainSample>> per_thread(static_cast<size_t>(threads));
    std::vector<EvalMetrics> per_thread_cl_val(static_cast<size_t>(threads));
    std::vector<EvalMetrics> per_thread_cmp_val(static_cast<size_t>(threads));
    std::vector<size_t> per_thread_train(static_cast<size_t>(threads), 0);
    std::vector<size_t> per_thread_val(static_cast<size_t>(threads), 0);

    auto worker = [&](int tid) {
        std::mt19937_64 rng(seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tid + 1)));
        TranspositionTable tt;
        tt.resize(8);
        std::atomic<bool> stop{false};
        Searcher searcher(tt, stop);
        if (!selfplay_net_path.empty() && searcher.set_eval_file(selfplay_net_path)) {
            searcher.set_use_nnue(true);
        } else {
            searcher.set_use_nnue(false);
        }
        Evaluator cl_ev;
        nnue::NnueAccumulator cmp_acc{};

        auto& out = per_thread[static_cast<size_t>(tid)];
        out.reserve(target_samples / static_cast<size_t>(threads) + 4096);

        struct PendingRec {
            Position pos;
            int score_white_cp;
        };
        std::vector<PendingRec> game_recs;
        game_recs.reserve(128);

        SearchLimits lim;
        lim.depth = search_depth;

        while (produced.load(std::memory_order_relaxed) < target_samples) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= max_seconds) break;

            tt.clear();
            searcher.clear();
            game_recs.clear();

            Position pos;
            bool ok_start = false;
            if (!seed_fens.empty() && (rng() & 1ULL) == 0) {
                pos.set_fen(seed_fens[rng() % seed_fens.size()]);
                int rand_plies = 2 + static_cast<int>(rng() % 3ULL);
                ok_start = true;
                for (int p = 0; p < rand_plies; ++p) {
                    MoveList ml;
                    movegen::generate_legal(pos, ml);
                    if (ml.count == 0) { ok_start = false; break; }
                    pos.make_move(ml.moves[rng() % static_cast<uint64_t>(ml.count)]);
                }
            }
            if (!ok_start) {
                pos.set_startpos();
                int open_plies = 6 + static_cast<int>(rng() % 5ULL);
                ok_start = true;
                for (int p = 0; p < open_plies; ++p) {
                    MoveList ml;
                    movegen::generate_legal(pos, ml);
                    if (ml.count == 0) { ok_start = false; break; }
                    pos.make_move(ml.moves[rng() % static_cast<uint64_t>(ml.count)]);
                }
            }
            if (!ok_start) continue;

            // Skip already-decided starts
            {
                MoveList ml;
                movegen::generate_legal(pos, ml);
                if (ml.count == 0 || pos.is_insufficient_material()) continue;
            }

            size_t gnum = games_done.fetch_add(1, std::memory_order_relaxed);
            bool is_val = (gnum % 20 == 0);

            float res_white = 0.5f;
            int adj_white_win = 0;
            int adj_black_win = 0;
            int adj_draw = 0;

            for (int ply = 0; ply < 150; ++ply) {
                if (pos.is_fifty_move_draw() || pos.is_insufficient_material() || pos.is_repetition(0)) {
                    res_white = 0.5f;
                    break;
                }

                MoveList legal;
                movegen::generate_legal(pos, legal);
                if (legal.count == 0) {
                    if (pos.in_check()) {
                        res_white = (pos.side_to_move() == WHITE) ? 0.0f : 1.0f;
                    } else {
                        res_white = 0.5f;
                    }
                    break;
                }

                // 10% random legal exploration move early/midgame (never recorded directly)
                if (ply < 55 && !pos.in_check() && (rng() % 10ULL) == 0) {
                    pos.make_move(legal.moves[rng() % static_cast<uint64_t>(legal.count)]);
                    adj_white_win = adj_black_win = adj_draw = 0;
                    continue;
                }

                SearchResult sr = searcher.go(pos, lim, true);
                if (sr.best_move == MOVE_NONE) break;

                int score_w = (pos.side_to_move() == WHITE) ? sr.score : -sr.score;
                if (score_w >= 1100) { ++adj_white_win; adj_black_win = 0; adj_draw = 0; }
                else if (score_w <= -1100) { ++adj_black_win; adj_white_win = 0; adj_draw = 0; }
                else if (ply >= 40 && std::abs(score_w) <= 15) { ++adj_draw; adj_white_win = adj_black_win = 0; }
                else { adj_white_win = adj_black_win = adj_draw = 0; }

                // Record strictly quiet, search-verified positions
                if (!pos.in_check() && !is_tactical(sr.best_move) &&
                    std::abs(sr.score) <= 2500 && is_tactically_quiet(pos)) {
                    game_recs.push_back({pos, score_w});
                }

                pos.make_move(sr.best_move);

                if (adj_white_win >= 4) { res_white = 1.0f; break; }
                if (adj_black_win >= 4) { res_white = 0.0f; break; }
                if (adj_draw >= 12) { res_white = 0.5f; break; }
            }

            size_t added = 0;
            for (const auto& rec : game_recs) {
                int cl_cp = cl_ev.evaluate(rec.pos);
                TrainSample s;
                extract_nnue_sample(rec.pos, rec.score_white_cp, res_white, sp_eval_blend,
                                    is_val ? SPLIT_VAL_SP : SPLIT_TRAIN_SP, s, false, cl_cp,
                                    king_buckets, mirrored);
                out.push_back(s);
                ++added;
                if (is_val) {
                    ++per_thread_val[static_cast<size_t>(tid)];
                    accumulate_eval_metric(per_thread_cl_val[static_cast<size_t>(tid)],
                                           static_cast<double>(cl_cp), s.eval_stm_cp, s.target);
                    if (compare_weights) {
                        int cmp_cp = eval_compare_net_pos(*compare_weights, rec.pos, cl_cp, cmp_acc);
                        accumulate_eval_metric(per_thread_cmp_val[static_cast<size_t>(tid)],
                                               static_cast<double>(cmp_cp), s.eval_stm_cp, s.target);
                    }
                } else {
                    ++per_thread_train[static_cast<size_t>(tid)];
                    if (mirror_aug && !mirrored && rec.pos.castling_rights() == 0 && rec.pos.ep_square() == SQ_NONE) {
                        TrainSample sm;
                        extract_nnue_sample(rec.pos, rec.score_white_cp, res_white, sp_eval_blend, SPLIT_TRAIN_SP, sm, true, cl_cp,
                                            king_buckets, mirrored);
                        out.push_back(sm);
                        ++added;
                        ++per_thread_train[static_cast<size_t>(tid)];
                    }
                }
            }
            produced.fetch_add(added, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> ths;
    for (int t = 1; t < threads; ++t) ths.emplace_back(worker, t);
    worker(0);
    for (auto& th : ths) th.join();

    auto merge_metric = [](EvalMetrics& dst, const EvalMetrics& pm) {
        dst.bce += pm.bce;
        dst.mse += pm.mse;
        dst.eval_mse += pm.eval_mse;
        dst.rmse_cp += pm.rmse_cp;
        dst.mean_abs_pred += pm.mean_abs_pred;
        dst.mean_abs_sf += pm.mean_abs_sf;
        dst.sum_pred += pm.sum_pred;
        dst.sum_pred2 += pm.sum_pred2;
        dst.count += pm.count;
    };

    for (int t = 0; t < threads; ++t) {
        samples.insert(samples.end(), per_thread[static_cast<size_t>(t)].begin(),
                       per_thread[static_cast<size_t>(t)].end());
        stats.train_sp += per_thread_train[static_cast<size_t>(t)];
        stats.val_sp += per_thread_val[static_cast<size_t>(t)];
        merge_metric(stats.classical_sp_val, per_thread_cl_val[static_cast<size_t>(t)]);
        merge_metric(stats.compare_sp_val, per_thread_cmp_val[static_cast<size_t>(t)]);
    }
    finalize_eval_metric(stats.classical_sp_val);
    finalize_eval_metric(stats.compare_sp_val);

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[nnue_train_cpu] Self-play datagen (depth=" << search_depth << "): "
              << (stats.train_sp + stats.val_sp) << " samples ("
              << stats.train_sp << " train, " << stats.val_sp << " val) across "
              << games_done.load() << " games in " << std::fixed << std::setprecision(1) << sec << "s\n"
              << std::flush;
}

void generate_endgame_imbalance_samples(size_t target_samples,
                                        int search_depth,
                                        double max_seconds,
                                        int threads,
                                        uint64_t seed,
                                        bool mirror_aug,
                                        int king_buckets,
                                        bool mirrored,
                                        const std::string& selfplay_net_path,
                                        const std::vector<std::string>& seed_fens,
                                        std::vector<TrainSample>& samples,
                                        LoadStats& stats) {
    if (target_samples == 0 || max_seconds <= 0.0) return;

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> produced{0};

    std::vector<std::vector<TrainSample>> per_thread(static_cast<size_t>(threads));

    auto worker = [&](int tid) {
        std::mt19937_64 rng((seed + 7777ULL) ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(tid + 1)));
        TranspositionTable tt;
        tt.resize(4);
        std::atomic<bool> stop{false};
        Searcher searcher(tt, stop);
        if (!selfplay_net_path.empty() && searcher.set_eval_file(selfplay_net_path)) {
            searcher.set_use_nnue(true);
        } else {
            searcher.set_use_nnue(false);
        }
        Evaluator cl_ev;

        auto& out = per_thread[static_cast<size_t>(tid)];
        out.reserve(target_samples / static_cast<size_t>(threads) + 2048);

        SearchLimits lim;
        lim.depth = search_depth;
        size_t iter = 0;

        while (produced.load(std::memory_order_relaxed) < target_samples) {
            if ((++iter & 63ULL) == 0) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (elapsed >= max_seconds) break;
            }
            if ((iter & 255ULL) == 0) {
                tt.clear();
            }

            Position pos;
            bool ok = false;
            if (!seed_fens.empty() && (rng() & 1ULL) == 0) {
                Position src;
                if (src.set_fen(seed_fens[rng() % seed_fens.size()])) {
                    ok = make_imbalanced_pos(src, rng, pos);
                }
            } else {
                ok = make_synthetic_endgame_pos(rng, pos);
            }
            if (!ok) continue;
            if (!is_tactically_quiet(pos)) continue;

            SearchResult sr = searcher.go(pos, lim, true);
            if (sr.best_move == MOVE_NONE) continue;
            if (is_tactical(sr.best_move)) continue; // skip positions where a hanging piece can be won
            if (std::abs(sr.score) > 2800) continue;

            int score_w = (pos.side_to_move() == WHITE) ? sr.score : -sr.score;
            int cl_cp = cl_ev.evaluate(pos);
            TrainSample s;
            extract_nnue_sample(pos, score_w, 0.5f, 1.0, SPLIT_TRAIN_EG, s, false, cl_cp, king_buckets, mirrored);
            out.push_back(s);
            size_t added = 1;

            if (mirror_aug && !mirrored && pos.castling_rights() == 0 && pos.ep_square() == SQ_NONE) {
                TrainSample sm;
                extract_nnue_sample(pos, score_w, 0.5f, 1.0, SPLIT_TRAIN_EG, sm, true, cl_cp, king_buckets, mirrored);
                out.push_back(sm);
                ++added;
            }
            produced.fetch_add(added, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> ths;
    for (int t = 1; t < threads; ++t) ths.emplace_back(worker, t);
    worker(0);
    for (auto& th : ths) th.join();

    for (int t = 0; t < threads; ++t) {
        stats.train_eg += per_thread[static_cast<size_t>(t)].size();
        samples.insert(samples.end(), per_thread[static_cast<size_t>(t)].begin(),
                       per_thread[static_cast<size_t>(t)].end());
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[nnue_train_cpu] Endgame & imbalance datagen (depth=" << search_depth << "): "
              << stats.train_eg << " quiet search-scored samples in "
              << std::fixed << std::setprecision(1) << sec << "s\n" << std::flush;
}

// Fast in-memory 0-cp residual anchor generator for search-tree, tactical, imbalance, and endgame positions.
void generate_residual_anchor_samples(size_t target_samples,
                                      int threads,
                                      uint64_t seed,
                                      int king_buckets,
                                      bool mirrored,
                                      const std::vector<std::string>& seed_fens,
                                      std::vector<TrainSample>& samples,
                                      LoadStats& stats) {
    if (target_samples == 0) return;

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> produced{0};
    std::vector<std::vector<TrainSample>> per_thread(static_cast<size_t>(threads));

    auto worker = [&](int tid) {
        std::mt19937_64 rng((seed + 99991ULL) ^ (0x94D049BB133111EBULL * static_cast<uint64_t>(tid + 1)));
        Evaluator cl_ev;
        auto& out = per_thread[static_cast<size_t>(tid)];
        out.reserve(target_samples / static_cast<size_t>(threads) + 4096);

        while (produced.load(std::memory_order_relaxed) < target_samples) {
            Position pos;
            bool ok = false;
            uint64_t pick = rng() % 100ULL;

            if (pick < 45ULL) {
                // Random search-tree plies (including captures, sacrifices, and hanging pieces)
                if (!seed_fens.empty() && (rng() % 5ULL) != 0ULL) {
                    ok = pos.set_fen(seed_fens[rng() % seed_fens.size()]);
                } else {
                    pos.set_startpos();
                    ok = true;
                }
                if (ok) {
                    int steps = 1 + static_cast<int>(rng() % 4ULL);
                    for (int s = 0; s < steps; ++s) {
                        MoveList ml;
                        movegen::generate_legal(pos, ml);
                        if (ml.count == 0) { ok = false; break; }
                        pos.make_move(ml.moves[rng() % static_cast<uint64_t>(ml.count)]);
                    }
                }
                if (ok && (pos.in_check() || pos.is_insufficient_material())) ok = false;
            } else if (pick < 75ULL && !seed_fens.empty()) {
                // Random 1-2 piece material imbalance from GM middlegames
                Position src;
                if (src.set_fen(seed_fens[rng() % seed_fens.size()])) {
                    ok = make_imbalanced_pos(src, rng, pos);
                }
            } else {
                // Synthetic endgame positions
                ok = make_synthetic_endgame_pos(rng, pos);
            }
            if (!ok) continue;

            int cl_stm = cl_ev.evaluate(pos);
            if (std::abs(cl_stm) > 1200) continue;
            int cl_white = (pos.side_to_move() == WHITE) ? cl_stm : -cl_stm;

            TrainSample s;
            extract_nnue_sample(pos, cl_white, 0.5f, 1.0, SPLIT_TRAIN_ANCHOR, s, false, cl_stm, king_buckets, mirrored);
            out.push_back(s);
            produced.fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> ths;
    for (int t = 1; t < threads; ++t) ths.emplace_back(worker, t);
    worker(0);
    for (auto& th : ths) th.join();

    for (int t = 0; t < threads; ++t) {
        stats.train_anchor += per_thread[static_cast<size_t>(t)].size();
        samples.insert(samples.end(), per_thread[static_cast<size_t>(t)].begin(),
                       per_thread[static_cast<size_t>(t)].end());
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[nnue_train_cpu] Residual anchor datagen (0-cp target): "
              << stats.train_anchor << " search-tree/imbalance/endgame samples in "
              << std::fixed << std::setprecision(2) << sec << "s\n" << std::flush;
}

// =========================================================================
// Templated Float NNUE v2/v3-KB Model ((K*768 -> H)x2 -> 8 SCReLU) + AVX2 Sparse AdamW
// =========================================================================
template <int K, int H>
struct alignas(32) FloatNnueT {
    static constexpr int FEATS = K * INPUT_SIZE;
    static constexpr int SHARED_TOTAL = INPUT_SIZE * H;
    alignas(32) float ft_w[FEATS * H];
    alignas(32) float ft_shared[SHARED_TOTAL];
    alignas(32) float ft_b[H];
    alignas(32) float out_w[BUCKETS_V2][2][H];
    float out_b[BUCKETS_V2] = {};

    void init_random(uint64_t seed, bool residual_mode = false, bool factorized = false) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> dist_ft(0.0f, residual_mode ? 0.045f : 0.06f);
        std::normal_distribution<float> dist_out(0.0f, residual_mode ? 0.01f : 0.04f);

        if (factorized && K > 1) {
            for (int i = 0; i < SHARED_TOTAL; ++i) {
                ft_shared[i] = std::clamp(dist_ft(rng), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
            }
            // Initialize king-bucket deltas to 0 so every bucket starts from shared features cleanly
            std::memset(ft_w, 0, sizeof(ft_w));
        } else {
            std::memset(ft_shared, 0, sizeof(ft_shared));
            for (int i = 0; i < FEATS * H; ++i) {
                ft_w[i] = std::clamp(dist_ft(rng), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
            }
        }
        for (int i = 0; i < H; ++i) {
            ft_b[i] = 0.05f;
        }
        // Share initial output head across buckets so early gradients align cleanly
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < H; ++i) {
                float w = std::clamp(dist_out(rng), -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
                for (int b = 0; b < BUCKETS_V2; ++b) {
                    out_w[b][p][i] = w;
                }
            }
        }
        for (int b = 0; b < BUCKETS_V2; ++b) out_b[b] = 0.0f;
    }

    // Fold W_eff[kb][f] = clamp(ft_shared[f] + ft_w[kb*768 + f]) into dst.ft_w (with optional QA quantization).
    void fold_and_quantize_shadow(FloatNnueT<K, H>& dst, bool factorized, bool quantize_ft) const {
        constexpr float qa_f = static_cast<float>(QA);
        constexpr float inv_qa = 1.0f / qa_f;
        constexpr float qb_f = static_cast<float>(QB);
        constexpr float inv_qb = 1.0f / qb_f;
        constexpr float qaqb_f = static_cast<float>(QA * QB);
        constexpr float inv_qaqb = 1.0f / qaqb_f;

        if (factorized && K > 1) {
#if defined(__AVX2__)
            const __m256 vqa = _mm256_set1_ps(qa_f);
            const __m256 viqa = _mm256_set1_ps(inv_qa);
            const __m256 vhi = _mm256_set1_ps(FT_FLOAT_CLAMP);
            const __m256 vlo = _mm256_set1_ps(-FT_FLOAT_CLAMP);
            for (int kb = 0; kb < K; ++kb) {
                const size_t off = static_cast<size_t>(kb) * SHARED_TOTAL;
                for (int i = 0; i < SHARED_TOTAL; i += 8) {
                    __m256 x = _mm256_add_ps(_mm256_load_ps(ft_shared + i), _mm256_load_ps(ft_w + off + i));
                    x = _mm256_min_ps(_mm256_max_ps(x, vlo), vhi);
                    if (quantize_ft) {
                        x = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(x, vqa), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), viqa);
                    }
                    _mm256_store_ps(dst.ft_w + off + i, x);
                }
            }
            for (int i = 0; i < H; i += 8) {
                __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(ft_b + i), vlo), vhi);
                if (quantize_ft) {
                    x = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(x, vqa), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), viqa);
                }
                _mm256_store_ps(dst.ft_b + i, x);
            }
#else
            for (int kb = 0; kb < K; ++kb) {
                const size_t off = static_cast<size_t>(kb) * SHARED_TOTAL;
                for (int i = 0; i < SHARED_TOTAL; ++i) {
                    float x = std::clamp(ft_shared[i] + ft_w[off + i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
                    dst.ft_w[off + i] = quantize_ft ? (std::round(x * qa_f) * inv_qa) : x;
                }
            }
            for (int i = 0; i < H; ++i) {
                float x = std::clamp(ft_b[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
                dst.ft_b[i] = quantize_ft ? (std::round(x * qa_f) * inv_qa) : x;
            }
#endif
        } else if (quantize_ft) {
#if defined(__AVX2__)
            const __m256 vqa = _mm256_set1_ps(qa_f);
            const __m256 viqa = _mm256_set1_ps(inv_qa);
            const __m256 vhi = _mm256_set1_ps(FT_FLOAT_CLAMP);
            const __m256 vlo = _mm256_set1_ps(-FT_FLOAT_CLAMP);
            for (int i = 0; i < FEATS * H; i += 8) {
                __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(ft_w + i), vlo), vhi);
                __m256 q = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(x, vqa), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), viqa);
                _mm256_store_ps(dst.ft_w + i, q);
            }
            for (int i = 0; i < H; i += 8) {
                __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(ft_b + i), vlo), vhi);
                __m256 q = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(x, vqa), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), viqa);
                _mm256_store_ps(dst.ft_b + i, q);
            }
#else
            for (int i = 0; i < FEATS * H; ++i) {
                float x = std::clamp(ft_w[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
                dst.ft_w[i] = std::round(x * qa_f) * inv_qa;
            }
            for (int i = 0; i < H; ++i) {
                float x = std::clamp(ft_b[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
                dst.ft_b[i] = std::round(x * qa_f) * inv_qa;
            }
#endif
        } else {
            std::memcpy(dst.ft_w, ft_w, sizeof(ft_w));
            std::memcpy(dst.ft_b, ft_b, sizeof(ft_b));
        }

        for (int b = 0; b < BUCKETS_V2; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < H; ++i) {
                    float x = std::clamp(out_w[b][p][i], -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
                    float q = std::clamp(std::round(x * qb_f), -static_cast<float>(OUT_W_INT_MAX), static_cast<float>(OUT_W_INT_MAX));
                    dst.out_w[b][p][i] = q * inv_qb;
                }
            }
            float ob = std::clamp(out_b[b], -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
            dst.out_b[b] = std::clamp(std::round(ob * qaqb_f), -static_cast<float>(OUT_B_INT_MAX), static_cast<float>(OUT_B_INT_MAX)) * inv_qaqb;
        }
    }

    void zero_all() {
        std::memset(ft_w, 0, sizeof(ft_w));
        std::memset(ft_shared, 0, sizeof(ft_shared));
        std::memset(ft_b, 0, sizeof(ft_b));
        std::memset(out_w, 0, sizeof(out_w));
        std::memset(out_b, 0, sizeof(out_b));
    }

    // Fold W_eff[kb][f] = clamp(ft_shared[f] + ft_w[kb*768 + f]) into dst without quantizing (for SWA averaging).
    void fold_unquantized(FloatNnueT<K, H>& dst, bool factorized) const {
        if (factorized && K > 1) {
            for (int kb = 0; kb < K; ++kb) {
                const size_t off = static_cast<size_t>(kb) * SHARED_TOTAL;
                for (int i = 0; i < SHARED_TOTAL; ++i) {
                    dst.ft_w[off + i] = std::clamp(ft_shared[i] + ft_w[off + i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
                }
            }
        } else {
            for (int i = 0; i < FEATS * H; ++i) {
                dst.ft_w[i] = std::clamp(ft_w[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
            }
        }
        std::memset(dst.ft_shared, 0, sizeof(dst.ft_shared));
        for (int i = 0; i < H; ++i) {
            dst.ft_b[i] = std::clamp(ft_b[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (int b = 0; b < BUCKETS_V2; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < H; ++i) {
                    dst.out_w[b][p][i] = std::clamp(out_w[b][p][i], -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
                }
            }
            dst.out_b[b] = std::clamp(out_b[b], -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
        }
    }

    void add_accum(const FloatNnueT<K, H>& src) {
        for (int i = 0; i < FEATS * H; ++i) ft_w[i] += src.ft_w[i];
        for (int i = 0; i < H; ++i) ft_b[i] += src.ft_b[i];
        for (int b = 0; b < BUCKETS_V2; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < H; ++i) out_w[b][p][i] += src.out_w[b][p][i];
            }
            out_b[b] += src.out_b[b];
        }
    }

    void scale_inplace(float s) {
        for (int i = 0; i < FEATS * H; ++i) ft_w[i] *= s;
        for (int i = 0; i < H; ++i) ft_b[i] *= s;
        for (int b = 0; b < BUCKETS_V2; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < H; ++i) out_w[b][p][i] *= s;
            }
            out_b[b] *= s;
        }
    }

    void fold_and_quantize_shadow_parallel(FloatNnueT<K, H>& dst, bool factorized, bool quantize_ft, ParallelPool& pool) const {
        if (!factorized || K <= 1 || pool.size() <= 1) {
            fold_and_quantize_shadow(dst, factorized, quantize_ft);
            return;
        }
        constexpr float qa_f = static_cast<float>(QA);
        constexpr float inv_qa = 1.0f / qa_f;
        constexpr float qb_f = static_cast<float>(QB);
        constexpr float inv_qb = 1.0f / qb_f;
        constexpr float qaqb_f = static_cast<float>(QA * QB);
        constexpr float inv_qaqb = 1.0f / qaqb_f;
        const int n_t = pool.size();

        pool.run([&](int tid) {
            int kb_lo = (K * tid) / n_t;
            int kb_hi = (K * (tid + 1)) / n_t;
#if defined(__AVX2__)
            const __m256 vqa = _mm256_set1_ps(qa_f);
            const __m256 viqa = _mm256_set1_ps(inv_qa);
            const __m256 vhi = _mm256_set1_ps(FT_FLOAT_CLAMP);
            const __m256 vlo = _mm256_set1_ps(-FT_FLOAT_CLAMP);
            for (int kb = kb_lo; kb < kb_hi; ++kb) {
                const size_t off = static_cast<size_t>(kb) * SHARED_TOTAL;
                for (int i = 0; i < SHARED_TOTAL; i += 8) {
                    __m256 x = _mm256_add_ps(_mm256_load_ps(ft_shared + i), _mm256_load_ps(ft_w + off + i));
                    x = _mm256_min_ps(_mm256_max_ps(x, vlo), vhi);
                    if (quantize_ft) {
                        x = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(x, vqa), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), viqa);
                    }
                    _mm256_store_ps(dst.ft_w + off + i, x);
                }
            }
#else
            for (int kb = kb_lo; kb < kb_hi; ++kb) {
                const size_t off = static_cast<size_t>(kb) * SHARED_TOTAL;
                for (int i = 0; i < SHARED_TOTAL; ++i) {
                    float x = std::clamp(ft_shared[i] + ft_w[off + i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
                    dst.ft_w[off + i] = quantize_ft ? (std::round(x * qa_f) * inv_qa) : x;
                }
            }
#endif
        });

        for (int i = 0; i < H; ++i) {
            float x = std::clamp(ft_b[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
            dst.ft_b[i] = quantize_ft ? (std::round(x * qa_f) * inv_qa) : x;
        }
        for (int b = 0; b < BUCKETS_V2; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < H; ++i) {
                    float x = std::clamp(out_w[b][p][i], -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
                    float q = std::clamp(std::round(x * qb_f), -static_cast<float>(OUT_W_INT_MAX), static_cast<float>(OUT_W_INT_MAX));
                    dst.out_w[b][p][i] = q * inv_qb;
                }
            }
            float ob = std::clamp(out_b[b], -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
            dst.out_b[b] = std::clamp(std::round(ob * qaqb_f), -static_cast<float>(OUT_B_INT_MAX), static_cast<float>(OUT_B_INT_MAX)) * inv_qaqb;
        }
    }

    void quantize_shadow(FloatNnueT<K, H>& dst, bool quantize_ft) const {
        fold_and_quantize_shadow(dst, false, quantize_ft);
    }

    void clamp_weights() {
        for (int i = 0; i < FEATS * H; ++i) {
            ft_w[i] = std::clamp(ft_w[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (int i = 0; i < SHARED_TOTAL; ++i) {
            ft_shared[i] = std::clamp(ft_shared[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (int i = 0; i < H; ++i) {
            ft_b[i] = std::clamp(ft_b[i], -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP);
        }
        for (int b = 0; b < BUCKETS_V2; ++b) {
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < H; ++i) {
                    out_w[b][p][i] = std::clamp(out_w[b][p][i], -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP);
                }
            }
            out_b[b] = std::clamp(out_b[b], -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
        }
    }
};

template <int K, int H>
struct alignas(32) GradAccumT {
    static constexpr int FEATS = K * INPUT_SIZE;
    alignas(32) float d_ft_w[FEATS * H];
    alignas(32) float d_ft_b[H];
    alignas(32) float d_out_w[BUCKETS_V2][2][H];
    float d_out_b[BUCKETS_V2] = {};

    void zero() {
        std::memset(d_ft_w, 0, sizeof(d_ft_w));
        std::memset(d_ft_b, 0, sizeof(d_ft_b));
        std::memset(d_out_w, 0, sizeof(d_out_w));
        std::memset(d_out_b, 0, sizeof(d_out_b));
    }
};

template <int K, int H>
struct alignas(32) AdamStateT {
    static constexpr int FEATS = K * INPUT_SIZE;
    static constexpr int SHARED_TOTAL = INPUT_SIZE * H;
    alignas(32) float m_ft_w[FEATS * H];
    alignas(32) float v_ft_w[FEATS * H];
    alignas(32) float m_ft_shared[SHARED_TOTAL];
    alignas(32) float v_ft_shared[SHARED_TOTAL];
    alignas(32) float m_ft_b[H];
    alignas(32) float v_ft_b[H];
    alignas(32) float m_out_w[BUCKETS_V2][2][H];
    alignas(32) float v_out_w[BUCKETS_V2][2][H];
    float m_out_b[BUCKETS_V2] = {};
    float v_out_b[BUCKETS_V2] = {};

    void zero() {
        std::memset(this, 0, sizeof(*this));
    }
};

template <int H>
inline void vec_add_t(float* __restrict dst, const float* __restrict src) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 32) {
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
    for (int i = 0; i < H; ++i) dst[i] += src[i];
#endif
}

template <int K, int H>
inline float forward_float_t(const FloatNnueT<K, H>& net, const TrainSample& s) {
    alignas(32) float acc_us[H];
    alignas(32) float acc_them[H];
    std::memcpy(acc_us, net.ft_b, sizeof(acc_us));
    std::memcpy(acc_them, net.ft_b, sizeof(acc_them));

    const int cnt = s.count;
    for (int k = 0; k < cnt; ++k) {
        vec_add_t<H>(acc_us, net.ft_w + static_cast<size_t>(s.stm_feats[k]) * H);
        vec_add_t<H>(acc_them, net.ft_w + static_cast<size_t>(s.opp_feats[k]) * H);
    }

    const int b = s.bucket;
#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (int i = 0; i < H; i += 16) {
        __m256 cu0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i), vzero), vone);
        __m256 ct0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i), vzero), vone);
        __m256 cu1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i + 8), vzero), vone);
        __m256 ct1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i + 8), vzero), vone);

        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(cu0, cu0), _mm256_load_ps(net.out_w[b][0] + i), sum0);
        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(ct0, ct0), _mm256_load_ps(net.out_w[b][1] + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(cu1, cu1), _mm256_load_ps(net.out_w[b][0] + i + 8), sum1);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(ct1, ct1), _mm256_load_ps(net.out_w[b][1] + i + 8), sum1);
    }
    __m256 st = _mm256_add_ps(sum0, sum1);
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, st);
    return net.out_b[b] + lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
#else
    float logit = net.out_b[b];
    for (int i = 0; i < H; ++i) {
        float cu = std::clamp(acc_us[i], 0.0f, 1.0f);
        float ct = std::clamp(acc_them[i], 0.0f, 1.0f);
        logit += (cu * cu) * net.out_w[b][0][i] + (ct * ct) * net.out_w[b][1][i];
    }
    return logit;
#endif
}

template <int K, int H>
inline double forward_backward_sample_t(const FloatNnueT<K, H>& net, const TrainSample& s,
                                        bool use_mse_loss, bool residual_mode, GradAccumT<K, H>& g) {
    alignas(32) float acc_us[H];
    alignas(32) float acc_them[H];
    std::memcpy(acc_us, net.ft_b, sizeof(acc_us));
    std::memcpy(acc_them, net.ft_b, sizeof(acc_them));

    const int cnt = s.count;
    for (int k = 0; k < cnt; ++k) {
        vec_add_t<H>(acc_us, net.ft_w + static_cast<size_t>(s.stm_feats[k]) * H);
        vec_add_t<H>(acc_them, net.ft_w + static_cast<size_t>(s.opp_feats[k]) * H);
    }

    const int b = s.bucket;
    alignas(32) float c_us[H];
    alignas(32) float c_them[H];
    float logit = net.out_b[b];

#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (int i = 0; i < H; i += 16) {
        __m256 cu0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i), vzero), vone);
        __m256 ct0 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i), vzero), vone);
        __m256 cu1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_us + i + 8), vzero), vone);
        __m256 ct1 = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(acc_them + i + 8), vzero), vone);
        _mm256_store_ps(c_us + i, cu0);
        _mm256_store_ps(c_them + i, ct0);
        _mm256_store_ps(c_us + i + 8, cu1);
        _mm256_store_ps(c_them + i + 8, ct1);

        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(cu0, cu0), _mm256_load_ps(net.out_w[b][0] + i), sum0);
        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(ct0, ct0), _mm256_load_ps(net.out_w[b][1] + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(cu1, cu1), _mm256_load_ps(net.out_w[b][0] + i + 8), sum1);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(ct1, ct1), _mm256_load_ps(net.out_w[b][1] + i + 8), sum1);
    }
    __m256 st = _mm256_add_ps(sum0, sum1);
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, st);
    logit += lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
#else
    for (int i = 0; i < H; ++i) {
        c_us[i] = std::clamp(acc_us[i], 0.0f, 1.0f);
        c_them[i] = std::clamp(acc_them[i], 0.0f, 1.0f);
        logit += (c_us[i] * c_us[i]) * net.out_w[b][0][i] + (c_them[i] * c_them[i]) * net.out_w[b][1][i];
    }
#endif

    float total_logit = residual_mode
        ? (static_cast<float>(s.classical_stm_cp) / static_cast<float>(EVAL_SCALE) + logit)
        : logit;
    float p = fast_sigmoid(total_logit);
    float diff = p - s.target;
    float d_logit = use_mse_loss ? (2.0f * diff * p * (1.0f - p)) : diff;
    g.d_out_b[b] += d_logit;

    alignas(32) float d_acc_us[H];
    alignas(32) float d_acc_them[H];

#if defined(__AVX2__)
    const __m256 vdl   = _mm256_set1_ps(d_logit);
    const __m256 v2dl  = _mm256_set1_ps(2.0f * d_logit);
    for (int i = 0; i < H; i += 16) {
        __m256 cu0 = _mm256_load_ps(c_us + i);
        __m256 ct0 = _mm256_load_ps(c_them + i);
        __m256 cu1 = _mm256_load_ps(c_us + i + 8);
        __m256 ct1 = _mm256_load_ps(c_them + i + 8);

        _mm256_store_ps(g.d_out_w[b][0] + i,     _mm256_fmadd_ps(vdl, _mm256_mul_ps(cu0, cu0), _mm256_load_ps(g.d_out_w[b][0] + i)));
        _mm256_store_ps(g.d_out_w[b][1] + i,     _mm256_fmadd_ps(vdl, _mm256_mul_ps(ct0, ct0), _mm256_load_ps(g.d_out_w[b][1] + i)));
        _mm256_store_ps(g.d_out_w[b][0] + i + 8, _mm256_fmadd_ps(vdl, _mm256_mul_ps(cu1, cu1), _mm256_load_ps(g.d_out_w[b][0] + i + 8)));
        _mm256_store_ps(g.d_out_w[b][1] + i + 8, _mm256_fmadd_ps(vdl, _mm256_mul_ps(ct1, ct1), _mm256_load_ps(g.d_out_w[b][1] + i + 8)));

        __m256 mu0 = _mm256_cmp_ps(cu0, vone, _CMP_LT_OQ);
        __m256 mt0 = _mm256_cmp_ps(ct0, vone, _CMP_LT_OQ);
        __m256 mu1 = _mm256_cmp_ps(cu1, vone, _CMP_LT_OQ);
        __m256 mt1 = _mm256_cmp_ps(ct1, vone, _CMP_LT_OQ);

        __m256 dau0 = _mm256_mul_ps(_mm256_mul_ps(v2dl, _mm256_and_ps(mu0, cu0)), _mm256_load_ps(net.out_w[b][0] + i));
        __m256 dat0 = _mm256_mul_ps(_mm256_mul_ps(v2dl, _mm256_and_ps(mt0, ct0)), _mm256_load_ps(net.out_w[b][1] + i));
        __m256 dau1 = _mm256_mul_ps(_mm256_mul_ps(v2dl, _mm256_and_ps(mu1, cu1)), _mm256_load_ps(net.out_w[b][0] + i + 8));
        __m256 dat1 = _mm256_mul_ps(_mm256_mul_ps(v2dl, _mm256_and_ps(mt1, ct1)), _mm256_load_ps(net.out_w[b][1] + i + 8));

        _mm256_store_ps(d_acc_us + i,       dau0);
        _mm256_store_ps(d_acc_them + i,     dat0);
        _mm256_store_ps(d_acc_us + i + 8,   dau1);
        _mm256_store_ps(d_acc_them + i + 8, dat1);

        _mm256_store_ps(g.d_ft_b + i,     _mm256_add_ps(_mm256_load_ps(g.d_ft_b + i),     _mm256_add_ps(dau0, dat0)));
        _mm256_store_ps(g.d_ft_b + i + 8, _mm256_add_ps(_mm256_load_ps(g.d_ft_b + i + 8), _mm256_add_ps(dau1, dat1)));
    }
#else
    for (int i = 0; i < H; ++i) {
        g.d_out_w[b][0][i] += d_logit * c_us[i] * c_us[i];
        g.d_out_w[b][1][i] += d_logit * c_them[i] * c_them[i];
        float dau = (c_us[i] < 1.0f) ? (2.0f * d_logit * c_us[i] * net.out_w[b][0][i]) : 0.0f;
        float dat = (c_them[i] < 1.0f) ? (2.0f * d_logit * c_them[i] * net.out_w[b][1][i]) : 0.0f;
        d_acc_us[i] = dau;
        d_acc_them[i] = dat;
        g.d_ft_b[i] += dau + dat;
    }
#endif

    for (int k = 0; k < cnt; ++k) {
        vec_add_t<H>(g.d_ft_w + static_cast<size_t>(s.stm_feats[k]) * H, d_acc_us);
        vec_add_t<H>(g.d_ft_w + static_cast<size_t>(s.opp_feats[k]) * H, d_acc_them);
    }

    return use_mse_loss ? static_cast<double>(diff) * static_cast<double>(diff)
                        : stable_bce(static_cast<double>(total_logit), static_cast<double>(s.target));
}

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

template <int K, int H>
EvalMetrics evaluate_float_split_t(const FloatNnueT<K, H>& net,
                                   const std::vector<TrainSample>& samples,
                                   const std::vector<uint32_t>& indices,
                                   bool residual_mode,
                                   bool v3_kb_mode,
                                   ParallelPool& pool) {
    if (indices.empty()) return {};
    const int n_t = pool.size();
    std::vector<EvalMetrics> partial(static_cast<size_t>(n_t));
    const size_t total = indices.size();

    pool.run([&](int tid) {
        size_t lo = (total * static_cast<size_t>(tid)) / static_cast<size_t>(n_t);
        size_t hi = (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_t);
        EvalMetrics m;
        const double skip_cp = v3_kb_mode ? static_cast<double>(nnue::RESIDUAL_V3_LAZY_SKIP_CP)
                                          : static_cast<double>(nnue::RESIDUAL_LAZY_SKIP_CP);
        for (size_t k = lo; k < hi; ++k) {
            const TrainSample& s = samples[indices[k]];
            float logit = forward_float_t<K, H>(net, s);
            double pred_cp = static_cast<double>(logit) * static_cast<double>(EVAL_SCALE);
            if (residual_mode) {
                double base_cp = static_cast<double>(s.classical_stm_cp);
                int raw_i = static_cast<int>(std::lround(pred_cp));
                int sc = v3_kb_mode ? nnue::scale_clamp_residual_kb(raw_i, 0)
                                    : nnue::scale_clamp_residual(raw_i, 0);
                pred_cp = (std::abs(base_cp) >= skip_cp) ? base_cp : (base_cp + static_cast<double>(sc));
            }
            accumulate_eval_metric(m, pred_cp, s.eval_stm_cp, s.target);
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
        out.sum_pred += pm.sum_pred;
        out.sum_pred2 += pm.sum_pred2;
        out.count += pm.count;
    }
    finalize_eval_metric(out);
    return out;
}

// =========================================================================
// Exact .vnnue v2 Quantizer, Atomic Writer & Parity Verifier (v1 & v2)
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

template <int K, int H>
bool export_vnnue_atomic_t(const FloatNnueT<K, H>& net, const std::string& out_path,
                           bool residual_mode = false, bool v3_kb_mode = false, bool mirrored = false,
                           std::string* err_out = nullptr) {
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

    constexpr int FEATS = K * INPUT_SIZE;
    const size_t header_bytes = v3_kb_mode ? nnue::HEADER_BYTES_48
                                           : (residual_mode ? nnue::HEADER_BYTES_40 : nnue::HEADER_BYTES_36);
    const size_t payload_bytes = v3_kb_mode ? nnue::payload_bytes_v3(K, H, BUCKETS_V2)
                                            : nnue::payload_bytes_v2(H, BUCKETS_V2);
    const size_t total_bytes = header_bytes + payload_bytes;
    std::vector<uint8_t> buf(total_bytes, 0);

    if (v3_kb_mode) {
        std::memcpy(buf.data(), nnue::FORMAT_MAGIC_V3, 8);
        write_u32_le(buf.data() + 8,  nnue::FORMAT_VERSION_V3);
        write_u32_le(buf.data() + 12, INPUT_SIZE);
        write_u32_le(buf.data() + 16, static_cast<uint32_t>(K));
        write_u32_le(buf.data() + 20, mirrored ? 1u : 0u);
        write_u32_le(buf.data() + 24, static_cast<uint32_t>(H));
        write_u32_le(buf.data() + 28, BUCKETS_V2);
        write_u32_le(buf.data() + 32, QA);
        write_u32_le(buf.data() + 36, QB);
        write_u32_le(buf.data() + 40, EVAL_SCALE);
        uint32_t fl = (residual_mode ? nnue::FLAG_RESIDUAL : 0u) | nnue::FLAG_WDL_TRAINED;
        write_u32_le(buf.data() + 44, fl);
    } else {
        std::memcpy(buf.data(), nnue::FORMAT_MAGIC_V2, 8);
        write_u32_le(buf.data() + 8,  residual_mode ? nnue::FORMAT_VERSION_V3 : nnue::FORMAT_VERSION_V2);
        write_u32_le(buf.data() + 12, INPUT_SIZE);
        write_u32_le(buf.data() + 16, static_cast<uint32_t>(H));
        write_u32_le(buf.data() + 20, BUCKETS_V2);
        write_u32_le(buf.data() + 24, QA);
        write_u32_le(buf.data() + 28, QB);
        write_u32_le(buf.data() + 32, EVAL_SCALE);
        if (residual_mode) {
            write_u32_le(buf.data() + 36, nnue::FLAG_RESIDUAL);
        }
    }

    uint8_t* ptr = buf.data() + header_bytes;

    for (int i = 0; i < FEATS * H; ++i) {
        double v = std::clamp(static_cast<double>(net.ft_w[i]), -static_cast<double>(FT_FLOAT_CLAMP), static_cast<double>(FT_FLOAT_CLAMP));
        int q = std::clamp(static_cast<int>(std::llround(v * QA)), -32767, 32767);
        write_i16_le(ptr, static_cast<int16_t>(q));
        ptr += 2;
    }

    for (int i = 0; i < H; ++i) {
        double v = std::clamp(static_cast<double>(net.ft_b[i]), -static_cast<double>(FT_FLOAT_CLAMP), static_cast<double>(FT_FLOAT_CLAMP));
        int q = std::clamp(static_cast<int>(std::llround(v * QA)), -32767, 32767);
        write_i16_le(ptr, static_cast<int16_t>(q));
        ptr += 2;
    }

    for (int b = 0; b < BUCKETS_V2; ++b) {
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < H; ++i) {
                double v = std::clamp(static_cast<double>(net.out_w[b][side][i]), -static_cast<double>(OUT_W_FLOAT_CLAMP), static_cast<double>(OUT_W_FLOAT_CLAMP));
                int q = std::clamp(static_cast<int>(std::llround(v * QB)), -OUT_W_INT_MAX, OUT_W_INT_MAX);
                write_i16_le(ptr, static_cast<int16_t>(q));
                ptr += 2;
            }
        }
    }

    for (int b = 0; b < BUCKETS_V2; ++b) {
        double ob = std::clamp(static_cast<double>(net.out_b[b]), -static_cast<double>(OUT_B_FLOAT_CLAMP), static_cast<double>(OUT_B_FLOAT_CLAMP));
        int ob_q = std::clamp(static_cast<int>(std::llround(ob * QA * QB)), -OUT_B_INT_MAX, OUT_B_INT_MAX);
        write_i16_le(ptr, static_cast<int16_t>(ob_q));
        ptr += 2;
    }

    if (static_cast<size_t>(ptr - buf.data()) != total_bytes) {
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

// Generic dequantized float forward for parity checks across both v1 (512x2->1) and v2 (256x2->8)
double forward_dequantized_generic(const nnue::NnueWeights& qw, const TrainSample& s) {
    const int H = qw.hidden_size;
    const int b = nnue::output_bucket(s.count, qw.out_buckets);
    constexpr double inv_qa = 1.0 / static_cast<double>(QA);
    constexpr double inv_qb = 1.0 / static_cast<double>(QB);
    constexpr double inv_qaqb = 1.0 / static_cast<double>(QA * QB);

    double acc_us[nnue::MAX_HIDDEN_SIZE];
    double acc_them[nnue::MAX_HIDDEN_SIZE];
    for (int i = 0; i < H; ++i) {
        double fb = static_cast<double>(qw.ft_biases[i]) * inv_qa;
        acc_us[i] = fb;
        acc_them[i] = fb;
    }
    for (int k = 0; k < s.count; ++k) {
        const int16_t* wu = qw.ft_row(s.stm_feats[k]);
        const int16_t* wt = qw.ft_row(s.opp_feats[k]);
        for (int i = 0; i < H; ++i) {
            acc_us[i] += static_cast<double>(wu[i]) * inv_qa;
            acc_them[i] += static_cast<double>(wt[i]) * inv_qa;
        }
    }

    double logit = static_cast<double>(qw.out_biases[b]) * inv_qaqb;
    for (int i = 0; i < H; ++i) {
        double cu = std::clamp(acc_us[i], 0.0, 1.0);
        double ct = std::clamp(acc_them[i], 0.0, 1.0);
        logit += (cu * cu) * (static_cast<double>(qw.out_weights[b][0][i]) * inv_qb) +
                 (ct * ct) * (static_cast<double>(qw.out_weights[b][1][i]) * inv_qb);
    }
    return logit * static_cast<double>(qw.eval_scale);
}

void refresh_sample_int16(const nnue::NnueWeights& qw, const TrainSample& s, nnue::NnueAccumulator& acc) {
    const int H = qw.hidden_size;
    Color stm = static_cast<Color>(s.stm);
    Color opp = ~stm;
    std::memcpy(acc.values[stm], qw.ft_biases, static_cast<size_t>(H) * sizeof(int16_t));
    std::memcpy(acc.values[opp], qw.ft_biases, static_cast<size_t>(H) * sizeof(int16_t));

    for (int k = 0; k < s.count; ++k) {
        const int16_t* wu = qw.ft_row(s.stm_feats[k]);
        const int16_t* wt = qw.ft_row(s.opp_feats[k]);
        for (int i = 0; i < H; ++i) {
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
};

template <int K, int H>
ParitySummary verify_float_vs_quantized_t(const nnue::NnueWeights& qw,
                                          const FloatNnueT<K, H>* fnet_opt,
                                          const std::vector<TrainSample>& samples,
                                          const std::vector<uint32_t>& indices,
                                          int limit) {
    ParitySummary rep;
    int n = std::min<int>(limit, static_cast<int>(indices.size()));
    double sum_diff = 0.0;
    nnue::NnueAccumulator acc{};

    for (int k = 0; k < n; ++k) {
        const TrainSample& s = samples[indices[static_cast<size_t>(k)]];
        int float_cp = fnet_opt
            ? static_cast<int>(std::lround(static_cast<double>(forward_float_t<K, H>(*fnet_opt, s)) * static_cast<double>(EVAL_SCALE)))
            : static_cast<int>(std::lround(forward_dequantized_generic(qw, s)));

        refresh_sample_int16(qw, s, acc);
        int simd_cp = nnue::evaluate(qw, acc, static_cast<Color>(s.stm), s.count);
        int scalar_cp = nnue::evaluate_scalar(qw, acc, static_cast<Color>(s.stm), s.count);

        int ss_diff = std::abs(simd_cp - scalar_cp);
        if (ss_diff > rep.max_simd_scalar_diff) rep.max_simd_scalar_diff = ss_diff;

        int fi_diff = std::abs(float_cp - simd_cp);
        if (fi_diff > rep.max_float_int_diff) rep.max_float_int_diff = fi_diff;
        sum_diff += static_cast<double>(fi_diff);
        ++rep.checked;
    }

    rep.mean_float_int_diff = rep.checked > 0 ? (sum_diff / static_cast<double>(rep.checked)) : 0.0;
    rep.passed = (rep.checked > 0 && rep.max_simd_scalar_diff == 0 &&
                  rep.max_float_int_diff <= 2 && rep.mean_float_int_diff < 1.0);
    return rep;
}

EvalMetrics evaluate_quantized_split(const nnue::NnueWeights& qw,
                                     const std::vector<TrainSample>& samples,
                                     const std::vector<uint32_t>& indices,
                                     ParallelPool& pool,
                                     int custom_scale_num = -1,
                                     int custom_clamp_cp = -1,
                                     int custom_skip_cp = -1) {
    if (indices.empty()) return {};
    const int n_t = pool.size();
    std::vector<EvalMetrics> partial(static_cast<size_t>(n_t));
    const size_t total = indices.size();

    pool.run([&](int tid) {
        size_t lo = (total * static_cast<size_t>(tid)) / static_cast<size_t>(n_t);
        size_t hi = (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_t);
        EvalMetrics m;
        nnue::NnueAccumulator acc{};
        const int skip_cp = (custom_skip_cp > 0) ? custom_skip_cp : nnue::residual_lazy_skip_cp(qw);
        for (size_t k = lo; k < hi; ++k) {
            const TrainSample& s = samples[indices[k]];
            refresh_sample_int16(qw, s, acc);
            int q_cp = nnue::evaluate(qw, acc, static_cast<Color>(s.stm), s.count);
            if (qw.is_residual()) {
                int base_cp = static_cast<int>(s.classical_stm_cp);
                if (std::abs(base_cp) >= skip_cp) {
                    q_cp = base_cp;
                } else if (custom_scale_num > 0 && custom_clamp_cp > 0) {
                    int r = std::clamp((q_cp * custom_scale_num) / 8, -custom_clamp_cp, custom_clamp_cp);
                    q_cp = base_cp + r;
                } else {
                    q_cp = base_cp + nnue::scale_clamp_residual(q_cp, 0, qw);
                }
            }
            accumulate_eval_metric(m, static_cast<double>(q_cp), s.eval_stm_cp, s.target);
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
        out.sum_pred += pm.sum_pred;
        out.sum_pred2 += pm.sum_pred2;
        out.count += pm.count;
    }
    finalize_eval_metric(out);
    return out;
}

void print_sanity_table(const nnue::NnueWeights& qw) {
    static const std::pair<const char*, const char*> SANITY[] = {
        {"startpos WTM", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
        {"startpos BTM", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"},
        {"W+P WTM",      "rnbqkbnr/ppp1pppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
        {"W+P BTM",      "rnbqkbnr/ppp1pppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"},
        {"W+N WTM",      "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
        {"W+N BTM",      "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"},
        {"W+R WTM",      "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQk - 0 1"},
        {"W+R BTM",      "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQk - 0 1"},
        {"W+Q WTM",      "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
        {"W+Q BTM",      "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"},
        {"2R vs Q WTM",  "3qk3/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R w - - 0 1"},
        {"K+Q vs K WTM", "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1"},
        {"K+Q vs K BTM", "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1"},
        {"K+R vs K WTM", "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1"},
        {"K+R vs K BTM", "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1"},
        {"RookEnd WTM",  "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"},
    };
    Evaluator ev;
    nnue::NnueAccumulator acc{};
    if (qw.is_residual()) {
        std::cout << "\n--- Sanity Table (Classical vs Residual NNUE v3) ---\n";
        for (const auto& kv : SANITY) {
            Position p;
            p.set_fen(kv.second);
            int cl = ev.evaluate(p);
            nnue::refresh(qw, p, acc);
            int raw_res = nnue::evaluate(qw, acc, p.side_to_move(), bb::popcount(p.pieces()));
            int res = (std::abs(cl) >= nnue::residual_lazy_skip_cp(qw))
                ? 0
                : nnue::scale_clamp_residual(raw_res, 0, qw);
            int comb = cl + res;
            std::cout << std::left << std::setw(14) << kv.first
                      << " | cl=" << std::right << std::setw(6) << std::showpos << cl
                      << " | res=" << std::setw(5) << res
                      << " | comb=" << std::setw(6) << comb << std::noshowpos << "\n";
        }
        return;
    }
    std::cout << "\n--- Sanity Table (Classical vs NNUE v2) ---\n";
    for (const auto& kv : SANITY) {
        Position p;
        p.set_fen(kv.second);
        int cl = ev.evaluate(p);
        nnue::refresh(qw, p, acc);
        int nn = nnue::evaluate(qw, acc, p.side_to_move(), bb::popcount(p.pieces()));
        std::cout << std::left << std::setw(14) << kv.first << " | cl=" << std::right << std::setw(6) << std::showpos << cl
                  << " | nn=" << std::setw(6) << nn << " | diff=" << std::setw(5) << (nn - cl) << std::noshowpos << "\n";
    }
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
                  int min_ply,
                  int max_abs_cp,
                  int max_per_game,
                  size_t max_samples,
                  double eval_blend,
                  bool skip_see_filter,
                  bool measure_classical_val,
                  bool mirror_aug,
                  int king_buckets,
                  bool mirrored,
                  const nnue::NnueWeights* compare_weights,
                  std::vector<TrainSample>& samples,
                  std::vector<std::string>* seed_fens,
                  size_t max_seed_fens,
                  LoadStats& stats) {
    if (!pgn_gz_path.empty()) {
        std::string cmd = "gzip -dc " + shell_quote(pgn_gz_path);
        FILE* fp = popen(cmd.c_str(), "r");
        if (!fp) return false;
        bool ok = load_from_pgn_stream(fp, min_ply, max_abs_cp, max_per_game, max_samples,
                                       eval_blend, skip_see_filter, measure_classical_val, mirror_aug,
                                       king_buckets, mirrored, compare_weights,
                                       samples, seed_fens, max_seed_fens, stats);
        pclose(fp);
        return ok;
    }
    if (!pgn_path.empty()) {
        FILE* fp = std::fopen(pgn_path.c_str(), "r");
        if (!fp) return false;
        bool ok = load_from_pgn_stream(fp, min_ply, max_abs_cp, max_per_game, max_samples,
                                       eval_blend, skip_see_filter, measure_classical_val, mirror_aug,
                                       king_buckets, mirrored, compare_weights,
                                       samples, seed_fens, max_seed_fens, stats);
        std::fclose(fp);
        return ok;
    }
    return false;
}

struct TrainRunConfig {
    std::string out_path;
    std::string out_json;
    int epochs = 14;
    int batch_size = 2048;
    int threads = 2;
    uint64_t seed = 42;
    float lr = 0.004f;
    float weight_decay = 0.005f;
    float wd_shared = 0.01f;
    float wd_bucket = 0.12f;
    float bucket_lr_mult = 0.5f;
    bool use_mse_loss = true;
    bool residual_mode = true;
    bool v3_kb_mode = false;
    bool factorized = false;
    bool mirrored = false;
    bool use_qat = true;
    int eval_every = 1;
    int swa_epochs = 0;
};

template <int K, int H>
int run_training_loop_t(const TrainRunConfig& cfg,
                        const std::vector<TrainSample>& samples,
                        std::vector<uint32_t>& train_idx,
                        const std::vector<uint32_t>& val_gm_idx,
                        const std::vector<uint32_t>& val_sp_idx,
                        const LoadStats& lstats) {
    const bool use_fact = cfg.factorized && (K > 1);
    auto net = std::make_unique<FloatNnueT<K, H>>();
    auto qnet = std::make_unique<FloatNnueT<K, H>>();
    auto best_net = std::make_unique<FloatNnueT<K, H>>();
    auto swa_sum = (cfg.swa_epochs > 0) ? std::make_unique<FloatNnueT<K, H>>() : nullptr;
    auto swa_tmp = (cfg.swa_epochs > 0) ? std::make_unique<FloatNnueT<K, H>>() : nullptr;
    if (swa_sum) swa_sum->zero_all();
    int swa_count = 0;
    bool swa_selected = false;
    auto adam = std::make_unique<AdamStateT<K, H>>();
    net->init_random(cfg.seed, cfg.residual_mode, use_fact);
    adam->zero();

    std::vector<std::unique_ptr<GradAccumT<K, H>>> tgrads;
    for (int t = 0; t < cfg.threads; ++t) tgrads.push_back(std::make_unique<GradAccumT<K, H>>());

    std::vector<const float*> g_ftw_ptrs(static_cast<size_t>(cfg.threads));
    std::vector<const float*> g_ftb_ptrs(static_cast<size_t>(cfg.threads));
    std::vector<const float*> g_ow_ptrs(static_cast<size_t>(cfg.threads));
    // For factorized shared FT: each (thread, bucket) slice is a pointer into d_ft_w + kb * SHARED_TOTAL
    std::vector<const float*> g_shared_ptrs;
    for (int t = 0; t < cfg.threads; ++t) {
        g_ftw_ptrs[static_cast<size_t>(t)] = tgrads[static_cast<size_t>(t)]->d_ft_w;
        g_ftb_ptrs[static_cast<size_t>(t)] = tgrads[static_cast<size_t>(t)]->d_ft_b;
        g_ow_ptrs[static_cast<size_t>(t)] = &tgrads[static_cast<size_t>(t)]->d_out_w[0][0][0];
        if (use_fact) {
            for (int kb = 0; kb < K; ++kb) {
                g_shared_ptrs.push_back(tgrads[static_cast<size_t>(t)]->d_ft_w +
                                        static_cast<size_t>(kb) * static_cast<size_t>(INPUT_SIZE) * H);
            }
        }
    }

    ParallelPool pool(cfg.threads);

    auto combined_metric = [&](const EvalMetrics& vgm, const EvalMetrics& vsp) -> double {
        double mgm = cfg.use_mse_loss ? vgm.mse : vgm.bce;
        double msp = cfg.use_mse_loss ? vsp.mse : vsp.bce;
        if (vgm.count > 0 && vsp.count > 0) {
            return 0.85 * mgm + 0.15 * msp;
        }
        if (vgm.count > 0) return mgm;
        return msp;
    };

    double best_val_metric = 1e9;
    int best_epoch = 0;
    net->fold_and_quantize_shadow(*best_net, use_fact, true);

    std::mt19937_64 shuffle_rng(cfg.seed + 101);
    const size_t n_train = train_idx.size();
    const size_t steps_per_epoch = (n_train + static_cast<size_t>(cfg.batch_size) - 1) / static_cast<size_t>(cfg.batch_size);
    const size_t total_steps = static_cast<size_t>(cfg.epochs) * steps_per_epoch;
    const size_t warmup_steps = std::min<size_t>(steps_per_epoch / 2, 200);
    const float lr_min = cfg.lr * 0.02f;

    constexpr float BETA1 = 0.9f;
    constexpr float BETA2 = 0.999f;
    constexpr float EPS   = 1e-8f;
    constexpr size_t SHARED_TOTAL = static_cast<size_t>(INPUT_SIZE) * H;
    constexpr size_t FT_TOTAL = static_cast<size_t>(K) * SHARED_TOTAL;
    constexpr size_t OW_TOTAL = static_cast<size_t>(BUCKETS_V2) * 2ULL * H;
    size_t global_step = 0;

    auto t_train_start = std::chrono::steady_clock::now();

    for (int ep = 1; ep <= cfg.epochs; ++ep) {
        auto t_ep0 = std::chrono::steady_clock::now();
        std::shuffle(train_idx.begin(), train_idx.end(), shuffle_rng);

        double train_loss_sum = 0.0;
        std::vector<double> t_loss(static_cast<size_t>(cfg.threads), 0.0);

        for (size_t b_start = 0; b_start < n_train; b_start += static_cast<size_t>(cfg.batch_size)) {
            const size_t b_end = std::min(b_start + static_cast<size_t>(cfg.batch_size), n_train);
            const size_t b_len = b_end - b_start;
            ++global_step;

            float lr_now = cfg.lr;
            if (warmup_steps > 0 && global_step <= warmup_steps) {
                lr_now = cfg.lr * static_cast<float>(global_step) / static_cast<float>(warmup_steps);
            } else {
                double prog = static_cast<double>(global_step - warmup_steps) /
                              static_cast<double>(std::max<size_t>(1, total_steps - warmup_steps));
                prog = std::clamp(prog, 0.0, 1.0);
                lr_now = lr_min + 0.5f * (cfg.lr - lr_min) * static_cast<float>(1.0 + std::cos(PI_VAL * prog));
            }

            const FloatNnueT<K, H>* fwd_net = net.get();
            if (cfg.use_qat || use_fact) {
                net->fold_and_quantize_shadow_parallel(*qnet, use_fact, false, pool);
                fwd_net = qnet.get();
            }

            pool.run([&](int tid) {
                auto& g = *tgrads[static_cast<size_t>(tid)];
                g.zero();
                size_t lo = b_start + (b_len * static_cast<size_t>(tid)) / static_cast<size_t>(cfg.threads);
                size_t hi = b_start + (b_len * static_cast<size_t>(tid + 1)) / static_cast<size_t>(cfg.threads);
                double local_loss = 0.0;
                for (size_t k = lo; k < hi; ++k) {
                    local_loss += forward_backward_sample_t<K, H>(*fwd_net, samples[train_idx[k]], cfg.use_mse_loss, cfg.residual_mode, g);
                }
                t_loss[static_cast<size_t>(tid)] = local_loss;
            });

            for (int t = 0; t < cfg.threads; ++t) train_loss_sum += t_loss[static_cast<size_t>(t)];

            const float inv_bs = 1.0f / static_cast<float>(b_len);
            const float inv_b1_corr = 1.0f / (1.0f - std::pow(BETA1, static_cast<float>(global_step)));
            const float inv_b2_corr = 1.0f / (1.0f - std::pow(BETA2, static_cast<float>(global_step)));

            if (use_fact) {
                // Shared FT receives gradients from all K buckets (light wd_shared, full lr_now)
                pool.run([&](int tid) {
                    size_t lo = (SHARED_TOTAL * static_cast<size_t>(tid)) / static_cast<size_t>(cfg.threads);
                    size_t hi = (SHARED_TOTAL * static_cast<size_t>(tid + 1)) / static_cast<size_t>(cfg.threads);
                    lo &= ~size_t(7);
                    if (tid + 1 < cfg.threads) hi &= ~size_t(7);
                    adamw_update_slice(net->ft_shared, adam->m_ft_shared, adam->v_ft_shared, g_shared_ptrs,
                                       lo, hi - lo, inv_bs, lr_now, cfg.wd_shared,
                                       BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, FT_FLOAT_CLAMP);
                });
                // Bucket-specific deltas get stronger wd_bucket and reduced lr_bucket so rare endgame buckets never overfit
                const float lr_bucket = lr_now * cfg.bucket_lr_mult;
                pool.run([&](int tid) {
                    size_t lo = (FT_TOTAL * static_cast<size_t>(tid)) / static_cast<size_t>(cfg.threads);
                    size_t hi = (FT_TOTAL * static_cast<size_t>(tid + 1)) / static_cast<size_t>(cfg.threads);
                    lo &= ~size_t(7);
                    if (tid + 1 < cfg.threads) hi &= ~size_t(7);
                    adamw_update_slice(net->ft_w, adam->m_ft_w, adam->v_ft_w, g_ftw_ptrs,
                                       lo, hi - lo, inv_bs, lr_bucket, cfg.wd_bucket,
                                       BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, FT_FLOAT_CLAMP);
                });
            } else {
                pool.run([&](int tid) {
                    size_t lo = (FT_TOTAL * static_cast<size_t>(tid)) / static_cast<size_t>(cfg.threads);
                    size_t hi = (FT_TOTAL * static_cast<size_t>(tid + 1)) / static_cast<size_t>(cfg.threads);
                    lo &= ~size_t(7);
                    if (tid + 1 < cfg.threads) hi &= ~size_t(7);
                    adamw_update_slice(net->ft_w, adam->m_ft_w, adam->v_ft_w, g_ftw_ptrs,
                                       lo, hi - lo, inv_bs, lr_now, cfg.weight_decay,
                                       BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, FT_FLOAT_CLAMP);
                });
            }

            adamw_update_slice(net->ft_b, adam->m_ft_b, adam->v_ft_b, g_ftb_ptrs,
                               0, H, inv_bs, lr_now, 0.0f,
                               BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, FT_FLOAT_CLAMP);
            adamw_update_slice(&net->out_w[0][0][0], &adam->m_out_w[0][0][0], &adam->v_out_w[0][0][0], g_ow_ptrs,
                               0, OW_TOTAL, inv_bs, lr_now, use_fact ? cfg.wd_shared : cfg.weight_decay,
                               BETA1, BETA2, inv_b1_corr, inv_b2_corr, EPS, OUT_W_FLOAT_CLAMP);

            for (int b = 0; b < BUCKETS_V2; ++b) {
                float g_ob = 0.0f;
                for (int t = 0; t < cfg.threads; ++t) g_ob += tgrads[static_cast<size_t>(t)]->d_out_b[b];
                g_ob *= inv_bs;
                adam->m_out_b[b] = BETA1 * adam->m_out_b[b] + (1.0f - BETA1) * g_ob;
                adam->v_out_b[b] = BETA2 * adam->v_out_b[b] + (1.0f - BETA2) * g_ob * g_ob;
                float mhat_ob = adam->m_out_b[b] * inv_b1_corr;
                float vhat_ob = adam->v_out_b[b] * inv_b2_corr;
                net->out_b[b] = std::clamp(net->out_b[b] - lr_now * mhat_ob / (std::sqrt(vhat_ob) + EPS),
                                           -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP);
            }
        }

        auto t_ep1 = std::chrono::steady_clock::now();
        double ep_sec = std::chrono::duration<double>(t_ep1 - t_ep0).count();
        double pos_per_sec = static_cast<double>(n_train) / std::max(1e-6, ep_sec);
        double train_loss = train_loss_sum / static_cast<double>(n_train);

        if (swa_sum && ep > cfg.epochs - cfg.swa_epochs) {
            net->fold_unquantized(*swa_tmp, use_fact);
            swa_sum->add_accum(*swa_tmp);
            ++swa_count;
        }

        if (ep % cfg.eval_every == 0 || ep == cfg.epochs) {
            net->fold_and_quantize_shadow_parallel(*qnet, use_fact, true, pool);
            EvalMetrics vgm = evaluate_float_split_t<K, H>(*qnet, samples, val_gm_idx, cfg.residual_mode, cfg.v3_kb_mode, pool);
            EvalMetrics vsp = evaluate_float_split_t<K, H>(*qnet, samples, val_sp_idx, cfg.residual_mode, cfg.v3_kb_mode, pool);
            double metric = combined_metric(vgm, vsp);
            bool is_best = metric < best_val_metric;
            if (is_best) {
                best_val_metric = metric;
                best_epoch = ep;
                std::memcpy(best_net.get(), qnet.get(), sizeof(FloatNnueT<K, H>));
            }
            std::cout << "Epoch " << std::setw(2) << ep << "/" << cfg.epochs
                      << " | tr=" << std::fixed << std::setprecision(5) << train_loss
                      << " | gm_mse=" << std::setprecision(6) << vgm.mse
                      << " gm_rmse=" << std::setprecision(1) << vgm.rmse_cp
                      << " | sp_mse=" << std::setprecision(6) << vsp.mse
                      << " sp_rmse=" << std::setprecision(1) << vsp.rmse_cp
                      << " | " << std::setprecision(0) << pos_per_sec << " pos/s ("
                      << std::setprecision(1) << ep_sec << "s)"
                      << (is_best ? " *" : "") << "\n" << std::flush;
        }
    }

    if (swa_sum && swa_count >= 2) {
        swa_sum->scale_inplace(1.0f / static_cast<float>(swa_count));
        swa_sum->fold_and_quantize_shadow(*qnet, false, true);
        EvalMetrics swa_gm = evaluate_float_split_t<K, H>(*qnet, samples, val_gm_idx, cfg.residual_mode, cfg.v3_kb_mode, pool);
        EvalMetrics swa_sp = evaluate_float_split_t<K, H>(*qnet, samples, val_sp_idx, cfg.residual_mode, cfg.v3_kb_mode, pool);
        double swa_metric = combined_metric(swa_gm, swa_sp);
        if (swa_metric < best_val_metric) {
            best_val_metric = swa_metric;
            swa_selected = true;
            std::memcpy(best_net.get(), qnet.get(), sizeof(FloatNnueT<K, H>));
        }
        std::cout << "SWA   (last " << swa_count << " epochs)"
                  << " | gm_mse=" << std::fixed << std::setprecision(6) << swa_gm.mse
                  << " gm_rmse=" << std::setprecision(1) << swa_gm.rmse_cp
                  << " | sp_mse=" << std::setprecision(6) << swa_sp.mse
                  << " sp_rmse=" << std::setprecision(1) << swa_sp.rmse_cp
                  << (swa_selected ? " * [SELECTED]" : " [kept best epoch]") << "\n" << std::flush;
    }

    double train_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_train_start).count();

    best_net->clamp_weights();
    std::string export_err;
    if (!export_vnnue_atomic_t<K, H>(*best_net, cfg.out_path, cfg.residual_mode, cfg.v3_kb_mode, cfg.mirrored, &export_err)) {
        std::cerr << "Error exporting .vnnue: " << export_err << "\n";
        return 1;
    }

    std::string load_err;
    auto qw = nnue::load_weights(cfg.out_path, &load_err);
    if (!qw) {
        std::cerr << "Error reloading exported .vnnue: " << load_err << "\n";
        return 1;
    }

    const auto& parity_split = !val_gm_idx.empty() ? val_gm_idx : val_sp_idx;
    ParitySummary psum = verify_float_vs_quantized_t<K, H>(*qw, best_net.get(), samples, parity_split, 2000);
    EvalMetrics q_gm = evaluate_quantized_split(*qw, samples, val_gm_idx, pool);
    EvalMetrics q_sp = evaluate_quantized_split(*qw, samples, val_sp_idx, pool);
    nnue::ParityReport inc_rep = nnue::run_parity_check(qw, 10000);
    const size_t header_bytes = cfg.v3_kb_mode ? nnue::HEADER_BYTES_48
                                               : (cfg.residual_mode ? nnue::HEADER_BYTES_40 : nnue::HEADER_BYTES_36);
    const size_t file_bytes = header_bytes + (cfg.v3_kb_mode ? nnue::payload_bytes_v3(K, H, BUCKETS_V2)
                                                             : nnue::payload_bytes_v2(H, BUCKETS_V2));

    std::cout << "\n=== FINAL TRAINED NNUE "
              << (cfg.v3_kb_mode ? "v3-KB-RESIDUAL" : (cfg.residual_mode ? "v3-RESIDUAL" : "v2"))
              << " (" << K << "x768->" << H << ")x2->" << BUCKETS_V2
              << " (" << cfg.out_path << ", " << file_bytes << " B) ===\n"
              << "Best epoch      : " << best_epoch << "/" << cfg.epochs << " (train_sec="
              << std::fixed << std::setprecision(1) << train_sec << "s)\n"
              << std::setprecision(6)
              << "GM Val NNUE     : bce=" << q_gm.bce << " mse=" << q_gm.mse
              << " rmse=" << std::setprecision(1) << q_gm.rmse_cp << " std=" << q_gm.std_pred() << "\n"
              << std::setprecision(6)
              << "GM Val Classical: bce=" << lstats.classical_gm_val.bce << " mse=" << lstats.classical_gm_val.mse
              << " rmse=" << std::setprecision(1) << lstats.classical_gm_val.rmse_cp
              << " std=" << lstats.classical_gm_val.std_pred() << "\n";
    if (lstats.compare_gm_val.count > 0) {
        std::cout << std::setprecision(6)
                  << "GM Val Compare  : bce=" << lstats.compare_gm_val.bce << " mse=" << lstats.compare_gm_val.mse
                  << " rmse=" << std::setprecision(1) << lstats.compare_gm_val.rmse_cp
                  << " std=" << lstats.compare_gm_val.std_pred() << "\n";
    }
    std::cout << std::setprecision(6)
              << "SP Val NNUE     : bce=" << q_sp.bce << " mse=" << q_sp.mse
              << " rmse=" << std::setprecision(1) << q_sp.rmse_cp << " std=" << q_sp.std_pred() << "\n"
              << std::setprecision(6)
              << "SP Val Classical: bce=" << lstats.classical_sp_val.bce << " mse=" << lstats.classical_sp_val.mse
              << " rmse=" << std::setprecision(1) << lstats.classical_sp_val.rmse_cp
              << " std=" << lstats.classical_sp_val.std_pred() << "\n";
    if (lstats.compare_sp_val.count > 0) {
        std::cout << std::setprecision(6)
                  << "SP Val Compare  : bce=" << lstats.compare_sp_val.bce << " mse=" << lstats.compare_sp_val.mse
                  << " rmse=" << std::setprecision(1) << lstats.compare_sp_val.rmse_cp
                  << " std=" << lstats.compare_sp_val.std_pred() << "\n";
    }
    std::cout << "Parity (2000)   : max_diff=" << psum.max_float_int_diff << " cp"
              << " | mean_diff=" << std::setprecision(4) << psum.mean_float_int_diff << " cp"
              << " | simd_vs_scalar=" << psum.max_simd_scalar_diff
              << " | inc_10k=" << (inc_rep.passed ? "PASS" : "FAIL")
              << " | status=" << ((psum.passed && inc_rep.passed) ? "PASS" : "FAIL") << "\n";

    if (cfg.residual_mode) {
        std::cout << "\n--- Residual Scale/Clamp Validation Sweep ---\n";
        static constexpr int SWEEP[5][3] = {
            {5, 140, 500},
            {6, 180, 550},
            {7, 220, 600},
            {8, 240, 650},
            {8, 320, 700}
        };
        for (const auto& sw : SWEEP) {
            EvalMetrics s_gm = evaluate_quantized_split(*qw, samples, val_gm_idx, pool, sw[0], sw[1], sw[2]);
            EvalMetrics s_sp = evaluate_quantized_split(*qw, samples, val_sp_idx, pool, sw[0], sw[1], sw[2]);
            std::cout << "  scale=" << sw[0] << "/8 clamp=" << sw[1] << " skip=" << sw[2]
                      << " | gm_mse=" << std::fixed << std::setprecision(6) << s_gm.mse
                      << " gm_rmse=" << std::setprecision(1) << s_gm.rmse_cp
                      << " | sp_mse=" << std::setprecision(6) << s_sp.mse
                      << " sp_rmse=" << std::setprecision(1) << s_sp.rmse_cp << "\n";
        }
    }

    print_sanity_table(*qw);

    if (!cfg.out_json.empty()) {
        std::ofstream jf(cfg.out_json);
        if (jf) {
            jf << std::fixed << std::setprecision(6)
               << "{\n"
               << "  \"out_path\": \"" << cfg.out_path << "\",\n"
               << "  \"format_version\": " << (cfg.v3_kb_mode ? 3 : (cfg.residual_mode ? 3 : 2)) << ",\n"
               << "  \"king_buckets\": " << K << ",\n"
               << "  \"mirrored\": " << (cfg.mirrored ? "true" : "false") << ",\n"
               << "  \"residual\": " << (cfg.residual_mode ? "true" : "false") << ",\n"
               << "  \"hidden_size\": " << H << ",\n"
               << "  \"file_bytes\": " << file_bytes << ",\n"
               << "  \"arch\": \"(" << K << "x768->" << H << ")x2->8\",\n"
               << "  \"swa_epochs\": " << cfg.swa_epochs << ",\n"
               << "  \"swa_selected\": " << (swa_selected ? "true" : "false") << ",\n"
               << "  \"train_samples\": " << train_idx.size() << ",\n"
               << "  \"val_gm_samples\": " << val_gm_idx.size() << ",\n"
               << "  \"val_sp_samples\": " << val_sp_idx.size() << ",\n"
               << "  \"gm_val_mse\": " << q_gm.mse << ",\n"
               << "  \"gm_val_rmse_cp\": " << std::setprecision(2) << q_gm.rmse_cp << ",\n"
               << std::setprecision(6)
               << "  \"classical_gm_val_mse\": " << lstats.classical_gm_val.mse << ",\n"
               << "  \"compare_gm_val_mse\": " << lstats.compare_gm_val.mse << ",\n"
               << "  \"sp_val_mse\": " << q_sp.mse << ",\n"
               << "  \"sp_val_rmse_cp\": " << std::setprecision(2) << q_sp.rmse_cp << ",\n"
               << std::setprecision(6)
               << "  \"classical_sp_val_mse\": " << lstats.classical_sp_val.mse << ",\n"
               << "  \"compare_sp_val_mse\": " << lstats.compare_sp_val.mse << ",\n"
               << "  \"parity_max_diff_cp\": " << psum.max_float_int_diff << ",\n"
               << "  \"parity_simd_vs_scalar\": " << psum.max_simd_scalar_diff << ",\n"
               << "  \"parity_passed\": " << ((psum.passed && inc_rep.passed) ? "true" : "false") << "\n"
               << "}\n";
        }
    }

    return (psum.passed && inc_rep.passed) ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    bb::init();
    zobrist::init();

    std::vector<std::string> pgn_gz_paths;
    std::vector<std::string> pgn_paths;
    auto push_csv_paths = [](std::vector<std::string>& dst, const std::string& val) {
        size_t start = 0;
        while (start <= val.size()) {
            size_t comma = val.find(',', start);
            std::string item = (comma == std::string::npos) ? val.substr(start) : val.substr(start, comma - start);
            if (!item.empty()) dst.push_back(item);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    };
    std::string out_path = "/home/marvijo/data/vijo_nets/vijo-neo-v2.vnnue";
    std::string out_json;
    std::string verify_net_path;
    std::string selfplay_net_path;
    std::string compare_net_path;

    int epochs = 24;
    int hidden_size = HIDDEN_V2;
    int king_buckets = 1;
    bool mirrored = false;
    bool v3_kb_mode = false;
    bool factorized = false;
    int batch_size = 2048;
    int threads = 2;
    int min_ply = 6;
    int max_abs_cp = 2500;
    int max_per_game = 0;
    size_t max_samples = 0;
    size_t selfplay_samples = 500000;
    int selfplay_depth = 3;
    double selfplay_max_sec = 60.0;
    double sp_eval_blend = 0.70;
    size_t endgame_samples = 160000;
    int endgame_depth = 3;
    double endgame_max_sec = 25.0;
    size_t anchor_samples = 0;
    int sp_repeat = 3;
    int eg_repeat = 3;
    int verify_parity = 0;
    uint64_t seed = 42;
    float lr = 0.004f;
    float weight_decay = 1e-5f;
    float wd_shared = 0.01f;
    float wd_bucket = 0.08f;
    float bucket_lr_mult = 0.5f;
    double eval_blend = 0.95;
    bool use_mse_loss = false;
    bool residual_mode = false;
    bool skip_see_filter = false;
    bool measure_classical = true;
    bool mirror_aug = true;
    bool use_qat = true;
    int eval_every = 1;
    int swa_epochs = 0;

    bool out_set = false;
    bool epochs_set = false;
    bool swa_set = false;
    bool hidden_set = false;
    bool bs_set = false;
    bool lr_set = false;
    bool wd_set = false;
    bool blend_set = false;
    bool sp_blend_set = false;
    bool loss_set = false;
    bool sp_set = false;
    bool sp_depth_set = false;
    bool sp_sec_set = false;
    bool sp_rep_set = false;
    bool eg_set = false;
    bool anchor_set = false;
    bool mirrored_set = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (arg == "--pgn-gz") push_csv_paths(pgn_gz_paths, next());
        else if (arg == "--pgn") push_csv_paths(pgn_paths, next());
        else if (arg == "--out") { out_path = next(); out_set = true; }
        else if (arg == "--out-json") out_json = next();
        else if (arg == "--net") verify_net_path = next();
        else if (arg == "--selfplay-net") selfplay_net_path = next();
        else if (arg == "--compare-net") compare_net_path = next();
        else if (arg == "--epochs") { epochs = std::stoi(next()); epochs_set = true; }
        else if (arg == "--hidden") { hidden_size = std::stoi(next()); hidden_set = true; }
        else if (arg == "--v3") { v3_kb_mode = true; king_buckets = nnue::KING_BUCKETS_V3; if (!mirrored_set) mirrored = true; residual_mode = true; }
        else if (arg == "--factorized") { factorized = true; }
        else if (arg == "--wd-shared") { wd_shared = std::stof(next()); }
        else if (arg == "--wd-bucket") { wd_bucket = std::stof(next()); }
        else if (arg == "--bucket-lr-mult") { bucket_lr_mult = std::clamp(std::stof(next()), 0.05f, 2.0f); }
        else if (arg == "--king-buckets") { king_buckets = std::clamp(std::stoi(next()), 1, nnue::MAX_KING_BUCKETS); if (king_buckets > 1) v3_kb_mode = true; }
        else if (arg == "--mirrored") { mirrored = true; mirrored_set = true; }
        else if (arg == "--no-mirror") { mirrored = false; mirrored_set = true; }
        else if (arg == "--batch-size") { batch_size = std::max(32, std::stoi(next())); bs_set = true; }
        else if (arg == "-t" || arg == "--threads") threads = std::clamp(std::stoi(next()), 1, 4);
        else if (arg == "--min-ply") min_ply = std::max(0, std::stoi(next()));
        else if (arg == "--max-abs-cp") max_abs_cp = std::max(100, std::stoi(next()));
        else if (arg == "--max-per-game") max_per_game = std::max(0, std::stoi(next()));
        else if (arg == "--max-samples") max_samples = static_cast<size_t>(std::stoull(next()));
        else if (arg == "--selfplay-samples") { selfplay_samples = static_cast<size_t>(std::stoull(next())); sp_set = true; }
        else if (arg == "--selfplay-depth") { selfplay_depth = std::clamp(std::stoi(next()), 1, 6); sp_depth_set = true; }
        else if (arg == "--selfplay-max-sec") { selfplay_max_sec = std::stod(next()); sp_sec_set = true; }
        else if (arg == "--sp-eval-blend") { sp_eval_blend = std::clamp(std::stod(next()), 0.0, 1.0); sp_blend_set = true; }
        else if (arg == "--endgame-samples") { endgame_samples = static_cast<size_t>(std::stoull(next())); eg_set = true; }
        else if (arg == "--endgame-depth") endgame_depth = std::clamp(std::stoi(next()), 1, 6);
        else if (arg == "--endgame-max-sec") endgame_max_sec = std::stod(next());
        else if (arg == "--anchor-samples") { anchor_samples = static_cast<size_t>(std::stoull(next())); anchor_set = true; }
        else if (arg == "--sp-repeat") { sp_repeat = std::clamp(std::stoi(next()), 1, 10); sp_rep_set = true; }
        else if (arg == "--eg-repeat") eg_repeat = std::clamp(std::stoi(next()), 1, 10);
        else if (arg == "--lr") { lr = std::stof(next()); lr_set = true; }
        else if (arg == "--weight-decay") { weight_decay = std::stof(next()); wd_set = true; }
        else if (arg == "--eval-blend") { eval_blend = std::clamp(std::stod(next()), 0.0, 1.0); blend_set = true; }
        else if (arg == "--loss") {
            std::string lm = next();
            use_mse_loss = (lm == "mse");
            loss_set = true;
        }
        else if (arg == "--residual") residual_mode = true;
        else if (arg == "--no-residual") residual_mode = false;
        else if (arg == "--seed") seed = static_cast<uint64_t>(std::stoull(next()));
        else if (arg == "--skip-see-filter") skip_see_filter = true;
        else if (arg == "--no-classical-val") measure_classical = false;
        else if (arg == "--no-mirror-aug") mirror_aug = false;
        else if (arg == "--no-qat") use_qat = false;
        else if (arg == "--eval-every") eval_every = std::max(1, std::stoi(next()));
        else if (arg == "--swa-epochs") { swa_epochs = std::max(0, std::stoi(next())); swa_set = true; }
        else if (arg == "--verify-parity") verify_parity = std::stoi(next());
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: nnue_train_cpu (--pgn-gz <file> | --pgn <file>) [options]\n"
                      << "  --v3                      Train v3 Mirrored 8-King-Bucket WDL Residual NNUE ((8x768->256)x2->8)\n"
                      << "  --king-buckets <1|4|8>    King buckets per perspective (default: 1, --v3: 8)\n"
                      << "  --swa-epochs <N>          Average final N epochs (SWA) and auto-select best (default: 5 in --v3)\n"
                      << "  --residual                Train Residual NNUE (classical + clamped NNUE residual)\n"
                      << "  --hidden <128|256>        Hidden size per perspective (default: 256)\n"
                      << "  --out <path>              Output .vnnue path\n"
                      << "  --selfplay-net <path>     Optional .vnnue net used during self-play datagen\n"
                      << "  --compare-net <path>      Optional .vnnue net evaluated on same held-out val splits\n"
                      << "  --epochs <N>              Epochs\n"
                      << "  --batch-size <N>          Mini-batch size\n"
                      << "  -t, --threads <N>         Worker threads (default: 2)\n"
                      << "  --verify-parity <N>       Verify quantized parity on N positions (--net)\n";
            return 0;
        }
    }

    if (v3_kb_mode) {
        if (!out_set) out_path = "/home/marvijo/data/vijo_nets/vijo-neo-v6-8kb-res.vnnue";
        if (!hidden_set) hidden_size = nnue::HIDDEN_SIZE_V2;
        if (!epochs_set) epochs = 20;
        if (!swa_set) swa_epochs = (epochs >= 10) ? 5 : 0;
        if (!bs_set) batch_size = 4096;
        if (!lr_set) lr = 0.0045f;
        if (!wd_set) weight_decay = 0.003f;
        if (!blend_set) eval_blend = 0.80;      // wdl_lambda = 0.20 for GM games
        if (!sp_blend_set) sp_eval_blend = 0.70; // wdl_lambda = 0.30 for self-play
        if (!loss_set) use_mse_loss = true;
        if (!sp_set) selfplay_samples = 100000;
        if (!sp_depth_set) selfplay_depth = 5;
        if (!sp_sec_set) selfplay_max_sec = 65.0;
        if (!sp_rep_set) sp_repeat = 2;
        if (!eg_set) endgame_samples = 30000;
        if (!anchor_set) anchor_samples = 160000;
        if (mirrored) mirror_aug = false;
    } else if (residual_mode) {
        if (!out_set) out_path = "/home/marvijo/data/vijo_nets/vijo-neo-v4-res.vnnue";
        if (!hidden_set) hidden_size = nnue::HIDDEN_SIZE_V3;
        if (!epochs_set) epochs = 14;
        if (!lr_set) lr = 0.004f;
        if (!wd_set) weight_decay = 0.004f;
        if (!blend_set) eval_blend = 0.90;
        if (!loss_set) use_mse_loss = true;
        if (!sp_set) selfplay_samples = 0;
        if (!eg_set) endgame_samples = 0;
        if (!anchor_set) anchor_samples = 180000;
    }
    if (hidden_size != 128 && hidden_size != 256) {
        std::cerr << "Error: --hidden must be 128 or 256\n";
        return 1;
    }
    if (king_buckets != 1 && king_buckets != 4 && king_buckets != 8) {
        std::cerr << "Error: --king-buckets must be 1, 4, or 8\n";
        return 1;
    }

    if (verify_parity > 0) {
        std::string net_file = verify_net_path.empty() ? out_path : verify_net_path;
        std::string err;
        auto qw = nnue::load_weights(net_file, &err);
        if (!qw) {
            std::cerr << "PARITY FAIL: cannot load " << net_file << " (" << err << ")\n";
            return 1;
        }

        std::vector<TrainSample> psamples;
        LoadStats lstats;
        if (!pgn_gz_paths.empty() || !pgn_paths.empty()) {
            size_t cap = static_cast<size_t>(std::max(verify_parity * 2, 4000));
            for (const auto& p : pgn_gz_paths) {
                load_dataset(p, "", min_ply, max_abs_cp, 0, cap,
                             eval_blend, skip_see_filter, false, false,
                             qw->king_buckets, qw->mirrored, nullptr, psamples, nullptr, 0, lstats);
            }
            for (const auto& p : pgn_paths) {
                load_dataset("", p, min_ply, max_abs_cp, 0, cap,
                             eval_blend, skip_see_filter, false, false,
                             qw->king_buckets, qw->mirrored, nullptr, psamples, nullptr, 0, lstats);
            }
        } else {
            static const char* SEEDS[] = {
                Position::STARTPOS_FEN,
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1"
            };
            std::mt19937_64 rng(seed);
            int idx = 0;
            while (static_cast<int>(psamples.size()) < verify_parity) {
                Position pos;
                pos.set_fen(SEEDS[idx++ % 6]);
                for (int step = 0; step < 60 && static_cast<int>(psamples.size()) < verify_parity; ++step) {
                    TrainSample s;
                    extract_nnue_sample(pos, 0, 0.5f, 1.0, SPLIT_VAL_GM, s, false, 0, qw->king_buckets, qw->mirrored);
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
        ParitySummary psum = verify_float_vs_quantized_t<1, HIDDEN_V2>(*qw, nullptr, psamples, idxs, verify_parity);
        nnue::ParityReport inc_rep = nnue::run_parity_check(qw, 10000);

        std::cout << "PARITY_CHECK net=" << net_file
                  << " ver=" << qw->format_version
                  << " kb=" << qw->king_buckets
                  << " mirrored=" << (qw->mirrored ? 1 : 0)
                  << " residual=" << (qw->is_residual() ? 1 : 0)
                  << " arch=(" << qw->king_buckets << "x768->" << qw->hidden_size << ")x2->" << qw->out_buckets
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

    if (pgn_gz_paths.empty() && pgn_paths.empty() && selfplay_samples == 0) {
        std::cerr << "Error: specify --pgn-gz / --pgn and/or --selfplay-samples\n";
        return 1;
    }

    std::shared_ptr<const nnue::NnueWeights> compare_weights;
    if (!compare_net_path.empty()) {
        std::string cerr;
        compare_weights = nnue::load_weights(compare_net_path, &cerr);
        if (!compare_weights) {
            std::cerr << "[nnue_train_cpu] Warning: cannot load --compare-net " << compare_net_path << " (" << cerr << ")\n";
        }
    }

    auto t_start = std::chrono::steady_clock::now();
    std::vector<TrainSample> samples;
    samples.reserve(2000000);
    std::vector<std::string> seed_fens;
    seed_fens.reserve(24000);
    LoadStats lstats;

    std::cout << "[nnue_train_cpu] Starting NNUE "
              << (v3_kb_mode ? (factorized ? "v3-KB-FACTORIZED-RESIDUAL" : "v3-KB-RESIDUAL") : (residual_mode ? "v3-RESIDUAL" : "v2"))
              << " training (simd=" << nnue::simd_backend_name()
              << ", threads=" << threads
              << ", arch=(" << king_buckets << "x768->" << hidden_size << ")x2->" << BUCKETS_V2 << " SCReLU"
              << ", mirrored=" << (mirrored ? 1 : 0)
              << ", factorized=" << (factorized ? 1 : 0)
              << ", loss=" << (use_mse_loss ? "mse" : "bce")
              << ", gm_blend=" << eval_blend << ", sp_blend=" << sp_eval_blend
              << ", bs=" << batch_size << ", lr=" << lr
              << ", wd=" << weight_decay
              << ", wd_s=" << wd_shared << ", wd_b=" << wd_bucket << ", blr=" << bucket_lr_mult
              << ", swa=" << swa_epochs << ")...\n" << std::flush;

    if (!pgn_gz_paths.empty() || !pgn_paths.empty()) {
        size_t files_ok = 0;
        for (const auto& p : pgn_gz_paths) {
            size_t before = samples.size();
            if (load_dataset(p, "", min_ply, max_abs_cp, max_per_game,
                             max_samples, eval_blend, skip_see_filter, measure_classical, mirror_aug,
                             king_buckets, mirrored, compare_weights.get(),
                             samples, &seed_fens, 24000, lstats)) {
                ++files_ok;
                std::cout << "[nnue_train_cpu]   + " << p << " (+" << (samples.size() - before) << " samples)\n" << std::flush;
            } else {
                std::cerr << "[nnue_train_cpu] Warning: no samples loaded from " << p << "\n";
            }
        }
        for (const auto& p : pgn_paths) {
            size_t before = samples.size();
            if (load_dataset("", p, min_ply, max_abs_cp, max_per_game,
                             max_samples, eval_blend, skip_see_filter, measure_classical, mirror_aug,
                             king_buckets, mirrored, compare_weights.get(),
                             samples, &seed_fens, 24000, lstats)) {
                ++files_ok;
                std::cout << "[nnue_train_cpu]   + " << p << " (+" << (samples.size() - before) << " samples)\n" << std::flush;
            } else {
                std::cerr << "[nnue_train_cpu] Warning: no samples loaded from " << p << "\n";
            }
        }
        if (files_ok == 0) {
            std::cerr << "Error: failed to load PGN samples\n";
            return 1;
        }
        finalize_eval_metric(lstats.classical_gm_val);
        finalize_eval_metric(lstats.compare_gm_val);
        double gm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "[nnue_train_cpu] Loaded GM PGN (" << files_ok << " files): " << (lstats.train_gm + lstats.val_gm)
                  << " samples (" << lstats.train_gm << " train, " << lstats.val_gm << " val) in "
                  << std::fixed << std::setprecision(1) << gm_sec << "s (seed_fens=" << seed_fens.size() << ")\n"
                  << std::flush;
    }

    generate_selfplay_samples(selfplay_samples, selfplay_depth, selfplay_max_sec, threads,
                              seed + 1001, mirror_aug, sp_eval_blend, king_buckets, mirrored,
                              selfplay_net_path, compare_weights.get(), seed_fens, samples, lstats);

    generate_endgame_imbalance_samples(endgame_samples, endgame_depth, endgame_max_sec, threads,
                                       seed + 2002, mirror_aug, king_buckets, mirrored, selfplay_net_path, seed_fens, samples, lstats);

    if (anchor_samples > 0) {
        generate_residual_anchor_samples(anchor_samples, threads, seed + 3003, king_buckets, mirrored, seed_fens, samples, lstats);
    }

    if (lstats.classical_gm_val.count > 0) {
        std::cout << std::fixed << std::setprecision(6)
                  << "[nnue_train_cpu] Classical baseline (GM val " << lstats.classical_gm_val.count << "): "
                  << "bce=" << lstats.classical_gm_val.bce
                  << " mse=" << lstats.classical_gm_val.mse
                  << " rmse=" << std::setprecision(1) << lstats.classical_gm_val.rmse_cp
                  << " std=" << lstats.classical_gm_val.std_pred() << "\n" << std::flush;
    }
    if (lstats.compare_gm_val.count > 0) {
        std::cout << std::fixed << std::setprecision(6)
                  << "[nnue_train_cpu] Compare net       (GM val " << lstats.compare_gm_val.count << "): "
                  << "bce=" << lstats.compare_gm_val.bce
                  << " mse=" << lstats.compare_gm_val.mse
                  << " rmse=" << std::setprecision(1) << lstats.compare_gm_val.rmse_cp
                  << " std=" << lstats.compare_gm_val.std_pred() << "\n" << std::flush;
    }
    if (lstats.classical_sp_val.count > 0) {
        std::cout << std::fixed << std::setprecision(6)
                  << "[nnue_train_cpu] Classical baseline (SP val " << lstats.classical_sp_val.count << "): "
                  << "bce=" << lstats.classical_sp_val.bce
                  << " mse=" << lstats.classical_sp_val.mse
                  << " rmse=" << std::setprecision(1) << lstats.classical_sp_val.rmse_cp
                  << " std=" << lstats.classical_sp_val.std_pred() << "\n" << std::flush;
    }
    if (lstats.compare_sp_val.count > 0) {
        std::cout << std::fixed << std::setprecision(6)
                  << "[nnue_train_cpu] Compare net       (SP val " << lstats.compare_sp_val.count << "): "
                  << "bce=" << lstats.compare_sp_val.bce
                  << " mse=" << lstats.compare_sp_val.mse
                  << " rmse=" << std::setprecision(1) << lstats.compare_sp_val.rmse_cp
                  << " std=" << lstats.compare_sp_val.std_pred() << "\n" << std::flush;
    }

    std::vector<uint32_t> train_idx, val_gm_idx, val_sp_idx;
    std::array<size_t, BUCKETS_V2> bucket_counts{};
    std::array<size_t, nnue::MAX_KING_BUCKETS> kb_counts{};
    train_idx.reserve(samples.size() * 2);
    for (uint32_t i = 0; i < static_cast<uint32_t>(samples.size()); ++i) {
        if (samples[i].split == SPLIT_VAL_GM) val_gm_idx.push_back(i);
        else if (samples[i].split == SPLIT_VAL_SP) val_sp_idx.push_back(i);
        else {
            int reps = 1;
            if (samples[i].split == SPLIT_TRAIN_SP) reps = sp_repeat;
            else if (samples[i].split == SPLIT_TRAIN_EG) reps = eg_repeat;
            int kb_stm = (samples[i].count > 0) ? (static_cast<int>(samples[i].stm_feats[0]) / INPUT_SIZE) : 0;
            int kb_opp = (samples[i].count > 0) ? (static_cast<int>(samples[i].opp_feats[0]) / INPUT_SIZE) : 0;
            for (int r = 0; r < reps; ++r) {
                train_idx.push_back(i);
                ++bucket_counts[samples[i].bucket];
                if (kb_stm >= 0 && kb_stm < nnue::MAX_KING_BUCKETS) ++kb_counts[static_cast<size_t>(kb_stm)];
                if (kb_opp >= 0 && kb_opp < nnue::MAX_KING_BUCKETS) ++kb_counts[static_cast<size_t>(kb_opp)];
            }
        }
    }

    std::cout << "[nnue_train_cpu] Total train=" << train_idx.size()
              << " val_gm=" << val_gm_idx.size() << " val_sp=" << val_sp_idx.size()
              << " | buckets:";
    for (int b = 0; b < BUCKETS_V2; ++b) std::cout << " b" << b << "=" << bucket_counts[b];
    if (king_buckets > 1) {
        std::cout << " | kbs:";
        for (int kb = 0; kb < king_buckets; ++kb) std::cout << " k" << kb << "=" << kb_counts[static_cast<size_t>(kb)];
    }
    std::cout << "\n" << std::flush;

    if (train_idx.size() < 1000) {
        std::cerr << "Error: insufficient training samples\n";
        return 1;
    }

    TrainRunConfig cfg;
    cfg.out_path = out_path;
    cfg.out_json = out_json;
    cfg.epochs = epochs;
    cfg.batch_size = batch_size;
    cfg.threads = threads;
    cfg.seed = seed;
    cfg.lr = lr;
    cfg.weight_decay = weight_decay;
    cfg.wd_shared = wd_shared;
    cfg.wd_bucket = wd_bucket;
    cfg.bucket_lr_mult = bucket_lr_mult;
    cfg.use_mse_loss = use_mse_loss;
    cfg.residual_mode = residual_mode;
    cfg.v3_kb_mode = v3_kb_mode;
    cfg.factorized = factorized;
    cfg.mirrored = mirrored;
    cfg.use_qat = use_qat;
    cfg.eval_every = eval_every;
    cfg.swa_epochs = swa_epochs;

    if (king_buckets == 8) {
        if (hidden_size == 128) {
            return run_training_loop_t<8, 128>(cfg, samples, train_idx, val_gm_idx, val_sp_idx, lstats);
        }
        return run_training_loop_t<8, 256>(cfg, samples, train_idx, val_gm_idx, val_sp_idx, lstats);
    }
    if (king_buckets == 4) {
        if (hidden_size == 128) {
            return run_training_loop_t<4, 128>(cfg, samples, train_idx, val_gm_idx, val_sp_idx, lstats);
        }
        return run_training_loop_t<4, 256>(cfg, samples, train_idx, val_gm_idx, val_sp_idx, lstats);
    }
    if (hidden_size == 128) {
        return run_training_loop_t<1, 128>(cfg, samples, train_idx, val_gm_idx, val_sp_idx, lstats);
    }
    return run_training_loop_t<1, 256>(cfg, samples, train_idx, val_gm_idx, val_sp_idx, lstats);
}
