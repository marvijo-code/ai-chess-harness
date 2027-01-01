// Native C++20 self-play data generator for uci-vijo-neo NNUE v1.
// Compiles directly against ../src/{bitboard,zobrist,position,movegen,tt,eval,search}.cpp
// and emits packed 32-byte VijoTrainSample binary records.

#include "bitboard.hpp"
#include "movegen.hpp"
#include "position.hpp"
#include "search.hpp"
#include "tt.hpp"
#include "types.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

#pragma pack(push, 1)
struct VijoTrainSample {
    uint64_t occ;        // 8 bytes: occupied bitboard
    uint8_t pieces[16];  // 16 bytes: 4-bit nibbles for each set bit in occ (LSB order)
                         // 0..5 = White P/N/B/R/Q/K, 6..11 = Black P/N/B/R/Q/K
    int16_t score;       // 2 bytes: White-POV search score in cp
    uint8_t wdl;         // 1 byte: 0=Black win, 1=Draw, 2=White win
    uint8_t stm;         // 1 byte: 0=White, 1=Black
    uint8_t ply;         // 1 byte: game ply (clamped 0..255)
    uint8_t flags;       // 1 byte: reserved 0
    uint16_t extra;      // 2 bytes: reserved 0
};
#pragma pack(pop)

static_assert(sizeof(VijoTrainSample) == 32, "VijoTrainSample must be exactly 32 bytes");

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    int next_int(int bound) {
        return static_cast<int>(next() % static_cast<uint64_t>(bound));
    }
};

struct Config {
    int games = 100;
    int threads = 1;
    int depth = 0;         // 0 = unset
    uint64_t nodes = 0;    // 0 = unset
    int hash_mb = 8;
    uint64_t seed = 42;
    int random_plies = 8;
    int max_plies = 400;
    int min_sample_ply = 10;
    int win_adj_cp = 2500;
    int win_adj_plies = 4;
    int draw_adj_cp = 15;
    int draw_adj_plies = 10;
    int draw_adj_min_ply = 60;
    int max_sample_abs_cp = 3000;
    int progress_every = 20;
    bool resume = false;
    std::string eval_file;
    std::string out_path = "vijo_datagen.bin";
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --games N           Number of self-play games to generate (default: 100)\n"
        << "  --threads N         Worker threads (default: 1)\n"
        << "  --depth D           Fixed search depth per move (default: 6 if --nodes unset)\n"
        << "  --nodes N           Fixed node budget per move (default: 8000 if --depth unset)\n"
        << "  --hash-mb N         Transposition table MB per worker thread (default: 8)\n"
        << "  --seed N            PRNG seed (default: 42)\n"
        << "  --random-plies N    Random opening plies per game (default: 8)\n"
        << "  --max-plies N       Maximum plies before draw adjudication (default: 400)\n"
        << "  --eval-file PATH    Optional .vnnue eval file for iterative self-play\n"
        << "  --out PATH          Output 32-byte binary shard path\n"
        << "  --resume            Resume/append safely to an existing --out shard\n"
        << "  --progress-every N  Log progress every N games (default: 20, 0 = quiet)\n"
        << "  --help              Show this help message\n";
}

bool parse_args(int argc, char* argv[], Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--games") {
            const char* v = need_val("--games");
            if (!v) return false;
            cfg.games = std::max(1, std::atoi(v));
        } else if (arg == "--threads") {
            const char* v = need_val("--threads");
            if (!v) return false;
            cfg.threads = std::clamp(std::atoi(v), 1, 64);
        } else if (arg == "--depth") {
            const char* v = need_val("--depth");
            if (!v) return false;
            cfg.depth = std::clamp(std::atoi(v), 1, vijo::MAX_PLY - 1);
        } else if (arg == "--nodes") {
            const char* v = need_val("--nodes");
            if (!v) return false;
            cfg.nodes = static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--hash-mb") {
            const char* v = need_val("--hash-mb");
            if (!v) return false;
            cfg.hash_mb = std::clamp(std::atoi(v), 1, 1024);
        } else if (arg == "--seed") {
            const char* v = need_val("--seed");
            if (!v) return false;
            cfg.seed = static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--random-plies") {
            const char* v = need_val("--random-plies");
            if (!v) return false;
            cfg.random_plies = std::clamp(std::atoi(v), 0, 40);
        } else if (arg == "--max-plies") {
            const char* v = need_val("--max-plies");
            if (!v) return false;
            cfg.max_plies = std::clamp(std::atoi(v), 20, 1000);
        } else if (arg == "--eval-file") {
            const char* v = need_val("--eval-file");
            if (!v) return false;
            cfg.eval_file = v;
        } else if (arg == "--out") {
            const char* v = need_val("--out");
            if (!v) return false;
            cfg.out_path = v;
        } else if (arg == "--resume") {
            cfg.resume = true;
        } else if (arg == "--progress-every") {
            const char* v = need_val("--progress-every");
            if (!v) return false;
            cfg.progress_every = std::max(0, std::atoi(v));
        } else {
            std::cerr << "Error: unknown argument: " << arg << "\n";
            return false;
        }
    }

    if (cfg.depth == 0 && cfg.nodes == 0) {
        cfg.depth = 6;
        cfg.nodes = 8000;
    } else if (cfg.depth == 0) {
        cfg.depth = vijo::MAX_PLY - 1;
    }
    return true;
}

VijoTrainSample pack_sample(const vijo::Position& pos, int white_score_cp, int game_ply) {
    VijoTrainSample s{};
    vijo::Bitboard occ = pos.pieces();
    s.occ = occ;
    std::memset(s.pieces, 0, sizeof(s.pieces));

    vijo::Bitboard tmp = occ;
    int idx = 0;
    while (tmp && idx < 32) {
        vijo::Square sq = vijo::bb::pop_lsb(tmp);
        vijo::Piece p = pos.piece_on(sq);
        uint8_t nib = static_cast<uint8_t>(vijo::piece_index(p) & 0x0F);
        if ((idx & 1) == 0) {
            s.pieces[idx >> 1] |= nib;
        } else {
            s.pieces[idx >> 1] |= static_cast<uint8_t>(nib << 4);
        }
        ++idx;
    }

    int clamped_score = std::clamp(white_score_cp, -30000, 30000);
    s.score = static_cast<int16_t>(clamped_score);
    s.wdl = 1; // Backfilled when game terminates
    s.stm = static_cast<uint8_t>(pos.side_to_move() == vijo::WHITE ? 0 : 1);
    s.ply = static_cast<uint8_t>(std::clamp(game_ply, 0, 255));
    s.flags = 0;
    s.extra = 0;
    return s;
}

bool roll_random_opening(vijo::Position& pos, int random_plies, SplitMix64& rng) {
    for (int attempt = 0; attempt < 64; ++attempt) {
        pos.set_startpos();
        bool ok = true;
        for (int p = 0; p < random_plies; ++p) {
            vijo::MoveList moves;
            vijo::movegen::generate_legal(pos, moves);
            if (moves.count == 0) {
                ok = false;
                break;
            }
            vijo::Move m = moves.moves[rng.next_int(moves.count)];
            pos.make_move(m);
            if (pos.is_fifty_move_draw() || pos.is_insufficient_material() || pos.is_repetition(0)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            vijo::MoveList next_moves;
            vijo::movegen::generate_legal(pos, next_moves);
            if (next_moves.count > 0) {
                return true;
            }
        }
    }
    pos.set_startpos();
    return true;
}

struct GameOutcome {
    uint8_t wdl = 1; // 0=Black win, 1=Draw, 2=White win
    std::vector<VijoTrainSample> samples;
};

GameOutcome play_one_game(const Config& cfg,
                          vijo::Searcher& searcher,
                          vijo::TranspositionTable& tt,
                          SplitMix64& rng) {
    GameOutcome out;
    out.samples.reserve(96);

    vijo::Position pos;
    roll_random_opening(pos, cfg.random_plies, rng);

    tt.clear();
    searcher.clear();

    vijo::SearchLimits limits{};
    limits.depth = cfg.depth;
    limits.nodes = cfg.nodes;

    int win_streak_sign = 0;
    int win_streak_len = 0;
    int draw_streak_len = 0;
    uint8_t wdl = 1;

    while (pos.game_ply() < cfg.max_plies) {
        vijo::MoveList legal;
        vijo::movegen::generate_legal(pos, legal);
        if (legal.count == 0) {
            if (pos.in_check()) {
                wdl = (pos.side_to_move() == vijo::WHITE) ? 0 : 2;
            } else {
                wdl = 1;
            }
            break;
        }

        if (pos.is_fifty_move_draw() || pos.is_insufficient_material() || pos.is_repetition(0)) {
            wdl = 1;
            break;
        }

        const int ply = pos.game_ply();
        const bool in_chk = pos.in_check();

        vijo::SearchResult res = searcher.go(pos, limits, /*silent=*/true);
        if (res.best_move == vijo::MOVE_NONE || !pos.is_legal(res.best_move)) {
            res.best_move = legal.moves[0];
        }

        int stm_score = res.score;
        int white_score = (pos.side_to_move() == vijo::WHITE) ? stm_score : -stm_score;

        // Strictly filter to quiet positions:
        // !in_check, bestmove is non-capture/non-promotion, ply >= 10, |score| < 3000
        if (!in_chk &&
            !vijo::is_capture(res.best_move) &&
            !vijo::is_promotion(res.best_move) &&
            ply >= cfg.min_sample_ply &&
            std::abs(white_score) < cfg.max_sample_abs_cp &&
            vijo::bb::popcount(pos.pieces()) <= 32) {
            out.samples.push_back(pack_sample(pos, white_score, ply));
        }

        // Win/loss adjudication: |score| >= 2500 for 4 consecutive plies (same sign)
        if (std::abs(white_score) >= cfg.win_adj_cp) {
            int sign = (white_score > 0) ? 1 : -1;
            if (sign == win_streak_sign) {
                ++win_streak_len;
            } else {
                win_streak_sign = sign;
                win_streak_len = 1;
            }
            draw_streak_len = 0;
            if (win_streak_len >= cfg.win_adj_plies) {
                wdl = (sign > 0) ? 2 : 0;
                break;
            }
        } else {
            win_streak_sign = 0;
            win_streak_len = 0;
        }

        // Draw adjudication: |score| <= 15 for 10 consecutive plies after ply 60
        if (ply >= cfg.draw_adj_min_ply && std::abs(white_score) <= cfg.draw_adj_cp) {
            ++draw_streak_len;
            if (draw_streak_len >= cfg.draw_adj_plies) {
                wdl = 1;
                break;
            }
        } else {
            draw_streak_len = 0;
        }

        pos.make_move(res.best_move);
    }

    for (auto& sample : out.samples) {
        sample.wdl = wdl;
    }
    out.wdl = wdl;
    return out;
}

int get_pid_int() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

} // namespace

int main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        print_usage(argv[0]);
        return 2;
    }

    vijo::bb::init();
    vijo::zobrist::init();

    fs::path out_path(cfg.out_path);
    if (out_path.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(out_path.parent_path(), ec);
    }

    fs::path write_path = out_path;
    uint64_t existing_records = 0;
    std::ofstream fout;

    if (cfg.resume && fs::exists(out_path)) {
        std::error_code ec;
        auto fsize = fs::file_size(out_path, ec);
        if (!ec) {
            uint64_t aligned = (fsize / sizeof(VijoTrainSample)) * sizeof(VijoTrainSample);
            if (aligned != fsize) {
                fs::resize_file(out_path, aligned, ec);
            }
            existing_records = aligned / sizeof(VijoTrainSample);
        }
        fout.open(write_path, std::ios::binary | std::ios::app);
    } else {
        write_path = out_path;
        write_path += ".tmp." + std::to_string(get_pid_int());
        fout.open(write_path, std::ios::binary | std::ios::trunc);
    }

    if (!fout.is_open()) {
        std::cerr << "Error: cannot open output file: " << write_path.string() << "\n";
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();

    std::atomic<int> next_game{0};
    std::atomic<int> finished_games{0};
    std::atomic<uint64_t> total_positions{0};
    std::atomic<uint64_t> white_wins{0};
    std::atomic<uint64_t> draws{0};
    std::atomic<uint64_t> black_wins{0};
    std::atomic<bool> io_error{false};
    std::mutex io_mutex;

    auto worker_fn = [&](int tid) {
        vijo::TranspositionTable tt;
        tt.resize(static_cast<size_t>(cfg.hash_mb));
        std::atomic<bool> stop_flag{false};
        vijo::Searcher searcher(tt, stop_flag);
        searcher.set_threads(1);
        if (!cfg.eval_file.empty()) {
            if (!searcher.set_eval_file(cfg.eval_file)) {
                std::lock_guard<std::mutex> lk(io_mutex);
                std::cerr << "Warning: worker " << tid
                          << " failed to load eval file: " << cfg.eval_file << "\n";
            }
        }

        while (true) {
            if (io_error.load(std::memory_order_relaxed)) break;
            int g = next_game.fetch_add(1, std::memory_order_relaxed);
            if (g >= cfg.games) break;

            uint64_t game_seed = cfg.seed ^ (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL)
                                          ^ (static_cast<uint64_t>(tid + 1) * 0xD1B54A32D192ED03ULL);
            SplitMix64 rng(game_seed);

            GameOutcome res = play_one_game(cfg, searcher, tt, rng);

            if (res.wdl == 2) white_wins.fetch_add(1, std::memory_order_relaxed);
            else if (res.wdl == 0) black_wins.fetch_add(1, std::memory_order_relaxed);
            else draws.fetch_add(1, std::memory_order_relaxed);

            uint64_t pos_now = total_positions.fetch_add(
                                   static_cast<uint64_t>(res.samples.size()),
                                   std::memory_order_relaxed) +
                               static_cast<uint64_t>(res.samples.size());
            int done = finished_games.fetch_add(1, std::memory_order_relaxed) + 1;

            {
                std::lock_guard<std::mutex> lk(io_mutex);
                if (!res.samples.empty()) {
                    fout.write(reinterpret_cast<const char*>(res.samples.data()),
                               static_cast<std::streamsize>(res.samples.size() * sizeof(VijoTrainSample)));
                    if (!fout.good()) {
                        io_error.store(true, std::memory_order_relaxed);
                        std::cerr << "Error: write failure to " << write_path.string() << "\n";
                        break;
                    }
                }
                if (cfg.progress_every > 0 && (done % cfg.progress_every == 0 || done == cfg.games)) {
                    fout.flush();
                    double secs = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
                    double pos_per_sec = (secs > 1e-6) ? (static_cast<double>(pos_now) / secs) : 0.0;
                    std::cout << "[vijo_datagen] games=" << done << "/" << cfg.games
                              << " positions=" << pos_now
                              << " wdl=" << white_wins.load() << "/" << draws.load() << "/" << black_wins.load()
                              << " elapsed=" << std::fixed << std::setprecision(2) << secs << "s"
                              << " speed=" << std::fixed << std::setprecision(1) << pos_per_sec << " pos/s\n"
                              << std::flush;
                }
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(cfg.threads));
    for (int t = 0; t < cfg.threads; ++t) {
        workers.emplace_back(worker_fn, t);
    }
    for (auto& th : workers) {
        if (th.joinable()) th.join();
    }

    fout.flush();
    fout.close();

    if (io_error.load()) {
        return 1;
    }

    if (write_path != out_path) {
        std::error_code ec;
        fs::rename(write_path, out_path, ec);
        if (ec) {
            std::cerr << "Error: atomic rename failed (" << ec.message() << "): "
                      << write_path.string() << " -> " << out_path.string() << "\n";
            return 1;
        }
    }

    const double total_secs = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
    const uint64_t new_pos = total_positions.load();
    const uint64_t total_file_records = existing_records + new_pos;
    const double pos_per_sec = (total_secs > 1e-6) ? (static_cast<double>(new_pos) / total_secs) : 0.0;

    std::cout << "[vijo_datagen] DONE out=" << out_path.string()
              << " games=" << finished_games.load()
              << " new_positions=" << new_pos
              << " total_records=" << total_file_records
              << " bytes=" << (total_file_records * sizeof(VijoTrainSample))
              << " wdl=" << white_wins.load() << "/" << draws.load() << "/" << black_wins.load()
              << " elapsed=" << std::fixed << std::setprecision(2) << total_secs << "s"
              << " speed=" << std::fixed << std::setprecision(1) << pos_per_sec << " pos/s\n";
    return 0;
}
