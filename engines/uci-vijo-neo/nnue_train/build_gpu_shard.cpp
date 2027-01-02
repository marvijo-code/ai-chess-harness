// Fast C++20 multi-source NNUE training shard builder for uci-vijo-neo.
// Combines Lichess deep-evaluation JSONL streams and GM/master PGN [%eval] archives
// into deduplicated, shuffled 32-byte VijoTrainSample train + held-out val shards.
//
// Record layout (32 bytes, little-endian, matching format.py & datagen.cpp):
//   occ:    uint64   bitboard of occupied squares (a1=0..h8=63)
//   pieces: uint8[16] 4-bit nibbles in occ LSB order (0..5 White P..K, 6..11 Black P..K)
//   score:  int16    White-POV centipawn evaluation
//   wdl:    uint8    0=Black win, 1=Draw, 2=White win, 255=eval-only (no game result)
//   stm:    uint8    0=White, 1=Black
//   ply:    uint8    game ply clamped 0..255 (0 for standalone FEN evals)
//   flags:  uint8    bit 0 = has White-POV classical_cp in extra; bit 1 = lichess eval source
//   extra:  int16    White-POV classical_cp from vijo::Evaluator (when flags & 1)

#include "bitboard.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "position.hpp"
#include "types.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#ifndef _WIN32
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

#pragma pack(push, 1)
struct VijoTrainSample {
    uint64_t occ;
    uint8_t pieces[16];
    int16_t score;
    uint8_t wdl;
    uint8_t stm;
    uint8_t ply;
    uint8_t flags;
    int16_t extra;
};
#pragma pack(pop)

static_assert(sizeof(VijoTrainSample) == 32, "VijoTrainSample must be 32 bytes");

constexpr uint8_t WDL_EVAL_ONLY = 255;
constexpr uint8_t SAMPLE_FLAG_HAS_CLASSICAL = 1;
constexpr uint8_t SAMPLE_FLAG_LICHESS_EVAL = 2;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// Flat open-addressing 64-bit hash set for fast zero-overlap deduplication.
class HashSet64 {
public:
    explicit HashSet64(uint32_t log2_slots = 24)
        : mask_((1ULL << log2_slots) - 1ULL), table_(1ULL << log2_slots, 0ULL) {}

    bool insert(uint64_t key) {
        if (key == 0ULL) key = 0x9E3779B97F4A7C15ULL;
        if (count_ * 10ULL >= table_.size() * 7ULL) {
            return true; // Safety guard if table nears 70% load
        }
        uint64_t idx = (key ^ (key >> 33)) & mask_;
        while (true) {
            uint64_t cur = table_[idx];
            if (cur == 0ULL) {
                table_[idx] = key;
                ++count_;
                return true;
            }
            if (cur == key) return false;
            idx = (idx + 1ULL) & mask_;
        }
    }

    size_t size() const { return count_; }

private:
    uint64_t mask_;
    std::vector<uint64_t> table_;
    size_t count_ = 0;
};

struct InputStream {
    FILE* fp = nullptr;
    bool owned = false;
#ifndef _WIN32
    pid_t child_pid = -1;
#endif

    bool open(const std::string& path) {
        if (path == "-") {
            fp = stdin;
            owned = false;
            return true;
        }
        auto ends_with = [](const std::string& s, const char* suf) {
            size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
#ifndef _WIN32
        const char* prog = nullptr;
        if (ends_with(path, ".gz")) prog = "gzip";
        else if (ends_with(path, ".zst")) prog = "zstd";
        if (prog != nullptr) {
            int pfd[2];
            if (pipe(pfd) != 0) return false;
            pid_t pid = fork();
            if (pid < 0) {
                close(pfd[0]);
                close(pfd[1]);
                return false;
            }
            if (pid == 0) {
                dup2(pfd[1], STDOUT_FILENO);
                close(pfd[0]);
                close(pfd[1]);
                execlp(prog, prog, "-dc", path.c_str(), static_cast<char*>(nullptr));
                _exit(127);
            }
            close(pfd[1]);
            fp = fdopen(pfd[0], "rb");
            if (!fp) {
                close(pfd[0]);
                waitpid(pid, nullptr, 0);
                return false;
            }
            child_pid = pid;
            owned = true;
            return true;
        }
#endif
        fp = std::fopen(path.c_str(), "rb");
        owned = (fp != nullptr);
        return fp != nullptr;
    }

    void close_stream() {
        if (owned && fp) {
            std::fclose(fp);
        }
        fp = nullptr;
        owned = false;
#ifndef _WIN32
        if (child_pid > 0) {
            waitpid(child_pid, nullptr, 0);
            child_pid = -1;
        }
#endif
    }

    ~InputStream() { close_stream(); }
};

inline int output_bucket_8(int pc) {
    int b = (std::max(pc, 2) - 2) / 4;
    return std::clamp(b, 0, 7);
}

inline VijoTrainSample pack_position(const vijo::Position& pos, int white_cp, uint8_t white_wdl,
                                     int ply, uint8_t flags, int white_classical_cp) {
    VijoTrainSample s{};
    vijo::Bitboard occ = pos.pieces();
    s.occ = occ;
    int idx = 0;
    vijo::Bitboard bb = occ;
    while (bb && idx < 32) {
        vijo::Square sq = vijo::bb::pop_lsb(bb);
        vijo::Piece p = pos.piece_on(sq);
        int pt = static_cast<int>(vijo::piece_type(p)) - 1;
        int col = (vijo::piece_color(p) == vijo::WHITE) ? 0 : 1;
        uint8_t nib = static_cast<uint8_t>(col * 6 + pt);
        if ((idx & 1) == 0) {
            s.pieces[idx >> 1] = nib;
        } else {
            s.pieces[idx >> 1] |= static_cast<uint8_t>(nib << 4);
        }
        ++idx;
    }
    s.score = static_cast<int16_t>(std::clamp(white_cp, -30000, 30000));
    s.wdl = white_wdl;
    s.stm = (pos.side_to_move() == vijo::WHITE) ? 0 : 1;
    s.ply = static_cast<uint8_t>(std::clamp(ply, 0, 255));
    s.flags = flags;
    s.extra = static_cast<int16_t>(std::clamp(white_classical_cp, -30000, 30000));
    return s;
}

struct FastFenParsed {
    uint64_t occ = 0;
    uint8_t pieces[16] = {};
    uint64_t hash = 0;
    uint8_t stm = 0;
    int pc = 0;
    bool in_check = false;
};

// Zero-allocation fast FEN parser + bitboard check detector (~120ns/pos vs ~7us for set_fen+eval).
bool parse_fen_fast(std::string_view fen, FastFenParsed& out) {
    vijo::Bitboard occ = 0;
    vijo::Bitboard by_color[2] = {0, 0};
    vijo::Bitboard by_type[7] = {0, 0, 0, 0, 0, 0, 0};
    uint8_t nib_at[64];
    int wk_cnt = 0, bk_cnt = 0;
    vijo::Square wksq = vijo::SQ_NONE, bksq = vijo::SQ_NONE;
    uint64_t h = 0;

    int r = 7, f = 0;
    size_t i = 0;
    const size_t n = fen.size();
    while (i < n && fen[i] != ' ') {
        char ch = fen[i++];
        if (ch == '/') {
            if (f != 8) return false;
            --r;
            f = 0;
        } else if (ch >= '1' && ch <= '8') {
            f += ch - '0';
            if (f > 8) return false;
        } else {
            if (r < 0 || f >= 8) return false;
            int col = 0;
            int pt = 0; // 0..5 = P..K
            vijo::Piece vp = vijo::NO_PIECE;
            switch (ch) {
                case 'P': col = 0; pt = 0; vp = vijo::W_PAWN; break;
                case 'N': col = 0; pt = 1; vp = vijo::W_KNIGHT; break;
                case 'B': col = 0; pt = 2; vp = vijo::W_BISHOP; break;
                case 'R': col = 0; pt = 3; vp = vijo::W_ROOK; break;
                case 'Q': col = 0; pt = 4; vp = vijo::W_QUEEN; break;
                case 'K': col = 0; pt = 5; vp = vijo::W_KING; ++wk_cnt; break;
                case 'p': col = 1; pt = 0; vp = vijo::B_PAWN; break;
                case 'n': col = 1; pt = 1; vp = vijo::B_KNIGHT; break;
                case 'b': col = 1; pt = 2; vp = vijo::B_BISHOP; break;
                case 'r': col = 1; pt = 3; vp = vijo::B_ROOK; break;
                case 'q': col = 1; pt = 4; vp = vijo::B_QUEEN; break;
                case 'k': col = 1; pt = 5; vp = vijo::B_KING; ++bk_cnt; break;
                default: return false;
            }
            vijo::Square sq = vijo::make_square(f, r);
            vijo::Bitboard sq_bb = vijo::bb::square_bb(sq);
            occ |= sq_bb;
            by_color[col] |= sq_bb;
            by_type[pt + 1] |= sq_bb;
            nib_at[sq] = static_cast<uint8_t>(col * 6 + pt);
            h ^= vijo::zobrist::PIECE_KEY[vp][sq];
            if (pt == 5) {
                if (col == 0) wksq = sq;
                else bksq = sq;
            }
            ++f;
        }
    }
    if (r != 0 || f != 8 || wk_cnt != 1 || bk_cnt != 1) return false;
    while (i < n && fen[i] == ' ') ++i;
    if (i >= n) return false;
    uint8_t stm = 0;
    if (fen[i] == 'w') stm = 0;
    else if (fen[i] == 'b') { stm = 1; h ^= vijo::zobrist::SIDE_KEY; }
    else return false;

    int pc = vijo::bb::popcount(occ);
    if (pc < 4 || pc > 32) return false;

    // Fast bitboard in-check detection for side to move
    vijo::Color us = (stm == 0) ? vijo::WHITE : vijo::BLACK;
    vijo::Color them = ~us;
    vijo::Square ksq = (stm == 0) ? wksq : bksq;
    vijo::Bitboard enemy = by_color[them];
    bool chk = ((vijo::bb::PAWN_ATTACKS[us][ksq] & enemy & by_type[vijo::PAWN]) != 0) ||
               ((vijo::bb::KNIGHT_ATTACKS[ksq] & enemy & by_type[vijo::KNIGHT]) != 0) ||
               ((vijo::bb::KING_ATTACKS[ksq] & enemy & by_type[vijo::KING]) != 0) ||
               ((vijo::bb::bishop_attacks(ksq, occ) & enemy & (by_type[vijo::BISHOP] | by_type[vijo::QUEEN])) != 0) ||
               ((vijo::bb::rook_attacks(ksq, occ) & enemy & (by_type[vijo::ROOK] | by_type[vijo::QUEEN])) != 0);

    out.occ = occ;
    out.stm = stm;
    out.pc = pc;
    out.hash = h;
    out.in_check = chk;
    std::memset(out.pieces, 0, sizeof(out.pieces));
    vijo::Bitboard bb = occ;
    int idx = 0;
    while (bb) {
        vijo::Square sq = vijo::bb::pop_lsb(bb);
        uint8_t nib = nib_at[sq];
        if ((idx & 1) == 0) out.pieces[idx >> 1] = nib;
        else out.pieces[idx >> 1] |= static_cast<uint8_t>(nib << 4);
        ++idx;
    }
    return true;
}

// Fast JSONL parser for Lichess eval DB lines:
// {"fen":"...","evals":[{"pvs":[{"cp":69,...}],...,"depth":46},...]}
bool parse_lichess_eval_line(const char* line, size_t len, std::string_view& fen_out,
                             int& best_depth_out, int& best_cp_out) {
    std::string_view sv(line, len);
    size_t fen_key = sv.find("\"fen\":\"");
    if (fen_key == std::string_view::npos) return false;
    size_t fen_start = fen_key + 7;
    size_t fen_end = sv.find('"', fen_start);
    if (fen_end == std::string_view::npos || fen_end <= fen_start) return false;
    fen_out = sv.substr(fen_start, fen_end - fen_start);

    size_t evals_pos = sv.find("\"evals\":[", fen_end);
    if (evals_pos == std::string_view::npos) return false;

    int best_depth = -1;
    int best_cp = 0;
    bool found_cp = false;

    size_t cursor = evals_pos + 9;
    while (cursor < len) {
        size_t pvs_pos = sv.find("\"pvs\":[{", cursor);
        if (pvs_pos == std::string_view::npos) break;
        size_t pv0_start = pvs_pos + 8;
        size_t pv0_end = sv.find('}', pv0_start);
        if (pv0_end == std::string_view::npos) break;

        std::string_view pv0 = sv.substr(pv0_start, pv0_end - pv0_start);
        // Find next "depth": belonging to this eval object (after pvs array closes)
        size_t pvs_close = sv.find("]", pv0_end);
        if (pvs_close == std::string_view::npos) break;
        size_t depth_pos = sv.find("\"depth\":", pvs_close);
        if (depth_pos == std::string_view::npos) break;

        const char* dp = line + depth_pos + 8;
        char* dend = nullptr;
        long depth_val = std::strtol(dp, &dend, 10);
        if (dend == dp) {
            cursor = depth_pos + 8;
            continue;
        }
        cursor = static_cast<size_t>(dend - line);

        // Skip mate evaluations
        if (pv0.find("\"mate\":") != std::string_view::npos) {
            continue;
        }
        size_t cp_pos = pv0.find("\"cp\":");
        if (cp_pos == std::string_view::npos) {
            continue;
        }
        const char* cp_ptr = pv0.data() + cp_pos + 5;
        char* cp_end = nullptr;
        long cp_val = std::strtol(cp_ptr, &cp_end, 10);
        if (cp_end == cp_ptr) continue;

        if (!found_cp || static_cast<int>(depth_val) > best_depth) {
            best_depth = static_cast<int>(depth_val);
            best_cp = static_cast<int>(cp_val);
            found_cp = true;
        }
    }

    if (!found_cp) return false;
    best_depth_out = best_depth;
    best_cp_out = best_cp;
    return true;
}

// Parse [%eval ...] inside a PGN comment. Returns false if missing or mate.
bool parse_pgn_eval_comment(std::string_view comment, int& white_cp_out) {
    size_t pos = comment.find("[%eval");
    if (pos == std::string_view::npos) return false;
    pos += 6;
    while (pos < comment.size() && (comment[pos] == ' ' || comment[pos] == '\t')) ++pos;
    if (pos >= comment.size()) return false;
    if (comment[pos] == '#' || (pos + 1 < comment.size() && comment[pos + 1] == '#')) {
        return false; // mate score
    }
    char buf[32];
    size_t n = 0;
    while (pos + n < comment.size() && n + 1 < sizeof(buf)) {
        char c = comment[pos + n];
        if (c == ']' || c == ' ' || c == '\t' || c == '\r' || c == '\n') break;
        buf[n++] = c;
    }
    buf[n] = '\0';
    if (n == 0) return false;
    char* endp = nullptr;
    double pawns = std::strtod(buf, &endp);
    if (endp == buf || !std::isfinite(pawns)) return false;
    double cp_d = std::round(pawns * 100.0);
    if (cp_d < -25000.0 || cp_d > 25000.0) return false;
    white_cp_out = static_cast<int>(cp_d);
    return true;
}

// Match a SAN move string against legal moves in pos.
vijo::Move parse_san_move(const vijo::Position& pos, std::string_view raw) {
    while (!raw.empty() && (raw.back() == '+' || raw.back() == '#' || raw.back() == '!' || raw.back() == '?')) {
        raw.remove_suffix(1);
    }
    if (raw.empty()) return vijo::MOVE_NONE;

    vijo::MoveList list;
    vijo::movegen::generate_legal(pos, list);

    if (raw == "O-O" || raw == "0-0") {
        for (int i = 0; i < list.count; ++i) {
            if (vijo::move_flag(list.moves[i]) == vijo::MF_KING_CASTLE) return list.moves[i];
        }
        return vijo::MOVE_NONE;
    }
    if (raw == "O-O-O" || raw == "0-0-0") {
        for (int i = 0; i < list.count; ++i) {
            if (vijo::move_flag(list.moves[i]) == vijo::MF_QUEEN_CASTLE) return list.moves[i];
        }
        return vijo::MOVE_NONE;
    }

    // Promotion suffix (=Q, =R, =B, =N)
    vijo::PieceType promo_pt = vijo::NO_PIECE_TYPE;
    if (raw.size() >= 2 && raw[raw.size() - 2] == '=') {
        char pc = raw.back();
        if (pc == 'Q' || pc == 'q') promo_pt = vijo::QUEEN;
        else if (pc == 'R' || pc == 'r') promo_pt = vijo::ROOK;
        else if (pc == 'B' || pc == 'b') promo_pt = vijo::BISHOP;
        else if (pc == 'N' || pc == 'n') promo_pt = vijo::KNIGHT;
        raw.remove_suffix(2);
    }

    if (raw.size() < 2) return vijo::MOVE_NONE;

    vijo::PieceType pt = vijo::PAWN;
    size_t idx = 0;
    char first = raw[0];
    if (first == 'K') { pt = vijo::KING; idx = 1; }
    else if (first == 'Q') { pt = vijo::QUEEN; idx = 1; }
    else if (first == 'R') { pt = vijo::ROOK; idx = 1; }
    else if (first == 'B') { pt = vijo::BISHOP; idx = 1; }
    else if (first == 'N') { pt = vijo::KNIGHT; idx = 1; }

    // Filter out 'x' into clean middle+dest buffer
    char clean[16];
    size_t clen = 0;
    for (size_t i = idx; i < raw.size() && clen < sizeof(clean); ++i) {
        if (raw[i] != 'x' && raw[i] != ':') clean[clen++] = raw[i];
    }
    if (clen < 2) return vijo::MOVE_NONE;

    char df = clean[clen - 2];
    char dr = clean[clen - 1];
    if (df < 'a' || df > 'h' || dr < '1' || dr > '8') return vijo::MOVE_NONE;
    vijo::Square to_sq = vijo::make_square(df - 'a', dr - '1');

    int from_file = -1;
    int from_rank = -1;
    for (size_t i = 0; i + 2 < clen; ++i) {
        char c = clean[i];
        if (c >= 'a' && c <= 'h') from_file = c - 'a';
        else if (c >= '1' && c <= '8') from_rank = c - '1';
    }

    for (int i = 0; i < list.count; ++i) {
        vijo::Move m = list.moves[i];
        if (vijo::move_to(m) != to_sq) continue;
        vijo::Square fsq = vijo::move_from(m);
        if (vijo::piece_type(pos.piece_on(fsq)) != pt) continue;
        if (from_file >= 0 && vijo::file_of(fsq) != from_file) continue;
        if (from_rank >= 0 && vijo::rank_of(fsq) != from_rank) continue;
        if (promo_pt != vijo::NO_PIECE_TYPE) {
            if (!vijo::is_promotion(m) || vijo::promo_piece_type(m) != promo_pt) continue;
        } else {
            if (vijo::is_promotion(m)) continue;
        }
        return m;
    }
    return vijo::MOVE_NONE;
}

struct Config {
    std::vector<std::string> pgn_paths;
    std::vector<std::string> lichess_eval_paths;
    std::string train_out;
    std::string val_out;
    size_t target_train = 5000000;
    size_t target_val = 50000;
    size_t pgn_max_samples = 1200000;
    size_t pgn_max_per_game = 60;
    int pgn_min_ply = 6;
    int pgn_min_elo = 0;
    int min_depth = 18;
    int max_abs_cp = 2000;
    bool skip_checks = true;
    bool pgn_skip_captures = true;
    bool lichess_classical = false;
    int max_seconds = 0;
    uint64_t seed = 42;
};

struct Stats {
    size_t pgn_games_seen = 0;
    size_t pgn_games_used = 0;
    size_t pgn_train = 0;
    size_t pgn_val = 0;
    size_t lichess_lines_seen = 0;
    size_t lichess_train = 0;
    size_t lichess_val = 0;
    size_t skipped_dedup = 0;
    size_t skipped_bucket_cap = 0;
    size_t skipped_extreme_cap = 0;
    std::array<size_t, 8> train_out_buckets{};
    std::array<size_t, 8> val_out_buckets{};
    size_t train_balanced_300 = 0;
    size_t train_decisive_300_1000 = 0;
    size_t train_extreme_gt1000 = 0;
};

void atomic_write_samples(const std::string& out_path, const std::vector<VijoTrainSample>& samples) {
    fs::path p(out_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    fs::path tmp = p;
    tmp += ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Cannot open output file: " + tmp.string());
    }
    if (!samples.empty()) {
        out.write(reinterpret_cast<const char*>(samples.data()),
                  static_cast<std::streamsize>(samples.size() * sizeof(VijoTrainSample)));
    }
    out.close();
    if (!out) {
        throw std::runtime_error("Failed writing output file: " + tmp.string());
    }
    fs::rename(tmp, p);
}

void process_pgn_file(const std::string& path, const Config& cfg,
                      HashSet64& seen, vijo::Evaluator& ev, SplitMix64& rng,
                      std::vector<VijoTrainSample>& train_vec,
                      std::vector<VijoTrainSample>& val_vec,
                      Stats& stats) {
    InputStream in;
    if (!in.open(path)) {
        std::cerr << "[build_gpu_shard] Warning: cannot open PGN: " << path << "\n";
        return;
    }

    std::vector<char> line_buf(1 << 16);
    std::string result_str;
    std::string fen_header;
    int white_elo = 0;
    int black_elo = 0;
    std::string movetext;
    bool in_movetext = false;

    auto flush_game = [&]() {
        if (movetext.empty()) return;
        ++stats.pgn_games_seen;

        uint8_t white_wdl = WDL_EVAL_ONLY;
        if (result_str == "1-0") white_wdl = 2;
        else if (result_str == "0-1") white_wdl = 0;
        else if (result_str == "1/2-1/2") white_wdl = 1;
        else return;

        if (cfg.pgn_min_elo > 0 && std::max(white_elo, black_elo) < cfg.pgn_min_elo) {
            return;
        }
        if (stats.pgn_train >= cfg.pgn_max_samples ||
            (train_vec.size() >= cfg.target_train && val_vec.size() >= cfg.target_val)) {
            return;
        }

        vijo::Position pos;
        if (!fen_header.empty()) {
            if (!pos.set_fen(fen_header)) return;
        } else {
            pos.set_startpos();
        }

        // Deterministic game-level holdout (~2.5% of games go exclusively to val)
        uint64_t ghash = (stats.pgn_games_seen * 0x9E3779B97F4A7C15ULL);
        ghash = (ghash ^ (ghash >> 30)) * 0xBF58476D1CE4E5B9ULL;
        const bool is_val_game = ((ghash % 40ULL) == 0ULL) && (stats.pgn_val < cfg.target_val / 4);

        struct Cand {
            VijoTrainSample sample;
            uint64_t hash;
            int out_b;
        };
        std::vector<Cand> cands;
        cands.reserve(80);

        // Tokenize movetext: skip (...) variations, capture {...} comments after moves
        size_t i = 0;
        const size_t n = movetext.size();
        int ply = 0;
        bool have_prev_eval = false;
        int prev_eval_cp = 0;
        bool game_has_any_eval = false;

        while (i < n) {
            while (i < n && std::isspace(static_cast<unsigned char>(movetext[i]))) ++i;
            if (i >= n) break;

            char c = movetext[i];
            if (c == ';') {
                while (i < n && movetext[i] != '\n') ++i;
                continue;
            }
            if (c == '(') {
                int depth = 1;
                ++i;
                while (i < n && depth > 0) {
                    if (movetext[i] == '(') ++depth;
                    else if (movetext[i] == ')') --depth;
                    else if (movetext[i] == '{') {
                        ++i;
                        while (i < n && movetext[i] != '}') ++i;
                    }
                    if (i < n) ++i;
                }
                continue;
            }
            if (c == '{') {
                size_t start = i + 1;
                size_t end = movetext.find('}', start);
                if (end == std::string::npos) break;
                i = end + 1;
                continue;
            }
            if (c == '$') {
                ++i;
                while (i < n && std::isdigit(static_cast<unsigned char>(movetext[i]))) ++i;
                continue;
            }

            size_t tok_start = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(movetext[i])) &&
                   movetext[i] != '{' && movetext[i] != '(' && movetext[i] != ')') {
                ++i;
            }
            std::string_view tok(movetext.data() + tok_start, i - tok_start);
            if (tok.empty()) continue;

            // Result terminators
            if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") break;

            // Strip leading move number (e.g., "12." or "12..." or "12.e4")
            size_t dot_pos = tok.rfind('.');
            if (dot_pos != std::string_view::npos) {
                if (dot_pos + 1 == tok.size()) continue;
                tok = tok.substr(dot_pos + 1);
            }
            if (tok.empty() || std::isdigit(static_cast<unsigned char>(tok[0]))) {
                if (tok != "0-0" && tok != "0-0-0") continue;
            }

            // Look ahead for comment immediately following this move
            int post_eval_cp = 0;
            bool has_post_eval = false;
            size_t look = i;
            while (look < n) {
                while (look < n && std::isspace(static_cast<unsigned char>(movetext[look]))) ++look;
                if (look < n && movetext[look] == '$') {
                    ++look;
                    while (look < n && std::isdigit(static_cast<unsigned char>(movetext[look]))) ++look;
                    continue;
                }
                if (look < n && movetext[look] == '{') {
                    size_t cs = look + 1;
                    size_t ce = movetext.find('}', cs);
                    if (ce == std::string::npos) break;
                    std::string_view cmt(movetext.data() + cs, ce - cs);
                    if (parse_pgn_eval_comment(cmt, post_eval_cp)) {
                        has_post_eval = true;
                        game_has_any_eval = true;
                    }
                    look = ce + 1;
                    i = look;
                    continue;
                }
                break;
            }

            vijo::Move m = parse_san_move(pos, tok);
            if (m == vijo::MOVE_NONE) break;

            if (ply >= cfg.pgn_min_ply && have_prev_eval) {
                bool keep = (std::abs(prev_eval_cp) <= cfg.max_abs_cp);
                if (keep && cfg.skip_checks && pos.in_check()) keep = false;
                if (keep && cfg.pgn_skip_captures && (vijo::is_capture(m) || vijo::is_promotion(m))) {
                    keep = false;
                }
                int pc = vijo::bb::popcount(pos.pieces());
                if (keep && (pc < 4 || pc > 32)) keep = false;

                if (keep) {
                    int cl_stm = ev.evaluate(pos);
                    int cl_white = (pos.side_to_move() == vijo::WHITE) ? cl_stm : -cl_stm;
                    VijoTrainSample s = pack_position(pos, prev_eval_cp, white_wdl, ply,
                                                      SAMPLE_FLAG_HAS_CLASSICAL, cl_white);
                    cands.push_back({s, pos.hash(), output_bucket_8(pc)});
                }
            }

            pos.make_move(m);
            ++ply;
            have_prev_eval = has_post_eval;
            prev_eval_cp = post_eval_cp;
        }

        if (!game_has_any_eval || cands.empty()) return;
        ++stats.pgn_games_used;

        if (cfg.pgn_max_per_game > 0 && cands.size() > cfg.pgn_max_per_game) {
            for (size_t k = 0; k < cfg.pgn_max_per_game; ++k) {
                size_t j = k + static_cast<size_t>(rng.next() % (cands.size() - k));
                std::swap(cands[k], cands[j]);
            }
            cands.resize(cfg.pgn_max_per_game);
        }

        for (const auto& cand : cands) {
            if (!seen.insert(cand.hash)) {
                ++stats.skipped_dedup;
                continue;
            }
            if (is_val_game) {
                if (val_vec.size() < cfg.target_val) {
                    val_vec.push_back(cand.sample);
                    ++stats.pgn_val;
                    ++stats.val_out_buckets[cand.out_b];
                }
            } else {
                if (train_vec.size() < cfg.target_train && stats.pgn_train < cfg.pgn_max_samples) {
                    train_vec.push_back(cand.sample);
                    ++stats.pgn_train;
                    ++stats.train_out_buckets[cand.out_b];
                    int acp = std::abs(static_cast<int>(cand.sample.score));
                    if (acp <= 300) ++stats.train_balanced_300;
                    else if (acp <= 1000) ++stats.train_decisive_300_1000;
                    else ++stats.train_extreme_gt1000;
                }
            }
        }
    };

    while (std::fgets(line_buf.data(), static_cast<int>(line_buf.size()), in.fp)) {
        std::string_view line(line_buf.data());
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.remove_suffix(1);

        if (line.empty()) {
            if (in_movetext) {
                flush_game();
                result_str.clear();
                fen_header.clear();
                white_elo = 0;
                black_elo = 0;
                movetext.clear();
                in_movetext = false;
                if (stats.pgn_train >= cfg.pgn_max_samples) break;
            }
            continue;
        }

        if (line[0] == '[') {
            if (in_movetext) {
                flush_game();
                result_str.clear();
                fen_header.clear();
                white_elo = 0;
                black_elo = 0;
                movetext.clear();
                in_movetext = false;
                if (stats.pgn_train >= cfg.pgn_max_samples) break;
            }
            size_t q1 = line.find('"');
            size_t q2 = (q1 != std::string_view::npos) ? line.find('"', q1 + 1) : std::string_view::npos;
            if (q1 != std::string_view::npos && q2 != std::string_view::npos) {
                std::string_view val = line.substr(q1 + 1, q2 - q1 - 1);
                if (line.starts_with("[Result ")) result_str.assign(val);
                else if (line.starts_with("[FEN ")) fen_header.assign(val);
                else if (line.starts_with("[WhiteElo ")) white_elo = std::atoi(std::string(val).c_str());
                else if (line.starts_with("[BlackElo ")) black_elo = std::atoi(std::string(val).c_str());
            }
        } else {
            in_movetext = true;
            if (!movetext.empty()) movetext.push_back(' ');
            movetext.append(line.data(), line.size());
        }
    }
    if (in_movetext) {
        flush_game();
    }
}

void process_lichess_eval(const std::string& path, const Config& cfg,
                          HashSet64& seen, vijo::Evaluator& ev,
                          std::vector<VijoTrainSample>& train_vec,
                          std::vector<VijoTrainSample>& val_vec,
                          Stats& stats) {
    InputStream in;
    if (!in.open(path)) {
        std::cerr << "[build_gpu_shard] Error: cannot open lichess eval input: " << path << "\n";
        return;
    }

    // Cap any single piece-count bucket at 24% of train target so endgames remain richly represented
    const size_t max_bucket_cap = std::max<size_t>(50000, (cfg.target_train * 24) / 100);
    // Cap extreme |cp| > 1000 at 20% of train target
    const size_t max_extreme_cap = std::max<size_t>(50000, (cfg.target_train * 20) / 100);

    std::setvbuf(in.fp, nullptr, _IOFBF, 1 << 20);
    char* line_ptr = nullptr;
    size_t line_cap = 0;
    std::string_view fen;
    vijo::Position pos;
    FastFenParsed fast{};

    auto t0 = std::chrono::steady_clock::now();

    while (train_vec.size() < cfg.target_train || val_vec.size() < cfg.target_val) {
        ssize_t nread = ::getline(&line_ptr, &line_cap, in.fp);
        if (nread <= 0) break;

        ++stats.lichess_lines_seen;
        if ((stats.lichess_lines_seen & 0x3FFFF) == 0) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cerr << "[build_gpu_shard] lichess_lines=" << stats.lichess_lines_seen
                      << " train=" << train_vec.size() << "/" << cfg.target_train
                      << " val=" << val_vec.size() << "/" << cfg.target_val
                      << " elapsed=" << sec << "s\n";
            if (cfg.max_seconds > 0 && sec >= static_cast<double>(cfg.max_seconds)) {
                std::cerr << "[build_gpu_shard] Reached --max-seconds " << cfg.max_seconds << ", finalizing cleanly.\n";
                break;
            }
        }

        int depth = 0;
        int cp = 0;
        if (!parse_lichess_eval_line(line_ptr, static_cast<size_t>(nread), fen, depth, cp)) continue;
        if (depth < cfg.min_depth) continue;
        int acp = std::abs(cp);
        if (acp > cfg.max_abs_cp) continue;

        if (!parse_fen_fast(fen, fast)) continue;
        if (cfg.skip_checks && fast.in_check) continue;

        const int out_b = output_bucket_8(fast.pc);
        const uint64_t h = fast.hash;
        const bool want_val = (val_vec.size() < cfg.target_val) && ((h % 80ULL) == 0ULL);

        if (!want_val) {
            if (train_vec.size() >= cfg.target_train) continue;
            if (stats.train_out_buckets[out_b] >= max_bucket_cap) {
                ++stats.skipped_bucket_cap;
                continue;
            }
            if (acp > 1000 && stats.train_extreme_gt1000 >= max_extreme_cap) {
                ++stats.skipped_extreme_cap;
                continue;
            }
        }

        if (!seen.insert(h)) {
            ++stats.skipped_dedup;
            continue;
        }

        VijoTrainSample s{};
        s.occ = fast.occ;
        std::memcpy(s.pieces, fast.pieces, 16);
        s.score = static_cast<int16_t>(std::clamp(cp, -30000, 30000));
        s.wdl = WDL_EVAL_ONLY;
        s.stm = fast.stm;
        s.ply = 0;
        s.flags = SAMPLE_FLAG_LICHESS_EVAL;
        s.extra = 0;

        if (cfg.lichess_classical && pos.set_fen(std::string(fen))) {
            int cl_stm = ev.evaluate(pos);
            int cl_white = (pos.side_to_move() == vijo::WHITE) ? cl_stm : -cl_stm;
            s.flags |= SAMPLE_FLAG_HAS_CLASSICAL;
            s.extra = static_cast<int16_t>(std::clamp(cl_white, -30000, 30000));
        }

        if (want_val) {
            val_vec.push_back(s);
            ++stats.lichess_val;
            ++stats.val_out_buckets[out_b];
        } else {
            train_vec.push_back(s);
            ++stats.lichess_train;
            ++stats.train_out_buckets[out_b];
            if (acp <= 300) ++stats.train_balanced_300;
            else if (acp <= 1000) ++stats.train_decisive_300_1000;
            else ++stats.train_extreme_gt1000;
        }
    }
    std::free(line_ptr);
}

void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " [options]\n"
        << "  --train-out <path>       Output 32-byte train shard .bin (required)\n"
        << "  --val-out <path>         Output 32-byte held-out val shard .bin (required)\n"
        << "  --pgn <path>             Input GM PGN (.pgn/.pgn.gz/.pgn.zst), repeatable\n"
        << "  --lichess-eval <path>    Input Lichess eval JSONL (.jsonl/.zst/.gz or '-' stdin), repeatable\n"
        << "  --target-train N         Target train samples (default: 5000000)\n"
        << "  --target-val N           Target val samples (default: 50000)\n"
        << "  --pgn-max-samples N      Max GM PGN train samples (default: 1200000)\n"
        << "  --pgn-max-per-game N     Max positions sampled per PGN game (default: 60)\n"
        << "  --pgn-min-ply N          Min ply for PGN samples (default: 6)\n"
        << "  --min-depth N            Min depth for Lichess eval DB (default: 18)\n"
        << "  --max-abs-cp N           Max |cp| filter (default: 2000)\n"
        << "  --no-skip-checks         Keep in-check positions\n"
        << "  --seed N                 PRNG seed (default: 42)\n";
}

} // namespace

int main(int argc, char* argv[]) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--train-out") cfg.train_out = next_val("--train-out");
        else if (arg == "--val-out") cfg.val_out = next_val("--val-out");
        else if (arg == "--pgn") cfg.pgn_paths.push_back(next_val("--pgn"));
        else if (arg == "--lichess-eval") cfg.lichess_eval_paths.push_back(next_val("--lichess-eval"));
        else if (arg == "--target-train") cfg.target_train = std::strtoull(next_val("--target-train").c_str(), nullptr, 10);
        else if (arg == "--target-val") cfg.target_val = std::strtoull(next_val("--target-val").c_str(), nullptr, 10);
        else if (arg == "--pgn-max-samples") cfg.pgn_max_samples = std::strtoull(next_val("--pgn-max-samples").c_str(), nullptr, 10);
        else if (arg == "--pgn-max-per-game") cfg.pgn_max_per_game = std::strtoull(next_val("--pgn-max-per-game").c_str(), nullptr, 10);
        else if (arg == "--pgn-min-ply") cfg.pgn_min_ply = std::atoi(next_val("--pgn-min-ply").c_str());
        else if (arg == "--pgn-min-elo") cfg.pgn_min_elo = std::atoi(next_val("--pgn-min-elo").c_str());
        else if (arg == "--min-depth") cfg.min_depth = std::atoi(next_val("--min-depth").c_str());
        else if (arg == "--max-abs-cp") cfg.max_abs_cp = std::atoi(next_val("--max-abs-cp").c_str());
        else if (arg == "--no-skip-checks") cfg.skip_checks = false;
        else if (arg == "--no-pgn-skip-captures") cfg.pgn_skip_captures = false;
        else if (arg == "--with-classical") cfg.lichess_classical = true;
        else if (arg == "--max-seconds") cfg.max_seconds = std::atoi(next_val("--max-seconds").c_str());
        else if (arg == "--seed") cfg.seed = std::strtoull(next_val("--seed").c_str(), nullptr, 10);
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (cfg.train_out.empty() || cfg.val_out.empty()) {
        std::cerr << "Error: --train-out and --val-out are required\n";
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    vijo::bb::init();
    vijo::zobrist::init();
    vijo::Evaluator ev;

    // 16M slots * 8B = 128 MB hash table for zero-overlap deduplication up to ~11M unique positions
    HashSet64 seen(24);
    SplitMix64 rng(cfg.seed);
    Stats stats{};

    std::vector<VijoTrainSample> train_vec;
    std::vector<VijoTrainSample> val_vec;
    train_vec.reserve(std::min<size_t>(cfg.target_train, 5500000));
    val_vec.reserve(std::min<size_t>(cfg.target_val, 200000));

    // Process GM PGN files first so high-value WDL+eval positions always enter the shard
    for (const auto& p : cfg.pgn_paths) {
        process_pgn_file(p, cfg, seen, ev, rng, train_vec, val_vec, stats);
    }

    // Stream Lichess deep-evaluation JSONL files to fill remaining train + val targets
    for (const auto& p : cfg.lichess_eval_paths) {
        if (train_vec.size() >= cfg.target_train && val_vec.size() >= cfg.target_val) break;
        process_lichess_eval(p, cfg, seen, ev, train_vec, val_vec, stats);
    }

    // Fisher-Yates shuffle both train and val deterministically
    auto shuffle_vec = [&](std::vector<VijoTrainSample>& v) {
        for (size_t i = v.size(); i > 1; --i) {
            size_t j = static_cast<size_t>(rng.next() % i);
            std::swap(v[i - 1], v[j]);
        }
    };
    shuffle_vec(train_vec);
    shuffle_vec(val_vec);

    atomic_write_samples(cfg.train_out, train_vec);
    atomic_write_samples(cfg.val_out, val_vec);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::cout << "{\n"
              << "  \"ok\": true,\n"
              << "  \"train_out\": \"" << cfg.train_out << "\",\n"
              << "  \"val_out\": \"" << cfg.val_out << "\",\n"
              << "  \"train_samples\": " << train_vec.size() << ",\n"
              << "  \"val_samples\": " << val_vec.size() << ",\n"
              << "  \"train_bytes\": " << (train_vec.size() * sizeof(VijoTrainSample)) << ",\n"
              << "  \"val_bytes\": " << (val_vec.size() * sizeof(VijoTrainSample)) << ",\n"
              << "  \"pgn_games_seen\": " << stats.pgn_games_seen << ",\n"
              << "  \"pgn_games_used\": " << stats.pgn_games_used << ",\n"
              << "  \"pgn_train\": " << stats.pgn_train << ",\n"
              << "  \"pgn_val\": " << stats.pgn_val << ",\n"
              << "  \"lichess_lines_seen\": " << stats.lichess_lines_seen << ",\n"
              << "  \"lichess_train\": " << stats.lichess_train << ",\n"
              << "  \"lichess_val\": " << stats.lichess_val << ",\n"
              << "  \"unique_hashes\": " << seen.size() << ",\n"
              << "  \"skipped_dedup\": " << stats.skipped_dedup << ",\n"
              << "  \"skipped_bucket_cap\": " << stats.skipped_bucket_cap << ",\n"
              << "  \"skipped_extreme_cap\": " << stats.skipped_extreme_cap << ",\n"
              << "  \"train_balanced_le300\": " << stats.train_balanced_300 << ",\n"
              << "  \"train_decisive_301_1000\": " << stats.train_decisive_300_1000 << ",\n"
              << "  \"train_extreme_gt1000\": " << stats.train_extreme_gt1000 << ",\n"
              << "  \"train_out_buckets\": [";
    for (int b = 0; b < 8; ++b) {
        if (b) std::cout << ", ";
        std::cout << stats.train_out_buckets[b];
    }
    std::cout << "],\n  \"val_out_buckets\": [";
    for (int b = 0; b < 8; ++b) {
        if (b) std::cout << ", ";
        std::cout << stats.val_out_buckets[b];
    }
    std::cout << "],\n  \"elapsed_seconds\": " << elapsed << "\n}\n";
    return 0;
}
