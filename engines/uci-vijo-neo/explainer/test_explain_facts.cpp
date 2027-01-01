#include "bitboard.hpp"
#include "explain_facts.hpp"
#include "movegen.hpp"
#include "position.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace vijo;

namespace {

// Minimal strict RFC 8259 JSON syntax validator.
class JsonValidator {
public:
    explicit JsonValidator(const std::string& s) : s_(s) {}

    bool validate() {
        skip_ws();
        if (!parse_value()) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool consume(char ch) {
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool consume_literal(const char* lit) {
        size_t i = 0;
        while (lit[i]) {
            if (pos_ + i >= s_.size() || s_[pos_ + i] != lit[i]) return false;
            ++i;
        }
        pos_ += i;
        return true;
    }

    bool parse_value() {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string();
        if (c == 't') return consume_literal("true");
        if (c == 'f') return consume_literal("false");
        if (c == 'n') return consume_literal("null");
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        return false;
    }

    bool parse_object() {
        if (!consume('{')) return false;
        skip_ws();
        if (consume('}')) return true;
        while (true) {
            skip_ws();
            if (!parse_string()) return false;
            skip_ws();
            if (!consume(':')) return false;
            if (!parse_value()) return false;
            skip_ws();
            if (consume('}')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parse_array() {
        if (!consume('[')) return false;
        skip_ws();
        if (consume(']')) return true;
        while (true) {
            if (!parse_value()) return false;
            skip_ws();
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parse_string() {
        if (!consume('"')) return false;
        while (pos_ < s_.size()) {
            unsigned char ch = static_cast<unsigned char>(s_[pos_++]);
            if (ch == '"') return true;
            if (ch < 0x20) return false;
            if (ch == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': case '\\': case '/': case 'b':
                    case 'f': case 'n': case 'r': case 't':
                        break;
                    case 'u':
                        for (int i = 0; i < 4; ++i) {
                            if (pos_ >= s_.size() || !std::isxdigit(static_cast<unsigned char>(s_[pos_++]))) {
                                return false;
                            }
                        }
                        break;
                    default:
                        return false;
                }
            }
        }
        return false;
    }

    bool parse_number() {
        consume('-');
        if (pos_ >= s_.size()) return false;
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        } else {
            return false;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        return true;
    }
};

bool is_plain_ascii_single_line(const std::string& s) {
    for (unsigned char ch : s) {
        if (ch < 0x20 || ch >= 0x80) return false;
    }
    return true;
}

bool has_tag(const std::vector<std::string>& tags, const std::string& target) {
    return std::find(tags.begin(), tags.end(), target) != tags.end();
}

struct MotifCase {
    const char* name;
    const char* fen;
    const char* best_uci;
    int score;
    std::vector<const char*> pv_uci;
    const char* runner_up_uci;
    int runner_up_score;
    std::optional<std::array<int, 3>> wdl;
    std::optional<double> policy_prob;
    const char* expect_san; // nullable
    std::vector<const char*> expect_tactical;
    std::vector<const char*> expect_positional;
    std::optional<int> expect_mate_in;
    bool expect_runner_up = false;
    bool expect_wdl_and_policy = false;
};

} // namespace

int main() {
    bb::init();
    zobrist::init();

    const std::vector<MotifCase> cases = {
        {
            "01_checkmate_scholars_mate",
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            "h5f7", SCORE_MATE - 1, {"h5f7"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Qxf7#", {"check", "checkmate"}, {}, 1, false, false
        },
        {
            "02_discovered_check_knight_move",
            "4k3/8/8/8/4N3/8/8/4R2K w - - 0 1",
            "e4c5", 420, {"e4c5"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Nc5+", {"check", "discovered_attack"}, {}, std::nullopt, false, false
        },
        {
            "03_checkmate_threat_qf3",
            "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 4 4",
            "d1f3", 120, {"d1f3"}, "d2d3", 20,
            std::nullopt, std::nullopt, "Qf3", {"checkmate_threat"}, {}, std::nullopt, true, false
        },
        {
            "04_capture_win_undefended_pawn",
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "f3e5", 135, {"f3e5"}, "d2d4", 35,
            std::nullopt, std::nullopt, "Nxe5", {"capture_win"}, {}, std::nullopt, true, false
        },
        {
            "05_sacrifice_greek_gift_bxh7",
            "rnbq1rk1/ppp2ppp/4p3/3p4/2PP4/3BPN2/PP3PPP/RNBQK2R w KQ - 0 7",
            "d3h7", 450, {"d3h7", "g8h7"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Bxh7+", {"check", "sacrifice"}, {}, std::nullopt, false, false
        },
        {
            "06_sacrifice_quiet_nf7",
            "5rk1/6pp/8/6N1/8/8/5PPP/4Q1K1 w - - 0 1",
            "g5f7", 380, {"g5f7", "f8f7"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Nf7", {"sacrifice"}, {}, std::nullopt, false, false
        },
        {
            "07_fork_royal_knight_nc7",
            "r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1",
            "b5c7", 520, {"b5c7", "e8d7", "c7a8"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Nc7+", {"check", "fork"}, {}, std::nullopt, false, false
        },
        {
            "08_fork_pawn_e5",
            "4k3/8/3n1b2/8/4P3/8/8/4K3 w - - 0 1",
            "e4e5", 340, {"e4e5"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "e5", {"fork"}, {"central_control"}, std::nullopt, false, false
        },
        {
            "09_pin_absolute_bb5",
            "r1bqkbnr/ppp2ppp/2np4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 4",
            "f1b5", 45, {"f1b5"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Bb5", {"pin"}, {}, std::nullopt, false, false
        },
        {
            "10_pin_relative_bg5",
            "rnbqkb1r/ppp2ppp/3p1n2/4p3/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 4",
            "c1g5", 50, {"c1g5"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Bg5", {"pin"}, {}, std::nullopt, false, false
        },
        {
            "11_skewer_rook_king_queen",
            "4k2q/8/8/8/8/8/8/R3K3 w - - 0 1",
            "a1a8", 950, {"a1a8", "e8f7", "a8h8"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Ra8+", {"check", "skewer"}, {}, std::nullopt, false, false
        },
        {
            "12_skewer_bishop_queen_rook",
            "4k2r/8/8/4q3/8/8/R7/2B3K1 w - - 0 1",
            "c1b2", 260, {"c1b2"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Bb2", {"skewer"}, {}, std::nullopt, false, false
        },
        {
            "13_discovered_attack_quiet_bc5",
            "3qk3/8/8/8/3B4/8/8/3R3K w - - 0 1",
            "d4c5", 650, {"d4c5"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Bc5", {"discovered_attack"}, {}, std::nullopt, false, false
        },
        {
            "14_promotion_a8_queen_check",
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
            "a7a8q", 1100, {"a7a8q"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "a8=Q+", {"promotion", "check"}, {"passed_pawn_push"}, std::nullopt, false, false
        },
        {
            "15_defends_threat_back_rank_luft",
            "4r1k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
            "h2h3", -50, {"h2h3"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "h3", {"defends_threat"}, {}, std::nullopt, false, false
        },
        {
            "16_defends_threat_save_hanging_rook",
            "4k3/8/8/2b5/8/8/5R2/4K3 w - - 0 1",
            "f2f3", 200, {"f2f3"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Rf3", {"defends_threat"}, {}, std::nullopt, false, false
        },
        {
            "17_castling_kingside_with_transformer_meta",
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "e1g1", 48, {"e1g1", "e8g8"}, "d2d3", 22,
            std::array<int, 3>{290, 610, 100}, 0.642, "O-O", {},
            {"castling", "king_safety_improve"}, std::nullopt, true, true
        },
        {
            "18_castling_queenside",
            "r3kbnr/pppqpppp/2n5/3p4/3P4/2N1B3/PPPQPPPP/R3KBNR w KQkq - 4 6",
            "e1c1", 32, {"e1c1"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "O-O-O", {}, {"castling", "king_safety_improve"}, std::nullopt, false, false
        },
        {
            "19_passed_pawn_push",
            "4k3/8/8/3P4/8/8/8/4K3 w - - 0 1",
            "d5d6", 280, {"d5d6"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "d6", {}, {"passed_pawn_push"}, std::nullopt, false, false
        },
        {
            "20_rook_open_file",
            "6k1/ppp2ppp/8/8/8/8/PPP2PPP/R5K1 w - - 0 1",
            "a1e1", 60, {"a1e1"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Re1", {}, {"rook_open_file"}, std::nullopt, false, false
        },
        {
            "21_rook_7th_rank",
            "6k1/ppp2ppp/8/8/8/8/PPP2PPP/4R1K1 w - - 0 1",
            "e1e7", 140, {"e1e7"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Re7", {}, {"rook_open_file", "rook_7th_rank"}, std::nullopt, false, false
        },
        {
            "22_bishop_pair_won",
            "k7/6b1/3b4/8/2N5/8/2B2B2/4K3 w - - 0 1",
            "c4d6", 410, {"c4d6"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Nxd6", {"capture_win"}, {"bishop_pair"}, std::nullopt, false, false
        },
        {
            "23_central_control_six_ply_pv_and_runner_up",
            Position::STARTPOS_FEN,
            "e2e4", 35, {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4"}, "d2d4", 28,
            std::nullopt, std::nullopt, "e4", {}, {"central_control"}, std::nullopt, true, false
        },
        {
            "24_endgame_king_activity",
            "4k3/p7/8/8/8/8/P4K2/8 w - - 0 1",
            "f2e3", 55, {"f2e3"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Ke3", {}, {"endgame_king_activity"}, std::nullopt, false, false
        },
        {
            "25_simplification_ahead",
            "3rk3/3q4/8/8/8/8/3Q4/R3KR2 w Q - 0 1",
            "d2d7", 620, {"d2d7", "d8d7"}, nullptr, SCORE_NONE,
            std::nullopt, std::nullopt, "Qxd7+", {"check"}, {"simplification_ahead"}, std::nullopt, false, false
        }
    };

    if (cases.size() != 25) {
        std::cerr << "FAIL: expected 25 motif cases, got " << cases.size() << "\n";
        return 1;
    }

    int passed = 0;
    double total_us = 0.0;
    double max_us = 0.0;

    for (const auto& tc : cases) {
        Position pos;
        if (!pos.set_fen(tc.fen)) {
            std::cerr << "FAIL [" << tc.name << "]: invalid FEN\n";
            continue;
        }

        Move best = pos.parse_uci_move(tc.best_uci);
        if (best == MOVE_NONE || !pos.is_legal(best)) {
            std::cerr << "FAIL [" << tc.name << "]: best move illegal: " << tc.best_uci << "\n";
            continue;
        }

        ExplainContext ctx;
        ctx.best_move = best;
        ctx.score = tc.score;
        ctx.wdl = tc.wdl;
        ctx.policy_prob = tc.policy_prob;

        // Parse PV sequentially.
        Position pv_pos = pos;
        for (const char* uci : tc.pv_uci) {
            Move pm = pv_pos.parse_uci_move(uci);
            if (pm == MOVE_NONE) {
                std::cerr << "FAIL [" << tc.name << "]: PV move illegal: " << uci << "\n";
                best = MOVE_NONE;
                break;
            }
            ctx.pv.push_back(pm);
            pv_pos.make_move(pm);
        }
        if (best == MOVE_NONE) continue;

        if (tc.runner_up_uci != nullptr) {
            Move ru = pos.parse_uci_move(tc.runner_up_uci);
            if (ru == MOVE_NONE) {
                std::cerr << "FAIL [" << tc.name << "]: runner_up illegal: " << tc.runner_up_uci << "\n";
                continue;
            }
            ctx.runner_up_move = ru;
            ctx.runner_up_score = tc.runner_up_score;
        }

        // Measure post-search extraction latency.
        auto t0 = std::chrono::steady_clock::now();
        ExplainFacts facts = extract_explain_facts(pos, ctx);
        std::string json = format_explain_facts_json(facts);
        auto t1 = std::chrono::steady_clock::now();

        double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        total_us += elapsed_us;
        max_us = std::max(max_us, elapsed_us);

        std::string info_line = format_explain_facts_info_line(facts);
        bool ok = true;
        std::string err;

        if (facts.version != 1) {
            ok = false; err += " version!=1;";
        }
        if (facts.move_uci != tc.best_uci) {
            ok = false; err += " move_uci mismatch(" + facts.move_uci + ");";
        }
        if (tc.expect_san && facts.move_san != tc.expect_san) {
            ok = false; err += " san mismatch(got " + facts.move_san + ", want " + tc.expect_san + ");";
        }
        if (facts.pv_san.empty() || static_cast<int>(facts.pv_san.size()) > EXPLAIN_FACTS_MAX_PV_PLIES) {
            ok = false; err += " pv_san size invalid(" + std::to_string(facts.pv_san.size()) + ");";
        }
        if (facts.plain_template.empty() || facts.plain_template.back() != '.') {
            ok = false; err += " plain_template missing period;";
        }
        if (!is_plain_ascii_single_line(info_line)) {
            ok = false; err += " non-ASCII or newline in info line;";
        }
        if (!JsonValidator(json).validate()) {
            ok = false; err += " invalid JSON;";
        }
        if (tc.expect_mate_in.has_value()) {
            if (!facts.mate_in.has_value() || *facts.mate_in != *tc.expect_mate_in || facts.score_cp.has_value()) {
                ok = false; err += " mate_in/score_cp mismatch;";
            }
        }
        if (tc.expect_runner_up && !facts.runner_up.has_value()) {
            ok = false; err += " missing runner_up;";
        }
        if (tc.expect_wdl_and_policy) {
            if (json.find("\"wdl\":[290,610,100]") == std::string::npos ||
                json.find("\"policy_prob\":0.6420") == std::string::npos) {
                ok = false; err += " missing wdl/policy_prob in JSON;";
            }
        }
        if (facts.key_squares.size() < 2 || facts.key_squares.size() > EXPLAIN_FACTS_MAX_KEY_SQUARES) {
            ok = false; err += " key_squares bounds invalid;";
        }

        for (const char* tag : tc.expect_tactical) {
            if (!has_tag(facts.tactical_tags, tag)) {
                ok = false; err += std::string(" missing tactical tag:") + tag + ";";
            }
        }
        for (const char* tag : tc.expect_positional) {
            if (!has_tag(facts.positional_tags, tag)) {
                ok = false; err += std::string(" missing positional tag:") + tag + ";";
            }
        }

        if (ok) {
            ++passed;
            std::cout << "PASS [" << tc.name << "] " << std::fixed << std::setprecision(1)
                      << elapsed_us << " us | " << facts.plain_template << "\n";
        } else {
            std::cerr << "FAIL [" << tc.name << "]:" << err << "\n  JSON: " << json << "\n";
        }
    }

    double avg_us = total_us / static_cast<double>(cases.size());
    std::cout << "\nRESULT: " << passed << "/" << cases.size() << " PASS"
              << " | avg=" << std::fixed << std::setprecision(2) << avg_us << " us"
              << " | max=" << max_us << " us\n";

    if (passed != static_cast<int>(cases.size())) {
        return 1;
    }
    if (avg_us >= 1000.0) {
        std::cerr << "FAIL: average latency >= 1.0 ms (" << avg_us << " us)\n";
        return 1;
    }
    return 0;
}
