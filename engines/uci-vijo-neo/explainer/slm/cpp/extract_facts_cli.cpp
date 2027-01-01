// Fast C++20 EXPLAIN_FACTS extractor linked directly against engines/uci-vijo-neo/src/explain_facts.cpp.
// Extracts schema v1 EXPLAIN_FACTS JSONL from FENs, PGN games, or fast HCE self-play games.

#include "bitboard.hpp"
#include "eval.hpp"
#include "explain_facts.hpp"
#include "movegen.hpp"
#include "position.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace vijo;

namespace {

int quick_score_move(Position& pos, Evaluator& eval, Move m) {
    pos.make_move(m);
    MoveList replies;
    movegen::generate_legal(pos, replies);
    int score = 0;
    if (replies.count == 0) {
        score = pos.in_check() ? (SCORE_MATE - 1) : 0;
    } else {
        // 1-ply opponent tactical reply check (captures/checks) or static eval
        score = -eval.evaluate(pos);
    }
    pos.unmake_move();
    return score;
}

std::vector<Move> build_short_pv(const Position& root, Evaluator& eval, Move first_move, int max_plies = 4) {
    std::vector<Move> pv;
    if (first_move == MOVE_NONE || !root.is_legal(first_move)) return pv;
    Position p = root;
    pv.push_back(first_move);
    p.make_move(first_move);

    for (int ply = 1; ply < max_plies; ++ply) {
        MoveList list;
        movegen::generate_legal(p, list);
        if (list.count == 0) break;
        Move best = list.moves[0];
        int best_sc = -(SCORE_MATE + 100);
        for (int i = 0; i < list.count; ++i) {
            int sc = quick_score_move(p, eval, list.moves[i]);
            if (sc > best_sc) {
                best_sc = sc;
                best = list.moves[i];
            }
        }
        pv.push_back(best);
        p.make_move(best);
    }
    return pv;
}

void emit_facts_for_position(Position& pos, Evaluator& eval, Move forced_move) {
    MoveList list;
    movegen::generate_legal(pos, list);
    if (list.count == 0) return;

    struct ScoredMove {
        Move m;
        int sc;
    };
    std::vector<ScoredMove> scored;
    scored.reserve(static_cast<size_t>(list.count));
    for (int i = 0; i < list.count; ++i) {
        scored.push_back({list.moves[i], quick_score_move(pos, eval, list.moves[i])});
    }
    std::sort(scored.begin(), scored.end(), [](const ScoredMove& a, const ScoredMove& b) {
        return a.sc > b.sc;
    });

    Move best = forced_move;
    int best_sc = scored[0].sc;
    if (best == MOVE_NONE || !pos.is_legal(best)) {
        best = scored[0].m;
    } else {
        for (const auto& sm : scored) {
            if (sm.m == best) {
                best_sc = sm.sc;
                break;
            }
        }
    }

    ExplainContext ctx;
    ctx.best_move = best;
    ctx.score = best_sc;
    ctx.pv = build_short_pv(pos, eval, best, 4);

    for (const auto& sm : scored) {
        if (sm.m != best) {
            ctx.runner_up_move = sm.m;
            ctx.runner_up_score = sm.sc;
            break;
        }
    }

    ExplainFacts facts = extract_explain_facts(pos, ctx);
    std::cout << format_explain_facts_json(facts) << "\n";
}

std::string strip_san_marks(const std::string& tok) {
    std::string out;
    for (char ch : tok) {
        if (ch != '+' && ch != '#' && ch != '!' && ch != '?') out.push_back(ch);
    }
    return out;
}

Move parse_san_or_uci(const Position& pos, const std::string& tok) {
    Move u = pos.parse_uci_move(tok);
    if (u != MOVE_NONE && pos.is_legal(u)) return u;

    std::string clean = strip_san_marks(tok);
    MoveList list;
    movegen::generate_legal(pos, list);
    for (int i = 0; i < list.count; ++i) {
        std::string san = format_move_san(pos, list.moves[i]);
        if (san == tok || strip_san_marks(san) == clean) {
            return list.moves[i];
        }
    }
    return MOVE_NONE;
}

void process_pgn_file(const std::string& path, Evaluator& eval) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Failed to open PGN: " << path << "\n";
        std::exit(1);
    }
    Position pos;
    pos.set_startpos();
    std::string line;
    bool in_comment = false;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line[0] == '[') {
            if (line.rfind("[Event ", 0) == 0) {
                pos.set_startpos();
            } else if (line.rfind("[FEN \"", 0) == 0) {
                size_t end_q = line.find('"', 6);
                if (end_q != std::string::npos) {
                    pos.set_fen(line.substr(6, end_q - 6));
                }
            }
            continue;
        }
        std::string clean_line;
        for (char ch : line) {
            if (ch == '{') {
                in_comment = true;
                continue;
            }
            if (ch == '}') {
                in_comment = false;
                continue;
            }
            if (!in_comment) clean_line.push_back(ch);
        }
        std::istringstream iss(clean_line);
        std::string tok;
        while (iss >> tok) {
            if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") {
                pos.set_startpos();
                continue;
            }
            // Strip move number prefix like "12." or "12..."
            size_t dot = tok.rfind('.');
            if (dot != std::string::npos) {
                tok = tok.substr(dot + 1);
                if (tok.empty()) continue;
            }
            Move m = parse_san_or_uci(pos, tok);
            if (m != MOVE_NONE) {
                emit_facts_for_position(pos, eval, m);
                pos.make_move(m);
            }
        }
    }
}

void process_fens_file(const std::string& path, Evaluator& eval) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Failed to open FEN file: " << path << "\n";
        std::exit(1);
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::string fen = line;
        std::string mv_tok;
        size_t bar = line.find('|');
        if (bar != std::string::npos) {
            fen = line.substr(0, bar);
            mv_tok = line.substr(bar + 1);
            size_t s = 0;
            while (s < mv_tok.size() && std::isspace(static_cast<unsigned char>(mv_tok[s]))) ++s;
            size_t e = mv_tok.size();
            while (e > s && std::isspace(static_cast<unsigned char>(mv_tok[e - 1]))) --e;
            mv_tok = mv_tok.substr(s, e - s);
        }
        Position pos;
        if (!pos.set_fen(fen)) continue;
        Move m = mv_tok.empty() ? MOVE_NONE : parse_san_or_uci(pos, mv_tok);
        emit_facts_for_position(pos, eval, m);
    }
}

void run_selfplay(int target_positions, uint64_t seed, Evaluator& eval) {
    std::mt19937_64 rng(seed);
    int emitted = 0;
    Position pos;

    while (emitted < target_positions) {
        pos.set_startpos();
        // Random 4-8 opening plies for broad game diversity
        int opening_plies = 4 + static_cast<int>(rng() % 5);
        for (int p = 0; p < opening_plies; ++p) {
            MoveList list;
            movegen::generate_legal(pos, list);
            if (list.count == 0) break;
            pos.make_move(list.moves[rng() % static_cast<uint64_t>(list.count)]);
        }

        for (int ply = 0; ply < 90 && emitted < target_positions; ++ply) {
            MoveList list;
            movegen::generate_legal(pos, list);
            if (list.count == 0 || pos.is_fifty_move_draw() || pos.is_insufficient_material()) break;

            struct Scored {
                Move m;
                int sc;
            };
            std::vector<Scored> scored;
            scored.reserve(static_cast<size_t>(list.count));
            for (int i = 0; i < list.count; ++i) {
                int sc = quick_score_move(pos, eval, list.moves[i]);
                scored.push_back({list.moves[i], sc});
            }
            std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
                return a.sc > b.sc;
            });

            // Emit grounded facts for best move vs runner-up
            ExplainContext ctx;
            ctx.best_move = scored[0].m;
            ctx.score = scored[0].sc;
            ctx.pv = build_short_pv(pos, eval, scored[0].m, 3);
            if (scored.size() >= 2) {
                ctx.runner_up_move = scored[1].m;
                ctx.runner_up_score = scored[1].sc;
            }
            ExplainFacts facts = extract_explain_facts(pos, ctx);
            std::cout << format_explain_facts_json(facts) << "\n";
            ++emitted;

            // Advance game using slight top-K exploration so games stay rich and non-repetitive
            size_t top_k = std::min<size_t>(scored.size(), (rng() % 10 < 7) ? 1 : 3);
            Move played = scored[rng() % top_k].m;
            pos.make_move(played);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bb::init();
    zobrist::init();
    Evaluator eval;

    std::string single_fen;
    std::string single_move;
    std::string pgn_path;
    std::string fens_path;
    int selfplay_count = 0;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--fen") single_fen = need("--fen");
        else if (arg == "--move") single_move = need("--move");
        else if (arg == "--pgn") pgn_path = need("--pgn");
        else if (arg == "--fens") fens_path = need("--fens");
        else if (arg == "--selfplay") selfplay_count = std::stoi(need("--selfplay"));
        else if (arg == "--seed") seed = std::stoull(need("--seed"));
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (!single_fen.empty()) {
        Position pos;
        if (!pos.set_fen(single_fen)) {
            std::cerr << "Invalid FEN\n";
            return 1;
        }
        Move m = single_move.empty() ? MOVE_NONE : parse_san_or_uci(pos, single_move);
        emit_facts_for_position(pos, eval, m);
    }
    if (!fens_path.empty()) {
        process_fens_file(fens_path, eval);
    }
    if (!pgn_path.empty()) {
        process_pgn_file(pgn_path, eval);
    }
    if (selfplay_count > 0) {
        run_selfplay(selfplay_count, seed, eval);
    }
    return 0;
}
