#include "uci_tf.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace vijo::tf {

namespace {

constexpr const char* TF_ENGINE_NAME = "uci-vijo-neo-tf";
constexpr const char* TF_ENGINE_VERSION = "0.19.0-tf";

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

const char* BENCH_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r1bqk2r/pp1n1ppp/2pbpn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 7",
    "r2q1rk1/1pp1bppp/p1np1n2/4p3/4P3/1NN1BP2/PPP3PP/R2QKB1R w KQ - 0 10",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "3r2k1/p2r1p1p/1p2p1p1/q4n2/3P4/PQ5P/1P1RNPP1/3R2K1 b - - 0 1",
    "8/5pk1/3p1np1/2pP3p/2P1P2P/5PP1/6K1/8 w - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K2R w K - 0 1"
};

} // namespace

UciTfEngine::UciTfEngine(const std::string& argv0) : searcher_(stop_flag_) {
    pos_.set_startpos();
    searcher_.auto_load_model(argv0);
    searcher_.auto_load_eval_file(argv0);
    searcher_.auto_load_explainer_model(argv0);
}

UciTfEngine::~UciTfEngine() {
    stop_search();
}

void UciTfEngine::stop_search() {
    searcher_.request_stop();
    if (search_thread_.joinable()) {
        search_thread_.join();
    }
}

void UciTfEngine::handle_setoption(const std::string& line) {
    stop_search();

    size_t name_pos = line.find("name ");
    if (name_pos == std::string::npos) return;
    size_t val_pos = line.find(" value ", name_pos + 5);

    std::string name;
    std::string value;
    if (val_pos == std::string::npos) {
        name = trim(line.substr(name_pos + 5));
    } else {
        name = trim(line.substr(name_pos + 5, val_pos - (name_pos + 5)));
        value = trim(line.substr(val_pos + 7));
    }

    std::string lname = to_lower(name);
    if (lname == "modelfile") {
        if (value == "<empty>") value.clear();
        std::string err;
        if (!searcher_.load_model(value, &err)) {
            std::cout << "info string vtf load failed (" << err << "), using fallback_hce" << std::endl;
        }
    } else if (lname == "threads") {
        try {
            cfg_.threads = std::clamp(std::stoi(value), 1, 8);
        } catch (...) {}
    } else if (lname == "maxnodes") {
        try {
            cfg_.max_nodes = static_cast<uint64_t>(std::clamp(std::stoi(value), 1, 100000));
        } catch (...) {}
    } else if (lname == "searchmode") {
        std::string lv = to_lower(value);
        if (lv == "puct") {
            cfg_.search_mode = SearchMode::Puct;
        } else if (lv == "hybrid") {
            cfg_.search_mode = SearchMode::Hybrid;
        }
    } else if (lname == "zerosearch") {
        std::string lv = to_lower(value);
        cfg_.zero_search = (lv == "true" || lv == "1" || lv == "on" || lv == "yes");
    } else if (lname == "cpuct") {
        try {
            cfg_.cpuct = std::clamp(std::stof(value), 0.1f, 10.0f);
        } catch (...) {}
    } else if (lname == "tacticalguarddepth") {
        try {
            cfg_.tactical_guard_depth = std::clamp(std::stoi(value), 0, 6);
        } catch (...) {}
    } else if (lname == "hash") {
        try {
            searcher_.set_hash_mb(std::clamp(std::stoi(value), 4, 256));
        } catch (...) {}
    } else if (lname == "move overhead") {
        try {
            move_overhead_ = std::clamp(std::stoi(value), 0, 5000);
        } catch (...) {}
    } else if (lname == "explainmoves") {
        std::string lv = to_lower(value);
        cfg_.explain_moves = (lv == "true" || lv == "1" || lv == "on" || lv == "yes");
    } else if (lname == "explainmodelfile") {
        if (value == "<empty>") value.clear();
        std::string err;
        if (!searcher_.load_explainer_model(value, &err)) {
            std::cout << "info string vslm load failed (" << err << "), using plain_template_v1" << std::endl;
        }
    } else if (lname == "evalfile") {
        if (value == "<empty>") value.clear();
        std::string err;
        bool ok = searcher_.set_eval_file(value, &err);
        if (!value.empty() && !ok) {
            std::cout << "info string nnue load failed (" << err << "), falling back to HCE" << std::endl;
        }
    } else if (lname == "usennue") {
        std::string lv = to_lower(value);
        bool enable = (lv == "true" || lv == "1" || lv == "on" || lv == "yes");
        searcher_.set_use_nnue(enable);
    }
}

void UciTfEngine::handle_position(const std::string& line) {
    stop_search();

    std::istringstream iss(line);
    std::string token;
    iss >> token; // "position"
    if (!(iss >> token)) return;

    if (token == "startpos") {
        pos_.set_startpos();
        iss >> token;
    } else if (token == "fen") {
        std::string fen;
        while (iss >> token && token != "moves") {
            if (!fen.empty()) fen.push_back(' ');
            fen += token;
        }
        if (!pos_.set_fen(fen)) {
            pos_.set_startpos();
        }
    }

    if (token == "moves") {
        std::string mv_str;
        while (iss >> mv_str) {
            Move m = pos_.parse_uci_move(mv_str);
            if (m != MOVE_NONE) {
                pos_.make_move(m);
            } else {
                break;
            }
        }
    }
}

void UciTfEngine::handle_go(const std::string& line) {
    stop_search();

    std::istringstream iss(line);
    std::string token;
    iss >> token; // "go"

    SearchLimits limits;
    limits.move_overhead = move_overhead_;

    while (iss >> token) {
        if (token == "wtime") iss >> limits.wtime;
        else if (token == "btime") iss >> limits.btime;
        else if (token == "winc") iss >> limits.winc;
        else if (token == "binc") iss >> limits.binc;
        else if (token == "movestogo") iss >> limits.movestogo;
        else if (token == "movetime") iss >> limits.movetime;
        else if (token == "depth") iss >> limits.depth;
        else if (token == "nodes") iss >> limits.nodes;
        else if (token == "infinite") limits.infinite = true;
    }

    const Color stm = pos_.side_to_move();
    const int my_t = (stm == WHITE) ? limits.wtime : limits.btime;
    const int my_i = (stm == WHITE) ? limits.winc : limits.binc;
    const bool sync_low_sd = !limits.infinite && limits.movetime < 0 &&
                             my_t >= 0 && my_t <= 1500 && my_i == 0;
    if (sync_low_sd) {
        searcher_.search(pos_, limits, cfg_, false);
        return;
    }

    Position search_pos = pos_;
    PuctConfig search_cfg = cfg_;
    search_thread_ = std::thread([this, search_pos, limits, search_cfg]() mutable {
        searcher_.search(search_pos, limits, search_cfg, false);
    });
}

void UciTfEngine::run_bench(uint64_t nodes_per_pos, const std::string& model_file) {
    stop_search();
    if (!model_file.empty()) {
        std::string err;
        if (!searcher_.load_model(model_file, &err)) {
            std::cout << "info string vtf load failed (" << err << ")" << std::endl;
        }
    }
    searcher_.clear();

    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();

    PuctConfig bcfg = cfg_;
    bcfg.search_mode = SearchMode::Puct;
    bcfg.max_nodes = std::max<uint64_t>(1, nodes_per_pos);
    bcfg.zero_search = (nodes_per_pos == 1);

    for (const char* fen : BENCH_FENS) {
        Position p;
        p.set_fen(fen);
        SearchLimits lim;
        lim.nodes = bcfg.max_nodes;
        PuctResult res = searcher_.search(p, lim, bcfg, true);
        total_nodes += res.nodes;
    }

    auto t1 = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    uint64_t nps = (ms > 0) ? (total_nodes * 1000ULL) / static_cast<uint64_t>(ms) : total_nodes * 1000ULL;

    std::cout << "bench positions 12 nodes " << total_nodes
              << " time " << ms << " ms"
              << " nps " << nps
              << " rss_mb " << std::fixed << std::setprecision(1) << get_rss_mb()
              << " model " << (searcher_.weights() ? searcher_.weights()->cfg.preset_name() : "fallback_hce")
              << " simd " << simd_backend_name()
              << std::endl;
}

bool UciTfEngine::run_tf_check(const std::string& model_file, const std::vector<std::string>& fens) {
    stop_search();
    std::shared_ptr<const TransformerWeights> w;
    if (!model_file.empty()) {
        std::string err;
        w = load_vtf(model_file, &err);
        if (!w) {
            std::cout << "{\"ok\":false,\"error\":\"" << err << "\"}" << std::endl;
            return false;
        }
    } else {
        w = searcher_.weights();
    }
    if (!w) {
        std::cout << "{\"ok\":false,\"error\":\"no_model_loaded\"}" << std::endl;
        return false;
    }

    std::vector<std::string> targets = fens;
    if (targets.empty()) {
        for (const char* fen : BENCH_FENS) targets.emplace_back(fen);
    }

    EvalScratch scratch;
    scratch.ensure(w->cfg);

    for (const std::string& fen : targets) {
        Position p;
        if (!p.set_fen(fen)) {
            std::cout << "{\"ok\":false,\"error\":\"invalid_fen\",\"fen\":\"" << fen << "\"}" << std::endl;
            return false;
        }
        EvalOutput eo;
        forward(*w, p, scratch, eo);

        MoveList legal;
        movegen::generate_legal(p, legal);

        std::cout << std::setprecision(7)
                  << "{\"ok\":true,\"fen\":\"" << fen << "\""
                  << ",\"simd\":\"" << simd_backend_name() << "\""
                  << ",\"preset\":\"" << w->cfg.preset_name() << "\""
                  << ",\"wdl_logits\":[" << eo.wdl_logits[0] << "," << eo.wdl_logits[1] << "," << eo.wdl_logits[2] << "]"
                  << ",\"wdl_probs\":[" << eo.wdl_probs[0] << "," << eo.wdl_probs[1] << "," << eo.wdl_probs[2] << "]"
                  << ",\"mlh\":" << eo.mlh
                  << ",\"moves\":[";
        for (int i = 0; i < legal.count; ++i) {
            if (i > 0) std::cout << ",";
            float l = move_logit(eo, legal.moves[i], p.side_to_move());
            std::cout << "[\"" << move_to_uci(legal.moves[i]) << "\"," << l << "]";
        }
        std::cout << "]}\n";
    }
    std::cout.flush();
    return true;
}

void UciTfEngine::loop() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string trimmed = trim(line);
        if (trimmed.empty()) continue;

        std::istringstream iss(trimmed);
        std::string cmd;
        iss >> cmd;

        if (cmd == "uci") {
            std::cout << "id name " << TF_ENGINE_NAME << " " << TF_ENGINE_VERSION << "\n"
                      << "id author " << ENGINE_AUTHOR << "\n"
                      << "option name ModelFile type string default <empty>\n"
                      << "option name EvalFile type string default <empty>\n"
                      << "option name UseNNUE type check default true\n"
                      << "option name SearchMode type combo default hybrid var hybrid var puct\n"
                      << "option name Threads type spin default 1 min 1 max 8\n"
                      << "option name MaxNodes type spin default 256 min 1 max 100000\n"
                      << "option name ZeroSearch type check default false\n"
                      << "option name Cpuct type string default 1.75\n"
                      << "option name TacticalGuardDepth type spin default 3 min 0 max 6\n"
                      << "option name Hash type spin default 32 min 4 max 256\n"
                      << "option name Move Overhead type spin default 20 min 0 max 5000\n"
                      << "option name ExplainMoves type check default true\n"
                      << "option name ExplainModelFile type string default <empty>\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            handle_setoption(trimmed);
        } else if (cmd == "ucinewgame") {
            stop_search();
            searcher_.clear();
        } else if (cmd == "position") {
            handle_position(trimmed);
        } else if (cmd == "go") {
            handle_go(trimmed);
        } else if (cmd == "stop") {
            stop_search();
        } else if (cmd == "bench") {
            uint64_t n = 64;
            std::string mf;
            if (iss >> n) {
                n = std::clamp<uint64_t>(n, 1, 2048);
                iss >> mf;
            }
            run_bench(n, mf);
        } else if (cmd == "tfcheck") {
            std::string mf;
            iss >> mf;
            run_tf_check(mf, {});
        } else if (cmd == "d") {
            std::cout << pos_.to_fen() << std::endl;
        } else if (cmd == "quit") {
            stop_search();
            break;
        }
    }
    stop_search();
}

} // namespace vijo::tf
