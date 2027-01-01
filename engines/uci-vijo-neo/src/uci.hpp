#pragma once

#include "position.hpp"
#include "search.hpp"
#include "tt.hpp"

#include <atomic>
#include <string>
#include <thread>

namespace vijo {

class UciEngine {
public:
    explicit UciEngine(const std::string& argv0 = "");
    ~UciEngine();

    void loop();
    void run_bench(int depth = 10, const std::string& eval_file = "");
    bool run_nnue_check(const std::string& eval_file = "", int plies = 10000);

private:
    void stop_search();
    void handle_setoption(const std::string& line);
    void handle_position(const std::string& line);
    void handle_go(const std::string& line);
    void handle_perft(int depth);

    TranspositionTable tt_;
    std::atomic<bool> stop_flag_{false};
    Searcher searcher_;
    Position pos_;
    int move_overhead_ = 20;
    std::thread search_thread_;
};

} // namespace vijo
