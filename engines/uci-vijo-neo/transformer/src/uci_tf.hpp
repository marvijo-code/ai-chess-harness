#pragma once

#include "position.hpp"
#include "puct.hpp"

#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace vijo::tf {

class UciTfEngine {
public:
    explicit UciTfEngine(const std::string& argv0 = "");
    ~UciTfEngine();

    void loop();
    void run_bench(uint64_t nodes_per_pos = 64, const std::string& model_file = "");
    bool run_tf_check(const std::string& model_file, const std::vector<std::string>& fens);

private:
    void stop_search();
    void handle_setoption(const std::string& line);
    void handle_position(const std::string& line);
    void handle_go(const std::string& line);

    Position pos_;
    std::atomic<bool> stop_flag_{false};
    PuctSearcher searcher_;
    PuctConfig cfg_;
    std::thread search_thread_;
    int move_overhead_ = 20;
};

} // namespace vijo::tf
