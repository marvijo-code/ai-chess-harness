#include "bitboard.hpp"
#include "uci.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    vijo::bb::init();
    vijo::zobrist::init();

    vijo::UciEngine engine(argc > 0 ? argv[0] : "");

    if (argc > 1 && std::string(argv[1]) == "bench") {
        int depth = 10;
        std::string eval_file;
        if (argc > 2) {
            depth = std::clamp(std::atoi(argv[2]), 1, 30);
        }
        if (argc > 3) {
            eval_file = argv[3];
        }
        engine.run_bench(depth, eval_file);
        return 0;
    }

    if (argc > 1 && std::string(argv[1]) == "nnuecheck") {
        std::string eval_file = (argc > 2) ? argv[2] : "";
        int plies = (argc > 3) ? std::clamp(std::atoi(argv[3]), 100, 100000) : 10000;
        bool ok = engine.run_nnue_check(eval_file, plies);
        return ok ? 0 : 1;
    }

    engine.loop();
    return 0;
}
