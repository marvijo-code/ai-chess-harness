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

    vijo::UciEngine engine;

    if (argc > 1 && std::string(argv[1]) == "bench") {
        int depth = 10;
        if (argc > 2) {
            depth = std::clamp(std::atoi(argv[2]), 1, 30);
        }
        engine.run_bench(depth);
        return 0;
    }

    engine.loop();
    return 0;
}
