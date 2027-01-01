#include "bitboard.hpp"
#include "uci_tf.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    vijo::bb::init();
    vijo::zobrist::init();

    vijo::tf::UciTfEngine engine(argc > 0 ? argv[0] : "");

    if (argc > 1 && std::string(argv[1]) == "bench") {
        uint64_t nodes = 64;
        std::string model_file;
        if (argc > 2) {
            nodes = static_cast<uint64_t>(std::clamp(std::atoi(argv[2]), 1, 4096));
        }
        if (argc > 3) {
            model_file = argv[3];
        }
        engine.run_bench(nodes, model_file);
        return 0;
    }

    if (argc > 1 && std::string(argv[1]) == "tfcheck") {
        std::string model_file = (argc > 2) ? argv[2] : "";
        std::vector<std::string> fens;
        if (argc > 3) {
            std::ifstream fin(argv[3]);
            std::string line;
            while (std::getline(fin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!line.empty() && line[0] != '#') fens.push_back(line);
            }
        }
        bool ok = engine.run_tf_check(model_file, fens);
        return ok ? 0 : 1;
    }

    engine.loop();
    return 0;
}
