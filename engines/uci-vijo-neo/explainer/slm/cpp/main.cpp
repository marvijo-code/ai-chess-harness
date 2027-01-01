#include "slm_runtime.hpp"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

double thread_cpu_ms() {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) * 1e-6;
    }
#endif
    return 0.0;
}

long read_rss_kb(const char* field = "VmRSS:") {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind(field, 0) == 0) {
            std::istringstream iss(line.substr(std::char_traits<char>::length(field)));
            long kb = 0;
            if (iss >> kb) return kb;
        }
    }
    return -1;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::istringstream iss(s);
    std::string item;
    while (std::getline(iss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " --model <file.vslm> [options]\n"
              << "  --vocab <file.vtok>        Optional companion .vtok (if not embedded in .vslm)\n"
              << "  --facts '<json>'           Explain one EXPLAIN_FACTS JSON payload\n"
              << "  --stdin                    Read EXPLAIN_FACTS JSON lines from stdin\n"
              << "  --max-tokens <N>           Max generated tokens (default: 45)\n"
              << "  --temp <float>             Sampling temperature (0.0 = greedy)\n"
              << "  --seed <uint64>            RNG seed (default: 42)\n"
              << "  --dump-logits <id,id,...>  Dump final logits & greedy IDs as JSON (parity check)\n"
              << "  --gen-tokens <N>           Tokens to generate in --dump-logits / --benchmark (default: 32)\n"
              << "  --prompt-tokens <N>        Prompt length for --benchmark (default: 36)\n"
              << "  --benchmark <iters>        Benchmark 1-thread latency and RSS\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string vocab_path;
    std::string facts_json;
    std::string dump_logits_csv;
    bool stdin_mode = false;
    int max_tokens = 45;
    int gen_tokens = 32;
    int prompt_tokens = 36;
    int bench_iters = 0;
    float temperature = 0.0f;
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
        if (arg == "--model") model_path = need("--model");
        else if (arg == "--vocab") vocab_path = need("--vocab");
        else if (arg == "--facts") facts_json = need("--facts");
        else if (arg == "--stdin") stdin_mode = true;
        else if (arg == "--max-tokens") max_tokens = std::stoi(need("--max-tokens"));
        else if (arg == "--gen-tokens") gen_tokens = std::stoi(need("--gen-tokens"));
        else if (arg == "--prompt-tokens") prompt_tokens = std::stoi(need("--prompt-tokens"));
        else if (arg == "--temp") temperature = std::stof(need("--temp"));
        else if (arg == "--seed") seed = std::stoull(need("--seed"));
        else if (arg == "--dump-logits") dump_logits_csv = need("--dump-logits");
        else if (arg == "--benchmark") bench_iters = std::stoi(need("--benchmark"));
        else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    long rss_before_kb = read_rss_kb("VmRSS:");

    vijo_slm::SlmRuntime rt;
    std::string err;
    if (!rt.load(model_path, vocab_path, &err)) {
        std::cerr << "Error loading model: " << err << "\n";
        return 1;
    }

    long rss_after_kb = read_rss_kb("VmRSS:");

    if (!dump_logits_csv.empty()) {
        std::vector<int> prompt_ids = parse_csv_ints(dump_logits_csv);
        const auto& logits = rt.prefill(prompt_ids);
        std::vector<float> first_logits = logits;
        std::vector<int> gen_ids = rt.generate(prompt_ids, gen_tokens, 0.0f, seed);

        std::cout << std::setprecision(7);
        std::cout << "{\"prompt_len\":" << prompt_ids.size() << ",\"logits\":[";
        for (size_t i = 0; i < first_logits.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << first_logits[i];
        }
        std::cout << "],\"generated_ids\":[";
        for (size_t i = 0; i < gen_ids.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << gen_ids[i];
        }
        std::cout << "]}\n";
        return 0;
    }

    if (bench_iters > 0) {
        std::vector<int> prompt;
        prompt.reserve(static_cast<size_t>(prompt_tokens));
        for (int i = 0; i < prompt_tokens; ++i) {
            prompt.push_back((i * 17 + 5) % static_cast<int>(rt.header().vocab_size));
        }

        // Warmup
        rt.generate(prompt, gen_tokens, 0.0f, seed);

        double total_ms = 0.0;
        double min_ms = 1e9;
        double max_ms = 0.0;
        double decode_only_ms = 0.0;
        double cpu_total_ms = 0.0;
        double cpu_decode_ms = 0.0;
        for (int it = 0; it < bench_iters; ++it) {
            double c0 = thread_cpu_ms();
            auto t0 = std::chrono::steady_clock::now();
            const auto& first_logits = rt.prefill(prompt);
            double c1 = thread_cpu_ms();
            auto t1 = std::chrono::steady_clock::now();

            int next_id = 0;
            float best = first_logits[0];
            for (size_t v = 1; v < first_logits.size(); ++v) {
                if (first_logits[v] > best) {
                    best = first_logits[v];
                    next_id = static_cast<int>(v);
                }
            }
            int pos = static_cast<int>(prompt.size());
            for (int step = 0; step < gen_tokens; ++step) {
                if (pos >= static_cast<int>(rt.header().max_seq_len)) break;
                const auto& lg = rt.forward_token(next_id, pos, true);
                ++pos;
                next_id = 0;
                best = lg[0];
                for (size_t v = 1; v < lg.size(); ++v) {
                    if (lg[v] > best) {
                        best = lg[v];
                        next_id = static_cast<int>(v);
                    }
                }
            }
            auto t2 = std::chrono::steady_clock::now();
            double c2 = thread_cpu_ms();
            double iter_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
            double dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            total_ms += iter_ms;
            decode_only_ms += dec_ms;
            cpu_total_ms += (c2 - c0);
            cpu_decode_ms += (c2 - c1);
            if (iter_ms < min_ms) min_ms = iter_ms;
            if (iter_ms > max_ms) max_ms = iter_ms;
        }

        long rss_peak_kb = read_rss_kb("VmHWM:");
        long rss_final_kb = read_rss_kb("VmRSS:");
        double avg_ms = total_ms / static_cast<double>(bench_iters);
        double avg_dec_ms = decode_only_ms / static_cast<double>(bench_iters);
        double avg_cpu_ms = cpu_total_ms / static_cast<double>(bench_iters);
        double avg_cpu_dec_ms = cpu_decode_ms / static_cast<double>(bench_iters);
        double extra_rss_mb = (rss_final_kb >= 0 && rss_before_kb >= 0)
                                  ? static_cast<double>(rss_final_kb - rss_before_kb) / 1024.0
                                  : -1.0;

        std::cout << std::fixed << std::setprecision(2)
                  << "{\"param_count\":" << rt.param_count()
                  << ",\"iters\":" << bench_iters
                  << ",\"prompt_tokens\":" << prompt_tokens
                  << ",\"gen_tokens\":" << gen_tokens
                  << ",\"avg_total_ms\":" << avg_ms
                  << ",\"avg_decode_ms\":" << avg_dec_ms
                  << ",\"avg_cpu_total_ms\":" << avg_cpu_ms
                  << ",\"avg_cpu_decode_ms\":" << avg_cpu_dec_ms
                  << ",\"min_total_ms\":" << min_ms
                  << ",\"max_total_ms\":" << max_ms
                  << ",\"rss_before_mb\":" << (rss_before_kb / 1024.0)
                  << ",\"rss_after_load_mb\":" << (rss_after_kb / 1024.0)
                  << ",\"rss_final_mb\":" << (rss_final_kb / 1024.0)
                  << ",\"rss_peak_mb\":" << (rss_peak_kb / 1024.0)
                  << ",\"extra_rss_mb\":" << extra_rss_mb
                  << ",\"avx2_enabled\":"
#if defined(__AVX2__)
                  << "true"
#else
                  << "false"
#endif
                  << "}\n";
        return 0;
    }

    auto emit_one = [&](const std::string& line) {
        if (line.empty()) return;
        vijo_slm::ExplainOutput out = rt.explain_facts_json(line, max_tokens, temperature, seed);
        std::string b64 = vijo_slm::base64_encode(out.thinking);
        std::cout << "info string COMMENT " << out.comment << "\n";
        std::cout << "info string THINKING_B64 " << b64 << "\n" << std::flush;
    };

    if (!facts_json.empty()) {
        emit_one(facts_json);
        return 0;
    }

    if (stdin_mode) {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (!line.empty()) emit_one(line);
        }
        return 0;
    }

    print_usage(argv[0]);
    return 2;
}
