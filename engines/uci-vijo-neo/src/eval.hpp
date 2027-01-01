#pragma once

#include "position.hpp"
#include "types.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace vijo {

struct PawnHashEntry {
    uint64_t key;
    Bitboard passed[COLOR_NB];
    int32_t score;
    uint32_t valid;
};

static_assert(sizeof(PawnHashEntry) == 32, "PawnHashEntry must be 32 bytes");

class Evaluator {
public:
    static constexpr size_t PAWN_HASH_SIZE = 32768; // 32K entries * 32B = 1 MB
    static constexpr size_t PAWN_HASH_MASK = PAWN_HASH_SIZE - 1;

    Evaluator();

    void clear_pawn_hash();
    int evaluate(const Position& pos);

    // Optional Wave 2 EvalFile hook
    bool set_eval_file(const std::string& path);
    const std::string& eval_file() const { return eval_file_; }

private:
    const PawnHashEntry& probe_pawns(const Position& pos);

    std::vector<PawnHashEntry> pawn_table_;
    std::string eval_file_;
};

} // namespace vijo
