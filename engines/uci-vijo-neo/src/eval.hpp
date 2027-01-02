#pragma once

#include "position.hpp"
#include "types.hpp"
#include <array>
#include <cstdint>
#include <string>

namespace vijo {

struct alignas(64) PawnHashEntry {
    uint64_t key;                 // 8B: exact pawn_hash
    Bitboard passed[COLOR_NB];    // 16B: passed pawns per side
    Bitboard pawn_att[COLOR_NB];  // 16B: pawn attacks per side
    Bitboard pawn_span[COLOR_NB]; // 16B: forward pawn attack span per side
    int32_t score;                // 4B: packed MG/EG pawn structure score
    uint8_t pawn_cnt[COLOR_NB];   // 2B: pawn count per side
    uint8_t flags;                // 1B: bit 0 = valid, bit 1 = both_flanks
    uint8_t pad;                  // 1B
};

static_assert(sizeof(PawnHashEntry) == 64, "PawnHashEntry must be 64 bytes");

struct alignas(16) PawnKingEntry {
    uint64_t pawn_key;            // 8B: exact pawn_hash
    int32_t pk_score;             // 4B: pawn/king KB-PSQT + king shield + pawnless flank
    uint8_t wksq;                 // 1B: white king square (SQ_NONE = empty)
    uint8_t bksq;                 // 1B: black king square
    uint8_t shield_danger[2];     // 2B: open-file/storm danger per side
};

static_assert(sizeof(PawnKingEntry) == 16, "PawnKingEntry must be 16 bytes");

class Evaluator {
public:
    static constexpr size_t PAWN_HASH_SIZE = 512; // 512 * 64B = 32 KB (L1/L2-friendly)
    static constexpr size_t PAWN_HASH_MASK = PAWN_HASH_SIZE - 1;
    static constexpr size_t PK_HASH_SIZE   = 512; // 512 * 16B = 8 KB (L1-friendly)
    static constexpr size_t PK_HASH_MASK   = PK_HASH_SIZE - 1;

    Evaluator();

    void clear_pawn_hash();
    int evaluate(const Position& pos);
    int evaluate(const Position& pos, int alpha, int beta, bool* was_lazy = nullptr);

    // Optional Wave 2 EvalFile hook
    bool set_eval_file(const std::string& path);
    const std::string& eval_file() const { return eval_file_; }

private:
    const PawnHashEntry& probe_pawns(const Position& pos);
    const PawnKingEntry& probe_pawn_king(const Position& pos, Square wksq, Square bksq);

    std::array<PawnHashEntry, PAWN_HASH_SIZE> pawn_table_;
    std::array<PawnKingEntry, PK_HASH_SIZE> pk_table_;
    std::string eval_file_;
};

} // namespace vijo
