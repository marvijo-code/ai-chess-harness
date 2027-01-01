#pragma once

#include "types.hpp"
#include <bit>
#include <cstdlib>

namespace vijo::bb {

constexpr Bitboard FILE_A_BB = 0x0101010101010101ULL;
constexpr Bitboard FILE_H_BB = 0x8080808080808080ULL;
constexpr Bitboard RANK_1_BB = 0x00000000000000FFULL;
constexpr Bitboard RANK_2_BB = 0x000000000000FF00ULL;
constexpr Bitboard RANK_7_BB = 0x00FF000000000000ULL;
constexpr Bitboard RANK_8_BB = 0xFF00000000000000ULL;
constexpr Bitboard DARK_SQUARES_BB = 0xAA55AA55AA55AA55ULL;
constexpr Bitboard LIGHT_SQUARES_BB = ~DARK_SQUARES_BB;

constexpr Bitboard square_bb(Square s) { return 1ULL << static_cast<int>(s); }

inline int popcount(Bitboard b) { return std::popcount(b); }

inline Square lsb(Bitboard b) { return static_cast<Square>(std::countr_zero(b)); }

inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

inline bool more_than_one(Bitboard b) { return (b & (b - 1)) != 0; }

inline int manhattan_dist(Square a, Square b) {
    return std::abs(file_of(a) - file_of(b)) + std::abs(rank_of(a) - rank_of(b));
}

inline int chebyshev_dist(Square a, Square b) {
    int df = std::abs(file_of(a) - file_of(b));
    int dr = std::abs(rank_of(a) - rank_of(b));
    return df > dr ? df : dr;
}

inline Bitboard pawn_attacks_bb(Color c, Bitboard pawns) {
    if (c == WHITE) {
        return ((pawns & ~FILE_A_BB) << 7) | ((pawns & ~FILE_H_BB) << 9);
    }
    return ((pawns & ~FILE_H_BB) >> 7) | ((pawns & ~FILE_A_BB) >> 9);
}

struct Magic {
    Bitboard mask;
    Bitboard magic;
    const Bitboard* attacks;
    int shift;

    Bitboard lookup(Bitboard occ) const {
        return attacks[((occ & mask) * magic) >> shift];
    }
};

extern Bitboard FILE_BB[8];
extern Bitboard RANK_BB[8];
extern Bitboard ADJACENT_FILES_BB[8];
extern Bitboard PAWN_ATTACKS[COLOR_NB][SQ_NB];
extern Bitboard KNIGHT_ATTACKS[SQ_NB];
extern Bitboard KING_ATTACKS[SQ_NB];
extern Bitboard BETWEEN_BB[SQ_NB][SQ_NB];
extern Bitboard LINE_BB[SQ_NB][SQ_NB];
extern Bitboard PASSED_MASK[COLOR_NB][SQ_NB];
extern Bitboard FORWARD_FILE_BB[COLOR_NB][SQ_NB];
extern Bitboard OUTPOST_MASK[COLOR_NB][SQ_NB];
extern Bitboard KING_RING[COLOR_NB][SQ_NB];

extern Magic ROOK_MAGICS[SQ_NB];
extern Magic BISHOP_MAGICS[SQ_NB];

void init();

inline Bitboard rook_attacks(Square s, Bitboard occ) {
    return ROOK_MAGICS[s].lookup(occ);
}

inline Bitboard bishop_attacks(Square s, Bitboard occ) {
    return BISHOP_MAGICS[s].lookup(occ);
}

inline Bitboard queen_attacks(Square s, Bitboard occ) {
    return rook_attacks(s, occ) | bishop_attacks(s, occ);
}

} // namespace vijo::bb
