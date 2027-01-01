#include "zobrist.hpp"

namespace vijo::zobrist {

uint64_t PIECE_KEY[PIECE_NB][SQ_NB] = {};
uint64_t SIDE_KEY = 0;
uint64_t CASTLING_KEY[16] = {};
uint64_t EP_KEY[8] = {};

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

} // namespace

void init() {
    uint64_t seed = 0x56494A4F4E454F31ULL; // "VIJONEO1"

    for (int p = 0; p < PIECE_NB; ++p) {
        for (int s = 0; s < SQ_NB; ++s) {
            PIECE_KEY[p][s] = 0;
        }
    }

    for (int c = 0; c < COLOR_NB; ++c) {
        for (int pt = PAWN; pt <= KING; ++pt) {
            Piece p = make_piece(static_cast<Color>(c), static_cast<PieceType>(pt));
            for (int s = 0; s < SQ_NB; ++s) {
                PIECE_KEY[p][s] = splitmix64(seed);
            }
        }
    }

    SIDE_KEY = splitmix64(seed);

    for (int i = 0; i < 16; ++i) {
        CASTLING_KEY[i] = splitmix64(seed);
    }

    for (int f = 0; f < 8; ++f) {
        EP_KEY[f] = splitmix64(seed);
    }
}

} // namespace vijo::zobrist
