#pragma once

#include "types.hpp"
#include <cstdint>

namespace vijo::zobrist {

extern uint64_t PIECE_KEY[PIECE_NB][SQ_NB];
extern uint64_t SIDE_KEY;
extern uint64_t CASTLING_KEY[16];
extern uint64_t EP_KEY[8];

void init();

} // namespace vijo::zobrist
