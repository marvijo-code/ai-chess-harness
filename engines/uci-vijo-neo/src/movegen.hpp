#pragma once

#include "position.hpp"
#include "types.hpp"
#include <cstdint>

namespace vijo {

struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;

    void push(Move m) { moves[count++] = m; }
    void clear() { count = 0; }
};

namespace movegen {

void generate_all(const Position& pos, MoveList& list);
void generate_captures(const Position& pos, MoveList& list);
void generate_quiets(const Position& pos, MoveList& list);
void generate_legal(const Position& pos, MoveList& list);

uint64_t perft(Position& pos, int depth);
uint64_t perft_divide(Position& pos, int depth);

} // namespace movegen

} // namespace vijo
