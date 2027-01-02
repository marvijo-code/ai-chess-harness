#pragma once

#include <cstdint>
#include <string>

namespace vijo {

using Bitboard = uint64_t;
using Move = uint16_t;

constexpr const char* ENGINE_NAME = "uci-vijo-neo";
constexpr const char* ENGINE_VERSION = "v0.17.0";
constexpr const char* ENGINE_AUTHOR = "Marvijo";

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;

constexpr int SCORE_INF = 32000;
constexpr int SCORE_MATE = 31000;
constexpr int SCORE_MATE_IN_MAX_PLY = SCORE_MATE - MAX_PLY;
constexpr int SCORE_MATED_IN_MAX_PLY = -SCORE_MATE + MAX_PLY;
constexpr int SCORE_NONE = 32001;
constexpr int SCORE_DRAW = 0;

enum Color : int {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
};

constexpr Color operator~(Color c) {
    return static_cast<Color>(static_cast<int>(c) ^ 1);
}

enum PieceType : int {
    NO_PIECE_TYPE = 0,
    PAWN = 1,
    KNIGHT = 2,
    BISHOP = 3,
    ROOK = 4,
    QUEEN = 5,
    KING = 6,
    PIECE_TYPE_NB = 7
};

enum Piece : int {
    NO_PIECE = 0,
    W_PAWN = 1, W_KNIGHT = 2, W_BISHOP = 3, W_ROOK = 4, W_QUEEN = 5, W_KING = 6,
    B_PAWN = 9, B_KNIGHT = 10, B_BISHOP = 11, B_ROOK = 12, B_QUEEN = 13, B_KING = 14,
    PIECE_NB = 16
};

constexpr Piece make_piece(Color c, PieceType pt) {
    return static_cast<Piece>((static_cast<int>(c) << 3) | static_cast<int>(pt));
}

constexpr PieceType piece_type(Piece p) {
    return static_cast<PieceType>(static_cast<int>(p) & 7);
}

constexpr Color piece_color(Piece p) {
    return static_cast<Color>(static_cast<int>(p) >> 3);
}

// Compact 0..11 index for non-empty pieces: 0..5 White P..K, 6..11 Black P..K
constexpr int piece_index(Piece p) {
    return static_cast<int>(piece_color(p)) * 6 + (static_cast<int>(piece_type(p)) - 1);
}

enum Square : int {
    SQ_A1 = 0, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64,
    SQ_NB = 64
};

constexpr int file_of(Square s) { return static_cast<int>(s) & 7; }
constexpr int rank_of(Square s) { return static_cast<int>(s) >> 3; }

constexpr Square make_square(int f, int r) {
    return static_cast<Square>((r << 3) | f);
}

constexpr int relative_rank(Color c, int r) {
    return c == WHITE ? r : (7 - r);
}

constexpr int relative_rank(Color c, Square s) {
    return relative_rank(c, rank_of(s));
}

constexpr Square relative_square(Color c, Square s) {
    return static_cast<Square>(static_cast<int>(s) ^ (c == WHITE ? 0 : 56));
}

constexpr uint8_t WK_CASTLE = 1;
constexpr uint8_t WQ_CASTLE = 2;
constexpr uint8_t BK_CASTLE = 4;
constexpr uint8_t BQ_CASTLE = 8;
constexpr uint8_t ALL_CASTLE = 15;

// 16-bit Move encoding:
// bits  0..5 : from square
// bits  6..11: to square
// bits 12..15: flags
enum MoveFlag : uint16_t {
    MF_QUIET        = 0,
    MF_DOUBLE_PUSH  = 1,
    MF_KING_CASTLE  = 2,
    MF_QUEEN_CASTLE = 3,
    MF_CAPTURE      = 4,
    MF_EP_CAPTURE   = 5,
    MF_PROMO_N      = 8,
    MF_PROMO_B      = 9,
    MF_PROMO_R      = 10,
    MF_PROMO_Q      = 11,
    MF_PROMO_CAP_N  = 12,
    MF_PROMO_CAP_B  = 13,
    MF_PROMO_CAP_R  = 14,
    MF_PROMO_CAP_Q  = 15
};

constexpr Move MOVE_NONE = 0;

constexpr Move make_move(Square from, Square to, MoveFlag flag = MF_QUIET) {
    return static_cast<Move>(
        static_cast<uint16_t>(from) |
        (static_cast<uint16_t>(to) << 6) |
        (static_cast<uint16_t>(flag) << 12)
    );
}

constexpr Square move_from(Move m) { return static_cast<Square>(m & 0x3F); }
constexpr Square move_to(Move m) { return static_cast<Square>((m >> 6) & 0x3F); }
constexpr MoveFlag move_flag(Move m) { return static_cast<MoveFlag>((m >> 12) & 0x0F); }

constexpr bool is_capture(Move m) { return (m & (4u << 12)) != 0; }
constexpr bool is_promotion(Move m) { return (m & (8u << 12)) != 0; }
constexpr bool is_tactical(Move m) { return (m & (12u << 12)) != 0; }
constexpr bool is_ep(Move m) { return move_flag(m) == MF_EP_CAPTURE; }
constexpr bool is_castle(Move m) {
    MoveFlag f = move_flag(m);
    return f == MF_KING_CASTLE || f == MF_QUEEN_CASTLE;
}

constexpr PieceType promo_piece_type(Move m) {
    return static_cast<PieceType>(static_cast<int>(KNIGHT) + ((m >> 12) & 3));
}

inline std::string square_to_str(Square s) {
    if (s == SQ_NONE) return "-";
    std::string out(2, ' ');
    out[0] = static_cast<char>('a' + file_of(s));
    out[1] = static_cast<char>('1' + rank_of(s));
    return out;
}

inline std::string move_to_uci(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string out = square_to_str(move_from(m)) + square_to_str(move_to(m));
    if (is_promotion(m)) {
        static constexpr char PROMO_CHARS[4] = {'n', 'b', 'r', 'q'};
        out.push_back(PROMO_CHARS[(m >> 12) & 3]);
    }
    return out;
}

} // namespace vijo
