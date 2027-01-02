#pragma once

#include "bitboard.hpp"
#include "types.hpp"
#include <string>
#include <vector>

namespace vijo {

struct UndoInfo {
    Move move;
    Piece captured;
    uint8_t castling;
    Square ep_sq;
    int halfmove;
    uint64_t hash;
    uint64_t pawn_hash;
    uint64_t non_pawn_hash[COLOR_NB];
    uint64_t minor_hash;
    uint64_t major_hash;
};

class Position {
public:
    static constexpr const char* STARTPOS_FEN =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    Position();

    void clear();
    void set_startpos();
    bool set_fen(const std::string& fen);
    std::string to_fen() const;

    void make_move(Move m);
    void unmake_move();
    void make_null_move();
    void unmake_null_move();

    Bitboard pieces() const { return by_type_[NO_PIECE_TYPE]; }
    Bitboard pieces(Color c) const { return by_color_[c]; }
    Bitboard pieces(PieceType pt) const { return by_type_[pt]; }
    Bitboard pieces(Color c, PieceType pt) const { return by_color_[c] & by_type_[pt]; }
    Bitboard pieces(Color c, PieceType pt1, PieceType pt2) const {
        return by_color_[c] & (by_type_[pt1] | by_type_[pt2]);
    }

    Piece piece_on(Square s) const { return board_[s]; }
    Square king_sq(Color c) const { return bb::lsb(pieces(c, KING)); }

    Color side_to_move() const { return stm_; }
    uint8_t castling_rights() const { return castling_; }
    Square ep_square() const { return ep_sq_; }
    int halfmove_clock() const { return halfmove_; }
    int fullmove_number() const { return fullmove_; }
    uint64_t hash() const { return hash_; }
    uint64_t pawn_hash() const { return pawn_hash_; }
    uint64_t non_pawn_hash(Color c) const { return non_pawn_hash_[c]; }
    uint64_t minor_hash() const { return minor_hash_; }
    uint64_t major_hash() const { return major_hash_; }
    uint64_t compute_minor_hash_scratch() const;
    uint64_t compute_major_hash_scratch() const;
    int game_ply() const { return static_cast<int>(history_.size()); }

    bool is_square_attacked(Square sq, Color by) const;
    bool is_square_attacked_occ(Square sq, Color by, Bitboard occ, Bitboard exclude_enemy = 0) const;
    bool in_check() const { return is_square_attacked(king_sq(stm_), ~stm_); }
    Bitboard pinned_pieces(Color c) const;
    bool is_legal(Move m) const;
    bool is_legal_fast(Move m, Bitboard pinned, bool in_check) const;
    bool is_pseudo_legal(Move m) const;
    bool gives_check(Move m) const;

    bool is_repetition(int search_ply) const;
    bool is_fifty_move_draw() const { return halfmove_ >= 100; }
    bool is_insufficient_material() const;
    bool has_non_pawn_material(Color c) const {
        return (by_color_[c] & (by_type_[KNIGHT] | by_type_[BISHOP] | by_type_[ROOK] | by_type_[QUEEN])) != 0;
    }

    bool see_ge(Move m, int threshold) const;
    Move parse_uci_move(const std::string& uci) const;

private:
    void put_piece(Piece p, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);
    void put_piece_nohash(Piece p, Square s);
    void remove_piece_nohash(Square s);
    void move_piece_nohash(Square from, Square to);
    Bitboard attackers_to(Square sq, Bitboard occ) const;

    Bitboard by_type_[PIECE_TYPE_NB] = {};
    Bitboard by_color_[COLOR_NB] = {};
    Piece board_[SQ_NB] = {};

    Color stm_ = WHITE;
    uint8_t castling_ = 0;
    Square ep_sq_ = SQ_NONE;
    int halfmove_ = 0;
    int fullmove_ = 1;
    uint64_t hash_ = 0;
    uint64_t pawn_hash_ = 0;
    uint64_t non_pawn_hash_[COLOR_NB] = {};
    uint64_t minor_hash_ = 0;
    uint64_t major_hash_ = 0;

    std::vector<UndoInfo> history_;
};

} // namespace vijo
