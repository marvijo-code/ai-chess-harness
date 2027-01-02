#include "position.hpp"
#include "movegen.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace vijo {

namespace {

constexpr uint8_t make_castling_mask(int sq) {
    uint8_t m = ALL_CASTLE;
    if (sq == SQ_A1) m &= static_cast<uint8_t>(~WQ_CASTLE);
    if (sq == SQ_E1) m &= static_cast<uint8_t>(~(WK_CASTLE | WQ_CASTLE));
    if (sq == SQ_H1) m &= static_cast<uint8_t>(~WK_CASTLE);
    if (sq == SQ_A8) m &= static_cast<uint8_t>(~BQ_CASTLE);
    if (sq == SQ_E8) m &= static_cast<uint8_t>(~(BK_CASTLE | BQ_CASTLE));
    if (sq == SQ_H8) m &= static_cast<uint8_t>(~BK_CASTLE);
    return m;
}

constexpr uint8_t CASTLING_MASK[64] = {
    make_castling_mask(0),  make_castling_mask(1),  make_castling_mask(2),  make_castling_mask(3),
    make_castling_mask(4),  make_castling_mask(5),  make_castling_mask(6),  make_castling_mask(7),
    make_castling_mask(8),  make_castling_mask(9),  make_castling_mask(10), make_castling_mask(11),
    make_castling_mask(12), make_castling_mask(13), make_castling_mask(14), make_castling_mask(15),
    make_castling_mask(16), make_castling_mask(17), make_castling_mask(18), make_castling_mask(19),
    make_castling_mask(20), make_castling_mask(21), make_castling_mask(22), make_castling_mask(23),
    make_castling_mask(24), make_castling_mask(25), make_castling_mask(26), make_castling_mask(27),
    make_castling_mask(28), make_castling_mask(29), make_castling_mask(30), make_castling_mask(31),
    make_castling_mask(32), make_castling_mask(33), make_castling_mask(34), make_castling_mask(35),
    make_castling_mask(36), make_castling_mask(37), make_castling_mask(38), make_castling_mask(39),
    make_castling_mask(40), make_castling_mask(41), make_castling_mask(42), make_castling_mask(43),
    make_castling_mask(44), make_castling_mask(45), make_castling_mask(46), make_castling_mask(47),
    make_castling_mask(48), make_castling_mask(49), make_castling_mask(50), make_castling_mask(51),
    make_castling_mask(52), make_castling_mask(53), make_castling_mask(54), make_castling_mask(55),
    make_castling_mask(56), make_castling_mask(57), make_castling_mask(58), make_castling_mask(59),
    make_castling_mask(60), make_castling_mask(61), make_castling_mask(62), make_castling_mask(63)
};

constexpr int SEE_VALUES[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 950, 20000};

Piece char_to_piece(char ch) {
    switch (ch) {
        case 'P': return W_PAWN;
        case 'N': return W_KNIGHT;
        case 'B': return W_BISHOP;
        case 'R': return W_ROOK;
        case 'Q': return W_QUEEN;
        case 'K': return W_KING;
        case 'p': return B_PAWN;
        case 'n': return B_KNIGHT;
        case 'b': return B_BISHOP;
        case 'r': return B_ROOK;
        case 'q': return B_QUEEN;
        case 'k': return B_KING;
        default: return NO_PIECE;
    }
}

char piece_to_char(Piece p) {
    switch (p) {
        case W_PAWN: return 'P';
        case W_KNIGHT: return 'N';
        case W_BISHOP: return 'B';
        case W_ROOK: return 'R';
        case W_QUEEN: return 'Q';
        case W_KING: return 'K';
        case B_PAWN: return 'p';
        case B_KNIGHT: return 'n';
        case B_BISHOP: return 'b';
        case B_ROOK: return 'r';
        case B_QUEEN: return 'q';
        case B_KING: return 'k';
        default: return '?';
    }
}

} // namespace

Position::Position() {
    history_.reserve(1024);
    clear();
}

void Position::clear() {
    for (int i = 0; i < PIECE_TYPE_NB; ++i) by_type_[i] = 0;
    for (int i = 0; i < COLOR_NB; ++i) by_color_[i] = 0;
    for (int i = 0; i < SQ_NB; ++i) board_[i] = NO_PIECE;
    stm_ = WHITE;
    castling_ = 0;
    ep_sq_ = SQ_NONE;
    halfmove_ = 0;
    fullmove_ = 1;
    hash_ = 0;
    pawn_hash_ = 0;
    non_pawn_hash_[WHITE] = 0;
    non_pawn_hash_[BLACK] = 0;
    minor_hash_ = 0;
    major_hash_ = 0;
    history_.clear();
}

void Position::put_piece(Piece p, Square s) {
    Bitboard b = bb::square_bb(s);
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    board_[s] = p;
    by_type_[NO_PIECE_TYPE] |= b;
    by_type_[pt] |= b;
    by_color_[c] |= b;
    uint64_t key = zobrist::PIECE_KEY[p][s];
    hash_ ^= key;
    if (pt == PAWN) {
        pawn_hash_ ^= key;
    } else {
        non_pawn_hash_[c] ^= key;
        if (pt == KING) {
            minor_hash_ ^= key;
            major_hash_ ^= key;
        } else if (pt == KNIGHT || pt == BISHOP) {
            minor_hash_ ^= key;
        } else {
            major_hash_ ^= key;
        }
    }
}

void Position::remove_piece(Square s) {
    Piece p = board_[s];
    Bitboard b = bb::square_bb(s);
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    board_[s] = NO_PIECE;
    by_type_[NO_PIECE_TYPE] ^= b;
    by_type_[pt] ^= b;
    by_color_[c] ^= b;
    uint64_t key = zobrist::PIECE_KEY[p][s];
    hash_ ^= key;
    if (pt == PAWN) {
        pawn_hash_ ^= key;
    } else {
        non_pawn_hash_[c] ^= key;
        if (pt == KING) {
            minor_hash_ ^= key;
            major_hash_ ^= key;
        } else if (pt == KNIGHT || pt == BISHOP) {
            minor_hash_ ^= key;
        } else {
            major_hash_ ^= key;
        }
    }
}

void Position::move_piece(Square from, Square to) {
    Piece p = board_[from];
    Bitboard from_to = bb::square_bb(from) | bb::square_bb(to);
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    board_[from] = NO_PIECE;
    board_[to] = p;
    by_type_[NO_PIECE_TYPE] ^= from_to;
    by_type_[pt] ^= from_to;
    by_color_[c] ^= from_to;
    uint64_t delta_key = zobrist::PIECE_KEY[p][from] ^ zobrist::PIECE_KEY[p][to];
    hash_ ^= delta_key;
    if (pt == PAWN) {
        pawn_hash_ ^= delta_key;
    } else {
        non_pawn_hash_[c] ^= delta_key;
        if (pt == KING) {
            minor_hash_ ^= delta_key;
            major_hash_ ^= delta_key;
        } else if (pt == KNIGHT || pt == BISHOP) {
            minor_hash_ ^= delta_key;
        } else {
            major_hash_ ^= delta_key;
        }
    }
}

uint64_t Position::compute_minor_hash_scratch() const {
    uint64_t h = 0;
    for (int s = 0; s < SQ_NB; ++s) {
        Piece p = board_[s];
        if (p == NO_PIECE) continue;
        PieceType pt = piece_type(p);
        if (pt == KNIGHT || pt == BISHOP || pt == KING) {
            h ^= zobrist::PIECE_KEY[p][s];
        }
    }
    return h;
}

uint64_t Position::compute_major_hash_scratch() const {
    uint64_t h = 0;
    for (int s = 0; s < SQ_NB; ++s) {
        Piece p = board_[s];
        if (p == NO_PIECE) continue;
        PieceType pt = piece_type(p);
        if (pt == ROOK || pt == QUEEN || pt == KING) {
            h ^= zobrist::PIECE_KEY[p][s];
        }
    }
    return h;
}

void Position::put_piece_nohash(Piece p, Square s) {
    Bitboard b = bb::square_bb(s);
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    board_[s] = p;
    by_type_[NO_PIECE_TYPE] |= b;
    by_type_[pt] |= b;
    by_color_[c] |= b;
}

void Position::remove_piece_nohash(Square s) {
    Piece p = board_[s];
    Bitboard b = bb::square_bb(s);
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    board_[s] = NO_PIECE;
    by_type_[NO_PIECE_TYPE] ^= b;
    by_type_[pt] ^= b;
    by_color_[c] ^= b;
}

void Position::move_piece_nohash(Square from, Square to) {
    Piece p = board_[from];
    Bitboard from_to = bb::square_bb(from) | bb::square_bb(to);
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    board_[from] = NO_PIECE;
    board_[to] = p;
    by_type_[NO_PIECE_TYPE] ^= from_to;
    by_type_[pt] ^= from_to;
    by_color_[c] ^= from_to;
}

void Position::set_startpos() {
    set_fen(STARTPOS_FEN);
}

bool Position::set_fen(const std::string& fen) {
    clear();
    std::istringstream iss(fen);
    std::string board_part, stm_part, castle_part, ep_part;
    if (!(iss >> board_part >> stm_part >> castle_part >> ep_part)) {
        return false;
    }

    int r = 7;
    int f = 0;
    for (char ch : board_part) {
        if (ch == '/') {
            if (f != 8) return false;
            --r;
            f = 0;
        } else if (ch >= '1' && ch <= '8') {
            f += ch - '0';
            if (f > 8) return false;
        } else {
            Piece p = char_to_piece(ch);
            if (p == NO_PIECE || r < 0 || f >= 8) return false;
            put_piece(p, make_square(f, r));
            ++f;
        }
    }
    if (r != 0 || f != 8) return false;
    if (bb::popcount(pieces(WHITE, KING)) != 1 || bb::popcount(pieces(BLACK, KING)) != 1) {
        return false;
    }

    if (stm_part == "w") stm_ = WHITE;
    else if (stm_part == "b") stm_ = BLACK;
    else return false;

    castling_ = 0;
    if (castle_part != "-") {
        for (char ch : castle_part) {
            if (ch == 'K') castling_ |= WK_CASTLE;
            else if (ch == 'Q') castling_ |= WQ_CASTLE;
            else if (ch == 'k') castling_ |= BK_CASTLE;
            else if (ch == 'q') castling_ |= BQ_CASTLE;
            else return false;
        }
    }

    ep_sq_ = SQ_NONE;
    if (ep_part != "-" && ep_part.size() == 2) {
        int ef = ep_part[0] - 'a';
        int er = ep_part[1] - '1';
        if (ef >= 0 && ef < 8 && (er == 2 || er == 5)) {
            ep_sq_ = make_square(ef, er);
        }
    }

    halfmove_ = 0;
    fullmove_ = 1;
    if (iss >> halfmove_) {
        if (halfmove_ < 0) halfmove_ = 0;
        if (iss >> fullmove_) {
            if (fullmove_ < 1) fullmove_ = 1;
        }
    }

    if (stm_ == BLACK) hash_ ^= zobrist::SIDE_KEY;
    hash_ ^= zobrist::CASTLING_KEY[castling_];
    if (ep_sq_ != SQ_NONE) hash_ ^= zobrist::EP_KEY[file_of(ep_sq_)];

    return true;
}

std::string Position::to_fen() const {
    std::ostringstream oss;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board_[make_square(f, r)];
            if (p == NO_PIECE) {
                ++empty;
            } else {
                if (empty > 0) {
                    oss << empty;
                    empty = 0;
                }
                oss << piece_to_char(p);
            }
        }
        if (empty > 0) oss << empty;
        if (r > 0) oss << '/';
    }

    oss << (stm_ == WHITE ? " w " : " b ");

    if (castling_ == 0) {
        oss << '-';
    } else {
        if (castling_ & WK_CASTLE) oss << 'K';
        if (castling_ & WQ_CASTLE) oss << 'Q';
        if (castling_ & BK_CASTLE) oss << 'k';
        if (castling_ & BQ_CASTLE) oss << 'q';
    }

    oss << ' ' << square_to_str(ep_sq_) << ' ' << halfmove_ << ' ' << fullmove_;
    return oss.str();
}

void Position::make_move(Move m) {
    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);
    Color us = stm_;
    Piece moved = board_[from];
    Piece captured = (flag == MF_EP_CAPTURE)
        ? make_piece(~us, PAWN)
        : board_[to];

    history_.push_back(UndoInfo{
        m,
        captured,
        castling_,
        ep_sq_,
        halfmove_,
        hash_,
        pawn_hash_,
        {non_pawn_hash_[WHITE], non_pawn_hash_[BLACK]},
        minor_hash_,
        major_hash_
    });

    if (ep_sq_ != SQ_NONE) {
        hash_ ^= zobrist::EP_KEY[file_of(ep_sq_)];
        ep_sq_ = SQ_NONE;
    }

    hash_ ^= zobrist::CASTLING_KEY[castling_];
    castling_ &= static_cast<uint8_t>(CASTLING_MASK[from] & CASTLING_MASK[to]);
    hash_ ^= zobrist::CASTLING_KEY[castling_];

    if (piece_type(moved) == PAWN || is_capture(m)) {
        halfmove_ = 0;
    } else {
        ++halfmove_;
    }

    if (flag == MF_EP_CAPTURE) {
        Square cap_sq = static_cast<Square>(us == WHITE ? (to - 8) : (to + 8));
        remove_piece(cap_sq);
        move_piece(from, to);
    } else if (flag == MF_KING_CASTLE) {
        move_piece(from, to);
        if (us == WHITE) move_piece(SQ_H1, SQ_F1);
        else move_piece(SQ_H8, SQ_F8);
    } else if (flag == MF_QUEEN_CASTLE) {
        move_piece(from, to);
        if (us == WHITE) move_piece(SQ_A1, SQ_D1);
        else move_piece(SQ_A8, SQ_D8);
    } else {
        if (is_capture(m)) {
            remove_piece(to);
        }
        if (is_promotion(m)) {
            remove_piece(from);
            put_piece(make_piece(us, promo_piece_type(m)), to);
        } else {
            move_piece(from, to);
            if (flag == MF_DOUBLE_PUSH) {
                ep_sq_ = static_cast<Square>((static_cast<int>(from) + static_cast<int>(to)) >> 1);
                hash_ ^= zobrist::EP_KEY[file_of(ep_sq_)];
            }
        }
    }

    if (us == BLACK) ++fullmove_;
    stm_ = ~us;
    hash_ ^= zobrist::SIDE_KEY;
}

void Position::unmake_move() {
    UndoInfo u = history_.back();
    history_.pop_back();

    stm_ = ~stm_;
    Color us = stm_;
    if (us == BLACK) --fullmove_;

    Move m = u.move;
    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);

    if (flag == MF_EP_CAPTURE) {
        move_piece_nohash(to, from);
        Square cap_sq = static_cast<Square>(us == WHITE ? (to - 8) : (to + 8));
        put_piece_nohash(u.captured, cap_sq);
    } else if (flag == MF_KING_CASTLE) {
        move_piece_nohash(to, from);
        if (us == WHITE) move_piece_nohash(SQ_F1, SQ_H1);
        else move_piece_nohash(SQ_F8, SQ_H8);
    } else if (flag == MF_QUEEN_CASTLE) {
        move_piece_nohash(to, from);
        if (us == WHITE) move_piece_nohash(SQ_D1, SQ_A1);
        else move_piece_nohash(SQ_D8, SQ_A8);
    } else if (is_promotion(m)) {
        remove_piece_nohash(to);
        put_piece_nohash(make_piece(us, PAWN), from);
        if (u.captured != NO_PIECE) {
            put_piece_nohash(u.captured, to);
        }
    } else {
        move_piece_nohash(to, from);
        if (u.captured != NO_PIECE) {
            put_piece_nohash(u.captured, to);
        }
    }

    castling_ = u.castling;
    ep_sq_ = u.ep_sq;
    halfmove_ = u.halfmove;
    hash_ = u.hash;
    pawn_hash_ = u.pawn_hash;
    non_pawn_hash_[WHITE] = u.non_pawn_hash[WHITE];
    non_pawn_hash_[BLACK] = u.non_pawn_hash[BLACK];
    minor_hash_ = u.minor_hash;
    major_hash_ = u.major_hash;
}

void Position::make_null_move() {
    history_.push_back(UndoInfo{
        MOVE_NONE,
        NO_PIECE,
        castling_,
        ep_sq_,
        halfmove_,
        hash_,
        pawn_hash_,
        {non_pawn_hash_[WHITE], non_pawn_hash_[BLACK]},
        minor_hash_,
        major_hash_
    });

    if (ep_sq_ != SQ_NONE) {
        hash_ ^= zobrist::EP_KEY[file_of(ep_sq_)];
        ep_sq_ = SQ_NONE;
    }
    ++halfmove_;
    if (stm_ == BLACK) ++fullmove_;
    stm_ = ~stm_;
    hash_ ^= zobrist::SIDE_KEY;
}

void Position::unmake_null_move() {
    UndoInfo u = history_.back();
    history_.pop_back();

    stm_ = ~stm_;
    if (stm_ == BLACK) --fullmove_;
    castling_ = u.castling;
    ep_sq_ = u.ep_sq;
    halfmove_ = u.halfmove;
    hash_ = u.hash;
    pawn_hash_ = u.pawn_hash;
    non_pawn_hash_[WHITE] = u.non_pawn_hash[WHITE];
    non_pawn_hash_[BLACK] = u.non_pawn_hash[BLACK];
    minor_hash_ = u.minor_hash;
    major_hash_ = u.major_hash;
}

bool Position::is_square_attacked(Square sq, Color by) const {
    if (bb::PAWN_ATTACKS[~by][sq] & pieces(by, PAWN)) return true;
    if (bb::KNIGHT_ATTACKS[sq] & pieces(by, KNIGHT)) return true;
    if (bb::KING_ATTACKS[sq] & pieces(by, KING)) return true;

    Bitboard occ = pieces();
    if (bb::bishop_attacks(sq, occ) & pieces(by, BISHOP, QUEEN)) return true;
    if (bb::rook_attacks(sq, occ) & pieces(by, ROOK, QUEEN)) return true;
    return false;
}

bool Position::is_square_attacked_occ(Square sq, Color by, Bitboard occ, Bitboard exclude_enemy) const {
    Bitboard enemy = by_color_[by] & ~exclude_enemy;
    if (bb::PAWN_ATTACKS[~by][sq] & (enemy & by_type_[PAWN])) return true;
    if (bb::KNIGHT_ATTACKS[sq] & (enemy & by_type_[KNIGHT])) return true;
    if (bb::KING_ATTACKS[sq] & (enemy & by_type_[KING])) return true;
    if (bb::bishop_attacks(sq, occ) & (enemy & (by_type_[BISHOP] | by_type_[QUEEN]))) return true;
    if (bb::rook_attacks(sq, occ) & (enemy & (by_type_[ROOK] | by_type_[QUEEN]))) return true;
    return false;
}

Bitboard Position::pinned_pieces(Color c) const {
    Square ksq = king_sq(c);
    Color them = ~c;
    Bitboard occ = pieces();
    Bitboard own = pieces(c);
    Bitboard pinned = 0;

    Bitboard snipers =
        (bb::rook_attacks(ksq, 0) & pieces(them, ROOK, QUEEN)) |
        (bb::bishop_attacks(ksq, 0) & pieces(them, BISHOP, QUEEN));
    while (snipers) {
        Square s = bb::pop_lsb(snipers);
        Bitboard between = bb::BETWEEN_BB[ksq][s] & occ;
        if (between && !bb::more_than_one(between)) {
            pinned |= (between & own);
        }
    }
    return pinned;
}

bool Position::is_legal_fast(Move m, Bitboard pinned, bool in_check) const {
    if (!in_check) {
        Color us = stm_;
        Square from = move_from(m);
        Square ksq = king_sq(us);
        MoveFlag flag = move_flag(m);
        if (from != ksq && flag != MF_EP_CAPTURE) {
            if (!(pinned & bb::square_bb(from))) return true;
            return (bb::LINE_BB[ksq][from] & bb::square_bb(move_to(m))) != 0;
        }
    }
    return is_legal(m);
}

bool Position::is_legal(Move m) const {
    Color us = stm_;
    Color them = ~us;
    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);

    if (flag == MF_KING_CASTLE || flag == MF_QUEEN_CASTLE) {
        // Path & check validation was already done in movegen, verify target safety
        return !is_square_attacked(to, them);
    }

    Square ksq = king_sq(us);
    Bitboard occ = pieces();

    if (from == ksq) {
        Bitboard new_occ = (occ ^ bb::square_bb(from)) | bb::square_bb(to);
        return !is_square_attacked_occ(to, them, new_occ, bb::square_bb(to));
    }

    if (flag == MF_EP_CAPTURE) {
        Square cap_sq = static_cast<Square>(us == WHITE ? (to - 8) : (to + 8));
        Bitboard cap_bb = bb::square_bb(cap_sq);
        Bitboard new_occ = (occ ^ bb::square_bb(from) ^ cap_bb) | bb::square_bb(to);
        return !is_square_attacked_occ(ksq, them, new_occ, cap_bb);
    }

    Bitboard new_occ = (occ ^ bb::square_bb(from)) | bb::square_bb(to);
    return !is_square_attacked_occ(ksq, them, new_occ, bb::square_bb(to));
}

bool Position::is_pseudo_legal(Move m) const {
    if (m == MOVE_NONE) return false;
    Square from = move_from(m);
    Square to = move_to(m);
    if (from == to) return false;

    Color us = stm_;
    Color them = ~us;
    Piece pc = board_[from];
    if (pc == NO_PIECE || piece_color(pc) != us) return false;

    Piece cap = board_[to];
    if (cap != NO_PIECE && (piece_color(cap) == us || piece_type(cap) == KING)) return false;

    PieceType pt = piece_type(pc);
    MoveFlag flag = move_flag(m);
    Bitboard occ = pieces();
    Bitboard to_bb = bb::square_bb(to);

    if (flag == MF_KING_CASTLE) {
        if (pt != KING) return false;
        if (us == WHITE) {
            return from == SQ_E1 && to == SQ_G1 && (castling_ & WK_CASTLE) &&
                   board_[SQ_H1] == W_ROOK &&
                   !(occ & (bb::square_bb(SQ_F1) | bb::square_bb(SQ_G1))) &&
                   !is_square_attacked(SQ_E1, BLACK) &&
                   !is_square_attacked(SQ_F1, BLACK) &&
                   !is_square_attacked(SQ_G1, BLACK);
        }
        return from == SQ_E8 && to == SQ_G8 && (castling_ & BK_CASTLE) &&
               board_[SQ_H8] == B_ROOK &&
               !(occ & (bb::square_bb(SQ_F8) | bb::square_bb(SQ_G8))) &&
               !is_square_attacked(SQ_E8, WHITE) &&
               !is_square_attacked(SQ_F8, WHITE) &&
               !is_square_attacked(SQ_G8, WHITE);
    }

    if (flag == MF_QUEEN_CASTLE) {
        if (pt != KING) return false;
        if (us == WHITE) {
            return from == SQ_E1 && to == SQ_C1 && (castling_ & WQ_CASTLE) &&
                   board_[SQ_A1] == W_ROOK &&
                   !(occ & (bb::square_bb(SQ_B1) | bb::square_bb(SQ_C1) | bb::square_bb(SQ_D1))) &&
                   !is_square_attacked(SQ_E1, BLACK) &&
                   !is_square_attacked(SQ_D1, BLACK) &&
                   !is_square_attacked(SQ_C1, BLACK);
        }
        return from == SQ_E8 && to == SQ_C8 && (castling_ & BQ_CASTLE) &&
               board_[SQ_A8] == B_ROOK &&
               !(occ & (bb::square_bb(SQ_B8) | bb::square_bb(SQ_C8) | bb::square_bb(SQ_D8))) &&
               !is_square_attacked(SQ_E8, WHITE) &&
               !is_square_attacked(SQ_D8, WHITE) &&
               !is_square_attacked(SQ_C8, WHITE);
    }

    if (pt == PAWN) {
        int push = (us == WHITE) ? 8 : -8;
        int rr = relative_rank(us, from);

        if (flag == MF_EP_CAPTURE) {
            if (to != ep_sq_ || ep_sq_ == SQ_NONE || cap != NO_PIECE) return false;
            if (!(bb::PAWN_ATTACKS[us][from] & to_bb)) return false;
            Square cap_sq = static_cast<Square>(static_cast<int>(to) - push);
            return board_[cap_sq] == make_piece(them, PAWN);
        }
        if (flag == MF_DOUBLE_PUSH) {
            if (rr != 1 || cap != NO_PIECE) return false;
            if (static_cast<int>(to) != static_cast<int>(from) + 2 * push) return false;
            return board_[static_cast<int>(from) + push] == NO_PIECE;
        }
        if (is_promotion(m)) {
            if (rr != 6) return false;
            if (is_capture(m)) {
                return cap != NO_PIECE && (bb::PAWN_ATTACKS[us][from] & to_bb);
            }
            return cap == NO_PIECE && static_cast<int>(to) == static_cast<int>(from) + push;
        }
        if (rr == 6) return false;
        if (flag == MF_CAPTURE) {
            return cap != NO_PIECE && (bb::PAWN_ATTACKS[us][from] & to_bb);
        }
        if (flag == MF_QUIET) {
            return cap == NO_PIECE && static_cast<int>(to) == static_cast<int>(from) + push;
        }
        return false;
    }

    if (flag != MF_QUIET && flag != MF_CAPTURE) return false;
    if ((flag == MF_CAPTURE) != (cap != NO_PIECE)) return false;

    switch (pt) {
        case KNIGHT: return (bb::KNIGHT_ATTACKS[from] & to_bb) != 0;
        case BISHOP: return (bb::bishop_attacks(from, occ) & to_bb) != 0;
        case ROOK:   return (bb::rook_attacks(from, occ) & to_bb) != 0;
        case QUEEN:  return (bb::queen_attacks(from, occ) & to_bb) != 0;
        case KING:   return (bb::KING_ATTACKS[from] & to_bb) != 0;
        default:     return false;
    }
}

bool Position::gives_check(Move m) const {
    Color us = stm_;
    Color them = ~us;
    Square enemy_ksq = king_sq(them);
    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);

    PieceType pt = is_promotion(m) ? promo_piece_type(m) : piece_type(board_[from]);
    Bitboard occ = (pieces() ^ bb::square_bb(from)) | bb::square_bb(to);

    if (flag == MF_EP_CAPTURE) {
        Square cap_sq = static_cast<Square>(us == WHITE ? (to - 8) : (to + 8));
        occ ^= bb::square_bb(cap_sq);
    } else if (flag == MF_KING_CASTLE) {
        Square rfrom = (us == WHITE) ? SQ_H1 : SQ_H8;
        Square rto = (us == WHITE) ? SQ_F1 : SQ_F8;
        occ = (occ ^ bb::square_bb(rfrom)) | bb::square_bb(rto);
        if (bb::rook_attacks(enemy_ksq, occ) & bb::square_bb(rto)) return true;
        return false;
    } else if (flag == MF_QUEEN_CASTLE) {
        Square rfrom = (us == WHITE) ? SQ_A1 : SQ_A8;
        Square rto = (us == WHITE) ? SQ_D1 : SQ_D8;
        occ = (occ ^ bb::square_bb(rfrom)) | bb::square_bb(rto);
        if (bb::rook_attacks(enemy_ksq, occ) & bb::square_bb(rto)) return true;
        return false;
    }

    // Direct check from moved/promoted piece
    Bitboard to_bb = bb::square_bb(to);
    switch (pt) {
        case PAWN:
            if (bb::PAWN_ATTACKS[them][enemy_ksq] & to_bb) return true;
            break;
        case KNIGHT:
            if (bb::KNIGHT_ATTACKS[enemy_ksq] & to_bb) return true;
            break;
        case BISHOP:
            if ((bb::bishop_attacks(enemy_ksq, 0) & to_bb) &&
                !(bb::BETWEEN_BB[enemy_ksq][to] & occ)) return true;
            break;
        case ROOK:
            if ((bb::rook_attacks(enemy_ksq, 0) & to_bb) &&
                !(bb::BETWEEN_BB[enemy_ksq][to] & occ)) return true;
            break;
        case QUEEN:
            if (bb::LINE_BB[enemy_ksq][to] &&
                !(bb::BETWEEN_BB[enemy_ksq][to] & occ)) return true;
            break;
        default:
            break;
    }

    // Discovered check from our sliders (only possible if from or ep cap_sq aligns with enemy king)
    if (bb::LINE_BB[enemy_ksq][from] || flag == MF_EP_CAPTURE) {
        Bitboard our_bishops_queens = (pieces(us, BISHOP, QUEEN) & ~bb::square_bb(from));
        if (our_bishops_queens && (bb::bishop_attacks(enemy_ksq, occ) & our_bishops_queens)) return true;
        Bitboard our_rooks_queens = (pieces(us, ROOK, QUEEN) & ~bb::square_bb(from));
        if (our_rooks_queens && (bb::rook_attacks(enemy_ksq, occ) & our_rooks_queens)) return true;
    }

    return false;
}

bool Position::is_repetition(int search_ply) const {
    int n = static_cast<int>(history_.size());
    int limit = std::min(halfmove_, n);
    int root_idx = std::max(0, n - search_ply);
    int count = 0;

    for (int dist = 2; dist <= limit; dist += 2) {
        if (history_[n - dist + 1].move == MOVE_NONE || history_[n - dist].move == MOVE_NONE) {
            break;
        }
        int idx = n - dist;
        if (history_[idx].hash == hash_) {
            if (idx >= root_idx) return true; // 2-fold inside search tree
            ++count;
            if (count >= 2) return true; // 3-fold across game history
        }
    }
    return false;
}

bool Position::is_insufficient_material() const {
    if (by_type_[PAWN] | by_type_[ROOK] | by_type_[QUEEN]) return false;
    int minors = bb::popcount(by_type_[KNIGHT] | by_type_[BISHOP]);
    if (minors <= 1) return true; // K vs K, KN vs K, KB vs K
    if (minors == 2 && by_type_[KNIGHT] == 0 &&
        bb::popcount(pieces(WHITE, BISHOP)) == 1 &&
        bb::popcount(pieces(BLACK, BISHOP)) == 1) {
        // KB vs KB on same-color squares
        bool w_dark = (pieces(WHITE, BISHOP) & bb::DARK_SQUARES_BB) != 0;
        bool b_dark = (pieces(BLACK, BISHOP) & bb::DARK_SQUARES_BB) != 0;
        return w_dark == b_dark;
    }
    return false;
}

Bitboard Position::attackers_to(Square sq, Bitboard occ) const {
    return (bb::PAWN_ATTACKS[BLACK][sq] & pieces(WHITE, PAWN)) |
           (bb::PAWN_ATTACKS[WHITE][sq] & pieces(BLACK, PAWN)) |
           (bb::KNIGHT_ATTACKS[sq] & by_type_[KNIGHT]) |
           (bb::KING_ATTACKS[sq] & by_type_[KING]) |
           (bb::bishop_attacks(sq, occ) & (by_type_[BISHOP] | by_type_[QUEEN])) |
           (bb::rook_attacks(sq, occ) & (by_type_[ROOK] | by_type_[QUEEN]));
}

bool Position::see_ge(Move m, int threshold) const {
    MoveFlag flag = move_flag(m);
    if (flag == MF_KING_CASTLE || flag == MF_QUEEN_CASTLE) {
        return 0 >= threshold;
    }

    Square from = move_from(m);
    Square to = move_to(m);

    int next_victim = is_promotion(m)
        ? SEE_VALUES[promo_piece_type(m)]
        : SEE_VALUES[piece_type(board_[from])];

    int balance = (flag == MF_EP_CAPTURE)
        ? SEE_VALUES[PAWN]
        : SEE_VALUES[piece_type(board_[to])];

    if (is_promotion(m)) {
        balance += SEE_VALUES[promo_piece_type(m)] - SEE_VALUES[PAWN];
    }

    balance -= threshold;
    if (balance < 0) return false;

    balance -= next_victim;
    if (balance >= 0) return true;

    Bitboard occ = (pieces() ^ bb::square_bb(from)) | bb::square_bb(to);
    if (flag == MF_EP_CAPTURE) {
        Square cap_sq = static_cast<Square>(stm_ == WHITE ? (to - 8) : (to + 8));
        occ ^= bb::square_bb(cap_sq);
    }

    Bitboard diag_sliders = by_type_[BISHOP] | by_type_[QUEEN];
    Bitboard ortho_sliders = by_type_[ROOK] | by_type_[QUEEN];
    Bitboard attackers = attackers_to(to, occ) & occ;

    Color side = ~stm_;
    int res = 1; // 1 = stm is winning

    while (true) {
        Bitboard my_attackers = attackers & by_color_[side];
        if (!my_attackers) break;

        PieceType pt = PAWN;
        Bitboard subset = 0;
        for (int p = PAWN; p <= KING; ++p) {
            subset = my_attackers & by_type_[p];
            if (subset) {
                pt = static_cast<PieceType>(p);
                break;
            }
        }

        side = ~side;
        balance = -balance - 1 - SEE_VALUES[pt];
        res ^= 1;

        if (balance >= 0) {
            if (pt == KING && (attackers & by_color_[side])) {
                res ^= 1;
            }
            break;
        }

        Bitboard attacker_bb = subset & -subset;
        occ ^= attacker_bb;

        if (pt == PAWN || pt == BISHOP || pt == QUEEN) {
            attackers |= bb::bishop_attacks(to, occ) & diag_sliders;
        }
        if (pt == ROOK || pt == QUEEN) {
            attackers |= bb::rook_attacks(to, occ) & ortho_sliders;
        }
        attackers &= occ;
    }

    return res != 0;
}

Move Position::parse_uci_move(const std::string& uci) const {
    MoveList list;
    movegen::generate_legal(*this, list);
    for (int i = 0; i < list.count; ++i) {
        if (move_to_uci(list.moves[i]) == uci) {
            return list.moves[i];
        }
    }
    return MOVE_NONE;
}

} // namespace vijo
