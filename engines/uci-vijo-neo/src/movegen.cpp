#include "movegen.hpp"
#include "bitboard.hpp"

#include <cassert>
#include <iostream>

namespace vijo::movegen {

namespace {

inline void push_promotions(MoveList& list, Square from, Square to, bool is_cap) {
    if (is_cap) {
        list.push(make_move(from, to, MF_PROMO_CAP_Q));
        list.push(make_move(from, to, MF_PROMO_CAP_R));
        list.push(make_move(from, to, MF_PROMO_CAP_B));
        list.push(make_move(from, to, MF_PROMO_CAP_N));
    } else {
        list.push(make_move(from, to, MF_PROMO_Q));
        list.push(make_move(from, to, MF_PROMO_R));
        list.push(make_move(from, to, MF_PROMO_B));
        list.push(make_move(from, to, MF_PROMO_N));
    }
}

enum GenMode {
    GEN_ALL,
    GEN_CAPTURES,
    GEN_QUIETS
};

template <GenMode Mode>
void generate_impl(const Position& pos, MoveList& list) {
    list.clear();

    constexpr bool DoCaps = (Mode != GEN_QUIETS);
    constexpr bool DoQuiets = (Mode != GEN_CAPTURES);

    Color us = pos.side_to_move();
    Color them = ~us;
    Bitboard occ = pos.pieces();
    Bitboard empty = ~occ;
    Bitboard enemy = pos.pieces(them);

    // 1. Pawns
    Bitboard pawns = pos.pieces(us, PAWN);
    if (us == WHITE) {
        Bitboard promo_pawns = pawns & bb::RANK_7_BB;
        Bitboard non_promo = pawns & ~bb::RANK_7_BB;

        if constexpr (DoCaps) {
            // Promotion pushes (always tactical, generated with captures)
            Bitboard p_push = (promo_pawns << 8) & empty;
            while (p_push) {
                Square to = bb::pop_lsb(p_push);
                Square from = static_cast<Square>(static_cast<int>(to) - 8);
                push_promotions(list, from, to, false);
            }

            // Promotion captures
            Bitboard p_cap_l = ((promo_pawns & ~bb::FILE_A_BB) << 7) & enemy;
            while (p_cap_l) {
                Square to = bb::pop_lsb(p_cap_l);
                Square from = static_cast<Square>(static_cast<int>(to) - 7);
                push_promotions(list, from, to, true);
            }
            Bitboard p_cap_r = ((promo_pawns & ~bb::FILE_H_BB) << 9) & enemy;
            while (p_cap_r) {
                Square to = bb::pop_lsb(p_cap_r);
                Square from = static_cast<Square>(static_cast<int>(to) - 9);
                push_promotions(list, from, to, true);
            }

            // Normal captures
            Bitboard cap_l = ((non_promo & ~bb::FILE_A_BB) << 7) & enemy;
            while (cap_l) {
                Square to = bb::pop_lsb(cap_l);
                list.push(make_move(static_cast<Square>(static_cast<int>(to) - 7), to, MF_CAPTURE));
            }
            Bitboard cap_r = ((non_promo & ~bb::FILE_H_BB) << 9) & enemy;
            while (cap_r) {
                Square to = bb::pop_lsb(cap_r);
                list.push(make_move(static_cast<Square>(static_cast<int>(to) - 9), to, MF_CAPTURE));
            }

            // En passant
            Square ep = pos.ep_square();
            if (ep != SQ_NONE) {
                Bitboard ep_attackers = bb::PAWN_ATTACKS[BLACK][ep] & non_promo;
                while (ep_attackers) {
                    Square from = bb::pop_lsb(ep_attackers);
                    list.push(make_move(from, ep, MF_EP_CAPTURE));
                }
            }
        }

        if constexpr (DoQuiets) {
            Bitboard single = (non_promo << 8) & empty;
            Bitboard dbl = ((single & bb::RANK_BB[2]) << 8) & empty;
            while (single) {
                Square to = bb::pop_lsb(single);
                list.push(make_move(static_cast<Square>(static_cast<int>(to) - 8), to, MF_QUIET));
            }
            while (dbl) {
                Square to = bb::pop_lsb(dbl);
                list.push(make_move(static_cast<Square>(static_cast<int>(to) - 16), to, MF_DOUBLE_PUSH));
            }
        }
    } else {
        Bitboard promo_pawns = pawns & bb::RANK_2_BB;
        Bitboard non_promo = pawns & ~bb::RANK_2_BB;

        if constexpr (DoCaps) {
            // Promotion pushes
            Bitboard p_push = (promo_pawns >> 8) & empty;
            while (p_push) {
                Square to = bb::pop_lsb(p_push);
                Square from = static_cast<Square>(static_cast<int>(to) + 8);
                push_promotions(list, from, to, false);
            }

            // Promotion captures
            Bitboard p_cap_l = ((promo_pawns & ~bb::FILE_H_BB) >> 7) & enemy;
            while (p_cap_l) {
                Square to = bb::pop_lsb(p_cap_l);
                Square from = static_cast<Square>(static_cast<int>(to) + 7);
                push_promotions(list, from, to, true);
            }
            Bitboard p_cap_r = ((promo_pawns & ~bb::FILE_A_BB) >> 9) & enemy;
            while (p_cap_r) {
                Square to = bb::pop_lsb(p_cap_r);
                Square from = static_cast<Square>(static_cast<int>(to) + 9);
                push_promotions(list, from, to, true);
            }

            // Normal captures
            Bitboard cap_l = ((non_promo & ~bb::FILE_H_BB) >> 7) & enemy;
            while (cap_l) {
                Square to = bb::pop_lsb(cap_l);
                list.push(make_move(static_cast<Square>(static_cast<int>(to) + 7), to, MF_CAPTURE));
            }
            Bitboard cap_r = ((non_promo & ~bb::FILE_A_BB) >> 9) & enemy;
            while (cap_r) {
                Square to = bb::pop_lsb(cap_r);
                list.push(make_move(static_cast<Square>(static_cast<int>(to) + 9), to, MF_CAPTURE));
            }

            // En passant
            Square ep = pos.ep_square();
            if (ep != SQ_NONE) {
                Bitboard ep_attackers = bb::PAWN_ATTACKS[WHITE][ep] & non_promo;
                while (ep_attackers) {
                    Square from = bb::pop_lsb(ep_attackers);
                    list.push(make_move(from, ep, MF_EP_CAPTURE));
                }
            }
        }

        if constexpr (DoQuiets) {
            Bitboard single = (non_promo >> 8) & empty;
            Bitboard dbl = ((single & bb::RANK_BB[5]) >> 8) & empty;
            while (single) {
                Square to = bb::pop_lsb(single);
                list.push(make_move(static_cast<Square>(static_cast<int>(to) + 8), to, MF_QUIET));
            }
            while (dbl) {
                Square to = bb::pop_lsb(dbl);
                list.push(make_move(static_cast<Square>(static_cast<int>(to) + 16), to, MF_DOUBLE_PUSH));
            }
        }
    }

    // Helper lambda for piece moves
    auto emit_piece_moves = [&](Square from, Bitboard attacks) {
        if constexpr (DoCaps) {
            Bitboard caps = attacks & enemy;
            while (caps) {
                list.push(make_move(from, bb::pop_lsb(caps), MF_CAPTURE));
            }
        }
        if constexpr (DoQuiets) {
            Bitboard quiets = attacks & empty;
            while (quiets) {
                list.push(make_move(from, bb::pop_lsb(quiets), MF_QUIET));
            }
        }
    };

    // 2. Knights
    Bitboard knights = pos.pieces(us, KNIGHT);
    while (knights) {
        Square from = bb::pop_lsb(knights);
        emit_piece_moves(from, bb::KNIGHT_ATTACKS[from]);
    }

    // 3. Bishops
    Bitboard bishops = pos.pieces(us, BISHOP);
    while (bishops) {
        Square from = bb::pop_lsb(bishops);
        emit_piece_moves(from, bb::bishop_attacks(from, occ));
    }

    // 4. Rooks
    Bitboard rooks = pos.pieces(us, ROOK);
    while (rooks) {
        Square from = bb::pop_lsb(rooks);
        emit_piece_moves(from, bb::rook_attacks(from, occ));
    }

    // 5. Queens
    Bitboard queens = pos.pieces(us, QUEEN);
    while (queens) {
        Square from = bb::pop_lsb(queens);
        emit_piece_moves(from, bb::queen_attacks(from, occ));
    }

    // 6. King
    Square ksq = pos.king_sq(us);
    emit_piece_moves(ksq, bb::KING_ATTACKS[ksq]);

    // 7. Castling
    if constexpr (DoQuiets) {
        uint8_t cr = pos.castling_rights();
        if (us == WHITE) {
            if ((cr & WK_CASTLE) &&
                !(occ & (bb::square_bb(SQ_F1) | bb::square_bb(SQ_G1))) &&
                !pos.is_square_attacked(SQ_E1, BLACK) &&
                !pos.is_square_attacked(SQ_F1, BLACK) &&
                !pos.is_square_attacked(SQ_G1, BLACK)) {
                list.push(make_move(SQ_E1, SQ_G1, MF_KING_CASTLE));
            }
            if ((cr & WQ_CASTLE) &&
                !(occ & (bb::square_bb(SQ_B1) | bb::square_bb(SQ_C1) | bb::square_bb(SQ_D1))) &&
                !pos.is_square_attacked(SQ_E1, BLACK) &&
                !pos.is_square_attacked(SQ_D1, BLACK) &&
                !pos.is_square_attacked(SQ_C1, BLACK)) {
                list.push(make_move(SQ_E1, SQ_C1, MF_QUEEN_CASTLE));
            }
        } else {
            if ((cr & BK_CASTLE) &&
                !(occ & (bb::square_bb(SQ_F8) | bb::square_bb(SQ_G8))) &&
                !pos.is_square_attacked(SQ_E8, WHITE) &&
                !pos.is_square_attacked(SQ_F8, WHITE) &&
                !pos.is_square_attacked(SQ_G8, WHITE)) {
                list.push(make_move(SQ_E8, SQ_G8, MF_KING_CASTLE));
            }
            if ((cr & BQ_CASTLE) &&
                !(occ & (bb::square_bb(SQ_B8) | bb::square_bb(SQ_C8) | bb::square_bb(SQ_D8))) &&
                !pos.is_square_attacked(SQ_E8, WHITE) &&
                !pos.is_square_attacked(SQ_D8, WHITE) &&
                !pos.is_square_attacked(SQ_C8, WHITE)) {
                list.push(make_move(SQ_E8, SQ_C8, MF_QUEEN_CASTLE));
            }
        }
    }
}

} // namespace

void generate_all(const Position& pos, MoveList& list) {
    generate_impl<GEN_ALL>(pos, list);
}

void generate_captures(const Position& pos, MoveList& list) {
    generate_impl<GEN_CAPTURES>(pos, list);
}

void generate_quiets(const Position& pos, MoveList& list) {
    generate_impl<GEN_QUIETS>(pos, list);
}

void generate_legal(const Position& pos, MoveList& list) {
    MoveList pseudo;
    generate_all(pos, pseudo);
    list.clear();
    bool chk = pos.in_check();
    Bitboard pinned = chk ? 0ULL : pos.pinned_pieces(pos.side_to_move());
    for (int i = 0; i < pseudo.count; ++i) {
        if (pos.is_legal_fast(pseudo.moves[i], pinned, chk)) {
            list.push(pseudo.moves[i]);
        }
    }
}

uint64_t perft(Position& pos, int depth) {
    if (depth <= 0) return 1;

    MoveList list;
    generate_all(pos, list);
    bool chk = pos.in_check();
    Bitboard pinned = chk ? 0ULL : pos.pinned_pieces(pos.side_to_move());

    if (depth == 1) {
        assert(pos.minor_hash() == pos.compute_minor_hash_scratch());
        assert(pos.major_hash() == pos.compute_major_hash_scratch());
        uint64_t legal = 0;
        for (int i = 0; i < list.count; ++i) {
            if (pos.is_legal_fast(list.moves[i], pinned, chk)) ++legal;
        }
        return legal;
    }

    uint64_t nodes = 0;
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (!pos.is_legal_fast(m, pinned, chk)) continue;
        pos.make_move(m);
        nodes += perft(pos, depth - 1);
        pos.unmake_move();
        if (depth == 2) {
            assert(pos.minor_hash() == pos.compute_minor_hash_scratch());
            assert(pos.major_hash() == pos.compute_major_hash_scratch());
        }
    }
    return nodes;
}

uint64_t perft_divide(Position& pos, int depth) {
    MoveList list;
    generate_legal(pos, list);
    uint64_t total = 0;
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        uint64_t count = 1;
        if (depth > 1) {
            pos.make_move(m);
            count = perft(pos, depth - 1);
            pos.unmake_move();
        }
        total += count;
        std::cout << move_to_uci(m) << ": " << count << "\n";
    }
    return total;
}

} // namespace vijo::movegen
