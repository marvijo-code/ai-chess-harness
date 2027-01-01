#include "eval.hpp"
#include "bitboard.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vijo {

namespace {

constexpr int32_t S(int mg, int eg) {
    return static_cast<int32_t>((static_cast<uint32_t>(eg) << 16) + mg);
}

constexpr int mg_val(int32_t s) {
    return static_cast<int>(static_cast<int16_t>(s));
}

constexpr int eg_val(int32_t s) {
    return static_cast<int>(static_cast<int16_t>((s + 0x8000) >> 16));
}

// PeSTO-calibrated piece values (MG / EG)
constexpr int32_t PIECE_VALUE[PIECE_TYPE_NB] = {
    S(0, 0),
    S(82, 94),
    S(337, 281),
    S(365, 297),
    S(477, 512),
    S(1025, 936),
    S(0, 0)
};

constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0};
constexpr int MAX_PHASE = 24;

// PeSTO PSTs written rank 8 (top) to rank 1 (bottom) from White's perspective.
// White square s indexes [s ^ 56]; Black square s indexes [s].
constexpr int MG_PAWN_PST[64] = {
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0
};

constexpr int EG_PAWN_PST[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0
};

constexpr int MG_KNIGHT_PST[64] = {
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23
};

constexpr int EG_KNIGHT_PST[64] = {
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64
};

constexpr int MG_BISHOP_PST[64] = {
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21
};

constexpr int EG_BISHOP_PST[64] = {
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17
};

constexpr int MG_ROOK_PST[64] = {
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26
};

constexpr int EG_ROOK_PST[64] = {
     13, 10, 18, 15, 12,  12,   8,   5,
     11, 13, 13, 11, -3,   3,   8,   3,
      7,  7,  7,  5,  4,  -3,  -5,  -3,
      4,  3, 13,  1,  2,   1,  -1,   2,
      3,  5,  8,  4, -5,  -6,  -8, -11,
     -4,  0, -5, -1, -7, -12,  -8, -16,
     -6, -6,  0,  2, -9,  -9, -11,  -3,
     -9,  2,  3, -1, -5, -13,   4, -20
};

constexpr int MG_QUEEN_PST[64] = {
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50
};

constexpr int EG_QUEEN_PST[64] = {
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41
};

constexpr int MG_KING_PST[64] = {
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14
};

constexpr int EG_KING_PST[64] = {
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43
};

inline int32_t pst_score(PieceType pt, Color c, Square sq) {
    int idx = (c == WHITE) ? (static_cast<int>(sq) ^ 56) : static_cast<int>(sq);
    switch (pt) {
        case PAWN:   return S(MG_PAWN_PST[idx], EG_PAWN_PST[idx]);
        case KNIGHT: return S(MG_KNIGHT_PST[idx], EG_KNIGHT_PST[idx]);
        case BISHOP: return S(MG_BISHOP_PST[idx], EG_BISHOP_PST[idx]);
        case ROOK:   return S(MG_ROOK_PST[idx], EG_ROOK_PST[idx]);
        case QUEEN:  return S(MG_QUEEN_PST[idx], EG_QUEEN_PST[idx]);
        case KING:   return S(MG_KING_PST[idx], EG_KING_PST[idx]);
        default:     return 0;
    }
}

// Pawn structure bonuses / penalties
constexpr int32_t DOUBLED_PAWN  = S(-11, -22);
constexpr int32_t ISOLATED_PAWN = S(-12, -16);
constexpr int32_t BACKWARD_PAWN = S(-9, -12);

constexpr int32_t CONNECTED_PAWN[8] = {
    S(0, 0), S(4, 3), S(7, 5), S(12, 9), S(20, 16), S(36, 30), S(58, 52), S(0, 0)
};

constexpr int32_t PHALANX_PAWN[8] = {
    S(0, 0), S(3, 2), S(6, 5), S(10, 8), S(18, 15), S(32, 28), S(50, 48), S(0, 0)
};

// Passed pawn bonuses by relative rank (0..7)
constexpr int32_t PASSED_RANK[8] = {
    S(0, 0), S(5, 10), S(10, 18), S(20, 34), S(42, 68), S(82, 128), S(145, 220), S(0, 0)
};

// Safe mobility tables (MG/EG)
constexpr int32_t KNIGHT_MOB[9] = {
    S(-28, -28), S(-14, -14), S(-4, -4), S(2, 2), S(8, 8), S(14, 12), S(20, 16), S(26, 20), S(32, 22)
};

constexpr int32_t BISHOP_MOB[14] = {
    S(-30, -30), S(-16, -16), S(-6, -6), S(0, 0), S(6, 6), S(12, 12), S(18, 16),
    S(24, 20), S(28, 24), S(32, 28), S(36, 30), S(40, 32), S(44, 34), S(48, 36)
};

constexpr int32_t ROOK_MOB[15] = {
    S(-20, -24), S(-12, -14), S(-5, -6), S(0, 0), S(4, 6), S(8, 12), S(12, 18),
    S(16, 24), S(20, 28), S(24, 32), S(28, 36), S(31, 40), S(34, 43), S(36, 46), S(38, 48)
};

constexpr int32_t QUEEN_MOB[28] = {
    S(-16, -20), S(-10, -14), S(-6, -8), S(-3, -4), S(0, 0), S(2, 4), S(4, 8), S(6, 12),
    S(8, 15), S(10, 18), S(12, 21), S(14, 24), S(16, 27), S(18, 30), S(20, 32), S(22, 34),
    S(23, 36), S(24, 38), S(25, 40), S(26, 42), S(27, 43), S(28, 44), S(29, 45), S(30, 46),
    S(31, 47), S(32, 48), S(33, 49), S(34, 50)
};

// Structural terms
constexpr int32_t BISHOP_PAIR        = S(32, 52);
constexpr int32_t ROOK_OPEN_FILE     = S(28, 12);
constexpr int32_t ROOK_SEMIOPEN_FILE = S(14, 6);
constexpr int32_t ROOK_ON_SEVENTH    = S(20, 36);
constexpr int32_t KNIGHT_OUTPOST     = S(24, 14);
constexpr int32_t KNIGHT_OUTPOST_CTR = S(8, 6);
constexpr int32_t TEMPO_BONUS        = S(14, 10);

// Center Manhattan distance for mop-up
constexpr int CENTER_MANHATTAN[64] = {
    6, 5, 4, 3, 3, 4, 5, 6,
    5, 4, 3, 2, 2, 3, 4, 5,
    4, 3, 2, 1, 1, 2, 3, 4,
    3, 2, 1, 0, 0, 1, 2, 3,
    3, 2, 1, 0, 0, 1, 2, 3,
    4, 3, 2, 1, 1, 2, 3, 4,
    5, 4, 3, 2, 2, 3, 4, 5,
    6, 5, 4, 3, 3, 4, 5, 6
};

int32_t eval_king_shield(const Position& pos, Color c) {
    Square ksq = pos.king_sq(c);
    int kf = file_of(ksq);
    int kr = relative_rank(c, ksq);
    if (kr > 2) return 0; // King not on home ranks

    Bitboard own_pawns = pos.pieces(c, PAWN);
    Bitboard enemy_pawns = pos.pieces(~c, PAWN);
    int mg = 0;

    int start_f = std::max(0, kf - 1);
    int end_f = std::min(7, kf + 1);
    for (int f = start_f; f <= end_f; ++f) {
        Bitboard file_own = own_pawns & bb::FILE_BB[f];
        Bitboard file_enemy = enemy_pawns & bb::FILE_BB[f];

        if (!file_own) {
            mg -= (f == kf) ? 26 : 18;
            if (!file_enemy) mg -= 10; // Fully open file near king
        } else {
            // Find closest own pawn in front of or beside king
            int best_dist = 8;
            Bitboard tmp = file_own;
            while (tmp) {
                Square psq = bb::pop_lsb(tmp);
                int pr = relative_rank(c, psq);
                if (pr >= kr) {
                    int dist = pr - kr;
                    if (dist < best_dist) best_dist = dist;
                }
            }
            if (best_dist == 1) mg += 16;
            else if (best_dist == 2) mg += 8;
            else if (best_dist == 3) mg -= 6;
            else mg -= 16;
        }

        // Pawn storm penalty
        if (file_enemy) {
            Bitboard tmp = file_enemy;
            while (tmp) {
                Square psq = bb::pop_lsb(tmp);
                int pr = relative_rank(c, psq); // from defender's POV: lower means closer to defender's king!
                if (pr == 2) mg -= 20;
                else if (pr == 3) mg -= 10;
                else if (pr == 4) mg -= 4;
            }
        }
    }
    return S(mg, 0);
}

int eval_mopup(const Position& pos, Color winner) {
    Color loser = ~winner;
    Square wksq = pos.king_sq(winner);
    Square lksq = pos.king_sq(loser);

    int bonus = CENTER_MANHATTAN[lksq] * 14 + (14 - bb::manhattan_dist(wksq, lksq)) * 7;

    // Special KBN vs K corner steering (push enemy king toward corner matching bishop's square color)
    if (!pos.pieces(winner, PAWN) && !pos.pieces(winner, ROOK) && !pos.pieces(winner, QUEEN) &&
        bb::popcount(pos.pieces(winner, BISHOP)) == 1 && bb::popcount(pos.pieces(winner, KNIGHT)) == 1 &&
        !pos.pieces(loser, PAWN) && !pos.has_non_pawn_material(loser)) {
        bool dark_bishop = (pos.pieces(winner, BISHOP) & bb::DARK_SQUARES_BB) != 0;
        int d1 = dark_bishop ? bb::manhattan_dist(lksq, SQ_A1) : bb::manhattan_dist(lksq, SQ_A8);
        int d2 = dark_bishop ? bb::manhattan_dist(lksq, SQ_H8) : bb::manhattan_dist(lksq, SQ_H1);
        int corner_dist = std::min(d1, d2);
        bonus += (7 - corner_dist) * 28;
    }

    return bonus;
}

} // namespace

Evaluator::Evaluator() : pawn_table_(PAWN_HASH_SIZE) {
    clear_pawn_hash();
}

void Evaluator::clear_pawn_hash() {
    std::memset(pawn_table_.data(), 0, pawn_table_.size() * sizeof(PawnHashEntry));
}

bool Evaluator::set_eval_file(const std::string& path) {
    eval_file_ = path;
    // Wave 1 uses classical tapered evaluation; EvalFile hook is ready for Wave 2 NNUE.
    return true;
}

const PawnHashEntry& Evaluator::probe_pawns(const Position& pos) {
    uint64_t key = pos.pawn_hash();
    PawnHashEntry& entry = pawn_table_[key & PAWN_HASH_MASK];
    if (entry.valid && entry.key == key) {
        return entry;
    }

    int32_t score = 0;
    Bitboard passed[COLOR_NB] = {0, 0};

    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        Bitboard own = pos.pieces(c, PAWN);
        Bitboard enemy = pos.pieces(them, PAWN);
        Bitboard own_att = bb::pawn_attacks_bb(c, own);
        Bitboard enemy_att = bb::pawn_attacks_bb(them, enemy);

        int32_t c_score = 0;
        Bitboard tmp = own;
        while (tmp) {
            Square sq = bb::pop_lsb(tmp);
            int f = file_of(sq);
            int rr = relative_rank(c, sq);
            Bitboard sq_bb = bb::square_bb(sq);

            // Doubled pawn (another friendly pawn strictly ahead on same file)
            if (bb::FORWARD_FILE_BB[c][sq] & own) {
                c_score += DOUBLED_PAWN;
            }

            // Isolated pawn
            Bitboard adj_own = own & bb::ADJACENT_FILES_BB[f];
            bool isolated = (adj_own == 0);
            if (isolated) {
                c_score += ISOLATED_PAWN;
                if (!(bb::FILE_BB[f] & enemy)) {
                    c_score += S(-6, -4); // Semi-open isolated pawn is extra weak
                }
            }

            // Connected / phalanx pawns
            bool supported = (own_att & sq_bb) != 0;
            bool phalanx = (adj_own & bb::RANK_BB[rank_of(sq)]) != 0;
            if (supported) {
                c_score += CONNECTED_PAWN[rr];
            } else if (phalanx) {
                c_score += PHALANX_PAWN[rr];
            } else if (!isolated) {
                // Backward pawn: no friendly pawn behind/beside on adjacent files and stop square attacked by enemy pawn
                Bitboard behind_or_same = ~bb::PASSED_MASK[c][sq] & bb::ADJACENT_FILES_BB[f];
                if (!(own & behind_or_same)) {
                    Square stop = static_cast<Square>(c == WHITE ? (sq + 8) : (sq - 8));
                    if ((enemy_att & bb::square_bb(stop)) || (enemy & bb::square_bb(stop))) {
                        c_score += BACKWARD_PAWN;
                    }
                }
            }

            // Passed pawn detection
            if (!(bb::PASSED_MASK[c][sq] & enemy) && !(bb::FORWARD_FILE_BB[c][sq] & own)) {
                passed[c] |= sq_bb;
            }
        }

        if (c == WHITE) score += c_score;
        else score -= c_score;
    }

    entry.key = key;
    entry.score = score;
    entry.passed[WHITE] = passed[WHITE];
    entry.passed[BLACK] = passed[BLACK];
    entry.valid = 1;
    return entry;
}

int Evaluator::evaluate(const Position& pos) {
    int32_t score = 0;
    int phase = 0;
    Bitboard occ = pos.pieces();

    Bitboard w_pawns = pos.pieces(WHITE, PAWN);
    Bitboard b_pawns = pos.pieces(BLACK, PAWN);
    Bitboard pawn_att[COLOR_NB] = {
        bb::pawn_attacks_bb(WHITE, w_pawns),
        bb::pawn_attacks_bb(BLACK, b_pawns)
    };

    // 1. Material + PSTs + Phase
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        int32_t c_score = 0;
        for (int pt = PAWN; pt <= KING; ++pt) {
            PieceType ptype = static_cast<PieceType>(pt);
            Bitboard b = pos.pieces(c, ptype);
            while (b) {
                Square sq = bb::pop_lsb(b);
                c_score += PIECE_VALUE[ptype] + pst_score(ptype, c, sq);
                phase += PHASE_WEIGHT[ptype];
            }
        }
        if (c == WHITE) score += c_score;
        else score -= c_score;
    }

    // 2. Cached Pawn Structure
    const PawnHashEntry& pentry = probe_pawns(pos);
    score += pentry.score;

    // 3. Piece Mobility, Structural Terms, and King Ring Attack Collection
    int attack_units[COLOR_NB] = {0, 0};
    int attack_count[COLOR_NB] = {0, 0};
    Bitboard king_zone[COLOR_NB] = {
        bb::KING_RING[WHITE][pos.king_sq(WHITE)],
        bb::KING_RING[BLACK][pos.king_sq(BLACK)]
    };

    Bitboard all_pawns = w_pawns | b_pawns;

    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        Bitboard own_pawns = pos.pieces(c, PAWN);
        Bitboard enemy_pawns = pos.pieces(them, PAWN);
        Square enemy_ksq = pos.king_sq(them);
        Bitboard enemy_king_ring = king_zone[them];

        // Mobility excludes squares attacked by enemy pawns or occupied by own king / blocked pawns
        Bitboard blocked_pawns = (c == WHITE)
            ? (own_pawns & ((occ >> 8) | bb::RANK_2_BB))
            : (own_pawns & ((occ << 8) | bb::RANK_7_BB));
        Bitboard mob_area = ~(pawn_att[them] | blocked_pawns | pos.pieces(c, KING));
        Bitboard safe_from_enemy_pawns = ~pawn_att[them];

        int32_t c_score = 0;

        // Bishop pair
        Bitboard bishops = pos.pieces(c, BISHOP);
        if (bb::popcount(bishops) >= 2) {
            c_score += BISHOP_PAIR;
        }

        // Knights: mobility + outposts + king attacks
        Bitboard knights = pos.pieces(c, KNIGHT);
        while (knights) {
            Square sq = bb::pop_lsb(knights);
            Bitboard att = bb::KNIGHT_ATTACKS[sq];
            c_score += KNIGHT_MOB[bb::popcount(att & mob_area)];

            if (att & enemy_king_ring) {
                ++attack_count[c];
                attack_units[c] += 20;
            }

            int rr = relative_rank(c, sq);
            if (rr >= 3 && rr <= 5 && (pawn_att[c] & bb::square_bb(sq)) &&
                !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                c_score += KNIGHT_OUTPOST;
                int f = file_of(sq);
                if (f >= 2 && f <= 5) c_score += KNIGHT_OUTPOST_CTR;
            }
        }

        // Bishops: mobility (X-ray through own queen) + king attacks
        Bitboard bishop_occ = occ ^ pos.pieces(c, QUEEN);
        while (bishops) {
            Square sq = bb::pop_lsb(bishops);
            Bitboard att = bb::bishop_attacks(sq, bishop_occ);
            c_score += BISHOP_MOB[bb::popcount(att & mob_area)];

            if (att & enemy_king_ring) {
                ++attack_count[c];
                attack_units[c] += 20;
            }
        }

        // Rooks: mobility (X-ray through own rooks/queens) + open/semi-open + 7th + king attacks
        Bitboard rook_occ = occ ^ pos.pieces(c, ROOK, QUEEN);
        Bitboard rooks = pos.pieces(c, ROOK);
        while (rooks) {
            Square sq = bb::pop_lsb(rooks);
            Bitboard att = bb::rook_attacks(sq, rook_occ);
            c_score += ROOK_MOB[bb::popcount(att & mob_area)];

            int f = file_of(sq);
            if (!(all_pawns & bb::FILE_BB[f])) {
                c_score += ROOK_OPEN_FILE;
            } else if (!(own_pawns & bb::FILE_BB[f])) {
                c_score += ROOK_SEMIOPEN_FILE;
            }

            if (relative_rank(c, sq) == 6 &&
                (relative_rank(c, enemy_ksq) == 7 || (enemy_pawns & bb::RANK_BB[c == WHITE ? 6 : 1]))) {
                c_score += ROOK_ON_SEVENTH;
            }

            if (att & enemy_king_ring) {
                ++attack_count[c];
                attack_units[c] += 40;
            }
        }

        // Queens: mobility + king attacks
        Bitboard queens = pos.pieces(c, QUEEN);
        while (queens) {
            Square sq = bb::pop_lsb(queens);
            Bitboard att = bb::queen_attacks(sq, occ);
            c_score += QUEEN_MOB[bb::popcount(att & mob_area)];

            if (att & enemy_king_ring) {
                ++attack_count[c];
                attack_units[c] += 80;
                // Safe check squares bonus near enemy king
                if (att & bb::KING_ATTACKS[enemy_ksq] & safe_from_enemy_pawns) {
                    attack_units[c] += 25;
                }
            }
        }

        // Passed pawns (dynamic)
        Bitboard passed = pentry.passed[c];
        Square own_ksq = pos.king_sq(c);
        bool enemy_no_pieces = !pos.has_non_pawn_material(them);

        while (passed) {
            Square sq = bb::pop_lsb(passed);
            int rr = relative_rank(c, sq);
            c_score += PASSED_RANK[rr];

            if (pawn_att[c] & bb::square_bb(sq)) {
                c_score += S(rr * 4, rr * 6); // Protected passer
            }

            Square stop = static_cast<Square>(c == WHITE ? (sq + 8) : (sq - 8));
            Bitboard forward = bb::FORWARD_FILE_BB[c][sq];
            bool blocked = (occ & bb::square_bb(stop)) != 0;

            if (!blocked) {
                c_score += S(rr * 3, rr * 6);
                if (!(forward & pos.pieces(them)) && !(pawn_att[them] & bb::square_bb(stop))) {
                    c_score += S(rr * 4, rr * 9); // Free path
                }
            } else if (pos.pieces(them) & bb::square_bb(stop)) {
                c_score -= S(rr * 2, rr * 5); // Blockaded by enemy piece
            }

            // King proximity in endgame
            if (rr >= 3) {
                int weight = (rr - 2) * (rr - 2); // 1, 4, 9, 16
                int ek_dist = bb::chebyshev_dist(stop, enemy_ksq);
                int ok_dist = bb::chebyshev_dist(stop, own_ksq);
                c_score += S(0, (ek_dist * 5 - ok_dist * 2) * weight);
            }

            // Unstoppable passer (rule of the square when opponent has no pieces)
            if (enemy_no_pieces && !(forward & occ)) {
                Square promo_sq = make_square(file_of(sq), c == WHITE ? 7 : 0);
                int pawn_dist = 7 - rr - (rr == 1 ? 1 : 0);
                int king_dist = bb::chebyshev_dist(enemy_ksq, promo_sq) - (pos.side_to_move() == them ? 1 : 0);
                if (pawn_dist < king_dist) {
                    c_score += S(0, 480 + rr * 25);
                }
            }
        }

        // King pawn shield + pawn storm
        c_score += eval_king_shield(pos, c);

        if (c == WHITE) score += c_score;
        else score -= c_score;
    }

    // 4. Non-linear quadratic King Safety Danger
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color attacker = static_cast<Color>(ci);
        if (attack_count[attacker] >= 2 || (pos.pieces(attacker, QUEEN) && attack_units[attacker] >= 80)) {
            int units = std::min(attack_units[attacker], 120);
            int danger = std::min((units * units) / 14, 520);
            if (!pos.pieces(attacker, QUEEN)) {
                danger = (danger * 45) / 100;
            }
            if (attacker == WHITE) score += S(danger, danger / 6);
            else score -= S(danger, danger / 6);
        }
    }

    // 5. Tempo
    if (pos.side_to_move() == WHITE) score += TEMPO_BONUS;
    else score -= TEMPO_BONUS;

    // 6. Tapered MG/EG interpolation
    int mg_phase = std::clamp(phase, 0, MAX_PHASE);
    int eg_phase = MAX_PHASE - mg_phase;
    int mg = mg_val(score);
    int eg = eg_val(score);

    // 7. Endgame Scaling & Mop-up
    Color strong = (eg >= 0) ? WHITE : BLACK;
    Color weak = ~strong;

    // Opposite-colored bishops drawish scaling
    if (phase == 2 &&
        bb::popcount(pos.pieces(WHITE, BISHOP)) == 1 &&
        bb::popcount(pos.pieces(BLACK, BISHOP)) == 1) {
        bool w_dark = (pos.pieces(WHITE, BISHOP) & bb::DARK_SQUARES_BB) != 0;
        bool b_dark = (pos.pieces(BLACK, BISHOP) & bb::DARK_SQUARES_BB) != 0;
        if (w_dark != b_dark) {
            int pawn_diff = std::abs(bb::popcount(w_pawns) - bb::popcount(b_pawns));
            int scale = (pawn_diff >= 2) ? 75 : 55;
            eg = (eg * scale) / 100;
        }
    }

    // Pawnless strong side with insufficient winning margin (e.g. KN vs K, KR vs K+minor)
    if (!pos.pieces(strong, PAWN)) {
        int strong_mat = bb::popcount(pos.pieces(strong, KNIGHT)) * 320 +
                         bb::popcount(pos.pieces(strong, BISHOP)) * 330 +
                         bb::popcount(pos.pieces(strong, ROOK)) * 500 +
                         bb::popcount(pos.pieces(strong, QUEEN)) * 950;
        int weak_mat = bb::popcount(pos.pieces(weak, KNIGHT)) * 320 +
                       bb::popcount(pos.pieces(weak, BISHOP)) * 330 +
                       bb::popcount(pos.pieces(weak, ROOK)) * 500 +
                       bb::popcount(pos.pieces(weak, QUEEN)) * 950;
        if (strong_mat - weak_mat < 400 && strong_mat <= 500) {
            eg = (eg * 15) / 100;
        }
    }

    // Winning-endgame mop-up so won endgames checkmate cleanly instead of shuffling
    if (std::abs(eg) >= 320 && (!pos.has_non_pawn_material(weak) || (phase <= 4 && std::abs(eg) >= 480))) {
        int mopup = eval_mopup(pos, strong);
        if (strong == WHITE) eg += mopup;
        else eg -= mopup;
    }

    int final_score = (mg * mg_phase + eg * eg_phase) / MAX_PHASE;
    return pos.side_to_move() == WHITE ? final_score : -final_score;
}

} // namespace vijo
