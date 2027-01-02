#include "eval.hpp"
#include "bitboard.hpp"

#include <algorithm>
#include <array>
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
      0,   0,   0,   0,   0,   0,  0,   0,
};

constexpr int EG_PAWN_PST[64] = {
      0,   0,   0,   0,   0,   0,  0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,  0,   0,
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

constexpr std::array<std::array<std::array<int32_t, 64>, PIECE_TYPE_NB>, COLOR_NB> make_psqt() {
    std::array<std::array<std::array<int32_t, 64>, PIECE_TYPE_NB>, COLOR_NB> t{};
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        for (int sq = 0; sq < 64; ++sq) {
            int idx = (ci == WHITE) ? (sq ^ 56) : sq;
            t[ci][PAWN][sq]   = PIECE_VALUE[PAWN]   + S(MG_PAWN_PST[idx],   EG_PAWN_PST[idx]);
            t[ci][KNIGHT][sq] = PIECE_VALUE[KNIGHT] + S(MG_KNIGHT_PST[idx], EG_KNIGHT_PST[idx]);
            t[ci][BISHOP][sq] = PIECE_VALUE[BISHOP] + S(MG_BISHOP_PST[idx], EG_BISHOP_PST[idx]);
            t[ci][ROOK][sq]   = PIECE_VALUE[ROOK]   + S(MG_ROOK_PST[idx],   EG_ROOK_PST[idx]);
            t[ci][QUEEN][sq]  = PIECE_VALUE[QUEEN]  + S(MG_QUEEN_PST[idx],  EG_QUEEN_PST[idx]);
            t[ci][KING][sq]   = PIECE_VALUE[KING]   + S(MG_KING_PST[idx],   EG_KING_PST[idx]);
        }
    }
    return t;
}

constexpr auto PSQT = make_psqt();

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

constexpr int32_t CANDIDATE_PASSED[8] = {
    S(0, 0), S(2, 4), S(5, 8), S(9, 16), S(16, 28), S(28, 46), S(0, 0), S(0, 0)
};

// Passed pawn bonuses by relative rank (0..7)
constexpr int32_t PASSED_RANK[8] = {
    S(0, 0), S(5, 10), S(10, 18), S(20, 34), S(42, 68), S(84, 132), S(148, 224), S(0, 0)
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

// Structural & activity terms
constexpr int32_t BISHOP_PAIR        = S(34, 54);
constexpr int32_t BISHOP_OUTPOST     = S(16, 10);
constexpr int32_t BISHOP_LONG_DIAG   = S(10, 6);
constexpr int32_t ROOK_OPEN_FILE     = S(28, 12);
constexpr int32_t ROOK_SEMIOPEN_FILE = S(14, 6);
constexpr int32_t ROOK_ON_SEVENTH    = S(20, 36);
constexpr int32_t ROOK_CONNECTED     = S(6, 3);
constexpr int32_t ROOK_TRAPPED       = S(-36, -10);
constexpr int32_t KNIGHT_OUTPOST     = S(24, 14);
constexpr int32_t KNIGHT_OUTPOST_CTR = S(8, 6);
constexpr int32_t MINOR_BEHIND_PAWN  = S(8, 4);
constexpr int32_t TEMPO_BONUS        = S(14, 10);

// Threat terms (calibrated moderate weights to avoid distorting PeSTO + search pruning)
constexpr int32_t THREAT_PAWN_MINOR   = S(24, 18);
constexpr int32_t THREAT_PAWN_ROOK    = S(34, 24);
constexpr int32_t THREAT_PAWN_QUEEN   = S(44, 32);
constexpr int32_t THREAT_PAWN_PUSH    = S(10, 6);
constexpr int32_t THREAT_MINOR_ROOK   = S(16, 12);
constexpr int32_t THREAT_MINOR_QUEEN  = S(24, 18);
constexpr int32_t THREAT_ROOK_QUEEN   = S(18, 12);
constexpr int32_t THREAT_HANGING_PC   = S(16, 14);
constexpr int32_t THREAT_HANGING_PAWN = S(6, 10);
constexpr int32_t THREAT_WEAK_MINOR   = S(8, 6);
constexpr int32_t THREAT_KING_ATTACK  = S(4, 14);

// Masks for space, center, flanks
constexpr Bitboard CENTER_SQUARES_BB =
    (1ULL << SQ_D4) | (1ULL << SQ_E4) | (1ULL << SQ_D5) | (1ULL << SQ_E5);
constexpr Bitboard CENTER_FILES_BB =
    (0x0101010101010101ULL << 2) | (0x0101010101010101ULL << 3) |
    (0x0101010101010101ULL << 4) | (0x0101010101010101ULL << 5);
constexpr Bitboard WHITE_SPACE_MASK =
    CENTER_FILES_BB & (0x00000000FFFFFF00ULL); // C2-F4
constexpr Bitboard BLACK_SPACE_MASK =
    CENTER_FILES_BB & (0x00FFFFFF00000000ULL); // C5-F7
constexpr Bitboard QUEENSIDE_BB =
    0x0F0F0F0F0F0F0F0FULL;
constexpr Bitboard KINGSIDE_BB =
    0xF0F0F0F0F0F0F0F0ULL;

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

inline int32_t eval_king_shield(const Position& pos, Color c, int& open_danger_out) {
    Square ksq = pos.king_sq(c);
    int kf = file_of(ksq);
    int kr = relative_rank(c, ksq);
    open_danger_out = 0;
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
            open_danger_out += (f == kf) ? 14 : 9;
            if (!file_enemy) {
                mg -= 10; // Fully open file near king
                open_danger_out += 8;
            }
        } else {
            // Closest own pawn in front of or beside king
            Bitboard ahead_or_same = file_own & (bb::FORWARD_FILE_BB[c][make_square(f, rank_of(ksq))] | bb::RANK_BB[rank_of(ksq)]);
            int best_dist = 8;
            if (ahead_or_same) {
                Square psq = (c == WHITE) ? bb::lsb(ahead_or_same)
                                          : static_cast<Square>(63 - std::countl_zero(ahead_or_same));
                best_dist = relative_rank(c, psq) - kr;
            }
            if (best_dist == 1) mg += 16;
            else if (best_dist == 2) mg += 8;
            else if (best_dist == 3) {
                mg -= 6;
                open_danger_out += 4;
            } else {
                mg -= 16;
                open_danger_out += 8;
            }
        }

        // Pawn storm penalty
        if (file_enemy) {
            Square psq = (c == WHITE) ? bb::lsb(file_enemy)
                                      : static_cast<Square>(63 - std::countl_zero(file_enemy));
            int pr = relative_rank(c, psq); // from defender's POV: lower means closer to defender's king
            if (pr == 2) {
                mg -= 22;
                open_danger_out += 10;
            } else if (pr == 3) {
                mg -= 11;
                open_danger_out += 5;
            } else if (pr == 4) {
                mg -= 4;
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
            bool doubled = (bb::FORWARD_FILE_BB[c][sq] & own) != 0;
            if (doubled) {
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
                // Backward pawn: no friendly pawn behind/beside on adjacent files and stop square attacked/blocked
                Bitboard behind_or_same = ~bb::PASSED_MASK[c][sq] & bb::ADJACENT_FILES_BB[f];
                if (!(own & behind_or_same)) {
                    Square stop = static_cast<Square>(c == WHITE ? (sq + 8) : (sq - 8));
                    if ((enemy_att & bb::square_bb(stop)) || (enemy & bb::square_bb(stop))) {
                        c_score += BACKWARD_PAWN;
                        if (!(bb::FILE_BB[f] & enemy)) {
                            c_score += S(-6, -4); // Semi-open backward pawn
                        }
                    }
                }
            }

            // Passed pawn & candidate passed pawn detection
            if (!doubled) {
                if (!(bb::PASSED_MASK[c][sq] & enemy)) {
                    passed[c] |= sq_bb;
                } else if (!(bb::FORWARD_FILE_BB[c][sq] & enemy)) {
                    // Candidate passer: open ahead on own file, friendly helpers >= enemy sentries
                    Bitboard sentries = bb::OUTPOST_MASK[c][sq] & enemy;
                    Bitboard helpers = adj_own & ~bb::OUTPOST_MASK[c][sq];
                    if (bb::popcount(helpers) >= bb::popcount(sentries)) {
                        c_score += CANDIDATE_PASSED[rr];
                    }
                }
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
    Bitboard all_pawns = w_pawns | b_pawns;

    Bitboard pawn_att[COLOR_NB] = {
        bb::pawn_attacks_bb(WHITE, w_pawns),
        bb::pawn_attacks_bb(BLACK, b_pawns)
    };
    Bitboard knight_att[COLOR_NB] = {0, 0};
    Bitboard bishop_att[COLOR_NB] = {0, 0};
    Bitboard minor_att[COLOR_NB]  = {0, 0};
    Bitboard rook_att[COLOR_NB]   = {0, 0};
    Bitboard queen_att[COLOR_NB]  = {0, 0};
    Bitboard king_att[COLOR_NB]   = {
        bb::KING_ATTACKS[pos.king_sq(WHITE)],
        bb::KING_ATTACKS[pos.king_sq(BLACK)]
    };
    Bitboard all_att[COLOR_NB] = {
        pawn_att[WHITE] | king_att[WHITE],
        pawn_att[BLACK] | king_att[BLACK]
    };
    Bitboard att_by2[COLOR_NB] = {
        pawn_att[WHITE] & king_att[WHITE],
        pawn_att[BLACK] & king_att[BLACK]
    };

    // 1. Material + Flat PSQT + Phase
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        int32_t c_score = PSQT[ci][KING][pos.king_sq(c)];
        for (int pt = PAWN; pt <= QUEEN; ++pt) {
            Bitboard b = pos.pieces(c, static_cast<PieceType>(pt));
            while (b) {
                Square sq = bb::pop_lsb(b);
                c_score += PSQT[ci][pt][sq];
                phase += PHASE_WEIGHT[pt];
            }
        }
        if (c == WHITE) score += c_score;
        else score -= c_score;
    }

    // 2. Cached Pawn Structure
    const PawnHashEntry& pentry = probe_pawns(pos);
    score += pentry.score;

    // 3. Piece Mobility, Structural Terms, Attack Maps, and King Ring Pressure
    int attack_units[COLOR_NB] = {0, 0};
    int attack_count[COLOR_NB] = {0, 0};
    int king_defenders[COLOR_NB] = {0, 0};
    int shield_danger[COLOR_NB] = {0, 0};
    Bitboard king_zone[COLOR_NB] = {
        bb::KING_RING[WHITE][pos.king_sq(WHITE)],
        bb::KING_RING[BLACK][pos.king_sq(BLACK)]
    };

    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        Bitboard own_pawns = pos.pieces(c, PAWN);
        Bitboard enemy_pawns = pos.pieces(them, PAWN);
        Square own_ksq = pos.king_sq(c);
        Square enemy_ksq = pos.king_sq(them);
        Bitboard own_king_ring = king_zone[c];
        Bitboard enemy_king_ring = king_zone[them];
        int own_pawn_cnt = bb::popcount(own_pawns);
        int pawn_delta = own_pawn_cnt - 5;

        // Mobility excludes squares attacked by enemy pawns or occupied by own king / blocked pawns
        Bitboard blocked_pawns = (c == WHITE)
            ? (own_pawns & ((occ >> 8) | bb::RANK_2_BB))
            : (own_pawns & ((occ << 8) | bb::RANK_7_BB));
        Bitboard mob_area = ~(pawn_att[them] | blocked_pawns | pos.pieces(c, KING));
        Bitboard behind_own_pawn_sq = (c == WHITE) ? (own_pawns >> 8) : (own_pawns << 8);
        Bitboard minor_shelter_ranks = (c == WHITE)
            ? (bb::RANK_2_BB | bb::RANK_BB[2] | bb::RANK_BB[3])
            : (bb::RANK_7_BB | bb::RANK_BB[5] | bb::RANK_BB[4]);

        int32_t c_score = 0;

        // Bishop pair
        Bitboard bishops = pos.pieces(c, BISHOP);
        if (bb::popcount(bishops) >= 2) {
            c_score += BISHOP_PAIR;
        }

        // Knights: mobility + outposts + pawn-count scaling + shelter + king attacks/defense
        Bitboard knights = pos.pieces(c, KNIGHT);
        while (knights) {
            Square sq = bb::pop_lsb(knights);
            Bitboard sq_bb = bb::square_bb(sq);
            Bitboard att = bb::KNIGHT_ATTACKS[sq];

            knight_att[c] |= att;
            minor_att[c] |= att;
            att_by2[c] |= all_att[c] & att;
            all_att[c] |= att;

            c_score += KNIGHT_MOB[bb::popcount(att & mob_area)];
            c_score += S(pawn_delta * 3, pawn_delta * 2);

            if (sq_bb & behind_own_pawn_sq & minor_shelter_ranks) {
                c_score += MINOR_BEHIND_PAWN;
            }
            if (att & own_king_ring) {
                ++king_defenders[c];
            }
            if (att & enemy_king_ring) {
                ++attack_count[c];
                attack_units[c] += 20;
            }

            int rr = relative_rank(c, sq);
            if (rr >= 3 && rr <= 5 && (pawn_att[c] & sq_bb) &&
                !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                c_score += KNIGHT_OUTPOST;
                int f = file_of(sq);
                if (f >= 2 && f <= 5) c_score += KNIGHT_OUTPOST_CTR;
            }
        }

        // Bishops: mobility + bad bishop + outpost + long diagonal + king attacks/defense
        Bitboard bishop_occ = occ ^ pos.pieces(c, QUEEN);
        while (bishops) {
            Square sq = bb::pop_lsb(bishops);
            Bitboard sq_bb = bb::square_bb(sq);
            Bitboard att = bb::bishop_attacks(sq, bishop_occ);

            bishop_att[c] |= att;
            minor_att[c] |= att;
            att_by2[c] |= all_att[c] & att;
            all_att[c] |= att;

            c_score += BISHOP_MOB[bb::popcount(att & mob_area)];

            if (sq_bb & behind_own_pawn_sq & minor_shelter_ranks) {
                c_score += MINOR_BEHIND_PAWN;
            }
            if (att & own_king_ring) {
                ++king_defenders[c];
            }
            if (att & enemy_king_ring) {
                ++attack_count[c];
                attack_units[c] += 20;
            }

            // Bad bishop: own pawns on same square color (extra penalty if blocked central pawns)
            Bitboard color_mask = (sq_bb & bb::DARK_SQUARES_BB) ? bb::DARK_SQUARES_BB : bb::LIGHT_SQUARES_BB;
            int same_pawns = bb::popcount(own_pawns & color_mask);
            int blocked_ctr = bb::popcount(blocked_pawns & color_mask & CENTER_FILES_BB);
            c_score -= S(same_pawns + blocked_ctr * 3, same_pawns * 2 + blocked_ctr * 2);

            // Long diagonal targeting central squares (reuses already-computed bishop attacks)
            if (bb::popcount(att & CENTER_SQUARES_BB) >= 2) {
                c_score += BISHOP_LONG_DIAG;
            }

            // Bishop outpost
            int rr = relative_rank(c, sq);
            if (rr >= 3 && rr <= 5 && (pawn_att[c] & sq_bb) &&
                !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                c_score += BISHOP_OUTPOST;
            }
        }

        // Rooks: mobility + open/semi-open + 7th + connected + trapped + pawn-count scaling + king attacks
        Bitboard rook_occ = occ ^ pos.pieces(c, ROOK, QUEEN);
        Bitboard all_own_rooks = pos.pieces(c, ROOK);
        Bitboard rooks = all_own_rooks;
        int enemy_kf = file_of(enemy_ksq);
        uint8_t own_castle = pos.castling_rights() & (c == WHITE ? (WK_CASTLE | WQ_CASTLE) : (BK_CASTLE | BQ_CASTLE));

        while (rooks) {
            Square sq = bb::pop_lsb(rooks);
            Bitboard sq_bb = bb::square_bb(sq);
            Bitboard att = bb::rook_attacks(sq, rook_occ);

            rook_att[c] |= att;
            att_by2[c] |= all_att[c] & att;
            all_att[c] |= att;

            int mob = bb::popcount(att & mob_area);
            c_score += ROOK_MOB[mob];
            c_score += S(-pawn_delta * 4, -pawn_delta * 3);

            if (att & (all_own_rooks ^ sq_bb)) {
                c_score += ROOK_CONNECTED;
            }

            int f = file_of(sq);
            bool open_file = !(all_pawns & bb::FILE_BB[f]);
            bool semi_open = !open_file && !(own_pawns & bb::FILE_BB[f]);
            if (open_file) {
                c_score += ROOK_OPEN_FILE;
                if (std::abs(f - enemy_kf) <= 1) attack_units[c] += 14;
            } else if (semi_open) {
                c_score += ROOK_SEMIOPEN_FILE;
                if (std::abs(f - enemy_kf) <= 1) attack_units[c] += 8;
            } else if (mob <= 3 && own_castle == 0 && relative_rank(c, own_ksq) == 0 && relative_rank(c, sq) == 0) {
                int okf = file_of(own_ksq);
                if ((okf < 4 && f < okf) || (okf >= 4 && f > okf)) {
                    c_score += ROOK_TRAPPED;
                }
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

            queen_att[c] |= att;
            att_by2[c] |= all_att[c] & att;
            all_att[c] |= att;

            c_score += QUEEN_MOB[bb::popcount(att & mob_area)];

            if (att & enemy_king_ring) {
                ++attack_count[c];
                attack_units[c] += 80;
            }
        }

        // King pawn shield + pawn storm (also records open-file danger for king safety)
        c_score += eval_king_shield(pos, c, shield_danger[c]);

        if (c == WHITE) score += c_score;
        else score -= c_score;
    }

    // 4. Threats, Passed Pawns (with attack maps), and Space
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        Bitboard own_pawns = pos.pieces(c, PAWN);
        Square own_ksq = pos.king_sq(c);
        Square enemy_ksq = pos.king_sq(them);
        int32_t c_score = 0;

        // 4a. Threats
        Bitboard enemy_minors = pos.pieces(them, KNIGHT, BISHOP);
        Bitboard enemy_rooks = pos.pieces(them, ROOK);
        Bitboard enemy_queens = pos.pieces(them, QUEEN);
        Bitboard enemy_non_pawns = enemy_minors | enemy_rooks | enemy_queens;

        if (Bitboard b = pawn_att[c] & enemy_minors) c_score += THREAT_PAWN_MINOR * bb::popcount(b);
        if (Bitboard b = pawn_att[c] & enemy_rooks)  c_score += THREAT_PAWN_ROOK  * bb::popcount(b);
        if (Bitboard b = pawn_att[c] & enemy_queens) c_score += THREAT_PAWN_QUEEN * bb::popcount(b);

        // Safe pawn push threats
        Bitboard push1 = (c == WHITE) ? ((own_pawns << 8) & ~occ) : ((own_pawns >> 8) & ~occ);
        Bitboard safe_push = push1 & ~pawn_att[them] & (~all_att[them] | all_att[c]);
        if (safe_push) {
            Bitboard push_threats = bb::pawn_attacks_bb(c, safe_push) & enemy_non_pawns & ~pawn_att[c];
            if (push_threats) c_score += THREAT_PAWN_PUSH * bb::popcount(push_threats);
        }

        if (Bitboard b = minor_att[c] & enemy_rooks)  c_score += THREAT_MINOR_ROOK  * bb::popcount(b);
        if (Bitboard b = minor_att[c] & enemy_queens) c_score += THREAT_MINOR_QUEEN * bb::popcount(b);
        if (Bitboard b = rook_att[c] & enemy_queens)  c_score += THREAT_ROOK_QUEEN  * bb::popcount(b);

        Bitboard hanging_pieces = enemy_non_pawns & all_att[c] & ~all_att[them];
        if (hanging_pieces) {
            c_score += THREAT_HANGING_PC * bb::popcount(hanging_pieces);
        }
        Bitboard weakly_defended = ~pawn_att[them] & (~all_att[them] | (att_by2[c] & ~att_by2[them]));
        Bitboard weak_minors = enemy_minors & (minor_att[c] | rook_att[c]) & weakly_defended & ~hanging_pieces;
        if (weak_minors) {
            c_score += THREAT_WEAK_MINOR * bb::popcount(weak_minors);
        }
        Bitboard hanging_pawns = pos.pieces(them, PAWN) & (minor_att[c] | rook_att[c] | queen_att[c]) & ~all_att[them];
        if (hanging_pawns) {
            c_score += THREAT_HANGING_PAWN * bb::popcount(hanging_pawns);
        }
        Bitboard king_threats = king_att[c] & (enemy_non_pawns | pos.pieces(them, PAWN)) & ~all_att[them];
        if (king_threats) {
            c_score += THREAT_KING_ATTACK * bb::popcount(king_threats);
        }

        // 4b. Passed pawns (dynamic, using full attack maps)
        Bitboard passed = pentry.passed[c];
        bool enemy_no_pieces = !pos.has_non_pawn_material(them);

        Bitboard p_iter = passed;
        while (p_iter) {
            Square sq = bb::pop_lsb(p_iter);
            int rr = relative_rank(c, sq);
            int f = file_of(sq);
            Bitboard sq_bb = bb::square_bb(sq);
            c_score += PASSED_RANK[rr];

            if (pawn_att[c] & sq_bb) {
                c_score += S(rr * 4, rr * 6); // Protected passer
            }

            // Connected / phalanx passed pawns
            Bitboard adj_pass = passed & bb::ADJACENT_FILES_BB[f];
            if (adj_pass) {
                int r = rank_of(sq);
                Bitboard near_ranks = bb::RANK_BB[r];
                if (r > 0) near_ranks |= bb::RANK_BB[r - 1];
                if (r < 7) near_ranks |= bb::RANK_BB[r + 1];
                if (adj_pass & near_ranks) {
                    c_score += S(rr * 4, rr * 9);
                }
            }

            Square stop = static_cast<Square>(c == WHITE ? (sq + 8) : (sq - 8));
            Bitboard stop_bb = bb::square_bb(stop);
            Bitboard forward = bb::FORWARD_FILE_BB[c][sq];
            Bitboard behind = bb::FORWARD_FILE_BB[them][sq];
            bool blocked = (occ & stop_bb) != 0;

            if (!blocked) {
                c_score += S(rr * 3, rr * 6);
                if (!(all_att[them] & stop_bb)) {
                    c_score += S(rr * 4, rr * 9); // Safe advance square
                    if (!(forward & pos.pieces(them))) {
                        c_score += S(rr * 3, rr * 7); // Completely free path
                    }
                }
                if (all_att[c] & stop_bb) {
                    c_score += S(rr * 2, rr * 4); // Supported stop square
                }
            } else if (pos.pieces(them) & stop_bb) {
                c_score -= S(rr * 2, rr * 5); // Blockaded by enemy piece
            }

            // Tarrasch rule: rook behind passed pawn
            if (rr >= 3) {
                if (behind & pos.pieces(c, ROOK)) {
                    c_score += S(12, 26);
                } else if (behind & pos.pieces(them, ROOK)) {
                    c_score -= S(10, 22);
                }

                // King proximity in endgame
                int weight = (rr - 2) * (rr - 2); // 1, 4, 9, 16
                int ek_dist = bb::chebyshev_dist(stop, enemy_ksq);
                int ok_dist = bb::chebyshev_dist(stop, own_ksq);
                c_score += S(0, (ek_dist * 5 - ok_dist * 2) * weight);
            }

            // Unstoppable passer (rule of the square when opponent has no pieces)
            if (enemy_no_pieces && !(forward & occ)) {
                Square promo_sq = make_square(f, c == WHITE ? 7 : 0);
                int pawn_dist = 7 - rr - (rr == 1 ? 1 : 0);
                int king_dist = bb::chebyshev_dist(enemy_ksq, promo_sq) - (pos.side_to_move() == them ? 1 : 0);
                if (pawn_dist < king_dist) {
                    c_score += S(0, 480 + rr * 25);
                }
            }
        }

        // 4c. Space bonus in middlegame
        if (phase >= 12) {
            Bitboard space_mask = (c == WHITE) ? WHITE_SPACE_MASK : BLACK_SPACE_MASK;
            Bitboard safe_space = space_mask & ~own_pawns & ~pawn_att[them] & (~all_att[them] | all_att[c]);
            Bitboard behind_pawns = own_pawns;
            if (c == WHITE) {
                behind_pawns |= (behind_pawns >> 8);
                behind_pawns |= (behind_pawns >> 16);
            } else {
                behind_pawns |= (behind_pawns << 8);
                behind_pawns |= (behind_pawns << 16);
            }
            int space_cnt = bb::popcount(safe_space) + bb::popcount(safe_space & behind_pawns);
            int own_pieces = bb::popcount(pos.pieces(c) ^ own_pawns ^ pos.pieces(c, KING));
            int space_bonus = (space_cnt * std::min(own_pieces, 6)) / 6;
            c_score += S(space_bonus, 0);
        }

        if (c == WHITE) score += c_score;
        else score -= c_score;
    }

    // 5. Non-linear Quadratic King Safety Danger (with safe checks + weak ring squares + shield danger)
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color attacker = static_cast<Color>(ci);
        Color defender = ~attacker;
        if (attack_count[attacker] >= 2 || (pos.pieces(attacker, QUEEN) && attack_units[attacker] >= 75)) {
            Square def_ksq = pos.king_sq(defender);
            Bitboard weak_sq = all_att[attacker] & ~att_by2[defender] &
                               (~all_att[defender] | queen_att[defender] | king_att[defender]);
            Bitboard safe = ~pos.pieces(attacker) & (~all_att[defender] | (weak_sq & att_by2[attacker]));

            Bitboard rook_chk = bb::rook_attacks(def_ksq, occ);
            Bitboard bishop_chk = bb::bishop_attacks(def_ksq, occ);
            Bitboard knight_chk = bb::KNIGHT_ATTACKS[def_ksq];

            int units = attack_units[attacker];
            if (knight_att[attacker] & knight_chk & safe) units += 18;
            if (bishop_att[attacker] & bishop_chk & safe) units += 14;
            if (rook_att[attacker]   & rook_chk   & safe) units += 24;
            if (queen_att[attacker]  & (rook_chk | bishop_chk) & safe) units += 32;

            units += bb::popcount(king_att[defender] & weak_sq) * 8;
            units += shield_danger[defender] / 3;
            units -= king_defenders[defender] * 8;

            if (units > 0) {
                units = std::min(units, 130);
                int danger = std::min((units * units) / 16, 520);
                if (!pos.pieces(attacker, QUEEN)) {
                    danger = (danger * 45) / 100;
                }
                if (attacker == WHITE) score += S(danger, danger / 6);
                else score -= S(danger, danger / 6);
            }
        }
    }

    // 6. Tempo
    if (pos.side_to_move() == WHITE) score += TEMPO_BONUS;
    else score -= TEMPO_BONUS;

    // 7. Tapered MG/EG interpolation
    int mg_phase = std::clamp(phase, 0, MAX_PHASE);
    int eg_phase = MAX_PHASE - mg_phase;
    int mg = mg_val(score);
    int eg = eg_val(score);

    // 8. Endgame Scaling, Initiative & Mop-up
    Color strong = (eg >= 0) ? WHITE : BLACK;
    Color weak = ~strong;
    int strong_pawns = bb::popcount(pos.pieces(strong, PAWN));
    int weak_pawns = bb::popcount(pos.pieces(weak, PAWN));

    // Initiative: pawns on both flanks help the stronger side convert in endgames
    if (std::abs(eg) >= 40 && (all_pawns & QUEENSIDE_BB) && (all_pawns & KINGSIDE_BB)) {
        eg += (strong == WHITE) ? 12 : -12;
    }

    // Opposite-colored bishops drawish scaling (pure OCB and OCB + equal rooks)
    if (bb::popcount(pos.pieces(WHITE, BISHOP)) == 1 &&
        bb::popcount(pos.pieces(BLACK, BISHOP)) == 1 &&
        !pos.pieces(WHITE, QUEEN) && !pos.pieces(BLACK, QUEEN) &&
        !pos.pieces(WHITE, KNIGHT) && !pos.pieces(BLACK, KNIGHT)) {
        bool w_dark = (pos.pieces(WHITE, BISHOP) & bb::DARK_SQUARES_BB) != 0;
        bool b_dark = (pos.pieces(BLACK, BISHOP) & bb::DARK_SQUARES_BB) != 0;
        if (w_dark != b_dark) {
            if (phase == 2) {
                int pawn_diff = std::abs(strong_pawns - weak_pawns);
                int scale = (pawn_diff >= 2) ? 75 : 55;
                eg = (eg * scale) / 100;
            } else if (phase == 6 &&
                       bb::popcount(pos.pieces(WHITE, ROOK)) == 1 &&
                       bb::popcount(pos.pieces(BLACK, ROOK)) == 1) {
                eg = (eg * 82) / 100;
            }
        }
    }

    // Pawnless strong side scaling (KNN vs K, KN vs K, KR vs K+minor)
    if (strong_pawns == 0) {
        int s_n = bb::popcount(pos.pieces(strong, KNIGHT));
        int s_b = bb::popcount(pos.pieces(strong, BISHOP));
        int s_r = bb::popcount(pos.pieces(strong, ROOK));
        int s_q = bb::popcount(pos.pieces(strong, QUEEN));
        int strong_mat = s_n * 320 + s_b * 330 + s_r * 500 + s_q * 950;
        int weak_mat = bb::popcount(pos.pieces(weak, KNIGHT)) * 320 +
                       bb::popcount(pos.pieces(weak, BISHOP)) * 330 +
                       bb::popcount(pos.pieces(weak, ROOK)) * 500 +
                       bb::popcount(pos.pieces(weak, QUEEN)) * 950;
        if (s_n == 2 && s_b == 0 && s_r == 0 && s_q == 0 && weak_mat == 0) {
            eg = 0; // KNN vs K is a theoretical draw
        } else if (strong_mat - weak_mat < 400 && strong_mat <= 500) {
            eg = (eg * 15) / 100;
        }
    } else if (strong_pawns == 1 && phase == 1 && !pos.has_non_pawn_material(weak) &&
               bb::popcount(pos.pieces(strong, BISHOP)) == 1 && weak_pawns == 0) {
        // Wrong-colored rook pawn check (KB + a/h pawn vs K)
        Bitboard sp = pos.pieces(strong, PAWN);
        if (sp & (bb::FILE_A_BB | bb::FILE_H_BB)) {
            Square psq = bb::lsb(sp);
            Square promo_sq = make_square(file_of(psq), strong == WHITE ? 7 : 0);
            bool bishop_dark = (pos.pieces(strong, BISHOP) & bb::DARK_SQUARES_BB) != 0;
            bool promo_dark = (bb::square_bb(promo_sq) & bb::DARK_SQUARES_BB) != 0;
            if (bishop_dark != promo_dark && bb::chebyshev_dist(pos.king_sq(weak), promo_sq) <= 2) {
                eg = (eg * 10) / 100;
            }
        }
    } else if (strong_pawns == 1 && weak_pawns == 0 && phase >= 2 && std::abs(eg) < 250) {
        eg = (eg * 85) / 100;
    }

    // Winning-endgame mop-up so won endgames checkmate cleanly instead of shuffling
    if (std::abs(eg) >= 320 && (!pos.has_non_pawn_material(weak) || (phase <= 4 && std::abs(eg) >= 480))) {
        int mopup = eval_mopup(pos, strong);
        if (strong == WHITE) eg += mopup;
        else eg -= mopup;
    }

    int final_score = (mg * mg_phase + eg * eg_phase) / MAX_PHASE;

    // 50-move rule damping so engine avoids shuffling into draws and values progress
    int hmc = pos.halfmove_clock();
    if (hmc > 16) {
        final_score = (final_score * (200 - std::min(hmc, 100))) / 200;
    }

    return pos.side_to_move() == WHITE ? final_score : -final_score;
}

} // namespace vijo
