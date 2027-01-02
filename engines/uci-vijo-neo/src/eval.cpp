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

constexpr int32_t scale_s(int32_t s, int k) {
    return S(mg_val(s) * k, eg_val(s) * k);
}

// Texel-tuned v0.6.0 piece values (MG / EG), trained on 669k SEE-filtered quiet GM positions
constexpr int32_t PIECE_VALUE[PIECE_TYPE_NB] = {
    S(0, 0),
    S(100, 144),
    S(358, 371),
    S(362, 407),
    S(503, 637),
    S(1138, 1091),
    S(0, 0)
};

constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0};
constexpr int MAX_PHASE = 24;

// Texel-tuned v0.6.0 PSTs written rank 8 (top) to rank 1 (bottom) from White's perspective.
// White square s indexes [s ^ 56]; Black square s indexes [s].
constexpr int MG_PAWN_PST[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
     119,   93,   59,   98,  106,  129,   41,  -39,
     -14,   38,    1,    8,   57,   71,   39,   -9,
     -24,  -15,  -28,   -4,   21,   35,   19,   19,
       6,  -17,   -9,   -1,   -8,    1,  -32,   -9,
     -12,  -38,  -22,   -8,  -15,    3,    3,  -15,
       0,   -6,   11,   44,   33,   34,   33,  -13,
       0,    0,    0,    0,    0,    0,    0,    0
};

constexpr int EG_PAWN_PST[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
     150,  167,  163,  117,  171,  119,  157,  186,
     122,   85,   78,   52,  115,   50,   92,   70,
      71,   28,   30,  -16,  -12,  -20,  -12,    6,
      16,    0,    0,    7,   22,   -6,    5,    6,
      38,    1,   -5,  -17,   18,    8,   -7,   12,
      35,  -22,  -13,   33,    9,   -7,  -25,   25,
       0,    0,    0,    0,    0,    0,    0,    0
};

constexpr int MG_KNIGHT_PST[64] = {
    -170,  -89,  -30,  -59,   69,  -85,  -10, -110,
     -70,  -43,   40,   34,   18,   53,   13,  -16,
     -43,   64,    1,   45,   86,  162,   70,   57,
       7,   49,    9,   35,   29,   79,   24,   11,
      24,  -11,   -5,   17,   19,   20,   57,   23,
     -10,    7,    1,   -9,   21,    2,   31,  -62,
     -57,  -46,   15,   -1,    1,  -22,  -29,  -35,
    -102,   12,  -49,  -57,   -1,    5,   10,  -33
};

constexpr int EG_KNIGHT_PST[64] = {
     -65,  -35,    8,  -32,  -18,  -10,  -52, -103,
     -11,   17,  -32,   13,   -9,  -27,  -33,  -46,
     -26,   -9,   11,   31,  -12,   19,  -32,  -31,
      -2,    4,    9,   34,   18,    3,   31,  -22,
     -35,  -21,   36,    0,   18,   -4,   12,   28,
     -16,   -7,  -15,   -9,   11,  -16,   -3,  -35,
     -40,  -15,  -16,  -24,  -24,  -15,  -13,  -53,
     -30,  -45,   -5,    1,  -33,  -38,  -60,  -62
};

constexpr int MG_BISHOP_PST[64] = {
     -34,    7,  -86,  -42,  -28,  -45,   22,    3,
       2,  -21,  -23,  -20,   19,   56,    3,  -30,
       9,   79,   41,    4,   28,   43,   60,   -6,
      -2,   -3,   21,   23,   66,   41,   24,   11,
      32,   31,   -2,   23,   13,   -7,   11,   45,
     -21,   18,   17,   -5,  -18,   -9,   20,  -48,
       1,   -1,   -4,  -22,  -20,   38,   18,   17,
      35,   13,  -25,  -30,    6,   -4,  -41,   31
};

constexpr int EG_BISHOP_PST[64] = {
      -9,   -4,    9,  -25,   -9,   -6,   -1,  -21,
      -6,    6,   17,   -5,   -7,   11,  -13,   -3,
      -7,    8,  -19,  -26,  -46,    0,  -13,   12,
      15,  -22,   12,   46,    2,   10,    7,   -8,
     -48,    1,    7,   21,   12,   35,  -26,  -32,
      -3,   49,   -2,   42,   41,  -27,  -45,  -39,
     -34,  -32,    3,   11,    8,   17,  -29,  -29,
      -8,    1,    6,   -7,   11,   18,    5,    9
};

constexpr int MG_ROOK_PST[64] = {
      11,   40,   26,   56,   71,    8,   31,   41,
      22,   13,   29,   57,   86,   91,    8,   64,
      24,   13,   18,   70,   31,   52,   71,   15,
     -25,  -24,    4,    3,   27,   59,   -5,    0,
     -45,  -30,  -31,    1,   -2,  -14,   20,   -3,
     -17,  -36,  -44,  -43,   34,  -21,   -6,  -25,
     -18,  -27,   -1,  -39,   14,   37,  -15,  -29,
     -24,  -40,  -32,   -2,  -11,  -12,   22,  -21
};

constexpr int EG_ROOK_PST[64] = {
     -15,   11,    1,   18,   27,    6,    7,   -6,
     -12,   -8,   21,   23,  -24,    9,    7,   21,
      44,   49,   20,    1,   -1,  -32,  -14,  -22,
       8,   26,   15,   15,    7,   12,   10,    9,
      30,  -31,   -4,  -15,   -5,   -3,    6,    3,
       0,   -6,  -12,   15,  -12,    0,   17,  -12,
       8,  -20,   24,    8,  -35,  -13,   -2,   22,
      22,   18,   16,  -33,  -24,  -11,    4,   -8
};

constexpr int MG_QUEEN_PST[64] = {
     -22,   -1,   19,   20,   52,   51,   50,   37,
       3,  -12,   -7,  -15,  -25,   82,   36,   68,
      19,   -9,   26,  -32,   31,   45,   56,   54,
     -23,  -38,  -22,  -29,  -27,    1,   10,   65,
      -1,    5,  -34,  -14,  -38,    1,   24,   41,
      -8,    0,   25,   -3,    7,   13,   43,  -25,
     -10,   21,   -9,   -2,    3,    9,    2,  -23,
     -39,  -40,   -1,    2,  -30,  -57,  -24,  -41
};

constexpr int EG_QUEEN_PST[64] = {
      -2,   19,   22,   37,   17,   29,   12,   30,
     -10,   23,   34,   34,   56,   56,   33,    3,
      -3,    7,   27,   53,   38,   22,   18,   13,
      13,   19,   41,   50,   74,   50,   70,   32,
      -4,   38,   10,   64,   41,    6,   37,   29,
      -3,   -7,   15,  -18,    1,   -2,   17,  -18,
     -11,  -23,  -14,   -2,   -5,  -34,  -38,  -41,
     -46,  -27,  -27,  -29,   -5,  -46,  -14,  -40
};

constexpr int MG_KING_PST[64] = {
     -66,   23,   16,  -17,  -58,  -34,    2,   13,
      25,    2,  -18,  -10,   -8,   -1,  -34,  -28,
     -10,   24,    6,  -16,  -24,    7,   23,  -20,
     -20,  -17,   -7,  -32,  -26,  -18,  -24,  -43,
     -60,  -19,  -29,  -41,  -27,  -51,  -23,  -59,
     -27,   -8,  -41,  -39,  -64,  -30,  -16,  -32,
      10,   28,  -19,  -35,   -4,  -35,    2,  -12,
     -36,   55,   70,  -60,    6,   -6,   -2,   -7
};

constexpr int EG_KING_PST[64] = {
     -85,  -33,  -18,  -23,  -14,   16,    5,  -18,
       0,   38,   29,   10,   18,   51,   34,   15,
      13,   25,   44,   37,   16,   50,   52,   21,
     -33,   35,   60,   36,   72,   47,   18,   -1,
     -32,  -13,   38,   32,   31,   35,   21,  -30,
     -53,   -5,   20,   18,   29,   -2,   13,  -34,
     -19,  -16,   18,    7,    4,    0,  -30,  -21,
     -61,  -56,  -21,   -7,  -46,   -7,  -37, -116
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

// Texel-tuned v0.6.0 pawn structure bonuses / penalties
constexpr int32_t DOUBLED_PAWN = S(-17, -11);
constexpr int32_t DOUBLED_ISOLATED_PAWN = S(-5, -17);
constexpr int32_t ISOLATED_PAWN = S(-7, -5);
constexpr int32_t ISOLATED_SEMIOPEN = S(-11, -18);
constexpr int32_t BACKWARD_PAWN = S(-14, -9);
constexpr int32_t BACKWARD_SEMIOPEN = S(-7, 22);
constexpr int32_t WEAK_UNOPPOSED_PAWN = S(-5, -6);

constexpr int32_t CONNECTED_PAWN[8] = {
    S(0, 0), S(4, 3), S(16, 21), S(10, -5), S(16, 20), S(55, 26), S(66, 46), 
    S(0, 0)
};

constexpr int32_t PHALANX_PAWN[8] = {
    S(0, 0), S(-1, 6), S(17, -6), S(13, 11), S(33, 23), S(34, 15), S(52, 52), 
    S(0, 0)
};

constexpr int32_t CANDIDATE_PASSED[8] = {
    S(0, 0), S(-12, -15), S(13, -13), S(-11, 2), S(-14, 26), S(-11, 25), S(0, 0), 
    S(0, 0)
};

constexpr int32_t PASSED_RANK[8] = {
    S(0, 0), S(-29, 32), S(-35, 16), S(-3, 63), S(41, 97), S(107, 127), S(150, 180), 
    S(0, 0)
};

constexpr int32_t PASSED_PROTECTED = S(8, 1);
constexpr int32_t PASSED_CONNECTED = S(-2, -3);
constexpr int32_t PASSED_NOT_BLOCKED = S(-16, -11);
constexpr int32_t PASSED_SAFE_ADVANCE = S(-8, 3);
constexpr int32_t PASSED_FREE_PATH = S(11, 7);
constexpr int32_t PASSED_SUPPORTED_STOP = S(11, 8);
constexpr int32_t PASSED_BLOCKADED = S(-14, -22);
constexpr int32_t PASSED_ROOK_BEHIND_OWN = S(-28, 43);
constexpr int32_t PASSED_ROOK_BEHIND_ENEMY = S(-21, -51);
constexpr int PASSED_KING_DIST_ENEMY_EG = 3;
constexpr int PASSED_KING_DIST_OWN_EG   = -3;
constexpr int32_t PASSED_OUTSIDE = S(0, 15);

constexpr int32_t KNIGHT_MOB[9] = {
    S(-47, -32), S(-2, -32), S(-2, -4), S(-4, 29), S(11, 16), S(14, 41), S(26, 40), 
    S(33, 26), S(45, 38)
};

constexpr int32_t BISHOP_MOB[14] = {
    S(-35, -35), S(-15, -23), S(1, 4), S(0, 19), S(14, 15), S(14, 46), S(23, 31), 
    S(17, 53), S(24, 51), S(17, 48), S(38, 25), S(57, 27), S(39, 37), S(42, -3)
};

constexpr int32_t ROOK_MOB[15] = {
    S(-23, -30), S(-13, -7), S(7, -8), S(11, -11), S(2, 10), S(16, 20), S(3, 35), 
    S(19, 28), S(21, 37), S(48, 32), S(27, 51), S(16, 58), S(28, 70), S(41, 66), 
    S(37, 62)
};

constexpr int32_t QUEEN_MOB[28] = {
    S(-16, -20), S(-1, -13), S(-4, -5), S(9, -16), S(10, -19), S(2, -9), S(3, 1), 
    S(-3, 11), S(-2, 35), S(-2, 25), S(9, 1), S(16, 31), S(20, 43), S(16, 45), 
    S(17, 61), S(37, 38), S(34, 60), S(38, 60), S(42, 60), S(40, 60), S(48, 53), 
    S(48, 65), S(30, 54), S(25, 45), S(39, 54), S(30, 46), S(33, 49), S(34, 49)
};

constexpr int32_t BISHOP_PAIR = S(36, 83);
constexpr int32_t BISHOP_OUTPOST = S(59, 18);
constexpr int32_t BISHOP_LONG_DIAG = S(10, 23);
constexpr int32_t BISHOP_TRAPPED = S(-120, -120);
constexpr int32_t ROOK_OPEN_FILE = S(29, 10);
constexpr int32_t ROOK_SEMIOPEN_FILE = S(5, -9);
constexpr int32_t ROOK_ON_SEVENTH = S(-6, 24);
constexpr int32_t ROOK_CONNECTED = S(-11, 1);
constexpr int32_t ROOK_TRAPPED = S(11, -9);
constexpr int32_t ROOK_ON_QUEEN_FILE = S(15, 4);
constexpr int32_t ROOK_ON_KING_FILE_OPEN = S(15, 0);
constexpr int32_t ROOK_DOUBLED_FILE = S(15, 2);
constexpr int32_t KNIGHT_OUTPOST = S(-7, 2);
constexpr int32_t KNIGHT_OUTPOST_CTR = S(37, 7);
constexpr int32_t MINOR_BEHIND_PAWN = S(17, 2);
constexpr int32_t KNIGHT_PAWN_ADJ = S(1, 0);
constexpr int32_t ROOK_PAWN_ADJ = S(-6, -12);
constexpr int32_t BAD_BISHOP_SAME_PAWN = S(4, -18);
constexpr int32_t BAD_BISHOP_BLOCKED_CTR = S(-6, -9);
constexpr int SPACE_WEIGHT_MG = 7;
constexpr int32_t TEMPO_BONUS = S(24, 22);

constexpr int32_t THREAT_PAWN_MINOR = S(48, 26);
constexpr int32_t THREAT_PAWN_ROOK = S(62, 46);
constexpr int32_t THREAT_PAWN_QUEEN = S(51, 27);
constexpr int32_t THREAT_PAWN_PUSH = S(16, 45);
constexpr int32_t THREAT_MINOR_ROOK = S(33, 49);
constexpr int32_t THREAT_MINOR_QUEEN = S(52, 15);
constexpr int32_t THREAT_ROOK_QUEEN = S(33, 5);
constexpr int32_t THREAT_HANGING_PC = S(24, 11);
constexpr int32_t THREAT_HANGING_PAWN = S(13, 46);
constexpr int32_t THREAT_WEAK_MINOR = S(32, 40);
constexpr int32_t THREAT_KING_ATTACK = S(26, 63);

constexpr int SHIELD_MISS_CTR_MG  = -3;
constexpr int SHIELD_MISS_SIDE_MG = 4;
constexpr int SHIELD_OPEN_FILE_MG = -19;
constexpr int SHIELD_DIST_1_MG    = 27;
constexpr int SHIELD_DIST_2_MG    = 20;
constexpr int SHIELD_DIST_3_MG    = 18;
constexpr int SHIELD_DIST_FAR_MG  = 15;
constexpr int STORM_RANK_2_MG     = -21;
constexpr int STORM_RANK_3_MG     = -16;
constexpr int STORM_RANK_4_MG     = -9;
constexpr int STORM_BLOCKED_2_MG  = -11;
constexpr int STORM_BLOCKED_3_MG  = -3;
constexpr int STORM_BLOCKED_4_MG  = 0;

constexpr int KS_W_KNIGHT         = 10;
constexpr int KS_W_BISHOP         = 7;
constexpr int KS_W_ROOK           = 5;
constexpr int KS_W_QUEEN          = 7;
constexpr int KS_W_OPEN_NEAR      = 5;
constexpr int KS_W_SEMI_NEAR      = 8;
constexpr int KS_W_N_CHK          = 25;
constexpr int KS_W_B_CHK          = 16;
constexpr int KS_W_R_CHK          = 20;
constexpr int KS_W_Q_CHK          = 23;
constexpr int KS_W_Q_CONTACT      = 1;
constexpr int KS_W_R_CONTACT      = 6;
constexpr int KS_W_WEAK_SQ        = 6;
constexpr int KS_W_DEFENDER       = -5;
constexpr int KS_W_NO_QUEEN       = -7;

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

// Precomputed 64x64 Chebyshev distance table (4 KB, L1-resident) for fast tropism & king-passer distance
constexpr std::array<std::array<uint8_t, 64>, 64> make_cheb_dist() {
    std::array<std::array<uint8_t, 64>, 64> d{};
    for (int a = 0; a < 64; ++a) {
        for (int b = 0; b < 64; ++b) {
            int df = (a & 7) - (b & 7);
            if (df < 0) df = -df;
            int dr = (a >> 3) - (b >> 3);
            if (dr < 0) dr = -dr;
            d[a][b] = static_cast<uint8_t>(df > dr ? df : dr);
        }
    }
    return d;
}
constexpr auto CHEB_DIST = make_cheb_dist();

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
            mg += (f == kf) ? SHIELD_MISS_CTR_MG : SHIELD_MISS_SIDE_MG;
            open_danger_out += (f == kf) ? 14 : 9;
            if (!file_enemy) {
                mg += SHIELD_OPEN_FILE_MG; // Fully open file near king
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
            if (best_dist == 1) mg += SHIELD_DIST_1_MG;
            else if (best_dist == 2) mg += SHIELD_DIST_2_MG;
            else if (best_dist == 3) {
                mg += SHIELD_DIST_3_MG;
                open_danger_out += 4;
            } else {
                mg += SHIELD_DIST_FAR_MG;
                open_danger_out += 8;
            }
        }

        // Pawn storm penalty (distinguishing blocked vs unblocked enemy storms)
        if (file_enemy) {
            Square psq = (c == WHITE) ? bb::lsb(file_enemy)
                                      : static_cast<Square>(63 - std::countl_zero(file_enemy));
            int pr = relative_rank(c, psq); // from defender's POV: lower means closer to defender's king
            bool storm_blocked = false;
            if (pr >= 2 && pr <= 4) {
                Square front_sq = static_cast<Square>(c == WHITE ? (psq - 8) : (psq + 8));
                storm_blocked = (file_own & bb::square_bb(front_sq)) != 0;
            }
            if (pr == 2) {
                mg += storm_blocked ? STORM_BLOCKED_2_MG : STORM_RANK_2_MG;
                open_danger_out += storm_blocked ? 4 : 10;
            } else if (pr == 3) {
                mg += storm_blocked ? STORM_BLOCKED_3_MG : STORM_RANK_3_MG;
                open_danger_out += storm_blocked ? 2 : 5;
            } else if (pr == 4) {
                mg += storm_blocked ? STORM_BLOCKED_4_MG : STORM_RANK_4_MG;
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

            // Isolated pawn (+ doubled-isolated extra penalty)
            Bitboard adj_own = own & bb::ADJACENT_FILES_BB[f];
            bool isolated = (adj_own == 0);
            if (isolated) {
                c_score += ISOLATED_PAWN;
                if (doubled) {
                    c_score += DOUBLED_ISOLATED_PAWN;
                }
                if (!(bb::FILE_BB[f] & enemy)) {
                    c_score += ISOLATED_SEMIOPEN; // Semi-open isolated pawn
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
                            c_score += BACKWARD_SEMIOPEN; // Semi-open backward pawn
                        }
                    }
                }
                // Weak unopposed pawn on semi-open file
                if (!(bb::FILE_BB[f] & enemy) && (bb::PASSED_MASK[c][sq] & enemy)) {
                    c_score += WEAK_UNOPPOSED_PAWN;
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
    int queen_in_ring[COLOR_NB] = {0, 0};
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

        // Knights: mobility + outposts + pawn-count scaling + shelter + king tropism + king attacks/defense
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
            c_score += scale_s(KNIGHT_PAWN_ADJ, pawn_delta);

            if (sq_bb & behind_own_pawn_sq & minor_shelter_ranks) {
                c_score += MINOR_BEHIND_PAWN;
            }
            if (att & own_king_ring) {
                ++king_defenders[c];
            }
            if (att & enemy_king_ring) {
                ++attack_count[c];
                attack_units[c] += KS_W_KNIGHT;
            }

            int rr = relative_rank(c, sq);
            if (rr >= 3 && rr <= 5 && (pawn_att[c] & sq_bb) &&
                !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                c_score += KNIGHT_OUTPOST;
                int f = file_of(sq);
                if (f >= 2 && f <= 5) c_score += KNIGHT_OUTPOST_CTR;
            }
        }

        // Bishops: mobility + bad bishop + trapped bishop + outpost + long diagonal + tropism + king attacks/defense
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
                attack_units[c] += KS_W_BISHOP;
            }

            // Bad bishop: own pawns on same square color (extra penalty if blocked central pawns)
            Bitboard color_mask = (sq_bb & bb::DARK_SQUARES_BB) ? bb::DARK_SQUARES_BB : bb::LIGHT_SQUARES_BB;
            int same_pawns = bb::popcount(own_pawns & color_mask);
            int blocked_ctr = bb::popcount(blocked_pawns & color_mask & CENTER_FILES_BB);
            c_score += scale_s(BAD_BISHOP_SAME_PAWN, same_pawns) + scale_s(BAD_BISHOP_BLOCKED_CTR, blocked_ctr);

            // Long diagonal targeting central squares (reuses already-computed bishop attacks)
            if (bb::popcount(att & CENTER_SQUARES_BB) >= 2) {
                c_score += BISHOP_LONG_DIAG;
            }

            // Trapped bishop on a7/h7 (White) or a2/h2 (Black) blocked by defended enemy pawn
            if (c == WHITE) {
                if ((sq == SQ_A7 && (enemy_pawns & bb::square_bb(SQ_B6)) && (enemy_pawns & bb::square_bb(SQ_C7))) ||
                    (sq == SQ_H7 && (enemy_pawns & bb::square_bb(SQ_G6)) && (enemy_pawns & bb::square_bb(SQ_F7)))) {
                    c_score += BISHOP_TRAPPED;
                }
            } else {
                if ((sq == SQ_A2 && (enemy_pawns & bb::square_bb(SQ_B3)) && (enemy_pawns & bb::square_bb(SQ_C2))) ||
                    (sq == SQ_H2 && (enemy_pawns & bb::square_bb(SQ_G3)) && (enemy_pawns & bb::square_bb(SQ_F2)))) {
                    c_score += BISHOP_TRAPPED;
                }
            }

            // Bishop outpost
            int rr = relative_rank(c, sq);
            if (rr >= 3 && rr <= 5 && (pawn_att[c] & sq_bb) &&
                !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                c_score += BISHOP_OUTPOST;
            }
        }

        // Rooks: mobility + open/semi-open + x-ray + doubled + 7th + connected + trapped + pawn-count scaling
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
            c_score += scale_s(ROOK_PAWN_ADJ, pawn_delta);

            if (att & (all_own_rooks ^ sq_bb)) {
                c_score += ROOK_CONNECTED;
            }

            int f = file_of(sq);
            bool open_file = !(all_pawns & bb::FILE_BB[f]);
            bool semi_open = !open_file && !(own_pawns & bb::FILE_BB[f]);
            if (bb::FILE_BB[f] & pos.pieces(them, QUEEN)) {
                c_score += ROOK_ON_QUEEN_FILE;
            }
            if (open_file) {
                c_score += ROOK_OPEN_FILE;
                if (std::abs(f - enemy_kf) <= 1) attack_units[c] += KS_W_OPEN_NEAR;
                if (f == enemy_kf) c_score += ROOK_ON_KING_FILE_OPEN;
                if (all_own_rooks & bb::FILE_BB[f] & ~sq_bb) c_score += ROOK_DOUBLED_FILE;
            } else if (semi_open) {
                c_score += ROOK_SEMIOPEN_FILE;
                if (std::abs(f - enemy_kf) <= 1) attack_units[c] += KS_W_SEMI_NEAR;
                if (f == enemy_kf) c_score += ROOK_ON_KING_FILE_OPEN;
                if (all_own_rooks & bb::FILE_BB[f] & ~sq_bb) c_score += ROOK_DOUBLED_FILE;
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
                attack_units[c] += KS_W_ROOK;
            }
        }

        // Queens: mobility + king tropism + king attacks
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
                ++queen_in_ring[c];
                attack_units[c] += KS_W_QUEEN;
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
                c_score += scale_s(PASSED_PROTECTED, rr); // Protected passer
            }

            // Connected / phalanx passed pawns
            Bitboard adj_pass = passed & bb::ADJACENT_FILES_BB[f];
            if (adj_pass) {
                int r = rank_of(sq);
                Bitboard near_ranks = bb::RANK_BB[r];
                if (r > 0) near_ranks |= bb::RANK_BB[r - 1];
                if (r < 7) near_ranks |= bb::RANK_BB[r + 1];
                if (adj_pass & near_ranks) {
                    c_score += scale_s(PASSED_CONNECTED, rr);
                }
            }

            Square stop = static_cast<Square>(c == WHITE ? (sq + 8) : (sq - 8));
            Bitboard stop_bb = bb::square_bb(stop);
            Bitboard forward = bb::FORWARD_FILE_BB[c][sq];
            Bitboard behind = bb::FORWARD_FILE_BB[them][sq];
            bool blocked = (occ & stop_bb) != 0;

            if (!blocked) {
                c_score += scale_s(PASSED_NOT_BLOCKED, rr);
                if (!(all_att[them] & stop_bb)) {
                    c_score += scale_s(PASSED_SAFE_ADVANCE, rr); // Safe advance square
                    if (!(forward & pos.pieces(them))) {
                        c_score += scale_s(PASSED_FREE_PATH, rr); // Completely free path
                    }
                }
                if (all_att[c] & stop_bb) {
                    c_score += scale_s(PASSED_SUPPORTED_STOP, rr); // Supported stop square
                }
            } else if (pos.pieces(them) & stop_bb) {
                c_score += scale_s(PASSED_BLOCKADED, rr); // Blockaded by enemy piece
            }

            // Outside passed pawn bonus
            if ((f <= 1 && (pos.pieces(them, PAWN) & KINGSIDE_BB)) ||
                (f >= 6 && (pos.pieces(them, PAWN) & QUEENSIDE_BB))) {
                c_score += PASSED_OUTSIDE;
            }

            // Tarrasch rule: rook behind passed pawn
            if (rr >= 3) {
                if (behind & pos.pieces(c, ROOK)) {
                    c_score += PASSED_ROOK_BEHIND_OWN;
                } else if (behind & pos.pieces(them, ROOK)) {
                    c_score += PASSED_ROOK_BEHIND_ENEMY;
                }

                // King proximity in endgame
                int weight = (rr - 2) * (rr - 2); // 1, 4, 9, 16
                int ek_dist = CHEB_DIST[stop][enemy_ksq];
                int ok_dist = CHEB_DIST[stop][own_ksq];
                c_score += S(0, (ek_dist * PASSED_KING_DIST_ENEMY_EG +
                                 ok_dist * PASSED_KING_DIST_OWN_EG) * weight);
            } else if (phase <= 6 && rr == 2) {
                // Early endgame passer king proximity on 3rd rank
                int ek_dist = CHEB_DIST[stop][enemy_ksq];
                int ok_dist = CHEB_DIST[stop][own_ksq];
                c_score += S(0, ek_dist * 3 - ok_dist * 3);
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
            c_score += S(space_bonus * SPACE_WEIGHT_MG, 0);
        }

        if (c == WHITE) score += c_score;
        else score -= c_score;
    }

    // 5. Non-linear Quadratic King Safety Danger (with safe checks + weak ring squares + shield danger)
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color attacker = static_cast<Color>(ci);
        Color defender = ~attacker;
        if (attack_count[attacker] >= 2 || (pos.pieces(attacker, QUEEN) && queen_in_ring[attacker] > 0)) {
            Square def_ksq = pos.king_sq(defender);
            Bitboard weak_sq = all_att[attacker] & ~att_by2[defender] &
                               (~all_att[defender] | queen_att[defender] | king_att[defender]);
            Bitboard safe = ~pos.pieces(attacker) & (~all_att[defender] | (weak_sq & att_by2[attacker]));

            Bitboard rook_chk = bb::rook_attacks(def_ksq, occ);
            Bitboard bishop_chk = bb::bishop_attacks(def_ksq, occ);
            Bitboard knight_chk = bb::KNIGHT_ATTACKS[def_ksq];
            Bitboard undefended_adj = king_att[defender] & ~att_by2[defender] & ~pos.pieces(attacker);
            Bitboard q_contact = queen_att[attacker] & undefended_adj & att_by2[attacker];
            Bitboard r_contact = rook_att[attacker] & rook_chk & undefended_adj & att_by2[attacker];

            int units = attack_units[attacker];
            if (knight_att[attacker] & knight_chk & safe) units += KS_W_N_CHK;
            if (bishop_att[attacker] & bishop_chk & safe) units += KS_W_B_CHK;
            if (rook_att[attacker]   & rook_chk   & safe) units += KS_W_R_CHK;
            if (queen_att[attacker]  & (rook_chk | bishop_chk) & safe) units += KS_W_Q_CHK;
            if (q_contact) units += KS_W_Q_CONTACT;
            if (r_contact) units += KS_W_R_CONTACT;
            if (!pos.pieces(attacker, QUEEN)) units += KS_W_NO_QUEEN;

            units += bb::popcount(king_att[defender] & weak_sq) * KS_W_WEAK_SQ;
            units += shield_danger[defender] / 3;
            units += king_defenders[defender] * KS_W_DEFENDER;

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

    // Unified endgame drawishness scaling (normal = 128); lazy-compute piece counts only when scaling can trigger
    int scale = 128;
    Bitboard s_bishops = pos.pieces(strong, BISHOP);
    Bitboard w_bishops = pos.pieces(weak, BISHOP);
    bool possible_ocb = s_bishops && w_bishops && !bb::more_than_one(s_bishops) && !bb::more_than_one(w_bishops);

    if (possible_ocb || strong_pawns <= 1) {
        int s_n = bb::popcount(pos.pieces(strong, KNIGHT));
        int s_b = bb::popcount(s_bishops);
        int s_r = bb::popcount(pos.pieces(strong, ROOK));
        int s_q = bb::popcount(pos.pieces(strong, QUEEN));
        int w_n = bb::popcount(pos.pieces(weak, KNIGHT));
        int w_b = bb::popcount(w_bishops);
        int w_r = bb::popcount(pos.pieces(weak, ROOK));
        int w_q = bb::popcount(pos.pieces(weak, QUEEN));
        int strong_mat = s_n * 320 + s_b * 330 + s_r * 500 + s_q * 950;
        int weak_mat   = w_n * 320 + w_b * 330 + w_r * 500 + w_q * 950;

        // Opposite-colored bishops drawish scaling (pure OCB and OCB with equal other pieces)
        if (possible_ocb) {
            bool s_dark = (s_bishops & bb::DARK_SQUARES_BB) != 0;
            bool w_dark = (w_bishops & bb::DARK_SQUARES_BB) != 0;
            if (s_dark != w_dark) {
                if (phase == 2) {
                    int pawn_diff = std::abs(strong_pawns - weak_pawns);
                    int s_passers = bb::popcount(pentry.passed[strong]);
                    if (pawn_diff <= 2 && s_passers <= 1) {
                        scale = 70; // ~55% drawish scaling in pure OCB endgames
                    } else if (pawn_diff <= 2) {
                        scale = 82;
                    } else {
                        scale = 96;
                    }
                } else if (strong_mat == weak_mat) {
                    scale = 108;
                }
            }
        }

        // Pawnless strong side, KBP wrong-colored rook-pawn, rook+1P Philidor, and 1-pawn equal-piece scaling
        if (strong_pawns == 0) {
            if (s_n == 2 && s_b == 0 && s_r == 0 && s_q == 0 && weak_mat == 0) {
                scale = 0; // KNN vs K is a theoretical draw
            } else if (strong_mat <= 350) {
                // Lone minor (N or B) without pawns cannot force checkmate
                scale = (weak_mat == 0 && weak_pawns == 0) ? 0 : std::min(scale, 16);
            } else if (strong_mat - weak_mat <= 350) {
                scale = (weak_mat == 0) ? 0 : std::min(scale, 24);
            }
        } else if (s_b == 1 && s_n == 0 && s_r == 0 && s_q == 0 && weak_mat == 0 && weak_pawns == 0) {
            // Wrong-colored rook pawn draw recognition (all strong pawns on a-file or h-file)
            Bitboard sp = pos.pieces(strong, PAWN);
            bool only_a = !(sp & ~bb::FILE_A_BB);
            bool only_h = !(sp & ~bb::FILE_H_BB);
            if (only_a || only_h) {
                Square promo_sq = make_square(only_a ? 0 : 7, strong == WHITE ? 7 : 0);
                bool bishop_dark = (s_bishops & bb::DARK_SQUARES_BB) != 0;
                bool promo_dark = (bb::square_bb(promo_sq) & bb::DARK_SQUARES_BB) != 0;
                if (bishop_dark != promo_dark && CHEB_DIST[pos.king_sq(weak)][promo_sq] <= 2) {
                    scale = std::min(scale, 8);
                }
            }
        } else if (strong_pawns == 1 && weak_pawns == 0 && phase == 4 && s_r == 1 && w_r == 1) {
            Square psq = bb::lsb(pos.pieces(strong, PAWN));
            Square promo_sq = make_square(file_of(psq), strong == WHITE ? 7 : 0);
            if (CHEB_DIST[pos.king_sq(weak)][promo_sq] <= 1) {
                scale = std::min(scale, 64);
            }
        } else if (strong_pawns == 1 && weak_pawns == 0 && phase >= 2 && strong_mat == weak_mat) {
            scale = std::min(scale, 100);
        }
    }

    // Also handle KBP wrong-colored rook-pawn when strong has 2+ pawns all on a-file or all on h-file
    if (strong_pawns >= 2 && weak_pawns == 0 && phase == 1 && s_bishops && !bb::more_than_one(s_bishops) &&
        !pos.has_non_pawn_material(weak)) {
        Bitboard sp = pos.pieces(strong, PAWN);
        bool only_a = !(sp & ~bb::FILE_A_BB);
        bool only_h = !(sp & ~bb::FILE_H_BB);
        if (only_a || only_h) {
            Square promo_sq = make_square(only_a ? 0 : 7, strong == WHITE ? 7 : 0);
            bool bishop_dark = (s_bishops & bb::DARK_SQUARES_BB) != 0;
            bool promo_dark = (bb::square_bb(promo_sq) & bb::DARK_SQUARES_BB) != 0;
            if (bishop_dark != promo_dark && CHEB_DIST[pos.king_sq(weak)][promo_sq] <= 2) {
                scale = std::min(scale, 8);
            }
        }
    }

    if (scale != 128) {
        eg = (eg * scale) / 128;
    }

    // Winning-endgame mop-up so won endgames checkmate cleanly instead of shuffling
    const bool weak_no_pieces = !pos.has_non_pawn_material(weak);
    if (weak_no_pieces && std::abs(eg) >= 250) {
        int full_mop = eval_mopup(pos, strong);
        int mopup = (std::abs(eg) >= 350)
            ? full_mop
            : (full_mop * (std::abs(eg) - 250)) / 100;
        if (strong == WHITE) eg += mopup;
        else eg -= mopup;
    } else if (phase <= 4 && std::abs(eg) >= 480) {
        int mopup = eval_mopup(pos, strong);
        if (strong == WHITE) eg += mopup;
        else eg -= mopup;
    }

    int final_score = (mg * mg_phase + eg * eg_phase) / MAX_PHASE;

    // Smooth 50-move rule dampening (1.0x at hmc=20, smoothly down toward 0.556x at hmc=100)
    int hmc = pos.halfmove_clock();
    if (hmc > 20 && std::abs(final_score) < SCORE_MATE_IN_MAX_PLY) {
        final_score = (final_score * (200 - std::min(hmc, 100))) / 180;
    }

    return pos.side_to_move() == WHITE ? final_score : -final_score;
}

} // namespace vijo
