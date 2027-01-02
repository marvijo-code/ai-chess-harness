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

// Texel-tuned v0.11.0 Eval v3 piece values (MG / EG), trained on 805k SEE-filtered quiet GM positions (905k raw)
constexpr int32_t PIECE_VALUE[PIECE_TYPE_NB] = {
    S(0, 0),
    S(96, 145),
    S(356, 379),
    S(360, 403),
    S(494, 631),
    S(1152, 1111),
    S(0, 0)
};

constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0};
constexpr int MAX_PHASE = 24;

// Texel-tuned v0.11.0 PSTs written rank 8 (top) to rank 1 (bottom) from White's perspective.
// White square s indexes [s ^ 56]; Black square s indexes [s].
constexpr int MG_PAWN_PST[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
     126,   63,   55,  108,  123,  132,   40,  -48,
     -22,   52,   -4,    0,   31,   79,   40,   -7,
     -29,  -16,  -31,   -5,   16,   27,   20,   23,
       6,  -19,   -6,   -4,   -9,    0,  -35,  -11,
     -13,  -31,  -23,   -6,  -12,   -4,    1,  -13,
       3,    4,   13,   45,   38,   34,   35,   -9,
       0,    0,    0,    0,    0,    0,    0,    0
};

constexpr int EG_PAWN_PST[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
     127,  164,  157,  105,  189,  123,  157,  194,
     118,   68,   82,   57,  135,   40,   87,   57,
      61,   23,   27,  -17,  -19,  -17,  -14,   -4,
      15,    5,    0,    3,   25,   -1,    8,    8,
      43,    9,    5,   -9,   18,   14,    1,   15,
      32,  -20,   -8,   41,   -2,   -4,  -18,   21,
       0,    0,    0,    0,    0,    0,    0,    0
};

constexpr int MG_KNIGHT_PST[64] = {
    -173,  -89,  -28,  -64,   77,  -80,   -8, -116,
     -67,  -44,   28,   33,   17,   49,   16,  -15,
     -39,   59,   -9,   32,   84,  169,   69,   62,
      12,   44,    8,   28,   32,   68,   15,   -2,
      28,  -18,    0,   25,   18,   27,   67,   30,
      -7,   17,    1,  -14,   17,    1,   28,  -62,
     -71,  -49,   24,    5,    7,  -25,  -34,  -26,
     -99,   18,  -46,  -63,   -3,   15,   19,  -36
};

constexpr int EG_KNIGHT_PST[64] = {
     -68,  -33,   20,  -33,   -5,   -3,  -47, -106,
      -3,   23,  -31,   20,  -11,  -30,  -40,  -43,
     -28,  -11,   10,   33,  -22,   30,  -30,  -20,
       8,    0,    0,   22,    9,   -4,   27,  -26,
     -43,  -23,   27,   -9,   12,  -15,    5,   38,
     -11,  -10,  -19,  -10,    7,  -14,   -2,  -33,
     -37,  -11,  -12,  -25,  -28,   -6,   -9,  -55,
     -30,  -41,    4,    9,  -35,  -45,  -57,  -61
};

constexpr int MG_BISHOP_PST[64] = {
     -41,    4,  -87,  -48,  -30,  -45,   32,    6,
      10,  -31,  -22,  -27,   15,   50,   -2,  -22,
      13,   95,   40,  -12,   25,   37,   70,  -15,
       0,  -13,   19,    6,   59,   41,   16,    8,
      33,   34,    3,   24,   13,   -1,   15,   50,
     -22,   17,   20,    0,  -18,   -9,   29,  -59,
       0,   -2,   -4,  -20,  -17,   29,   17,   17,
      50,   35,  -29,  -32,    3,   -8,  -41,   51
};

constexpr int EG_BISHOP_PST[64] = {
      -9,    0,    9,  -44,  -11,    2,   10,  -20,
     -23,   13,   24,    2,   -5,   11,  -13,   -2,
     -16,    5,  -30,  -21,  -63,   -2,  -24,    8,
      26,  -29,   11,   48,   -5,   17,    6,  -14,
     -70,    3,   12,   20,   22,   40,  -23,  -32,
       2,   49,   -1,   37,   44,  -24,  -56,  -44,
     -43,  -34,    1,   21,    5,   16,  -25,  -22,
      -8,    8,   11,  -12,   19,   21,   10,   23
};

constexpr int MG_ROOK_PST[64] = {
      10,   39,   24,   53,   75,    8,   33,   36,
      30,   12,   13,   46,   86,  105,    0,   73,
      29,    5,    5,   75,   40,   69,   71,   23,
     -32,  -31,    3,   -8,    6,   63,   -6,   12,
     -49,  -32,  -32,  -12,    0,  -20,   25,    1,
     -18,  -43,  -59,  -40,   37,  -27,  -10,  -26,
     -14,  -15,   -1,  -41,   19,   39,  -27,  -17,
     -20,  -30,  -26,   -3,   -7,   -9,   29,  -23
};

constexpr int EG_ROOK_PST[64] = {
     -24,   10,   -6,   14,   37,    4,    8,  -11,
     -16,  -22,   18,   20,  -35,    8,    6,   20,
      45,   56,   17,  -17,    2,  -44,  -26,  -18,
       2,   38,   18,   18,   12,    1,   29,    3,
      40,  -35,  -14,  -19,    6,    7,   12,   -4,
      -1,  -13,   -1,   16,  -17,    9,   39,  -19,
       7,  -23,   33,   15,  -35,  -11,   10,   32,
      13,   19,    7,  -27,  -21,  -14,   -2,   -4
};

constexpr int MG_QUEEN_PST[64] = {
     -23,   10,   13,   26,   40,   58,   53,   23,
      19,    0,   -3,  -31,  -27,   88,   39,   69,
      30,   -4,   35,  -42,   30,   44,   51,   49,
     -23,  -41,  -24,  -27,  -41,   -8,   11,   63,
       6,    6,  -23,  -17,  -44,    0,   30,   49,
      -4,    5,   31,    4,   10,   12,   36,  -30,
       2,   15,  -13,   -7,    2,   14,   -3,  -28,
     -51,  -45,   -8,   -6,  -33,  -54,  -18,  -32
};

constexpr int EG_QUEEN_PST[64] = {
      -2,   25,   20,   44,    4,   35,   12,   26,
      -7,   22,   36,   27,   57,   66,   35,    6,
       3,   10,   32,   58,   32,   13,   13,   17,
      17,   23,   49,   46,   72,   55,   72,   24,
       0,   30,    4,   74,   53,   -9,   33,   32,
       2,    5,   10,  -29,   -8,   -5,   11,  -29,
      -4,  -30,   -4,    7,    0,  -45,  -44,  -43,
     -49,  -22,  -23,  -15,   -5,  -51,  -10,  -38
};

constexpr int MG_KING_PST[64] = {
     -67,   25,   15,  -18,  -59,  -34,    2,   13,
      24,    3,  -17,  -14,   -9,    1,  -29,  -28,
      -8,   24,    9,  -17,  -27,    9,   24,  -17,
     -22,  -18,   -6,  -33,  -25,   -9,  -27,  -46,
     -67,  -31,  -30,  -41,  -13,  -53,  -24,  -61,
     -33,   -9,  -53,  -36,  -78,  -24,  -22,  -33,
      11,   46,  -27,  -22,   10,  -34,   -1,  -18,
     -23,   59,   69,  -59,  -11,   -5,    3,   -7
};

constexpr int EG_KING_PST[64] = {
     -90,  -23,  -19,  -27,  -14,   16,    7,  -18,
      16,   53,   42,   26,   19,   58,   49,   16,
      10,   30,   56,   53,   19,   58,   56,   31,
     -51,   32,   63,   53,   83,   63,   22,    0,
     -38,  -17,   43,   35,   30,   31,   15,  -42,
     -64,  -13,   21,   13,   22,   -4,    6,  -49,
     -14,  -31,   10,   -4,   -8,  -13,  -34,  -22,
     -61,  -56,  -23,  -19,  -49,  -13,  -46, -118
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

// Texel-tuned v0.11.0 Eval v3 pawn structure bonuses / penalties
constexpr int32_t DOUBLED_PAWN = S(-20, -8);
constexpr int32_t DOUBLED_ISOLATED_PAWN = S(6, -40);
constexpr int32_t ISOLATED_PAWN = S(-5, 2);
constexpr int32_t ISOLATED_SEMIOPEN = S(-10, -26);
constexpr int32_t BACKWARD_PAWN = S(-12, -7);
constexpr int32_t BACKWARD_SEMIOPEN = S(1, 22);
constexpr int32_t WEAK_UNOPPOSED_PAWN = S(-6, -10);

constexpr int32_t CONNECTED_PAWN[8] = {
    S(0, 0), S(4, 3), S(13, 13), S(9, -12), S(13, 20), S(69, 17), S(70, 41),
    S(0, 0)
};

constexpr int32_t PHALANX_PAWN[8] = {
    S(0, 0), S(-3, 5), S(15, -7), S(10, 11), S(33, 26), S(40, 10), S(53, 56),
    S(0, 0)
};

constexpr int32_t CANDIDATE_PASSED[8] = {
    S(0, 0), S(-15, -20), S(12, -19), S(-14, 1), S(-16, 17), S(-27, 14), S(0, 0),
    S(0, 0)
};

constexpr int32_t PASSED_RANK[8] = {
    S(0, 0), S(-35, 30), S(-29, 16), S(-1, 69), S(51, 106), S(105, 126), S(144, 168),
    S(0, 0)
};

constexpr int32_t PASSED_PROTECTED = S(6, 3);
constexpr int32_t PASSED_CONNECTED = S(-4, -1);
constexpr int32_t PASSED_NOT_BLOCKED = S(-15, -22);
constexpr int32_t PASSED_SAFE_ADVANCE = S(-2, 1);
constexpr int32_t PASSED_FREE_PATH = S(8, 0);
constexpr int32_t PASSED_SUPPORTED_STOP = S(8, 10);
constexpr int32_t PASSED_BLOCKADED = S(-14, -27);
constexpr int32_t PASSED_ROOK_BEHIND_OWN = S(-31, 48);
constexpr int32_t PASSED_ROOK_BEHIND_ENEMY = S(-25, -60);
constexpr int PASSED_KING_DIST_ENEMY_EG = 3;
constexpr int PASSED_KING_DIST_OWN_EG   = -2;
constexpr int32_t PASSED_OUTSIDE = S(-8, 9);
constexpr int32_t PASSED_CLEAR_PATH = S(2, 5);
constexpr int32_t PASSED_SAFE_PATH = S(-8, 14);
constexpr int32_t PASSED_BLOCKED_OWN = S(-1, -9);

constexpr int32_t KNIGHT_MOB[9] = {
    S(-45, -33), S(-1, -36), S(-3, 6), S(-5, 32), S(12, 19), S(14, 41), S(25, 38),
    S(32, 31), S(43, 34)
};

constexpr int32_t BISHOP_MOB[14] = {
    S(-35, -38), S(-19, -8), S(0, 11), S(2, 25), S(13, 22), S(14, 42), S(21, 30),
    S(14, 51), S(23, 49), S(15, 41), S(43, 25), S(66, 19), S(38, 36), S(40, -15)
};

constexpr int32_t ROOK_MOB[15] = {
    S(-27, -34), S(-15, -9), S(6, 2), S(10, -4), S(2, 19), S(15, 25), S(4, 33),
    S(20, 27), S(23, 33), S(46, 30), S(25, 46), S(12, 53), S(22, 60), S(45, 66),
    S(41, 58)
};

constexpr int32_t QUEEN_MOB[28] = {
    S(-16, -20), S(10, -12), S(5, -4), S(9, -21), S(4, -25), S(-4, -14), S(1, -4),
    S(-6, 16), S(-4, 36), S(-2, 26), S(7, 18), S(16, 32), S(19, 44), S(15, 50),
    S(14, 61), S(41, 33), S(28, 64), S(38, 67), S(43, 59), S(47, 58), S(52, 58),
    S(51, 72), S(30, 52), S(25, 42), S(43, 57), S(28, 44), S(33, 49), S(33, 45)
};

constexpr int32_t BISHOP_PAIR = S(35, 66);
constexpr int32_t BISHOP_OUTPOST = S(61, 18);
constexpr int32_t BISHOP_LONG_DIAG = S(4, 25);
constexpr int32_t BISHOP_TRAPPED = S(-118, -119);
constexpr int32_t ROOK_OPEN_FILE = S(23, 12);
constexpr int32_t ROOK_SEMIOPEN_FILE = S(5, -21);
constexpr int32_t ROOK_ON_SEVENTH = S(-11, 6);
constexpr int32_t ROOK_CONNECTED = S(-12, 1);
constexpr int32_t ROOK_TRAPPED = S(21, -8);
constexpr int32_t ROOK_ON_QUEEN_FILE = S(23, -1);
constexpr int32_t ROOK_ON_KING_FILE_OPEN = S(20, 0);
constexpr int32_t ROOK_DOUBLED_FILE = S(34, -19);
constexpr int32_t KNIGHT_OUTPOST = S(-14, 0);
constexpr int32_t KNIGHT_OUTPOST_CTR = S(46, 4);
constexpr int32_t MINOR_BEHIND_PAWN = S(15, -5);
constexpr int32_t KNIGHT_PAWN_ADJ = S(0, 0);
constexpr int32_t ROOK_PAWN_ADJ = S(-4, -15);
constexpr int32_t BAD_BISHOP_SAME_PAWN = S(7, -16);
constexpr int32_t BAD_BISHOP_BLOCKED_CTR = S(-7, -8);
constexpr int SPACE_WEIGHT_MG = 6;
constexpr int32_t TEMPO_BONUS = S(24, 22);

constexpr int32_t BISHOP_PAIR_OPEN = S(2, 2);
constexpr int KNIGHT_OUTPOST_UNSUP_MG = 11;
constexpr int BISHOP_OUTPOST_UNSUP_MG = 10;
constexpr int32_t KNIGHT_REACH_OUTPOST = S(21, 8);
constexpr int CASTLING_RIGHT_K_MG = 22;
constexpr int CASTLING_RIGHT_Q_MG = 5;
constexpr int32_t KING_PAWNLESS_FLANK = S(-8, -51);

constexpr int32_t THREAT_PAWN_KNIGHT = S(56, 37);
constexpr int32_t THREAT_PAWN_BISHOP = S(50, 36);
constexpr int32_t THREAT_PAWN_ROOK = S(68, 45);
constexpr int32_t THREAT_PAWN_QUEEN = S(54, 27);
constexpr int32_t THREAT_PAWN_PUSH = S(11, 38);
constexpr int32_t THREAT_MINOR_PAWN = S(1, 11);
constexpr int32_t THREAT_MINOR_KNIGHT = S(13, 18);
constexpr int32_t THREAT_MINOR_BISHOP = S(51, 7);
constexpr int32_t THREAT_MINOR_ROOK = S(31, 55);
constexpr int32_t THREAT_MINOR_QUEEN = S(47, 16);
constexpr int32_t THREAT_ROOK_PAWN = S(4, 22);
constexpr int32_t THREAT_ROOK_MINOR = S(29, 31);
constexpr int32_t THREAT_ROOK_QUEEN = S(45, 9);
constexpr int32_t THREAT_HANGING_PC = S(11, 1);
constexpr int32_t THREAT_HANGING_MULTI = S(20, 8);
constexpr int32_t THREAT_HANGING_PAWN = S(8, 29);
constexpr int32_t THREAT_WEAK_MINOR = S(18, 38);
constexpr int32_t THREAT_KING_ATTACK = S(26, 57);
constexpr int THREAT_RESTRICTED_MG = 4;
constexpr int THREAT_KNIGHT_ON_QUEEN_MG = 13;

constexpr int SHIELD_MISS_CTR_MG  = -2;
constexpr int SHIELD_MISS_SIDE_MG = 5;
constexpr int SHIELD_OPEN_FILE_MG = -11;
constexpr int SHIELD_DIST_1_MG    = 26;
constexpr int SHIELD_DIST_2_MG    = 20;
constexpr int SHIELD_DIST_3_MG    = 16;
constexpr int SHIELD_DIST_FAR_MG  = 14;
constexpr int STORM_RANK_2_MG     = -25;
constexpr int STORM_RANK_3_MG     = -20;
constexpr int STORM_RANK_4_MG     = -13;
constexpr int STORM_BLOCKED_2_MG  = -25;
constexpr int STORM_BLOCKED_3_MG  = -6;
constexpr int STORM_BLOCKED_4_MG  = 0;

constexpr int KS_W_KNIGHT         = 9;
constexpr int KS_W_BISHOP         = 7;
constexpr int KS_W_ROOK           = 4;
constexpr int KS_W_QUEEN          = 7;
constexpr int KS_W_OPEN_NEAR      = 4;
constexpr int KS_W_SEMI_NEAR      = 7;
constexpr int KS_W_N_CHK          = 24;
constexpr int KS_W_B_CHK          = 16;
constexpr int KS_W_R_CHK          = 22;
constexpr int KS_W_Q_CHK          = 22;
constexpr int KS_W_Q_CONTACT      = 0;
constexpr int KS_W_R_CONTACT      = 5;
constexpr int KS_W_WEAK_SQ        = 4;
constexpr int KS_W_DEFENDER       = -4;
constexpr int KS_W_NO_QUEEN       = 0;
constexpr int KS_W_UNSAFE_CHK     = 5;
constexpr int KS_W_FLANK_ATT      = 2;
constexpr int KS_W_BASE           = -14;

constexpr int INIT_BOTH_FLANKS_EG = 32;
constexpr int INIT_PAWN_BONUS_EG  = 3;
constexpr int INIT_PAWN_EG_BONUS  = 0;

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
constexpr Bitboard WHITE_HALF_BB =
    0x00000000FFFFFFFFULL;
constexpr Bitboard BLACK_HALF_BB =
    0xFFFFFFFF00000000ULL;
constexpr Bitboard KING_FLANK_FILES[8] = {
    0x0707070707070707ULL,
    0x0707070707070707ULL,
    0x0E0E0E0E0E0E0E0EULL,
    0x1C1C1C1C1C1C1C1CULL,
    0x3838383838383838ULL,
    0x7070707070707070ULL,
    0xE0E0E0E0E0E0E0E0ULL,
    0xE0E0E0E0E0E0E0E0ULL
};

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

    int total_pawns = bb::popcount(all_pawns);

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

        // Enemy pawn attack span for reachable outposts
        Bitboard e_span = pawn_att[them];
        if (c == WHITE) {
            e_span |= (e_span >> 8);
            e_span |= (e_span >> 16);
            e_span |= (e_span >> 32);
        } else {
            e_span |= (e_span << 8);
            e_span |= (e_span << 16);
            e_span |= (e_span << 32);
        }
        Bitboard outpost_ranks = (c == WHITE)
            ? (bb::RANK_BB[3] | bb::RANK_BB[4] | bb::RANK_BB[5])
            : (bb::RANK_BB[4] | bb::RANK_BB[3] | bb::RANK_BB[2]);
        Bitboard reach_outpost_sqs = outpost_ranks & ~e_span & pawn_att[c] & ~pos.pieces(c);

        int32_t c_score = 0;

        // Castling rights and king pawnless flank
        uint8_t own_castle = pos.castling_rights() & (c == WHITE ? (WK_CASTLE | WQ_CASTLE) : (BK_CASTLE | BQ_CASTLE));
        if (own_castle & (c == WHITE ? WK_CASTLE : BK_CASTLE)) c_score += S(CASTLING_RIGHT_K_MG, 0);
        if (own_castle & (c == WHITE ? WQ_CASTLE : BQ_CASTLE)) c_score += S(CASTLING_RIGHT_Q_MG, 0);
        if (!(all_pawns & KING_FLANK_FILES[file_of(own_ksq)])) c_score += KING_PAWNLESS_FLANK;

        // Bishop pair + open-board bishop-pair scaling
        Bitboard bishops = pos.pieces(c, BISHOP);
        if (bb::popcount(bishops) >= 2) {
            c_score += BISHOP_PAIR;
            c_score += scale_s(BISHOP_PAIR_OPEN, 10 - total_pawns);
        }

        // Knights: mobility + outposts (supported/unsupported/reachable) + pawn scaling + shelter + king attacks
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
            if (rr >= 3 && rr <= 5 && !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                if (pawn_att[c] & sq_bb) {
                    c_score += KNIGHT_OUTPOST;
                    int f = file_of(sq);
                    if (f >= 2 && f <= 5) c_score += KNIGHT_OUTPOST_CTR;
                } else {
                    c_score += S(KNIGHT_OUTPOST_UNSUP_MG, 0);
                }
            } else if (att & reach_outpost_sqs) {
                c_score += KNIGHT_REACH_OUTPOST;
            }
        }

        // Bishops: mobility + bad bishop + trapped + outpost + long diag + king attacks/defense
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

            // Bishop outpost (supported or unsupported)
            int rr = relative_rank(c, sq);
            if (rr >= 3 && rr <= 5 && !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                if (pawn_att[c] & sq_bb) {
                    c_score += BISHOP_OUTPOST;
                } else {
                    c_score += S(BISHOP_OUTPOST_UNSUP_MG, 0);
                }
            }
        }

        // Rooks: mobility + open/semi-open + x-ray + doubled + 7th + connected + trapped + pawn scaling
        Bitboard rook_occ = occ ^ pos.pieces(c, ROOK, QUEEN);
        Bitboard all_own_rooks = pos.pieces(c, ROOK);
        Bitboard rooks = all_own_rooks;
        int enemy_kf = file_of(enemy_ksq);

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
                ++queen_in_ring[c];
                attack_units[c] += KS_W_QUEEN;
            }
        }

        // King pawn shield + pawn storm (also records open-file danger for king safety)
        c_score += eval_king_shield(pos, c, shield_danger[c]);

        if (c == WHITE) score += c_score;
        else score -= c_score;
    }

    // 4. Threats (v3 matrix), Passed Pawns (with attack maps), and Space
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        Bitboard own_pawns = pos.pieces(c, PAWN);
        Square own_ksq = pos.king_sq(c);
        Square enemy_ksq = pos.king_sq(them);
        int32_t c_score = 0;

        // 4a. Threats v3
        Bitboard enemy_knights = pos.pieces(them, KNIGHT);
        Bitboard enemy_bishops = pos.pieces(them, BISHOP);
        Bitboard enemy_minors = enemy_knights | enemy_bishops;
        Bitboard enemy_rooks = pos.pieces(them, ROOK);
        Bitboard enemy_queens = pos.pieces(them, QUEEN);
        Bitboard enemy_non_pawns = enemy_minors | enemy_rooks | enemy_queens;
        Bitboard enemy_pawns_t = pos.pieces(them, PAWN);

        if (Bitboard b = pawn_att[c] & enemy_knights) c_score += THREAT_PAWN_KNIGHT * bb::popcount(b);
        if (Bitboard b = pawn_att[c] & enemy_bishops) c_score += THREAT_PAWN_BISHOP * bb::popcount(b);
        if (Bitboard b = pawn_att[c] & enemy_rooks)   c_score += THREAT_PAWN_ROOK   * bb::popcount(b);
        if (Bitboard b = pawn_att[c] & enemy_queens)  c_score += THREAT_PAWN_QUEEN  * bb::popcount(b);

        // Safe single/double pawn push threats
        Bitboard push1 = (c == WHITE) ? ((own_pawns << 8) & ~occ) : ((own_pawns >> 8) & ~occ);
        Bitboard push2 = (c == WHITE) ? (((push1 & bb::RANK_BB[2]) << 8) & ~occ)
                                      : (((push1 & bb::RANK_BB[5]) >> 8) & ~occ);
        Bitboard safe_push = (push1 | push2) & ~pawn_att[them] & (~all_att[them] | all_att[c]);
        if (safe_push) {
            Bitboard push_threats = bb::pawn_attacks_bb(c, safe_push) & enemy_non_pawns & ~pawn_att[c];
            if (push_threats) c_score += THREAT_PAWN_PUSH * bb::popcount(push_threats);
        }

        Bitboard strongly_prot = pawn_att[them] | (att_by2[them] & ~att_by2[c]);
        Bitboard weak_enemy = pos.pieces(them) & ~strongly_prot & all_att[c];
        Bitboard defended_non_pawns = enemy_non_pawns & strongly_prot;
        Bitboard minor_targets = defended_non_pawns | weak_enemy;

        if (Bitboard b = minor_att[c] & weak_enemy & enemy_pawns_t)    c_score += THREAT_MINOR_PAWN   * bb::popcount(b);
        if (Bitboard b = minor_att[c] & minor_targets & enemy_knights) c_score += THREAT_MINOR_KNIGHT * bb::popcount(b);
        if (Bitboard b = minor_att[c] & minor_targets & enemy_bishops) c_score += THREAT_MINOR_BISHOP * bb::popcount(b);
        if (Bitboard b = minor_att[c] & enemy_rooks)  c_score += THREAT_MINOR_ROOK  * bb::popcount(b);
        if (Bitboard b = minor_att[c] & enemy_queens) c_score += THREAT_MINOR_QUEEN * bb::popcount(b);
        if (Bitboard b = rook_att[c] & weak_enemy & enemy_pawns_t)     c_score += THREAT_ROOK_PAWN    * bb::popcount(b);
        if (Bitboard b = rook_att[c] & weak_enemy & enemy_minors)      c_score += THREAT_ROOK_MINOR   * bb::popcount(b);
        if (Bitboard b = rook_att[c] & enemy_queens)  c_score += THREAT_ROOK_QUEEN  * bb::popcount(b);

        Bitboard hanging_pieces = enemy_non_pawns & all_att[c] & ~all_att[them];
        if (hanging_pieces) {
            c_score += THREAT_HANGING_PC * bb::popcount(hanging_pieces);
            if (bb::more_than_one(hanging_pieces)) c_score += THREAT_HANGING_MULTI;
        }
        Bitboard weakly_defended = ~pawn_att[them] & (~all_att[them] | (att_by2[c] & ~att_by2[them]));
        Bitboard weak_minors = enemy_minors & (minor_att[c] | rook_att[c]) & weakly_defended & ~hanging_pieces;
        if (weak_minors) {
            c_score += THREAT_WEAK_MINOR * bb::popcount(weak_minors);
        }
        Bitboard hanging_pawns = enemy_pawns_t & (minor_att[c] | rook_att[c] | queen_att[c]) & ~all_att[them];
        if (hanging_pawns) {
            c_score += THREAT_HANGING_PAWN * bb::popcount(hanging_pawns);
        }
        Bitboard king_threats = king_att[c] & (enemy_non_pawns | enemy_pawns_t) & ~all_att[them];
        if (king_threats) {
            c_score += THREAT_KING_ATTACK * bb::popcount(king_threats);
        }
        Bitboard restricted = all_att[c] & all_att[them] & ~strongly_prot;
        if (restricted) {
            c_score += S(THREAT_RESTRICTED_MG * bb::popcount(restricted), 0);
        }
        if (enemy_queens && !bb::more_than_one(enemy_queens)) {
            Square eqsq = bb::lsb(enemy_queens);
            Bitboard safe_q = ~pos.pieces(c) & ~pawn_att[them] & (~all_att[them] | (att_by2[c] & ~att_by2[them]));
            if (Bitboard kq = bb::KNIGHT_ATTACKS[eqsq] & knight_att[c] & safe_q) {
                c_score += S(THREAT_KNIGHT_ON_QUEEN_MG * bb::popcount(kq), 0);
            }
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
                if (!(forward & occ)) {
                    c_score += scale_s(PASSED_CLEAR_PATH, rr);
                }
                if (!(all_att[them] & stop_bb)) {
                    c_score += scale_s(PASSED_SAFE_ADVANCE, rr); // Safe advance square
                    if (!(forward & pos.pieces(them))) {
                        c_score += scale_s(PASSED_FREE_PATH, rr); // Completely free path
                    }
                    if (!(forward & all_att[them])) {
                        c_score += scale_s(PASSED_SAFE_PATH, rr); // Uncontested promotion path
                    }
                }
                if (all_att[c] & stop_bb) {
                    c_score += scale_s(PASSED_SUPPORTED_STOP, rr); // Supported stop square
                }
            } else if (pos.pieces(them) & stop_bb) {
                c_score += scale_s(PASSED_BLOCKADED, rr); // Blockaded by enemy piece
            } else {
                c_score += scale_s(PASSED_BLOCKED_OWN, rr); // Blocked by own piece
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

    // 5. Non-linear Quadratic King Safety Danger v3 (safe/unsafe checks, flank attacks, pinners, shield danger)
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color attacker = static_cast<Color>(ci);
        Color defender = ~attacker;
        if (attack_count[attacker] >= 2 || (pos.pieces(attacker, QUEEN) && queen_in_ring[attacker] > 0)) {
            Square def_ksq = pos.king_sq(defender);
            Bitboard weak_sq = all_att[attacker] & ~att_by2[defender] &
                               (~all_att[defender] | queen_att[defender] | king_att[defender]);
            Bitboard safe = ~pos.pieces(attacker) & (~all_att[defender] | (weak_sq & att_by2[attacker]));
            Bitboard unsafe_chk_mask = ~pos.pieces(attacker) & ~safe;

            Bitboard occ_no_q = occ ^ pos.pieces(attacker, QUEEN);
            Bitboard rook_chk = bb::rook_attacks(def_ksq, occ_no_q);
            Bitboard bishop_chk = bb::bishop_attacks(def_ksq, occ_no_q);
            Bitboard knight_chk = bb::KNIGHT_ATTACKS[def_ksq];
            Bitboard undefended_adj = king_att[defender] & ~att_by2[defender] & ~pos.pieces(attacker);
            Bitboard q_contact = queen_att[attacker] & undefended_adj & att_by2[attacker];
            Bitboard r_contact = rook_att[attacker] & rook_chk & undefended_adj & att_by2[attacker];

            int unsafe_chks = 0;
            if (knight_att[attacker] & knight_chk & unsafe_chk_mask) ++unsafe_chks;
            if (bishop_att[attacker] & bishop_chk & unsafe_chk_mask) ++unsafe_chks;
            if (rook_att[attacker]   & rook_chk   & unsafe_chk_mask) ++unsafe_chks;
            if (queen_att[attacker]  & (rook_chk | bishop_chk) & unsafe_chk_mask) ++unsafe_chks;

            Bitboard def_flank = KING_FLANK_FILES[file_of(def_ksq)] &
                                 (defender == WHITE ? WHITE_HALF_BB : BLACK_HALF_BB);

            int units = attack_units[attacker] + KS_W_BASE;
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
            units += unsafe_chks * KS_W_UNSAFE_CHK;
            units += bb::popcount(all_att[attacker] & def_flank) * KS_W_FLANK_ATT;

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

    // Initiative: pawns on both flanks + complexity help the stronger side convert in endgames
    if (std::abs(eg) >= 35) {
        int init_bonus = 0;
        if ((all_pawns & QUEENSIDE_BB) && (all_pawns & KINGSIDE_BB)) init_bonus += INIT_BOTH_FLANKS_EG;
        init_bonus += total_pawns * INIT_PAWN_BONUS_EG;
        if (mg_phase == 0) init_bonus += INIT_PAWN_EG_BONUS;
        eg += (strong == WHITE) ? init_bonus : -init_bonus;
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
