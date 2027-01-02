// Native C++20 Texel Tuner for uci-vijo-neo v0.12.0 Eval v4 (4-Bucket King-Relative PSQT, 1:1 parity with src/eval.cpp)
//
// Usage:
//   texel_tune --epd /tmp/vijo-v0120-epd/texel_gm_v0120.epd --out-inc /tmp/vijo-v0120-epd/eval_weights.inc --out-json /tmp/vijo-v0120-epd/summary.json --epochs 120 --threads 2
//   texel_tune --epd /tmp/vijo-v0120-epd/texel_gm_v0120.epd --verify-parity 2000 --weights-raw /tmp/vijo-v0120-epd/weights.txt

#include "../src/bitboard.hpp"
#include "../src/eval.hpp"
#include "../src/movegen.hpp"
#include "../src/position.hpp"
#include "../src/types.hpp"
#include "../src/zobrist.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace vijo;

namespace {

constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0};
constexpr int MAX_PHASE = 24;

constexpr Bitboard CENTER_SQUARES_BB =
    (1ULL << SQ_D4) | (1ULL << SQ_E4) | (1ULL << SQ_D5) | (1ULL << SQ_E5);
constexpr Bitboard CENTER_FILES_BB =
    (0x0101010101010101ULL << 2) | (0x0101010101010101ULL << 3) |
    (0x0101010101010101ULL << 4) | (0x0101010101010101ULL << 5);
constexpr Bitboard WHITE_SPACE_MASK = CENTER_FILES_BB & (0x00000000FFFFFF00ULL);
constexpr Bitboard BLACK_SPACE_MASK = CENTER_FILES_BB & (0x00FFFFFF00000000ULL);
constexpr Bitboard QUEENSIDE_BB = 0x0F0F0F0F0F0F0F0FULL;
constexpr Bitboard KINGSIDE_BB = 0xF0F0F0F0F0F0F0F0ULL;
constexpr Bitboard WHITE_HALF_BB = 0x00000000FFFFFFFFULL;
constexpr Bitboard BLACK_HALF_BB = 0xFFFFFFFF00000000ULL;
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

// Parameter layout for tapered (MG, EG) linear terms
enum TaperedOffset : int {
    P_MAT_BASE = 0,               // 5 (PAWN=0 .. QUEEN=4)
    P_PST_PAWN = P_MAT_BASE + 5,  // 64
    P_PST_KNIGHT = P_PST_PAWN + 64,
    P_PST_BISHOP = P_PST_KNIGHT + 64,
    P_PST_ROOK = P_PST_BISHOP + 64,
    P_PST_QUEEN = P_PST_ROOK + 64,
    P_PST_KING = P_PST_QUEEN + 64,

    // Pawn structure
    P_DOUBLED_PAWN = P_PST_KING + 64,
    P_DOUBLED_ISOLATED_PAWN,
    P_ISOLATED_PAWN,
    P_ISOLATED_SEMIOPEN,
    P_BACKWARD_PAWN,
    P_BACKWARD_SEMIOPEN,
    P_WEAK_UNOPPOSED_PAWN,
    P_CONNECTED_PAWN,                  // 8
    P_PHALANX_PAWN = P_CONNECTED_PAWN + 8, // 8
    P_CANDIDATE_PASSED = P_PHALANX_PAWN + 8, // 8

    // Passed pawns
    P_PASSED_RANK = P_CANDIDATE_PASSED + 8, // 8
    P_PASSED_PROTECTED = P_PASSED_RANK + 8,
    P_PASSED_CONNECTED,
    P_PASSED_NOT_BLOCKED,
    P_PASSED_SAFE_ADVANCE,
    P_PASSED_FREE_PATH,
    P_PASSED_SUPPORTED_STOP,
    P_PASSED_BLOCKADED,
    P_PASSED_ROOK_BEHIND_OWN,
    P_PASSED_ROOK_BEHIND_ENEMY,
    P_PASSED_KING_DIST_ENEMY,
    P_PASSED_KING_DIST_OWN,
    P_PASSED_OUTSIDE,
    P_PASSED_CLEAR_PATH,
    P_PASSED_SAFE_PATH,
    P_PASSED_BLOCKED_OWN,

    // Mobility
    P_KNIGHT_MOB,                 // 9
    P_BISHOP_MOB = P_KNIGHT_MOB + 9, // 14
    P_ROOK_MOB = P_BISHOP_MOB + 14,  // 15
    P_QUEEN_MOB = P_ROOK_MOB + 15,   // 28

    // Structural & activity
    P_BISHOP_PAIR = P_QUEEN_MOB + 28,
    P_BISHOP_OUTPOST,
    P_BISHOP_LONG_DIAG,
    P_BISHOP_TRAPPED,
    P_ROOK_OPEN_FILE,
    P_ROOK_SEMIOPEN_FILE,
    P_ROOK_ON_SEVENTH,
    P_ROOK_CONNECTED,
    P_ROOK_TRAPPED,
    P_ROOK_ON_QUEEN_FILE,
    P_ROOK_ON_KING_FILE_OPEN,
    P_ROOK_DOUBLED_FILE,
    P_KNIGHT_OUTPOST,
    P_KNIGHT_OUTPOST_CTR,
    P_MINOR_BEHIND_PAWN,
    P_KNIGHT_PAWN_ADJ,
    P_ROOK_PAWN_ADJ,
    P_BAD_BISHOP_SAME_PAWN,
    P_BAD_BISHOP_BLOCKED_CTR,
    P_SPACE_BONUS,
    P_TEMPO_BONUS,

    // Eval v3 fast zero-magic-lookup positional, imbalance & king-coord terms
    P_BISHOP_PAIR_OPEN,
    P_KNIGHT_OUTPOST_UNSUP,
    P_BISHOP_OUTPOST_UNSUP,
    P_KNIGHT_REACH_OUTPOST,
    P_CASTLING_RIGHT_K,
    P_CASTLING_RIGHT_Q,
    P_KING_PAWNLESS_FLANK,

    // Threats (Eval v3 piece-specific threat matrix + knight-on-queen)
    P_THREAT_PAWN_KNIGHT,
    P_THREAT_PAWN_BISHOP,
    P_THREAT_PAWN_ROOK,
    P_THREAT_PAWN_QUEEN,
    P_THREAT_PAWN_PUSH,
    P_THREAT_MINOR_PAWN,
    P_THREAT_MINOR_KNIGHT,
    P_THREAT_MINOR_BISHOP,
    P_THREAT_MINOR_ROOK,
    P_THREAT_MINOR_QUEEN,
    P_THREAT_ROOK_PAWN,
    P_THREAT_ROOK_MINOR,
    P_THREAT_ROOK_QUEEN,
    P_THREAT_HANGING_PC,
    P_THREAT_HANGING_MULTI,
    P_THREAT_HANGING_PAWN,
    P_THREAT_WEAK_MINOR,
    P_THREAT_KING_ATTACK,
    P_THREAT_RESTRICTED,
    P_THREAT_KNIGHT_ON_QUEEN,

    // King pawn shield & storm (MG only)
    P_SHIELD_MISS_CTR,
    P_SHIELD_MISS_SIDE,
    P_SHIELD_OPEN_FILE,
    P_SHIELD_DIST_1,
    P_SHIELD_DIST_2,
    P_SHIELD_DIST_3,
    P_SHIELD_DIST_FAR,
    P_STORM_RANK_2,
    P_STORM_RANK_3,
    P_STORM_RANK_4,
    P_STORM_BLOCKED_2,
    P_STORM_BLOCKED_3,
    P_STORM_BLOCKED_4,

    // Horizontal-mirrored 4-bucket own-king PSQT deltas (PAWN..QUEEN: 4 * 5 * 64 = 1280)
    P_KB_DELTA_BASE,
    NUM_TAPERED = P_KB_DELTA_BASE + 4 * 5 * 64
};

constexpr int NUM_KING_BUCKETS = 4;

inline int king_bucket(Color c, Square ksq) {
    int kr = relative_rank(c, ksq);
    if (kr <= 1) {
        int kf = file_of(ksq);
        int mf = (kf < 4) ? (kf ^ 7) : kf;
        return (mf >= 6) ? 0 : 1;
    }
    return (kr <= 3) ? 2 : 3;
}

inline int kb_sq_idx(Color c, Square ksq, Square sq) {
    int flip = (file_of(ksq) < 4) ? 7 : 0;
    int rel_flip = ((c == WHITE) ? 56 : 0) ^ flip;
    return static_cast<int>(sq) ^ rel_flip;
}

inline int kb_delta_param(int bucket, int pt_i, int idx) {
    return P_KB_DELTA_BASE + (bucket * 5 + pt_i) * 64 + idx;
}

enum KsParam : int {
    KS_KNIGHT = 0,
    KS_BISHOP,
    KS_ROOK,
    KS_QUEEN,
    KS_OPEN_NEAR,
    KS_SEMI_NEAR,
    KS_N_CHK,
    KS_B_CHK,
    KS_R_CHK,
    KS_Q_CHK,
    KS_Q_CONTACT,
    KS_R_CONTACT,
    KS_WEAK_SQ,
    KS_DEFENDER,
    KS_NO_QUEEN,
    KS_UNSAFE_CHK,
    KS_FLANK_ATT,
    KS_BASE,
    NUM_KS
};

enum InitParam : int {
    INIT_BOTH_FLANKS = 0,
    INIT_PAWN_BONUS,
    INIT_PAWN_EG,
    NUM_INIT
};

constexpr int TOTAL_PARAMS = NUM_TAPERED * 2 + NUM_KS + NUM_INIT;

inline int mg_idx(int p) { return p * 2; }
inline int eg_idx(int p) { return p * 2 + 1; }
inline int ks_idx(int k) { return NUM_TAPERED * 2 + k; }
inline int init_idx(int i) { return NUM_TAPERED * 2 + NUM_KS + i; }

// v0.11.0 initial weights (exact copy of v0.11.0 eval.cpp; new v0.12.0 delta_kb terms start at 0)
void init_v0110_weights(std::vector<double>& w, std::vector<uint8_t>& frozen) {
    w.assign(TOTAL_PARAMS, 0.0);
    frozen.assign(TOTAL_PARAMS, 0);

    auto set_p = [&](int p, double mg, double eg, bool freeze_mg = false, bool freeze_eg = false) {
        w[mg_idx(p)] = mg;
        w[eg_idx(p)] = eg;
        if (freeze_mg) frozen[mg_idx(p)] = 1;
        if (freeze_eg) frozen[eg_idx(p)] = 1;
    };

    // Material (v0.11.0 exact)
    set_p(P_MAT_BASE + 0, 96, 145);
    set_p(P_MAT_BASE + 1, 356, 379);
    set_p(P_MAT_BASE + 2, 360, 403);
    set_p(P_MAT_BASE + 3, 494, 631);
    set_p(P_MAT_BASE + 4, 1152, 1111);

    static constexpr int MG_PAWN[64] = {
           0,    0,    0,    0,    0,    0,    0,    0,
         126,   63,   55,  108,  123,  132,   40,  -48,
         -22,   52,   -4,    0,   31,   79,   40,   -7,
         -29,  -16,  -31,   -5,   16,   27,   20,   23,
           6,  -19,   -6,   -4,   -9,    0,  -35,  -11,
         -13,  -31,  -23,   -6,  -12,   -4,    1,  -13,
           3,    4,   13,   45,   38,   34,   35,   -9,
           0,    0,    0,    0,    0,    0,    0,    0
    };
    static constexpr int EG_PAWN[64] = {
           0,    0,    0,    0,    0,    0,    0,    0,
         127,  164,  157,  105,  189,  123,  157,  194,
         118,   68,   82,   57,  135,   40,   87,   57,
          61,   23,   27,  -17,  -19,  -17,  -14,   -4,
          15,    5,    0,    3,   25,   -1,    8,    8,
          43,    9,    5,   -9,   18,   14,    1,   15,
          32,  -20,   -8,   41,   -2,   -4,  -18,   21,
           0,    0,    0,    0,    0,    0,    0,    0
    };
    static constexpr int MG_KNIGHT[64] = {
        -173,  -89,  -28,  -64,   77,  -80,   -8, -116,
         -67,  -44,   28,   33,   17,   49,   16,  -15,
         -39,   59,   -9,   32,   84,  169,   69,   62,
          12,   44,    8,   28,   32,   68,   15,   -2,
          28,  -18,    0,   25,   18,   27,   67,   30,
          -7,   17,    1,  -14,   17,    1,   28,  -62,
         -71,  -49,   24,    5,    7,  -25,  -34,  -26,
         -99,   18,  -46,  -63,   -3,   15,   19,  -36
    };
    static constexpr int EG_KNIGHT[64] = {
         -68,  -33,   20,  -33,   -5,   -3,  -47, -106,
          -3,   23,  -31,   20,  -11,  -30,  -40,  -43,
         -28,  -11,   10,   33,  -22,   30,  -30,  -20,
           8,    0,    0,   22,    9,   -4,   27,  -26,
         -43,  -23,   27,   -9,   12,  -15,    5,   38,
         -11,  -10,  -19,  -10,    7,  -14,   -2,  -33,
         -37,  -11,  -12,  -25,  -28,   -6,   -9,  -55,
         -30,  -41,    4,    9,  -35,  -45,  -57,  -61
    };
    static constexpr int MG_BISHOP[64] = {
         -41,    4,  -87,  -48,  -30,  -45,   32,    6,
          10,  -31,  -22,  -27,   15,   50,   -2,  -22,
          13,   95,   40,  -12,   25,   37,   70,  -15,
           0,  -13,   19,    6,   59,   41,   16,    8,
          33,   34,    3,   24,   13,   -1,   15,   50,
         -22,   17,   20,    0,  -18,   -9,   29,  -59,
           0,   -2,   -4,  -20,  -17,   29,   17,   17,
          50,   35,  -29,  -32,    3,   -8,  -41,   51
    };
    static constexpr int EG_BISHOP[64] = {
          -9,    0,    9,  -44,  -11,    2,   10,  -20,
         -23,   13,   24,    2,   -5,   11,  -13,   -2,
         -16,    5,  -30,  -21,  -63,   -2,  -24,    8,
          26,  -29,   11,   48,   -5,   17,    6,  -14,
         -70,    3,   12,   20,   22,   40,  -23,  -32,
           2,   49,   -1,   37,   44,  -24,  -56,  -44,
         -43,  -34,    1,   21,    5,   16,  -25,  -22,
          -8,    8,   11,  -12,   19,   21,   10,   23
    };
    static constexpr int MG_ROOK[64] = {
          10,   39,   24,   53,   75,    8,   33,   36,
          30,   12,   13,   46,   86,  105,    0,   73,
          29,    5,    5,   75,   40,   69,   71,   23,
         -32,  -31,    3,   -8,    6,   63,   -6,   12,
         -49,  -32,  -32,  -12,    0,  -20,   25,    1,
         -18,  -43,  -59,  -40,   37,  -27,  -10,  -26,
         -14,  -15,   -1,  -41,   19,   39,  -27,  -17,
         -20,  -30,  -26,   -3,   -7,   -9,   29,  -23
    };
    static constexpr int EG_ROOK[64] = {
         -24,   10,   -6,   14,   37,    4,    8,  -11,
         -16,  -22,   18,   20,  -35,    8,    6,   20,
          45,   56,   17,  -17,    2,  -44,  -26,  -18,
           2,   38,   18,   18,   12,    1,   29,    3,
          40,  -35,  -14,  -19,    6,    7,   12,   -4,
          -1,  -13,   -1,   16,  -17,    9,   39,  -19,
           7,  -23,   33,   15,  -35,  -11,   10,   32,
          13,   19,    7,  -27,  -21,  -14,   -2,   -4
    };
    static constexpr int MG_QUEEN[64] = {
         -23,   10,   13,   26,   40,   58,   53,   23,
          19,    0,   -3,  -31,  -27,   88,   39,   69,
          30,   -4,   35,  -42,   30,   44,   51,   49,
         -23,  -41,  -24,  -27,  -41,   -8,   11,   63,
           6,    6,  -23,  -17,  -44,    0,   30,   49,
          -4,    5,   31,    4,   10,   12,   36,  -30,
           2,   15,  -13,   -7,    2,   14,   -3,  -28,
         -51,  -45,   -8,   -6,  -33,  -54,  -18,  -32
    };
    static constexpr int EG_QUEEN[64] = {
          -2,   25,   20,   44,    4,   35,   12,   26,
          -7,   22,   36,   27,   57,   66,   35,    6,
           3,   10,   32,   58,   32,   13,   13,   17,
          17,   23,   49,   46,   72,   55,   72,   24,
           0,   30,    4,   74,   53,   -9,   33,   32,
           2,    5,   10,  -29,   -8,   -5,   11,  -29,
          -4,  -30,   -4,    7,    0,  -45,  -44,  -43,
         -49,  -22,  -23,  -15,   -5,  -51,  -10,  -38
    };
    static constexpr int MG_KING[64] = {
         -67,   25,   15,  -18,  -59,  -34,    2,   13,
          24,    3,  -17,  -14,   -9,    1,  -29,  -28,
          -8,   24,    9,  -17,  -27,    9,   24,  -17,
         -22,  -18,   -6,  -33,  -25,   -9,  -27,  -46,
         -67,  -31,  -30,  -41,  -13,  -53,  -24,  -61,
         -33,   -9,  -53,  -36,  -78,  -24,  -22,  -33,
          11,   46,  -27,  -22,   10,  -34,   -1,  -18,
         -23,   59,   69,  -59,  -11,   -5,    3,   -7
    };
    static constexpr int EG_KING[64] = {
         -90,  -23,  -19,  -27,  -14,   16,    7,  -18,
          16,   53,   42,   26,   19,   58,   49,   16,
          10,   30,   56,   53,   19,   58,   56,   31,
         -51,   32,   63,   53,   83,   63,   22,    0,
         -38,  -17,   43,   35,   30,   31,   15,  -42,
         -64,  -13,   21,   13,   22,   -4,    6,  -49,
         -14,  -31,   10,   -4,   -8,  -13,  -34,  -22,
         -61,  -56,  -23,  -19,  -49,  -13,  -46, -118
    };

    for (int i = 0; i < 64; ++i) {
        bool pawn_edge = (i < 8 || i >= 56);
        set_p(P_PST_PAWN + i, MG_PAWN[i], EG_PAWN[i], pawn_edge, pawn_edge);
        set_p(P_PST_KNIGHT + i, MG_KNIGHT[i], EG_KNIGHT[i]);
        set_p(P_PST_BISHOP + i, MG_BISHOP[i], EG_BISHOP[i]);
        set_p(P_PST_ROOK + i, MG_ROOK[i], EG_ROOK[i]);
        set_p(P_PST_QUEEN + i, MG_QUEEN[i], EG_QUEEN[i]);
        bool king_unused = ((i & 7) < 4);
        set_p(P_PST_KING + i, king_unused ? 0 : MG_KING[i], king_unused ? 0 : EG_KING[i], king_unused, king_unused);
    }
    for (int b = 0; b < NUM_KING_BUCKETS; ++b) {
        for (int i = 0; i < 64; ++i) {
            bool pawn_edge = (i < 8 || i >= 56);
            set_p(kb_delta_param(b, 0, i), 0.0, 0.0, pawn_edge, pawn_edge);
            for (int pt_i = 1; pt_i < 5; ++pt_i) {
                set_p(kb_delta_param(b, pt_i, i), 0.0, 0.0);
            }
        }
    }

    // Pawn structure (v0.11.0 exact)
    set_p(P_DOUBLED_PAWN, -20, -8);
    set_p(P_DOUBLED_ISOLATED_PAWN, 6, -40);
    set_p(P_ISOLATED_PAWN, -5, 2);
    set_p(P_ISOLATED_SEMIOPEN, -10, -26);
    set_p(P_BACKWARD_PAWN, -12, -7);
    set_p(P_BACKWARD_SEMIOPEN, 1, 22);
    set_p(P_WEAK_UNOPPOSED_PAWN, -6, -10);

    static constexpr int CONN_MG[8] = {0, 4, 13, 9, 13, 69, 70, 0};
    static constexpr int CONN_EG[8] = {0, 3, 13, -12, 20, 17, 41, 0};
    static constexpr int PHAL_MG[8] = {0, -3, 15, 10, 33, 40, 53, 0};
    static constexpr int PHAL_EG[8] = {0, 5, -7, 11, 26, 10, 56, 0};
    static constexpr int CAND_MG[8] = {0, -15, 12, -14, -16, -27, 0, 0};
    static constexpr int CAND_EG[8] = {0, -20, -19, 1, 17, 14, 0, 0};
    static constexpr int PASS_MG[8] = {0, -35, -29, -1, 51, 105, 144, 0};
    static constexpr int PASS_EG[8] = {0, 30, 16, 69, 106, 126, 168, 0};

    for (int r = 0; r < 8; ++r) {
        bool edge = (r == 0 || r == 7);
        set_p(P_CONNECTED_PAWN + r, CONN_MG[r], CONN_EG[r], edge, edge);
        set_p(P_PHALANX_PAWN + r, PHAL_MG[r], PHAL_EG[r], edge, edge);
        bool c_edge = (r == 0 || r >= 6);
        set_p(P_CANDIDATE_PASSED + r, CAND_MG[r], CAND_EG[r], c_edge, c_edge);
        set_p(P_PASSED_RANK + r, PASS_MG[r], PASS_EG[r], edge, edge);
    }

    set_p(P_PASSED_PROTECTED, 6, 3);
    set_p(P_PASSED_CONNECTED, -4, -1);
    set_p(P_PASSED_NOT_BLOCKED, -15, -22);
    set_p(P_PASSED_SAFE_ADVANCE, -2, 1);
    set_p(P_PASSED_FREE_PATH, 8, 0);
    set_p(P_PASSED_SUPPORTED_STOP, 8, 10);
    set_p(P_PASSED_BLOCKADED, -14, -27);
    set_p(P_PASSED_ROOK_BEHIND_OWN, -31, 48);
    set_p(P_PASSED_ROOK_BEHIND_ENEMY, -25, -60);
    set_p(P_PASSED_KING_DIST_ENEMY, 0, 3, true, false);
    set_p(P_PASSED_KING_DIST_OWN, 0, -2, true, false);
    set_p(P_PASSED_OUTSIDE, -8, 9);
    set_p(P_PASSED_CLEAR_PATH, 2, 5);
    set_p(P_PASSED_SAFE_PATH, -8, 14);
    set_p(P_PASSED_BLOCKED_OWN, -1, -9);

    static constexpr int KM_MG[9] = {-45, -1, -3, -5, 12, 14, 25, 32, 43};
    static constexpr int KM_EG[9] = {-33, -36, 6, 32, 19, 41, 38, 31, 34};
    for (int i = 0; i < 9; ++i) set_p(P_KNIGHT_MOB + i, KM_MG[i], KM_EG[i]);

    static constexpr int BM_MG[14] = {-35, -19, 0, 2, 13, 14, 21, 14, 23, 15, 43, 66, 38, 40};
    static constexpr int BM_EG[14] = {-38, -8, 11, 25, 22, 42, 30, 51, 49, 41, 25, 19, 36, -15};
    for (int i = 0; i < 14; ++i) set_p(P_BISHOP_MOB + i, BM_MG[i], BM_EG[i]);

    static constexpr int RM_MG[15] = {-27, -15, 6, 10, 2, 15, 4, 20, 23, 46, 25, 12, 22, 45, 41};
    static constexpr int RM_EG[15] = {-34, -9, 2, -4, 19, 25, 33, 27, 33, 30, 46, 53, 60, 66, 58};
    for (int i = 0; i < 15; ++i) set_p(P_ROOK_MOB + i, RM_MG[i], RM_EG[i]);

    static constexpr int QM_MG[28] = {
        -16, 10, 5, 9, 4, -4, 1, -6, -4, -2, 7, 16, 19, 15,
         14, 41, 28, 38, 43, 47, 52, 51, 30, 25, 43, 28, 33, 33
    };
    static constexpr int QM_EG[28] = {
        -20, -12, -4, -21, -25, -14, -4, 16, 36, 26, 18, 32, 44, 50,
         61, 33, 64, 67, 59, 58, 58, 72, 52, 42, 57, 44, 49, 45
    };
    for (int i = 0; i < 28; ++i) set_p(P_QUEEN_MOB + i, QM_MG[i], QM_EG[i]);

    set_p(P_BISHOP_PAIR, 35, 66);
    set_p(P_BISHOP_OUTPOST, 61, 18);
    set_p(P_BISHOP_LONG_DIAG, 4, 25);
    set_p(P_BISHOP_TRAPPED, -118, -119);
    set_p(P_ROOK_OPEN_FILE, 23, 12);
    set_p(P_ROOK_SEMIOPEN_FILE, 5, -21);
    set_p(P_ROOK_ON_SEVENTH, -11, 6);
    set_p(P_ROOK_CONNECTED, -12, 1);
    set_p(P_ROOK_TRAPPED, 21, -8);
    set_p(P_ROOK_ON_QUEEN_FILE, 23, -1);
    set_p(P_ROOK_ON_KING_FILE_OPEN, 20, 0, false, true);
    set_p(P_ROOK_DOUBLED_FILE, 34, -19);
    set_p(P_KNIGHT_OUTPOST, -14, 0);
    set_p(P_KNIGHT_OUTPOST_CTR, 46, 4);
    set_p(P_MINOR_BEHIND_PAWN, 15, -5);
    set_p(P_KNIGHT_PAWN_ADJ, 0, 0);
    set_p(P_ROOK_PAWN_ADJ, -4, -15);
    set_p(P_BAD_BISHOP_SAME_PAWN, 7, -16);
    set_p(P_BAD_BISHOP_BLOCKED_CTR, -7, -8);
    set_p(P_SPACE_BONUS, 6, 0, false, true);
    set_p(P_TEMPO_BONUS, 24, 22);

    // Eval v3 positional, imbalance & king-coord terms (v0.11.0 exact)
    set_p(P_BISHOP_PAIR_OPEN, 2, 2);
    set_p(P_KNIGHT_OUTPOST_UNSUP, 11, 0, false, true);
    set_p(P_BISHOP_OUTPOST_UNSUP, 10, 0, false, true);
    set_p(P_KNIGHT_REACH_OUTPOST, 21, 8);
    set_p(P_CASTLING_RIGHT_K, 22, 0, false, true);
    set_p(P_CASTLING_RIGHT_Q, 5, 0, false, true);
    set_p(P_KING_PAWNLESS_FLANK, -8, -51);

    // Threats (v0.11.0 exact)
    set_p(P_THREAT_PAWN_KNIGHT, 56, 37);
    set_p(P_THREAT_PAWN_BISHOP, 50, 36);
    set_p(P_THREAT_PAWN_ROOK, 68, 45);
    set_p(P_THREAT_PAWN_QUEEN, 54, 27);
    set_p(P_THREAT_PAWN_PUSH, 11, 38);
    set_p(P_THREAT_MINOR_PAWN, 1, 11);
    set_p(P_THREAT_MINOR_KNIGHT, 13, 18);
    set_p(P_THREAT_MINOR_BISHOP, 51, 7);
    set_p(P_THREAT_MINOR_ROOK, 31, 55);
    set_p(P_THREAT_MINOR_QUEEN, 47, 16);
    set_p(P_THREAT_ROOK_PAWN, 4, 22);
    set_p(P_THREAT_ROOK_MINOR, 29, 31);
    set_p(P_THREAT_ROOK_QUEEN, 45, 9);
    set_p(P_THREAT_HANGING_PC, 11, 1);
    set_p(P_THREAT_HANGING_MULTI, 20, 8);
    set_p(P_THREAT_HANGING_PAWN, 8, 29);
    set_p(P_THREAT_WEAK_MINOR, 18, 38);
    set_p(P_THREAT_KING_ATTACK, 26, 57);
    set_p(P_THREAT_RESTRICTED, 4, 0, false, true);
    set_p(P_THREAT_KNIGHT_ON_QUEEN, 13, 0, false, true);

    // King shield & storm (v0.11.0 exact)
    set_p(P_SHIELD_MISS_CTR, -2, 0, false, true);
    set_p(P_SHIELD_MISS_SIDE, 5, 0, false, true);
    set_p(P_SHIELD_OPEN_FILE, -11, 0, false, true);
    set_p(P_SHIELD_DIST_1, 26, 0, false, true);
    set_p(P_SHIELD_DIST_2, 20, 0, false, true);
    set_p(P_SHIELD_DIST_3, 16, 0, false, true);
    set_p(P_SHIELD_DIST_FAR, 14, 0, false, true);
    set_p(P_STORM_RANK_2, -25, 0, false, true);
    set_p(P_STORM_RANK_3, -20, 0, false, true);
    set_p(P_STORM_RANK_4, -13, 0, false, true);
    set_p(P_STORM_BLOCKED_2, -25, 0, false, true);
    set_p(P_STORM_BLOCKED_3, -6, 0, false, true);
    set_p(P_STORM_BLOCKED_4, 0, 0, false, true);

    // Non-linear king safety attacker weights (v0.11.0 exact)
    w[ks_idx(KS_KNIGHT)]         = 9.0;
    w[ks_idx(KS_BISHOP)]         = 7.0;
    w[ks_idx(KS_ROOK)]           = 4.0;
    w[ks_idx(KS_QUEEN)]          = 7.0;
    w[ks_idx(KS_OPEN_NEAR)]      = 4.0;
    w[ks_idx(KS_SEMI_NEAR)]      = 7.0;
    w[ks_idx(KS_N_CHK)]          = 24.0;
    w[ks_idx(KS_B_CHK)]          = 16.0;
    w[ks_idx(KS_R_CHK)]          = 22.0;
    w[ks_idx(KS_Q_CHK)]          = 22.0;
    w[ks_idx(KS_Q_CONTACT)]      = 0.0;
    w[ks_idx(KS_R_CONTACT)]      = 5.0;
    w[ks_idx(KS_WEAK_SQ)]        = 4.0;
    w[ks_idx(KS_DEFENDER)]       = -4.0;
    w[ks_idx(KS_NO_QUEEN)]       = 0.0;
    w[ks_idx(KS_UNSAFE_CHK)]     = 5.0;
    w[ks_idx(KS_FLANK_ATT)]      = 2.0;
    w[ks_idx(KS_BASE)]           = -14.0;

    // Endgame initiative / complexity (v0.11.0 exact)
    w[init_idx(INIT_BOTH_FLANKS)] = 32.0;
    w[init_idx(INIT_PAWN_BONUS)]  = 3.0;
    w[init_idx(INIT_PAWN_EG)]     = 0.0;
}

struct SparseFeat {
    uint16_t id;
    int16_t coeff; // white_contrib - black_contrib
};

struct KsSideInfo {
    uint8_t active = 0;
    uint8_t has_queen = 0;
    int16_t shield_div3 = 0;
    int8_t counts[NUM_KS] = {};
};

struct Sample {
    uint32_t feat_offset = 0;
    uint16_t feat_count = 0;
    int16_t eval_cp = 0;
    float result = 0.5f;
    float target = 0.5f;

    uint8_t mg_phase = 0;
    uint8_t eg_phase = 24;
    uint8_t has_both_flanks = 0;
    uint8_t total_pawns = 0;
    uint8_t is_val = 0;

    float fixed_eg = 0.0f;
    int16_t eg_scale_w_num = 128; // numerator out of 128 when eg >= 0
    int16_t eg_scale_b_num = 128; // numerator out of 128 when eg < 0
    float mopup_w = 0.0f;
    float mopup_b = 0.0f;
    uint8_t mopup_w_need480 = 0;
    uint8_t mopup_b_need480 = 0;
    int16_t hmc_num = 180; // numerator out of 180 (180 = no dampening)
    float hmc_scale = 1.0f;

    KsSideInfo ks[COLOR_NB];
};

int compute_mopup(const Position& pos, Color winner) {
    Color loser = ~winner;
    Square wksq = pos.king_sq(winner);
    Square lksq = pos.king_sq(loser);
    int bonus = CENTER_MANHATTAN[lksq] * 14 + (14 - bb::manhattan_dist(wksq, lksq)) * 7;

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

bool is_tactically_quiet(const Position& pos) {
    if (pos.in_check()) return false;
    MoveList list;
    movegen::generate_legal(pos, list);
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (is_promotion(m)) return false;
        if (is_capture(m) && pos.see_ge(m, 50)) return false;
    }
    return true;
}

void extract_features(const Position& pos, Sample& s, std::vector<SparseFeat>& pool) {
    std::array<int32_t, NUM_TAPERED> acc{};
    auto add = [&](int p, int c_sign, int val = 1) {
        acc[p] += c_sign * val;
    };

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
    Bitboard minor_att[COLOR_NB] = {0, 0};
    Bitboard rook_att[COLOR_NB] = {0, 0};
    Bitboard queen_att[COLOR_NB] = {0, 0};
    Bitboard king_att[COLOR_NB] = {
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

    // 1. Material + Horizontal-Mirrored 4-Bucket Own-King PSQT + Phase
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        int sign = (ci == WHITE) ? 1 : -1;
        Square ksq = pos.king_sq(c);
        int bucket = king_bucket(c, ksq);
        int kidx = kb_sq_idx(c, ksq, ksq);
        add(P_PST_KING + kidx, sign, 1);

        for (int pt = PAWN; pt <= QUEEN; ++pt) {
            Bitboard b = pos.pieces(c, static_cast<PieceType>(pt));
            int pt_i = pt - PAWN;
            int pst_base = P_PST_PAWN + pt_i * 64;
            int kb_base = kb_delta_param(bucket, pt_i, 0);
            while (b) {
                Square sq = bb::pop_lsb(b);
                int idx = kb_sq_idx(c, ksq, sq);
                add(P_MAT_BASE + pt_i, sign, 1);
                add(pst_base + idx, sign, 1);
                add(kb_base + idx, sign, 1);
                phase += PHASE_WEIGHT[pt];
            }
        }
    }

    // 2. Pawn Structure
    Bitboard passed[COLOR_NB] = {0, 0};
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        int sign = (ci == WHITE) ? 1 : -1;
        Bitboard own = pos.pieces(c, PAWN);
        Bitboard enemy = pos.pieces(them, PAWN);
        Bitboard own_att = pawn_att[c];
        Bitboard enemy_att = pawn_att[them];

        Bitboard tmp = own;
        while (tmp) {
            Square sq = bb::pop_lsb(tmp);
            int f = file_of(sq);
            int rr = relative_rank(c, sq);
            Bitboard sq_bb = bb::square_bb(sq);

            bool doubled = (bb::FORWARD_FILE_BB[c][sq] & own) != 0;
            if (doubled) add(P_DOUBLED_PAWN, sign, 1);

            Bitboard adj_own = own & bb::ADJACENT_FILES_BB[f];
            bool isolated = (adj_own == 0);
            if (isolated) {
                add(P_ISOLATED_PAWN, sign, 1);
                if (doubled) add(P_DOUBLED_ISOLATED_PAWN, sign, 1);
                if (!(bb::FILE_BB[f] & enemy)) {
                    add(P_ISOLATED_SEMIOPEN, sign, 1);
                }
            }

            bool supported = (own_att & sq_bb) != 0;
            bool phalanx = (adj_own & bb::RANK_BB[rank_of(sq)]) != 0;
            if (supported) {
                add(P_CONNECTED_PAWN + rr, sign, 1);
            } else if (phalanx) {
                add(P_PHALANX_PAWN + rr, sign, 1);
            } else if (!isolated) {
                Bitboard behind_or_same = ~bb::PASSED_MASK[c][sq] & bb::ADJACENT_FILES_BB[f];
                if (!(own & behind_or_same)) {
                    Square stop = static_cast<Square>(c == WHITE ? (sq + 8) : (sq - 8));
                    if ((enemy_att & bb::square_bb(stop)) || (enemy & bb::square_bb(stop))) {
                        add(P_BACKWARD_PAWN, sign, 1);
                        if (!(bb::FILE_BB[f] & enemy)) {
                            add(P_BACKWARD_SEMIOPEN, sign, 1);
                        }
                    }
                }
                if (!(bb::FILE_BB[f] & enemy) && (bb::PASSED_MASK[c][sq] & enemy)) {
                    add(P_WEAK_UNOPPOSED_PAWN, sign, 1);
                }
            }

            if (!doubled) {
                if (!(bb::PASSED_MASK[c][sq] & enemy)) {
                    passed[c] |= sq_bb;
                } else if (!(bb::FORWARD_FILE_BB[c][sq] & enemy)) {
                    Bitboard sentries = bb::OUTPOST_MASK[c][sq] & enemy;
                    Bitboard helpers = adj_own & ~bb::OUTPOST_MASK[c][sq];
                    if (bb::popcount(helpers) >= bb::popcount(sentries)) {
                        add(P_CANDIDATE_PASSED + rr, sign, 1);
                    }
                }
            }
        }
    }

    // 3. Piece Mobility, Structural, Attack Maps, King Ring, King Shield
    int attack_count[COLOR_NB] = {0, 0};
    int queen_in_ring[COLOR_NB] = {0, 0};
    int king_defenders[COLOR_NB] = {0, 0};
    int shield_danger[COLOR_NB] = {0, 0};
    int ks_n_ring[COLOR_NB] = {0, 0};
    int ks_b_ring[COLOR_NB] = {0, 0};
    int ks_r_ring[COLOR_NB] = {0, 0};
    int ks_q_ring[COLOR_NB] = {0, 0};
    int ks_open_near[COLOR_NB] = {0, 0};
    int ks_semi_near[COLOR_NB] = {0, 0};

    Bitboard king_zone[COLOR_NB] = {
        bb::KING_RING[WHITE][pos.king_sq(WHITE)],
        bb::KING_RING[BLACK][pos.king_sq(BLACK)]
    };

    int total_pawns = bb::popcount(all_pawns);

    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        int sign = (ci == WHITE) ? 1 : -1;
        Bitboard own_pawns = pos.pieces(c, PAWN);
        Bitboard enemy_pawns = pos.pieces(them, PAWN);
        Square own_ksq = pos.king_sq(c);
        Square enemy_ksq = pos.king_sq(them);
        Bitboard own_king_ring = king_zone[c];
        Bitboard enemy_king_ring = king_zone[them];
        int own_pawn_cnt = bb::popcount(own_pawns);
        int pawn_delta = own_pawn_cnt - 5;

        // Castling rights and king pawnless flank
        uint8_t own_castle = pos.castling_rights() & (c == WHITE ? (WK_CASTLE | WQ_CASTLE) : (BK_CASTLE | BQ_CASTLE));
        if (own_castle & (c == WHITE ? WK_CASTLE : BK_CASTLE)) add(P_CASTLING_RIGHT_K, sign, 1);
        if (own_castle & (c == WHITE ? WQ_CASTLE : BQ_CASTLE)) add(P_CASTLING_RIGHT_Q, sign, 1);
        if (!(all_pawns & KING_FLANK_FILES[file_of(own_ksq)])) add(P_KING_PAWNLESS_FLANK, sign, 1);

        // Enemy pawn attack span (squares any enemy pawn can ever attack) for reachable outposts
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

        Bitboard blocked_pawns = (c == WHITE)
            ? (own_pawns & ((occ >> 8) | bb::RANK_2_BB))
            : (own_pawns & ((occ << 8) | bb::RANK_7_BB));
        Bitboard mob_area = ~(pawn_att[them] | blocked_pawns | pos.pieces(c, KING));
        Bitboard behind_own_pawn_sq = (c == WHITE) ? (own_pawns >> 8) : (own_pawns << 8);
        Bitboard minor_shelter_ranks = (c == WHITE)
            ? (bb::RANK_2_BB | bb::RANK_BB[2] | bb::RANK_BB[3])
            : (bb::RANK_7_BB | bb::RANK_BB[5] | bb::RANK_BB[4]);

        Bitboard bishops = pos.pieces(c, BISHOP);
        if (bb::popcount(bishops) >= 2) {
            add(P_BISHOP_PAIR, sign, 1);
            add(P_BISHOP_PAIR_OPEN, sign, 10 - total_pawns);
        }

        // Knights
        Bitboard knights = pos.pieces(c, KNIGHT);
        while (knights) {
            Square sq = bb::pop_lsb(knights);
            Bitboard sq_bb = bb::square_bb(sq);
            Bitboard att = bb::KNIGHT_ATTACKS[sq];

            knight_att[c] |= att;
            minor_att[c] |= att;
            att_by2[c] |= all_att[c] & att;
            all_att[c] |= att;

            add(P_KNIGHT_MOB + bb::popcount(att & mob_area), sign, 1);
            add(P_KNIGHT_PAWN_ADJ, sign, pawn_delta);

            if (sq_bb & behind_own_pawn_sq & minor_shelter_ranks) add(P_MINOR_BEHIND_PAWN, sign, 1);
            if (att & own_king_ring) ++king_defenders[c];
            if (att & enemy_king_ring) {
                ++attack_count[c];
                ++ks_n_ring[c];
            }

            int rr = relative_rank(c, sq);
            if (rr >= 3 && rr <= 5 && !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                if (pawn_att[c] & sq_bb) {
                    add(P_KNIGHT_OUTPOST, sign, 1);
                    int f = file_of(sq);
                    if (f >= 2 && f <= 5) add(P_KNIGHT_OUTPOST_CTR, sign, 1);
                } else {
                    add(P_KNIGHT_OUTPOST_UNSUP, sign, 1);
                }
            } else if (att & reach_outpost_sqs) {
                add(P_KNIGHT_REACH_OUTPOST, sign, 1);
            }
        }

        // Bishops
        Bitboard bishop_occ = occ ^ pos.pieces(c, QUEEN);
        while (bishops) {
            Square sq = bb::pop_lsb(bishops);
            Bitboard sq_bb = bb::square_bb(sq);
            Bitboard att = bb::bishop_attacks(sq, bishop_occ);

            bishop_att[c] |= att;
            minor_att[c] |= att;
            att_by2[c] |= all_att[c] & att;
            all_att[c] |= att;

            add(P_BISHOP_MOB + bb::popcount(att & mob_area), sign, 1);

            if (sq_bb & behind_own_pawn_sq & minor_shelter_ranks) add(P_MINOR_BEHIND_PAWN, sign, 1);
            if (att & own_king_ring) ++king_defenders[c];
            if (att & enemy_king_ring) {
                ++attack_count[c];
                ++ks_b_ring[c];
            }

            Bitboard color_mask = (sq_bb & bb::DARK_SQUARES_BB) ? bb::DARK_SQUARES_BB : bb::LIGHT_SQUARES_BB;
            int same_pawns = bb::popcount(own_pawns & color_mask);
            int blocked_ctr = bb::popcount(blocked_pawns & color_mask & CENTER_FILES_BB);
            add(P_BAD_BISHOP_SAME_PAWN, sign, same_pawns);
            add(P_BAD_BISHOP_BLOCKED_CTR, sign, blocked_ctr);

            if (bb::popcount(att & CENTER_SQUARES_BB) >= 2) add(P_BISHOP_LONG_DIAG, sign, 1);

            if (c == WHITE) {
                if ((sq == SQ_A7 && (enemy_pawns & bb::square_bb(SQ_B6)) && (enemy_pawns & bb::square_bb(SQ_C7))) ||
                    (sq == SQ_H7 && (enemy_pawns & bb::square_bb(SQ_G6)) && (enemy_pawns & bb::square_bb(SQ_F7)))) {
                    add(P_BISHOP_TRAPPED, sign, 1);
                }
            } else {
                if ((sq == SQ_A2 && (enemy_pawns & bb::square_bb(SQ_B3)) && (enemy_pawns & bb::square_bb(SQ_C2))) ||
                    (sq == SQ_H2 && (enemy_pawns & bb::square_bb(SQ_G3)) && (enemy_pawns & bb::square_bb(SQ_F2)))) {
                    add(P_BISHOP_TRAPPED, sign, 1);
                }
            }

            int rr = relative_rank(c, sq);
            if (rr >= 3 && rr <= 5 && !(bb::OUTPOST_MASK[c][sq] & enemy_pawns)) {
                if (pawn_att[c] & sq_bb) {
                    add(P_BISHOP_OUTPOST, sign, 1);
                } else {
                    add(P_BISHOP_OUTPOST_UNSUP, sign, 1);
                }
            }
        }

        // Rooks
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
            add(P_ROOK_MOB + mob, sign, 1);
            add(P_ROOK_PAWN_ADJ, sign, pawn_delta);

            if (att & (all_own_rooks ^ sq_bb)) add(P_ROOK_CONNECTED, sign, 1);

            int f = file_of(sq);
            bool open_file = !(all_pawns & bb::FILE_BB[f]);
            bool semi_open = !open_file && !(own_pawns & bb::FILE_BB[f]);
            if (bb::FILE_BB[f] & pos.pieces(them, QUEEN)) {
                add(P_ROOK_ON_QUEEN_FILE, sign, 1);
            }
            if (open_file) {
                add(P_ROOK_OPEN_FILE, sign, 1);
                if (std::abs(f - enemy_kf) <= 1) ++ks_open_near[c];
                if (f == enemy_kf) add(P_ROOK_ON_KING_FILE_OPEN, sign, 1);
                if (all_own_rooks & bb::FILE_BB[f] & ~sq_bb) add(P_ROOK_DOUBLED_FILE, sign, 1);
            } else if (semi_open) {
                add(P_ROOK_SEMIOPEN_FILE, sign, 1);
                if (std::abs(f - enemy_kf) <= 1) ++ks_semi_near[c];
                if (f == enemy_kf) add(P_ROOK_ON_KING_FILE_OPEN, sign, 1);
                if (all_own_rooks & bb::FILE_BB[f] & ~sq_bb) add(P_ROOK_DOUBLED_FILE, sign, 1);
            } else if (mob <= 3 && own_castle == 0 && relative_rank(c, own_ksq) == 0 && relative_rank(c, sq) == 0) {
                int okf = file_of(own_ksq);
                if ((okf < 4 && f < okf) || (okf >= 4 && f > okf)) {
                    add(P_ROOK_TRAPPED, sign, 1);
                }
            }

            if (relative_rank(c, sq) == 6 &&
                (relative_rank(c, enemy_ksq) == 7 || (enemy_pawns & bb::RANK_BB[c == WHITE ? 6 : 1]))) {
                add(P_ROOK_ON_SEVENTH, sign, 1);
            }

            if (att & enemy_king_ring) {
                ++attack_count[c];
                ++ks_r_ring[c];
            }
        }

        // Queens
        Bitboard queens = pos.pieces(c, QUEEN);
        while (queens) {
            Square sq = bb::pop_lsb(queens);
            Bitboard att = bb::queen_attacks(sq, occ);

            queen_att[c] |= att;
            att_by2[c] |= all_att[c] & att;
            all_att[c] |= att;

            add(P_QUEEN_MOB + bb::popcount(att & mob_area), sign, 1);

            if (att & enemy_king_ring) {
                ++attack_count[c];
                ++ks_q_ring[c];
                ++queen_in_ring[c];
            }
        }

        // King pawn shield & pawn storm
        int kf = file_of(own_ksq);
        int kr = relative_rank(c, own_ksq);
        int open_danger = 0;
        if (kr <= 2) {
            int start_f = std::max(0, kf - 1);
            int end_f = std::min(7, kf + 1);
            for (int f = start_f; f <= end_f; ++f) {
                Bitboard file_own = own_pawns & bb::FILE_BB[f];
                Bitboard file_enemy = enemy_pawns & bb::FILE_BB[f];

                if (!file_own) {
                    add(f == kf ? P_SHIELD_MISS_CTR : P_SHIELD_MISS_SIDE, sign, 1);
                    open_danger += (f == kf) ? 14 : 9;
                    if (!file_enemy) {
                        add(P_SHIELD_OPEN_FILE, sign, 1);
                        open_danger += 8;
                    }
                } else {
                    Bitboard ahead_or_same = file_own &
                        (bb::FORWARD_FILE_BB[c][make_square(f, rank_of(own_ksq))] | bb::RANK_BB[rank_of(own_ksq)]);
                    int best_dist = 8;
                    if (ahead_or_same) {
                        Square psq = (c == WHITE) ? bb::lsb(ahead_or_same)
                                                  : static_cast<Square>(63 - std::countl_zero(ahead_or_same));
                        best_dist = relative_rank(c, psq) - kr;
                    }
                    if (best_dist == 1) add(P_SHIELD_DIST_1, sign, 1);
                    else if (best_dist == 2) add(P_SHIELD_DIST_2, sign, 1);
                    else if (best_dist == 3) {
                        add(P_SHIELD_DIST_3, sign, 1);
                        open_danger += 4;
                    } else {
                        add(P_SHIELD_DIST_FAR, sign, 1);
                        open_danger += 8;
                    }
                }

                if (file_enemy) {
                    Square psq = (c == WHITE) ? bb::lsb(file_enemy)
                                              : static_cast<Square>(63 - std::countl_zero(file_enemy));
                    int pr = relative_rank(c, psq);
                    bool storm_blocked = false;
                    if (pr >= 2 && pr <= 4) {
                        Square front_sq = static_cast<Square>(c == WHITE ? (psq - 8) : (psq + 8));
                        storm_blocked = (file_own & bb::square_bb(front_sq)) != 0;
                    }
                    if (pr == 2) {
                        add(storm_blocked ? P_STORM_BLOCKED_2 : P_STORM_RANK_2, sign, 1);
                        open_danger += storm_blocked ? 4 : 10;
                    } else if (pr == 3) {
                        add(storm_blocked ? P_STORM_BLOCKED_3 : P_STORM_RANK_3, sign, 1);
                        open_danger += storm_blocked ? 2 : 5;
                    } else if (pr == 4) {
                        add(storm_blocked ? P_STORM_BLOCKED_4 : P_STORM_RANK_4, sign, 1);
                    }
                }
            }
        }
        shield_danger[c] = open_danger;
    }

    // 4. Threats, Passed Pawns, Space
    float fixed_eg = 0.0f;
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        int sign = (ci == WHITE) ? 1 : -1;
        Bitboard own_pawns = pos.pieces(c, PAWN);
        Square own_ksq = pos.king_sq(c);
        Square enemy_ksq = pos.king_sq(them);

        Bitboard enemy_knights = pos.pieces(them, KNIGHT);
        Bitboard enemy_bishops = pos.pieces(them, BISHOP);
        Bitboard enemy_minors = enemy_knights | enemy_bishops;
        Bitboard enemy_rooks = pos.pieces(them, ROOK);
        Bitboard enemy_queens = pos.pieces(them, QUEEN);
        Bitboard enemy_non_pawns = enemy_minors | enemy_rooks | enemy_queens;
        Bitboard enemy_pawns_t = pos.pieces(them, PAWN);

        if (Bitboard b = pawn_att[c] & enemy_knights) add(P_THREAT_PAWN_KNIGHT, sign, bb::popcount(b));
        if (Bitboard b = pawn_att[c] & enemy_bishops) add(P_THREAT_PAWN_BISHOP, sign, bb::popcount(b));
        if (Bitboard b = pawn_att[c] & enemy_rooks)   add(P_THREAT_PAWN_ROOK, sign, bb::popcount(b));
        if (Bitboard b = pawn_att[c] & enemy_queens)  add(P_THREAT_PAWN_QUEEN, sign, bb::popcount(b));

        // Safe single/double pawn push threats
        Bitboard push1 = (c == WHITE) ? ((own_pawns << 8) & ~occ) : ((own_pawns >> 8) & ~occ);
        Bitboard push2 = (c == WHITE) ? (((push1 & bb::RANK_BB[2]) << 8) & ~occ)
                                      : (((push1 & bb::RANK_BB[5]) >> 8) & ~occ);
        Bitboard safe_push = (push1 | push2) & ~pawn_att[them] & (~all_att[them] | all_att[c]);
        if (safe_push) {
            Bitboard push_threats = bb::pawn_attacks_bb(c, safe_push) & enemy_non_pawns & ~pawn_att[c];
            if (push_threats) add(P_THREAT_PAWN_PUSH, sign, bb::popcount(push_threats));
        }

        // Stockfish-style stronglyProtected / weak / defended threat matrix
        Bitboard strongly_prot = pawn_att[them] | (att_by2[them] & ~att_by2[c]);
        Bitboard weak_enemy = pos.pieces(them) & ~strongly_prot & all_att[c];
        Bitboard defended_non_pawns = enemy_non_pawns & strongly_prot;
        Bitboard minor_targets = defended_non_pawns | weak_enemy;

        if (Bitboard b = minor_att[c] & weak_enemy & enemy_pawns_t)   add(P_THREAT_MINOR_PAWN, sign, bb::popcount(b));
        if (Bitboard b = minor_att[c] & minor_targets & enemy_knights) add(P_THREAT_MINOR_KNIGHT, sign, bb::popcount(b));
        if (Bitboard b = minor_att[c] & minor_targets & enemy_bishops) add(P_THREAT_MINOR_BISHOP, sign, bb::popcount(b));
        if (Bitboard b = minor_att[c] & enemy_rooks)  add(P_THREAT_MINOR_ROOK, sign, bb::popcount(b));
        if (Bitboard b = minor_att[c] & enemy_queens) add(P_THREAT_MINOR_QUEEN, sign, bb::popcount(b));
        if (Bitboard b = rook_att[c] & weak_enemy & enemy_pawns_t)    add(P_THREAT_ROOK_PAWN, sign, bb::popcount(b));
        if (Bitboard b = rook_att[c] & weak_enemy & enemy_minors)     add(P_THREAT_ROOK_MINOR, sign, bb::popcount(b));
        if (Bitboard b = rook_att[c] & enemy_queens)  add(P_THREAT_ROOK_QUEEN, sign, bb::popcount(b));

        Bitboard hanging_pieces = enemy_non_pawns & all_att[c] & ~all_att[them];
        if (hanging_pieces) {
            add(P_THREAT_HANGING_PC, sign, bb::popcount(hanging_pieces));
            if (bb::more_than_one(hanging_pieces)) add(P_THREAT_HANGING_MULTI, sign, 1);
        }

        Bitboard weakly_defended = ~pawn_att[them] & (~all_att[them] | (att_by2[c] & ~att_by2[them]));
        Bitboard weak_minors = enemy_minors & (minor_att[c] | rook_att[c]) & weakly_defended & ~hanging_pieces;
        if (weak_minors) add(P_THREAT_WEAK_MINOR, sign, bb::popcount(weak_minors));

        Bitboard hanging_pawns = enemy_pawns_t & (minor_att[c] | rook_att[c] | queen_att[c]) & ~all_att[them];
        if (hanging_pawns) add(P_THREAT_HANGING_PAWN, sign, bb::popcount(hanging_pawns));

        Bitboard king_threats = king_att[c] & (enemy_non_pawns | enemy_pawns_t) & ~all_att[them];
        if (king_threats) add(P_THREAT_KING_ATTACK, sign, bb::popcount(king_threats));

        Bitboard restricted = all_att[c] & all_att[them] & ~strongly_prot;
        if (restricted) add(P_THREAT_RESTRICTED, sign, bb::popcount(restricted));

        if (enemy_queens && !bb::more_than_one(enemy_queens)) {
            Square eqsq = bb::lsb(enemy_queens);
            Bitboard safe_q = ~pos.pieces(c) & ~pawn_att[them] & (~all_att[them] | (att_by2[c] & ~att_by2[them]));
            if (Bitboard kq = bb::KNIGHT_ATTACKS[eqsq] & knight_att[c] & safe_q) {
                add(P_THREAT_KNIGHT_ON_QUEEN, sign, bb::popcount(kq));
            }
        }

        // Passed pawns
        Bitboard p_iter = passed[c];
        bool enemy_no_pieces = !pos.has_non_pawn_material(them);
        while (p_iter) {
            Square sq = bb::pop_lsb(p_iter);
            int rr = relative_rank(c, sq);
            int f = file_of(sq);
            Bitboard sq_bb = bb::square_bb(sq);
            add(P_PASSED_RANK + rr, sign, 1);

            if (pawn_att[c] & sq_bb) add(P_PASSED_PROTECTED, sign, rr);

            Bitboard adj_pass = passed[c] & bb::ADJACENT_FILES_BB[f];
            if (adj_pass) {
                int r = rank_of(sq);
                Bitboard near_ranks = bb::RANK_BB[r];
                if (r > 0) near_ranks |= bb::RANK_BB[r - 1];
                if (r < 7) near_ranks |= bb::RANK_BB[r + 1];
                if (adj_pass & near_ranks) add(P_PASSED_CONNECTED, sign, rr);
            }

            Square stop = static_cast<Square>(c == WHITE ? (sq + 8) : (sq - 8));
            Bitboard stop_bb = bb::square_bb(stop);
            Bitboard forward = bb::FORWARD_FILE_BB[c][sq];
            Bitboard behind = bb::FORWARD_FILE_BB[them][sq];
            bool blocked = (occ & stop_bb) != 0;

            if (!blocked) {
                add(P_PASSED_NOT_BLOCKED, sign, rr);
                if (!(forward & occ)) {
                    add(P_PASSED_CLEAR_PATH, sign, rr);
                }
                if (!(all_att[them] & stop_bb)) {
                    add(P_PASSED_SAFE_ADVANCE, sign, rr);
                    if (!(forward & pos.pieces(them))) {
                        add(P_PASSED_FREE_PATH, sign, rr);
                    }
                    if (!(forward & all_att[them])) {
                        add(P_PASSED_SAFE_PATH, sign, rr);
                    }
                }
                if (all_att[c] & stop_bb) {
                    add(P_PASSED_SUPPORTED_STOP, sign, rr);
                }
            } else if (pos.pieces(them) & stop_bb) {
                add(P_PASSED_BLOCKADED, sign, rr);
            } else {
                add(P_PASSED_BLOCKED_OWN, sign, rr);
            }

            if ((f <= 1 && (pos.pieces(them, PAWN) & KINGSIDE_BB)) ||
                (f >= 6 && (pos.pieces(them, PAWN) & QUEENSIDE_BB))) {
                add(P_PASSED_OUTSIDE, sign, 1);
            }

            if (rr >= 3) {
                if (behind & pos.pieces(c, ROOK)) {
                    add(P_PASSED_ROOK_BEHIND_OWN, sign, 1);
                } else if (behind & pos.pieces(them, ROOK)) {
                    add(P_PASSED_ROOK_BEHIND_ENEMY, sign, 1);
                }
                int weight = (rr - 2) * (rr - 2);
                int ek_dist = CHEB_DIST[stop][enemy_ksq];
                int ok_dist = CHEB_DIST[stop][own_ksq];
                add(P_PASSED_KING_DIST_ENEMY, sign, ek_dist * weight);
                add(P_PASSED_KING_DIST_OWN, sign, ok_dist * weight);
            } else if (phase <= 6 && rr == 2) {
                int ek_dist = CHEB_DIST[stop][enemy_ksq];
                int ok_dist = CHEB_DIST[stop][own_ksq];
                fixed_eg += static_cast<float>(sign * (ek_dist * 3 - ok_dist * 3));
            }

            if (enemy_no_pieces && !(forward & occ)) {
                Square promo_sq = make_square(f, c == WHITE ? 7 : 0);
                int pawn_dist = 7 - rr - (rr == 1 ? 1 : 0);
                int king_dist = bb::chebyshev_dist(enemy_ksq, promo_sq) - (pos.side_to_move() == them ? 1 : 0);
                if (pawn_dist < king_dist) {
                    fixed_eg += static_cast<float>(sign * (480 + rr * 25));
                }
            }
        }

        // Space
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
            add(P_SPACE_BONUS, sign, space_bonus);
        }
    }

    // 5. Non-linear King Safety features
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color attacker = static_cast<Color>(ci);
        Color defender = ~attacker;
        KsSideInfo& ks = s.ks[ci];
        ks = KsSideInfo{};
        if (attack_count[attacker] >= 2 || (pos.pieces(attacker, QUEEN) && queen_in_ring[attacker] > 0)) {
            ks.active = 1;
            ks.has_queen = pos.pieces(attacker, QUEEN) ? 1 : 0;
            ks.shield_div3 = static_cast<int16_t>(shield_danger[defender] / 3);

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

            ks.counts[KS_KNIGHT]        = static_cast<int8_t>(ks_n_ring[attacker]);
            ks.counts[KS_BISHOP]        = static_cast<int8_t>(ks_b_ring[attacker]);
            ks.counts[KS_ROOK]          = static_cast<int8_t>(ks_r_ring[attacker]);
            ks.counts[KS_QUEEN]         = static_cast<int8_t>(ks_q_ring[attacker]);
            ks.counts[KS_OPEN_NEAR]     = static_cast<int8_t>(ks_open_near[attacker]);
            ks.counts[KS_SEMI_NEAR]     = static_cast<int8_t>(ks_semi_near[attacker]);
            ks.counts[KS_N_CHK]         = (knight_att[attacker] & knight_chk & safe) ? 1 : 0;
            ks.counts[KS_B_CHK]         = (bishop_att[attacker] & bishop_chk & safe) ? 1 : 0;
            ks.counts[KS_R_CHK]         = (rook_att[attacker]   & rook_chk   & safe) ? 1 : 0;
            ks.counts[KS_Q_CHK]         = (queen_att[attacker]  & (rook_chk | bishop_chk) & safe) ? 1 : 0;
            ks.counts[KS_Q_CONTACT]     = q_contact ? 1 : 0;
            ks.counts[KS_R_CONTACT]     = r_contact ? 1 : 0;
            ks.counts[KS_WEAK_SQ]       = static_cast<int8_t>(bb::popcount(king_att[defender] & weak_sq));
            ks.counts[KS_DEFENDER]      = static_cast<int8_t>(king_defenders[defender]);
            ks.counts[KS_NO_QUEEN]      = (!pos.pieces(attacker, QUEEN)) ? 1 : 0;
            ks.counts[KS_UNSAFE_CHK]    = static_cast<int8_t>(unsafe_chks);
            ks.counts[KS_FLANK_ATT]     = static_cast<int8_t>(bb::popcount(all_att[attacker] & def_flank));
            ks.counts[KS_BASE]          = 1;
        }
    }

    // 6. Tempo
    add(P_TEMPO_BONUS, pos.side_to_move() == WHITE ? 1 : -1, 1);

    // 7. Phase & Endgame scaling metadata (matching eval.cpp v0.10.0+ 1:1)
    int mg_phase = std::clamp(phase, 0, MAX_PHASE);
    s.mg_phase = static_cast<uint8_t>(mg_phase);
    s.eg_phase = static_cast<uint8_t>(MAX_PHASE - mg_phase);
    s.fixed_eg = fixed_eg;
    s.has_both_flanks = ((all_pawns & QUEENSIDE_BB) && (all_pawns & KINGSIDE_BB)) ? 1 : 0;
    s.total_pawns = static_cast<uint8_t>(total_pawns);

    auto compute_eg_meta = [&](Color strong, int16_t& scale_num_out,
                               float& mopup_out, uint8_t& need480_out) {
        Color weak = ~strong;
        int strong_pawns = bb::popcount(pos.pieces(strong, PAWN));
        int weak_pawns = bb::popcount(pos.pieces(weak, PAWN));
        int scale = 128;

        int s_n = bb::popcount(pos.pieces(strong, KNIGHT));
        int s_b = bb::popcount(pos.pieces(strong, BISHOP));
        int s_r = bb::popcount(pos.pieces(strong, ROOK));
        int s_q = bb::popcount(pos.pieces(strong, QUEEN));
        int w_n = bb::popcount(pos.pieces(weak, KNIGHT));
        int w_b = bb::popcount(pos.pieces(weak, BISHOP));
        int w_r = bb::popcount(pos.pieces(weak, ROOK));
        int w_q = bb::popcount(pos.pieces(weak, QUEEN));
        int strong_mat = s_n * 320 + s_b * 330 + s_r * 500 + s_q * 950;
        int weak_mat   = w_n * 320 + w_b * 330 + w_r * 500 + w_q * 950;

        // OCB (v0.10.0 exact)
        if (s_b == 1 && w_b == 1) {
            bool s_dark = (pos.pieces(strong, BISHOP) & bb::DARK_SQUARES_BB) != 0;
            bool w_dark = (pos.pieces(weak, BISHOP) & bb::DARK_SQUARES_BB) != 0;
            if (s_dark != w_dark) {
                if (phase == 2) {
                    int pawn_diff = std::abs(strong_pawns - weak_pawns);
                    int s_passers = bb::popcount(passed[strong]);
                    if (pawn_diff <= 2 && s_passers <= 1) {
                        scale = 70;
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

        // Pawnless / KBP wrong-bishop rook-pawn / rook+1P Philidor / 1-pawn scaling (v0.10.0 exact)
        if (strong_pawns == 0) {
            if (s_n == 2 && s_b == 0 && s_r == 0 && s_q == 0 && weak_mat == 0) {
                scale = 0;
            } else if (strong_mat <= 350) {
                scale = (weak_mat == 0 && weak_pawns == 0) ? 0 : std::min(scale, 16);
            } else if (strong_mat - weak_mat <= 350) {
                scale = (weak_mat == 0) ? 0 : std::min(scale, 24);
            }
        } else if (s_b == 1 && s_n == 0 && s_r == 0 && s_q == 0 && weak_mat == 0 && weak_pawns == 0) {
            Bitboard sp = pos.pieces(strong, PAWN);
            bool only_a = !(sp & ~bb::FILE_A_BB);
            bool only_h = !(sp & ~bb::FILE_H_BB);
            if (only_a || only_h) {
                Square promo_sq = make_square(only_a ? 0 : 7, strong == WHITE ? 7 : 0);
                bool bishop_dark = (pos.pieces(strong, BISHOP) & bb::DARK_SQUARES_BB) != 0;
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

        scale_num_out = static_cast<int16_t>(scale);

        // Mop-up (v0.10.0 exact)
        if (!pos.has_non_pawn_material(weak)) {
            mopup_out = static_cast<float>(compute_mopup(pos, strong));
            need480_out = 0;
        } else if (phase <= 4) {
            mopup_out = static_cast<float>(compute_mopup(pos, strong));
            need480_out = 1;
        } else {
            mopup_out = 0.0f;
            need480_out = 0;
        }
    };

    compute_eg_meta(WHITE, s.eg_scale_w_num, s.mopup_w, s.mopup_w_need480);
    compute_eg_meta(BLACK, s.eg_scale_b_num, s.mopup_b, s.mopup_b_need480);

    int hmc = pos.halfmove_clock();
    s.hmc_num = static_cast<int16_t>((hmc > 20) ? (200 - std::min(hmc, 100)) : 180);
    s.hmc_scale = static_cast<float>(s.hmc_num) / 180.0f;

    s.feat_offset = static_cast<uint32_t>(pool.size());
    for (int i = 0; i < NUM_TAPERED; ++i) {
        if (acc[i] != 0) {
            pool.push_back(SparseFeat{static_cast<uint16_t>(i), static_cast<int16_t>(acc[i])});
        }
    }
    s.feat_count = static_cast<uint16_t>(pool.size() - s.feat_offset);
}

struct EvalTrace {
    double mg = 0.0;
    double eg = 0.0;
    double eg_mult = 1.0;
    double final_score = 0.0;
    double ks_units[COLOR_NB] = {0.0, 0.0};
    double ks_du_scale[COLOR_NB] = {0.0, 0.0}; // d(danger)/d(units)
    double init_sign = 0.0; // +1/-1 when initiative active, else 0
};

inline double sigmoid(double x) {
    if (x >= 35.0) return 1.0;
    if (x <= -35.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

EvalTrace forward_sample(const Sample& s, const std::vector<SparseFeat>& pool,
                         const std::vector<double>& w, bool exact_int = false) {
    EvalTrace tr;
    double mg = 0.0;
    double eg = static_cast<double>(s.fixed_eg);

    const SparseFeat* f = pool.data() + s.feat_offset;
    for (uint16_t i = 0; i < s.feat_count; ++i) {
        int id = f[i].id;
        double c = static_cast<double>(f[i].coeff);
        mg += c * w[mg_idx(id)];
        eg += c * w[eg_idx(id)];
    }

    // Non-linear quadratic king safety
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        const KsSideInfo& ks = s.ks[ci];
        if (!ks.active) continue;
        double u = static_cast<double>(ks.shield_div3);
        for (int k = 0; k < NUM_KS; ++k) {
            if (ks.counts[k]) u += static_cast<double>(ks.counts[k]) * w[ks_idx(k)];
        }
        tr.ks_units[ci] = u;
        if (u > 0.0) {
            double sign = (ci == WHITE) ? 1.0 : -1.0;
            if (exact_int) {
                int ui = std::min(static_cast<int>(std::llround(u)), 130);
                int d = std::min((ui * ui) / 16, 520);
                if (!ks.has_queen) d = (d * 45) / 100;
                mg += sign * static_cast<double>(d);
                eg += sign * static_cast<double>(d / 6);
            } else {
                double u_clamped = std::min(u, 130.0);
                double raw_danger = (u_clamped * u_clamped) / 16.0;
                double danger = std::min(raw_danger, 520.0);
                double q_mult = ks.has_queen ? 1.0 : 0.45;
                double d_final = danger * q_mult;
                mg += sign * d_final;
                eg += sign * (d_final / 6.0);
                if (u < 130.0 && raw_danger < 520.0) {
                    tr.ks_du_scale[ci] = sign * (u_clamped / 8.0) * q_mult;
                }
            }
        }
    }

    // Endgame initiative + scaling + mop-up (matching eval.cpp v0.11.0 1:1)
    bool white_strong = (eg >= 0.0);
    if (std::abs(eg) >= 35.0) {
        double ini = static_cast<double>(s.has_both_flanks) * w[init_idx(INIT_BOTH_FLANKS)] +
                     static_cast<double>(s.total_pawns) * w[init_idx(INIT_PAWN_BONUS)] +
                     (s.mg_phase == 0 ? w[init_idx(INIT_PAWN_EG)] : 0.0);
        if (exact_int) ini = static_cast<double>(static_cast<int>(std::llround(ini)));
        eg += white_strong ? ini : -ini;
        tr.init_sign = white_strong ? 1.0 : -1.0;
    }

    int16_t scale_num = white_strong ? s.eg_scale_w_num : s.eg_scale_b_num;
    double eg_mult = static_cast<double>(scale_num) / 128.0;
    if (exact_int) {
        if (scale_num != 128) {
            eg = static_cast<double>((static_cast<int>(std::llround(eg)) * static_cast<int>(scale_num)) / 128);
        }
    } else {
        eg *= eg_mult;
    }

    float mopup = white_strong ? s.mopup_w : s.mopup_b;
    uint8_t need480 = white_strong ? s.mopup_w_need480 : s.mopup_b_need480;
    if (mopup > 0.0f) {
        if (!need480) {
            if (std::abs(eg) >= 250.0) {
                double m = (std::abs(eg) >= 350.0)
                    ? static_cast<double>(mopup)
                    : (exact_int
                       ? static_cast<double>((static_cast<int>(mopup) * (static_cast<int>(std::abs(std::llround(eg))) - 250)) / 100)
                       : static_cast<double>(mopup) * (std::abs(eg) - 250.0) / 100.0);
                eg += white_strong ? m : -m;
            }
        } else if (std::abs(eg) >= 480.0) {
            eg += white_strong ? static_cast<double>(mopup) : -static_cast<double>(mopup);
        }
    }

    double tapered;
    if (exact_int) {
        int mgi = static_cast<int>(std::llround(mg));
        int egi = static_cast<int>(std::llround(eg));
        int fs = (mgi * static_cast<int>(s.mg_phase) + egi * static_cast<int>(s.eg_phase)) / MAX_PHASE;
        if (s.hmc_num < 180) {
            fs = (fs * static_cast<int>(s.hmc_num)) / 180;
        }
        tapered = static_cast<double>(fs);
    } else {
        tapered = (mg * static_cast<double>(s.mg_phase) + eg * static_cast<double>(s.eg_phase)) / static_cast<double>(MAX_PHASE);
        tapered *= static_cast<double>(s.hmc_scale);
    }

    tr.mg = mg;
    tr.eg = eg;
    tr.eg_mult = eg_mult;
    tr.final_score = tapered;
    return tr;
}

double compute_bce(double target, double pred_p) {
    constexpr double EPS = 1e-12;
    double p = std::clamp(pred_p, EPS, 1.0 - EPS);
    return -(target * std::log(p) + (1.0 - target) * std::log(1.0 - p));
}

struct Metrics {
    double bce = 0.0;
    double mse = 0.0;
    double rmse_cp = 0.0;
    double mean_abs_pred = 0.0;
    double mean_abs_sf = 0.0;
    size_t count = 0;
};

Metrics evaluate_split(const std::vector<Sample>& samples, const std::vector<SparseFeat>& pool,
                       const std::vector<double>& w, double K, bool val_split, int threads) {
    int n_threads = std::max(1, std::min(threads, 2));
    std::vector<Metrics> partial(n_threads);
    size_t N = samples.size();

    auto worker = [&](int tid) {
        size_t lo = (N * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
        size_t hi = (N * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
        Metrics m;
        for (size_t i = lo; i < hi; ++i) {
            const Sample& s = samples[i];
            if (static_cast<bool>(s.is_val) != val_split) continue;
            EvalTrace tr = forward_sample(s, pool, w);
            double p = sigmoid(tr.final_score / K);
            m.bce += compute_bce(s.target, p);
            double d = p - s.target;
            m.mse += d * d;
            double dcp = tr.final_score - static_cast<double>(s.eval_cp);
            m.rmse_cp += dcp * dcp;
            m.mean_abs_pred += std::abs(tr.final_score);
            m.mean_abs_sf += std::abs(static_cast<double>(s.eval_cp));
            ++m.count;
        }
        partial[tid] = m;
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
        for (auto& th : ts) th.join();
    }

    Metrics out;
    for (const auto& m : partial) {
        out.bce += m.bce;
        out.mse += m.mse;
        out.rmse_cp += m.rmse_cp;
        out.mean_abs_pred += m.mean_abs_pred;
        out.mean_abs_sf += m.mean_abs_sf;
        out.count += m.count;
    }
    if (out.count > 0) {
        double inv = 1.0 / static_cast<double>(out.count);
        out.bce *= inv;
        out.mse *= inv;
        out.rmse_cp = std::sqrt(out.rmse_cp * inv);
        out.mean_abs_pred *= inv;
        out.mean_abs_sf *= inv;
    }
    return out;
}

double find_optimal_K(const std::vector<Sample>& samples, const std::vector<SparseFeat>& pool,
                      const std::vector<double>& w, int threads) {
    // Precompute initial evals once for blazing-fast golden-section search
    std::vector<std::pair<double, double>> eval_target;
    eval_target.reserve(samples.size());
    for (const auto& s : samples) {
        if (s.is_val) continue;
        EvalTrace tr = forward_sample(s, pool, w);
        eval_target.emplace_back(tr.final_score, static_cast<double>(s.target));
    }
    (void)threads;

    auto loss_at = [&](double K) {
        double total = 0.0;
        for (const auto& [sc, t] : eval_target) {
            total += compute_bce(t, sigmoid(sc / K));
        }
        return total / static_cast<double>(eval_target.size());
    };

    double lo = 120.0, hi = 700.0;
    const double phi = 0.6180339887498949;
    double x1 = hi - phi * (hi - lo);
    double x2 = lo + phi * (hi - lo);
    double f1 = loss_at(x1);
    double f2 = loss_at(x2);
    for (int iter = 0; iter < 40; ++iter) {
        if (f1 < f2) {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            f1 = loss_at(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            f2 = loss_at(x2);
        }
    }
    return 0.5 * (lo + hi);
}

void write_weights_inc(const std::string& path, const std::vector<double>& w) {
    std::ofstream out(path);
    auto r = [](double x) -> int { return static_cast<int>(std::llround(x)); };
    auto mg = [&](int p) -> int { return r(w[mg_idx(p)]); };
    auto eg = [&](int p) -> int { return r(w[eg_idx(p)]); };
    auto ks = [&](int k) -> int { return r(w[ks_idx(k)]); };
    auto ini = [&](int i) -> int { return r(w[init_idx(i)]); };

    out << "// Auto-generated by engines/uci-vijo-neo/tools/texel_tune.cpp (v0.12.0 Eval v4 4-Bucket King-Relative PSQT)\n\n";

    // Pre-baked Material + Base PSQT + King-Bucket Delta lookup table:
    // Indexed as KB_PSQT[bucket][pt][sq ^ rel_flip] (0..3, NO_PIECE_TYPE..KING, 0..63).
    out << "constexpr int32_t KB_PSQT[4][PIECE_TYPE_NB][64] = {\n";
    for (int b = 0; b < NUM_KING_BUCKETS; ++b) {
        out << "    { // Bucket " << b << "\n";
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
            out << "        { // PieceType " << pt << "\n";
            for (int row = 0; row < 8; ++row) {
                out << "            ";
                for (int col = 0; col < 8; ++col) {
                    int idx = row * 8 + col;
                    int mv = 0, ev = 0;
                    if (pt >= PAWN && pt <= QUEEN) {
                        int pt_i = pt - PAWN;
                        mv = mg(P_MAT_BASE + pt_i) + mg(P_PST_PAWN + pt_i * 64 + idx) + mg(kb_delta_param(b, pt_i, idx));
                        ev = eg(P_MAT_BASE + pt_i) + eg(P_PST_PAWN + pt_i * 64 + idx) + eg(kb_delta_param(b, pt_i, idx));
                    } else if (pt == KING) {
                        mv = mg(P_PST_KING + idx);
                        ev = eg(P_PST_KING + idx);
                    }
                    out << "S(" << std::setw(4) << mv << "," << std::setw(4) << ev << ")";
                    if (idx < 63) out << ", ";
                }
                out << "\n";
            }
            out << "        }" << (pt + 1 < PIECE_TYPE_NB ? "," : "") << "\n";
        }
        out << "    }" << (b + 1 < NUM_KING_BUCKETS ? "," : "") << "\n";
    }
    out << "};\n\n";

    auto emit_s = [&](const char* name, int p) {
        out << "constexpr int32_t " << name << " = S(" << mg(p) << ", " << eg(p) << ");\n";
    };

    emit_s("DOUBLED_PAWN", P_DOUBLED_PAWN);
    emit_s("DOUBLED_ISOLATED_PAWN", P_DOUBLED_ISOLATED_PAWN);
    emit_s("ISOLATED_PAWN", P_ISOLATED_PAWN);
    emit_s("ISOLATED_SEMIOPEN", P_ISOLATED_SEMIOPEN);
    emit_s("BACKWARD_PAWN", P_BACKWARD_PAWN);
    emit_s("BACKWARD_SEMIOPEN", P_BACKWARD_SEMIOPEN);
    emit_s("WEAK_UNOPPOSED_PAWN", P_WEAK_UNOPPOSED_PAWN);
    out << "\n";

    auto emit_s_arr = [&](const char* name, int base, int len) {
        out << "constexpr int32_t " << name << "[" << len << "] = {\n    ";
        for (int i = 0; i < len; ++i) {
            out << "S(" << mg(base + i) << ", " << eg(base + i) << ")";
            if (i + 1 < len) out << ", ";
            if ((i + 1) % 7 == 0 && i + 1 < len) out << "\n    ";
        }
        out << "\n};\n\n";
    };

    emit_s_arr("CONNECTED_PAWN", P_CONNECTED_PAWN, 8);
    emit_s_arr("PHALANX_PAWN", P_PHALANX_PAWN, 8);
    emit_s_arr("CANDIDATE_PASSED", P_CANDIDATE_PASSED, 8);
    emit_s_arr("PASSED_RANK", P_PASSED_RANK, 8);

    emit_s("PASSED_PROTECTED", P_PASSED_PROTECTED);
    emit_s("PASSED_CONNECTED", P_PASSED_CONNECTED);
    emit_s("PASSED_NOT_BLOCKED", P_PASSED_NOT_BLOCKED);
    emit_s("PASSED_SAFE_ADVANCE", P_PASSED_SAFE_ADVANCE);
    emit_s("PASSED_FREE_PATH", P_PASSED_FREE_PATH);
    emit_s("PASSED_SUPPORTED_STOP", P_PASSED_SUPPORTED_STOP);
    emit_s("PASSED_BLOCKADED", P_PASSED_BLOCKADED);
    emit_s("PASSED_ROOK_BEHIND_OWN", P_PASSED_ROOK_BEHIND_OWN);
    emit_s("PASSED_ROOK_BEHIND_ENEMY", P_PASSED_ROOK_BEHIND_ENEMY);
    out << "constexpr int PASSED_KING_DIST_ENEMY_EG = " << eg(P_PASSED_KING_DIST_ENEMY) << ";\n";
    out << "constexpr int PASSED_KING_DIST_OWN_EG   = " << eg(P_PASSED_KING_DIST_OWN) << ";\n";
    emit_s("PASSED_OUTSIDE", P_PASSED_OUTSIDE);
    emit_s("PASSED_CLEAR_PATH", P_PASSED_CLEAR_PATH);
    emit_s("PASSED_SAFE_PATH", P_PASSED_SAFE_PATH);
    emit_s("PASSED_BLOCKED_OWN", P_PASSED_BLOCKED_OWN);
    out << "\n";

    emit_s_arr("KNIGHT_MOB", P_KNIGHT_MOB, 9);
    emit_s_arr("BISHOP_MOB", P_BISHOP_MOB, 14);
    emit_s_arr("ROOK_MOB", P_ROOK_MOB, 15);
    emit_s_arr("QUEEN_MOB", P_QUEEN_MOB, 28);

    emit_s("BISHOP_PAIR", P_BISHOP_PAIR);
    emit_s("BISHOP_OUTPOST", P_BISHOP_OUTPOST);
    emit_s("BISHOP_LONG_DIAG", P_BISHOP_LONG_DIAG);
    emit_s("BISHOP_TRAPPED", P_BISHOP_TRAPPED);
    emit_s("ROOK_OPEN_FILE", P_ROOK_OPEN_FILE);
    emit_s("ROOK_SEMIOPEN_FILE", P_ROOK_SEMIOPEN_FILE);
    emit_s("ROOK_ON_SEVENTH", P_ROOK_ON_SEVENTH);
    emit_s("ROOK_CONNECTED", P_ROOK_CONNECTED);
    emit_s("ROOK_TRAPPED", P_ROOK_TRAPPED);
    emit_s("ROOK_ON_QUEEN_FILE", P_ROOK_ON_QUEEN_FILE);
    emit_s("ROOK_ON_KING_FILE_OPEN", P_ROOK_ON_KING_FILE_OPEN);
    emit_s("ROOK_DOUBLED_FILE", P_ROOK_DOUBLED_FILE);
    emit_s("KNIGHT_OUTPOST", P_KNIGHT_OUTPOST);
    emit_s("KNIGHT_OUTPOST_CTR", P_KNIGHT_OUTPOST_CTR);
    emit_s("MINOR_BEHIND_PAWN", P_MINOR_BEHIND_PAWN);
    emit_s("KNIGHT_PAWN_ADJ", P_KNIGHT_PAWN_ADJ);
    emit_s("ROOK_PAWN_ADJ", P_ROOK_PAWN_ADJ);
    emit_s("BAD_BISHOP_SAME_PAWN", P_BAD_BISHOP_SAME_PAWN);
    emit_s("BAD_BISHOP_BLOCKED_CTR", P_BAD_BISHOP_BLOCKED_CTR);
    out << "constexpr int SPACE_WEIGHT_MG = " << mg(P_SPACE_BONUS) << ";\n";
    emit_s("TEMPO_BONUS", P_TEMPO_BONUS);
    out << "\n";

    emit_s("BISHOP_PAIR_OPEN", P_BISHOP_PAIR_OPEN);
    out << "constexpr int KNIGHT_OUTPOST_UNSUP_MG = " << mg(P_KNIGHT_OUTPOST_UNSUP) << ";\n";
    out << "constexpr int BISHOP_OUTPOST_UNSUP_MG = " << mg(P_BISHOP_OUTPOST_UNSUP) << ";\n";
    emit_s("KNIGHT_REACH_OUTPOST", P_KNIGHT_REACH_OUTPOST);
    out << "constexpr int CASTLING_RIGHT_K_MG = " << mg(P_CASTLING_RIGHT_K) << ";\n";
    out << "constexpr int CASTLING_RIGHT_Q_MG = " << mg(P_CASTLING_RIGHT_Q) << ";\n";
    emit_s("KING_PAWNLESS_FLANK", P_KING_PAWNLESS_FLANK);
    out << "\n";

    emit_s("THREAT_PAWN_KNIGHT", P_THREAT_PAWN_KNIGHT);
    emit_s("THREAT_PAWN_BISHOP", P_THREAT_PAWN_BISHOP);
    emit_s("THREAT_PAWN_ROOK", P_THREAT_PAWN_ROOK);
    emit_s("THREAT_PAWN_QUEEN", P_THREAT_PAWN_QUEEN);
    emit_s("THREAT_PAWN_PUSH", P_THREAT_PAWN_PUSH);
    emit_s("THREAT_MINOR_PAWN", P_THREAT_MINOR_PAWN);
    emit_s("THREAT_MINOR_KNIGHT", P_THREAT_MINOR_KNIGHT);
    emit_s("THREAT_MINOR_BISHOP", P_THREAT_MINOR_BISHOP);
    emit_s("THREAT_MINOR_ROOK", P_THREAT_MINOR_ROOK);
    emit_s("THREAT_MINOR_QUEEN", P_THREAT_MINOR_QUEEN);
    emit_s("THREAT_ROOK_PAWN", P_THREAT_ROOK_PAWN);
    emit_s("THREAT_ROOK_MINOR", P_THREAT_ROOK_MINOR);
    emit_s("THREAT_ROOK_QUEEN", P_THREAT_ROOK_QUEEN);
    emit_s("THREAT_HANGING_PC", P_THREAT_HANGING_PC);
    emit_s("THREAT_HANGING_MULTI", P_THREAT_HANGING_MULTI);
    emit_s("THREAT_HANGING_PAWN", P_THREAT_HANGING_PAWN);
    emit_s("THREAT_WEAK_MINOR", P_THREAT_WEAK_MINOR);
    emit_s("THREAT_KING_ATTACK", P_THREAT_KING_ATTACK);
    out << "constexpr int THREAT_RESTRICTED_MG = " << mg(P_THREAT_RESTRICTED) << ";\n";
    out << "constexpr int THREAT_KNIGHT_ON_QUEEN_MG = " << mg(P_THREAT_KNIGHT_ON_QUEEN) << ";\n";
    out << "\n";

    out << "constexpr int SHIELD_MISS_CTR_MG  = " << mg(P_SHIELD_MISS_CTR) << ";\n";
    out << "constexpr int SHIELD_MISS_SIDE_MG = " << mg(P_SHIELD_MISS_SIDE) << ";\n";
    out << "constexpr int SHIELD_OPEN_FILE_MG = " << mg(P_SHIELD_OPEN_FILE) << ";\n";
    out << "constexpr int SHIELD_DIST_1_MG    = " << mg(P_SHIELD_DIST_1) << ";\n";
    out << "constexpr int SHIELD_DIST_2_MG    = " << mg(P_SHIELD_DIST_2) << ";\n";
    out << "constexpr int SHIELD_DIST_3_MG    = " << mg(P_SHIELD_DIST_3) << ";\n";
    out << "constexpr int SHIELD_DIST_FAR_MG  = " << mg(P_SHIELD_DIST_FAR) << ";\n";
    out << "constexpr int STORM_RANK_2_MG     = " << mg(P_STORM_RANK_2) << ";\n";
    out << "constexpr int STORM_RANK_3_MG     = " << mg(P_STORM_RANK_3) << ";\n";
    out << "constexpr int STORM_RANK_4_MG     = " << mg(P_STORM_RANK_4) << ";\n";
    out << "constexpr int STORM_BLOCKED_2_MG  = " << mg(P_STORM_BLOCKED_2) << ";\n";
    out << "constexpr int STORM_BLOCKED_3_MG  = " << mg(P_STORM_BLOCKED_3) << ";\n";
    out << "constexpr int STORM_BLOCKED_4_MG  = " << mg(P_STORM_BLOCKED_4) << ";\n\n";

    out << "constexpr int KS_W_KNIGHT         = " << ks(KS_KNIGHT) << ";\n";
    out << "constexpr int KS_W_BISHOP         = " << ks(KS_BISHOP) << ";\n";
    out << "constexpr int KS_W_ROOK           = " << ks(KS_ROOK) << ";\n";
    out << "constexpr int KS_W_QUEEN          = " << ks(KS_QUEEN) << ";\n";
    out << "constexpr int KS_W_OPEN_NEAR      = " << ks(KS_OPEN_NEAR) << ";\n";
    out << "constexpr int KS_W_SEMI_NEAR      = " << ks(KS_SEMI_NEAR) << ";\n";
    out << "constexpr int KS_W_N_CHK          = " << ks(KS_N_CHK) << ";\n";
    out << "constexpr int KS_W_B_CHK          = " << ks(KS_B_CHK) << ";\n";
    out << "constexpr int KS_W_R_CHK          = " << ks(KS_R_CHK) << ";\n";
    out << "constexpr int KS_W_Q_CHK          = " << ks(KS_Q_CHK) << ";\n";
    out << "constexpr int KS_W_Q_CONTACT      = " << ks(KS_Q_CONTACT) << ";\n";
    out << "constexpr int KS_W_R_CONTACT      = " << ks(KS_R_CONTACT) << ";\n";
    out << "constexpr int KS_W_WEAK_SQ        = " << ks(KS_WEAK_SQ) << ";\n";
    out << "constexpr int KS_W_DEFENDER       = " << ks(KS_DEFENDER) << ";\n";
    out << "constexpr int KS_W_NO_QUEEN       = " << ks(KS_NO_QUEEN) << ";\n";
    out << "constexpr int KS_W_UNSAFE_CHK     = " << ks(KS_UNSAFE_CHK) << ";\n";
    out << "constexpr int KS_W_FLANK_ATT      = " << ks(KS_FLANK_ATT) << ";\n";
    out << "constexpr int KS_W_BASE           = " << ks(KS_BASE) << ";\n\n";
    out << "constexpr int INIT_BOTH_FLANKS_EG = " << ini(INIT_BOTH_FLANKS) << ";\n";
    out << "constexpr int INIT_PAWN_BONUS_EG  = " << ini(INIT_PAWN_BONUS) << ";\n";
    out << "constexpr int INIT_PAWN_EG_BONUS  = " << ini(INIT_PAWN_EG) << ";\n";
}

void write_weights_raw(const std::string& path, const std::vector<double>& w) {
    std::ofstream out(path);
    out << std::setprecision(10);
    for (double v : w) out << v << "\n";
}

bool load_weights_raw(const std::string& path, std::vector<double>& w) {
    std::ifstream in(path);
    if (!in) return false;
    w.clear();
    double v;
    while (in >> v) w.push_back(v);
    return w.size() == TOTAL_PARAMS;
}

} // namespace

int main(int argc, char** argv) {
    bb::init();
    zobrist::init();

    std::string epd_path;
    std::string out_inc = "/tmp/vijo-v0120-epd/eval_weights.inc";
    std::string out_raw = "/tmp/vijo-v0120-epd/texel_v0120_weights.txt";
    std::string out_json = "/tmp/vijo-v0120-epd/texel_v0120_summary.json";
    std::string verify_weights_path;
    int epochs = 120;
    int threads = 2;
    int verify_parity = 0;
    double lr = 1.6;
    double l2 = 1.5e-9;
    double l2_kb = 5.0e-9;
    double eval_blend = 0.75;
    double sf_scale = 400.0;
    double fixed_K = 315.0;
    bool skip_see_filter = false;
    bool measure_eval_cpp_val = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (arg == "--epd") epd_path = next();
        else if (arg == "--out-inc") out_inc = next();
        else if (arg == "--out-raw") out_raw = next();
        else if (arg == "--out-json") out_json = next();
        else if (arg == "--epochs") epochs = std::stoi(next());
        else if (arg == "--threads") threads = std::clamp(std::stoi(next()), 1, 3);
        else if (arg == "--lr") lr = std::stod(next());
        else if (arg == "--l2") l2 = std::stod(next());
        else if (arg == "--l2-kb") l2_kb = std::stod(next());
        else if (arg == "--eval-blend") eval_blend = std::stod(next());
        else if (arg == "--sf-scale") sf_scale = std::stod(next());
        else if (arg == "--K") fixed_K = std::stod(next());
        else if (arg == "--skip-see-filter") skip_see_filter = true;
        else if (arg == "--measure-eval-cpp-val") measure_eval_cpp_val = true;
        else if (arg == "--verify-parity") verify_parity = std::stoi(next());
        else if (arg == "--weights-raw") verify_weights_path = next();
    }

    if (epd_path.empty()) {
        std::cerr << "Usage: texel_tune --epd <path> [--epochs 120] [--threads 2] [--verify-parity N]\n";
        return 1;
    }

    std::vector<double> w_prior, w_v0110;
    std::vector<uint8_t> frozen;
    init_v0110_weights(w_prior, frozen);
    w_v0110 = w_prior;

    // Parity verification mode: compare Evaluator::evaluate() against forward_sample(rounded_w)
    if (verify_parity > 0) {
        std::vector<double> w = w_prior;
        if (!verify_weights_path.empty()) {
            if (!load_weights_raw(verify_weights_path, w)) {
                std::cerr << "Failed to load weights from " << verify_weights_path << "\n";
                return 1;
            }
            for (double& v : w) v = std::round(v);
        }

        std::ifstream fin(epd_path);
        if (!fin) {
            std::cerr << "Failed to open " << epd_path << "\n";
            return 1;
        }
        Evaluator ev;
        std::vector<SparseFeat> pool;
        pool.reserve(128);
        std::string line;
        int checked = 0;
        int max_diff = 0;
        double sum_diff = 0.0;
        int over2 = 0;
        std::string worst_fen;
        int worst_ev = 0, worst_tr = 0;

        while (std::getline(fin, line) && checked < verify_parity) {
            if (line.empty()) continue;
            size_t p1 = line.find('|');
            std::string fen = (p1 == std::string::npos) ? line : line.substr(0, p1);
            Position pos;
            if (!pos.set_fen(fen)) continue;

            pool.clear();
            Sample s;
            extract_features(pos, s, pool);
            EvalTrace tr = forward_sample(s, pool, w, true);
            int tr_cp = static_cast<int>(std::trunc(tr.final_score));
            if (pos.side_to_move() == BLACK) tr_cp = -tr_cp;

            ev.clear_pawn_hash();
            int ev_cp = ev.evaluate(pos);
            int diff = std::abs(ev_cp - tr_cp);
            if (diff > max_diff) {
                max_diff = diff;
                worst_fen = fen;
                worst_ev = ev_cp;
                worst_tr = tr_cp;
            }
            if (diff > 2) ++over2;
            sum_diff += diff;
            ++checked;
        }
        std::cout << "PARITY checked=" << checked
                  << " max_diff=" << max_diff
                  << " mean_diff=" << std::fixed << std::setprecision(3) << (checked ? sum_diff / checked : 0.0)
                  << " over_2cp=" << over2 << "\n";
        if (max_diff > 2) {
            std::cout << "WORST fen=" << worst_fen << " eval=" << worst_ev << " tuner=" << worst_tr << "\n";
            return 2;
        }
        return 0;
    }

    // Load dataset & extract sparse features
    std::ifstream fin(epd_path);
    if (!fin) {
        std::cerr << "Cannot open EPD file: " << epd_path << "\n";
        return 1;
    }

    std::vector<Sample> samples;
    std::vector<SparseFeat> pool;
    samples.reserve(1150000);
    pool.reserve(1150000ULL * 88ULL);

    Evaluator base_ev;
    Metrics eval_cpp_val;
    size_t lines_read = 0;
    size_t skipped_see = 0;
    size_t train_cnt = 0;
    size_t val_cnt = 0;
    std::array<size_t, NUM_KING_BUCKETS> bucket_counts{};

    std::string line;
    Position pos;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        ++lines_read;
        size_t p1 = line.find('|');
        if (p1 == std::string::npos) continue;
        size_t p2 = line.find('|', p1 + 1);
        if (p2 == std::string::npos) continue;
        size_t p3 = line.find('|', p2 + 1);
        if (p3 == std::string::npos) continue;

        std::string fen = line.substr(0, p1);
        int eval_cp = std::stoi(line.substr(p1 + 1, p2 - p1 - 1));
        float res = std::stof(line.substr(p2 + 1, p3 - p2 - 1));
        int game_idx = std::stoi(line.substr(p3 + 1));

        if (!pos.set_fen(fen)) continue;
        if (!skip_see_filter && !is_tactically_quiet(pos)) {
            ++skipped_see;
            continue;
        }

        Sample s;
        s.eval_cp = static_cast<int16_t>(std::clamp(eval_cp, -15000, 15000));
        s.result = res;
        double sf_wdl = sigmoid(static_cast<double>(eval_cp) / sf_scale);
        s.target = static_cast<float>(eval_blend * sf_wdl + (1.0 - eval_blend) * static_cast<double>(res));
        s.is_val = (game_idx % 10 == 0) ? 1 : 0;

        if (measure_eval_cpp_val && s.is_val) {
            int ev_cp = base_ev.evaluate(pos);
            if (pos.side_to_move() == BLACK) ev_cp = -ev_cp;
            double p = sigmoid(static_cast<double>(ev_cp) / (fixed_K > 0.0 ? fixed_K : 315.0));
            eval_cpp_val.bce += compute_bce(s.target, p);
            double d = p - s.target;
            eval_cpp_val.mse += d * d;
            double dcp = static_cast<double>(ev_cp) - static_cast<double>(s.eval_cp);
            eval_cpp_val.rmse_cp += dcp * dcp;
            eval_cpp_val.mean_abs_pred += std::abs(static_cast<double>(ev_cp));
            eval_cpp_val.mean_abs_sf += std::abs(static_cast<double>(s.eval_cp));
            ++eval_cpp_val.count;
        }

        ++bucket_counts[king_bucket(WHITE, pos.king_sq(WHITE))];
        ++bucket_counts[king_bucket(BLACK, pos.king_sq(BLACK))];
        extract_features(pos, s, pool);
        samples.push_back(s);
        if (s.is_val) ++val_cnt;
        else ++train_cnt;
    }

    if (measure_eval_cpp_val && eval_cpp_val.count > 0) {
        double inv = 1.0 / static_cast<double>(eval_cpp_val.count);
        eval_cpp_val.bce *= inv;
        eval_cpp_val.mse *= inv;
        eval_cpp_val.rmse_cp = std::sqrt(eval_cpp_val.rmse_cp * inv);
        eval_cpp_val.mean_abs_pred *= inv;
        eval_cpp_val.mean_abs_sf *= inv;
    }

    std::cout << "Loaded " << samples.size() << " quiet positions (from " << lines_read
              << " lines, SEE-filtered=" << skipped_see
              << ", train=" << train_cnt << ", val=" << val_cnt
              << ", sparse_nnz=" << pool.size() << ")\n"
              << "King bucket counts (sides): B0=" << bucket_counts[0]
              << " B1=" << bucket_counts[1]
              << " B2=" << bucket_counts[2]
              << " B3=" << bucket_counts[3] << "\n" << std::flush;

    if (train_cnt < 1000 || val_cnt < 100) {
        std::cerr << "Insufficient samples!\n";
        return 1;
    }

    double K = (fixed_K > 0.0) ? fixed_K : find_optimal_K(samples, pool, w_v0110, threads);
    Metrics init_tr = evaluate_split(samples, pool, w_v0110, K, false, threads);
    Metrics init_va = evaluate_split(samples, pool, w_v0110, K, true, threads);

    std::cout << std::fixed << std::setprecision(2)
              << "Calibrated K: " << K << " | TOTAL_PARAMS=" << TOTAL_PARAMS << "\n"
              << std::setprecision(6)
              << "Baseline v0.11.0 (tuner init) | train_bce=" << init_tr.bce << " val_bce=" << init_va.bce
              << " | val_mse=" << init_va.mse
              << " | val_rmse_cp=" << std::setprecision(1) << init_va.rmse_cp
              << " | mean|pred|=" << init_va.mean_abs_pred
              << " mean|sf|=" << init_va.mean_abs_sf << "\n" << std::flush;
    if (measure_eval_cpp_val && eval_cpp_val.count > 0) {
        std::cout << std::fixed << std::setprecision(6)
                  << "Baseline v0.11.0 (eval.cpp exact) | val_bce=" << eval_cpp_val.bce
                  << " | val_mse=" << eval_cpp_val.mse
                  << " | val_rmse_cp=" << std::setprecision(1) << eval_cpp_val.rmse_cp
                  << " | mean|pred|=" << eval_cpp_val.mean_abs_pred << "\n" << std::flush;
    }

    // Adam optimization with mild L2 regularization towards priors (stronger L2 on delta_kb)
    std::vector<double> w = w_prior;
    std::vector<double> best_w = w_v0110;
    double best_val_bce = init_va.bce;

    std::vector<double> m1(TOTAL_PARAMS, 0.0);
    std::vector<double> m2(TOTAL_PARAMS, 0.0);
    constexpr double BETA1 = 0.9;
    constexpr double BETA2 = 0.999;
    constexpr double EPS = 1e-8;

    // Pre-build train index list for clean parallel gradient computation
    std::vector<uint32_t> train_indices;
    train_indices.reserve(train_cnt);
    for (uint32_t i = 0; i < samples.size(); ++i) {
        if (!samples[i].is_val) train_indices.push_back(i);
    }

    // Minibatching (16 batches per epoch) for fast convergence across 1,200+ params
    const int n_batches = 16;
    const double pi = 3.14159265358979323846;
    int step = 0;
    const int total_steps = epochs * n_batches;

    std::vector<std::vector<double>> thread_grads(threads, std::vector<double>(TOTAL_PARAMS, 0.0));
    std::vector<double> grad(TOTAL_PARAMS, 0.0);

    for (int ep = 1; ep <= epochs; ++ep) {
        for (int b = 0; b < n_batches; ++b) {
            ++step;
            size_t b_lo = (train_indices.size() * static_cast<size_t>(b)) / static_cast<size_t>(n_batches);
            size_t b_hi = (train_indices.size() * static_cast<size_t>(b + 1)) / static_cast<size_t>(n_batches);
            size_t b_len = b_hi - b_lo;

            auto grad_worker = [&](int tid) {
                auto& g = thread_grads[tid];
                std::fill(g.begin(), g.end(), 0.0);
                size_t lo = b_lo + (b_len * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
                size_t hi = b_lo + (b_len * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);

                for (size_t idx = lo; idx < hi; ++idx) {
                    const Sample& s = samples[train_indices[idx]];
                    EvalTrace tr = forward_sample(s, pool, w);
                    double p = sigmoid(tr.final_score / K);
                    // d(BCE)/d(final_score) = (p - target) / K
                    double d_final = (p - static_cast<double>(s.target)) / K;
                    double d_tapered = d_final * static_cast<double>(s.hmc_scale);
                    double d_mg = d_tapered * (static_cast<double>(s.mg_phase) / static_cast<double>(MAX_PHASE));
                    double d_eg = d_tapered * (static_cast<double>(s.eg_phase) / static_cast<double>(MAX_PHASE)) * tr.eg_mult;

                    const SparseFeat* f = pool.data() + s.feat_offset;
                    for (uint16_t j = 0; j < s.feat_count; ++j) {
                        int pid = f[j].id;
                        double c = static_cast<double>(f[j].coeff);
                        g[mg_idx(pid)] += d_mg * c;
                        g[eg_idx(pid)] += d_eg * c;
                    }

                    // King safety chain rule
                    for (int ci = 0; ci < COLOR_NB; ++ci) {
                        double du = tr.ks_du_scale[ci];
                        if (du == 0.0) continue;
                        double d_u = (d_mg + d_eg / 6.0) * du;
                        const KsSideInfo& ks = s.ks[ci];
                        for (int k = 0; k < NUM_KS; ++k) {
                            if (ks.counts[k]) {
                                g[ks_idx(k)] += d_u * static_cast<double>(ks.counts[k]);
                            }
                        }
                    }

                    // Endgame initiative chain rule
                    if (tr.init_sign != 0.0) {
                        double d_ini = d_eg * tr.init_sign;
                        if (s.has_both_flanks) g[init_idx(INIT_BOTH_FLANKS)] += d_ini;
                        if (s.total_pawns) g[init_idx(INIT_PAWN_BONUS)] += d_ini * static_cast<double>(s.total_pawns);
                        if (s.mg_phase == 0) g[init_idx(INIT_PAWN_EG)] += d_ini;
                    }
                }
            };

            if (threads == 1) {
                grad_worker(0);
            } else {
                std::vector<std::thread> ts;
                for (int t = 0; t < threads; ++t) ts.emplace_back(grad_worker, t);
                for (auto& th : ts) th.join();
            }

            double inv_n = 1.0 / static_cast<double>(b_len);
            double cos_lr = lr * (0.03 + 0.97 * 0.5 * (1.0 + std::cos(pi * static_cast<double>(step) / static_cast<double>(total_steps))));
            double b1_corr = 1.0 - std::pow(BETA1, step);
            double b2_corr = 1.0 - std::pow(BETA2, step);

            const int kb_p_start = mg_idx(P_KB_DELTA_BASE);
            const int kb_p_end = NUM_TAPERED * 2;
            for (int p = 0; p < TOTAL_PARAMS; ++p) {
                if (frozen[p]) continue;
                double gp = 0.0;
                for (int t = 0; t < threads; ++t) gp += thread_grads[t][p];
                double reg = (p >= kb_p_start && p < kb_p_end) ? l2_kb : l2;
                gp = gp * inv_n + 2.0 * reg * (w[p] - w_prior[p]);

                m1[p] = BETA1 * m1[p] + (1.0 - BETA1) * gp;
                m2[p] = BETA2 * m2[p] + (1.0 - BETA2) * gp * gp;
                double mhat = m1[p] / b1_corr;
                double vhat = m2[p] / b2_corr;
                w[p] -= cos_lr * mhat / (std::sqrt(vhat) + EPS);
            }

            // Clamp king-bucket PSQT deltas to prevent overfitting on rare squares
            for (int p = kb_p_start; p < kb_p_end; ++p) {
                w[p] = std::clamp(w[p], -120.0, 120.0);
            }

            // Clamp non-linear king safety and structural parameters to physically sane bounds
            for (int k = 0; k <= KS_WEAK_SQ; ++k) {
                w[ks_idx(k)] = std::clamp(w[ks_idx(k)], 0.0, 110.0);
            }
            w[ks_idx(KS_QUEEN)]      = std::clamp(w[ks_idx(KS_QUEEN)], 7.0, 60.0);
            w[ks_idx(KS_DEFENDER)]   = std::clamp(w[ks_idx(KS_DEFENDER)], -30.0, 0.0);
            w[ks_idx(KS_NO_QUEEN)]   = std::clamp(w[ks_idx(KS_NO_QUEEN)], -30.0, 0.0);
            w[ks_idx(KS_UNSAFE_CHK)] = std::clamp(w[ks_idx(KS_UNSAFE_CHK)], 0.0, 45.0);
            w[ks_idx(KS_FLANK_ATT)]  = std::clamp(w[ks_idx(KS_FLANK_ATT)], 0.0, 25.0);
            w[ks_idx(KS_BASE)]       = std::clamp(w[ks_idx(KS_BASE)], -20.0, 20.0);

            w[init_idx(INIT_BOTH_FLANKS)] = std::clamp(w[init_idx(INIT_BOTH_FLANKS)], 0.0, 35.0);
            w[init_idx(INIT_PAWN_BONUS)]  = std::clamp(w[init_idx(INIT_PAWN_BONUS)], 0.0, 6.0);
            w[init_idx(INIT_PAWN_EG)]     = std::clamp(w[init_idx(INIT_PAWN_EG)], 0.0, 45.0);

            // Keep material scale tightly calibrated to search.cpp pruning margins (v0.10.0 scale)
            w[mg_idx(P_MAT_BASE + 0)] = std::clamp(w[mg_idx(P_MAT_BASE + 0)], 96.0, 106.0);
            w[eg_idx(P_MAT_BASE + 0)] = std::clamp(w[eg_idx(P_MAT_BASE + 0)], 138.0, 150.0);
            w[mg_idx(P_MAT_BASE + 1)] = std::clamp(w[mg_idx(P_MAT_BASE + 1)], 348.0, 368.0);
            w[eg_idx(P_MAT_BASE + 1)] = std::clamp(w[eg_idx(P_MAT_BASE + 1)], 362.0, 386.0);
            w[mg_idx(P_MAT_BASE + 2)] = std::clamp(w[mg_idx(P_MAT_BASE + 2)], 354.0, 376.0);
            w[eg_idx(P_MAT_BASE + 2)] = std::clamp(w[eg_idx(P_MAT_BASE + 2)], 398.0, 422.0);
            w[mg_idx(P_MAT_BASE + 3)] = std::clamp(w[mg_idx(P_MAT_BASE + 3)], 492.0, 516.0);
            w[eg_idx(P_MAT_BASE + 3)] = std::clamp(w[eg_idx(P_MAT_BASE + 3)], 624.0, 655.0);
            w[mg_idx(P_MAT_BASE + 4)] = std::clamp(w[mg_idx(P_MAT_BASE + 4)], 1115.0, 1155.0);
            w[eg_idx(P_MAT_BASE + 4)] = std::clamp(w[eg_idx(P_MAT_BASE + 4)], 1072.0, 1115.0);
            w[mg_idx(P_SPACE_BONUS)]  = std::clamp(w[mg_idx(P_SPACE_BONUS)], 0.0, 14.0);
            w[mg_idx(P_BISHOP_TRAPPED)] = std::clamp(w[mg_idx(P_BISHOP_TRAPPED)], -200.0, -80.0);
            w[eg_idx(P_BISHOP_TRAPPED)] = std::clamp(w[eg_idx(P_BISHOP_TRAPPED)], -200.0, -80.0);
            w[mg_idx(P_CASTLING_RIGHT_K)]  = std::clamp(w[mg_idx(P_CASTLING_RIGHT_K)], 0.0, 40.0);
            w[mg_idx(P_CASTLING_RIGHT_Q)]  = std::clamp(w[mg_idx(P_CASTLING_RIGHT_Q)], 0.0, 40.0);
            w[mg_idx(P_THREAT_RESTRICTED)] = std::clamp(w[mg_idx(P_THREAT_RESTRICTED)], 0.0, 15.0);
            w[mg_idx(P_THREAT_KNIGHT_ON_QUEEN)] = std::clamp(w[mg_idx(P_THREAT_KNIGHT_ON_QUEEN)], 0.0, 40.0);
            w[mg_idx(P_KNIGHT_OUTPOST_UNSUP)] = std::clamp(w[mg_idx(P_KNIGHT_OUTPOST_UNSUP)], 0.0, 35.0);
            w[mg_idx(P_BISHOP_OUTPOST_UNSUP)] = std::clamp(w[mg_idx(P_BISHOP_OUTPOST_UNSUP)], 0.0, 35.0);
            // Enforce unblocked pawn storm <= blocked pawn storm <= 0
            w[mg_idx(P_STORM_BLOCKED_2)] = std::clamp(w[mg_idx(P_STORM_BLOCKED_2)], -25.0, 0.0);
            w[mg_idx(P_STORM_BLOCKED_3)] = std::clamp(w[mg_idx(P_STORM_BLOCKED_3)], -15.0, 0.0);
            w[mg_idx(P_STORM_BLOCKED_4)] = std::clamp(w[mg_idx(P_STORM_BLOCKED_4)], -8.0, 0.0);
            w[mg_idx(P_STORM_RANK_2)]    = std::min(w[mg_idx(P_STORM_RANK_2)], w[mg_idx(P_STORM_BLOCKED_2)]);
            w[mg_idx(P_STORM_RANK_3)]    = std::min(w[mg_idx(P_STORM_RANK_3)], w[mg_idx(P_STORM_BLOCKED_3)]);
            w[mg_idx(P_STORM_RANK_4)]    = std::min(w[mg_idx(P_STORM_RANK_4)], w[mg_idx(P_STORM_BLOCKED_4)]);
        }

        if (ep % 10 == 0 || ep == epochs) {
            Metrics tr_m = evaluate_split(samples, pool, w, K, false, threads);
            Metrics va_m = evaluate_split(samples, pool, w, K, true, threads);
            if (va_m.bce < best_val_bce) {
                best_val_bce = va_m.bce;
                best_w = w;
            }
            std::cout << "Epoch " << std::setw(3) << ep
                      << " | train_bce=" << std::fixed << std::setprecision(6) << tr_m.bce
                      << " val_bce=" << va_m.bce
                      << " (delta=" << std::showpos << (va_m.bce - init_va.bce) << std::noshowpos << ")"
                      << " | val_rmse_cp=" << std::setprecision(1) << va_m.rmse_cp
                      << " | mean|pred|=" << va_m.mean_abs_pred << "\n" << std::flush;
        }
    }

    // Evaluate integer-rounded best weights (exact match to C++ constexpr int tables)
    std::vector<double> w_round = best_w;
    for (double& v : w_round) v = std::round(v);
    Metrics fin_tr = evaluate_split(samples, pool, w_round, K, false, threads);
    Metrics fin_va = evaluate_split(samples, pool, w_round, K, true, threads);

    std::cout << "\n=== FINAL ROUNDED v0.12.0 EVAL V4 (KB-PSQT) WEIGHTS ===\n"
              << std::fixed << std::setprecision(6)
              << "Train BCE: " << init_tr.bce << " -> " << fin_tr.bce
              << " (delta=" << std::showpos << (fin_tr.bce - init_tr.bce) << std::noshowpos << ")\n"
              << "Val   BCE: " << init_va.bce << " -> " << fin_va.bce
              << " (delta=" << std::showpos << (fin_va.bce - init_va.bce) << std::noshowpos << ")\n"
              << "Val   MSE: " << init_va.mse << " -> " << fin_va.mse
              << " (delta=" << std::showpos << (fin_va.mse - init_va.mse) << std::noshowpos << ")\n"
              << std::setprecision(1)
              << "Val RMSE : " << init_va.rmse_cp << " cp -> " << fin_va.rmse_cp << " cp\n"
              << "Piece values (MG/EG): "
              << "P=" << static_cast<int>(w_round[mg_idx(0)]) << "/" << static_cast<int>(w_round[eg_idx(0)]) << " "
              << "N=" << static_cast<int>(w_round[mg_idx(1)]) << "/" << static_cast<int>(w_round[eg_idx(1)]) << " "
              << "B=" << static_cast<int>(w_round[mg_idx(2)]) << "/" << static_cast<int>(w_round[eg_idx(2)]) << " "
              << "R=" << static_cast<int>(w_round[mg_idx(3)]) << "/" << static_cast<int>(w_round[eg_idx(3)]) << " "
              << "Q=" << static_cast<int>(w_round[mg_idx(4)]) << "/" << static_cast<int>(w_round[eg_idx(4)]) << "\n"
              << "Pos v3: BPairOpen=" << static_cast<int>(w_round[mg_idx(P_BISHOP_PAIR_OPEN)]) << "/" << static_cast<int>(w_round[eg_idx(P_BISHOP_PAIR_OPEN)])
              << " NOutU=" << static_cast<int>(w_round[mg_idx(P_KNIGHT_OUTPOST_UNSUP)])
              << " BOutU=" << static_cast<int>(w_round[mg_idx(P_BISHOP_OUTPOST_UNSUP)])
              << " NReach=" << static_cast<int>(w_round[mg_idx(P_KNIGHT_REACH_OUTPOST)]) << "/" << static_cast<int>(w_round[eg_idx(P_KNIGHT_REACH_OUTPOST)])
              << " CastleK/Q=" << static_cast<int>(w_round[mg_idx(P_CASTLING_RIGHT_K)]) << "/" << static_cast<int>(w_round[mg_idx(P_CASTLING_RIGHT_Q)])
              << " PawnlessFlk=" << static_cast<int>(w_round[mg_idx(P_KING_PAWNLESS_FLANK)]) << "/" << static_cast<int>(w_round[eg_idx(P_KING_PAWNLESS_FLANK)]) << "\n"
              << "Threats v3: PN=" << static_cast<int>(w_round[mg_idx(P_THREAT_PAWN_KNIGHT)]) << "/" << static_cast<int>(w_round[eg_idx(P_THREAT_PAWN_KNIGHT)])
              << " PB=" << static_cast<int>(w_round[mg_idx(P_THREAT_PAWN_BISHOP)]) << "/" << static_cast<int>(w_round[eg_idx(P_THREAT_PAWN_BISHOP)])
              << " MN=" << static_cast<int>(w_round[mg_idx(P_THREAT_MINOR_KNIGHT)]) << "/" << static_cast<int>(w_round[eg_idx(P_THREAT_MINOR_KNIGHT)])
              << " MB=" << static_cast<int>(w_round[mg_idx(P_THREAT_MINOR_BISHOP)]) << "/" << static_cast<int>(w_round[eg_idx(P_THREAT_MINOR_BISHOP)])
              << " Hang2=" << static_cast<int>(w_round[mg_idx(P_THREAT_HANGING_MULTI)]) << "/" << static_cast<int>(w_round[eg_idx(P_THREAT_HANGING_MULTI)])
              << " Restr=" << static_cast<int>(w_round[mg_idx(P_THREAT_RESTRICTED)])
              << " NonQ=" << static_cast<int>(w_round[mg_idx(P_THREAT_KNIGHT_ON_QUEEN)]) << "\n"
              << "KS v3: N=" << static_cast<int>(w_round[ks_idx(KS_KNIGHT)])
              << " B=" << static_cast<int>(w_round[ks_idx(KS_BISHOP)])
              << " R=" << static_cast<int>(w_round[ks_idx(KS_ROOK)])
              << " Q=" << static_cast<int>(w_round[ks_idx(KS_QUEEN)])
              << " Unsf=" << static_cast<int>(w_round[ks_idx(KS_UNSAFE_CHK)])
              << " Flk=" << static_cast<int>(w_round[ks_idx(KS_FLANK_ATT)])
              << " Base=" << static_cast<int>(w_round[ks_idx(KS_BASE)])
              << " | Init(F/P/EG)=" << static_cast<int>(w_round[init_idx(INIT_BOTH_FLANKS)])
              << "/" << static_cast<int>(w_round[init_idx(INIT_PAWN_BONUS)])
              << "/" << static_cast<int>(w_round[init_idx(INIT_PAWN_EG)]) << "\n";

    write_weights_inc(out_inc, w_round);
    write_weights_raw(out_raw, w_round);

    // Write tiny JSON summary
    std::ofstream jf(out_json);
    jf << std::fixed << std::setprecision(6)
       << "{\n"
       << "  \"total_samples\": " << samples.size() << ",\n"
       << "  \"train_samples\": " << train_cnt << ",\n"
       << "  \"val_samples\": " << val_cnt << ",\n"
       << "  \"see_filtered\": " << skipped_see << ",\n"
       << "  \"num_params\": " << TOTAL_PARAMS << ",\n"
       << "  \"K\": " << std::setprecision(3) << K << ",\n"
       << "  \"epochs\": " << epochs << ",\n"
       << "  \"l2\": " << std::scientific << l2 << std::fixed << ",\n"
       << std::setprecision(6)
       << "  \"v0110_eval_cpp_val_bce\": " << eval_cpp_val.bce << ",\n"
       << "  \"v0110_eval_cpp_val_mse\": " << eval_cpp_val.mse << ",\n"
       << "  \"v0110_eval_cpp_val_rmse_cp\": " << std::setprecision(2) << eval_cpp_val.rmse_cp << ",\n"
       << std::setprecision(6)
       << "  \"init_train_bce\": " << init_tr.bce << ",\n"
       << "  \"init_val_bce\": " << init_va.bce << ",\n"
       << "  \"tuned_train_bce\": " << fin_tr.bce << ",\n"
       << "  \"tuned_val_bce\": " << fin_va.bce << ",\n"
       << "  \"init_val_mse\": " << init_va.mse << ",\n"
       << "  \"tuned_val_mse\": " << fin_va.mse << ",\n"
       << std::setprecision(2)
       << "  \"init_val_rmse_cp\": " << init_va.rmse_cp << ",\n"
       << "  \"tuned_val_rmse_cp\": " << fin_va.rmse_cp << "\n"
       << "}\n";

    std::cout << "Wrote " << out_inc << ", " << out_raw << ", " << out_json << "\n";
    return 0;
}
