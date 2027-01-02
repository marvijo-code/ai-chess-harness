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

inline constexpr int32_t scale_s(int32_t s, int k) {
    return static_cast<int32_t>(static_cast<uint32_t>(s) * static_cast<uint32_t>(k));
}

constexpr int MAX_PHASE = 24;

// Texel-tuned v0.12.0 Eval v4 (4-Bucket King-Relative PSQT + Eval v3 weights)
#include "eval_weights.inc"

// Precomputed 4-bucket own-king mapping & horizontal-mirror flip masks (128B L1-resident)
constexpr std::array<std::array<uint8_t, 64>, COLOR_NB> make_king_bucket() {
    std::array<std::array<uint8_t, 64>, COLOR_NB> t{};
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        for (int sq = 0; sq < 64; ++sq) {
            int kr = relative_rank(c, static_cast<Square>(sq));
            int b;
            if (kr <= 1) {
                int kf = sq & 7;
                int mf = (kf < 4) ? (kf ^ 7) : kf;
                b = (mf >= 6) ? 0 : 1;
            } else {
                b = (kr <= 3) ? 2 : 3;
            }
            t[ci][sq] = static_cast<uint8_t>(b);
        }
    }
    return t;
}

constexpr std::array<std::array<uint8_t, 64>, COLOR_NB> make_king_rel_flip() {
    std::array<std::array<uint8_t, 64>, COLOR_NB> t{};
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        for (int sq = 0; sq < 64; ++sq) {
            int flip = ((sq & 7) < 4) ? 7 : 0;
            t[ci][sq] = static_cast<uint8_t>(((ci == WHITE) ? 56 : 0) ^ flip);
        }
    }
    return t;
}

constexpr auto KING_BUCKET = make_king_bucket();
constexpr auto KING_REL_FLIP = make_king_rel_flip();

// Masks for space, center, flanks, and advanced passed pawns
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
constexpr Bitboard WHITE_ADV_PASS_MASK =
    0x00FFFFFFFF000000ULL; // Ranks 4-7
constexpr Bitboard BLACK_ADV_PASS_MASK =
    0x000000FFFFFFFF00ULL; // Ranks 5-2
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

// Precomputed 64x64 Chebyshev distance table (4 KB, L1-resident)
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

inline int32_t eval_king_shield(const Position& pos, Color c, Square ksq, int& open_danger_out) {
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

int eval_mopup(const Position& pos, Color winner, Square wksq, Square lksq) {
    Color loser = ~winner;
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

Evaluator::Evaluator() {
    clear_pawn_hash();
}

void Evaluator::clear_pawn_hash() {
    std::memset(pawn_table_.data(), 0, pawn_table_.size() * sizeof(PawnHashEntry));
    for (auto& e : pk_table_) {
        e.pawn_key = 0;
        e.pk_score = 0;
        e.wksq = static_cast<uint8_t>(SQ_NONE);
        e.bksq = static_cast<uint8_t>(SQ_NONE);
        e.shield_danger[0] = 0;
        e.shield_danger[1] = 0;
    }
}

bool Evaluator::set_eval_file(const std::string& path) {
    eval_file_ = path;
    return true;
}

const PawnHashEntry& Evaluator::probe_pawns(const Position& pos) {
    uint64_t key = pos.pawn_hash();
    PawnHashEntry& entry = pawn_table_[key & PAWN_HASH_MASK];
    if ((entry.flags & 1u) && entry.key == key) {
        return entry;
    }

    Bitboard w_pawns = pos.pieces(WHITE, PAWN);
    Bitboard b_pawns = pos.pieces(BLACK, PAWN);
    Bitboard all_pawns = w_pawns | b_pawns;
    Bitboard w_att = bb::pawn_attacks_bb(WHITE, w_pawns);
    Bitboard b_att = bb::pawn_attacks_bb(BLACK, b_pawns);

    Bitboard w_span = w_att;
    w_span |= (w_span << 8);
    w_span |= (w_span << 16);
    w_span |= (w_span << 32);

    Bitboard b_span = b_att;
    b_span |= (b_span >> 8);
    b_span |= (b_span >> 16);
    b_span |= (b_span >> 32);

    Bitboard pawns_arr[COLOR_NB] = {w_pawns, b_pawns};
    Bitboard att_arr[COLOR_NB] = {w_att, b_att};
    int32_t score = 0;
    Bitboard passed[COLOR_NB] = {0, 0};

    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Color them = ~c;
        Bitboard own = pawns_arr[ci];
        Bitboard enemy = pawns_arr[them];
        Bitboard own_att = att_arr[ci];
        Bitboard enemy_att = att_arr[them];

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
    entry.passed[WHITE] = passed[WHITE];
    entry.passed[BLACK] = passed[BLACK];
    entry.pawn_att[WHITE] = w_att;
    entry.pawn_att[BLACK] = b_att;
    entry.pawn_span[WHITE] = w_span;
    entry.pawn_span[BLACK] = b_span;
    entry.score = score;
    entry.pawn_cnt[WHITE] = static_cast<uint8_t>(bb::popcount(w_pawns));
    entry.pawn_cnt[BLACK] = static_cast<uint8_t>(bb::popcount(b_pawns));
    uint8_t both_flanks = ((all_pawns & QUEENSIDE_BB) && (all_pawns & KINGSIDE_BB)) ? 2u : 0u;
    entry.flags = static_cast<uint8_t>(1u | both_flanks);
    entry.pad = 0;
    return entry;
}

const PawnKingEntry& Evaluator::probe_pawn_king(const Position& pos, Square wksq, Square bksq) {
    uint64_t pkey = pos.pawn_hash();
    uint64_t kpack = static_cast<uint64_t>(static_cast<int>(wksq) | (static_cast<int>(bksq) << 6));
    size_t idx = (pkey ^ (kpack * 0x9E3779B97F4A7C15ULL)) & PK_HASH_MASK;
    PawnKingEntry& entry = pk_table_[idx];
    if (entry.wksq == static_cast<uint8_t>(wksq) &&
        entry.bksq == static_cast<uint8_t>(bksq) &&
        entry.pawn_key == pkey) {
        return entry;
    }

    Bitboard all_pawns = pos.pieces(PAWN);
    Square ksqs[COLOR_NB] = {wksq, bksq};
    int32_t pk_score = 0;
    int sd[COLOR_NB] = {0, 0};

    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color c = static_cast<Color>(ci);
        Square ksq = ksqs[ci];
        int bucket = KING_BUCKET[ci][ksq];
        int rflip = KING_REL_FLIP[ci][ksq];
        int32_t c_score = KB_PSQT[bucket][KING][ksq ^ rflip];

        Bitboard pb = pos.pieces(c, PAWN);
        const int32_t* pawn_tbl = KB_PSQT[bucket][PAWN];
        while (pb) {
            c_score += pawn_tbl[bb::pop_lsb(pb) ^ rflip];
        }

        if (!(all_pawns & KING_FLANK_FILES[file_of(ksq)])) {
            c_score += KING_PAWNLESS_FLANK;
        }
        c_score += eval_king_shield(pos, c, ksq, sd[ci]);

        if (c == WHITE) pk_score += c_score;
        else pk_score -= c_score;
    }

    entry.pawn_key = pkey;
    entry.pk_score = pk_score;
    entry.wksq = static_cast<uint8_t>(wksq);
    entry.bksq = static_cast<uint8_t>(bksq);
    entry.shield_danger[WHITE] = static_cast<uint8_t>(sd[WHITE]);
    entry.shield_danger[BLACK] = static_cast<uint8_t>(sd[BLACK]);
    return entry;
}

int Evaluator::evaluate(const Position& pos) {
    return evaluate(pos, -SCORE_INF, SCORE_INF, nullptr);
}

int Evaluator::evaluate(const Position& pos, int alpha, int beta, bool* was_lazy) {
    if (was_lazy) *was_lazy = false;

    const Square wksq = pos.king_sq(WHITE);
    const Square bksq = pos.king_sq(BLACK);
    const Square ksqs[COLOR_NB] = {wksq, bksq};

    // 1. Cached Pawn Structure & Pawn+King KB-PSQT / King Shield / Pawnless Flank
    const PawnHashEntry& pentry = probe_pawns(pos);
    const PawnKingEntry& pkentry = probe_pawn_king(pos, wksq, bksq);

    int32_t score = pentry.score + pkentry.pk_score;
    int phase = 0;

    // 2. Non-Pawn Material + Horizontal-Mirrored 4-Bucket Own-King PSQT + Phase (cache piece bitboards)
    const Bitboard knights_bb[COLOR_NB] = {pos.pieces(WHITE, KNIGHT), pos.pieces(BLACK, KNIGHT)};
    const Bitboard bishops_bb[COLOR_NB] = {pos.pieces(WHITE, BISHOP), pos.pieces(BLACK, BISHOP)};
    const Bitboard rooks_bb[COLOR_NB]   = {pos.pieces(WHITE, ROOK),   pos.pieces(BLACK, ROOK)};
    const Bitboard queens_bb[COLOR_NB]  = {pos.pieces(WHITE, QUEEN),  pos.pieces(BLACK, QUEEN)};

    auto sum_non_pawn_psqt = [&]<Color C>() {
        constexpr int ci = static_cast<int>(C);
        Square ksq = ksqs[ci];
        int bucket = KING_BUCKET[ci][ksq];
        int rflip = KING_REL_FLIP[ci][ksq];
        int32_t c_score = 0;

        Bitboard nb = knights_bb[ci];
        const int32_t* n_tbl = KB_PSQT[bucket][KNIGHT];
        while (nb) {
            c_score += n_tbl[bb::pop_lsb(nb) ^ rflip];
            phase += 1;
        }

        Bitboard bb_b = bishops_bb[ci];
        const int32_t* b_tbl = KB_PSQT[bucket][BISHOP];
        while (bb_b) {
            c_score += b_tbl[bb::pop_lsb(bb_b) ^ rflip];
            phase += 1;
        }

        Bitboard rb = rooks_bb[ci];
        const int32_t* r_tbl = KB_PSQT[bucket][ROOK];
        while (rb) {
            c_score += r_tbl[bb::pop_lsb(rb) ^ rflip];
            phase += 2;
        }

        Bitboard qb = queens_bb[ci];
        const int32_t* q_tbl = KB_PSQT[bucket][QUEEN];
        while (qb) {
            c_score += q_tbl[bb::pop_lsb(qb) ^ rflip];
            phase += 4;
        }

        if constexpr (C == WHITE) score += c_score;
        else score -= c_score;
    };
    sum_non_pawn_psqt.template operator()<WHITE>();
    sum_non_pawn_psqt.template operator()<BLACK>();

    // 2b. Safe Lazy Evaluation Cutoff (only when window is bounded, non-endgame, no advanced passers)
    if ((alpha > -SCORE_INF || beta < SCORE_INF) &&
        phase >= 5 &&
        !(pentry.passed[WHITE] & WHITE_ADV_PASS_MASK) &&
        !(pentry.passed[BLACK] & BLACK_ADV_PASS_MASK)) {
        int32_t fast_s = score + (pos.side_to_move() == WHITE ? TEMPO_BONUS : -TEMPO_BONUS);
        int mg_p = std::min(phase, MAX_PHASE);
        int fast_cp = (mg_val(fast_s) * mg_p + eg_val(fast_s) * (MAX_PHASE - mg_p)) / MAX_PHASE;
        if (pos.side_to_move() == BLACK) fast_cp = -fast_cp;
        int lazy_margin = 360 + mg_p * 4;
        if (fast_cp - lazy_margin >= beta || fast_cp + lazy_margin <= alpha) {
            if (was_lazy) *was_lazy = true;
            return fast_cp;
        }
    }

    const Bitboard occ = pos.pieces();
    const Bitboard w_pawns = pos.pieces(WHITE, PAWN);
    const Bitboard b_pawns = pos.pieces(BLACK, PAWN);
    const Bitboard all_pawns = w_pawns | b_pawns;

    const Bitboard pawn_att[COLOR_NB] = {pentry.pawn_att[WHITE], pentry.pawn_att[BLACK]};
    Bitboard knight_att[COLOR_NB] = {0, 0};
    Bitboard bishop_att[COLOR_NB] = {0, 0};
    Bitboard minor_att[COLOR_NB]  = {0, 0};
    Bitboard rook_att[COLOR_NB]   = {0, 0};
    Bitboard queen_att[COLOR_NB]  = {0, 0};
    const Bitboard king_att[COLOR_NB] = {
        bb::KING_ATTACKS[wksq],
        bb::KING_ATTACKS[bksq]
    };
    Bitboard all_att[COLOR_NB] = {
        pawn_att[WHITE] | king_att[WHITE],
        pawn_att[BLACK] | king_att[BLACK]
    };
    Bitboard att_by2[COLOR_NB] = {
        pawn_att[WHITE] & king_att[WHITE],
        pawn_att[BLACK] & king_att[BLACK]
    };

    // 3. Piece Mobility, Structural Terms, Attack Maps, and King Ring Pressure
    int attack_units[COLOR_NB] = {0, 0};
    int attack_count[COLOR_NB] = {0, 0};
    int queen_in_ring[COLOR_NB] = {0, 0};
    int king_defenders[COLOR_NB] = {0, 0};
    const Bitboard king_zone[COLOR_NB] = {
        bb::KING_RING[WHITE][wksq],
        bb::KING_RING[BLACK][bksq]
    };

    const int total_pawns = static_cast<int>(pentry.pawn_cnt[WHITE]) + static_cast<int>(pentry.pawn_cnt[BLACK]);

    auto eval_pieces_side = [&]<Color C>() {
        constexpr Color them = ~C;
        constexpr int ci = static_cast<int>(C);
        constexpr int ti = static_cast<int>(them);
        const Bitboard own_pawns = (C == WHITE) ? w_pawns : b_pawns;
        const Bitboard enemy_pawns = (C == WHITE) ? b_pawns : w_pawns;
        const Square own_ksq = ksqs[ci];
        const Square enemy_ksq = ksqs[ti];
        const Bitboard own_king_ring = king_zone[ci];
        const Bitboard enemy_king_ring = king_zone[ti];
        const int pawn_delta = static_cast<int>(pentry.pawn_cnt[ci]) - 5;

        const Bitboard blocked_pawns = (C == WHITE)
            ? (own_pawns & ((occ >> 8) | bb::RANK_2_BB))
            : (own_pawns & ((occ << 8) | bb::RANK_7_BB));
        const Bitboard mob_area = ~(pawn_att[ti] | blocked_pawns | pos.pieces(C, KING));
        const Bitboard behind_own_pawn_sq = (C == WHITE) ? (own_pawns >> 8) : (own_pawns << 8);
        constexpr Bitboard minor_shelter_ranks = (C == WHITE)
            ? 0x00000000FFFFFF00ULL  // Ranks 2-4
            : 0x00FFFFFF00000000ULL; // Ranks 5-7
        const Bitboard shelter_mask = behind_own_pawn_sq & minor_shelter_ranks;

        constexpr Bitboard outpost_ranks = (C == WHITE)
            ? 0x0000FFFFFF000000ULL  // Ranks 4-6
            : 0x000000FFFFFF0000ULL; // Ranks 3-5
        const Bitboard reach_outpost_sqs = outpost_ranks & ~pentry.pawn_span[ti] & pawn_att[ci] & ~pos.pieces(C);

        int32_t c_score = 0;

        // Castling rights (king pawnless flank is cached in pkentry)
        uint8_t own_castle = pos.castling_rights() & (C == WHITE ? (WK_CASTLE | WQ_CASTLE) : (BK_CASTLE | BQ_CASTLE));
        if (own_castle & (C == WHITE ? WK_CASTLE : BK_CASTLE)) c_score += S(CASTLING_RIGHT_K_MG, 0);
        if (own_castle & (C == WHITE ? WQ_CASTLE : BQ_CASTLE)) c_score += S(CASTLING_RIGHT_Q_MG, 0);

        // Bishop pair + open-board bishop-pair scaling
        Bitboard bishops = bishops_bb[ci];
        if (bb::more_than_one(bishops)) {
            c_score += BISHOP_PAIR + scale_s(BISHOP_PAIR_OPEN, 10 - total_pawns);
        }

        // Knights
        Bitboard knights = knights_bb[ci];
        if (knights) {
            c_score += scale_s(KNIGHT_PAWN_ADJ, pawn_delta * bb::popcount(knights));
            while (knights) {
                Square sq = bb::pop_lsb(knights);
                Bitboard sq_bb = bb::square_bb(sq);
                Bitboard att = bb::KNIGHT_ATTACKS[sq];

                knight_att[ci] |= att;
                minor_att[ci] |= att;
                att_by2[ci] |= all_att[ci] & att;
                all_att[ci] |= att;

                c_score += KNIGHT_MOB[bb::popcount(att & mob_area)];

                if (sq_bb & shelter_mask) c_score += MINOR_BEHIND_PAWN;
                if (att & own_king_ring) ++king_defenders[ci];
                if (att & enemy_king_ring) {
                    ++attack_count[ci];
                    attack_units[ci] += KS_W_KNIGHT;
                }

                int rr = relative_rank(C, sq);
                if (rr >= 3 && rr <= 5 && !(bb::OUTPOST_MASK[ci][sq] & enemy_pawns)) {
                    if (pawn_att[ci] & sq_bb) {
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
        }

        // Bishops
        if (bishops) {
            Bitboard bishop_occ = occ ^ queens_bb[ci];
            while (bishops) {
                Square sq = bb::pop_lsb(bishops);
                Bitboard sq_bb = bb::square_bb(sq);
                Bitboard att = bb::bishop_attacks(sq, bishop_occ);

                bishop_att[ci] |= att;
                minor_att[ci] |= att;
                att_by2[ci] |= all_att[ci] & att;
                all_att[ci] |= att;

                c_score += BISHOP_MOB[bb::popcount(att & mob_area)];

                if (sq_bb & shelter_mask) c_score += MINOR_BEHIND_PAWN;
                if (att & own_king_ring) ++king_defenders[ci];
                if (att & enemy_king_ring) {
                    ++attack_count[ci];
                    attack_units[ci] += KS_W_BISHOP;
                }

                Bitboard color_mask = (sq_bb & bb::DARK_SQUARES_BB) ? bb::DARK_SQUARES_BB : bb::LIGHT_SQUARES_BB;
                int same_pawns = bb::popcount(own_pawns & color_mask);
                int blocked_ctr = bb::popcount(blocked_pawns & color_mask & CENTER_FILES_BB);
                c_score += scale_s(BAD_BISHOP_SAME_PAWN, same_pawns) + scale_s(BAD_BISHOP_BLOCKED_CTR, blocked_ctr);

                if (bb::more_than_one(att & CENTER_SQUARES_BB)) {
                    c_score += BISHOP_LONG_DIAG;
                }

                if constexpr (C == WHITE) {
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

                int rr = relative_rank(C, sq);
                if (rr >= 3 && rr <= 5 && !(bb::OUTPOST_MASK[ci][sq] & enemy_pawns)) {
                    if (pawn_att[ci] & sq_bb) {
                        c_score += BISHOP_OUTPOST;
                    } else {
                        c_score += S(BISHOP_OUTPOST_UNSUP_MG, 0);
                    }
                }
            }
        }

        // Rooks
        Bitboard all_own_rooks = rooks_bb[ci];
        if (all_own_rooks) {
            Bitboard rook_occ = occ ^ (all_own_rooks | queens_bb[ci]);
            Bitboard rooks = all_own_rooks;
            int enemy_kf = file_of(enemy_ksq);
            c_score += scale_s(ROOK_PAWN_ADJ, pawn_delta * bb::popcount(all_own_rooks));

            while (rooks) {
                Square sq = bb::pop_lsb(rooks);
                Bitboard sq_bb = bb::square_bb(sq);
                Bitboard att = bb::rook_attacks(sq, rook_occ);

                rook_att[ci] |= att;
                att_by2[ci] |= all_att[ci] & att;
                all_att[ci] |= att;

                int mob = bb::popcount(att & mob_area);
                c_score += ROOK_MOB[mob];

                if (att & (all_own_rooks ^ sq_bb)) {
                    c_score += ROOK_CONNECTED;
                }

                int f = file_of(sq);
                Bitboard fbb = bb::FILE_BB[f];
                bool open_file = !(all_pawns & fbb);
                bool semi_open = !open_file && !(own_pawns & fbb);
                if (fbb & queens_bb[ti]) {
                    c_score += ROOK_ON_QUEEN_FILE;
                }
                if (open_file) {
                    c_score += ROOK_OPEN_FILE;
                    if (std::abs(f - enemy_kf) <= 1) attack_units[ci] += KS_W_OPEN_NEAR;
                    if (f == enemy_kf) c_score += ROOK_ON_KING_FILE_OPEN;
                    if (all_own_rooks & fbb & ~sq_bb) c_score += ROOK_DOUBLED_FILE;
                } else if (semi_open) {
                    c_score += ROOK_SEMIOPEN_FILE;
                    if (std::abs(f - enemy_kf) <= 1) attack_units[ci] += KS_W_SEMI_NEAR;
                    if (f == enemy_kf) c_score += ROOK_ON_KING_FILE_OPEN;
                    if (all_own_rooks & fbb & ~sq_bb) c_score += ROOK_DOUBLED_FILE;
                } else if (mob <= 3 && own_castle == 0 && relative_rank(C, own_ksq) == 0 && relative_rank(C, sq) == 0) {
                    int okf = file_of(own_ksq);
                    if ((okf < 4 && f < okf) || (okf >= 4 && f > okf)) {
                        c_score += ROOK_TRAPPED;
                    }
                }

                if (relative_rank(C, sq) == 6 &&
                    (relative_rank(C, enemy_ksq) == 7 || (enemy_pawns & bb::RANK_BB[C == WHITE ? 6 : 1]))) {
                    c_score += ROOK_ON_SEVENTH;
                }

                if (att & enemy_king_ring) {
                    ++attack_count[ci];
                    attack_units[ci] += KS_W_ROOK;
                }
            }
        }

        // Queens
        Bitboard queens = queens_bb[ci];
        while (queens) {
            Square sq = bb::pop_lsb(queens);
            Bitboard att = bb::queen_attacks(sq, occ);

            queen_att[ci] |= att;
            att_by2[ci] |= all_att[ci] & att;
            all_att[ci] |= att;

            c_score += QUEEN_MOB[bb::popcount(att & mob_area)];

            if (att & enemy_king_ring) {
                ++attack_count[ci];
                ++queen_in_ring[ci];
                attack_units[ci] += KS_W_QUEEN;
            }
        }

        if constexpr (C == WHITE) score += c_score;
        else score -= c_score;
    };
    eval_pieces_side.template operator()<WHITE>();
    eval_pieces_side.template operator()<BLACK>();

    // 4. Threats (branchless v3 matrix), Passed Pawns (with attack maps), and Space
    auto eval_threats_passers_side = [&]<Color C>() {
        constexpr Color them = ~C;
        constexpr int ci = static_cast<int>(C);
        constexpr int ti = static_cast<int>(them);
        const Bitboard own_pawns = (C == WHITE) ? w_pawns : b_pawns;
        const Square own_ksq = ksqs[ci];
        const Square enemy_ksq = ksqs[ti];
        int32_t c_score = 0;

        // 4a. Threats v3 (branchless popcounts eliminate unpredictable branch mispredictions)
        const Bitboard enemy_knights = knights_bb[ti];
        const Bitboard enemy_bishops = bishops_bb[ti];
        const Bitboard enemy_minors = enemy_knights | enemy_bishops;
        const Bitboard enemy_rooks = rooks_bb[ti];
        const Bitboard enemy_queens = queens_bb[ti];
        const Bitboard enemy_non_pawns = enemy_minors | enemy_rooks | enemy_queens;
        const Bitboard enemy_pawns_t = (C == WHITE) ? b_pawns : w_pawns;

        c_score += scale_s(THREAT_PAWN_KNIGHT, bb::popcount(pawn_att[ci] & enemy_knights));
        c_score += scale_s(THREAT_PAWN_BISHOP, bb::popcount(pawn_att[ci] & enemy_bishops));
        c_score += scale_s(THREAT_PAWN_ROOK,   bb::popcount(pawn_att[ci] & enemy_rooks));
        c_score += scale_s(THREAT_PAWN_QUEEN,  bb::popcount(pawn_att[ci] & enemy_queens));

        // Safe single/double pawn push threats
        const Bitboard not_att_them = ~all_att[ti];
        Bitboard push1 = (C == WHITE) ? ((own_pawns << 8) & ~occ) : ((own_pawns >> 8) & ~occ);
        Bitboard push2 = (C == WHITE) ? (((push1 & bb::RANK_BB[2]) << 8) & ~occ)
                                      : (((push1 & bb::RANK_BB[5]) >> 8) & ~occ);
        Bitboard safe_push = (push1 | push2) & ~pawn_att[ti] & (not_att_them | all_att[ci]);
        if (safe_push) {
            Bitboard push_threats = bb::pawn_attacks_bb(C, safe_push) & enemy_non_pawns & ~pawn_att[ci];
            c_score += scale_s(THREAT_PAWN_PUSH, bb::popcount(push_threats));
        }

        Bitboard strongly_prot = pawn_att[ti] | (att_by2[ti] & ~att_by2[ci]);
        Bitboard weak_enemy = pos.pieces(them) & ~strongly_prot & all_att[ci];
        Bitboard minor_targets = (enemy_non_pawns & strongly_prot) | weak_enemy;
        Bitboard minor_tgt_att = minor_att[ci] & minor_targets;
        Bitboard rook_weak_att = rook_att[ci] & weak_enemy;

        c_score += scale_s(THREAT_MINOR_PAWN,   bb::popcount(minor_att[ci] & weak_enemy & enemy_pawns_t));
        c_score += scale_s(THREAT_MINOR_KNIGHT, bb::popcount(minor_tgt_att & enemy_knights));
        c_score += scale_s(THREAT_MINOR_BISHOP, bb::popcount(minor_tgt_att & enemy_bishops));
        c_score += scale_s(THREAT_MINOR_ROOK,   bb::popcount(minor_att[ci] & enemy_rooks));
        c_score += scale_s(THREAT_MINOR_QUEEN,  bb::popcount(minor_att[ci] & enemy_queens));
        c_score += scale_s(THREAT_ROOK_PAWN,    bb::popcount(rook_weak_att & enemy_pawns_t));
        c_score += scale_s(THREAT_ROOK_MINOR,   bb::popcount(rook_weak_att & enemy_minors));
        c_score += scale_s(THREAT_ROOK_QUEEN,   bb::popcount(rook_att[ci] & enemy_queens));

        Bitboard hanging_pieces = enemy_non_pawns & all_att[ci] & not_att_them;
        c_score += scale_s(THREAT_HANGING_PC, bb::popcount(hanging_pieces));
        if (bb::more_than_one(hanging_pieces)) c_score += THREAT_HANGING_MULTI;

        Bitboard weakly_defended = ~pawn_att[ti] & (not_att_them | (att_by2[ci] & ~att_by2[ti]));
        Bitboard weak_minors = enemy_minors & (minor_att[ci] | rook_att[ci]) & weakly_defended & ~hanging_pieces;
        c_score += scale_s(THREAT_WEAK_MINOR, bb::popcount(weak_minors));

        Bitboard hanging_pawns = enemy_pawns_t & (minor_att[ci] | rook_att[ci] | queen_att[ci]) & not_att_them;
        c_score += scale_s(THREAT_HANGING_PAWN, bb::popcount(hanging_pawns));

        Bitboard king_threats = king_att[ci] & (enemy_non_pawns | enemy_pawns_t) & not_att_them;
        c_score += scale_s(THREAT_KING_ATTACK, bb::popcount(king_threats));

        Bitboard restricted = all_att[ci] & all_att[ti] & ~strongly_prot;
        c_score += S(THREAT_RESTRICTED_MG * bb::popcount(restricted), 0);

        if (enemy_queens && !bb::more_than_one(enemy_queens) && knight_att[ci]) {
            Square eqsq = bb::lsb(enemy_queens);
            Bitboard safe_q = ~pos.pieces(C) & weakly_defended;
            Bitboard kq = bb::KNIGHT_ATTACKS[eqsq] & knight_att[ci] & safe_q;
            c_score += S(THREAT_KNIGHT_ON_QUEEN_MG * bb::popcount(kq), 0);
        }

        // 4b. Passed pawns (dynamic, using full attack maps)
        Bitboard passed = pentry.passed[ci];
        if (passed) {
            bool enemy_no_pieces = !pos.has_non_pawn_material(them);
            Bitboard p_iter = passed;
            while (p_iter) {
                Square sq = bb::pop_lsb(p_iter);
                int rr = relative_rank(C, sq);
                int f = file_of(sq);
                Bitboard sq_bb = bb::square_bb(sq);
                c_score += PASSED_RANK[rr];

                if (pawn_att[ci] & sq_bb) {
                    c_score += scale_s(PASSED_PROTECTED, rr);
                }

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

                Square stop = static_cast<Square>(C == WHITE ? (sq + 8) : (sq - 8));
                Bitboard stop_bb = bb::square_bb(stop);
                Bitboard forward = bb::FORWARD_FILE_BB[ci][sq];
                Bitboard behind = bb::FORWARD_FILE_BB[ti][sq];
                bool blocked = (occ & stop_bb) != 0;

                if (!blocked) {
                    c_score += scale_s(PASSED_NOT_BLOCKED, rr);
                    if (!(forward & occ)) {
                        c_score += scale_s(PASSED_CLEAR_PATH, rr);
                    }
                    if (!(all_att[ti] & stop_bb)) {
                        c_score += scale_s(PASSED_SAFE_ADVANCE, rr);
                        if (!(forward & pos.pieces(them))) {
                            c_score += scale_s(PASSED_FREE_PATH, rr);
                        }
                        if (!(forward & all_att[ti])) {
                            c_score += scale_s(PASSED_SAFE_PATH, rr);
                        }
                    }
                    if (all_att[ci] & stop_bb) {
                        c_score += scale_s(PASSED_SUPPORTED_STOP, rr);
                    }
                } else if (pos.pieces(them) & stop_bb) {
                    c_score += scale_s(PASSED_BLOCKADED, rr);
                } else {
                    c_score += scale_s(PASSED_BLOCKED_OWN, rr);
                }

                if ((f <= 1 && (enemy_pawns_t & KINGSIDE_BB)) ||
                    (f >= 6 && (enemy_pawns_t & QUEENSIDE_BB))) {
                    c_score += PASSED_OUTSIDE;
                }

                if (rr >= 3) {
                    if (behind & rooks_bb[ci]) {
                        c_score += PASSED_ROOK_BEHIND_OWN;
                    } else if (behind & rooks_bb[ti]) {
                        c_score += PASSED_ROOK_BEHIND_ENEMY;
                    }

                    int weight = (rr - 2) * (rr - 2);
                    int ek_dist = CHEB_DIST[stop][enemy_ksq];
                    int ok_dist = CHEB_DIST[stop][own_ksq];
                    c_score += S(0, (ek_dist * PASSED_KING_DIST_ENEMY_EG +
                                     ok_dist * PASSED_KING_DIST_OWN_EG) * weight);
                } else if (phase <= 6 && rr == 2) {
                    int ek_dist = CHEB_DIST[stop][enemy_ksq];
                    int ok_dist = CHEB_DIST[stop][own_ksq];
                    c_score += S(0, ek_dist * 3 - ok_dist * 3);
                }

                if (enemy_no_pieces && !(forward & occ)) {
                    Square promo_sq = make_square(f, C == WHITE ? 7 : 0);
                    int pawn_dist = 7 - rr - (rr == 1 ? 1 : 0);
                    int king_dist = CHEB_DIST[enemy_ksq][promo_sq] - (pos.side_to_move() == them ? 1 : 0);
                    if (pawn_dist < king_dist) {
                        c_score += S(0, 480 + rr * 25);
                    }
                }
            }
        }

        // 4c. Space bonus in middlegame
        if (phase >= 12) {
            constexpr Bitboard space_mask = (C == WHITE) ? WHITE_SPACE_MASK : BLACK_SPACE_MASK;
            Bitboard safe_space = space_mask & ~own_pawns & ~pawn_att[ti] & (not_att_them | all_att[ci]);
            Bitboard behind_pawns = own_pawns;
            if constexpr (C == WHITE) {
                behind_pawns |= (behind_pawns >> 8);
                behind_pawns |= (behind_pawns >> 16);
            } else {
                behind_pawns |= (behind_pawns << 8);
                behind_pawns |= (behind_pawns << 16);
            }
            int space_cnt = bb::popcount(safe_space) + bb::popcount(safe_space & behind_pawns);
            int own_pieces = bb::popcount(pos.pieces(C) ^ own_pawns ^ pos.pieces(C, KING));
            int space_bonus = (space_cnt * std::min(own_pieces, 6)) / 6;
            c_score += S(space_bonus * SPACE_WEIGHT_MG, 0);
        }

        if constexpr (C == WHITE) score += c_score;
        else score -= c_score;
    };
    eval_threats_passers_side.template operator()<WHITE>();
    eval_threats_passers_side.template operator()<BLACK>();

    // 5. Non-linear Quadratic King Safety Danger v3 (conditional slider-check magic lookups)
    for (int ci = 0; ci < COLOR_NB; ++ci) {
        Color attacker = static_cast<Color>(ci);
        Color defender = ~attacker;
        if (attack_count[ci] >= 2 || (pos.pieces(attacker, QUEEN) && queen_in_ring[ci] > 0)) {
            Square def_ksq = ksqs[defender];
            Bitboard weak_sq = all_att[ci] & ~att_by2[defender] &
                               (~all_att[defender] | queen_att[defender] | king_att[defender]);
            Bitboard safe = ~pos.pieces(attacker) & (~all_att[defender] | (weak_sq & att_by2[ci]));
            Bitboard unsafe_chk_mask = ~pos.pieces(attacker) & ~safe;

            Bitboard occ_no_q = occ ^ pos.pieces(attacker, QUEEN);
            Bitboard rook_chk = (rook_att[ci] | queen_att[ci]) ? bb::rook_attacks(def_ksq, occ_no_q) : 0ULL;
            Bitboard bishop_chk = (bishop_att[ci] | queen_att[ci]) ? bb::bishop_attacks(def_ksq, occ_no_q) : 0ULL;
            Bitboard knight_chk = bb::KNIGHT_ATTACKS[def_ksq];
            Bitboard undefended_adj = king_att[defender] & ~att_by2[defender] & ~pos.pieces(attacker);
            Bitboard q_contact = queen_att[ci] & undefended_adj & att_by2[ci];
            Bitboard r_contact = rook_att[ci] & rook_chk & undefended_adj & att_by2[ci];

            int unsafe_chks = 0;
            if (knight_att[ci] & knight_chk & unsafe_chk_mask) ++unsafe_chks;
            if (bishop_att[ci] & bishop_chk & unsafe_chk_mask) ++unsafe_chks;
            if (rook_att[ci]   & rook_chk   & unsafe_chk_mask) ++unsafe_chks;
            if (queen_att[ci]  & (rook_chk | bishop_chk) & unsafe_chk_mask) ++unsafe_chks;

            Bitboard def_flank = KING_FLANK_FILES[file_of(def_ksq)] &
                                 (defender == WHITE ? WHITE_HALF_BB : BLACK_HALF_BB);

            int units = attack_units[ci] + KS_W_BASE;
            if (knight_att[ci] & knight_chk & safe) units += KS_W_N_CHK;
            if (bishop_att[ci] & bishop_chk & safe) units += KS_W_B_CHK;
            if (rook_att[ci]   & rook_chk   & safe) units += KS_W_R_CHK;
            if (queen_att[ci]  & (rook_chk | bishop_chk) & safe) units += KS_W_Q_CHK;
            if (q_contact) units += KS_W_Q_CONTACT;
            if (r_contact) units += KS_W_R_CONTACT;
            if (!pos.pieces(attacker, QUEEN)) units += KS_W_NO_QUEEN;

            units += bb::popcount(king_att[defender] & weak_sq) * KS_W_WEAK_SQ;
            units += static_cast<int>(pkentry.shield_danger[defender]) / 3;
            units += king_defenders[defender] * KS_W_DEFENDER;
            units += unsafe_chks * KS_W_UNSAFE_CHK;
            units += bb::popcount(all_att[ci] & def_flank) * KS_W_FLANK_ATT;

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
    int strong_pawns = static_cast<int>(pentry.pawn_cnt[strong]);
    int weak_pawns = static_cast<int>(pentry.pawn_cnt[weak]);

    if (std::abs(eg) >= 35) {
        int init_bonus = 0;
        if (pentry.flags & 2u) init_bonus += INIT_BOTH_FLANKS_EG;
        init_bonus += total_pawns * INIT_PAWN_BONUS_EG;
        if (mg_phase == 0) init_bonus += INIT_PAWN_EG_BONUS;
        eg += (strong == WHITE) ? init_bonus : -init_bonus;
    }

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

        if (possible_ocb) {
            bool s_dark = (s_bishops & bb::DARK_SQUARES_BB) != 0;
            bool w_dark = (w_bishops & bb::DARK_SQUARES_BB) != 0;
            if (s_dark != w_dark) {
                if (phase == 2) {
                    int pawn_diff = std::abs(strong_pawns - weak_pawns);
                    int s_passers = bb::popcount(pentry.passed[strong]);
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
                bool bishop_dark = (s_bishops & bb::DARK_SQUARES_BB) != 0;
                bool promo_dark = (bb::square_bb(promo_sq) & bb::DARK_SQUARES_BB) != 0;
                if (bishop_dark != promo_dark && CHEB_DIST[ksqs[weak]][promo_sq] <= 2) {
                    scale = std::min(scale, 8);
                }
            }
        } else if (strong_pawns == 1 && weak_pawns == 0 && phase == 4 && s_r == 1 && w_r == 1) {
            Square psq = bb::lsb(pos.pieces(strong, PAWN));
            Square promo_sq = make_square(file_of(psq), strong == WHITE ? 7 : 0);
            if (CHEB_DIST[ksqs[weak]][promo_sq] <= 1) {
                scale = std::min(scale, 64);
            }
        } else if (strong_pawns == 1 && weak_pawns == 0 && phase >= 2 && strong_mat == weak_mat) {
            scale = std::min(scale, 100);
        }
    }

    if (strong_pawns >= 2 && weak_pawns == 0 && phase == 1 && s_bishops && !bb::more_than_one(s_bishops) &&
        !pos.has_non_pawn_material(weak)) {
        Bitboard sp = pos.pieces(strong, PAWN);
        bool only_a = !(sp & ~bb::FILE_A_BB);
        bool only_h = !(sp & ~bb::FILE_H_BB);
        if (only_a || only_h) {
            Square promo_sq = make_square(only_a ? 0 : 7, strong == WHITE ? 7 : 0);
            bool bishop_dark = (s_bishops & bb::DARK_SQUARES_BB) != 0;
            bool promo_dark = (bb::square_bb(promo_sq) & bb::DARK_SQUARES_BB) != 0;
            if (bishop_dark != promo_dark && CHEB_DIST[ksqs[weak]][promo_sq] <= 2) {
                scale = std::min(scale, 8);
            }
        }
    }

    if (scale != 128) {
        eg = (eg * scale) / 128;
    }

    // Winning-endgame mop-up
    const bool weak_no_pieces = !pos.has_non_pawn_material(weak);
    if (weak_no_pieces && std::abs(eg) >= 250) {
        int full_mop = eval_mopup(pos, strong, ksqs[strong], ksqs[weak]);
        int mopup = (std::abs(eg) >= 350)
            ? full_mop
            : (full_mop * (std::abs(eg) - 250)) / 100;
        if (strong == WHITE) eg += mopup;
        else eg -= mopup;
    } else if (phase <= 4 && std::abs(eg) >= 480) {
        int mopup = eval_mopup(pos, strong, ksqs[strong], ksqs[weak]);
        if (strong == WHITE) eg += mopup;
        else eg -= mopup;
    }

    int final_score = (mg * mg_phase + eg * eg_phase) / MAX_PHASE;

    // Smooth 50-move rule dampening
    int hmc = pos.halfmove_clock();
    if (hmc > 20 && std::abs(final_score) < SCORE_MATE_IN_MAX_PLY) {
        final_score = (final_score * (200 - std::min(hmc, 100))) / 180;
    }

    return pos.side_to_move() == WHITE ? final_score : -final_score;
}

} // namespace vijo
